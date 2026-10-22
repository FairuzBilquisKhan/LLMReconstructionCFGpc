"""
recover_coverage.py — recover the markdown-header coverage blocks Mistral emitted
that the production parser drops, and add them to the model's prediction keys in
the *_Method_Coverage_<model>.json files.

Method (safe subset only): for each log, segment by 'Mutation ID:', concatenate
the model's responses for that mutant, NORMALIZE markdown headers
(`### COVERAGE: \`sig\``, `**COVERAGE:** sig`, `COVERAGE : sig`) into plain
`COVERAGE: sig`, then run the EXACT production parser (graph_nodes mirror). That
recovers blocks whose only defect is a markdown header AND whose a-d fields are
clean integer lists; field-malformed blocks (ranges / N/A / dashes) are left out.

Merge rules (conservative):
  - target = the model's run key matching the log's run number (from the file
    name); only keys that ALREADY EXIST in the GT for this model are touched.
  - unmutated logs -> '<entry_id>_unmutated_<model>_run_<N>_method_coverage'
    (run number from the log filename; legacy logs with no run number fall back
    to the old '<entry_id>_unmutated_<model>_method_coverage').
  - a recovered method is ADDED only if absent from that (mutant, key) entry;
    existing parsed coverage is never overwritten. The real ground-truth
    'method_coverage' key is never touched.

Dry-run by default; --apply backs up each GT to <file>.bak then overwrites.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
from collections import Counter, defaultdict

from callgraph_tools import _canonical_sig
import reparse_logs as _reparse

MODEL_SLUG = "google-gemma-3-12b-it"#"mistralai-Ministral-3-14B-Instruct-2512"
#, , , , , "mistralai-Codestral-22B-v0.1""Qwen-Qwen2.5-Coder-14B-Instruct""gpt-4o-mini"gpt-4o-mini""RedHatAI-DeepSeek-Coder-V2-Lite-Instruct-FP8"]

PROJECTS = ["Lang", "Math", "Cli", "Csv", "Gson", "Chart"]

# ---------------------------------------------------------------------------
# Production parser mirror (graph_nodes._parse_method_coverage et al.)
# ---------------------------------------------------------------------------

def _ints_after_marker(block, letter):
    m = re.search(rf'^\s*{letter}\.\s*(.*?)\s*$', block, re.MULTILINE | re.IGNORECASE)
    if not m:
        return None
    payload = m.group(1).strip()
    if not payload:
        return []
    out = []
    for p in re.split(r'[,\s]+', payload):
        if not p:
            continue
        try:
            out.append(int(p))
        except ValueError:
            return None
    return out


def _parse_conditions(block):
    m = re.search(
        r'^\s*e\.\s*(.*?)(?=^\s*[a-d]\.|^\s*RETURN:|^\s*COVERAGE:|^\s*DONE\b|\Z)',
        block, re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    if not m:
        return {}
    section = m.group(1).strip()
    result = {}
    for line, cid, cov, tot in re.findall(
            r'^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$', section, re.MULTILINE):
        result.setdefault(int(line), []).append((int(cid), int(cov), int(tot)))
    return result


def parse_method_coverage(text):
    results = {}
    header_re = re.compile(r'^\s*COVERAGE:\s*(\S.*?)\s*$', re.MULTILINE)
    matches = list(header_re.finditer(text))
    for i, m in enumerate(matches):
        sig = m.group(1).strip()
        block_start = m.end()
        block_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        block = text[block_start:block_end]
        lines = _ints_after_marker(block, 'a')
        hits = _ints_after_marker(block, 'b')
        totals = _ints_after_marker(block, 'c')
        covered = _ints_after_marker(block, 'd')
        if lines is None or hits is None or totals is None or covered is None:
            continue
        n = min(len(lines), len(hits), len(totals), len(covered))
        if n == 0:
            continue
        conditions = _parse_conditions(block)
        entries = []
        for j in range(n):
            ln, ht, tot, cov = lines[j], hits[j], totals[j], covered[j]
            if tot == 0:
                entries.append(f"{ln}|{ht}")
            else:
                cond_list = conditions.get(ln, [])
                if cond_list:
                    cond_str = ", ".join(f"{cid}:{cc}/{ct}" for cid, cc, ct in cond_list)
                    entries.append(f"{ln}|{ht}|({cov}/{tot})|({cond_str})")
                else:
                    entries.append(f"{ln}|{ht}|({cov}/{tot})")
        if entries:
            results[_canonical_sig(sig)] = entries
    return results


# ---------------------------------------------------------------------------
# Markdown-header normalization (the recovery)
# ---------------------------------------------------------------------------

_HDR = re.compile(r'^[ \t]*[#>*`\-]*[ \t]*COVERAGE\s*:\s*(.+?)\s*$', re.IGNORECASE)


def normalize_headers(text):
    out = []
    for line in text.split("\n"):
        m = _HDR.match(line)
        if m:
            sig = re.sub(r'^[`*\s]+|[`*\s]+$', '', m.group(1))
            if "(" in sig and ("." in sig or ":" in sig):
                out.append("COVERAGE: " + sig)
                continue
        out.append(line)
    return "\n".join(out)


def recover(text):
    # Use the hardened permissive parser from reparse_logs: it locates COVERAGE
    # blocks regardless of leading markdown (### / ** / backticks), matches bold
    # answer markers like '**a.**', and tolerates decoration on the numeric
    # answers (see reparse_logs._answer_after). Strictly recovers MORE than the
    # local strict mirror, which only handled clean markdown headers + pure-int
    # fields. Sigs are canonicalised to match the merge keys. The local
    # parse_method_coverage / normalize_headers are kept for reference.
    return {_canonical_sig(s): e
            for s, e in _reparse.permissive_parse(text).items()}


# ---------------------------------------------------------------------------
# Log segmentation: response text per mutant
# ---------------------------------------------------------------------------

RESP_MARK = "📬 Response preview:"
CONTROL = re.compile(
    r'^(📨|📬|📊|🚀|🔧|📥|✓|⚠|\[ITERATION|Calling LLM|Parsed coverage|Popped |'
    r'No tool|Iterations:|Tool calls:|Execution path|ANALYSIS COMPLETE|'
    r'SUCCESS!|Mutation ID:|={10,})'
)
MUT_RE = re.compile(r'^Mutation ID:\s*(\S+)')


def segment_responses(path):
    """{mutation_id: concatenated response text} for one log."""
    segs = defaultdict(list)
    cur = None
    in_resp, buf = False, []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if in_resp:
                if CONTROL.match(line):
                    segs[cur].append("\n".join(buf))
                    in_resp, buf = False, []
                    # fall through: this control line may be a Mutation ID
                else:
                    buf.append(line)
                    continue
            mm = MUT_RE.match(line)
            if mm:
                cur = mm.group(1)
                continue
            idx = line.find(RESP_MARK)
            if idx != -1 and cur is not None:
                in_resp = True
                buf = [line[idx + len(RESP_MARK):].lstrip()]
        if in_resp and cur is not None:
            segs[cur].append("\n".join(buf))
    return {k: "\n".join(v) for k, v in segs.items()}


def filename_run_number(path):
    """The '<N>' from a '_run<N>_' segment in the log filename, or None.
    Works for both mutated ('..._run5_<model>.txt') and the new multi-run
    unmutated logs ('..._unmutated_run5_<model>.txt')."""
    m = re.search(r'_run(\d+)_', os.path.basename(path))
    return m.group(1) if m else None


def filename_run_key(path):
    n = filename_run_number(path)
    return f"{MODEL_SLUG}_run_{n}_method_coverage" if n is not None else None


def is_unmutated_log(path):
    return "_unmutated_" in os.path.basename(path)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def process_project(project, apply):
    gt_path = f"data/output/{project}_Method_Coverage_{MODEL_SLUG}.json"
    if not os.path.exists(gt_path):
        return None
    data = json.load(open(gt_path))
    by_id = {str(e.get("mutant_id", "")).replace("|", "_"): e
            for e in data if isinstance(e, dict)}
    known_run_keys = {k for e in data if isinstance(e, dict) for k in e
                    if re.match(rf'^{re.escape(MODEL_SLUG)}_run_\d+_method_coverage$', k)}
    # Except Lang, run0 and run1 are the SAME run (mis-named). So when a project
    # has a single GT run key, route ALL its run logs to it (Math run0+run1 ->
    # run_0; Cli/Csv run0 -> run_1). Lang keeps run_1/2/3 distinct (multiple GT
    # keys -> single_key None -> map by the log's own run number, run0 = junk).
    single_key = next(iter(known_run_keys)) if len(known_run_keys) == 1 else None

    stats = Counter()
    added_methods = 0
    touched = set()
    per_key = Counter()

    for path in sorted(glob.glob(f"{project}_results/*gemma*.txt")):
        unmut = is_unmutated_log(path)
        run_key = single_key or filename_run_key(path)
        if not unmut and run_key not in known_run_keys:
            stats["skip_log_foreign_run"] += 1
            continue
        for mid, text in segment_responses(path).items():
            rec = recover(text)
            if not rec:
                stats["seg_no_recovery"] += 1
                continue
            if unmut or mid.endswith("_unmutated"):
                version = mid[:-len("_unmutated")] if mid.endswith("_unmutated") else mid
                entry_id = f"{version}b"
                entry = by_id.get(entry_id.replace("|", "_"))
                if entry is None or f"{entry_id}_unmutated_method_coverage" not in entry:
                    stats["seg_unmapped"] += 1
                    continue
                # New multi-run unmutated logs carry a run number in the filename;
                # land on the run-keyed key (matching main.py). Legacy unmutated
                # logs (no run number) keep the old no-run key.
                run_n = filename_run_number(path)
                key = (f"{entry_id}_unmutated_{MODEL_SLUG}_run_{run_n}_method_coverage"
                       if run_n is not None
                       else f"{entry_id}_unmutated_{MODEL_SLUG}_method_coverage")
            else:
                entry = by_id.get(mid.replace("|", "_"))
                if entry is None:
                    stats["seg_unmapped"] += 1
                    continue
                key = run_key
            cov = entry.setdefault(key, {})
            if not isinstance(cov, dict):
                stats["seg_badkey"] += 1
                continue
            n_before = added_methods
            for sig, entries in rec.items():
                if sig not in cov:
                    cov[sig] = entries
                    added_methods += 1
                    per_key[key.replace(MODEL_SLUG, "<m>")] += 1
            if added_methods > n_before:
                touched.add(mid)
            stats["seg_recovered"] += 1

    if apply and added_methods:
        if not os.path.exists(gt_path + ".bak"):      # preserve the ORIGINAL backup
            shutil.copy2(gt_path, gt_path + ".bak")
        json.dump(data, open(gt_path, "w"), indent=2, ensure_ascii=False)

    return {"project": project, "added_methods": added_methods,
            "mutants_touched": len(touched), "stats": dict(stats),
            "per_key": dict(per_key), "gt_path": gt_path}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true",
                    help="back up each GT to <file>.bak and overwrite it.")
    args = ap.parse_args()

    grand = 0
    for project in PROJECTS:
        r = process_project(project, args.apply)
        if r is None:
            print(f"{project}: no GT file, skipped")
            continue
        grand += r["added_methods"]
        print(f"\n### {project}  (+{r['added_methods']} methods recovered into "
            f"{r['mutants_touched']} mutants)")
        for k, v in sorted(r["per_key"].items()):
            print(f"    {v:6d}  -> {k}")
        print(f"    segments: {r['stats']}")
        if args.apply and r["added_methods"]:
            print(f"    ✓ wrote {r['gt_path']}  (backup {r['gt_path']}.bak)")
    print(f"\nTOTAL methods recovered: {grand}")
    if not args.apply:
        print("(dry run — pass --apply to overwrite the GT files)")


if __name__ == "__main__":
    main()
