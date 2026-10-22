"""
reparse_logs.py — recover per-mutation method coverage from existing
experiment_log_*.txt files when the runtime parser missed COVERAGE blocks
(e.g. Qwen emitting `### COVERAGE:` markdown headers that the live regex
anchors couldn't match).

The script:
  1. Splits each log into per-mutation chunks (between 'Mutation ID:' markers).
  2. Extracts every LLM response inside each chunk ('Response preview:'
     sections), normalises Markdown noise (code fences, bold, ATX headers),
     and runs the same `_parse_method_coverage` parser used at runtime.
  3. **Default — merges into the aggregated per-(project, model) JSON** at
     `data/output/<Project>_Method_Coverage_<Model>.json`. For each mutant_id
     parsed from the log, the script REPLACES that mutant's existing
     method_coverage with the freshly parsed version (or APPENDS if the
     mutation is new). A reparse that yields ZERO coverage does NOT
     overwrite an existing non-empty record unless --replace-empty is given.
     Unmutated logs (`..._unmutated_run<N>_<Model>.txt`) are recognised too:
     their coverage lands on the matching `<Project>-<N>b` GT entry under the
     run-keyed `<id>b_unmutated_<Model>_run_<N>_method_coverage` key (mirroring
     main.py), never creating a new GT entry.
  4. Writes are atomic (sibling .tmp + rename).

Usage:
    # default — merge into data/output/Math_Method_Coverage_<Model>.json
    python reparse_logs.py Math_results/experiment_log_Math-16b_run1_Qwen-Qwen2.5-Coder-14B-Instruct.txt

    # whole directory — each log merges into its own aggregate JSON
    python reparse_logs.py Math_results/

    # preview only; print what would change without writing
    python reparse_logs.py Math_results/ --dry-run

    # sidecar mode: write '<log_stem>.reparsed.json' next to each log
    python reparse_logs.py Math_results/ --no-merge
    python reparse_logs.py log.txt --output out.json

The script reuses parsers from graph_nodes.py so the line-entry format
(`<line>|<hits>[|(cov/total)|(...)]`) matches the runtime exactly.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Reuse the runtime sig canonicaliser so reparsed keys match runtime keys.
# The runtime's strict COVERAGE parser is intentionally NOT imported — this
# script uses its own permissive parser below to recover blocks the runtime
# regex couldn't anchor on (Markdown headers, bullets, etc.).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from callgraph_tools import _canonical_sig  # noqa: E402


# ---------------------------------------------------------------------------
# Response extraction
# ---------------------------------------------------------------------------

# A response in a log starts with "📬 Response preview: " and continues until
# the next sentinel — be generous, the LLM text can contain almost anything.
_RESP_BEGIN = "📬 Response preview:"
_RESP_END_PATTERNS = (
    "📊 Tool history entries",
    "Tool requests:",
    "Executing 1 tool",
    "Executing 0 tool",
    "Calling LLM",
    "✗ ",
    "✓ Analysis marked complete",
    "Mutation ID:",
)


def iter_responses(chunk: str):
    """Yield each '📬 Response preview' body inside a mutation chunk."""
    i = 0
    n = len(chunk)
    while True:
        start = chunk.find(_RESP_BEGIN, i)
        if start == -1:
            return
        body_start = start + len(_RESP_BEGIN)
        # Find the nearest sentinel that ends this response.
        end = n
        for pat in _RESP_END_PATTERNS:
            j = chunk.find(pat, body_start)
            if j != -1 and j < end:
                end = j
        yield chunk[body_start:end]
        i = end


# ---------------------------------------------------------------------------
# Permissive parser
# ---------------------------------------------------------------------------
# Find COVERAGE / sig / a-e payload regardless of any leading decoration the
# LLM puts before the keyword on a line. Anything before COVERAGE and after
# the end of the (e) section is ignored — no markdown preprocessing needed.

# Locate every 'COVERAGE' token (no line anchor, no whitespace constraint).
# We deliberately match the bare word; preprocessing for code fences etc. is
# not needed any more because the parser ignores everything before COVERAGE.
_COV_TOKEN = re.compile(r"COVERAGE\b\s*:?\s*", re.IGNORECASE)

# The method signature on the COVERAGE header line — everything from the
# COVERAGE keyword up to end-of-line. We later strip wrapping markdown
# (back-ticks, ###, **, --).
_HEADER_TAIL = re.compile(r"[^\n]*")

# The (e) section runs from 'e.' to the next sentinel that ends the block:
# the start of the next COVERAGE, RETURN, DONE, or end of text.
_E_TERMINATOR = re.compile(
    r"(?im)(?:COVERAGE\b|RETURN\b|DONE\b)",
)

# Within (e), each row is four ints; non-numeric content is silently ignored.
_E_ROW = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$", re.MULTILINE)

# A 'X.' answer (X in a,b,c,d) is the contents from that letter+dot up to
# the next 'Y.' or 'e.' or end-of-block. We anchor only on the letter+dot,
# not requiring line start.
def _answer_after(block: str, letter: str) -> Optional[List[int]]:
    """Pull a comma/space-separated int list for answer letter (a|b|c|d).

    Permissive: the answer marker may appear anywhere — leading '#',
    '**', backticks, indentation are all fine. We read until the next
    answer letter, the next 'e.', a COVERAGE/RETURN/DONE keyword, or end.
    """
    # Find 'letter.' (followed by space or newline), case-insensitive,
    # anywhere in the block. Avoid matching letters embedded in words by
    # requiring a non-word char (or string start) before the letter.
    pat = re.compile(rf"(?:^|[^A-Za-z0-9_]){letter}\.\s*", re.IGNORECASE)
    m = pat.search(block)
    if not m:
        return None
    start = m.end()
    # Locate the nearest terminator following this answer.
    tail = block[start:]
    next_letter = re.search(r"(?im)(?:^|[^A-Za-z0-9_])([a-e])\.\s",
                            tail)
    next_keyword = re.search(r"(?i)(?:COVERAGE\b|RETURN\b|DONE\b)", tail)
    end = len(tail)
    for cand in (next_letter, next_keyword):
        if cand is not None:
            end = min(end, cand.start())
    # The schema puts each answer on ITS OWN LINE ("a. 1, 2, 3"). Bound the
    # payload to that line so trailing prose like "d. 2, 2\nThe method returns
    # 239..." can't leak '239' into the list and misalign the a-d arrays
    # (which produced cov>tot garbage). A bare "a." with the values on the next
    # line is rare; we accept dropping those over admitting bad data.
    nl = tail.find("\n")
    if nl != -1:
        end = min(end, nl)
    payload = tail[:end].strip()
    if not payload:
        return []
    # Harden against Ministral-style decoration on the numeric answers:
    #   **a.** 243, 246
    #   c. 0 (computeGershgorinCircles), 2 (findEigenvalues)
    #   d. **2 (computeGershgorinCircles), **2 (findEigenvalues)
    # The old token-split + int() choked on '**2' and on the parenthetical
    # method-name notes. Strip parenthetical annotations FIRST (so a stray
    # '(1/2)' can't leak its inner digits into the list), then pull the bare
    # integers regardless of any markdown fused to them.
    payload = re.sub(r"\([^)]*\)", " ", payload)
    return [int(x) for x in re.findall(r"\d+", payload)]


def _parse_e_rows(block: str) -> Dict[int, List[Tuple[int, int, int]]]:
    """Find 'e.' anywhere in the block; collect '<line> <id> <cov> <total>'
    rows until the next COVERAGE/RETURN/DONE."""
    m = re.search(r"(?:^|[^A-Za-z0-9_])e\.\s*", block, re.IGNORECASE)
    if not m:
        return {}
    tail = block[m.end():]
    term = _E_TERMINATOR.search(tail)
    section = tail[: term.start() if term else len(tail)]
    result: Dict[int, List[Tuple[int, int, int]]] = {}
    for ln, cid, cov, tot in _E_ROW.findall(section):
        result.setdefault(int(ln), []).append((int(cid), int(cov), int(tot)))
    return result


def _clean_sig(raw: str) -> str:
    """Strip wrapping decoration from a COVERAGE header tail and return just
    the bare signature."""
    s = raw.strip()
    # Drop trailing punctuation/markdown the LLM tacks on.
    s = s.rstrip(":#*` \t\r\n")
    # Drop leading code-fence / markdown.
    s = s.lstrip("`*_# \t")
    # If the LLM wrapped the sig in backticks, strip them.
    if s.startswith("`") and s.endswith("`"):
        s = s[1:-1].strip()
    return s


def permissive_parse(text: str, pad_branches: bool = False) -> Dict[str, List[str]]:
    """Find every COVERAGE block in text and return {sig: [entries]}.

    Block bounds: from the COVERAGE keyword up to the next COVERAGE (or end).
    Inside a block, only the portion from the COVERAGE header through the
    end of the (e) section is parsed; everything before COVERAGE and after
    the e-section terminator is ignored.

    pad_branches (GPT full-body quirk): in whole-method mode GPT routinely emits
    complete (a)/(b) lists but a TRUNCATED or abbreviated (c)/(d) — e.g. a/b with
    20 values, c with 4, d with 2. The default `n = min(a,b,c,d)` then collapses
    the block to 2 lines, silently dropping 18 executed lines. With pad_branches
    the executed-line count is taken from min(a,b) and any missing c/d entry is
    treated as a non-branching 0, so every executed line survives (branch
    annotation is only applied where c/d actually line up). Off by default to keep
    the CFG-mode reparse byte-identical.
    """
    results: Dict[str, List[str]] = {}

    # Find every COVERAGE occurrence; iterate pairwise to bound each block.
    heads = list(_COV_TOKEN.finditer(text))
    for i, head in enumerate(heads):
        # End of the sig line for THIS COVERAGE header (header_tail).
        sig_match = _HEADER_TAIL.match(text, head.end())
        if sig_match is None:
            continue
        sig_raw = sig_match.group(0)
        sig = _clean_sig(sig_raw)
        if not sig:
            continue

        # Block runs from end of this sig line to the next COVERAGE (or EOT).
        block_start = sig_match.end()
        block_end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        block = text[block_start:block_end]

        # Pull answers.
        lines = _answer_after(block, "a")
        hits = _answer_after(block, "b")
        totals = _answer_after(block, "c")
        covered = _answer_after(block, "d")
        if lines is None or hits is None or totals is None or covered is None:
            continue
        if pad_branches:
            # Keep every executed (a/b) line; fill missing branch counts with 0.
            n = min(len(lines), len(hits))
        else:
            n = min(len(lines), len(hits), len(totals), len(covered))
        if n == 0:
            continue
        conditions = _parse_e_rows(block)

        entries: List[str] = []
        for j in range(n):
            ln, ht = lines[j], hits[j]
            tot = totals[j] if j < len(totals) else 0
            cov = covered[j] if j < len(covered) else 0
            # Defence-in-depth: if the branch counts are incoherent (cov>tot,
            # or tot==0 already handled below), keep the line as executed but
            # discard the untrustworthy branch annotation rather than emit a
            # malformed '(cov/tot)' entry.
            if tot == 0 or cov > tot:
                entries.append(f"{ln}|{ht}")
            else:
                cond_list = conditions.get(ln, [])
                if cond_list:
                    cond_str = ", ".join(
                        f"{cid}:{cc}/{ct}" for cid, cc, ct in cond_list
                    )
                    entries.append(f"{ln}|{ht}|({cov}/{tot})|({cond_str})")
                else:
                    entries.append(f"{ln}|{ht}|({cov}/{tot})")
        if entries:
            results[sig] = entries
    return results


# ---------------------------------------------------------------------------
# Per-mutation parsing
# ---------------------------------------------------------------------------

_MUT_HEADER = re.compile(r"^Mutation ID:\s*(\S+)\s*$", re.MULTILINE)


def iter_mutations(log_text: str):
    """Yield (mutant_id, chunk_text) for each mutation block in a log.
    The chunk for mutation N runs from its 'Mutation ID:' line up to the next
    one (or end of file)."""
    matches = list(_MUT_HEADER.finditer(log_text))
    for i, m in enumerate(matches):
        mut_id = m.group(1).strip()
        chunk_start = m.end()
        chunk_end = matches[i + 1].start() if i + 1 < len(matches) else len(log_text)
        yield mut_id, log_text[chunk_start:chunk_end]


def parse_mutation(chunk: str, pad_branches: bool = False) -> Dict[str, List[str]]:
    """Aggregate every COVERAGE block found across every response in this
    mutation chunk. Uses the permissive parser: each block is the span from
    a COVERAGE keyword to the next COVERAGE, parsed only between COVERAGE
    and the end of the (e) section. Anything before COVERAGE (`### `, `**`,
    bullets, code fences) and anything after the (e) terminator is ignored.

    Later entries for the same method overwrite earlier ones (matches the
    runtime, where state['method_coverage'][sig] is last-write-wins).

    pad_branches is forwarded to permissive_parse (GPT full-body recovery)."""
    method_coverage: Dict[str, List[str]] = {}
    for response in iter_responses(chunk):
        for sig, entries in permissive_parse(response, pad_branches=pad_branches).items():
            method_coverage[_canonical_sig(sig)] = entries
    return method_coverage


# ---------------------------------------------------------------------------
# File-level driver
# ---------------------------------------------------------------------------

def reparse_log(log_path: Path, pad_branches: bool = False) -> List[Dict[str, object]]:
    """Reparse a single log into the runtime JSON shape (list of records)."""
    text = log_path.read_text(encoding="utf-8", errors="replace")
    records: List[Dict[str, object]] = []
    for mut_id, chunk in iter_mutations(text):
        cov = parse_mutation(chunk, pad_branches=pad_branches)
        # Mirror the runtime writer: always include the mutant_id, even if
        # method_coverage is empty (lets the eval pipeline see it as "tried
        # but produced nothing").
        records.append({
            "mutant_id": mut_id,
            "method_coverage": cov,
        })
    return records


_LOG_NAME_RE = re.compile(
    r"^experiment_log_(?P<project>[A-Za-z]+)-\d+b_run\d+_(?P<model>.+)$"
)

# Unmutated logs: experiment_log_<Project>-<N>b_unmutated_run<N>_<Model>.txt
# (the '_unmutated_' segment is what distinguishes them from mutated logs).
_UNMUT_LOG_NAME_RE = re.compile(
    r"^experiment_log_(?P<project>[A-Za-z]+)-(?P<bug>\d+)b_unmutated_run(?P<run>\d+)_(?P<model>.+)$"
)

# Per-mutant mutated logs (run_parallel.py --per-mutant): named by the
# underscore-form mutant id, e.g.
#   experiment_log_Csv-14_343_360_370_run0_gpt-4o-mini-fullbody.txt
# Distinguished from the per-project form ('<Proj>-NNb_run...') and the
# unmutated form ('<Proj>-NNb_unmutated_run...') by the '_' — not 'b' — right
# after the bug number. The greedy '.+' before '_run' anchors on the RIGHTMOST
# '_run<N>_', so model slugs that themselves contain digits/hyphens are safe.
_PERMUT_LOG_NAME_RE = re.compile(
    r"^experiment_log_(?P<project>[A-Za-z]+)-\d+_.+_run(?P<run>\d+)_(?P<model>.+)$"
)


def derive_target_path(log_path: Path, repo_root: Path) -> Optional[Path]:
    """Map a log filename to its aggregated coverage JSON.

        experiment_log_Math-16b_run1_Qwen-Qwen2.5-Coder-14B-Instruct.txt
        →  <repo_root>/data/output/Math_Method_Coverage_Qwen-Qwen2.5-Coder-14B-Instruct.json

    Returns None if the filename doesn't fit the convention (caller should
    fall back to writing a sidecar)."""
    m = _LOG_NAME_RE.match(log_path.stem)
    if not m:
        return None
    project = m.group("project")
    model = m.group("model")
    return repo_root / "data" / "output" / f"{project}_Method_Coverage_{model}.json"


def derive_unmutated_target(
    log_path: Path, repo_root: Path
) -> Optional[Tuple[Path, str, str, str]]:
    """Map an unmutated log filename to (aggregate JSON, entry_id, model, run).

        experiment_log_Csv-16b_unmutated_run5_google-gemma-3-12b-it.txt
        →  (.../data/output/Csv_Method_Coverage_google-gemma-3-12b-it.json,
            'Csv-16b', 'google-gemma-3-12b-it', '5')

    Unlike the mutated path, the coverage lands on the '<Project>-<N>b' GT entry
    under the run-keyed key (see _merge_unmutated), mirroring main.py. Returns
    None if the filename isn't an unmutated log."""
    m = _UNMUT_LOG_NAME_RE.match(log_path.stem)
    if not m:
        return None
    project, bug = m.group("project"), m.group("bug")
    model, run = m.group("model"), m.group("run")
    entry_id = f"{project}-{bug}b"
    target = repo_root / "data" / "output" / f"{project}_Method_Coverage_{model}.json"
    return target, entry_id, model, run


def derive_permutant_target(
    log_path: Path, repo_root: Path
) -> Optional[Tuple[Path, str, str]]:
    """Map a per-mutant mutated log filename to (aggregate JSON, model, run).

        experiment_log_Csv-14_343_360_370_run0_gpt-4o-mini-fullbody.txt
        →  (.../data/output/Csv_Method_Coverage_gpt-4o-mini-fullbody.json,
            'gpt-4o-mini-fullbody', '0')

    The coverage lands on the matching mutant_id record under the run-keyed key
    '<model>_run_<run>_method_coverage' (see _merge_run_keyed), mirroring main.py.
    Returns None if the filename isn't a per-mutant log."""
    m = _PERMUT_LOG_NAME_RE.match(log_path.stem)
    if not m:
        return None
    project, model, run = m.group("project"), m.group("model"), m.group("run")
    target = repo_root / "data" / "output" / f"{project}_Method_Coverage_{model}.json"
    return target, model, run


def default_output_path(log_path: Path, output_dir: Optional[Path]) -> Path:
    """Sidecar fallback: '<log_dir>/<log_stem>.reparsed.json' or, if
    --output-dir was given, '<output_dir>/<log_stem>.reparsed.json'. Used when
    --no-merge is in effect or the filename doesn't match the project/model
    convention."""
    out_dir = output_dir if output_dir is not None else log_path.parent
    return out_dir / f"{log_path.stem}.reparsed.json"


def _merge_records(
    target_records: List[Dict[str, object]],
    new_records: List[Dict[str, object]],
    replace_empty: bool = False,
) -> Tuple[List[Dict[str, object]], int, int, int]:
    """Merge `new_records` into `target_records` keyed on mutant_id.

    For each mutation produced from the log:
      - If method_coverage is non-empty, the matching record in target is
        REPLACED (mutation present) or APPENDED (mutation new).
      - If method_coverage is empty and the existing target record has
        non-empty coverage, the target is left untouched UNLESS replace_empty
        is True. (Default protects already-good data from being wiped when a
        reparse turns up nothing — e.g. a partially garbled log.)

    Returns (merged_list, n_replaced, n_appended, n_skipped_empty).
    """
    by_id: Dict[str, Dict[str, object]] = {}
    order: List[str] = []
    for r in target_records:
        mid = r.get("mutant_id")
        if mid is None:
            continue
        by_id[mid] = r
        order.append(mid)

    n_replaced = n_appended = n_skipped_empty = 0
    for r in new_records:
        mid = r["mutant_id"]
        new_cov = r["method_coverage"]
        if mid in by_id:
            existing_cov = by_id[mid].get("method_coverage") or {}
            if not new_cov and existing_cov and not replace_empty:
                n_skipped_empty += 1
                continue
            by_id[mid] = {"mutant_id": mid, "method_coverage": new_cov}
            n_replaced += 1
        else:
            by_id[mid] = {"mutant_id": mid, "method_coverage": new_cov}
            order.append(mid)
            n_appended += 1

    merged = [by_id[mid] for mid in order]
    return merged, n_replaced, n_appended, n_skipped_empty


def _load_target_records(target_path: Path) -> List[Dict[str, object]]:
    """Load the aggregate coverage JSON as a list of records, or [] if missing
    or unreadable (a warning is printed in the unreadable case)."""
    if target_path.exists():
        try:
            loaded = json.loads(target_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                return loaded
        except (json.JSONDecodeError, OSError) as e:
            print(f"  ! warning: could not read {target_path} ({e}); starting fresh")
    return []


def _atomic_write(path: Path, payload: str) -> None:
    """Write to a sibling .tmp file and rename — never leaves a half-written
    JSON behind if the process is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def process_one_merge(
    log_path: Path,
    target_path: Path,
    replace_empty: bool,
    dry_run: bool,
    pad_branches: bool = False,
) -> Tuple[int, int, int, int, int]:
    """Reparse `log_path` and merge into `target_path`.
    Returns (n_log_mutations, n_with_cov, n_replaced, n_appended, n_skipped_empty).
    """
    new_records = reparse_log(log_path, pad_branches=pad_branches)
    n_total = len(new_records)
    n_with_cov = sum(1 for r in new_records if r["method_coverage"])

    target_records = _load_target_records(target_path)

    merged, n_replaced, n_appended, n_skipped = _merge_records(
        target_records, new_records, replace_empty=replace_empty
    )
    if not dry_run:
        _atomic_write(target_path, json.dumps(merged, indent=2))
    return n_total, n_with_cov, n_replaced, n_appended, n_skipped


def _merge_unmutated(
    target_records: List[Dict[str, object]],
    entry_id: str,
    key: str,
    new_cov: Dict[str, List[str]],
    replace_empty: bool = False,
) -> str:
    """Set `key` -> `new_cov` on the GT record whose mutant_id == entry_id,
    in place. Mirrors main.py's unmutated writer (and _merge_records' empty
    protection). The GT entry must already exist (added by append_unmutated_gt.py);
    we never create one. Returns one of:
      'replaced'      — the run key existed and was overwritten
      'appended_key'  — the run key was new on an existing entry
      'skipped_empty' — reparse found nothing; existing non-empty key kept
      'no_entry'      — no GT record with that mutant_id (nothing written)
    """
    for r in target_records:
        if r.get("mutant_id") == entry_id:
            existing = r.get(key) or {}
            if not new_cov and existing and not replace_empty:
                return "skipped_empty"
            had = key in r
            r[key] = new_cov
            return "replaced" if had else "appended_key"
    return "no_entry"


def process_one_unmutated_merge(
    log_path: Path,
    target_path: Path,
    entry_id: str,
    key: str,
    replace_empty: bool,
    dry_run: bool,
    pad_branches: bool = False,
) -> Tuple[int, str]:
    """Reparse an unmutated log and merge its coverage onto the '<id>b' GT entry
    under `key`. Returns (n_methods_parsed, status) where status is from
    _merge_unmutated."""
    cov: Dict[str, List[str]] = {}
    for r in reparse_log(log_path, pad_branches=pad_branches):
        cov.update(r["method_coverage"])      # one chunk per unmutated log

    target_records = _load_target_records(target_path)
    status = _merge_unmutated(target_records, entry_id, key, cov, replace_empty)
    if not dry_run and status != "no_entry":
        _atomic_write(target_path, json.dumps(target_records, indent=2))
    return len(cov), status


def _merge_run_keyed(
    target_records: List[Dict[str, object]],
    key: str,
    new_records: List[Dict[str, object]],
    replace_empty: bool = False,
) -> Tuple[int, int, int]:
    """Set `key` -> method_coverage on each matching mutant_id record, in place.

    Mirrors main.py._append_to_ground_truth exactly: matches by mutant_id with
    pipes normalised to underscores (so 'Csv-14_343|360|370' in the GT matches
    'Csv-14_343_360_370' from the per-mutant log), writes the LLM coverage under
    the run-keyed key, and NEVER touches the GT 'method_coverage' field or creates
    a new record. Empty reparses don't clobber existing non-empty predictions
    unless replace_empty is set.

    Returns (n_set, n_skipped_empty, n_no_entry)."""
    by_norm: Dict[str, Dict[str, object]] = {}
    for r in target_records:
        mid = r.get("mutant_id")
        if isinstance(mid, str):
            by_norm[mid.replace("|", "_")] = r

    n_set = n_skip = n_no = 0
    for rec in new_records:
        norm = str(rec["mutant_id"]).replace("|", "_")
        new_cov = rec["method_coverage"]
        tgt = by_norm.get(norm)
        if tgt is None:
            n_no += 1
            continue
        existing = tgt.get(key) or {}
        if not new_cov:
            # Recovery only: never overwrite a good prediction with empty, and
            # never create an empty key where the runtime wrote none.
            if existing and replace_empty:
                tgt[key] = {}
                n_set += 1
            else:
                n_skip += 1
            continue
        tgt[key] = new_cov
        n_set += 1
    return n_set, n_skip, n_no


def process_one_permutant_merge(
    log_path: Path,
    target_path: Path,
    model: str,
    run: str,
    replace_empty: bool,
    dry_run: bool,
    pad_branches: bool,
) -> Tuple[int, int, str, int, int, int]:
    """Reparse a per-mutant log and merge its coverage under the run-keyed key.
    Returns (n_mutations, n_with_cov, key, n_set, n_skipped_empty, n_no_entry)."""
    new_records = reparse_log(log_path, pad_branches=pad_branches)
    n_total = len(new_records)
    n_with_cov = sum(1 for r in new_records if r["method_coverage"])
    key = f"{model}_run_{run}_method_coverage"

    target_records = _load_target_records(target_path)
    n_set, n_skip, n_no = _merge_run_keyed(
        target_records, key, new_records, replace_empty=replace_empty
    )
    if not dry_run and n_set > 0:
        _atomic_write(target_path, json.dumps(target_records, indent=2))
    return n_total, n_with_cov, key, n_set, n_skip, n_no


def process_permutant_group(
    logs: List[Path],
    target_path: Path,
    replace_empty: bool,
    dry_run: bool,
) -> Dict[str, int]:
    """Merge MANY per-mutant logs that all target the same aggregate JSON in a
    single load → merge-all → write. The per-log path would reload+rewrite the
    aggregate once per log; for Math (56 MB JSON, ~2k per-mutant logs per model)
    that is ~100 GB of IO. Here the file is read and written exactly once.

    Each log's run-key is derived from its own filename, so a group spanning
    several run numbers still lands each record under the right key. pad_branches
    is enabled for '-fullbody' models (GPT full-body truncated-c/d recovery)."""
    target_records = _load_target_records(target_path)
    by_norm: Dict[str, Dict[str, object]] = {}
    for r in target_records:
        mid = r.get("mutant_id")
        if isinstance(mid, str):
            by_norm[mid.replace("|", "_")] = r

    stats = {"logs": 0, "set": 0, "kept_existing": 0, "no_entry": 0,
             "with_cov": 0, "empty": 0, "empty_nocreate": 0}
    for lp in logs:
        m = _PERMUT_LOG_NAME_RE.match(lp.stem)
        if not m:
            continue
        model, run = m.group("model"), m.group("run")
        key = f"{model}_run_{run}_method_coverage"
        pad = model.endswith("-fullbody")
        stats["logs"] += 1
        for rec in reparse_log(lp, pad_branches=pad):
            new_cov = rec["method_coverage"]
            stats["with_cov" if new_cov else "empty"] += 1
            tgt = by_norm.get(str(rec["mutant_id"]).replace("|", "_"))
            if tgt is None:
                stats["no_entry"] += 1
                continue
            existing = tgt.get(key) or {}
            if not new_cov:
                # Recovery only: an empty reparse never overwrites a good
                # prediction, and never MANUFACTURES an empty key where the
                # runtime wrote none (main.py skips empty coverage). Inventing
                # empty keys would add phantom zero-recall points to the eval.
                if existing and replace_empty:
                    tgt[key] = {}
                    stats["set"] += 1
                elif existing:
                    stats["kept_existing"] += 1
                else:
                    stats["empty_nocreate"] += 1
                continue
            tgt[key] = new_cov
            stats["set"] += 1

    if not dry_run and stats["set"] > 0:
        _atomic_write(target_path, json.dumps(target_records, indent=2))
    return stats


def process_one_sidecar(log_path: Path, out_path: Path) -> Tuple[int, int]:
    """Original sidecar behaviour — write a standalone .reparsed.json."""
    records = reparse_log(log_path)
    _atomic_write(out_path, json.dumps(records, indent=2))
    n_total = len(records)
    n_with_cov = sum(1 for r in records if r["method_coverage"])
    return n_total, n_with_cov


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "input",
        type=Path,
        help="Single log file OR a directory of experiment_log_*.txt files.",
    )
    ap.add_argument(
        "--output",
        type=Path,
        help="Explicit output JSON path (single-file input only). "
             "When set, suppresses merge-into-aggregate behaviour.",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        help="Sidecar mode: write '<log_stem>.reparsed.json' into this "
             "directory instead of merging into the aggregated JSON.",
    )
    ap.add_argument(
        "--no-merge",
        action="store_true",
        help="Always write sidecar JSONs (default action when filename "
             "doesn't match the experiment_log_<Project>-NNb_run<N>_<Model> "
             "convention).",
    )
    ap.add_argument(
        "--replace-empty",
        action="store_true",
        help="Allow a reparse that produced ZERO coverage to overwrite an "
             "existing non-empty record in the aggregate. OFF by default — "
             "protects already-good data from being wiped by a noisy log.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute the merge and print what would change, but do not "
             "write any files.",
    )
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Root containing data/output/. Default: this script's directory.",
    )
    ap.add_argument(
        "--glob",
        default="experiment_log_*.txt",
        help="Glob for log files when input is a directory "
             "(default: experiment_log_*.txt).",
    )
    args = ap.parse_args()

    def handle_one(log_path: Path) -> None:
        # Explicit --output always wins; --no-merge or --output-dir forces sidecar.
        if args.output is not None:
            out_path = args.output
            n_total, n_cov = process_one_sidecar(log_path, out_path)
            print(f"{log_path.name}: {n_cov}/{n_total} mutations had coverage  →  {out_path} (sidecar)")
            return
        if args.no_merge or args.output_dir is not None:
            out_path = default_output_path(log_path, args.output_dir)
            n_total, n_cov = process_one_sidecar(log_path, out_path)
            print(f"{log_path.name}: {n_cov}/{n_total} had cov  →  {out_path} (sidecar)")
            return

        # Unmutated logs merge onto the '<id>b' GT entry under a run-keyed key,
        # so they need their own path (different mutant_id + key than mutated).
        um = derive_unmutated_target(log_path, args.repo_root)
        if um is not None:
            target, entry_id, model, run = um
            key = f"{entry_id}_unmutated_{model}_run_{run}_method_coverage"
            n_cov, status = process_one_unmutated_merge(
                log_path, target, entry_id, key, args.replace_empty, args.dry_run,
                pad_branches=model.endswith("-fullbody"),
            )
            verb = "would update" if args.dry_run else "→"
            note = "" if status != "no_entry" else "  (no GT entry; nothing written)"
            print(
                f"{log_path.name}: {n_cov} methods (unmutated run {run}, {status})  "
                f"{verb} {target.name}::{key}{note}"
            )
            return

        # Default: merge into the per-(project, model) aggregate JSON.
        target = derive_target_path(log_path, args.repo_root)
        if target is None:
            # Per-mutant log (run_parallel.py --per-mutant)? Merge under the
            # run-keyed key on the matching mutant_id, never touching the GT
            # 'method_coverage'. This is how full-body runs are logged.
            pm = derive_permutant_target(log_path, args.repo_root)
            if pm is not None:
                pm_target, model, run = pm
                n_total, n_cov, key, n_set, n_skip, n_no = process_one_permutant_merge(
                    log_path, pm_target, model, run, args.replace_empty, args.dry_run,
                    pad_branches=model.endswith("-fullbody"),
                )
                verb = "would update" if args.dry_run else "→"
                note = f"  ({n_no} mutant_id not in GT)" if n_no else ""
                print(
                    f"{log_path.name}: {n_cov}/{n_total} cov  "
                    f"({n_set} set, {n_skip} kept-existing)  "
                    f"{verb} {pm_target.name}::{key}{note}"
                )
                return

            out_path = default_output_path(log_path, args.output_dir)
            n_total, n_cov = process_one_sidecar(log_path, out_path)
            print(f"{log_path.name}: {n_cov}/{n_total} had cov  →  {out_path} "
                  f"(filename doesn't match merge convention; wrote sidecar)")
            return

        m_proj = _LOG_NAME_RE.match(log_path.stem)
        pad = bool(m_proj and m_proj.group("model").endswith("-fullbody"))
        n_total, n_cov, n_repl, n_app, n_skip = process_one_merge(
            log_path, target, args.replace_empty, args.dry_run, pad_branches=pad
        )
        verb = "would update" if args.dry_run else "→"
        print(
            f"{log_path.name}: {n_cov}/{n_total} cov  "
            f"({n_repl} replaced, {n_app} appended, {n_skip} kept-existing)  "
            f"{verb} {target.name}"
        )

    if args.input.is_dir():
        if args.output is not None:
            print("--output is only valid with a single-file input.", file=sys.stderr)
            return 2
        logs = sorted(args.input.glob(args.glob))
        if not logs:
            print(f"No logs matching {args.glob!r} in {args.input}", file=sys.stderr)
            return 1

        # Batch per-mutant logs by their target aggregate JSON so each (large)
        # file is loaded and written ONCE, not once per log. Unmutated and
        # per-project logs are unaffected (they don't match the per-mutant
        # pattern) and still flow through handle_one individually. Sidecar modes
        # (--no-merge / --output-dir / --output) keep the per-log path so each
        # log still gets its own .reparsed.json.
        sidecar_mode = args.no_merge or args.output_dir is not None
        groups: Dict[Path, List[Path]] = {}
        others: List[Path] = []
        for lp in logs:
            pm = None if sidecar_mode else derive_permutant_target(lp, args.repo_root)
            if pm is not None:
                groups.setdefault(pm[0], []).append(lp)
            else:
                others.append(lp)

        for target_path in sorted(groups):
            group = groups[target_path]
            st = process_permutant_group(
                group, target_path, args.replace_empty, args.dry_run
            )
            verb = "would update" if args.dry_run else "→"
            note = f"  ({st['no_entry']} mutant_id not in GT)" if st["no_entry"] else ""
            n_records = st["with_cov"] + st["empty"]
            print(
                f"[group] {len(group)} per-mutant logs  "
                f"{st['with_cov']}/{n_records} records w/ cov  "
                f"({st['set']} set, {st['kept_existing']} kept-existing, "
                f"{st['empty_nocreate']} empty-skipped)  "
                f"{verb} {target_path.name}{note}"
            )

        for lp in others:
            handle_one(lp)
    else:
        if not args.input.exists():
            print(f"No such file: {args.input}", file=sys.stderr)
            return 1
        handle_one(args.input)

    if args.dry_run:
        print("\n(dry-run — no files written)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
