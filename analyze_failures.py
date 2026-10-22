"""
analyze_failures.py — where the LLM struggles, as failure RATES, by construct
type and by mutation operator.

Pipeline (run in order):

  (1) EXPAND   Expand each marker-only LLM prediction to per-line coverage
               (expand_coverage). Block boundaries come from tree-climber's
               true markers when the method body resolves, else fall back to
               prediction-only boundaries.
  (2) RECALL   Recompute method / line / branch recall on the RAW vs EXPANDED
               predictions (same definitions as evaluation_recall.py), plus the
               method-set confusion counts (total / TP / FP / FN) and the
               precision + F1 they imply.
  (3) POINTS   Iterate the methods the LLM gave coverage for, find each in
               ground truth (signature match, qualified-name fallback), and for
               the found ones walk EVERY GT point (line + branch), flag whether
               it was missed, and locate its coverage block via tree-climber.
  (4) RATES    Aggregate two failure-rate tables:
                 - construct:  missed_points * 100 / total_points  per construct
                               (for / while / if / switch / ternary / ...)
                 - mutator:    missed * 100 / total  per mutation operator,
                               restricted to points that ARE a mutation site
                               (COR / STD / ROR / AOR / LVR / ORU), joined from
                               MiniAgentInput.json on mutant_id + FQN→file+line.

Denominator scope: only GT points of methods the LLM actually gave coverage for
(and that were found in GT) count. The construct rate additionally requires the
point to resolve to a tree-climber block; the mutator rate needs only the missed
flag. Distinct classes reported separately:
  body_unavailable  — matched GT method has no callgraph body (un-fetchable).
  unmapped_line     — body parsed, but no CFG block owns the line.
  traceable         — mapped to a block; this is where the construct lives.
  method_not_in_gt  — the LLM gave coverage for a method absent from GT.

Outputs under data/output/analysis/<stem>/:
  <stem>_expanded.json     expanded predictions (feed to evaluation_recall.py)
  recall_compare.csv       per (mutant, run): raw vs expanded recall, and
                           method_total/tp/fp/fn/precision/f1
  failure_points.csv       one row per missed point + construct + mutator
  failure_categories.csv   construct failure-rate table  (failures, total, pct)
  mutator_failures.csv     mutation-operator failure-rate table
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import covTask
from callgraph_tools import _bug_version_from_mutation_id, _canonical_sig
from cfg_blocks import BlockResolver
from expand_coverage import expand_run, parse_entry

# ---------------------------------------------------------------------------
# Recall metrics — faithful copy of evaluation_recall.py's definitions so the
# numbers here match that script's (bare-name matching, macro-average,
# one-directional recall = |GT ∩ LLM| / |GT|).
# ---------------------------------------------------------------------------

INITIALIZER_NAMES = {"<init>", "<clinit>"}
RUN_KEY_RE = re.compile(r"^(?P<model>.+)_run_(?P<run>\d+)_method_coverage$")
GT_KEY = "method_coverage"
COV_SUFFIX = "_method_coverage"
UNMUTATED_GT_SUFFIX = "_unmutated_method_coverage"

# --all matrix: projects x model slugs (LLM_MODEL with '/' -> '-').
PROJECTS = ["Csv", "Chart", "Cli", "Lang"]
"""
"RedHatAI-DeepSeek-Coder-V2-Lite-Instruct-FP8", "Qwen-Qwen2.5-Coder-14B-Instruct","mistralai-Codestral-22B-v0.1",
"gpt-4o-mini","google-gemma-3-12b-it","mistralai-Ministral-3-14B-Instruct-2512"
"navbench-gemma3-12b-sft", """

MODELS = ["google-gemma-3-12b-it"
]


def entry_version(mid: str) -> str:
    """Bug-version for a coverage entry: mutant id 'Lang-50_273|270' -> 'Lang-50';
    unmutated entry id 'Lang-50b' -> 'Lang-50'."""
    if re.match(r"^[A-Za-z]+-\d+b$", mid):
        return mid[:-1]
    return _bug_version_from_mutation_id(mid)


def entry_coverage_keys(entry: dict) -> Tuple[str, str, List[Tuple[str, str, str]]]:
    """Classify a coverage entry and locate its GT + prediction keys.

    Returns (source, gt_key, [(pred_key, model, run_label), ...]):
      mutated   entry: GT='method_coverage', preds '<model>_run_<N>_method_coverage'.
      unmutated entry: GT='<mid>_unmutated_method_coverage', preds
                       '<mid>_unmutated_<model>_run_<N>_method_coverage'.
                       Legacy preds without the '_run_<N>' segment are still read
                       (labelled run 'unmutated') so older coverage files load.
    """
    mid = entry.get("mutant_id", "")
    unmut_gt = f"{mid}{UNMUTATED_GT_SUFFIX}"
    if unmut_gt in entry:
        prefix = f"{mid}_unmutated_"
        # '<mid>_unmutated_<model>_run_<N>_method_coverage' (greedy model so the
        # trailing '_run_<N>' is the LAST one, mirroring RUN_KEY_RE).
        run_re = re.compile(
            rf"^{re.escape(prefix)}(?P<model>.+)_run_(?P<run>\d+){re.escape(COV_SUFFIX)}$"
        )
        runs = []
        for k in entry:
            if k == unmut_gt:
                continue
            m = run_re.match(k)
            if m:
                runs.append((k, m.group("model"), m.group("run")))
            elif k.startswith(prefix) and k.endswith(COV_SUFFIX):
                # Legacy unmutated pred key (no run number).
                model = k[len(prefix):-len(COV_SUFFIX)]
                if model:
                    runs.append((k, model, "unmutated"))
        return "unmutated", unmut_gt, runs

    runs = []
    for k in entry:
        m = RUN_KEY_RE.match(k)
        if m:
            runs.append((k, m.group("model"), m.group("run")))
    return "mutated", GT_KEY, runs


def bare_method_name(name: str) -> str:
    base = name.split("(", 1)[0].replace(":", ".")
    parts = [p for p in base.split(".") if p]
    return parts[-1] if parts else base


def method_names_bare(cov: dict) -> Set[str]:
    if not isinstance(cov, dict):
        return set()
    return {
        n for m in cov
        if (n := bare_method_name(m)) not in INITIALIZER_NAMES
    }


def line_set(entry: str) -> Set[str]:
    return {entry.split("|", 1)[0].strip()}


def branch_set(entry: str) -> Set[Tuple[str, str]]:
    parts = entry.split("|")
    line = parts[0].strip() if parts else ""
    out = set()
    if len(parts) >= 4:
        for cid in re.findall(r"(\d+)\s*:\s*\d+\s*/\s*\d+", parts[3]):
            out.add((line, cid))
    return out


def coverage_by_bare_name(cov: dict, sig_fn) -> Dict[str, set]:
    out: Dict[str, set] = {}
    if not isinstance(cov, dict):
        return out
    for method, entries in cov.items():
        name = bare_method_name(method)
        if name in INITIALIZER_NAMES or not isinstance(entries, list):
            continue
        bucket = out.setdefault(name, set())
        for e in entries:
            if isinstance(e, str):
                bucket |= sig_fn(e.strip())
    return out


def hits_by_bare_name(cov: dict) -> Dict[str, Dict[str, int]]:
    """{bare_method_name: {line: hit_count}} from 'line|hits|...' entries."""
    out: Dict[str, Dict[str, int]] = {}
    if not isinstance(cov, dict):
        return out
    for method, entries in cov.items():
        name = bare_method_name(method)
        if name in INITIALIZER_NAMES or not isinstance(entries, list):
            continue
        d = out.setdefault(name, {})
        for e in entries:
            if not isinstance(e, str):
                continue
            parts = e.split("|")
            if len(parts) >= 2:
                try:
                    d[parts[0].strip()] = int(parts[1].strip())
                except ValueError:
                    pass
    return out


def hit_accuracy(gt_cov: dict, pred_cov: dict) -> float:
    """Macro-avg over bare-name-matched methods of: among lines BOTH GT and the
    prediction mark executed, the fraction whose hit count matches GT. Isolates
    hit-count quality from line identification (a method with no line overlap is
    skipped → NaN, excluded by _mean). NaN if no method qualifies."""
    gt = hits_by_bare_name(gt_cov)
    pred = hits_by_bare_name(pred_cov)
    scores = []
    for name in set(gt) & set(pred):
        g, p = gt[name], pred[name]
        common = set(g) & set(p)
        if not common:
            continue
        scores.append(sum(1 for ln in common if g[ln] == p[ln]) / len(common))
    return sum(scores) / len(scores) if scores else float("nan")


def recall(gt: set, captured: set) -> float:
    if not gt:
        return float("nan")
    return len(gt & captured) / len(gt)


def matched_macro_recall(matched: Set[str], gt_by: Dict[str, set], llm_by: Dict[str, set]) -> float:
    scores = [recall(gt_by[n], llm_by.get(n, set())) for n in matched if gt_by.get(n)]
    return sum(scores) / len(scores) if scores else float("nan")


def run_recalls(gt_cov: dict, pred_cov: dict) -> Dict[str, float]:
    """method/line/branch recall for one prediction dict against ground truth."""
    gt_names = method_names_bare(gt_cov)
    pred_names = method_names_bare(pred_cov)
    matched = gt_names & pred_names
    return {
        "method_recall": recall(gt_names, pred_names),
        "line_recall": matched_macro_recall(
            matched, coverage_by_bare_name(gt_cov, line_set),
            coverage_by_bare_name(pred_cov, line_set),
        ),
        "branch_recall": matched_macro_recall(
            matched, coverage_by_bare_name(gt_cov, branch_set),
            coverage_by_bare_name(pred_cov, branch_set),
        ),
        "hit_accuracy": hit_accuracy(gt_cov, pred_cov),
    }


def method_confusion(gt_cov: dict, pred_cov: dict) -> Dict[str, float]:
    """Method-set confusion counts + precision/F1 for one prediction.

    Matching is the same bare-name matching `method_recall` uses, so
    tp / (tp + fn) reproduces that recall exactly; precision adds the other
    direction (methods the LLM claimed that GT never executed).

      method_total  |GT methods|      method_tp  |GT ∩ pred|
      method_fp     |pred - GT|       method_fn  |GT - pred|

    precision is NaN for an empty prediction and F1 is NaN when either side is
    (so blank runs are dropped by _mean instead of scoring 0), matching how
    `recall` returns NaN for empty GT. Initializers are excluded throughout.
    """
    gt_names = method_names_bare(gt_cov)
    pred_names = method_names_bare(pred_cov)
    tp = len(gt_names & pred_names)
    fp = len(pred_names - gt_names)
    fn = len(gt_names - pred_names)

    prec = tp / (tp + fp) if pred_names else float("nan")
    rec = tp / (tp + fn) if gt_names else float("nan")
    if prec != prec or rec != rec:                 # NaN on either side
        f1 = float("nan")
    elif prec + rec == 0:
        f1 = 0.0
    else:
        f1 = 2 * prec * rec / (prec + rec)

    return {
        "method_total": len(gt_names), "method_tp": tp,
        "method_fp": fp, "method_fn": fn,
        "method_precision": prec, "method_f1": f1,
    }


def fetchable_gt_names(resolver, version: str, mid: str, gt_cov: dict) -> Set[str]:
    """Bare GT method names the tool can actually fetch a body for.

    A name is fetchable if ANY of its full signatures resolves to a callgraph
    body. Un-fetchable names (mostly inner classes, e.g. 'Foo$Bar:baz') are
    exactly the 'body_unavailable' set — the LLM could never fetch their source,
    so it can never predict them. Scoping method_recall to this set removes the
    penalty for impossible-to-analyze methods. Reported ALONGSIDE the full-GT
    recall, never as a replacement.
    """
    names: Set[str] = set()
    for sig in gt_cov:
        n = bare_method_name(sig)
        if n in INITIALIZER_NAMES or n in names:
            continue
        if resolver.resolve_body(version, sig, mid) is not None:
            names.add(n)
    return names


# ---------------------------------------------------------------------------
# Ground-truth point iteration (all points, with a missed flag)
# ---------------------------------------------------------------------------

def count_malformed(cov: dict) -> int:
    """Count coverage entries that don't parse as 'line|hits[|...]' (LLM noise
    such as 'N/A' or an echoed 'LINE|HITS' header)."""
    n = 0
    for entries in (cov or {}).values():
        if not isinstance(entries, list):
            continue
        for e in entries:
            try:
                parse_entry(e)
            except (ValueError, AttributeError, TypeError):
                n += 1
    return n


def gt_line_strs(entries: List[str]) -> Set[str]:
    out: Set[str] = set()
    for e in entries:
        out |= line_set(e)
    return out


def gt_branches(entries: List[str]) -> Set[Tuple[str, str]]:
    out: Set[Tuple[str, str]] = set()
    for e in entries:
        out |= branch_set(e)
    return out


def _qual_name(sig: str) -> str:
    """Class-qualified method name, parameters stripped, lower-cased
    (e.g. 'a.b.C:foo(int)' -> 'a.b.c:foo'). Keeps the class, so methods of the
    same bare name on different classes stay distinct."""
    return sig.split("(", 1)[0].strip().lower()


def _gt_index(gt_cov: dict) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """Index GT method signatures for lookup: by canonical signature (exact),
    and by class-qualified name (params ignored) as a fallback. Initializers
    are excluded."""
    by_canon: Dict[str, str] = {}
    by_qual: Dict[str, List[str]] = defaultdict(list)
    for s, entries in gt_cov.items():
        if not isinstance(entries, list) or bare_method_name(s) in INITIALIZER_NAMES:
            continue
        by_canon[_canonical_sig(s)] = s
        by_qual[_qual_name(s)].append(s)
    return by_canon, by_qual


def _find_gt(pred_sig: str, by_canon: Dict[str, str], by_qual: Dict[str, List[str]]):
    """Find the GT signature corresponding to an LLM-predicted method, or None.
    Exact canonical match first; else a unique class-qualified-name match
    (robust to parameter-type formatting differences)."""
    g = by_canon.get(_canonical_sig(pred_sig))
    if g is not None:
        return g
    cands = by_qual.get(_qual_name(pred_sig))
    return cands[0] if cands and len(cands) == 1 else None


def collect_pred_points(gt_cov: dict, pred_cov: dict) -> Tuple[List[tuple], int]:
    """Prediction-driven point collection.

    Iterate the methods the LLM gave coverage for, find each in ground truth,
    and (for the found ones) emit every GT point of that method as
    (kind, gt_sig, line, cond_id, cond_ids_on_line, missed) — so the denominator
    is exactly the GT points of methods the LLM actually attempted. Predicted
    methods with no GT counterpart are only counted (returned `not_in_gt`).

    When several predicted keys map to one GT method, their predicted lines and
    branches are unioned, so a GT point counts once.
    """
    by_canon, by_qual = _gt_index(gt_cov)

    matched: Dict[str, Tuple[set, set]] = {}     # gt_sig -> (pred_lines, pred_branches)
    not_in_gt = 0
    for pred_sig, entries in pred_cov.items():
        if not isinstance(entries, list) or bare_method_name(pred_sig) in INITIALIZER_NAMES:
            continue
        gt_sig = _find_gt(pred_sig, by_canon, by_qual)
        if gt_sig is None:
            not_in_gt += 1
            continue
        pl, pb = matched.setdefault(gt_sig, (set(), set()))
        for e in entries:
            if isinstance(e, str):
                pl |= line_set(e)
                pb |= branch_set(e)

    points: List[tuple] = []
    for gt_sig, (pred_lines, pred_branches) in matched.items():
        gt_entries = gt_cov[gt_sig]
        g_lines = gt_line_strs(gt_entries)
        g_branches = gt_branches(gt_entries)
        cids_on_line: Dict[str, Set[str]] = defaultdict(set)
        for ln, cid in g_branches:
            cids_on_line[ln].add(cid)

        for ln in sorted(g_lines, key=lambda x: (len(x), x)):
            points.append(("line", gt_sig, ln, "",
                           frozenset(cids_on_line.get(ln, set())), ln not in pred_lines))
        for ln, cid in sorted(g_branches):
            points.append(("branch", gt_sig, ln, cid,
                           frozenset(cids_on_line.get(ln, set())), (ln, cid) not in pred_branches))
    return points, not_in_gt


# ---------------------------------------------------------------------------
# Mutator join (MiniAgentInput.json)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def fqn_to_path(sig: str) -> str:
    """Map a method signature to its Java source file path, matching
    MiniAgentInput.json's `target_file` (e.g.
    'org.apache.commons.lang.time.FastDateFormat:equals(java.lang.Object)'
    -> 'org/apache/commons/lang/time/FastDateFormat.java'). Inner classes
    'Outer$Inner' resolve to the outer file."""
    head = sig.split("(", 1)[0]
    cls = head.split(":", 1)[0] if ":" in head else head.rsplit(".", 1)[0]
    cls = cls.split("$", 1)[0]                       # outer class owns the file
    return cls.replace(".", "/") + ".java"


def load_mutator_index(path: str) -> Dict[Tuple[str, str, int], str]:
    """{(mutant_id_norm, target_file, line) -> mutator} from MiniAgentInput.json.
    mutant_id is normalised to underscores to match the coverage JSON."""
    idx: Dict[Tuple[str, str, int], str] = {}
    try:
        data = json.load(open(path))
    except (FileNotFoundError, json.JSONDecodeError) as e:
        #print(f"⚠ mutator index unavailable ({e}); skipping mutator analysis.")
        return idx
    for proj in data:
        for m in proj.get("mutants", []):
            mid = m.get("mutant_id", "").replace("|", "_")
            for mut in m.get("mutations", []):
                try:
                    ln = int(mut["line"])
                except (KeyError, ValueError, TypeError):
                    continue
                idx[(mid, mut.get("target_file", ""), ln)] = mut.get("mutator", "")
    #print(f"✓ Loaded mutator index: {len(idx)} mutation sites")
    return idx


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def preflight(server: str) -> None:
    """Fail fast with a clear message if tree-climber is not reachable."""
    try:
        covTask.fetch_cfg("class A { int f(){ return 1; } }", server)
    except SystemExit:
        raise SystemExit(
            f"tree-climber server not reachable at {server}. Start it with:\n"
            "  cd /mnt/data/tree-climber && "
            "uv run -m uvicorn tree_climber.viz.app:app --host 0.0.0.0 --port 8000"
        )


def analyze_model(resolver: BlockResolver, mut_index: dict, model_json: str,
                  out_root: str, max_mutants: Optional[int],
                  expand_with_markers: bool, sources: Set[str],
                  best_metric: str = "method", write_expanded: bool = True,
                  run_filter=None) -> List[dict]:
    """Analyze one model coverage JSON with a pre-built resolver + mutator index
    (so the callgraph is loaded once per project). Returns per-source recall
    summary rows for the combined --all table."""
    data = json.load(open(model_json))
    if max_mutants:
        data = data[:max_mutants]
    stem = Path(model_json).stem
    out_dir = Path(out_root) / stem
    out_dir.mkdir(parents=True, exist_ok=True)

    recall_rows: List[dict] = []
    failure_rows: List[dict] = []
    cls_counter: Counter = Counter()              # failure_class -> count (misses only)

    # construct rate: (kind, category) -> totals/fails + unique sites
    cat_total: Counter = Counter()
    cat_fail: Counter = Counter()
    cat_total_sites: Dict[tuple, set] = defaultdict(set)
    cat_fail_sites: Dict[tuple, set] = defaultdict(set)

    # mutator rate: (kind, mutator) -> totals/fails + unique sites
    mut_total: Counter = Counter()
    mut_fail: Counter = Counter()
    mut_total_sites: Dict[tuple, set] = defaultdict(set)
    mut_fail_sites: Dict[tuple, set] = defaultdict(set)

    expanded_data: List[dict] = []
    malformed_total = 0

    n = len(data)
    #print(f"Analyzing {n} mutants from {stem} ...")
    for i, entry in enumerate(data, 1):
        #if i % 50 == 0 or i == n:
            #print(f"  [{i}/{n}] cache: {len(resolver._cfg_cache)} methods parsed")
        mid = entry.get("mutant_id", "")
        mid_norm = mid.replace("|", "_")
        source, gt_key, runs = entry_coverage_keys(entry)
        if source not in sources:
            expanded_data.append(dict(entry))
            continue
        # Optional per-run filter (e.g. keep only runs that finished before the
        # iteration cap). Applied BEFORE best-of-N so the best is picked among
        # the kept runs. Entry drops out if no run survives.
        if run_filter is not None:
            runs = [r for r in runs if run_filter(mid, r[2])]
            if not runs:
                expanded_data.append(dict(entry))
                continue
        version = entry_version(mid)
        gt_cov = entry.get(gt_key, {})
        # Bare GT names the tool can actually fetch a body for (excludes the
        # 'body_unavailable' methods the LLM could never analyze). Used for the
        # honest fetchable-scoped method_recall reported next to the full one.
        fetch_names = fetchable_gt_names(resolver, version, mid, gt_cov)

        marker_fn = None
        if expand_with_markers:
            def marker_fn(sig, _v=version, _m=mid):
                return resolver.true_markers(_v, sig, _m)

        # For entries with multiple runs — mutated (e.g. Lang run_1/2/3) OR
        # unmutated (run_0/1/.. from run_parallel.py --unmutated --run-number N) —
        # score only the model's BEST run per entry (best-of-N) rather than
        # pooling/averaging every run. "Best" = highest method_recall
        # (method-coverage quality); ties keep the earliest run. Entries with a
        # single run are unaffected.
        if len(runs) > 1:
            _rk = f"{best_metric}_recall"       # method_recall / line_recall / branch_recall
            def _score(pk):
                v = run_recalls(gt_cov, entry[pk])[_rk]
                return v if v == v else -1.0   # nan (empty GT) -> -inf-ish
            runs = [max(runs, key=lambda r: _score(r[0]))]

        new_entry = dict(entry)
        for pred_key, model, run_label in runs:
            raw_pred = entry[pred_key]
            malformed_total += count_malformed(raw_pred)
            expanded_pred = expand_run(raw_pred, gt_cov, marker_fn=marker_fn)
            new_entry[pred_key] = expanded_pred

            # (2) recall raw vs expanded
            raw_r = run_recalls(gt_cov, raw_pred)
            exp_r = run_recalls(gt_cov, expanded_pred)
            recall_rows.append({
                "mutant_id": mid, "source": source, "model": model, "run": run_label,
                # empty = the model produced NO method coverage (no non-initializer
                # methods). Excluded from recall averages so a blank run doesn't
                # count as a 0 in the denominator. A non-empty but wrong prediction
                # (methods that miss GT) is NOT empty and still scores 0.
                "pred_empty": not method_names_bare(raw_pred),
                # Honest fetchable-scoped method recall: same numerator, but the
                # denominator drops methods with no callgraph body (un-fetchable).
                # (Expansion never changes the method SET, so raw == exp here.)
                "method_recall_fetchable": recall(
                    fetch_names, method_names_bare(raw_pred)
                ),
                # Method-set totals/TP/FP/FN/precision/F1. Unprefixed because
                # expansion only adds LINES inside already-predicted methods —
                # the method set (and so all of these) is identical raw vs exp.
                **method_confusion(gt_cov, raw_pred),
                **{f"raw_{k}": raw_r[k] for k in raw_r},
                **{f"exp_{k}": exp_r[k] for k in exp_r},
            })

            # (3) + (4) prediction-driven: only methods the LLM gave coverage
            # for AND found in GT contribute points (totals + failures).
            points, not_in_gt = collect_pred_points(gt_cov, expanded_pred)
            cls_counter["method_not_in_gt"] += not_in_gt
            for kind, sig, ln, cid, cids, missed in points:
                fclass, category = resolver.categorize_line(
                    version, sig, mid, int(ln), set(cids)
                )
                mutator = ""
                if mut_index:
                    mutator = mut_index.get((mid_norm, fqn_to_path(sig), int(ln)), "")

                site = (version, sig, ln)
                # Task 1 — construct rate on MUTATION-reached lines only: a
                # traceable point on a mutation site (mutator set), so the
                # construct breakdown mirrors the mutator breakdown (T3).
                if fclass == "traceable" and mutator:
                    ck = (source, kind, category)
                    cat_total[ck] += 1
                    cat_total_sites[ck].add(site)
                    if missed:
                        cat_fail[ck] += 1
                        cat_fail_sites[ck].add(site)

                # Task 2 — mutator rate (mutation sites only; no CFG needed)
                if mutator:
                    mk = (source, kind, mutator)
                    mut_total[mk] += 1
                    mut_total_sites[mk].add(site)
                    if missed:
                        mut_fail[mk] += 1
                        mut_fail_sites[mk].add(site)

                if missed:
                    cls_counter[fclass] += 1
                    failure_rows.append({
                        "mutant_id": mid, "source": source, "version": version,
                        "run": run_label, "method": sig, "line": ln, "cond_id": cid,
                        "failure_kind": kind, "failure_class": fclass,
                        "category": category, "mutator": mutator,
                    })
        expanded_data.append(new_entry)

    # ---- write outputs ----
    if write_expanded:
        json.dump(expanded_data, open(out_dir / f"{stem}_expanded.json", "w"), indent=2)
    _write_csv(out_dir / "recall_compare.csv", recall_rows)
    _write_csv(out_dir / "failure_points.csv", failure_rows)

    cat_rows = _rate_rows("category", cat_total, cat_fail, cat_total_sites, cat_fail_sites)
    mut_rows = _rate_rows("mutator", mut_total, mut_fail, mut_total_sites, mut_fail_sites)
    _write_csv(out_dir / "failure_categories.csv", cat_rows)
    _write_csv(out_dir / "mutator_failures.csv", mut_rows)

    _print_summary(recall_rows, cls_counter, cat_rows, mut_rows, out_dir, malformed_total)
    return _recall_summary(recall_rows)


def _recall_summary(recall_rows: List[dict]) -> List[dict]:
    """Per-source mean recall (for the combined cross-model summary)."""
    out = []
    for src in ("mutated", "unmutated"):
        rr = [r for r in recall_rows if r["source"] == src]
        if not rr:
            continue
        ne = [r for r in rr if not r.get("pred_empty")]   # exclude empty preds
        out.append({
            "source": src, "runs": len(ne), "empty": len(rr) - len(ne),
            "method_recall": round(_mean([r["raw_method_recall"] for r in ne]), 4),
            "method_recall_fetchable": round(
                _mean([r["method_recall_fetchable"] for r in ne]), 4),
            # Method precision/F1 are macro-averaged over runs, like the recalls
            # above; the counts are pooled sums (micro numbers can be derived
            # from them: micro_P = tp/(tp+fp), micro_R = tp/(tp+fn)).
            "method_precision": round(_mean([r["method_precision"] for r in ne]), 4),
            "method_f1": round(_mean([r["method_f1"] for r in ne]), 4),
            "method_total": sum(r["method_total"] for r in ne),
            "method_tp": sum(r["method_tp"] for r in ne),
            "method_fp": sum(r["method_fp"] for r in ne),
            "method_fn": sum(r["method_fn"] for r in ne),
            "line_recall_raw": round(_mean([r["raw_line_recall"] for r in ne]), 4),
            "line_recall_exp": round(_mean([r["exp_line_recall"] for r in ne]), 4),
            "branch_recall": round(_mean([r["raw_branch_recall"] for r in ne]), 4),
            # hit-count accuracy on the EXPANDED prediction (raw markers rarely
            # share line numbers with GT's full-line coverage; exp is meaningful).
            "hit_accuracy": round(_mean([r["exp_hit_accuracy"] for r in ne]), 4),
        })
    return out


def run_single(model_json: str, callgraph: str, server: str, out_root: str,
               mutator_json: str, max_mutants: Optional[int],
               expand_with_markers: bool, sources: Set[str]) -> None:
    """Analyze one model file (builds its own resolver + mutator index)."""
    preflight(server)
    resolver = BlockResolver(callgraph, server=server)
    mut_index = load_mutator_index(mutator_json) if mutator_json else {}
    analyze_model(resolver, mut_index, model_json, out_root, max_mutants,
                  expand_with_markers, sources)


def run_all(server: str, out_root: str, max_mutants: Optional[int],
            expand_with_markers: bool, sources: Set[str]) -> None:
    """Analyze every model in MODELS for every project in PROJECTS, reusing one
    resolver + mutator index per project. Writes a combined summary_all.csv."""
    preflight(server)
    summary: List[dict] = []
    for project in PROJECTS:
        callgraph = f"data/raw/{project}-all_methods.json"
        mutator_json = f"data/raw/{project}_mutation_info.json"
        if not Path(callgraph).exists():
            print(f"⚠ skip {project}: {callgraph} missing")
            continue
        resolver = BlockResolver(callgraph, server=server)
        mut_index = load_mutator_index(mutator_json) if Path(mutator_json).exists() else {}
        for slug in MODELS:
            model_json = f"data/output/{project}_Method_Coverage_{slug}.json"
            if not Path(model_json).exists():
                print(f"⚠ skip {project}/{slug}: {model_json} missing")
                continue
            print("\n" + "=" * 70 + f"\n### {project} / {slug}\n" + "=" * 70)
            # Same shared resolver across the three best-run criteria → the
            # tree-climber CFG cache is reused, so this is ~1x parsing cost.
            for metric in ("method", "line", "branch"):
                sub_root = out_root if metric == "method" else f"{out_root}_best{metric}"
                rows = analyze_model(resolver, mut_index, model_json, sub_root,
                                     max_mutants, expand_with_markers, sources,
                                     best_metric=metric,
                                     write_expanded=(metric == "method"))
                if metric == "method":
                    for r in rows:
                        summary.append({"project": project, "model": slug, **r})

    if summary:
        out = Path(out_root)
        out.mkdir(parents=True, exist_ok=True)
        _write_csv(out / "summary_all.csv", summary)
        #print(f"\n✓ combined summary: {out / 'summary_all.csv'}  ({len(summary)} rows)")


def _rate_rows(label: str, total: Counter, fail: Counter,
               total_sites: dict, fail_sites: dict) -> List[dict]:
    """Build failure-rate rows: source, failures, total, pct, + unique site
    counts. Sorted by total descending so the most-exercised constructs lead."""
    rows = []
    for key in sorted(total, key=lambda x: -total[x]):
        source, kind, name = key
        t = total[key]
        f = fail[key]
        rows.append({
            "source": source, "failure_kind": kind, label: name,
            "failures": f, "total": t,
            "pct": round(100.0 * f / t, 2) if t else 0.0,
            "failed_sites": len(fail_sites[key]),
            "total_sites": len(total_sites[key]),
        })
    return rows


def _write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    cols = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _mean(xs: List[float]) -> float:
    xs = [x for x in xs if isinstance(x, float) and math.isfinite(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def _print_summary(recall_rows, cls_counter, cat_rows, mut_rows, out_dir, malformed_total=0) -> None:
    print("\n" + "=" * 70)
    if malformed_total:
        print(f"NOTE: skipped {malformed_total} malformed predicted entries "
              f"(LLM noise such as 'N/A' / 'LINE|HITS').")

    present = [s for s in ("mutated", "unmutated")
               if any(r["source"] == s for r in recall_rows)]
    for src in present:
        rr = [r for r in recall_rows if r["source"] == src]
        ne = [r for r in rr if not r.get("pred_empty")]   # exclude empty preds
        cat_src = [r for r in cat_rows if r["source"] == src]
        mut_src = [r for r in mut_rows if r["source"] == src]
        print(f"\n#### {src.upper()}  ({len(ne)} runs, {len(rr) - len(ne)} empty "
              f"excluded) " + "#" * max(0, 28 - len(src)))
        print("RECALL (mean)")
        for metric in ("method_recall", "line_recall", "branch_recall", "hit_accuracy"):
            #raw = _mean([r[f"raw_{metric}"] for r in ne])
            exp = _mean([r[f"exp_{metric}"] for r in ne])
            print(f"  {metric:14s}  -> {exp:6.3f}  ")

        # Method-set quality: pooled counts + macro-averaged precision/F1
        # (recall repeated here so P/R/F1 read together).
        tp = sum(r["method_tp"] for r in ne)
        fp = sum(r["method_fp"] for r in ne)
        fn = sum(r["method_fn"] for r in ne)
        tot = sum(r["method_total"] for r in ne)
        print("METHODS (bare-name match; counts pooled, rates macro-avg)")
        print(f"  {'total':14s}  -> {tot:6d}")
        print(f"  {'TP':14s}  -> {tp:6d}")
        print(f"  {'FP':14s}  -> {fp:6d}")
        print(f"  {'FN':14s}  -> {fn:6d}")
        print(f"  {'precision':14s}  -> {_mean([r['method_precision'] for r in ne]):6.3f}")
        print(f"  {'recall':14s}  -> {_mean([r['raw_method_recall'] for r in ne]):6.3f}")
        print(f"  {'f1':14s}  -> {_mean([r['method_f1'] for r in ne]):6.3f}")
        #print("CONSTRUCT FAILURE RATE  (failures / total = pct%)")
        for kind in ("line", "branch"):
            rows = [r for r in cat_src if r["failure_kind"] == kind]
            #print(f"  --- {kind} ---")
            #for r in rows[:15]:
                #print(f"    {r['category']:22s} {r['failures']:7d} / {r['total']:7d} "
                      #f"= {r['pct']:5.1f}%")
        if mut_src:
            #print("MUTATOR FAILURE RATE  (at mutation sites)")
            for kind in ("line", "branch"):
                rows = [r for r in mut_src if r["failure_kind"] == kind]
                if not rows:
                    continue
                #print(f"  --- {kind} ---")
                #for r in rows:
                    #print(f"    {r['mutator']:8s} {r['failures']:6d} / {r['total']:6d} "
                          #f"= {r['pct']:5.1f}%")

    #print("\nFAILURE CLASSES (all sources; method_not_in_gt = LLM method absent from GT)")
    total = sum(cls_counter.values()) or 1
    #for cls, c in cls_counter.most_common():
        #print(f"  {cls:20s} {c:7d}  ({100*c/total:5.1f}%)")
    #print("=" * 70)
    #print(f"Outputs written to: {out_dir}/")



def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-json",
                    default="data/output/Csv_Method_Coverage_Qwen-Qwen2.5-Coder-14B-Instruct.json")
    ap.add_argument("--callgraph", default="data/raw/Csv-all_methods.json")
    ap.add_argument("--server", default=covTask.DEFAULT_SERVER)
    ap.add_argument("--out-root", default="data/output/analysis")
    ap.add_argument("--all", action="store_true",
                    help="Analyze every model in MODELS for both Math and Math "
                         "(ignores --model-json/--callgraph/--mutator-json; uses "
                         "data/raw/<P>-all_methods.json and <P>_mutation_info.json).")
    ap.add_argument("--mutator-json", default="data/raw/Lang_mutation_info.json",
                    help="for the mutator failure-rate join "
                         "(empty string to skip).")
    ap.add_argument("--max-mutants", type=int, default=None,
                    help="Limit entries for a quick smoke test.")
    ap.add_argument("--source", choices=["all", "mutated", "unmutated"], default="all",
                    help="Which coverage entries to analyze (default all). "
                         "Unmutated entries are the '<id>b' rows added by the "
                         "unmutated runs.")
    ap.add_argument("--no-marker-expand", action="store_true",
                    help="Expand using prediction boundaries only (skip tree-climber "
                         "true markers in step 1; faster, less accurate).")
    args = ap.parse_args()
    sources = {"mutated", "unmutated"} if args.source == "all" else {args.source}
    expand = not args.no_marker_expand
    if args.all:
        run_all(args.server, args.out_root, args.max_mutants, expand, sources)
    else:
        run_single(args.model_json, args.callgraph, args.server, args.out_root,
                   args.mutator_json, args.max_mutants, expand, sources)


if __name__ == "__main__":
    main()
