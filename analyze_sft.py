#!/usr/bin/env python3
"""analyze_sft.py — marker-level extraction + SFT-vs-baseline analyses.

Emits one tidy table (per predicted marker) and answers three questions from it:

  Q4  where the fine-tune regressed   -> paired per-mutant deltas, win/loss/tie
  Q3  what made prediction harder     -> miss rate by syntactic construct
  Q2  same pattern, different output  -> within-equivalence-class consistency

Q2's design: an equivalence class is (method signature, GT coverage vector). All
method-local facts are identical inside a class, so any variation in the model's
prediction must come from CONTEXT — accumulated tool history, pending stack, turn
index, known return values. Measuring within-class agreement therefore isolates
context sensitivity from method difficulty.

Scope follows confusion_matrix.py: only methods the model produced coverage for,
that resolve in GT, and whose body parses into CFG markers. One run per model
(lowest mutated run number) so repeat counts cannot skew the comparison.

Requires the tree-climber CFG server (markers + construct classification).

Usage
-----
    python analyze_sft.py --projects Csv                      # quick check
    python analyze_sft.py --projects Lang,Chart,Cli,Csv \\
        --out-dir data/output/analysis_sft
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import covTask
from analyze_failures import (
    RUN_KEY_RE, _find_gt, _gt_index, bare_method_name, gt_line_strs, line_set,
    INITIALIZER_NAMES,
)
from callgraph_tools import _bug_version_from_mutation_id
from cfg_blocks import BlockResolver

SFT = "navbench-gemma3-12b-sft"
BASE = "google-gemma-3-12b-it"

# '380|1|(1/2)|(0:1/2, 1:0/2)'  ->  line, hits, covered, total, per-condition
ENTRY = re.compile(r"^(\d+)\|(\d+)(?:\|\((\d+)/(\d+)\)\|\((.+)\))?$")


def is_mutated(k: str) -> bool:
    return RUN_KEY_RE.match(k) is not None and "_unmutated_" not in k


# The paired *_results_new / *_results_nav experiment: SFT is always run_1, the
# base run differs per project. Pinning is required — picking the lowest-numbered
# run selects SFT run_0 and base run_1, neither of which belongs to this pairing.
#
# 'run20' is a third arm, not part of that pairing: the BASE model re-run over
# the same mutants after the tool-layer overload fix (*_results_overload_fix
# logs, run_20 keys in the same Method_Coverage JSONs). It is opt-in via
# --with-run20 so the two-arm output stays byte-identical by default.
PINNED_RUN = {
    ("sft", "Chart"): 1, ("sft", "Cli"): 1, ("sft", "Csv"): 1, ("sft", "Lang"): 1,
    ("base", "Chart"): 2, ("base", "Cli"): 2, ("base", "Csv"): 2, ("base", "Lang"): 5,
    ("run20", "Chart"): 20, ("run20", "Cli"): 20,
    ("run20", "Csv"): 20, ("run20", "Lang"): 20,
}
ARM_MODEL = {"sft": SFT, "base": BASE, "run20": BASE}


def pick_run(path: Path, model: str = "", project: str = "",
             arm: str = "") -> Optional[str]:
    """Run key for this (arm, project) pair, pinned to the experiment."""
    run = PINNED_RUN.get((arm, project))
    if run is not None:
        return f"{model}_run_{run}_method_coverage"
    counts: Dict[str, int] = defaultdict(int)
    for rec in json.load(open(path)):
        for k, v in rec.items():
            if is_mutated(k) and isinstance(v, dict) and v:
                counts[k] += 1
    if not counts:
        return None
    return sorted(counts, key=lambda k: int(k.rsplit("_run_", 1)[1].split("_")[0]))[0]


def gt_conditions(entries: List[str]) -> Dict[int, Set[str]]:
    """{line: {condition_id}} from GT entries — the condition ids present."""
    out: Dict[int, Set[str]] = {}
    for e in entries or []:
        if not isinstance(e, str):
            continue
        m = ENTRY.match(e.strip())
        if not m:
            continue
        line, _hits, _cb, _tb, conds = m.groups()
        ids = set()
        if conds:
            ids = {c.strip().split(":")[0] for c in conds.split(",") if ":" in c}
        out[int(line)] = ids
    return out


def gt_hits(entries: List[str]) -> Dict[int, int]:
    out: Dict[int, int] = {}
    for e in entries or []:
        if not isinstance(e, str):
            continue
        m = ENTRY.match(e.strip())
        if m:
            out[int(m.group(1))] = int(m.group(2))
    return out


def _ints(strs) -> Set[int]:
    out = set()
    for s in strs:
        try:
            out.add(int(s))
        except (TypeError, ValueError):
            pass
    return out


def extract(project: str, arm: str, resolver: BlockResolver,
            rows: List[dict], stats: Dict[str, int]) -> None:
    model = ARM_MODEL[arm]
    path = Path(f"data/output/{project}_Method_Coverage_{model}.json")
    if not path.exists():
        print(f"  !! missing {path}", file=sys.stderr)
        return
    run_key = pick_run(path, model, project, arm)
    if not run_key:
        print(f"  !! no mutated run in {path.name}", file=sys.stderr)
        return
    print(f"  {project}/{arm}: using {run_key}", file=sys.stderr)

    for rec in json.load(open(path)):
        mid = rec.get("mutant_id", "")
        gt_cov = rec.get("method_coverage") or {}
        pred_cov = rec.get(run_key)
        if not gt_cov:
            continue
        # A run that produced NO coverage is a real outcome, not missing data --
        # 22.8% of SFT runs end that way. Dropping the record would score the
        # fine-tune only on the runs where its agent loop survived. Keep it: every
        # GT marker becomes an all-FN row, same as an unmentioned method.
        if not isinstance(pred_cov, dict):
            pred_cov = {}
        if not pred_cov:
            stats["blank_runs_kept"] += 1
        version = _bug_version_from_mutation_id(mid)
        by_canon, by_qual = _gt_index(gt_cov)

        # map predicted signatures onto GT signatures
        matched: Dict[str, Set[str]] = {}
        for psig, pentries in pred_cov.items():
            if not isinstance(pentries, list) or bare_method_name(psig) in INITIALIZER_NAMES:
                continue
            gsig = _find_gt(psig, by_canon, by_qual)
            if gsig is None:
                stats["pred_method_unmatched"] += 1
                continue
            b = matched.setdefault(gsig, set())
            for e in pentries:
                if isinstance(e, str):
                    b |= line_set(e)

        # Iterate ALL ground-truth methods, not just the ones the model chose to
        # cover. Scoring a model only on methods it mentioned rewards covering
        # less: a run that emits one easy method scores near-perfect recall.
        # Methods the model never mentioned contribute all-FN rows, which is the
        # honest denominator and makes the two models directly comparable.
        for gsig in gt_cov:
            if bare_method_name(gsig) in INITIALIZER_NAMES:
                continue
            pred_lines = matched.get(gsig, set())
            mentioned = gsig in matched
            tags = resolver.marker_tags(version, gsig, mid)
            if not tags:
                stats["method_no_markers"] += 1
                continue
            stats["methods_scored"] += 1
            stats["methods_mentioned"] += int(mentioned)
            gt_entries = gt_cov[gsig]
            E = _ints(gt_line_strs(gt_entries))          # executed markers
            P = _ints(pred_lines)                        # predicted markers
            conds = gt_conditions(gt_entries)
            hits = gt_hits(gt_entries)
            n_markers = len(tags)

            for line, tag in sorted(tags.items()):
                cond_ids = conds.get(line) or None
                _cls, construct = resolver.categorize_line(
                    version, gsig, mid, line, cond_ids)
                n_cond = len(cond_ids) if cond_ids else 0
                ex, pr = line in E, line in P
                rows.append({
                    "project": project,
                    "model": arm,
                    "mutant_id": mid,
                    "version": version,
                    "method": gsig,
                    "bare": bare_method_name(gsig),
                    "line": line,
                    "tag": tag,
                    "construct": construct,
                    "n_cond": n_cond,
                    "compound": int(n_cond > 1),
                    "hits": hits.get(line, 0),
                    "n_markers": n_markers,
                    "executed": int(ex),
                    "predicted": int(pr),
                    "correct": int(ex == pr),
                    "method_mentioned": int(mentioned),
                })


# ---------------------------------------------------------------------------
# analyses
# ---------------------------------------------------------------------------

def _prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else float("nan")
    r = tp / (tp + fn) if (tp + fn) else float("nan")
    f = 2 * p * r / (p + r) if (p == p and r == r and p + r) else float("nan")
    return p, r, f


def q4_paired(rows: List[dict]) -> None:
    """Per-mutant line-level recall for each model, then paired deltas."""
    agg: Dict[Tuple[str, str, str], Dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fn": 0, "fp": 0})
    for r in rows:
        k = (r["project"], r["mutant_id"], r["model"])
        c = agg[k]
        if r["executed"] and r["predicted"]:
            c["tp"] += 1
        elif r["executed"]:
            c["fn"] += 1
        elif r["predicted"]:
            c["fp"] += 1

    per_proj: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for (proj, mid, model), c in agg.items():
        if model != "sft":
            continue
        b = agg.get((proj, mid, "base"))
        if not b:
            continue
        rs = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else None
        rb = b["tp"] / (b["tp"] + b["fn"]) if (b["tp"] + b["fn"]) else None
        if rs is None or rb is None:
            continue
        per_proj[proj].append((rs, rb))

    print("\n" + "=" * 78)
    print("Q4  PAIRED PER-MUTANT MARKER RECALL  (same mutant, both models)")
    print("=" * 78)
    print(f"{'project':<8} {'n':>5} {'SFT':>7} {'base':>7} {'delta':>7} "
          f"{'win':>6} {'loss':>6} {'tie':>6}")
    print("-" * 78)
    for proj in sorted(per_proj):
        pairs = per_proj[proj]
        n = len(pairs)
        ms = sum(a for a, _ in pairs) / n
        mb = sum(b for _, b in pairs) / n
        win = sum(1 for a, b in pairs if a > b + 1e-9)
        loss = sum(1 for a, b in pairs if a < b - 1e-9)
        tie = n - win - loss
        print(f"{proj:<8} {n:>5} {ms:>7.4f} {mb:>7.4f} {ms-mb:>+7.4f} "
              f"{win:>6} {loss:>6} {tie:>6}")


def q3_constructs(rows: List[dict], min_n: int = 40) -> None:
    """Miss rate on EXECUTED markers (i.e. FN rate) by syntactic construct."""
    cells: Dict[Tuple[str, str], Dict[str, int]] = defaultdict(
        lambda: {"n": 0, "miss": 0})
    local: Dict[Tuple[str, str], Dict[str, int]] = defaultdict(
        lambda: {"n": 0, "miss": 0})
    for r in rows:
        if not r["executed"]:
            continue
        c = cells[(r["construct"], r["model"])]
        c["n"] += 1
        c["miss"] += (1 - r["predicted"])
        if int(r["method_mentioned"]):          # model DID fetch this method
            l = local[(r["construct"], r["model"])]
            l["n"] += 1
            l["miss"] += (1 - r["predicted"])

    has20 = any(m == "run20" for _, m in cells)
    constructs = sorted({c for c, _ in cells}, key=lambda c: -cells[(c, "sft")]["n"])
    width = 96 if has20 else 78
    print("\n" + "=" * width)
    print("Q3  MISS RATE ON EXECUTED MARKERS, BY CONSTRUCT   (lower = better)")
    if has20:
        print("     run20 = base model re-run after the tool-layer overload fix")
    print("=" * width)
    hdr = (f"{'construct':<20} {'n(sft)':>8} {'n(base)':>8} {'sft':>8} {'base':>8} "
           f"{'delta':>8}")
    if has20:
        hdr += f" {'n(run20)':>9} {'run20':>8} {'r20-base':>9}"
    print(hdr)
    print("-" * width)
    for con in constructs:
        s, b = cells.get((con, "sft")), cells.get((con, "base"))
        if not s or s["n"] < min_n:
            continue
        ms = s["miss"] / s["n"]
        mb = b["miss"] / b["n"] if b and b["n"] else float("nan")
        d = ms - mb if mb == mb else float("nan")
        arrow = "" if d != d else ("  worse" if d > 0.02 else ("  better" if d < -0.02 else ""))
        line = (f"{con:<20} {s['n']:>8} {(b['n'] if b else 0):>8} {ms:>8.3f} "
                f"{'     n/a' if mb != mb else f'{mb:>8.3f}'} "
                f"{'     n/a' if d != d else f'{d:>+8.3f}'}")
        if has20:
            r = cells.get((con, "run20"))
            mr = r["miss"] / r["n"] if r and r["n"] else float("nan")
            dr = mr - mb if (mr == mr and mb == mb) else float("nan")
            line += (f" {(r['n'] if r else 0):>9} "
                     f"{'     n/a' if mr != mr else f'{mr:>8.3f}'} "
                     f"{'      n/a' if dr != dr else f'{dr:>+9.3f}'}")
        print(line + arrow)

    print("\n  Same, restricted to methods the model actually fetched")
    print("  (isolates local prediction error from navigation failure):")
    hdr2 = f"    {'construct':<20} {'n(sft)':>8} {'sft':>8} {'base':>8} {'delta':>8}"
    if has20:
        hdr2 += f" {'n(run20)':>9} {'run20':>8} {'r20-base':>9}"
    print(hdr2)
    for con in constructs:
        s2, b2 = local.get((con, "sft")), local.get((con, "base"))
        if not s2 or s2["n"] < min_n:
            continue
        ms2 = s2["miss"] / s2["n"]
        mb2 = b2["miss"] / b2["n"] if b2 and b2["n"] else float("nan")
        d2 = ms2 - mb2 if mb2 == mb2 else float("nan")
        line2 = (f"    {con:<20} {s2['n']:>8} {ms2:>8.3f} "
                 f"{'     n/a' if mb2 != mb2 else f'{mb2:>8.3f}'} "
                 f"{'     n/a' if d2 != d2 else f'{d2:>+8.3f}'}")
        if has20:
            r2 = local.get((con, "run20"))
            mr2 = r2["miss"] / r2["n"] if r2 and r2["n"] else float("nan")
            dr2 = mr2 - mb2 if (mr2 == mr2 and mb2 == mb2) else float("nan")
            line2 += (f" {(r2['n'] if r2 else 0):>9} "
                      f"{'     n/a' if mr2 != mr2 else f'{mr2:>8.3f}'} "
                      f"{'      n/a' if dr2 != dr2 else f'{dr2:>+9.3f}'}")
        print(line2)

    # compound vs simple conditionals
    print("\n  compound vs simple conditional lines (fetched methods only):")
    arms_present = [a for a in ("sft", "base", "run20") if any(m == a for _, m in cells)]
    for label, want in (("simple  (1 cond)", 0), ("compound (>1)", 1)):
        for model in arms_present:
            sel = [r for r in rows
                   if r["executed"] and r["n_cond"] > 0 and r["compound"] == want
                   and r["model"] == model and int(r["method_mentioned"])]
            n = len(sel)
            miss = sum(1 - r["predicted"] for r in sel)
            if n:
                print(f"    {label:<18} {model:<5} n={n:>6}  miss={miss/n:.3f}")


def q2_consistency(rows: List[dict], min_members: int = 3) -> None:
    """Within-equivalence-class prediction agreement.

    Class = (method signature, GT executed-marker vector). Method-local facts are
    identical inside a class, so disagreement is context-driven.
    """
    # class -> model -> list of predicted-marker frozensets
    classes: Dict[Tuple[str, str, str], Dict[str, List[frozenset]]] = defaultdict(
        lambda: defaultdict(list))
    grouped: Dict[Tuple[str, str, str, str], Dict[str, Set[int]]] = defaultdict(
        lambda: {"E": set(), "P": set()})
    mentioned: Dict[Tuple[str, str, str, str], bool] = {}
    for r in rows:
        k = (r["project"], r["method"], r["mutant_id"], r["model"])
        mentioned[k] = bool(int(r["method_mentioned"]))
        if r["executed"]:
            grouped[k]["E"].add(r["line"])
        if r["predicted"]:
            grouped[k]["P"].add(r["line"])
    for (proj, method, _mid, model), d in grouped.items():
        # A model that never mentioned the method predicts the empty set, which
        # would score as perfectly "consistent". Only members the model actually
        # engaged with tell us anything about context sensitivity.
        if not mentioned[(proj, method, _mid, model)]:
            continue
        key = (proj, method, ",".join(map(str, sorted(d["E"]))))
        classes[key][model].append(frozenset(d["P"]))

    print("\n" + "=" * 78)
    print("Q2  WITHIN-CLASS CONSISTENCY  (identical method + identical GT coverage)")
    print("=" * 78)
    print(f"{'model':<6} {'classes':>9} {'members':>9} {'identical':>10} "
          f"{'mean pairwise Jaccard':>23}")
    print("-" * 78)
    for model in ("sft", "base"):
        n_cls = n_mem = n_same = 0
        jsum = jn = 0.0
        for key, per_model in classes.items():
            preds = per_model.get(model) or []
            if len(preds) < min_members:
                continue
            n_cls += 1
            n_mem += len(preds)
            if len({p for p in preds}) == 1:
                n_same += 1
            for i in range(len(preds)):
                for j in range(i + 1, len(preds)):
                    a, b = preds[i], preds[j]
                    u = len(a | b)
                    jsum += (len(a & b) / u) if u else 1.0
                    jn += 1
        if n_cls:
            print(f"{model:<6} {n_cls:>9} {n_mem:>9} {n_same/n_cls:>10.3f} "
                  f"{jsum/jn if jn else float('nan'):>23.3f}")
    print(f"\n  classes with >= {min_members} members. 'identical' = fraction of")
    print("  classes where every prediction was exactly the same marker set.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projects", default="Csv")
    ap.add_argument("--server", default=covTask.DEFAULT_SERVER)
    ap.add_argument("--out-dir", default="data/output/analysis_sft")
    ap.add_argument("--min-class", type=int, default=3)
    ap.add_argument("--with-run20", action="store_true",
                    help="add the post-overload-fix base re-run (run_20) as a "
                         "third arm in the Q3 construct table")
    args = ap.parse_args()
    arms = ["sft", "base"] + (["run20"] if args.with_run20 else [])

    # Fail fast: without the CFG server every method silently yields no markers
    # and the run ends with "no rows extracted" after a long, useless pass.
    import io
    from contextlib import redirect_stdout
    probe = "class _P { int f(int x){ if (x>0) { return 1; } return 0; } }"
    try:
        with redirect_stdout(io.StringIO()):
            ok = bool(covTask.fetch_cfg(probe, args.server))
    except (SystemExit, Exception):
        ok = False
    if not ok:
        print(f"tree-climber CFG server at {args.server} is not reachable.\n"
              f"Start it (single worker) before running this analysis:\n"
              f"  cd /mnt/data/tree-climber && "
              f"uv run -m uvicorn tree_climber.viz.app:app "
              f"--host 0.0.0.0 --port 8010", file=sys.stderr)
        return 2

    rows: List[dict] = []
    stats: Dict[str, int] = defaultdict(int)
    for proj in [p.strip() for p in args.projects.split(",") if p.strip()]:
        cg = f"data/raw/{proj}-all_methods.json"
        if not Path(cg).exists():
            print(f"!! no callgraph {cg}", file=sys.stderr)
            continue
        resolver = BlockResolver(cg, server=args.server)
        for arm in arms:
            extract(proj, arm, resolver, rows, stats)

    if not rows:
        print("no rows extracted", file=sys.stderr)
        return 1

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "markers.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\nmarker rows: {len(rows):,}  -> {csv_path}")
    print(f"extraction: {dict(stats)}")
    q4_paired(rows)
    q3_constructs(rows)
    q2_consistency(rows, args.min_class)
    return 0


if __name__ == "__main__":
    sys.exit(main())
