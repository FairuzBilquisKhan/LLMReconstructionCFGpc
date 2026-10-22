"""
build_paper_tables.py — assemble the six paper result tables (CSV) for the RQ
"to what extent does coverage divergence among behaviorally-equivalent mutants
affect the reliability of coverage-based reasoning?"

Sources (already on disk):
  data/output/analysis/<Proj>_Method_Coverage_<model>/failure_categories.csv
  data/output/analysis/<Proj>_Method_Coverage_<model>/mutator_failures.csv
  data/output/analysis/<Proj>_Method_Coverage_<model>/failure_points.csv
  data/raw/<proj>_mutation_info.json            (gt_covered / <model>_covered)
  data/output/<Proj>_Method_Coverage_<model>.json   (mutated + unmutated coverage)

Outputs (data/output/analysis/paper_tables/):
  T1_reliability.csv            recall per project x model x source (line/branch)
  T2_construct_divergence.csv   construct failure %, mutated vs unmutated, per model
  T3_mutator_failure.csv        failure % per mutation operator, per model
  T4_mutated_line_coverage.csv  % of mutated+covered lines each model predicts
  T5_divergence.csv             predicted-coverage divergence across equiv. mutants
  T6_failure_class.csv          missed-point composition (traceable/unresolved)
  master_failure_categories_long.csv, master_mutator_long.csv   (full long dumps)
"""

from __future__ import annotations

import csv
import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path

ANALYSIS = Path("data/output/analysis")
OUT = ANALYSIS / "paper_tables"

MODELS_FULL = [
    "gpt-4o-mini",
    "google-gemma-3-12b-it",
    "Qwen-Qwen2.5-Coder-14B-Instruct",
    "RedHatAI-DeepSeek-Coder-V2-Lite-Instruct-FP8",
    "mistralai-Codestral-22B-v0.1",
    "mistralai-Ministral-3-14B-Instruct-2512",
]
VENDORS = ("mistralai-", "RedHatAI-", "neuralmagic-", "google-", "codellama-", "Qwen-")


def pretty(full: str) -> str:
    for p in VENDORS:
        if full.startswith(p):
            return full[len(p):]
    return full


MODELS = [pretty(m) for m in MODELS_FULL]
KINDS = ("line", "branch")


def read_csv(path: Path) -> list:
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def discover():
    """(project, model_full) pairs that have failure_categories.csv."""
    pairs = []
    for d in sorted(ANALYSIS.glob("*_Method_Coverage_*")):
        if not (d / "failure_categories.csv").exists():
            continue
        m = re.match(r"(.+)_Method_Coverage_(.+)", d.name)
        if m:
            pairs.append((m.group(1), m.group(2)))
    return pairs


def f(x, d=2):
    return round(float(x), d)


# ---------------------------------------------------------------------------
# Long dumps + per-(project,model) loaders
# ---------------------------------------------------------------------------

def load_long():
    cats, muts, pts = [], [], []
    for proj, mf in discover():
        d = ANALYSIS / f"{proj}_Method_Coverage_{mf}"
        pm = {"project": proj, "model": pretty(mf)}
        for r in read_csv(d / "failure_categories.csv"):
            cats.append({**pm, **r})
        for r in read_csv(d / "mutator_failures.csv"):
            muts.append({**pm, **r})
        for r in read_csv(d / "failure_points.csv"):
            pts.append({**pm, **r})
    return cats, muts, pts


# ---------------------------------------------------------------------------
# T1 — reliability (recall) per project x model x source
# ---------------------------------------------------------------------------

def table1(cats):
    agg = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # (proj,model)->(src,kind)->[fail,total]
    for r in cats:
        key = (r["project"], r["model"])
        agg[key][(r["source"], r["failure_kind"])][0] += int(r["failures"])
        agg[key][(r["source"], r["failure_kind"])][1] += int(r["total"])
    rows = []
    for (proj, model), d in sorted(agg.items()):
        row = {"project": proj, "model": model}
        for src in ("mutated", "unmutated"):
            for kind in KINDS:
                fail, tot = d.get((src, kind), [0, 0])
                pre = f"{src[:3]}_{kind}"
                row[f"{pre}_total"] = tot
                row[f"{pre}_recall"] = f(100 * (tot - fail) / tot) if tot else ""
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# T2 — construct failure %, mutated vs unmutated, per model (pooled over projects)
# ---------------------------------------------------------------------------

def table2(cats):
    # (kind,category,model,source) -> [fail,total]
    agg = defaultdict(lambda: [0, 0])
    cells = set()
    for r in cats:
        k = (r["failure_kind"], r["category"], r["model"], r["source"])
        agg[k][0] += int(r["failures"])
        agg[k][1] += int(r["total"])
        cells.add((r["failure_kind"], r["category"]))
    rows = []
    for kind, cat in sorted(cells, key=lambda x: (x[0], x[1])):
        row = {"failure_kind": kind, "category": cat}
        for model in MODELS:
            mf, mt = agg.get((kind, cat, model, "mutated"), [0, 0])
            uf, ut = agg.get((kind, cat, model, "unmutated"), [0, 0])
            mp = 100 * mf / mt if mt else None
            up = 100 * uf / ut if ut else None
            row[f"{model}__mut%"] = f(mp) if mp is not None else ""
            row[f"{model}__unmut%"] = f(up) if up is not None else ""
            row[f"{model}__delta"] = f(mp - up) if (mp is not None and up is not None) else ""
        # pooled totals across models for context
        row["mut_total"] = sum(agg.get((kind, cat, m, "mutated"), [0, 0])[1] for m in MODELS)
        row["unmut_total"] = sum(agg.get((kind, cat, m, "unmutated"), [0, 0])[1] for m in MODELS)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# T3 — failure % per mutation operator, per model (pooled over projects)
# ---------------------------------------------------------------------------

def table3(muts):
    agg = defaultdict(lambda: [0, 0])   # (mutator,model,kind)->[fail,total]
    operators = set()
    for r in muts:
        if r["source"] != "mutated":
            continue
        agg[(r["mutator"], r["model"], r["failure_kind"])][0] += int(r["failures"])
        agg[(r["mutator"], r["model"], r["failure_kind"])][1] += int(r["total"])
        operators.add(r["mutator"])
    rows = []
    for op in sorted(operators):
        row = {"mutator": op}
        for model in MODELS:
            for kind in KINDS:
                fail, tot = agg.get((op, model, kind), [0, 0])
                row[f"{model}__{kind}%"] = f(100 * fail / tot) if tot else ""
        row["line_total"] = sum(agg.get((op, m, "line"), [0, 0])[1] for m in MODELS)
        row["branch_total"] = sum(agg.get((op, m, "branch"), [0, 0])[1] for m in MODELS)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# T4 — mutated+covered line capture by mutator x project (from mutation_info)
# ---------------------------------------------------------------------------

def table4():
    rows = []
    for proj in ("Lang", "Math", "Chart", "Cli", "Csv"):
        path = Path(f"data/raw/{proj}_mutation_info.json")
        if not path.exists():
            continue
        mi = json.load(open(path))
        agg = defaultdict(lambda: defaultdict(int))   # mutator -> {'n':, model:}
        for el in mi:
            for m in el["mutants"]:
                for mut in m["mutations"]:
                    if mut.get("gt_covered") != 1:
                        continue
                    op = mut.get("mutator", "")
                    agg[op]["n"] += 1
                    for model in MODELS:
                        agg[op][model] += int(mut.get(f"{model}_covered", 0))
        for op in sorted(agg):
            n = agg[op]["n"]
            row = {"project": proj, "mutator": op, "gt_covered_n": n}
            for model in MODELS:
                row[f"{model}__cov%"] = f(100 * agg[op][model] / n) if n else ""
            rows.append(row)
        # project total row
        tot = defaultdict(int)
        for op in agg:
            tot["n"] += agg[op]["n"]
            for model in MODELS:
                tot[model] += agg[op][model]
        trow = {"project": proj, "mutator": "ALL", "gt_covered_n": tot["n"]}
        for model in MODELS:
            trow[f"{model}__cov%"] = f(100 * tot[model] / tot["n"]) if tot["n"] else ""
        rows.append(trow)
    return rows


# ---------------------------------------------------------------------------
# T5 — predicted-coverage divergence across behaviorally-equivalent mutants
# ---------------------------------------------------------------------------

RUN_RE = re.compile(r"^(?P<model>.+)_run_\d+_method_coverage$")
UNMUT_SUFFIX = "_unmutated_method_coverage"


def _lines_by_method(cov: dict) -> dict:
    out = {}
    if not isinstance(cov, dict):
        return out
    for sig, entries in cov.items():
        s = set()
        for e in entries if isinstance(entries, list) else []:
            if isinstance(e, str):
                p = e.split("|", 1)[0].strip()
                if p.isdigit():
                    s.add(int(p))
        out[sig] = s
    return out


def _jaccard_dist(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return 1.0 - len(a & b) / len(a | b)


def table5(projects):
    rows = []
    for proj in projects:
        for mf in MODELS_FULL:
            path = Path(f"data/output/{proj}_Method_Coverage_{mf}.json")
            if not path.exists():
                continue
            data = json.load(open(path))
            # unmutated anchor per version: GT + predicted lines by method
            unmut = {}     # version -> (gt_by_method, pred_by_method)
            mutated = []   # (version, gt_by_method, pred_by_method)
            for e in data:
                mid = e.get("mutant_id", "")
                ugt = f"{mid}{UNMUT_SUFFIX}"
                if ugt in e:
                    version = re.sub(r"b$", "", mid)
                    pkey = f"{mid}_unmutated_{mf}_method_coverage"
                    unmut[version] = (_lines_by_method(e.get(ugt, {})),
                                      _lines_by_method(e.get(pkey, {})))
                else:
                    version = re.match(r"^([A-Za-z]+-\d+)", mid)
                    version = version.group(1) if version else ""
                    pred = {}
                    for k in e:
                        if RUN_RE.match(k):
                            for sig, lines in _lines_by_method(e[k]).items():
                                pred.setdefault(sig, set()).update(lines)
                    mutated.append((version, _lines_by_method(e.get("method_coverage", {})), pred))

            n_all = n_equiv = pred_changed_equiv = 0
            div_sum = 0.0
            gt_changed = 0
            for version, mgt, mpred in mutated:
                if version not in unmut:
                    continue
                ugt, upred = unmut[version]
                for sig, mgt_lines in mgt.items():
                    if sig not in ugt:
                        continue
                    n_all += 1
                    if mgt_lines != ugt[sig]:
                        gt_changed += 1
                        continue                      # not behaviorally equivalent
                    n_equiv += 1
                    pm, pu = mpred.get(sig, set()), upred.get(sig, set())
                    if pm != pu:
                        pred_changed_equiv += 1
                    div_sum += _jaccard_dist(pm, pu)
            rows.append({
                "project": proj, "model": pretty(mf),
                "n_method_pairs": n_all,
                "pct_gt_changed": f(100 * gt_changed / n_all) if n_all else "",
                "n_equivalent": n_equiv,
                "pct_pred_changed_equiv": f(100 * pred_changed_equiv / n_equiv) if n_equiv else "",
                "mean_jaccard_div_equiv": f(div_sum / n_equiv, 3) if n_equiv else "",
            })
    return rows


# ---------------------------------------------------------------------------
# T6 — missed-point composition by failure_class
# ---------------------------------------------------------------------------

def table6(pts):
    agg = defaultdict(lambda: defaultdict(int))   # (proj,model,source)->class->count
    for r in pts:
        agg[(r["project"], r["model"], r["source"])][r["failure_class"]] += 1
    classes = ["traceable", "body_unavailable", "unmapped_line"]
    rows = []
    for (proj, model, src), d in sorted(agg.items()):
        tot = sum(d.values())
        row = {"project": proj, "model": model, "source": src, "missed_total": tot}
        for c in classes:
            row[f"{c}%"] = f(100 * d.get(c, 0) / tot) if tot else ""
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------

def write(name, rows):
    if not rows:
        print(f"  (skip {name}: no rows)")
        return
    cols = list(rows[0].keys())
    for r in rows:                       # union of keys, stable
        for k in r:
            if k not in cols:
                cols.append(k)
    p = OUT / name
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {p}  ({len(rows)} rows, {len(cols)} cols)")


def main():
    import argparse
    global ANALYSIS
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-root", default="data/output/analysis",
                    help="per-model analysis CSVs to aggregate (e.g. "
                         "data/output/analysis_bestline for the line-recall best run).")
    ap.add_argument("--tag", default="",
                    help="suffix for output filenames, e.g. _bestline.")
    args = ap.parse_args()
    ANALYSIS = Path(args.analysis_root)      # discover()/load_long() read this
    tag = args.tag

    OUT.mkdir(parents=True, exist_ok=True)    # OUT stays .../analysis/paper_tables
    cats, muts, pts = load_long()
    projects = sorted({p for p, _ in discover()})
    print(f"analysis-root: {ANALYSIS} | tag: '{tag}' | projects:", projects)

    write(f"master_failure_categories_long{tag}.csv", cats)
    write(f"master_mutator_long{tag}.csv", muts)
    write(f"T1_reliability{tag}.csv", table1(cats))
    write(f"T2_construct_divergence{tag}.csv", table2(cats))
    write(f"T3_mutator_failure{tag}.csv", table3(muts))
    write(f"T6_failure_class{tag}.csv", table6(pts))
    if not tag:   # T4 (mutation_info) and T5 (coverage json) don't depend on best-run
        write("T4_mutated_line_coverage.csv", table4())
        write("T5_divergence.csv", table5(projects))


if __name__ == "__main__":
    main()
