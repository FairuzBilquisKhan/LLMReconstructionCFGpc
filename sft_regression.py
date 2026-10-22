#!/usr/bin/env python3
"""Q4 — where the fine-tune regressed, paired per mutant.

The decomposition that matters:
  UNCONDITIONAL  every executed mutant counts. A run that produced no coverage,
                 or whose prediction matched no GT method, captured nothing and
                 scores 0 (NaN -> 0). This is the end-to-end system number.
  CONDITIONAL    complete cases only: both models produced non-empty coverage
                 AND both metric values are defined. Isolates 'is the coverage
                 reasoning worse' from 'did the agent loop break'.

Delta, CI and p-value are always computed on the SAME set of paired rows, and
the SFT/base means are reported over that same set, so the CI brackets the delta.

Run keys are PINNED to the paired experiment (SFT run_1 vs base run_2/run_5) --
analyze_sft.pick_run takes the lowest-numbered run, which selects neither.

Reuses analyze_failures' scoring primitives so recall matches published numbers.
"""
import json, glob, os, re, csv

import numpy as np
from scipy import stats as sps

from analyze_failures import run_recalls, method_confusion

PAIRS = {"Chart": "run_2", "Cli": "run_2", "Csv": "run_2", "Lang": "run_5"}
SFT_KEY = "run_1"
SFT_MODEL = "navbench-gemma3-12b-sft"
BASE_MODEL = "google-gemma-3-12b-it"
METRICS = ["method_recall", "line_recall", "branch_recall"]


def executed_mutants(proj):
    """Mutant ids actually run by BOTH models, from the log inventory.

    Filename 'experiment_log_Chart-11_108_127_143_run1_...' encodes mutant id
    'Chart-11_108|127|143'.
    """
    def ids(d, pat):
        out = set()
        for f in glob.glob(f"{d}/experiment_log_*.txt"):
            b = os.path.basename(f)
            if pat not in b:
                continue
            core = re.sub(r"_run\d+_.*$", "", re.sub(r"^experiment_log_", "", b))
            parts = core.split("_")
            out.add(parts[0] + "_" + "|".join(parts[1:]) if len(parts) > 1 else parts[0])
        return out
    return ids(f"{proj}_results_nav", "navbench") & ids(f"{proj}_results_new", "google-gemma")


def load(proj, model, run):
    path = f"data/output/{proj}_Method_Coverage_{model}.json"
    key = f"{model}_{run}_method_coverage"
    gt, pred = {}, {}
    for rec in json.load(open(path)):
        mid = rec.get("mutant_id", "")
        if not mid:
            continue
        gt[mid] = rec.get("method_coverage") or {}
        p = rec.get(key)
        pred[mid] = p if isinstance(p, dict) else {}
    return gt, pred


def wilcoxon(d):
    d = np.asarray([x for x in d if abs(x) > 1e-12], dtype=float)
    if d.size < 10:
        return float("nan")
    return float(sps.wilcoxon(d, zero_method="wilcox").pvalue)


def boot_ci(d, iters=10000, seed=0):
    d = np.asarray(d, dtype=float)
    if d.size < 2 or np.allclose(d, d[0]):
        return float("nan"), float("nan")
    r = sps.bootstrap((d,), np.mean, n_resamples=iters, method="BCa",
                      random_state=seed, confidence_level=0.95)
    return float(r.confidence_interval.low), float(r.confidence_interval.high)


# ---------------------------------------------------------------- collect
rows = []
for proj, brun in PAIRS.items():
    keep = executed_mutants(proj)
    gt_s, pred_s = load(proj, SFT_MODEL, SFT_KEY)
    gt_b, pred_b = load(proj, BASE_MODEL, brun)
    for mid in sorted(keep & set(gt_s) & set(gt_b)):
        gt = gt_s[mid] or gt_b[mid]
        if not gt:
            continue
        ps, pb = pred_s.get(mid, {}), pred_b.get(mid, {})
        r = {"project": proj, "mutant_id": mid,
             "sft_empty": not ps, "base_empty": not pb}
        for tag, p in (("sft", ps), ("base", pb)):
            sc = run_recalls(gt, p) if p else {m: 0.0 for m in METRICS}
            mc = method_confusion(gt, p)
            for m in METRICS:
                r[f"{tag}_{m}"] = sc.get(m, float("nan"))
            r[f"{tag}_precision"] = mc["method_precision"]
            r[f"{tag}_f1"] = mc["method_f1"]
        rows.append(r)

n_sft_empty = sum(r["sft_empty"] for r in rows)
n_base_empty = sum(r["base_empty"] for r in rows)
print(f"paired mutants scored : {len(rows)}")
print(f"  SFT produced nothing : {n_sft_empty}")
print(f"  base produced nothing: {n_base_empty}")


def paired(sel, m, cond):
    """(sft_vals, base_vals, diffs) over rows where the pair is usable.

    cond=False  -> unconditional: undefined (NaN) means 'captured nothing' -> 0
    cond=True   -> complete cases only
    """
    a, b = [], []
    for r in sel:
        x, y = r[f"sft_{m}"], r[f"base_{m}"]
        if cond:
            if r["sft_empty"] or r["base_empty"] or x != x or y != y:
                continue
        else:
            x = 0.0 if x != x else x
            y = 0.0 if y != y else y
        a.append(x)
        b.append(y)
    return a, b, [x - y for x, y in zip(a, b)]


def table(title, note, cond):
    print("\n" + "=" * 104)
    print(title)
    print(f"  {note}")
    print("=" * 104)
    print(f"{'project':<8}{'metric':<8}{'n':>6}{'SFT':>9}{'base':>9}{'delta':>9}"
          f"{'95% CI (BCa)':>22}{'wilcoxon p':>12}{'win':>6}{'loss':>6}{'tie':>6}")
    print("-" * 104)
    out = []
    for proj in list(PAIRS) + ["ALL"]:
        sel = [r for r in rows if proj == "ALL" or r["project"] == proj]
        for m in METRICS:
            a, b, d = paired(sel, m, cond)
            if not d:
                continue
            lo, hi = boot_ci(d)
            p = wilcoxon(d)
            win = sum(1 for x in d if x > 1e-9)
            loss = sum(1 for x in d if x < -1e-9)
            ps = "  <1e-4" if p == p and p < 1e-4 else (f"{p:>8.4f}" if p == p else "     n/a")
            print(f"{proj:<8}{m.replace('_recall',''):<8}{len(d):>6}"
                  f"{np.mean(a):>9.4f}{np.mean(b):>9.4f}{np.mean(d):>+9.4f}"
                  f"{f'[{lo:+.4f}, {hi:+.4f}]':>22}{ps:>12}"
                  f"{win:>6}{loss:>6}{len(d)-win-loss:>6}")
            out.append({"scope": "conditional" if cond else "unconditional",
                        "project": proj, "metric": m, "n": len(d),
                        "sft": np.mean(a), "base": np.mean(b), "delta": np.mean(d),
                        "ci_lo": lo, "ci_hi": hi, "p": p,
                        "win": win, "loss": loss, "tie": len(d)-win-loss})
        print("-" * 104)
    return out


res = table("Q4a  UNCONDITIONAL — every executed mutant; nothing captured scores 0",
            "the end-to-end system number", cond=False)
res += table("Q4b  CONDITIONAL — complete cases; both models produced coverage",
             "isolates coverage reasoning from agent-loop failure", cond=True)

print("\n" + "=" * 104)
print("Q4c  DECOMPOSITION — end-to-end delta vs delta among runs that both produced")
print("=" * 104)
print(f"{'metric':<10}{'uncond delta':>15}{'cond delta':>14}{'gap explained by':>20}")
print(f"{'':<10}{'':>15}{'':>14}{'empty/blank runs':>20}")
print("-" * 104)
for m in METRICS:
    du = np.mean(paired(rows, m, False)[2])
    dc = np.mean(paired(rows, m, True)[2])
    print(f"{m.replace('_recall',''):<10}{du:>+15.4f}{dc:>+14.4f}{du-dc:>+20.4f}")

print("\n" + "=" * 104)
print("Q4d  WHAT THE 'SFT PRODUCED NOTHING' RUNS COST  (base scores on those mutants)")
print("=" * 104)
lost = [r for r in rows if r["sft_empty"] and not r["base_empty"]]
gain = [r for r in rows if r["base_empty"] and not r["sft_empty"]]
print(f"  SFT blank / base produced : {len(lost):4} mutants — base would have scored "
      f"method {np.nanmean([r['base_method_recall'] for r in lost]):.4f}, "
      f"line {np.nanmean([r['base_line_recall'] for r in lost]):.4f}, "
      f"branch {np.nanmean([r['base_branch_recall'] for r in lost]):.4f}")
if gain:
    print(f"  base blank / SFT produced : {len(gain):4} mutants — SFT scored "
          f"method {np.nanmean([r['sft_method_recall'] for r in gain]):.4f}, "
          f"line {np.nanmean([r['sft_line_recall'] for r in gain]):.4f}, "
          f"branch {np.nanmean([r['sft_branch_recall'] for r in gain]):.4f}")

print("\n" + "=" * 104)
print("Q4e  METHOD-LEVEL PRECISION / F1")
print("=" * 104)
print(f"{'project':<8}{'scope':<14}{'n':>6}{'SFT prec':>10}{'base prec':>11}"
      f"{'SFT F1':>9}{'base F1':>9}")
print("-" * 104)
for proj in list(PAIRS) + ["ALL"]:
    sel = [r for r in rows if proj == "ALL" or r["project"] == proj]
    for label, sub in (("unconditional", sel),
                       ("conditional", [r for r in sel if not r["sft_empty"]
                                        and not r["base_empty"]])):
        f = lambda k: np.nanmean([r[k] for r in sub]) if sub else float("nan")
        print(f"{proj:<8}{label:<14}{len(sub):>6}{f('sft_precision'):>10.4f}"
              f"{f('base_precision'):>11.4f}{f('sft_f1'):>9.4f}{f('base_f1'):>9.4f}")

out = "data/output/analysis_sft/q4_regression.csv"
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(res[0].keys()))
    w.writeheader()
    w.writerows(res)
print(f"\nwrote {out}")
