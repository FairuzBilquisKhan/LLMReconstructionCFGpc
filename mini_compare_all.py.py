"""mini-swe-agent (Qwen2.5-Coder-14B) vs CovReason-Qwen on UNMUTATED bugs, all five projects.
mini-swe predictions: outputs/{P}-n.json (root) + run1/ + run2/ ('buggy_coverage'); Lang from
MiniAgentMethodCoverage.json (single run). Selections: mini first run, and mini best-of-N by method
recall (our rule). CovReason: the matched-run selection of each Qwen row in table2_matched_runs.csv.
Same metric functions and GT (current Qwen file); paired = ids where all compared systems are non-empty.
"""
import csv, glob, json, os, sys
from collections import defaultdict
SP = "/tmp/claude-1000/-mnt-data-LLMReconstructionCFG/f2681a76-0093-47d3-aee2-166c89572460/scratchpad"
sys.path.insert(0, SP)
import per_run_score as prs
from analyze_failures import entry_coverage_keys, run_recalls, method_confusion, method_names_bare, line_set, branch_set, hit_accuracy
from completed_copy import build_index
from analyze_completed import make_filter

QWEN = "Qwen-Qwen2.5-Coder-14B-Instruct"
MINI = "/mnt/data/miniSWEtask"
PROJ = ["Lang", "Math", "Chart", "Cli", "Csv"]
fl = lambda x: (lambda v: v if v == v else None)(float(x)) if x not in ("", None) else None


def mean(xs):
    xs = [x for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else None


def hm(p, r):
    return None if p is None or r is None else (0.0 if p + r == 0 else 2 * p * r / (p + r))


def score(g, pred):
    pred = pred if isinstance(pred, dict) else {}
    rr = run_recalls(g, pred)
    return {"_empty": not method_names_bare(pred),
            "method_R": rr["method_recall"], "method_P": method_confusion(g, pred)["method_precision"],
            "line_R": rr["line_recall"], "line_P": prs.macro_precision(g, pred, line_set),
            "branch_R": rr["branch_recall"], "branch_P": prs.macro_precision(g, pred, branch_set),
            "bout_R": prs.branch_recall_out(g, pred), "bout_P": prs.macro_precision(g, pred, prs.branch_set_out),
            "hit_acc": hit_accuracy(g, pred)}


def ours(r, form):
    return {"_empty": r["pred_empty"] == "True", "method_R": fl(r["raw_method_recall"]), "method_P": fl(r["method_precision"]),
            "line_R": fl(r[f"{form}_line_recall"]), "line_P": fl(r[f"{form}_line_precision"]),
            "branch_R": fl(r["raw_branch_recall"]), "branch_P": fl(r["branch_precision"]),
            "bout_R": fl(r["branch_recall_out"]), "bout_P": fl(r["branch_precision_out"]), "hit_acc": fl(r[f"{form}_hit_acc"])}


def best(rows, key="raw_method_recall"):
    return max(rows, key=lambda r: (fl(r[key]) if isinstance(r[key], str) else r[key]) if (fl(r[key]) if isinstance(r[key], str) else r[key]) is not None else -1.0)


IDX_FIXED = build_index(True)


def covreason_selection(project, variant):
    """Rebuild the matched Qwen selection for (project, variant) from its arm string."""
    arm_row = [r for r in csv.DictReader(open(f"{SP}/table2_matched_runs.csv"))
               if r["model"] == "qwen" and r["project"] == project and r["variant"] == variant][0]
    arm, form = arm_row["arm"], ("exp" if arm_row["line_col"].endswith("exp") else "raw")
    snap = arm.split("/")[0] if "/" in arm else "current"
    a = arm.split("/")[-1].replace(" [pre-Aug]", "")
    rows = [r for r in csv.DictReader(open(f"{SP}/per_run/{project}_per_run.csv"))
            if r["model"] == QWEN and r["variant"] == variant and r["snapshot"] == snap]
    by = defaultdict(list)
    for r in rows:
        by[r["mutant_id"]].append(r)
    if a.startswith("run:"):
        lab = a[4:]
        sel = {m: [r for r in rs if r["run"] == lab][0] for m, rs in by.items() if any(r["run"] == lab for r in rs)}
    elif a.startswith("best_"):
        crit = {"best_method": "raw_method_recall", "best_line": "raw_line_recall", "best_branch": "raw_branch_recall"}[a]
        sel = {m: best(rs, crit) for m, rs in by.items()}
    elif a.startswith("copylogs_fixed_best") or a.startswith("completed"):
        keep = make_filter(IDX_FIXED, project, QWEN + ("-fullbody" if variant == "V1_fullbody" else ""))
        sel = {m: best(k) for m, rs in by.items() if (k := [r for r in rs if keep(m, r["run"])])}
    else:
        raise ValueError(f"unhandled arm {arm}")
    return {m: ours(r, form) for m, r in sel.items()}, arm


KEYS = [("method", "method_R", "method_P"), ("line", "line_R", "line_P"), ("branch", "branch_R", "branch_P"), ("branch out", "bout_R", "bout_P")]


def summ(rows):
    out = {"n": len(rows)}
    for name, rk, pk in KEYS:
        R, P = mean([r[rk] for r in rows]), mean([r[pk] for r in rows])
        out[name] = (R, P, hm(P, R))
    out["hit"] = mean([r["hit_acc"] for r in rows])
    return out


per_project = {}
for P in PROJ:
    gt = {}
    for e in json.load(open(f"data/output/{P}_Method_Coverage_{QWEN}.json")):
        s, gk, _ = entry_coverage_keys(e)
        if s == "unmutated":
            gt[e["mutant_id"]] = e.get(gk, {})
    runs = defaultdict(list)                       # "<P>-nb" -> [scored run, ...] in run order
    if P == "Lang":
        for e in json.load(open(f"{MINI}/MiniAgentMethodCoverage.json")):
            if e["mutant_id"].endswith("b") and e["mutant_id"] in gt:
                k = [x for x in e if x.startswith("mini-swe_method_coverage")]
                runs[e["mutant_id"]].append(score(gt[e["mutant_id"]], e[k[0]] if k else {}))
    else:
        for sub in ("", "run1/", "run2/"):
            for f in glob.glob(f"{MINI}/outputs/{sub}{P}-*.json"):
                d = json.load(open(f)); mid = d["project_bug_name"] + "b"
                if mid in gt:
                    runs[mid].append(score(gt[mid], d.get("buggy_coverage") or {}))
    mini_first = {m: rs[0] for m, rs in runs.items()}
    mini_best = {m: max(rs, key=lambda r: r["method_R"] if r["method_R"] == r["method_R"] else -1.0) for m, rs in runs.items()}
    v1, a1 = covreason_selection(P, "V1_fullbody")
    v2, a2 = covreason_selection(P, "V2_cfg")
    ids = [m for m in gt if m in mini_best and not mini_best[m]["_empty"] and not mini_first[m]["_empty"]
           and m in v1 and not v1[m]["_empty"] and m in v2 and not v2[m]["_empty"]]
    per_project[P] = {
        "counts": dict(bugs_gt=len(gt), mini_attempted=len(runs), mini_nonempty_best=sum(1 for r in mini_best.values() if not r["_empty"]),
                       runs_per_bug=round(mean([len(v) for v in runs.values()]) or 0, 2), paired=len(ids), arms=(a1, a2)),
        "mini-swe (first run)": summ([mini_first[m] for m in ids]),
        "mini-swe (best of N)": summ([mini_best[m] for m in ids]),
        "CovReason V1": summ([v1[m] for m in ids]),
        "CovReason V2": summ([v2[m] for m in ids]),
    }

f2 = lambda x: "–" if x is None else f"{x:.2f}"
print("Coverage per project:")
for P in PROJ:
    c = per_project[P]["counts"]
    print(f"  {P:5s}: our unmutated bugs {c['bugs_gt']}, mini attempted {c['mini_attempted']} (avg {c['runs_per_bug']} runs), "
          f"mini non-empty {c['mini_nonempty_best']}, paired {c['paired']} | CovReason arms V1={c['arms'][0]} V2={c['arms'][1]}")
SYS = ["mini-swe (first run)", "mini-swe (best of N)", "CovReason V1", "CovReason V2"]
print("\n| Project | n | System | M F1 | L F1 | B F1 | B F1 out | Hit acc |\n|---|---|---|---|---|---|---|---|")
for P in PROJ:
    for s in SYS:
        x = per_project[P][s]
        print(f"| {P} | {x['n']} | {s} | {f2(x['method'][2])} | {f2(x['line'][2])} | {f2(x['branch'][2])} | {f2(x['branch out'][2])} | {f2(x['hit'])} |")
print("\nAverage over the five projects (per-project means, then mean; F1 from the averaged P and R):")
print("| System | MR | MP | M F1 | LR | LP | L F1 | BR | BP | B F1 | BR out | BP out | B F1 out | Hit acc |\n|" + "---|" * 14)
avg_rows = []
for s in SYS:
    cells = []
    for name, _, _ in KEYS:
        R = mean([per_project[P][s][name][0] for P in PROJ]); Pp = mean([per_project[P][s][name][1] for P in PROJ])
        cells += [R, Pp, hm(Pp, R)]
    hit = mean([per_project[P][s]["hit"] for P in PROJ])
    avg_rows.append([s] + cells + [hit])
    print("| " + s + " | " + " | ".join(f2(c) for c in cells) + f" | {f2(hit)} |")
with open(f"{SP}/mini_vs_covreason_unmutated.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["system", "MR", "MP", "MF1", "LR", "LP", "LF1", "BR", "BP", "BF1", "BRout", "BPout", "BF1out", "hit_acc"])
    for r in avg_rows: w.writerow([r[0]] + [f2(c) for c in r[1:]])
