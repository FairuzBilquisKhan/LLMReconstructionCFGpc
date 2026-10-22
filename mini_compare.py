"""mini-swe-agent (Qwen2.5-Coder-14B) vs CovReason-Qwen (V1/V2 matched runs) on Lang,
scored with the same metric functions, same GT (current Qwen Lang file), same (bug, mutant) ids.
mini-swe: one run per entry, full-line predictions, scored RAW (no expansion).
CovReason: the matched-run selections used in the paper tables (V1 raw, V2 expanded lines).
"""
import csv, json, os, sys
from collections import defaultdict
SP = "/tmp/claude-1000/-mnt-data-LLMReconstructionCFG/f2681a76-0093-47d3-aee2-166c89572460/scratchpad"
sys.path.insert(0, SP)
import per_run_score as prs          # chdirs to the repo; metric helpers
from analyze_failures import (entry_coverage_keys, run_recalls, method_confusion, method_names_bare,
                              line_set, branch_set, hit_accuracy)
from aggregate_mut import build_index_mut
from analyze_completed import make_filter

QWEN = "Qwen-Qwen2.5-Coder-14B-Instruct"
fl = lambda x: (lambda v: v if v == v else None)(float(x)) if x not in ("", None) else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def hm(p, r):
    return None if p is None or r is None else (0.0 if p + r == 0 else 2 * p * r / (p + r))


# ---- GT from the current Qwen Lang file
gt = {}
for e in json.load(open("data/output/Lang_Method_Coverage_Qwen-Qwen2.5-Coder-14B-Instruct.json")):
    src, gk, _ = entry_coverage_keys(e)
    gt[e["mutant_id"]] = (src, e.get(gk, {}))

# ---- mini-swe predictions scored like our runs
mini_rows = {}
for e in json.load(open("/mnt/data/miniSWEtask/MiniAgentMethodCoverage.json")):
    mid = e["mutant_id"]
    k = [x for x in e if x.startswith("mini-swe_method_coverage")]
    pred = e[k[0]] if k else {}
    pred = pred if isinstance(pred, dict) else {}
    src, g = gt[mid]
    rr = run_recalls(g, pred)
    mini_rows[mid] = {
        "source": src, "_empty": not method_names_bare(pred),
        "method_R": rr["method_recall"], "method_P": method_confusion(g, pred)["method_precision"],
        "line_R": rr["line_recall"], "line_P": prs.macro_precision(g, pred, line_set),
        "branch_R": rr["branch_recall"], "branch_P": prs.macro_precision(g, pred, branch_set),
        "bout_R": prs.branch_recall_out(g, pred), "bout_P": prs.macro_precision(g, pred, prs.branch_set_out),
        "hit_acc": hit_accuracy(g, pred),
    }

# ---- CovReason-Qwen matched selections (as in the paper tables)
def load(path, **flt):
    rows = [r for r in csv.DictReader(open(path)) if r["model"] == QWEN and all(r[k] == v for k, v in flt.items())]
    for r in rows:
        r["_empty"] = r["pred_empty"] == "True"
    return rows


def best_method(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["mutant_id"]].append(r)
    return {m: max(rs, key=lambda r: fl(r["raw_method_recall"]) if fl(r["raw_method_recall"]) is not None else -1.0)
            for m, rs in by.items()}


def ours(r, form):
    return {"_empty": r["_empty"], "method_R": fl(r["raw_method_recall"]), "method_P": fl(r["method_precision"]),
            "line_R": fl(r[f"{form}_line_recall"]), "line_P": fl(r[f"{form}_line_precision"]),
            "branch_R": fl(r["raw_branch_recall"]), "branch_P": fl(r["branch_precision"]),
            "bout_R": fl(r["branch_recall_out"]), "bout_P": fl(r["branch_precision_out"]),
            "hit_acc": fl(r[f"{form}_hit_acc"])}


unm = f"{SP}/per_run/Lang_per_run.csv"
sel = {
    ("unmutated", "V1"): {m: ours(r, "raw") for m, r in best_method(load(unm, variant="V1_fullbody", snapshot="pre_reparsefb")).items()},
    ("unmutated", "V2"): {r["mutant_id"]: ours(r, "exp") for r in load(unm, variant="V2_cfg", snapshot="current", run="unmutated")},
    ("mutated", "V2"): {m: ours(r, "exp") for m, r in best_method(load(f"{SP}/per_run_mut/Lang_all_current.csv", variant="V2_cfg")).items()},
}
idx = build_index_mut(True)
keep = make_filter(idx, "Lang", QWEN + "-fullbody")
pre = [r for r in load(f"{SP}/per_run_mut/Lang_all_pre_reparsefbbak.csv", variant="V1_fullbody") if keep(r["mutant_id"], r["run"])]
sel[("mutated", "V1")] = {m: ours(r, "raw") for m, r in best_method(pre).items()}

KEYS = [("method", "method_R", "method_P"), ("line", "line_R", "line_P"), ("branch", "branch_R", "branch_P"),
        ("branch out", "bout_R", "bout_P")]


def summ(rows):
    ne = [r for r in rows if not r["_empty"]]
    out = {"n": len(ne), "empty": len(rows) - len(ne)}
    for name, rk, pk in KEYS:
        R, P = mean([r[rk] for r in ne]), mean([r[pk] for r in ne])
        out[name] = (R, P, hm(P, R))
    out["hit_acc"] = mean([r["hit_acc"] for r in ne])
    return out


f2 = lambda x: "–" if x is None else f"{x:.2f}"
print("| Setting | Scope | System | n | empty | MR | MP | M F1 | LR | LP | L F1 | BR | BP | B F1 | BR out | BP out | B F1 out | Hit acc |")
print("|" + "---|" * 19)
res = {}
for src in ("unmutated", "mutated"):
    mids = [m for m, r in mini_rows.items() if r["source"] == src]
    paired = [m for m in mids if not mini_rows[m]["_empty"] and all(
        m in sel[(src, v)] and not sel[(src, v)][m]["_empty"] for v in ("V1", "V2"))]
    for scope, ids in (("each on mini's ids", mids), ("paired (all three non-empty)", paired)):
        for name, rows in (("mini-swe-agent", [mini_rows[m] for m in ids]),
                           ("CovReason V1", [sel[(src, "V1")][m] for m in ids if m in sel[(src, "V1")]]),
                           ("CovReason V2", [sel[(src, "V2")][m] for m in ids if m in sel[(src, "V2")]])):
            s = summ(rows); res[(src, scope, name)] = s
            cells = [c for k, _, _ in KEYS for c in s[k]]
            print(f"| {src} | {scope} | {name} | {s['n']} | {s['empty']} | " + " | ".join(f2(c) for c in cells) + f" | {f2(s['hit_acc'])} |")

# selection-bias check: CovReason V2 on mutants mini covered vs missed
for src in ("unmutated", "mutated"):
    allv2 = sel[(src, "V2")]
    cov = [r for m, r in allv2.items() if m in mini_rows]
    miss = [r for m, r in allv2.items() if m not in mini_rows]
    a, b = summ(cov), summ(miss)
    print(f"\nselection check ({src}): CovReason V2 on mini-covered ids n={a['n']}: MR {f2(a['method'][0])} LR {f2(a['line'][0])} BR {f2(a['branch'][0])}"
          f" | on ids mini never produced n={b['n']}: MR {f2(b['method'][0])} LR {f2(b['line'][0])} BR {f2(b['branch'][0])}")
