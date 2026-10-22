"""Generate the unmutated->mutated recall LaTeX table.

Per (model, project): each metric cell shows  unmut_mean $\\to$ mut_mean  (mean
recall over non-empty rows, expanded metrics, from recall_compare.csv), Delta =
mut-unmut, and % of mutants increased / decreased (POOLED, over all the project's
comparable mutants, from recall_vs_unmutated_by_model.csv).
"""
import csv, math
from pathlib import Path

MET = {"method": "method_recall", "line": "line_recall",
       "branch": "branch_recall", "hit": "hit_accuracy"}
ORDER = ["method", "line", "branch", "hit"]
A = Path("data/output/analysis")


def f(x):
    try:
        v = float(x); return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def means(stem):
    p = A / stem / "recall_compare.csv"
    if not p.exists():
        return None
    rows = list(csv.DictReader(open(p)))
    out = {}
    for src in ("mutated", "unmutated"):
        rs = [r for r in rows if r["source"] == src and r.get("pred_empty") != "True"]
        out[src] = {m: mean([f(r.get("exp_" + col)) for r in rs]) for m, col in MET.items()}
    return out


pct = {}
for r in csv.DictReader(open(A / "recall_vs_unmutated_by_model.csv")):
    pct[(r["project"], r["model"], r["metric"])] = (r["pooled_pct_up"], r["pooled_pct_down"])

MODELS = [("gpt", "gpt-4o-mini"), ("gemma", "google-gemma-3-12b-it"),
          ("qwen", "Qwen-Qwen2.5-Coder-14B-Instruct"),
          ("deepseek", "RedHatAI-DeepSeek-Coder-V2-Lite-Instruct-FP8"),
          ("ministral", "mistralai-Ministral-3-14B-Instruct-2512"),
          ("Codestral", "mistralai-Codestral-22B-v0.1")]
PROJECTS = ["Lang", "Math", "Cli", "Csv", "Gson"]


def num(x):
    return f"{x:.2f}" if x is not None else "--"


def arrow(u, m):
    if u is None and m is None:
        return "--"
    if u is None:
        return num(m)
    return f"{num(u)}$\\to${num(m)}"


def dlt(u, m):
    return f"{m - u:+.2f}" if (u is not None and m is not None) else "--"


lines = [
    r"\begin{tabular}{llcccccccccccccccc}",
    r"\toprule",
    r"\multirow{2}{*}{\textbf{LLM}} & \multirow{2}{*}{\textbf{Project}} & "
    r"\multicolumn{16}{c}{\textbf{Unmutated recall$\to$ Mutated recall}}\\",
    r" & & \textbf{Method} & \textbf{$\Delta$} & \textbf{\% inc} & \textbf{\% dec} & "
    r"\textbf{Line} & \textbf{$\Delta$} & \textbf{\% inc} & \textbf{\% dec} & "
    r"\textbf{Branch} & \textbf{$\Delta$} & \textbf{\% inc} & \textbf{\% dec} & "
    r"\textbf{Hit acc.} & \textbf{$\Delta$} & \textbf{\% inc} & \textbf{\% dec} \\",
    r"\midrule",
]

for disp, slug in MODELS:
    lines.append(r"\multirow{5}{*}{" + disp + "}")
    for proj in PROJECTS:
        mm = means(f"{proj}_Method_Coverage_{slug}")
        cells = []
        for met in ORDER:
            u = mm["unmutated"][met] if mm else None
            m = mm["mutated"][met] if mm else None
            inc, dec = pct.get((proj, slug, MET[met]), ("--", "--"))
            cells += [arrow(u, m), dlt(u, m), inc, dec]
        lines.append(f" & {proj} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")

lines[-1] = r"\bottomrule"
lines.append(r"\end{tabular}")

text = "\n".join(lines)
out = A / "unmut_vs_mut_table.tex"
out.write_text(text)
print(text)
print(f"\n% written to {out}")
