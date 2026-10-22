"""
token_stats.py — per (project, model) LLM token-usage stats from the run logs.

Each reconstruction run is one log file `<Proj>_results/experiment_log_<mid>_run<r>_<model>.txt`
containing one line per LLM call:
    📊 Tokens — Input: 2,635, Output: 137, total: 2,772
Input grows each iteration (accumulated history); Output is that call's
generation. Per run we sum Output and the per-call totals, take the peak Input,
and count calls (iterations). Then we average across the model's runs.

Output: data/output/analysis/token_stats.csv with, per (project, model):
  runs              log files with >=1 LLM call
  mean_iters        mean LLM calls per run
  mean_input_peak   mean of each run's largest Input (≈ final context size)
  mean_output       mean generated tokens per run (sum of Output)
  mean_total        mean summed per-call total tokens per run (cost proxy)
  total_output      grand total generated tokens
  total_tokens      grand total of per-call totals

  python token_stats.py
"""

from __future__ import annotations

import csv
import re
import subprocess
from collections import defaultdict
from pathlib import Path

PROJECTS = ["Lang", "Math", "Cli", "Csv", "Chart"]
OUT = Path("data/output/analysis/token_stats.csv")

TOKEN_RE = re.compile(r"Input:\s*([\d,]+).*?Output:\s*([\d,]+).*?total:\s*([\d,]+)")
# Mutated logs:   ..._run<N>_<model>.txt ; unmutated logs: ..._unmutated_<model>.txt
FNAME_RE = re.compile(r"_(run\d+|unmutated)_(.+)\.txt$")


def _int(s: str) -> int:
    return int(s.replace(",", ""))


def collect(project_dir: str):
    """Return {model: [per-run dict, ...]} for a project.

    A log file can batch MANY mutants (multiple `Mutation ID:` sections), so a
    "run" is one Mutation-ID section, NOT one file. We grep both the Mutation-ID
    lines and the token lines (grep preserves in-file order), then split each
    file's lines into per-mutant segments and aggregate tokens within each."""
    try:
        out = subprocess.run(
            ["grep", "-rHE", r"Mutation ID:|Input:.*Output:.*total:", project_dir],
            capture_output=True, text=True,
        ).stdout
    except FileNotFoundError:
        return {}

    by_path = defaultdict(list)            # path -> ordered list of content lines
    for line in out.splitlines():
        path, sep, rest = line.partition(":")   # path has no ':'
        if sep:
            by_path[path].append(rest)

    by_model = defaultdict(list)                     # (model, source) -> [runs]
    for path, lines in by_path.items():
        fm = FNAME_RE.search(Path(path).name)
        if not fm:
            continue
        source = "unmutated" if fm.group(1) == "unmutated" else "mutated"
        key = (fm.group(2), source)
        cur = None
        for content in lines:
            if "Mutation ID:" in content:
                cur = {"iters": 0, "input_peak": 0, "output": 0, "total": 0}
                by_model[key].append(cur)            # one run per mutant section
            else:
                m = TOKEN_RE.search(content)
                if m and cur is not None:            # token line within a run
                    i, o, t = _int(m.group(1)), _int(m.group(2)), _int(m.group(3))
                    cur["iters"] += 1
                    cur["input_peak"] = max(cur["input_peak"], i)
                    cur["output"] += o
                    cur["total"] += t
    return by_model


def main() -> None:
    rows = []
    for project in PROJECTS:
        pdir = f"{project}_results"
        if not Path(pdir).is_dir():
            print(f"  skip {project}: {pdir}/ missing")
            continue
        by_model = collect(pdir)
        for model, source in sorted(by_model):
            runs = by_model[(model, source)]
            n = len(runs)
            rows.append({
                "project": project,
                "model": model,
                "source": source,
                "runs": n,
                "mean_iters": round(sum(r["iters"] for r in runs) / n, 2),
                "mean_input_peak": round(sum(r["input_peak"] for r in runs) / n, 1),
                "mean_output": round(sum(r["output"] for r in runs) / n, 1),
                "mean_total": round(sum(r["total"] for r in runs) / n, 1),
                "total_output": sum(r["output"] for r in runs),
                "total_tokens": sum(r["total"] for r in runs),
            })
        print(f"{project}: {len(by_model)} models, "
              f"{sum(len(v) for v in by_model.values())} runs")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n✓ wrote {OUT}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
