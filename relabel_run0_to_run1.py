"""
relabel_run0_to_run1.py — the 'run0' label was an off-by-one (it is really run 1).
Re-parse each project's run0 logs and write the coverage under
`<model>_run_1_method_coverage`, then drop the old `<model>_run_0_method_coverage`.

Re-parsing (not just renaming) also recovers the audit's gaps and repairs the
partial live-writes: the run_1 value is the UNION of the freshly parsed coverage
and any existing run_0 coverage (fresh wins on shared methods), so nothing is
lost and dropped methods are restored.

Default projects: Cli, Csv, Gson (each has a single run). Lang is NOT included
here — its mutant entries already carry populated run_0..run_3, so renaming
would collide; pass it explicitly only once you've decided the mapping.
"""

import argparse
import glob
import json
import os
import re
import tempfile
from collections import defaultdict

from write_unmutated_from_logs import parse_log_coverage  # {sig: [entries]}

MODELS = [
    "gpt-4o-mini", "google-gemma-3-12b-it",
    "RedHatAI-DeepSeek-Coder-V2-Lite-Instruct-FP8",
    "Qwen-Qwen2.5-Coder-14B-Instruct",
    "mistralai-Ministral-3-14B-Instruct-2512",
]


def norm(mid: str) -> str:
    return (mid or "").replace("|", "_")


def atomic_write_json(path, data):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def index_run0_logs(results_dir: str, model: str):
    """{mid_norm: log_path} for run0 mutated logs of this model."""
    out = {}
    for p in glob.glob(os.path.join(results_dir, f"experiment_log_*_run0_{model}.txt")):
        b = os.path.basename(p)[len("experiment_log_"):-4]
        mid = b.split("_run0_")[0]
        out[norm(mid)] = p
    return out


def process(project: str, model: str, apply: bool):
    jpath = f"data/output/{project}_Method_Coverage_{model}.json"
    rdir = f"{project}_results"
    if not os.path.exists(jpath):
        return None
    data = json.load(open(jpath))
    by_id = {norm(e.get("mutant_id")): e for e in data if isinstance(e, dict)}
    logs = index_run0_logs(rdir, model)

    run0 = f"{model}_run_0_method_coverage"
    run1 = f"{model}_run_1_method_coverage"
    stats = defaultdict(int)

    # 1) entries: build run_1 from fresh-parse ∪ existing run_0, drop run_0
    for mid, entry in by_id.items():
        fresh = parse_log_coverage(logs[mid]) if mid in logs else {}
        old = entry.get(run0) if isinstance(entry.get(run0), dict) else {}
        merged = {**old, **fresh}
        if merged:
            entry[run1] = merged
            stats["written"] += 1
            if fresh and set(fresh) - set(old):
                stats["repaired_or_recovered"] += 1
        if run0 in entry:
            del entry[run0]
            stats["run0_dropped"] += 1

    # 2) run0 logs whose mutant has no GT entry (can't append — no GT)
    for mid in logs:
        if mid not in by_id:
            stats["log_no_gt_entry"] += 1

    if apply:
        atomic_write_json(jpath, data)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--projects", nargs="+", default=["Cli", "Csv", "Gson"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    grand = defaultdict(int)
    for project in args.projects:
        for model in args.models:
            st = process(project, model, args.apply)
            if st is None:
                continue
            print(f"{project:5s} {model[:30]:30s} "
                  f"run1_written={st['written']:4d} "
                  f"repaired/recovered={st['repaired_or_recovered']:4d} "
                  f"run0_dropped={st['run0_dropped']:4d} "
                  f"log_no_gt_entry={st['log_no_gt_entry']:3d}")
            for k, v in st.items():
                grand[k] += v
    print(f"\nTOTAL: {dict(grand)}  {'(written)' if args.apply else '(dry run)'}")


if __name__ == "__main__":
    main()
