"""
write_unmutated_from_logs.py — recover unmutated-run LLM coverage from
`experiment_log_<entry_id>_unmutated_<model>.txt` logs and write it into the
model JSONs.

These runs logged fine but their live write was skipped (the GT entry didn't
exist yet → "mutant_id '<entry_id>' not found in ground truth — skipping
write"). Now that the unmutated GT is appended, this recovers the coverage with
the same parser the runtime/reparse uses and writes it under
`<entry_id>_unmutated_<model>_method_coverage`, matched on mutant_id == entry_id.

Default is a DRY RUN; pass --apply to write (atomic, per target JSON).
"""

import argparse
import glob
import json
import os
import re
from collections import defaultdict

from reparse_logs import iter_mutations, parse_mutation

# experiment_log_Cli-10b_unmutated_Qwen-Qwen2.5-Coder-14B-Instruct(.txt)
LOG_RE = re.compile(r"^experiment_log_(?P<entry>[A-Za-z]+-\d+b)_unmutated_(?P<model>.+)$")


def parse_log_coverage(path: str) -> dict:
    """Parse the unmutated log into {sig: [entries]} (last non-empty chunk)."""
    text = open(path, encoding="utf-8", errors="replace").read()
    cov: dict = {}
    for _mid, chunk in iter_mutations(text):
        c = parse_mutation(chunk)
        if c:
            cov = c
    return cov


def atomic_write_json(path: str, data) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dirs", nargs="+",
                    default=["Cli_results", "Csv_results", "Gson_results"])
    ap.add_argument("--model", default=None,
                    help="only process logs for this exact model slug "
                         "(e.g. mistralai-Codestral-22B-v0.1)")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    # group logs by the model JSON they target
    targets = defaultdict(list)             # json_path -> [(entry_id, model, log)]
    for d in args.results_dirs:
        for log in glob.glob(os.path.join(d, "experiment_log_*_unmutated_*.txt")):
            m = LOG_RE.match(os.path.splitext(os.path.basename(log))[0])
            if not m:
                continue
            entry_id, model = m.group("entry"), m.group("model")
            if args.model and model != args.model:
                continue
            project = entry_id.split("-")[0]
            jpath = f"data/output/{project}_Method_Coverage_{model}.json"
            targets[jpath].append((entry_id, model, log))

    grand = defaultdict(int)
    for jpath, items in sorted(targets.items()):
        if not os.path.exists(jpath):
            print(f"⚠ target missing: {jpath}  ({len(items)} logs) — skipped")
            grand["target_missing"] += len(items)
            continue
        data = json.load(open(jpath))
        by_id = {e.get("mutant_id"): e for e in data if isinstance(e, dict)}
        written = no_entry = empty = 0
        for entry_id, model, log in items:
            cov = parse_log_coverage(log)
            if not cov:
                empty += 1               # LLM produced no parseable COVERAGE
                continue
            if entry_id not in by_id:
                no_entry += 1            # real coverage but no GT entry (stranded)
                continue
            by_id[entry_id][f"{entry_id}_unmutated_{model}_method_coverage"] = cov
            written += 1
        grand["written"] += written
        grand["no_GT_entry"] += no_entry
        grand["empty_parse"] += empty
        print(f"{os.path.basename(jpath):62s} write={written:3d} "
              f"no_GT_entry={no_entry:3d} empty_parse={empty:3d} (logs={len(items)})")
        if args.apply and written:
            atomic_write_json(jpath, data)

    print(f"\nTOTAL: {dict(grand)}  {'(written)' if args.apply else '(dry run)'}")


if __name__ == "__main__":
    main()
