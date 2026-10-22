"""
append_unmutated_gt.py — append the (filtered+converted) unmutated method
coverage as ground-truth entries into each model's coverage JSON.

For every bug that has a bug-level method_coverage dict, an entry is upserted
into each model list:

    { "mutant_id": "<project>-<N>b",
      "<project>-<N>b_unmutated_method_coverage": { <method>: [...], ... } }

mutant_id == entry_id is the key main.py's --unmutated append matches on, so the
LLM's later "<entry_id>_unmutated_<model>_method_coverage" lands in the same
entry. Bugs WITHOUT a bug-level method_coverage (e.g. Math's '5_mutant_coverage',
whose coverage is nested under mutants[]) are skipped — those are mutants, not
the unmutated version. Idempotent (re-running updates the GT key) and atomic.

Usage:
  python append_unmutated_gt.py                              # Lang defaults
  python append_unmutated_gt.py <filtered.json> --models a.json b.json ...
"""

import argparse
import json
import os
import tempfile

LANG_FILTERED = "data/raw/Lang_unmutated_method_coverage_filtered.json"
LANG_MODELS = [
    "data/output/Lang_Method_Coverage_google-gemma-3-12b-it.json",
    "data/output/Lang_Method_Coverage_mistralai-Ministral-3-14B-Instruct-2512.json",
    "data/output/Lang_Method_Coverage_Qwen-Qwen2.5-Coder-14B-Instruct.json",
    "data/output/Lang_Method_Coverage_RedHatAI-DeepSeek-Coder-V2-Lite-Instruct-FP8.json",
]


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


def append(filtered_path, model_files):
    u = json.load(open(filtered_path))
    project = u["metadata"]["project"]

    # entry_id -> unmutated method_coverage (bug-level coverage only)
    unmut, empties, skipped = {}, [], 0
    for bugkey, bug in u["bugs"].items():
        mc = bug.get("method_coverage")
        if not isinstance(mc, dict):
            skipped += 1                      # e.g. *_mutant_coverage (a mutant)
            continue
        entry_id = f"{project}-{bugkey.split('_', 1)[0]}b"
        if not mc:
            empties.append(entry_id)          # empty after filtering — no GT
            continue
        unmut[entry_id] = mc
    print(f"project={project} | unmutated GT entries: {len(unmut)} | "
          f"skipped (no bug-level coverage): {skipped} | "
          f"empty-coverage: {len(empties)} {sorted(empties) if empties else ''}")

    for mf in model_files:
        data = json.load(open(mf))
        if not isinstance(data, list):
            print(f"⚠ {mf}: not a list — skipping")
            continue
        by_id = {e.get("mutant_id"): e for e in data if isinstance(e, dict)}
        added = updated = 0
        for entry_id, mc in unmut.items():
            key = f"{entry_id}_unmutated_method_coverage"
            if entry_id in by_id:
                by_id[entry_id][key] = mc
                updated += 1
            else:
                data.append({"mutant_id": entry_id, key: mc})
                added += 1
        atomic_write_json(mf, data)
        print(f"{os.path.basename(mf)}: +{added} new, {updated} updated "
              f"-> {len(data)} entries")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("filtered", nargs="?", default=LANG_FILTERED,
                    help="filtered+converted unmutated coverage JSON")
    ap.add_argument("--models", nargs="+", default=LANG_MODELS,
                    help="model coverage JSONs to append into")
    args = ap.parse_args()
    append(args.filtered, args.models)


if __name__ == "__main__":
    main()
