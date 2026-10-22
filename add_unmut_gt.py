"""
add_unmut_gt.py — upsert the unmutated ground-truth coverage into model JSONs.

Source: data/raw/<Proj>_Method_Coverage_unmutated.json — a list of
    { "mutant_id": "<Proj>-N_original", "method_coverage": { <sig>: [entries] } }
(already in our Class:method(params) form, with branch fields).

For each, upsert into the target model JSON an entry keyed by the unmutated
entry id:
    { "mutant_id": "<Proj>-Nb",
      "<Proj>-Nb_unmutated_method_coverage": { ...method_coverage... } }

matched on mutant_id == "<Proj>-Nb" (what write_unmutated_from_logs.py and
main.py --unmutated also match on). Idempotent. Dry-run by default; --apply
backs up to '<json>.pre_unmut_gt.bak' (never overwriting an existing backup)
and writes atomically.

Usage:
  python add_unmut_gt.py --models data/output/Csv_Method_Coverage_<model>.json ...
"""

import argparse
import json
import os
import shutil
import tempfile


def entry_id_from_original(mutant_id: str) -> str:
    """'Csv-4_original' -> 'Csv-4b'  (base version + 'b')."""
    base = mutant_id[:-len("_original")] if mutant_id.endswith("_original") else mutant_id
    return base + "b"


def load_gt(project: str):
    src = f"data/raw/{project}_Method_Coverage_unmutated.json"
    gt = {}
    for e in json.load(open(src)):
        if isinstance(e, dict) and e.get("mutant_id"):
            gt[entry_id_from_original(e["mutant_id"])] = e.get("method_coverage", {})
    return gt, src


def atomic_write(path, data):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="model coverage JSONs to upsert unmutated GT into")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    for mf in args.models:
        project = os.path.basename(mf).split("_Method_Coverage_")[0]
        gt, src = load_gt(project)
        data = json.load(open(mf))
        if not isinstance(data, list):
            print(f"⚠ {mf}: not a list — skipped")
            continue
        by_id = {e.get("mutant_id"): e for e in data if isinstance(e, dict)}
        added = updated = 0
        for eid, mc in gt.items():
            key = f"{eid}_unmutated_method_coverage"
            if eid in by_id:
                by_id[eid][key] = mc
                updated += 1
            else:
                data.append({"mutant_id": eid, key: mc})
                added += 1
        print(f"{os.path.basename(mf):60s} src={os.path.basename(src)} "
              f"gt={len(gt):3d} +{added} new {updated} upd")
        if args.apply:
            bak = mf + ".pre_unmut_gt.bak"
            if not os.path.exists(bak):
                shutil.copy2(mf, bak)
            atomic_write(mf, data)

    print("(written)" if args.apply else "(dry run — pass --apply to write)")


if __name__ == "__main__":
    main()
