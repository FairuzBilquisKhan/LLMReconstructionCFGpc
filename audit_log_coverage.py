"""
audit_log_coverage.py — reconcile LLM experiment logs against the written
ground-truth/model JSONs: is every log's method coverage present in
data/output/<Project>_Method_Coverage_<model>.json?

For each log `experiment_log_<id>_(run<N>|unmutated)_<model>.txt`:
  target file  = data/output/<project>_Method_Coverage_<model>.json
  target entry = mutant_id == <id>   (JSON pipes normalised to underscores)
  target key   = <model>_run_<N>_method_coverage           (mutated)
              or <id>_unmutated_<model>_method_coverage     (unmutated)

Two phases (fast):
  1. STRUCTURAL — for every log, does the target entry+key exist with non-empty
     coverage? -> WRITTEN | MISSING_ENTRY | MISSING_KEY | EMPTY_JSON | NO_JSON.
  2. CONFIRM    — parse only the suspects (the not-WRITTEN ones). If the log
     actually contains coverage -> GAP (unwritten LLM output); else NO_OUTPUT
     (the run produced nothing, correctly absent).
  3. SAMPLE     — parse a sample of WRITTEN logs and compare method sets to
     catch partial writes (PARTIAL).

Outputs: a printed summary + audit_gaps.csv (one row per GAP / PARTIAL).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import re
from collections import defaultdict

from reparse_logs import iter_mutations, parse_mutation

RESULT_DIRS = ["Cli_results", "Csv_results", "Gson_results", "Lang_results", "Math_results"]
OUT_DIR = "data/output"


def norm(mid: str) -> str:
    return (mid or "").replace("|", "_")


def parse_log_name(fname: str):
    """experiment_log_<id>_(run<N>|unmutated)_<model>.txt -> dict or None."""
    stem = fname[:-4] if fname.endswith(".txt") else fname
    if not stem.startswith("experiment_log_"):
        return None
    body = stem[len("experiment_log_"):]
    if "_unmutated_" in body:
        idp, model = body.split("_unmutated_", 1)
        return {"id": idp, "run": None, "model": model, "kind": "unmutated"}
    m = re.search(r"_run(\d+)_", body)
    if not m:
        return None
    return {"id": body[:m.start()], "run": m.group(1),
            "model": body[m.end():], "kind": "mutated"}


def target_key(info: dict) -> str:
    if info["kind"] == "unmutated":
        return f"{info['id']}_unmutated_{info['model']}_method_coverage"
    return f"{info['model']}_run_{info['run']}_method_coverage"


def nonempty(cov) -> bool:
    return isinstance(cov, dict) and len(cov) > 0


def parse_log_methods(path: str):
    """Return the set of method sigs the log's coverage contains (merged)."""
    text = open(path, encoding="utf-8", errors="replace").read()
    methods = set()
    for _mid, chunk in iter_mutations(text):
        methods |= set(parse_mutation(chunk).keys())
    return methods


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=300,
                    help="WRITTEN logs to parse for partial-write checking.")
    ap.add_argument("--csv", default="audit_gaps.csv")
    args = ap.parse_args()

    # index every JSON: (project, model) -> {mid_norm: entry}
    jindex = {}
    for jf in glob.glob(f"{OUT_DIR}/*_Method_Coverage_*.json"):
        base = os.path.basename(jf)[:-5]
        project, model = base.split("_Method_Coverage_", 1)
        data = json.load(open(jf))
        jindex[(project, model)] = {
            norm(e.get("mutant_id")): e for e in data if isinstance(e, dict)
        }

    # enumerate logs
    logs = []
    for d in RESULT_DIRS:
        for path in glob.glob(os.path.join(d, "experiment_log_*.txt")):
            info = parse_log_name(os.path.basename(path))
            if info is None:
                continue
            info["path"] = path
            info["project"] = info["id"].split("-")[0]
            logs.append(info)

    # ---- phase 1: structural ----
    by_status = defaultdict(list)          # status -> [info]
    # key collision tracking: many logs -> same (proj,model,mid,key)?
    for info in logs:
        pm = (info["project"], info["model"])
        jdict = jindex.get(pm)
        if jdict is None:
            info["status"] = "NO_JSON"
        else:
            entry = jdict.get(norm(info["id"]))
            if entry is None:
                info["status"] = "MISSING_ENTRY"
            else:
                k = target_key(info)
                if k not in entry:
                    info["status"] = "MISSING_KEY"
                elif not nonempty(entry[k]):
                    info["status"] = "EMPTY_JSON"
                else:
                    info["status"] = "WRITTEN"
        by_status[info["status"]].append(info)

    # ---- phase 2: confirm suspects (parse) ----
    suspects = [i for i in logs if i["status"] != "WRITTEN"]
    print(f"logs={len(logs)}  written(structural)={len(by_status['WRITTEN'])}  "
          f"suspects={len(suspects)} — parsing suspects ...")
    gaps = []
    no_output = 0
    for n, info in enumerate(suspects, 1):
        if n % 500 == 0:
            print(f"  parsed {n}/{len(suspects)} suspects")
        methods = parse_log_methods(info["path"])
        if methods:
            info["n_methods"] = len(methods)
            gaps.append(info)
        else:
            no_output += 1

    # ---- phase 3: sample WRITTEN for partial-write ----
    written = by_status["WRITTEN"]
    sample = random.sample(written, min(args.sample, len(written)))
    partial = []
    for info in sample:
        log_m = parse_log_methods(info["path"])
        if not log_m:
            continue
        entry = jindex[(info["project"], info["model"])][norm(info["id"])]
        json_m = set(entry[target_key(info)].keys())
        missing = log_m - json_m
        if missing:
            info["n_missing_methods"] = len(missing)
            info["n_log_methods"] = len(log_m)
            partial.append(info)

    # ---- report ----
    print("\n" + "=" * 72)
    print("STRUCTURAL STATUS (all logs)")
    for st in ("WRITTEN", "MISSING_ENTRY", "MISSING_KEY", "EMPTY_JSON", "NO_JSON"):
        print(f"  {st:14s} {len(by_status[st]):6d}")

    print("\nSUSPECT RESOLUTION")
    print(f"  GAP (log has coverage, JSON doesn't): {len(gaps)}")
    print(f"  NO_OUTPUT (log empty, correctly absent): {no_output}")

    # gaps by project x kind x reason
    gtab = defaultdict(int)
    for g in gaps:
        gtab[(g["project"], g["kind"], g["status"])] += 1
    print("\nGAPS by (project, kind, reason):")
    for (p, k, s), c in sorted(gtab.items()):
        print(f"  {p:5s} {k:9s} {s:14s} {c:5d}")

    print(f"\nPARTIAL WRITES in sample of {len(sample)} WRITTEN logs: {len(partial)}")
    for info in partial[:10]:
        print(f"  {os.path.basename(info['path'])}: "
              f"{info['n_missing_methods']}/{info['n_log_methods']} methods missing")

    # csv
    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["type", "project", "model", "kind", "id", "run",
                    "status", "log_methods", "json_missing", "path"])
        for g in gaps:
            w.writerow(["GAP", g["project"], g["model"], g["kind"], g["id"],
                        g.get("run", ""), g["status"], g.get("n_methods", ""), "", g["path"]])
        for p in partial:
            w.writerow(["PARTIAL", p["project"], p["model"], p["kind"], p["id"],
                        p.get("run", ""), "WRITTEN", p.get("n_log_methods", ""),
                        p.get("n_missing_methods", ""), p["path"]])
    print(f"\nWrote {args.csv} ({len(gaps)} gaps + {len(partial)} partials)")


if __name__ == "__main__":
    main()
