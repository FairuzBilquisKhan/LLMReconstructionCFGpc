#!/usr/bin/env python3
"""build_failure_csv.py — side-by-side table of predicted vs real failure reasons.

Joins three sources on the mutant id:
  ground truth   /mnt/data/mutated_codes4/<Project>_<bug>_mutant_coverage.json
                 -> test_failure_reason  (the real JUnit failure for THAT mutant)
  sft output     data/trajectories/failprobe_sft/*.json   -> outcome.failure_prediction
  base output    data/trajectories/failprobe_base/*.json  -> outcome.failure_prediction

The join is on the exact mutant id, because the failure message varies per
mutation -- Lang-8's mutants produced five different "expected:<..> but was:<..>"
values, so a bug-level join would compare against the wrong string.

Columns: the four requested first, then the parsed sub-fields so the file can be
scored or eyeballed without re-parsing the prose.

    python build_failure_csv.py --out data/output/analysis_sft/failure_reasons.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re

ORACLE_DIR = "/mnt/data/mutated_codes4"
EXPECT_RE = re.compile(r"expected:\s*<(.*?)>\s*but was:\s*<(.*?)>", re.S)


def one_line(s, n=None):
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    return s[:n] if n else s


def load_oracle(project):
    """{mutant_id: {reason, exception, expected, actual, test}}"""
    out = {}
    for f in sorted(glob.glob(f"{ORACLE_DIR}/{project}_*_mutant_coverage.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        for m in d.get("mutants", []):
            r = m.get("test_failure_reason")
            if not r:
                continue
            first = r.split("\n")[0].strip()
            exc = first.split(":", 1)[0].strip() if ":" in first else first
            em = EXPECT_RE.search(r)
            out[m["mutant_id"]] = {
                "reason": first,
                "exception": exc,
                "expected": em.group(1) if em else "",
                "actual": em.group(2) if em else "",
                "test": m.get("test_ran", ""),
                "mutation": one_line(m.get("mutation", "")),
            }
    return out


def load_preds(d):
    """{mutant_id: parsed failure_prediction}"""
    out = {}
    for f in glob.glob(f"{d}/*.json"):
        try:
            t = json.load(open(f))
        except Exception:
            continue
        fp = (t.get("outcome") or {}).get("failure_prediction") or {}
        if fp:
            out[t["instance_id"]] = {"pred": fp, "outcome": t["outcome"]}
    return out


def render(fp):
    """Compact single-cell rendering of a prediction."""
    if not fp:
        return ""
    parts = []
    for k in ("exception", "expected", "actual", "cause", "why"):
        v = fp.get(k)
        if v:
            parts.append(f"{k}={one_line(v)}")
    return " | ".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="Lang")
    ap.add_argument("--out", default="data/output/analysis_sft/failure_reasons.csv")
    ap.add_argument("--only-both", action="store_true",
                    help="keep only rows where BOTH models produced a prediction")
    a = ap.parse_args()

    truth = load_oracle(a.project)
    sft = load_preds("data/trajectories/failprobe_sft")
    base = load_preds("data/trajectories/failprobe_base")
    print(f"oracle mutants with a failure reason : {len(truth)}")
    print(f"sft predictions                      : {len(sft)}")
    print(f"base predictions                     : {len(base)}")

    ids = sorted(set(truth) & (set(sft) | set(base)))
    if a.only_both:
        ids = [i for i in ids if i in sft and i in base]
    print(f"joined on exact mutant id            : {len(ids)}"
          f"   (both models: {len(set(truth) & set(sft) & set(base))})")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    cols = ["mutant_id", "ground_truth_failure_reason", "base_output", "sft_output",
            "test", "mutation",
            "gt_exception", "gt_expected", "gt_actual",
            "base_exception", "base_expected", "base_actual", "base_cause",
            "base_why", "base_confidence",
            "sft_exception", "sft_expected", "sft_actual", "sft_cause",
            "sft_why", "sft_confidence"]
    n = 0
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for mid in ids:
            g = truth[mid]
            b = (base.get(mid) or {}).get("pred") or {}
            s = (sft.get(mid) or {}).get("pred") or {}
            row = {
                "mutant_id": mid,
                "ground_truth_failure_reason": g["reason"],
                "base_output": render(b),
                "sft_output": render(s),
                "test": g["test"], "mutation": g["mutation"],
                "gt_exception": g["exception"], "gt_expected": g["expected"],
                "gt_actual": g["actual"],
            }
            for tag, p in (("base", b), ("sft", s)):
                for k in ("exception", "expected", "actual", "cause", "why", "confidence"):
                    row[f"{tag}_{k}"] = one_line(p.get(k)) if p.get(k) else ""
            w.writerow(row)
            n += 1
    print(f"\nwrote {n} rows -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
