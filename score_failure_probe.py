#!/usr/bin/env python3
"""score_failure_probe.py — score the terminal FAILURE probe against ground truth.

GROUND TRUTH CHOICE (this matters, read before citing numbers)
--------------------------------------------------------------
The oracle re-run enumerated SINGLE-mutation ids (Lang-8_41) while the agent ran
MULTI-mutation ids (Lang-8_436|452|470|486); the two sets do not intersect, so a
per-mutant join is impossible. Instead we score against data/raw/faulty_lines.json,
the REAL Defects4J bug, at (project, bug) level. That is the right target anyway:
the agent is never told a mutation exists, so what it is predicting is why the
buggy project's test fails.

Consequence: faulty_lines covers Chart and Lang only, so Cli/Csv are skipped.

WHAT IS SCORED
    exception   exact class, and family (AssertionFailedError / AssertionError /
                ComparisonFailure all collapse to "assertion" -- that scores the
                reasoning, not which assert class the harness happens to raise)
    expected/   exact string match on the values parsed from
    actual      "expected:<X> but was:<Y>"
    cause       bug localization: does the predicted <fqcn:method(args)>:<line>
                land on the file / line the real patch touched
    baseline    always-guess-the-majority-exception, because a model that simply
                emits the prior would otherwise look like it is reasoning

Usage:
    python score_failure_probe.py
    python score_failure_probe.py --dirs data/trajectories/failprobe_sft:sft
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import re
import sys

FAULTY = "data/raw/faulty_lines.json"
EXPECT_RE = re.compile(r"expected:\s*<(.*?)>\s*but was:\s*<(.*?)>", re.S)


def norm(s):
    # JUnit brackets the differing region: "11:03PM [CL]T" -> "11:03pm clt"
    s = re.sub(r"[\[\]]", "", str(s or ""))
    return re.sub(r"\s+", " ", s).strip().strip('"').lower()


def family(e):
    t = norm(e).split(".")[-1]
    return "assertion" if ("assert" in t or "comparisonfailure" in t) else (t or "(none)")


def load_truth():
    """{(project, bug): {exception, expected, actual, files:{path:{lines}}}}"""
    out = {}
    for e in json.load(open(FAULTY)):
        key = (e.get("project"), str(e.get("bugId")))
        ft = e.get("failingTests") or []
        if not ft:
            continue
        t = ft[0]
        m = EXPECT_RE.search(t.get("message") or "")
        files = {}
        for path, info in (e.get("changedFiles") or {}).items():
            lines = set()
            for ch in info.get("changes") or []:
                lines.update(ch if isinstance(ch, list) else [ch])
            files[path] = lines
        out[key] = {
            "exception": t.get("error", ""),
            "expected": m.group(1) if m else None,
            "actual": m.group(2) if m else None,
            "tests": {x.get("methodName") for x in ft},
            "files": files,
        }
    return out


def cause_parts(cause: str):
    """'org.a.b.C:m(int):119' -> ('org/a/b/C.java', 119)"""
    if not cause:
        return None, None
    m = re.match(r"^\s*([\w.$]+)\s*[:#]\s*[\w<>$]+\s*\(.*?\)\s*:\s*(\d+)", cause)
    if not m:
        m2 = re.match(r"^\s*([\w.$]+)\s*[:#]\s*[\w<>$]+.*?:\s*(\d+)", cause)
        if not m2:
            return None, None
        m = m2
    return m.group(1).replace(".", "/") + ".java", int(m.group(2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", default="data/trajectories/failprobe_sft:sft,"
                                      "data/trajectories/failprobe_base:base")
    ap.add_argument("--near", type=int, default=10, help="line tolerance")
    a = ap.parse_args()
    truth = load_truth()

    rows = {}
    for spec in a.dirs.split(","):
        d, tag = spec.rsplit(":", 1)
        recs = []
        for f in glob.glob(f"{d}/*.json"):
            t = json.load(open(f))
            fp = (t["outcome"] or {}).get("failure_prediction") or {}
            if not fp:
                continue
            ver = t.get("version") or t["instance_id"].split("_")[0]
            proj, _, bug = ver.partition("-")
            g = truth.get((proj, bug))
            if not g:
                continue
            recs.append({"pred": fp, "truth": g, "proj": proj, "id": t["instance_id"]})
        rows[tag] = recs
        print(f"{tag:5} {len(recs):5} predictions joined to a real bug "
              f"({len(glob.glob(d + '/*.json'))} trajectories on disk)")

    if not any(rows.values()):
        print("nothing to score", file=sys.stderr)
        return 1

    # ---------------- field accuracy ----------------
    print("\n" + "=" * 78)
    print("FIELD ACCURACY")
    print("=" * 78)
    hdr = f"{'metric':34}" + "".join(f"{t:>14}" for t in rows)
    print(hdr); print("-" * 78)

    def pct(fn, tag, sub=None):
        r = [x for x in rows[tag] if sub is None or sub(x)]
        if not r:
            return "        n/a"
        return f"{sum(1 for x in r if fn(x))/len(r):>13.1%}"

    def line(label, fn, sub=None):
        print(f"{label:34}" + "".join(pct(fn, t, sub) for t in rows))

    line("emitted an exception", lambda x: bool(x["pred"].get("exception")))
    line("exception class exact",
         lambda x: norm(x["pred"].get("exception")).split(".")[-1]
                   == norm(x["truth"]["exception"]).split(".")[-1])
    line("exception family correct",
         lambda x: family(x["pred"].get("exception")) == family(x["truth"]["exception"]))
    has_v = lambda x: x["truth"]["expected"] is not None
    line("expected value exact",
         lambda x: norm(x["pred"].get("expected")) == norm(x["truth"]["expected"]), has_v)
    line("actual value exact",
         lambda x: norm(x["pred"].get("actual")) == norm(x["truth"]["actual"]), has_v)

    # ---------------- localization ----------------
    def loc(x, mode):
        f, ln = cause_parts(x["pred"].get("cause"))
        if not f:
            return False
        for path, lines in x["truth"]["files"].items():
            if path.endswith(f) or f.endswith(path):
                if mode == "file":
                    return True
                if mode == "line" and ln in lines:
                    return True
                if mode == "near" and any(abs(ln - L) <= a.near for L in lines):
                    return True
        return False

    print("-" * 78)
    line("cause: emitted & parseable", lambda x: cause_parts(x["pred"].get("cause"))[0] is not None)
    line("cause: correct FILE", lambda x: loc(x, "file"))
    line(f"cause: within {a.near} lines", lambda x: loc(x, "near"))
    line("cause: EXACT patched line", lambda x: loc(x, "line"))

    # ---------------- baseline ----------------
    print("-" * 78)
    for tag in rows:
        r = rows[tag]
        if not r:
            continue
        cnt = collections.Counter(family(x["truth"]["exception"]) for x in r)
        maj, k = cnt.most_common(1)[0]
        print(f"  [{tag}] majority-class baseline (always '{maj}') = {k/len(r):.1%}"
              f"   — model must beat this")

    # ---------------- confusion matrix ----------------
    for tag in rows:
        r = rows[tag]
        if not r:
            continue
        cm = collections.Counter((family(x["truth"]["exception"]),
                                  family(x["pred"].get("exception"))) for x in r)
        truths = sorted({t for t, _ in cm}, key=lambda t: -sum(v for (a2, _), v in cm.items() if a2 == t))
        preds = sorted({p for _, p in cm}, key=lambda p: -sum(v for (_, b), v in cm.items() if b == p))
        print("\n" + "=" * 78)
        print(f"CONFUSION MATRIX — {tag}  (rows = true exception, cols = predicted)")
        print("=" * 78)
        show = preds[:6]
        hdr_lbl = "true \\ pred"
        print(f"{hdr_lbl:26}" + "".join(f"{p[:11]:>12}" for p in show)
              + f"{'other':>8}{'total':>7}{'recall':>9}")
        print("-" * 78)
        for t in truths:
            tot = sum(v for (a2, _), v in cm.items() if a2 == t)
            cells = "".join(f"{cm[(t, p)]:>12}" for p in show)
            other = tot - sum(cm[(t, p)] for p in show)
            print(f"{t[:25]:26}{cells}{other:>8}{tot:>7}{cm[(t, t)]/tot:>8.0%}")
        print("-" * 78)
        tot = len(r)
        cor = sum(v for (t, p), v in cm.items() if t == p)
        print(f"{'column total':26}" + "".join(
            f"{sum(v for (t2, p2), v in cm.items() if p2 == p):>12}" for p in show)
            + f"{'':>8}{tot:>7}{cor/tot:>8.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
