#!/usr/bin/env python3
"""score_suspects.py — fault-localization evaluation for the top-5 suspects probe.

Ground truth = the faulty METHOD of the real (unmutated) Defects4J bug, taken
primarily from the diff hunk headers in faulty_lines.json (git writes the
enclosing method declaration after the @@ markers). The callgraph span-mapping
supplements it and also tells us whether a faulty method is fetchable by the
agent at all -- the hard ceiling for this task.

Tables produced:
  1  headline            Top-1/3/5, MRR per arm
  2  stack-frame         the no-LLM baseline: first 5 project frames of the
     baseline            trace. If the models cannot beat this, the stack-trace
                         arms measure frame-copying, not localization.
  3  copying             how often a suspect is literally a frame in the trace,
                         and hit rate split by whether the trace CONTAINS the
                         faulty method (the slice where copying cannot help)
  4  navigation          hit rate conditioned on whether the agent fetched the
                         faulty method's body during the run
  5  paired stats        McNemar on Top-5 + bootstrap CI on delta-MRR, paired by
                         bug (arms run identical bugs, so unpaired tests waste
                         what little power n~60 provides)
  6  loop integrity      coverage emission / iterations / blocked rate per arm --
                         if adding the trace degraded the agent loop, the
                         localization numbers above are confounded

    python score_suspects.py
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys

import numpy as np
from scipy import stats as sps

FAULTY = "data/raw/faulty_lines.json"
UNMUT = "/home/cc/mutated_codes_unmut/{p}_All_Bugs_Merged_unmutated.json"
HUNK_SIG = re.compile(r"@@ [^@]+@@\s*(.*)")
METH_NAME = re.compile(r"([A-Za-z_$][\w$]*)\s*\(")
FRAME = re.compile(r"^\s*at\s+([\w.$]+)\.([\w$<>]+)\(", re.M)
SKIP_PKG = ("java.", "javax.", "jdk.", "sun.", "org.junit", "junit.", "org.hamcrest")


def bare(sig: str) -> tuple[str, str]:
    # Stage-2 models copy the prompt's <placeholder> brackets into signatures
    # ('<org.a.b.C>:m(int)'). Normalise here so runs made before the agent-side
    # fix still score correctly -- the raw answer is what is stored.
    sig = (sig or "").strip()
    if sig.startswith("<"):
        sig = sig[1:]
    if sig.endswith(">"):
        sig = sig[:-1]
    sig = sig.replace(">:", ":")
    head = sig.split("(")[0].replace("#", ":")
    if ":" in head:
        cls, _, meth = head.rpartition(":")
    else:
        cls, _, meth = head.rpartition(".")
    return cls.split(".")[-1].strip().lower(), meth.strip().lower()


def is_testclass(sig: str) -> bool:
    c = bare(sig)[0]
    return c.endswith("test") or c.endswith("tests")


def faulty_methods(project: str) -> dict[str, dict]:
    cg = json.load(open(f"data/raw/{project}-all_methods.json"))
    out: dict[str, dict] = {}
    for e in json.load(open(FAULTY)):
        if e.get("project") != project:
            continue
        bug = str(e.get("bugId"))
        methods = cg.get(f"{project}-{bug}") or []
        keys: set[tuple[str, str]] = set()
        cls_short = ""
        for path in (e.get("changedFiles") or {}):
            cls_short = path.removesuffix(".java").split("/")[-1].lower()
        for hdr in HUNK_SIG.findall(e.get("diff") or ""):
            m = METH_NAME.search(hdr)
            if m and cls_short:
                keys.add((cls_short, m.group(1).lower()))
        for path, info in (e.get("changedFiles") or {}).items():
            short = path.removesuffix(".java").split("/")[-1]
            lines: set[int] = set()
            for ch in info.get("changes") or []:
                lines.update(ch if isinstance(ch, list) else [ch])
            for m in methods:
                sig = m.get("method", "")
                if not sig.split(":")[0].endswith(short):
                    continue
                span = m.get("lines")
                if isinstance(span, str) and "-" in span:
                    try:
                        lo, hi = (int(x) for x in span.split("-", 1))
                    except ValueError:
                        continue
                elif isinstance(span, (list, tuple)) and len(span) == 2:
                    lo, hi = span
                else:
                    continue
                if any(lo <= L <= hi for L in lines):
                    keys.add(bare(sig))
        if keys:
            in_cg = {bare(m.get("method", "")) for m in methods}
            out[bug] = {"keys": keys, "fetchable": bool(keys & in_cg)}
    return out


def stack_traces(project: str, trace_lines: int = 15) -> dict[str, str]:
    try:
        oracle = json.load(open(UNMUT.format(p=project)))
    except Exception:
        return {}
    out = {}
    for bug, entry in (oracle.get("bugs") or {}).items():
        for rec in entry.get("mutants") or []:
            st = (rec.get("stack_trace") or "").strip()
            if st:
                out[str(bug)] = "\n".join(st.splitlines()[:trace_lines])
                break
    return out


def project_frames(trace: str) -> list[tuple[str, str]]:
    """Ordered, de-duplicated project frames (class_short, method) from a trace."""
    out, seen = [], set()
    for cls, meth in FRAME.findall(trace or ""):
        if any(cls.startswith(p) for p in SKIP_PKG):
            continue
        k = (cls.split(".")[-1].lower(), meth.lower())
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def load_arm(d: str, gt: dict) -> list[dict]:
    rows = []
    for f in glob.glob(f"{d}/*.json"):
        t = json.load(open(f))
        bug = (t.get("version") or "").partition("-")[2]
        if bug not in gt:
            continue
        o = t.get("outcome") or {}
        sp = o.get("suspects_prediction") or {}
        suspects = [s for s in (sp.get("suspects") or []) if s.get("method")]
        fetched = set()
        for st in t.get("steps") or []:
            for ob in st.get("observations") or []:
                m = re.search(r"^\s*Method:\s*(\S.*?)\s*$", ob.get("text", ""), re.M)
                if m:
                    fetched.add(bare(m.group(1)))
        rows.append({"bug": bug, "suspects": suspects, "outcome": o,
                     "fetched": fetched, "truth": gt[bug]["keys"]})
    return rows


def rank_of_hit(suspects, truth, k=5):
    for i, s in enumerate(suspects[:k], 1):
        if bare(s["method"]) in truth:
            return i
    return None


def fmt(x, w=8, pct=True):
    if x != x:
        return " " * (w - 3) + "n/a"
    return f"{x:>{w}.1%}" if pct else f"{x:>{w}.3f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="Lang")
    ap.add_argument("--arms", default="suspects_sft:SFT+trace,"
                                      "suspects_sft_nost:SFT no-trace,"
                                      "suspects_base:base+trace,"
                                      "suspects_base_nost:base no-trace")
    a = ap.parse_args()

    gt = faulty_methods(a.project)
    traces = stack_traces(a.project)
    fetchable = sum(1 for v in gt.values() if v["fetchable"])
    print(f"{a.project}: {len(gt)} bugs with method-level ground truth; "
          f"{fetchable} have a faulty method the agent can fetch "
          f"(ceiling {fetchable/len(gt):.0%})\n")

    arms = {}
    for spec in a.arms.split(","):
        d, tag = spec.rsplit(":", 1)
        rows = load_arm(f"data/trajectories/{d}", gt)
        if rows:
            arms[tag] = rows

    # ---------------- 1. headline ----------------
    print("=" * 80)
    print("TABLE 1 — LOCALIZATION (top-5 suspects vs the real patched method)")
    print("=" * 80)
    print(f"{'arm':16}{'n':>5}{'Top-1':>9}{'Top-3':>9}{'Top-5':>9}{'MRR':>9}"
          f"{'no list':>9}{'test-cls':>10}")
    print("-" * 80)
    hits = {}
    for tag, rows in arms.items():
        n = len(rows)
        rk = [rank_of_hit(r["suspects"], r["truth"]) for r in rows]
        hits[tag] = {r["bug"]: (x is not None) for r, x in zip(rows, rk)}
        print(f"{tag:16}{n:>5}"
              f"{fmt(sum(1 for x in rk if x == 1)/n,9)}"
              f"{fmt(sum(1 for x in rk if x and x <= 3)/n,9)}"
              f"{fmt(sum(1 for x in rk if x)/n,9)}"
              f"{fmt(sum(1/x for x in rk if x)/n,9,False)}"
              f"{sum(1 for r in rows if not r['suspects']):>9}"
              f"{sum(1 for r in rows for s in r['suspects'] if is_testclass(s['method'])):>10}")

    bl_rank = {}
    for bug in gt:
        fr = [k for k in project_frames(traces.get(bug, ""))
              if not (k[0].endswith("test") or k[0].endswith("tests"))]
        bl_rank[bug] = next((i for i, k in enumerate(fr[:5], 1)
                             if k in gt[bug]["keys"]), None)
    common = sorted({b for h in hits.values() for b in h})
    n = len(common)
    print("-" * 80)
    print(f"{'FRAME BASELINE':16}{n:>5}"
          f"{fmt(sum(1 for b in common if bl_rank[b] == 1)/n,9)}"
          f"{fmt(sum(1 for b in common if bl_rank[b] and bl_rank[b] <= 3)/n,9)}"
          f"{fmt(sum(1 for b in common if bl_rank[b])/n,9)}"
          f"{fmt(sum(1/bl_rank[b] for b in common if bl_rank[b])/n,9,False)}"
          f"{'':>9}{'':>10}")
    print("  (no LLM: first 5 non-test project frames of the stack trace, in order)")

    # ---------------- 2. copying ----------------
    print("\n" + "=" * 80)
    print("TABLE 2 — IS IT COPYING THE STACK TRACE?")
    print("=" * 80)
    in_trace = {b: any(k in gt[b]["keys"] for k in project_frames(traces.get(b, "")))
                for b in gt}
    n_in = sum(1 for b in in_trace if in_trace[b])
    print(f"  bugs whose trace already names the faulty method: "
          f"{n_in}/{len(gt)} ({n_in/len(gt):.0%})\n")
    print(f"{'arm':16}{'copy-rate':>12}{'Top-5 | in trace':>19}"
          f"{'Top-5 | NOT in trace':>23}")
    print("-" * 80)
    for tag, rows in arms.items():
        cop = tot = 0
        for r in rows:
            fr = set(project_frames(traces.get(r["bug"], "")))
            for s in r["suspects"][:5]:
                tot += 1
                cop += bare(s["method"]) in fr
        gin = [r for r in rows if in_trace.get(r["bug"])]
        gout = [r for r in rows if not in_trace.get(r["bug"])]
        f_in = (sum(1 for r in gin if rank_of_hit(r["suspects"], r["truth"]))/len(gin)
                if gin else float("nan"))
        f_out = (sum(1 for r in gout if rank_of_hit(r["suspects"], r["truth"]))/len(gout)
                 if gout else float("nan"))
        print(f"{tag:16}{fmt(cop/tot if tot else float('nan'),12)}"
              f"{fmt(f_in,19)}{fmt(f_out,23)}")
    print("  copy-rate = suspects that are literally a frame in the given trace.")
    print("  The right-hand column is where trace-copying cannot help.")

    # ---------------- 3. navigation ----------------
    print("\n" + "=" * 80)
    print("TABLE 3 — NAVIGATION: did it fetch the faulty method's body?")
    print("=" * 80)
    print(f"{'arm':16}{'reached':>10}{'Top-5 | reached':>18}{'Top-5 | not reached':>22}")
    print("-" * 80)
    for tag, rows in arms.items():
        rch = [r for r in rows if r["fetched"] & r["truth"]]
        nrc = [r for r in rows if not (r["fetched"] & r["truth"])]
        h_r = (sum(1 for r in rch if rank_of_hit(r["suspects"], r["truth"]))/len(rch)
               if rch else float("nan"))
        h_n = (sum(1 for r in nrc if rank_of_hit(r["suspects"], r["truth"]))/len(nrc)
               if nrc else float("nan"))
        print(f"{tag:16}{fmt(len(rch)/len(rows),10)}{fmt(h_r,18)}{fmt(h_n,22)}")
    print("  'not reached' hits are named without ever seeing the code —")
    print("  trace-copying or prior knowledge, not analysis of fetched evidence.")

    # ---------------- 4. paired stats ----------------
    print("\n" + "=" * 80)
    print("TABLE 4 — PAIRED COMPARISONS (same bugs; McNemar on Top-5)")
    print("=" * 80)
    mrr_of = {}
    for tag, rows in arms.items():
        d = {}
        for r in rows:
            x = rank_of_hit(r["suspects"], r["truth"])
            d[r["bug"]] = 1 / x if x else 0.0
        mrr_of[tag] = d
    tags = list(arms)
    print(f"{'comparison':36}{'b':>4}{'c':>4}{'chi2':>8}{'p':>8}{'dMRR':>9}{'95% CI':>19}")
    print("-" * 80)
    for i, x in enumerate(tags):
        for y in tags[i + 1:]:
            shared = sorted(set(hits[x]) & set(hits[y]))
            b = sum(1 for k in shared if hits[x][k] and not hits[y][k])
            c = sum(1 for k in shared if hits[y][k] and not hits[x][k])
            chi = ((abs(b - c) - 1) ** 2 / (b + c)) if (b + c) else float("nan")
            p = float(sps.chi2.sf(chi, 1)) if chi == chi else float("nan")
            d = np.array([mrr_of[x][k] - mrr_of[y][k] for k in shared])
            if d.size > 1 and not np.allclose(d, d[0]):
                r = sps.bootstrap((d,), np.mean, n_resamples=5000, method="BCa",
                                  random_state=0)
                ci = f"[{r.confidence_interval.low:+.3f},{r.confidence_interval.high:+.3f}]"
            else:
                ci = "n/a"
            print(f"{x + ' vs ' + y:36}{b:>4}{c:>4}"
                  f"{(f'{chi:>8.2f}' if chi == chi else '     n/a')}"
                  f"{(f'{p:>8.3f}' if p == p else '     n/a')}"
                  f"{d.mean():>+9.3f}{ci:>19}")
    print("  b = first arm hits & second misses; c = the reverse.")
    print("  n~60 bugs — read the CIs, not the point estimates.")

    # ---------------- 5. loop integrity ----------------
    print("\n" + "=" * 80)
    print("TABLE 5 — AGENT-LOOP INTEGRITY (did the trace disturb the loop?)")
    print("=" * 80)
    print(f"{'arm':16}{'emitted cov':>13}{'mean iters':>12}{'blocked/call':>14}"
          f"{'suspects/run':>14}")
    print("-" * 80)
    for tag, rows in arms.items():
        n = len(rows)
        bc = sum(r["outcome"].get("blocked_calls", 0) for r in rows)
        tc = sum(r["outcome"].get("tool_calls", 0) for r in rows)
        print(f"{tag:16}"
              f"{fmt(sum(1 for r in rows if r['outcome'].get('methods_covered'))/n,13)}"
              f"{sum(r['outcome'].get('iterations',0) for r in rows)/n:>12.1f}"
              f"{fmt(bc/tc if tc else float('nan'),14)}"
              f"{sum(len(r['suspects']) for r in rows)/n:>14.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
