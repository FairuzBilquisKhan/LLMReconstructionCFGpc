#!/usr/bin/env python3
"""predict_failure_reason.py — can the model predict WHY the test fails?

New task, enabled by the oracle re-run: every mutant in
/mnt/data/mutated_codes/<Project>_<bug>_mutant_coverage.json now carries the real
`test_failure_reason` (JUnit exception + message + stack trace).

Given the failing test, the mutated method body, and the exact mutation, the
model must predict the failure. Single-shot on purpose -- no agent loop, no tool
calls -- so this measures reasoning about the mutation's effect, separately from
the navigation ability the coverage task confounds it with.

IMPORTANT: neither model was trained on this task. The fine-tune saw only
COVERAGE / RETURN / DONE targets, so this is zero-shot transfer for both arms and
should be read as a downstream-transfer probe, not as an in-distribution score.

Output grammar (kept rigid so it can be scored):
    EXCEPTION: <fully.qualified.ExceptionClass>
    EXPECTED:  <expected value, or NONE>
    ACTUAL:    <actual value, or NONE>
    MESSAGE:   <one line>

Scoring against the oracle:
    exception   exact match on the exception class
    expected /  exact (normalised) match on the values parsed out of
    actual      "expected:<X> but was:<Y>"
    message     token F1 against the oracle's first line

Usage:
    python predict_failure_reason.py --project Lang --bug 65 \\
        --model navbench-gemma3-12b-sft --url http://localhost:8002/v1
    python predict_failure_reason.py --project Lang --limit 60 --model ... --url ...
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm_client import MLXClient

ORACLE = "/mnt/data/mutated_codes"

PROMPT = """You are a Java execution analyst. A mutation was applied to production
code and one JUnit test now FAILS. Predict the exact failure.

TEST: {test_name}

TEST SOURCE:
{test_def}

MUTATED METHOD: {method}
FILE: {target_file}

MUTATION APPLIED (line {line}):
  BEFORE: {before}
  AFTER:  {after}

METHOD SOURCE (before mutation):
{body}

Reason about what the mutation changes at run time, then what the test asserts.

Answer in EXACTLY this format. No prose, no code fences, no extra lines.

EXCEPTION: <fully qualified exception class the test throws>
EXPECTED: <the value the assertion expected, or NONE>
ACTUAL: <the value actually produced, or NONE>
MESSAGE: <the failure message on one line>"""

EXPECT_RE = re.compile(r"expected:\s*<(.*?)>\s*but was:\s*<(.*?)>", re.S)
FIELD = {k: re.compile(rf"^\s*{k}\s*:\s*(.+?)\s*$", re.I | re.M)
         for k in ("EXCEPTION", "EXPECTED", "ACTUAL", "MESSAGE")}


def norm(s):
    return re.sub(r"\s+", " ", (s or "")).strip().strip('"').lower()


# junit.framework.AssertionFailedError / java.lang.AssertionError /
# junit.framework.ComparisonFailure all mean "an assertion failed". Grouping them
# scores the reasoning rather than which assertion class the harness happens to use.
def exc_family(e):
    t = norm(e).split(".")[-1]
    if "assert" in t or "comparisonfailure" in t:
        return "assertion"
    return t


def degenerate(o):
    """Oracle rows whose expected and actual render identically (e.g. a
    sub-millisecond difference) cannot be distinguished from the text at all."""
    return (o.get("expected") is not None
            and norm(o["expected"]) == norm(o["actual"]))


def parse_oracle(reason: str) -> dict:
    """Pull structured truth out of the raw JUnit failure text."""
    first = (reason or "").split("\n")[0].strip()
    exc = first.split(":", 1)[0].strip() if ":" in first else first
    msg = first.split(":", 1)[1].strip() if ":" in first else ""
    m = EXPECT_RE.search(reason or "")
    return {"exception": exc, "message": msg,
            "expected": m.group(1) if m else None,
            "actual": m.group(2) if m else None}


def parse_pred(text: str) -> dict:
    out = {}
    for k, rx in FIELD.items():
        m = rx.search(text or "")
        v = m.group(1).strip() if m else None
        if v and re.match(r"^(EXCEPTION|EXPECTED|ACTUAL|MESSAGE)\s*:", v, re.I):
            v = None                      # missing field swallowed the next label
        if v and v.upper() == "NONE":
            v = None
        out[k.lower()] = v
    return out


def token_f1(a, b):
    ta, tb = set(norm(a).split()), set(norm(b).split())
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    if not inter:
        return 0.0
    p, r = inter / len(tb), inter / len(ta)
    return 2 * p * r / (p + r)


def load_bodies(project: str, version: str) -> dict:
    path = f"data/raw/{project}-all_methods.json"
    cg = json.load(open(path))
    return {m["method"]: m for m in cg.get(version, [])}


def load_tests(project: str) -> dict:
    out = {}
    for e in json.load(open(f"data/raw/{project}_test_def.json")):
        td = e.get("test_definitions") or ""
        if isinstance(td, list):
            td = td[0] if td else ""
        for t in (e.get("failed_tests") or []):
            out[t] = str(td)
        out[f"{e.get('project_name')}-{e.get('bug_number')}"] = str(td)
    return out


def build_jobs(project, bug, limit):
    files = sorted(glob.glob(f"{ORACLE}/{project}_{bug or '*'}_mutant_coverage.json"))
    tests = load_tests(project)
    jobs = []
    for f in files:
        d = json.load(open(f))
        meta = d.get("metadata", {})
        version = f"{meta.get('project')}-{meta.get('bug_id')}"
        try:
            bodies = load_bodies(project, version)
        except Exception:
            bodies = {}
        for mu in d.get("mutants", []):
            reason = mu.get("test_failure_reason")
            if not reason:
                continue
            mutation = mu.get("mutation", "")
            m = re.match(r"(.+?)@(.+?):(\d+):(.*?)\s*\|==>\s*(.*)$", mutation)
            if m:
                cls, sig, line, before, after = m.groups()
                fq = f"{cls}:{sig}"
            else:
                fq, line, before, after = "", "?", "", ""
            body = bodies.get(fq, {}).get("body", "")
            if isinstance(body, list):
                body = "\n".join(body)
            test_name = mu.get("test_ran", "")
            jobs.append({
                "mutant_id": mu.get("mutant_id"), "version": version,
                "test_name": test_name,
                "test_def": tests.get(test_name) or tests.get(version) or "(unavailable)",
                "method": fq or ", ".join(mu.get("method_mutated") or []),
                "target_file": mu.get("target_file", ""), "line": line,
                "before": before.strip(), "after": after.strip(),
                "body": (body or "(body unavailable)")[:6000],
                "oracle": parse_oracle(reason), "raw_reason": reason.split("\n")[0],
            })
            if limit and len(jobs) >= limit:
                return jobs
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--bug", default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--show", type=int, default=3)
    a = ap.parse_args()

    os.environ.update(LLM_BASE_URL=a.url, LLM_MODEL=a.model, OPENAI_API_KEY="not set")
    jobs = build_jobs(a.project, a.bug, a.limit)
    print(f"{a.project} · {a.model} · {len(jobs)} mutants with a recorded failure reason")
    if not jobs:
        return 1

    def run(j):
        client = MLXClient(max_tokens=400)
        text, _ = client.call([{"role": "user", "content": PROMPT.format(**j)}])
        j["raw_pred"] = text
        j["pred"] = parse_pred(text) if not text.startswith("Error:") else {}
        return j

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        done = list(ex.map(run, jobs))

    n = len(done)
    exc_exact = sum(1 for j in done if j["pred"].get("exception") and
                    norm(j["pred"]["exception"]).split(".")[-1]
                    == norm(j["oracle"]["exception"]).split(".")[-1])
    exc_hit = sum(1 for j in done if j["pred"].get("exception") and
                  exc_family(j["pred"]["exception"]) == exc_family(j["oracle"]["exception"]))
    deg = sum(1 for j in done if degenerate(j["oracle"]))
    have_vals = [j for j in done
                 if j["oracle"]["expected"] is not None and not degenerate(j["oracle"])]
    exp_hit = sum(1 for j in have_vals
                  if norm(j["pred"].get("expected")) == norm(j["oracle"]["expected"]))
    act_hit = sum(1 for j in have_vals
                  if norm(j["pred"].get("actual")) == norm(j["oracle"]["actual"]))
    both = sum(1 for j in have_vals
               if norm(j["pred"].get("expected")) == norm(j["oracle"]["expected"])
               and norm(j["pred"].get("actual")) == norm(j["oracle"]["actual"]))
    msg = sum(token_f1(j["oracle"]["message"], j["pred"].get("message")) for j in done) / n
    parsed = sum(1 for j in done if j["pred"].get("exception"))

    print(f"\n{'metric':34}{'n':>7}{'score':>10}")
    print("-" * 51)
    print(f"{'answer parsed in required format':34}{n:>7}{parsed/n:>9.1%}")
    print(f"{'exception class exact':34}{n:>7}{exc_exact/n:>9.1%}")
    print(f"{'exception family correct':34}{n:>7}{exc_hit/n:>9.1%}")
    if have_vals:
        k = len(have_vals)
        print(f"{'expected value correct':34}{k:>7}{exp_hit/k:>9.1%}")
        print(f"{'actual value correct':34}{k:>7}{act_hit/k:>9.1%}")
        print(f"{'BOTH values correct':34}{k:>7}{both/k:>9.1%}")
    print(f"{'message token-F1 (mean)':34}{n:>7}{msg:>9.3f}")
    if deg:
        print(f"  ({deg} oracle rows excluded from value scoring: expected and "
              f"actual render identically)")

    for j in done[:a.show]:
        print("\n" + "-" * 74)
        print(f"{j['mutant_id']}  {j['method'][:60]}")
        print(f"  mutation : {j['before'][:60]}  =>  {j['after'][:40]}")
        print(f"  ORACLE   : {j['raw_reason'][:150]}")
        p = j["pred"]
        print(f"  PREDICTED: {p.get('exception')} | expected={p.get('expected')} "
              f"| actual={p.get('actual')}")
        print(f"             {str(p.get('message'))[:120]}")

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(done, open(a.out, "w"), indent=1)
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
