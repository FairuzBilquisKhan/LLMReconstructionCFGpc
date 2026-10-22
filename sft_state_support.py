#!/usr/bin/env python3
"""sft_state_support.py — failure rate conditional on training support.

Classifies every agent STATE (the user message the model sees) into a small
taxonomy, counts how often each state type appears in the SFT training data
(sft_train.json instructions) and at inference (reconstructed trajectories),
and measures step quality per state. The dataset-audit question this answers:
does the model fail exactly where the training data has no support?

State flags, all detectable in both training instructions and inference
user messages (same prompt builder produced both):
  first     first iteration, no methods retrieved yet
  blocked   history shows a REPEAT BLOCKED refusal
  no_body   history shows a failed fetch (No method body found)
  overload  history shows an overload hint (available signatures)
  pending   PENDING COVERAGE section is non-empty

Usage:  python sft_state_support.py [--csv data/output/analysis_sft/state_support.csv]
"""
import argparse, collections, csv, glob, gzip, json, re, sys

FIRST = "None — this is your first iteration"
PEND = "PENDING COVERAGE (fetched but no COVERAGE block yet)"


def state_of(msg: str) -> str:
    if FIRST in msg:
        return "first_iteration"
    flags = []
    if "REPEAT BLOCKED" in msg:
        flags.append("blocked")
    if "No method body found" in msg:
        flags.append("no_body")
    if "available signatures" in msg:
        flags.append("overload")
    clean = not flags
    if PEND in msg:
        flags.append("pending")
    return ("clean+" if clean else "") + "+".join(flags) if flags else "clean"


def act_of(resp: str) -> str:
    if re.search(r"(?m)^\s*(?:#{1,6}\s*)?\*{0,2}\s*COVERAGE\s*:", resp):
        return "coverage"
    if "get_method_definition" in resp:
        return "tool_call"
    if re.search(r"(?m)^\s*\*{0,2}\s*DONE\b", resp):
        return "done"
    if re.search(r"(?m)^\s*\*{0,2}\s*RETURN\s*:", resp):
        return "return_only"
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/output/analysis_sft/state_support.csv")
    args = ap.parse_args()

    # ---- training side -------------------------------------------------
    train = collections.Counter()
    train_act = collections.Counter()
    for x in json.load(open("data/sft/sft_train.json")):
        st = state_of(x["instruction"])
        train[st] += 1
        train_act[(st, act_of(x["output"]))] += 1

    # ---- inference side (SFT run of the paired experiment) -------------
    infer = collections.Counter()
    infer_act = collections.Counter()
    quality = collections.defaultdict(lambda: {"steps": 0, "productive": 0})
    for proj in ("Chart", "Cli", "Csv", "Lang"):
        for line in gzip.open(f"data/trajectories/{proj}.jsonl.gz", "rt"):
            t = json.loads(line)
            if "navbench" not in (t["model"] or ""):
                continue
            for s in t["steps"]:
                st = state_of(s["user_message"])
                infer[st] += 1
                infer_act[(st, act_of(s["response"]))] += 1
                q = quality[st]
                q["steps"] += 1
                q["productive"] += int(s["labels"]["productive"])

    total_train, total_inf = sum(train.values()), sum(infer.values())
    rows = []
    for st in sorted(set(train) | set(infer), key=lambda s: -infer[s]):
        q = quality[st]
        prod = q["productive"] / q["steps"] if q["steps"] else float("nan")
        rows.append({
            "state": st,
            "train_turns": train[st],
            "train_pct": 100 * train[st] / total_train,
            "infer_steps": infer[st],
            "infer_pct": 100 * infer[st] / total_inf,
            "productive_rate": prod,
        })

    print(f"training turns: {total_train}   inference steps (SFT): {total_inf}\n")
    print(f"{'state':28}{'train n':>9}{'train %':>9}{'infer n':>9}"
          f"{'infer %':>9}{'productive':>12}")
    print("-" * 76)
    for r in rows:
        print(f"{r['state']:28}{r['train_turns']:>9}{r['train_pct']:>8.1f}%"
              f"{r['infer_steps']:>9}{r['infer_pct']:>8.1f}%"
              f"{r['productive_rate']:>11.1%}")

    # the headline number
    unsupported = [r for r in rows if r["train_turns"] == 0]
    u_steps = sum(r["infer_steps"] for r in unsupported)
    u_slop = sum(r["infer_steps"] * (1 - r["productive_rate"])
                 for r in unsupported if r["infer_steps"])
    s_rows = [r for r in rows if r["train_turns"] > 0 and r["infer_steps"]]
    s_steps = sum(r["infer_steps"] for r in s_rows)
    s_slop = sum(r["infer_steps"] * (1 - r["productive_rate"]) for r in s_rows)
    print("\nHEADLINE")
    print(f"  inference steps in states with ZERO training support: "
          f"{u_steps} ({100*u_steps/total_inf:.1f}%)  — slop rate {u_slop/u_steps:.1%}"
          if u_steps else "  (none)")
    print(f"  inference steps in trained states:                    "
          f"{s_steps} ({100*s_steps/total_inf:.1f}%)  — slop rate {s_slop/s_steps:.1%}")

    # behavioural fidelity on the states training did teach
    print("\nACTION DISTRIBUTION per state (train target -> inference behaviour)")
    for st in [r["state"] for r in rows if r["train_turns"] > 0][:4]:
        tt = sum(v for (s2, _), v in train_act.items() if s2 == st)
        ti = sum(v for (s2, _), v in infer_act.items() if s2 == st)
        def dist(cnt, tot):
            return " ".join(f"{a}:{100*cnt[(st,a)]/tot:.0f}%"
                            for a in ("tool_call", "coverage", "done", "return_only", "other")
                            if cnt[(st, a)])
        print(f"  {st:28} train[{dist(train_act, tt) if tt else '-'}]")
        print(f"  {'':28} infer[{dist(infer_act, ti) if ti else '-'}]")

    with open(args.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
