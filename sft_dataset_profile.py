#!/usr/bin/env python3
"""SFT training-set profile + train/inference distribution shift.

Answers 'what was the model actually taught' and 'how far is inference from it'.
Token counts are char/4 estimates on both sides so they are comparable; the log
side uses the runtime's own '~N tokens' figure where available.
"""
import json, re, glob, os, collections
import numpy as np

TRAIN = "data/sft/sft_train.json"
VAL = "data/sft/sft_val.json"
PAIRS = {"Chart": "run_2", "Cli": "run_2", "Csv": "run_2", "Lang": "run_5"}

# states the agent hits at inference that the training data may or may not show
RECOVERY = {
    "REPEAT BLOCKED": "repeat blocked",
    "No method body found": "unresolvable method",
    "available signatures": "wrong overload",
}


def turn_type(o):
    o = o.strip()
    if o.startswith("get_method_definition"):
        return "tool_call"
    if re.search(r"^\s*\**\s*COVERAGE\s*:", o, re.M | re.I):
        return "coverage"
    if re.search(r"^\s*\**\s*DONE\b", o, re.M | re.I):
        return "done"
    return "other"


def profile(path, label):
    d = json.load(open(path))
    it = [int(re.match(r"ITERATION (\d+)", x["instruction"].strip()).group(1)) for x in d]
    types = collections.Counter(turn_type(x["output"]) for x in d)
    # trajectory = maximal run of non-decreasing iteration index within one system prompt
    traj, cur = [], None
    order = sorted(range(len(d)), key=lambda i: (d[i]["system"], i))
    prev_sys, prev_it = None, None
    for i in order:
        s, n = d[i]["system"], it[i]
        if s != prev_sys or (prev_it is not None and n <= prev_it):
            if cur:
                traj.append(cur)
            cur = 0
        cur += 1
        prev_sys, prev_it = s, n
    if cur:
        traj.append(cur)

    ctx = np.array([(len(x["system"]) + len(x["instruction"])) / 4 for x in d])
    out = np.array([len(x["output"]) / 4 for x in d])
    tests = set()
    for x in d:
        m = re.search(r"TEST NAME: (\S+)", x["system"])
        if m:
            tests.add(m.group(1))
    done_it = [n for n, x in zip(it, d) if turn_type(x["output"]) == "done"]
    rec = {k: sum(1 for x in d if k in x["instruction"]) for k in RECOVERY}

    print(f"\n--- {label} ---")
    print(f"  examples (turns)      : {len(d)}")
    print(f"  distinct tests        : {len(tests)}")
    print(f"  reconstructed traj.   : {len(traj)}  (median {int(np.median(traj))} turns, "
          f"max {max(traj)})")
    print(f"  turn types            : " + ", ".join(f"{k} {v} ({100*v/len(d):.1f}%)"
                                                    for k, v in types.most_common()))
    print(f"  DONE emitted at turn  : median {int(np.median(done_it))}, "
          f"p90 {int(np.percentile(done_it,90))}, max {max(done_it)}")
    print(f"  context tokens (est)  : median {int(np.median(ctx))}, "
          f"p90 {int(np.percentile(ctx,90))}, p99 {int(np.percentile(ctx,99))}, "
          f"max {int(ctx.max())}")
    print(f"  target tokens (est)   : median {int(np.median(out))}, "
          f"p90 {int(np.percentile(out,90))}, max {int(out.max())}")
    for k, lbl in RECOVERY.items():
        print(f"  recovery state '{lbl}': {rec[k]} / {len(d)} turns "
              f"({100*rec[k]/len(d):.2f}%)")
    return ctx, out


ctx_train, out_train = profile(TRAIN, "sft_train.json")
profile(VAL, "sft_val.json")

print("\n" + "=" * 92)
print("INFERENCE SIDE — prompts and responses actually seen on the held-out projects")
print("=" * 92)
PROMPT = re.compile(r"Message history: \d+ messages, ~([\d,]+) tokens")
RESP = re.compile(r"Response received in [\d.]+s \((\d+) chars\)")

infer = {}
for proj, brun in PAIRS.items():
    for label, d, pat in (("SFT", f"{proj}_results_nav", "navbench"),
                          ("base", f"{proj}_results_new", "google-gemma")):
        P, R, hits = [], [], collections.Counter()
        for f in glob.glob(f"{d}/experiment_log_*.txt"):
            if pat not in os.path.basename(f):
                continue
            with open(f, errors="replace") as fh:
                for ln in fh:
                    m = PROMPT.search(ln)
                    if m:
                        P.append(int(m.group(1).replace(",", "")))
                        continue
                    m = RESP.search(ln)
                    if m:
                        R.append(int(m.group(1)) / 4)
                        continue
                    for k in RECOVERY:
                        if k in ln:
                            hits[k] += 1
        infer[(proj, label)] = (np.array(P), np.array(R), hits)

print(f"{'project':<8}{'model':<6}{'turns':>8}{'ctx med':>9}{'ctx p90':>9}{'ctx p99':>9}"
      f"{'ctx max':>9}{'resp med':>10}{'blocked/turn':>14}")
print("-" * 92)
for (proj, label), (P, R, hits) in infer.items():
    print(f"{proj:<8}{label:<6}{len(P):>8}{int(np.median(P)):>9}"
          f"{int(np.percentile(P,90)):>9}{int(np.percentile(P,99)):>9}{int(P.max()):>9}"
          f"{int(np.median(R)) if R.size else 0:>10}"
          f"{hits['REPEAT BLOCKED']/max(len(P),1):>14.3f}")

print("\n" + "=" * 92)
print("SHIFT — how much inference context falls outside what training showed")
print("=" * 92)
p99 = np.percentile(ctx_train, 99)
mx = ctx_train.max()
print(f"  training context p99 = {int(p99)} tok, max = {int(mx)} tok")
print(f"{'project':<8}{'model':<6}{'> train p99':>13}{'> train max':>13}")
print("-" * 92)
for (proj, label), (P, R, hits) in infer.items():
    print(f"{proj:<8}{label:<6}{100*(P>p99).mean():>12.1f}%{100*(P>mx).mean():>12.1f}%")

print("\n" + "=" * 92)
print("RECOVERY STATES — 0 in training, this often at inference (per run)")
print("=" * 92)
nruns = {("Chart", 0): 499, ("Cli", 0): 506, ("Csv", 0): 182, ("Lang", 0): 710}
print(f"{'project':<8}{'model':<6}" + "".join(f"{v:>22}" for v in RECOVERY.values()))
print("-" * 92)
for (proj, label), (P, R, hits) in infer.items():
    n = nruns[(proj, 0)]
    print(f"{proj:<8}{label:<6}" + "".join(
        f"{hits[k]/n:>22.2f}" for k in RECOVERY))
print("  (cells = mean occurrences per run; training frequency is 0.00 for all three)")
