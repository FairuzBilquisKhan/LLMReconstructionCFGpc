#!/usr/bin/env python3
"""Q1 failure-scenario taxonomy over the paired *_results_new logs.

One log file == one run == one (mutant, model). Classifies each run's terminal
outcome and counts the mechanisms that led there. Crucially, splits runs that
assembled no coverage into 'model emitted nothing' vs 'model emitted a COVERAGE
block the runtime did not assemble' -- those imply different root causes.

Response text is printed raw at graph_nodes.py:792, so real newlines survive.
The prompt echo is a single repr() line with escaped \\n, so a line ANCHORED at
'COVERAGE:' can only have come from the model.
"""
import re, glob, os, collections, statistics

PAIRS = {"Chart": "run2", "Cli": "run2", "Csv": "run2", "Lang": "run5"}

RESP_START = "Response preview:"
RESP_STOP = re.compile(
    r"^(Tool requests:|Executing \d+ tool|Calling LLM|ANALYSIS COMPLETE|"
    r"={10,}|\[ITERATION|SUCCESS!|No tool)"
)
# markdown noise tolerated: '### COVERAGE:', '**COVERAGE:**'
COV_LINE = re.compile(r"^\s*(?:#{1,6}\s*)?\**\s*COVERAGE\s*:", re.I)
DONE_LINE = re.compile(r"^\s*\**\s*DONE\b", re.I)
TOOLCALL = re.compile(r"get_method_definition\s*\(")
RETURN_LINE = re.compile(r"^\s*\**\s*RETURN\s*:", re.I)
REQ = re.compile(r"^\s*\d+\.\s*get_method_definition\(\{'method_name':\s*'([^']*)'")
PENDING_NONEMPTY = "PENDING COVERAGE (fetched but no COVERAGE block yet)"


def scan(path):
    r = {
        "iters": 0, "tool_calls": 0, "blocked": 0, "no_body": 0, "overloaded": 0,
        "resp": 0, "cov_resp": 0, "done_resp": 0, "drift_resp": 0,
        "nocov": False, "success": False, "maxiter": False,
        "early_done": False, "max_streak": 0, "path_methods": None,
        "out_tokens": 0,
    }
    in_resp = False
    cur = []              # lines of the response being accumulated
    prompt_pending = False  # pending-coverage state of the prompt for this turn
    reqs = []

    def flush():
        if not cur:
            return
        r["resp"] += 1
        has_cov = any(COV_LINE.match(l) for l in cur)
        has_done = any(DONE_LINE.match(l) for l in cur)
        has_tool = any(TOOLCALL.search(l) for l in cur)
        has_ret = any(RETURN_LINE.match(l) for l in cur)
        if has_cov:
            r["cov_resp"] += 1
        if has_done:
            r["done_resp"] += 1
            if prompt_pending and not has_cov:
                r["early_done"] = True
        if not (has_cov or has_done or has_tool or has_ret):
            r["drift_resp"] += 1
        cur.clear()

    with open(path, errors="replace") as fh:
        for ln in fh:
            if in_resp:
                if RESP_STOP.match(ln):
                    flush()
                    in_resp = False
                else:
                    cur.append(ln)
                    continue
            i = ln.find(RESP_START)
            if i != -1 and "Prompt given" not in ln:
                flush()
                in_resp = True
                cur.append(ln[i + len(RESP_START):])
                continue
            if ln.startswith("[ITERATION"):
                r["iters"] += 1
            elif "Prompt given:" in ln:
                prompt_pending = PENDING_NONEMPTY in ln
            elif "REPEAT BLOCKED" in ln:
                r["blocked"] += 1
            elif "No method body found" in ln:
                r["no_body"] += 1
                if "available signatures" in ln:
                    r["overloaded"] += 1
            elif "No method_coverage assembled" in ln:
                r["nocov"] = True
            elif ln.startswith("SUCCESS!"):
                r["success"] = True
            elif "Reached max iterations" in ln:
                r["maxiter"] = True
            elif ln.startswith("Tool calls:"):
                r["tool_calls"] = int(ln.split(":")[1].strip() or 0)
            elif ln.startswith("Execution path identified:"):
                m = re.search(r"(\d+)", ln)
                r["path_methods"] = int(m.group(1)) if m else 0
            else:
                m = REQ.match(ln)
                if m:
                    reqs.append(m.group(1))
                elif "Tokens —" in ln:
                    m = re.search(r"Output:\s*([\d,]+)", ln)
                    if m:
                        r["out_tokens"] += int(m.group(1).replace(",", ""))
    flush()

    streak = best = 0
    prev = None
    for q in reqs:
        streak = streak + 1 if q == prev else 1
        best = max(best, streak)
        prev = q
    r["max_streak"] = best
    return r


rows = []
for proj, basetag in PAIRS.items():
    # base logs live in <proj>_results_new, fine-tuned logs in <proj>_results_nav
    for d in (f"{proj}_results_new", f"{proj}_results_nav"):
        for f in glob.glob(f"{d}/experiment_log_*.txt"):
            b = os.path.basename(f)
            if "_run1_navbench-gemma3-12b-sft" in b:
                model = "SFT"
            elif f"_{basetag}_google-gemma-3-12b-it" in b:
                model = "base"
            else:
                continue
            r = scan(f)
            r["proj"], r["model"], r["file"] = proj, model, b
            if not r["success"] and not r["nocov"]:
                outcome = "crashed"
            elif r["nocov"]:
                outcome = "no_coverage_unparsed" if r["cov_resp"] else "no_coverage_empty"
            elif r["maxiter"]:
                outcome = "truncated_at_cap"
            else:
                outcome = "clean_done"
            r["outcome"] = outcome
            r["assembled"] = outcome in ("clean_done", "truncated_at_cap")
            rows.append(r)

OUTCOMES = ["clean_done", "truncated_at_cap", "no_coverage_unparsed",
            "no_coverage_empty", "crashed"]


def pct(n, d):
    return f"{100*n/d:5.1f}%" if d else "    - "


print("=" * 96)
print("TERMINAL OUTCOME  (one run = one mutant x model)")
print("=" * 96)
hdr = f"{'project':7}{'model':6}{'N':>5}  " + "".join(f"{o:>22}" for o in OUTCOMES)
print(hdr)
for proj in list(PAIRS) + ["ALL"]:
    for model in ("base", "SFT"):
        sel = [r for r in rows if r["model"] == model and (proj == "ALL" or r["proj"] == proj)]
        if not sel:
            continue
        c = collections.Counter(r["outcome"] for r in sel)
        n = len(sel)
        cells = "".join(f"{str(c[o])+' ('+pct(c[o], n).strip()+')':>22}" for o in OUTCOMES)
        print(f"{proj:7}{model:6}{n:>5}  {cells}")
    if proj == "Lang":
        print("-" * 96)

print()
print("=" * 96)
print("MECHANISMS  (rate = runs with >=1 occurrence; means over all runs)")
print("=" * 96)
print(f"{'project':7}{'model':6}{'N':>5}{'blocked':>9}{'no_body':>9}{'overload':>9}"
      f"{'drift':>8}{'earlyDONE':>10}{'stall>=3':>9}{'iters':>7}{'calls':>7}"
      f"{'blk/call':>9}{'covblks':>8}")
for proj in list(PAIRS) + ["ALL"]:
    for model in ("base", "SFT"):
        sel = [r for r in rows if r["model"] == model and (proj == "ALL" or r["proj"] == proj)]
        if not sel:
            continue
        n = len(sel)
        blk = sum(r["blocked"] for r in sel)
        cal = sum(r["tool_calls"] for r in sel)
        pm = [r["cov_resp"] for r in sel]
        print(
            f"{proj:7}{model:6}{n:>5}"
            f"{pct(sum(1 for r in sel if r['blocked']), n):>9}"
            f"{pct(sum(1 for r in sel if r['no_body']), n):>9}"
            f"{pct(sum(1 for r in sel if r['overloaded']), n):>9}"
            f"{pct(sum(1 for r in sel if r['drift_resp']), n):>8}"
            f"{pct(sum(1 for r in sel if r['early_done']), n):>10}"
            f"{pct(sum(1 for r in sel if r['max_streak'] >= 3), n):>9}"
            f"{statistics.mean(r['iters'] for r in sel):>7.1f}"
            f"{statistics.mean(r['tool_calls'] for r in sel):>7.1f}"
            f"{pct(blk, cal):>9}"
            f"{(statistics.mean(pm) if pm else 0):>8.1f}")
    if proj == "Lang":
        print("-" * 96)

print()
print("=" * 96)
print("THE SPLIT THAT MATTERS: runs that assembled NO coverage")
print("=" * 96)
for model in ("base", "SFT"):
    sel = [r for r in rows if r["model"] == model and r["nocov"]]
    n = len(sel)
    unp = sum(1 for r in sel if r["cov_resp"])
    print(f"  {model:5} no-coverage runs = {n:4}   "
          f"emitted a COVERAGE block anyway (parser lost it) = {unp:3} ({pct(unp, n).strip()})   "
          f"emitted nothing = {n-unp:4} ({pct(n-unp, n).strip()})")

print()
print("Paired outcome (same mutant, both models produced-coverage yes/no):")
by_mut = collections.defaultdict(dict)
for r in rows:
    key = (r["proj"], re.sub(r"_run\d+_.*$", "", r["file"]))
    by_mut[key][r["model"]] = r
both = [v for v in by_mut.values() if len(v) == 2]
t = collections.Counter()
for v in both:
    t[(v["base"]["assembled"], v["SFT"]["assembled"])] += 1
print(f"  paired mutants               : {len(both)}")
print(f"  both produced coverage       : {t[(True, True)]}")
print(f"  base only (SFT regressed)    : {t[(True, False)]}")
print(f"  SFT only  (SFT recovered)    : {t[(False, True)]}")
print(f"  neither                      : {t[(False, False)]}")
b, c = t[(True, False)], t[(False, True)]
if b + c:
    chi = (abs(b - c) - 1) ** 2 / (b + c)
    print(f"  McNemar chi2 (cc) = {chi:.1f} on discordant {b+c}  "
          f"({'p < 0.001' if chi > 10.83 else 'p >= 0.001'})")
