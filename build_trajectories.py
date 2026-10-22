#!/usr/bin/env python3
"""build_trajectories.py — recover structured agent trajectories from the
experiment_log_*.txt dumps, so trajectory-level failure analysis needs no re-run.

Why this works: llm_call_node prints the FULL message list as a repr
(graph_nodes.py:766) and the FULL response (:792), so every step is recoverable
losslessly. Tool results are printed truncated to 100 chars (:1043), but the full
text reappears in the NEXT step's prompt under 'METHODS RETRIEVED SO FAR' — so
observations are reconstructed from the last prompt that contains them. Only the
final step's observation can be truncated (nothing follows it).

Schema (one JSON object per run, JSONL, gzipped per project):

  instance_id, project, version, model, run, config{...}
  system                       -- constant per run, stored once
  steps[]                      -- one per LLM call
    step, user_message, response, usage{}, latency_s
    actions[]      {type, args, raw}
    observations[] {status, text}     status: ok|blocked|no_body|overloaded|error
    emitted        {coverage_blocks[], returns[], done}
    labels         {repeat, blocked, productive, slop, loop_len}
  outcome{terminal, iterations, tool_calls, methods_covered, ...}

Usage:
    python build_trajectories.py --projects Chart,Cli,Csv,Lang
    python build_trajectories.py --projects Csv --out-dir data/trajectories
"""
from __future__ import annotations

import argparse
import ast
import gzip
import json
import os
import re
import sys
from pathlib import Path

ITER = re.compile(r"^\[ITERATION (\d+)/(\d+)\]")
PROMPT = re.compile(r"Prompt given: ")
RESP_HEAD = re.compile(r"Response received in ([\d.]+)s \((\d+) chars\)")
RESP = "Response preview: "
RESP_STOP = re.compile(
    r"^(Tool requests:|Executing \d+ tool|Calling LLM|ANALYSIS COMPLETE|"
    r"={10,}|\[ITERATION|SUCCESS!|No tool|Parsed coverage for|Popped |"
    r"Method: |Skipping |Rejected |⚠|📊|📨|📬|✓|✗|⊘)")
# inline per-call result preview: '     → ...' / '     ⊘ REPEAT BLOCKED...'
PREVIEW = re.compile(r"^\s+[→⊘]\s*(.*?)\s*$")


def norm_sig(s: str) -> str:
    """Match build_prompt_node's dedup: whitespace-insensitive method name."""
    return re.sub(r"\s+", "", s or "")
USAGE = re.compile(r"Tokens — Input: ([\d,]+), Output: ([\d,]+), total: ([\d,]+)")
REQ = re.compile(r"^\s*\d+\.\s*(\w+)\(({.*})\)\s*$")
COV = re.compile(r"^[ \t]*(?:#{1,6}[ \t]*)?\*{0,2}[ \t]*COVERAGE[ \t]*:[ \t]*(\S.*?)[ \t]*$", re.I | re.M)
RET = re.compile(r"^[ \t]*\*{0,2}[ \t]*RETURN[ \t]*:[ \t]*(\S.*?)[ \t]*->[ \t]*(.*?)[ \t]*$", re.I | re.M)
DONE = re.compile(r"^[ \t]*\*{0,2}[ \t]*DONE\b", re.I | re.M)
# '[3] get_method_definition({...})' then a dashed rule then the result body
# The model writing the ENVIRONMENT's turn -- simulating a tool result or the
# next user message. The system prompt forbids this ("you must NEVER write your
# own version of what the tool will return"), so any hit is a protocol violation.
SIM_OBS = re.compile(
    r"^\s*(?:\[\d+\]\s*get_method_definition\(|ITERATION \d+\b|"
    r"METHODS RETRIEVED SO FAR|RETURN VALUES TRACED SO FAR|"
    r"PENDING COVERAGE|NEXT STEP:)|No method body found|REPEAT BLOCKED",
    re.M)
OBS_BLOCK = re.compile(
    r"^\[(\d+)\]\s*(\w+)\((\{[^\n]*?\})\)[ \t]*\n-{10,}[ \t]*\n(.*?)(?=\n\[\d+\]\s*\w+\(|\Z)",
    re.S | re.M)


def classify(text: str) -> str:
    if text.startswith("REPEAT BLOCKED"):
        return "blocked"
    if "available signatures" in text:
        return "overloaded"
    if "No method body found" in text:
        return "no_body"
    if text.startswith("Error") or text.startswith("Unknown tool"):
        return "error"
    return "ok"


def parse_log(path: Path) -> dict | None:
    steps, prompts = [], []
    cur = None            # step under construction
    resp_lines, in_resp = [], False
    nocov = success = maxiter = False
    mutation_id = model = None
    max_iters = None

    with open(path, errors="replace") as fh:
        for ln in fh:
            if in_resp:
                if RESP_STOP.match(ln):
                    in_resp = False
                    if cur is not None:
                        cur["response"] = "".join(resp_lines).strip()
                else:
                    resp_lines.append(ln)
                    continue

            m = ITER.match(ln)
            if m:
                if cur is not None:
                    steps.append(cur)
                cur = {"step": int(m.group(1)), "user_message": "", "response": "",
                       "usage": {}, "latency_s": None, "actions": [],
                       "observations": [], "emitted": {}, "labels": {}}
                max_iters = int(m.group(2))
                continue

            if mutation_id is None and ln.startswith("Mutation ID:"):
                mutation_id = ln.split(":", 1)[1].strip()
                continue
            if model is None and "LLM Model:" in ln:
                model = ln.split(":", 1)[1].strip()
                continue

            i = ln.find("Prompt given: ")
            if i != -1:
                try:
                    msgs = ast.literal_eval(ln[i + len("Prompt given: "):].strip())
                except Exception:
                    msgs = None
                if msgs and cur is not None:
                    prompts.append(msgs)
                    cur["_msgs"] = msgs
                    cur["user_message"] = next(
                        (m2["content"] for m2 in msgs if m2["role"] == "user"), "")
                continue

            m = USAGE.search(ln)
            if m and cur is not None:
                cur["usage"] = {"prompt_tokens": int(m.group(1).replace(",", "")),
                                "completion_tokens": int(m.group(2).replace(",", "")),
                                "total_tokens": int(m.group(3).replace(",", ""))}
                continue

            m = RESP_HEAD.search(ln)
            if m and cur is not None:
                cur["latency_s"] = float(m.group(1))
                continue

            j = ln.find(RESP)
            if j != -1 and "Prompt given" not in ln:
                in_resp = True
                resp_lines = [ln[j + len(RESP):]]
                continue

            m = REQ.match(ln)
            if m and cur is not None:
                try:
                    args = ast.literal_eval(m.group(2))
                except Exception:
                    args = {"raw": m.group(2)}
                cur["actions"].append({"type": m.group(1), "args": args,
                                       "_preview": ""})
                continue

            m = PREVIEW.match(ln)
            if m and cur is not None and cur["actions"]:
                if not cur["actions"][-1]["_preview"]:
                    cur["actions"][-1]["_preview"] = m.group(1)
                continue

            if "No method_coverage assembled" in ln:
                nocov = True
            elif ln.startswith("SUCCESS!"):
                success = True
            elif "Reached max iterations" in ln:
                maxiter = True

    if in_resp and cur is not None:
        cur["response"] = "".join(resp_lines).strip()
    if cur is not None:
        steps.append(cur)
    if not steps:
        return None

    # ---- observations. The prompt dedupes tool history by canonicalised args
    # and renumbers it, so [idx] is NOT call order -- key by method name instead.
    # Per-call STATUS comes from the inline preview (accurate per call); the full
    # TEXT comes from the prompt block (truncated to 100 chars in the log).
    by_key: dict[str, str] = {}
    # The prompt carries the CUMULATIVE deduped tool history, so the last few
    # prompts already contain every unique result. Scanning all of them is
    # quadratic in trajectory length for no extra information.
    for msgs in prompts[-3:]:
        user = next((m["content"] for m in msgs if m["role"] == "user"), "")
        for m in OBS_BLOCK.finditer(user):
            try:
                a = ast.literal_eval(m.group(3))
            except Exception:
                continue
            k = norm_sig(a.get("method_name", ""))
            text = m.group(4).strip()
            if k and (k not in by_key or len(text) > len(by_key[k])):
                by_key[k] = text

    for st in steps:
        for act in st["actions"]:
            prev = act.pop("_preview", "")
            if prev.startswith("REPEAT BLOCKED"):
                st["observations"].append({"status": "blocked", "text": prev})
                continue
            full = by_key.get(norm_sig(act["args"].get("method_name", "")), "")
            if not full:
                st["observations"].append(
                    {"status": "unrecovered" if not prev else classify(prev),
                     "text": prev})
                continue
            st["observations"].append({"status": classify(full), "text": full})

    # ---- per-step emissions + labels
    seen: set[str] = set()
    known_bodies: set[str] = set()
    emitted_blocks: set[str] = set()
    streak, prev_sig = 0, None
    for st in steps:
        r = st["response"]
        st["emitted"] = {
            "coverage_blocks": [m.group(1) for m in COV.finditer(r)],
            "returns": [[m.group(1), m.group(2)] for m in RET.finditer(r)],
            "done": bool(DONE.search(r)),
        }
        sig = json.dumps(st["actions"], sort_keys=True) if st["actions"] else None
        streak = streak + 1 if (sig and sig == prev_sig) else (1 if sig else 0)
        prev_sig = sig
        repeat = bool(sig and sig in seen)
        if sig:
            seen.add(sig)
        blocked = any(o["status"] == "blocked" for o in st["observations"])
        new_body = False
        for o in st["observations"]:
            m = re.search(r"^\s*Method:\s*(\S.*?)\s*$", o["text"], re.M)
            if m and m.group(1) not in known_bodies:
                known_bodies.add(m.group(1))
                new_body = True
        blocks = st["emitted"]["coverage_blocks"]
        fresh = [b for b in blocks if b not in emitted_blocks]
        emitted_blocks.update(blocks)
        sim = bool(SIM_OBS.search(r))
        productive = bool(new_body or fresh or st["emitted"]["done"])
        st["labels"] = {
            "repeat": repeat, "blocked": blocked,
            "productive": productive, "slop": not productive,
            "loop_len": streak,
            "protocol_violation": sim,
            "redundant_coverage": bool(blocks and not fresh),
            "new_blocks": len(fresh),
        }
        st.pop("_msgs", None)

    terminal = ("crashed" if not success and not nocov else
                "no_coverage_unparsed" if nocov and any(
                    s["emitted"]["coverage_blocks"] for s in steps) else
                "no_coverage_empty" if nocov else
                "truncated_at_cap" if maxiter else "clean_done")

    base = path.name
    run = int(re.search(r"_run(\d+)_", base).group(1)) if re.search(r"_run(\d+)_", base) else None
    version = (mutation_id or "").split("_")[0]
    covered = sorted({c for s in steps for c in s["emitted"]["coverage_blocks"]})
    return {
        "instance_id": mutation_id or base,
        "project": version.split("-")[0] if version else "",
        "version": version,
        "model": model,
        "run": run,
        "source_log": str(path),
        "config": {"max_iterations": max_iters},
        "system": next((m["content"] for m in prompts[0] if m["role"] == "system"),
                       "") if prompts else "",
        "steps": steps,
        "outcome": {
            "terminal": terminal,
            "iterations": len(steps),
            "tool_calls": sum(len(s["actions"]) for s in steps),
            "blocked_calls": sum(1 for s in steps for o in s["observations"]
                                 if o["status"] == "blocked"),
            "productive_steps": sum(1 for s in steps if s["labels"]["productive"]),
            "slop_steps": sum(1 for s in steps if s["labels"]["slop"]),
            "max_loop_len": max((s["labels"]["loop_len"] for s in steps), default=0),
            "protocol_violations": sum(1 for s in steps
                                       if s["labels"]["protocol_violation"]),
            "redundant_emissions": sum(1 for s in steps
                                       if s["labels"]["redundant_coverage"]),
            "first_slop_step": next((s["step"] for s in steps
                                     if s["labels"]["slop"]), None),
            "methods_covered": len(covered),
            "coverage_blocks": covered,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projects", default="Chart,Cli,Csv,Lang")
    ap.add_argument("--dirs", default="{p}_results_new,{p}_results_nav",
                    help="comma-separated dir templates, {p} = project")
    ap.add_argument("--out-dir", default="data/trajectories")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    for proj in [p.strip() for p in args.projects.split(",") if p.strip()]:
        logs: list[Path] = []
        for tmpl in args.dirs.split(","):
            d = Path(tmpl.strip().format(p=proj))
            if d.is_dir():
                logs += sorted(d.glob("experiment_log_*.txt"))
        if args.limit:
            logs = logs[:args.limit]
        if not logs:
            print(f"  !! no logs for {proj}", file=sys.stderr)
            continue

        out = out_root / f"{proj}.jsonl.gz"
        n = bad = 0
        with gzip.open(out, "wt") as fh:
            for p in logs:
                try:
                    t = parse_log(p)
                except Exception as e:                       # noqa: BLE001
                    print(f"  !! {p.name}: {type(e).__name__}: {e}", file=sys.stderr)
                    bad += 1
                    continue
                if t is None:
                    bad += 1
                    continue
                fh.write(json.dumps(t) + "\n")
                n += 1
        mb = out.stat().st_size / 1e6
        print(f"{proj:6} {n:5} trajectories -> {out}  ({mb:.1f} MB)"
              + (f"  [{bad} skipped]" if bad else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
