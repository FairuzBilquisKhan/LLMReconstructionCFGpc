#!/usr/bin/env python3
"""show_trajectory.py — render a recorded trajectory as readable text.

The JSON is for analysis; this is for reading. One block per step:
    STEP n   what the model said  ->  what the tool returned
Observations are truncated to --obs chars (default 200) since method bodies
dominate otherwise; pass --full to see everything.

    python show_trajectory.py <file.json> [--obs 200] [--full]
    python show_trajectory.py --find never_resolved --model sft --limit 3
"""
import argparse, glob, json, sys, textwrap

W = 78

def status_mark(s):
    return {"ok": "OK", "blocked": "BLOCKED", "no_body": "NO BODY",
            "overloaded": "OVERLOAD", "error": "ERROR"}.get(s, s.upper())

def render(t, obs_chars=200, full=False):
    o = t["outcome"]
    out = []
    out.append("=" * W)
    out.append(f"{t['instance_id']}   model={t['model']}   run={t['run']}")
    out.append(f"terminal={o['terminal']}  steps={o['iterations']}  "
               f"calls={o['tool_calls']}  blocked={o['blocked_calls']}  "
               f"covered={o['methods_covered']}  max_loop={o['max_loop_len']}")
    out.append("=" * W)
    sysmsg = t.get("system", "")
    if "TEST NAME:" in sysmsg:
        name = sysmsg.split("TEST NAME:")[1].split("\n")[0].strip()
        out.append(f"TEST: {name}")
        out.append("")
    for s in t["steps"]:
        lab = []
        L = s.get("labels") or {}
        if L.get("repeat"): lab.append("repeat")
        if L.get("blocked"): lab.append("blocked")
        if L.get("slop"): lab.append("slop")
        if L.get("protocol_violation"): lab.append("PROTOCOL-VIOLATION")
        if s.get("truncated"): lab.append("TRUNCATED")
        if L.get("loop_len", 0) >= 3: lab.append(f"loop x{L['loop_len']}")
        tag = ("   [" + ", ".join(lab) + "]") if lab else ""
        out.append(f"--- STEP {s['step']}{tag}")
        resp = s["response"] if full else s["response"][:400]
        for line in resp.splitlines() or [""]:
            out.append("  > " + line)
        if len(s["response"]) > 400 and not full:
            out.append("  > ...")
        for a, ob in zip(s["actions"], s["observations"]):
            nm = (a.get("args") or {}).get("method_name", "")
            out.append(f"  CALL  {nm}")
            txt = ob["text"] if full else ob["text"][:obs_chars]
            first = txt.splitlines()[0] if txt.splitlines() else ""
            out.append(f"  ->    [{status_mark(ob['status'])}] {first}")
            for line in txt.splitlines()[1:6 if not full else None]:
                out.append(f"        {line}")
            if not full and len(ob["text"]) > obs_chars:
                out.append("        ...")
        if s.get("probe"):
            p = s["probe"]
            out.append(f"  PROBE [{p['kind']}] {(p.get('answer') or '')[:150]}")
        out.append("")
    return "\n".join(out)


def triage(t):
    st, o = t["steps"], t["outcome"]
    if not st: return "no_steps"
    if o["terminal"] == "error": return "runtime_error"
    obs = [ob for s in st for ob in s["observations"]]
    ok = sum(1 for ob in obs if ob["status"] == "ok")
    covered = o["methods_covered"] > 0
    if not obs: return "never_called_tool"
    if ok == 0: return "never_resolved_any_method"
    if not covered:
        if o["max_loop_len"] >= 3: return "loop_stall_no_output"
        return "fetched_but_no_coverage"
    if any(s["labels"].get("protocol_violation") for s in st): return "ok_protocol_violation"
    if o["max_loop_len"] >= 3: return "ok_with_loop_stall"
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--find", help="failure class to search for")
    ap.add_argument("--model", choices=["sft", "base"], default="sft")
    ap.add_argument("--limit", type=int, default=1)
    ap.add_argument("--obs", type=int, default=200)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--dir", default="data/trajectories/live")
    a = ap.parse_args()

    if a.file:
        print(render(json.load(open(a.file)), a.obs, a.full)); return 0

    tag = "navbench" if a.model == "sft" else "google"
    n = 0
    for f in sorted(glob.glob(f"{a.dir}/*run6*.json")):
        t = json.load(open(f))
        if tag not in (t["model"] or ""): continue
        if a.find and triage(t) != a.find: continue
        print(render(t, a.obs, a.full))
        print(f"[file] {f}\n")
        n += 1
        if n >= a.limit: break
    if not n: print("no match", file=sys.stderr)
    return 0

if __name__ == "__main__":
    sys.exit(main())
