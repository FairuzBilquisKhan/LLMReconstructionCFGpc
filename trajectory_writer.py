"""trajectory_writer.py — record a structured trajectory for each agent run.

Emits the SAME schema as build_trajectories.py (which reconstructs trajectories
from old experiment_log_*.txt dumps), so analyses run unchanged over both. The
native path is strictly better: tool observations are stored in full instead of
the 100-char preview the log prints, and nothing depends on parsing stdout.

Wiring (4 call sites in graph_nodes.py, all additive — no prompt text changes):
    initialize_node      traj_init(state)
    llm_call_node        traj_step(state, messages, response, usage, latency)
    execute_tools_node   traj_observe(state, request, result)
    generate_report_node traj_write(state)

Off unless TRAJECTORY_DIR is set, so it cannot disturb existing runs:
    export TRAJECTORY_DIR=data/trajectories/live
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict

COV = re.compile(r"^[ \t]*(?:#{1,6}[ \t]*)?\*{0,2}[ \t]*COVERAGE[ \t]*:[ \t]*(\S.*?)[ \t]*$", re.I | re.M)
RET = re.compile(r"^[ \t]*\*{0,2}[ \t]*RETURN[ \t]*:[ \t]*(\S.*?)[ \t]*->[ \t]*(.*?)[ \t]*$", re.I | re.M)
DONE = re.compile(r"^[ \t]*\*{0,2}[ \t]*DONE\b", re.I | re.M)
SIM_OBS = re.compile(
    r"^\s*(?:\[\d+\]\s*get_method_definition\(|ITERATION \d+\b|"
    r"METHODS RETRIEVED SO FAR|RETURN VALUES TRACED SO FAR|"
    r"PENDING COVERAGE|NEXT STEP:)|No method body found|REPEAT BLOCKED",
    re.M)


def enabled() -> bool:
    return bool(os.environ.get("TRAJECTORY_DIR"))


def traj_init(state: Dict[str, Any]) -> None:
    if enabled():
        state["trajectory"] = []


def traj_step(state: Dict[str, Any], messages, response: str,
              usage: Dict[str, Any] | None, latency: float,
              meta: Dict[str, Any] | None = None) -> None:
    """One LLM call. Store the user turn only; the system prompt is constant.

    `meta` carries what the old stdout logs never captured: finish_reason (was
    the generation truncated at max_tokens?), wall-clock timestamps, and the
    sampling params that produced this run.
    """
    if not enabled():
        return
    meta = meta or {}
    if meta.get("sampling"):
        state.setdefault("_traj_sampling", meta["sampling"])
    steps = state.setdefault("trajectory", [])
    steps.append({
        "step": len(steps) + 1,
        "user_message": next((m.get("content", "") for m in messages
                              if m.get("role") == "user"), ""),
        "response": response,
        "usage": usage or {},
        "latency_s": round(latency, 3),
        "finish_reason": meta.get("finish_reason"),
        "truncated": meta.get("finish_reason") == "length",
        "request_ts": meta.get("request_ts"),
        "response_ts": meta.get("response_ts"),
        "response_id": meta.get("response_id"),
        "probe": None,
        "actions": [],
        "observations": [],
        "emitted": {
            "coverage_blocks": [m.group(1) for m in COV.finditer(response)],
            "returns": [[m.group(1), m.group(2)] for m in RET.finditer(response)],
            "done": bool(DONE.search(response)),
        },
        "labels": {"protocol_violation": bool(SIM_OBS.search(response))},
    })


def traj_probe(state: Dict[str, Any], probe: Dict[str, Any] | None) -> None:
    """Attach a probe result to the step currently being recorded."""
    if not enabled() or not probe:
        return
    steps = state.get("trajectory") or []
    if steps:
        steps[-1]["probe"] = probe


def _status(text: str) -> str:
    if text.startswith("REPEAT BLOCKED"):
        return "blocked"
    if "available signatures" in text:
        return "overloaded"
    if "No method body found" in text:
        return "no_body"
    if text.startswith("Error") or text.startswith("Unknown tool"):
        return "error"
    return "ok"


def traj_observe(state: Dict[str, Any], request: Dict[str, Any], result: str) -> None:
    """Full, untruncated observation — the advantage over log reconstruction."""
    if not enabled():
        return
    steps = state.get("trajectory") or []
    if not steps:
        return
    steps[-1]["actions"].append({"type": request.get("type"),
                                 "args": request.get("args", {})})
    steps[-1]["observations"].append({"status": _status(result), "text": result})


def traj_write(state: Dict[str, Any]) -> str | None:
    if not enabled():
        return None
    steps = state.get("trajectory") or []

    # derived per-step labels (same definitions as build_trajectories.py)
    seen, bodies, emitted = set(), set(), set()
    prev_sig, streak = None, 0
    for st in steps:
        sig = json.dumps(st["actions"], sort_keys=True) if st["actions"] else None
        streak = streak + 1 if (sig and sig == prev_sig) else (1 if sig else 0)
        prev_sig = sig
        new_body = False
        for o in st["observations"]:
            m = re.search(r"^\s*Method:\s*(\S.*?)\s*$", o["text"], re.M)
            if m and m.group(1) not in bodies:
                bodies.add(m.group(1))
                new_body = True
        blocks = st["emitted"]["coverage_blocks"]
        fresh = [b for b in blocks if b not in emitted]
        emitted.update(blocks)
        productive = bool(new_body or fresh or st["emitted"]["done"])
        st["labels"].update({
            "repeat": bool(sig and sig in seen),
            "blocked": any(o["status"] == "blocked" for o in st["observations"]),
            "productive": productive, "slop": not productive,
            "loop_len": streak, "redundant_coverage": bool(blocks and not fresh),
            "new_blocks": len(fresh),
        })
        if sig:
            seen.add(sig)

    mid = state.get("mutation_id") or "unmutated"
    version = str(mid).split("_")[0]
    traj = {
        "instance_id": mid,
        "project": state.get("project_name", ""),
        "version": version,
        "model": os.environ.get("LLM_MODEL", ""),
        "run": os.environ.get("RUN_NUMBER"),
        "config": {"max_iterations": state.get("max_iterations"),
                   "full_method_body": state.get("full_method_body", False),
                   "sampling": state.get("_traj_sampling") or {},
                   "probe_mode": bool(os.environ.get("PROBE_MODE"))},
        "system": next((m.get("content", "") for m in (state.get("messages") or [])
                        if m.get("role") == "system"), ""),
        "steps": steps,
        "outcome": {
            "terminal": ("error" if state.get("error") else
                         "no_coverage_empty" if not state.get("method_coverage")
                         else "clean_done"),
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
            "truncated_steps": sum(1 for s in steps if s.get("truncated")),
            "probed_steps": sum(1 for s in steps if s.get("probe")),
            "methods_covered": len(state.get("method_coverage") or {}),
            "failure_prediction": state.get("failure_prediction"),
            "suspects_prediction": state.get("suspects_prediction"),
            "error": state.get("error") or None,
        },
    }
    out = Path(os.environ["TRAJECTORY_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(mid))
    model = re.sub(r"[^A-Za-z0-9_.-]", "-", os.environ.get("LLM_MODEL", "model"))
    path = out / f"traj_{safe}_run{os.environ.get('RUN_NUMBER','0')}_{model}.json"
    path.write_text(json.dumps(traj, indent=1), encoding="utf-8")
    print(f"✓ Trajectory saved to: {path}")
    return str(path)
