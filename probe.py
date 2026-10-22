"""probe.py — ask the model to justify the step it just took, without changing
the step it takes.

Why a probe rather than a THOUGHT in the main prompt: the fine-tuned model was
trained on 4,335 turns of the current bare-action grammar. Requiring it to emit
rationale inline would put it out of distribution, and the resulting failures
would measure the format change rather than the model. The probe leaves the
agent loop byte-identical -- same prompt, same grammar, same actions, so results
stay comparable to the published runs -- and asks its question in a SEPARATE
call whose answer never re-enters the loop.

The honest caveat: a justification produced after the fact is not guaranteed to
be the model's real reason; models confabulate. That is why every question here
demands SPECIFIC, CHECKABLE claims (a call site that must exist in code already
shown, parameter types that must match the requested signature, a branch
direction that must match ground truth) rather than open narrative. Prose cannot
be scored; claims can.

Enable with:  export PROBE_MODE=1
Cost: one extra LLM call per step.
"""
from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List, Optional

from llm_client import MLXClient

MAX_ANSWER_TOKENS = int(os.environ.get("PROBE_MAX_TOKENS", 400))

NAV_Q = """You just requested this method body:
  {target}

Answer ONLY in the format below. No prose, no code fences, no extra lines.

SITE: <the exact source line, copied verbatim from code you have ALREADY been shown, that calls this method>
TYPES: <the static declared type of each argument at that call site, comma-separated, or NONE>
ALTERNATIVES: <other signatures you considered and rejected, comma-separated, or NONE>
CONFIDENCE: <high|medium|low>"""

COV_Q = """You just emitted a COVERAGE block for:
  {target}

For EACH conditional line you marked as executed, output exactly one line.
No prose, no code fences.

LINE <number> | <the predicate source text> | <TRUE or FALSE or 'N iterations'> | <why, 15 words max>

After those lines, output exactly one final line:
CONFIDENCE: <high|medium|low>"""

DONE_Q = """You just declared the analysis DONE.

Answer ONLY in the format below. No prose.

UNCOVERED: <methods reached by this test that you did NOT emit coverage for, comma-separated, or NONE>
WHY_SAFE: <why stopping now is correct, 20 words max>
CONFIDENCE: <high|medium|low>"""


_WARNED = False


FAILURE_Q = """The test above FAILS on this version of the project. You have just
finished tracing it: the methods you fetched, the coverage you emitted, and the
RETURN values you derived are all shown above.

Using ONLY that traced evidence, state why the test fails.

Answer ONLY in the format below. No prose, no code fences, no extra lines.

EXCEPTION: <fully qualified exception class the test throws>
EXPECTED: <the value the failing assertion expects, or NONE>
ACTUAL: <the value actually produced, or NONE>
CAUSE: <fully.qualified.Class:method(paramTypes)>:<line number>
WHY: <one sentence, 25 words max>
CONFIDENCE: <high|medium|low>"""


SUSPECTS_Q = """The test above FAILS because of a defect in the production code.
You have finished tracing it: the methods you fetched, the coverage you emitted,
the RETURN values you derived, and the STACK TRACE at the top are your evidence.

Rank the 5 most suspicious PRODUCTION methods — the ones most likely to contain
the defect — most suspicious first.

Rules:
- Production methods only. NEVER a test class (no name ending in Test / Tests),
  NEVER a JDK or framework class.
- Prefer methods whose bodies you have been shown.
- Each method on its own line, in exactly this form.

Answer ONLY in the format below. No prose, no code fences, no extra lines.

SUSPECT_1: <fully.qualified.Class:method(paramTypes)> | <why, 15 words max>
SUSPECT_2: <fully.qualified.Class:method(paramTypes)> | <why, 15 words max>
SUSPECT_3: <fully.qualified.Class:method(paramTypes)> | <why, 15 words max>
SUSPECT_4: <fully.qualified.Class:method(paramTypes)> | <why, 15 words max>
SUSPECT_5: <fully.qualified.Class:method(paramTypes)> | <why, 15 words max>
CONFIDENCE: <high|medium|low>"""


def suspects_probe_enabled() -> bool:
    """Terminal top-5 fault-localization probe (SUSPECTS_PROBE=1)."""
    return (os.environ.get("SUSPECTS_PROBE") == "1"
            and bool(os.environ.get("TRAJECTORY_DIR")))


def failure_probe_enabled() -> bool:
    """Terminal failure-reason probe. Independent of PROBE_MODE: it fires once
    per run, at the end, and never alters the agent loop or the system prompt."""
    return (os.environ.get("FAILURE_PROBE") == "1"
            and bool(os.environ.get("TRAJECTORY_DIR")))


def enabled() -> bool:
    """Probing costs an extra LLM call per step, and the answer is only kept if
    trajectory recording is on — so require both rather than silently paying for
    results that get thrown away."""
    global _WARNED
    if not os.environ.get("PROBE_MODE"):
        return False
    if not os.environ.get("TRAJECTORY_DIR"):
        if not _WARNED:
            print("⚠ PROBE_MODE is set but TRAJECTORY_DIR is not — probe answers "
                  "would be discarded. Probing disabled. Set TRAJECTORY_DIR.")
            _WARNED = True
        return False
    return True


def _question(kind: str, target: str) -> str:
    return {"navigation": NAV_Q, "coverage": COV_Q, "done": DONE_Q,
            "failure": FAILURE_Q, "suspects": SUSPECTS_Q,
            }[kind].format(target=target or "(unknown)")


def classify_step(tool_requests: List[Dict[str, Any]],
                  new_coverage: List[str],
                  done_signal: bool) -> tuple[Optional[str], str]:
    """(kind, target) for the step just taken, or (None, '') if not worth probing.

    Coverage is asked about first: a step that both emits coverage and fetches
    the next method is doing its reasoning in the COVERAGE block, which is the
    part that can be scored against ground truth.
    """
    if new_coverage:
        return "coverage", ", ".join(new_coverage)
    if tool_requests:
        args = (tool_requests[0].get("args") or {})
        return "navigation", args.get("method_name", "")
    if done_signal:
        return "done", ""
    return None, ""


def parse_answer(kind: str, text: str) -> Dict[str, Any]:
    """Pull the structured claims out so probe_metrics.py can score them."""
    out: Dict[str, Any] = {"confidence": None}
    m = re.search(r"^\s*CONFIDENCE\s*:\s*(high|medium|low)\s*$",
                  text, re.I | re.M)
    if m:
        out["confidence"] = m.group(1).lower()

    if kind == "navigation":
        for key in ("SITE", "TYPES", "ALTERNATIVES"):
            m = re.search(rf"^\s*{key}\s*:\s*(.+?)\s*$", text, re.I | re.M)
            val = m.group(1).strip() if m else None
            # a missing field must stay None, not swallow the next label
            if val and re.match(r"^(SITE|TYPES|ALTERNATIVES|CONFIDENCE)\s*:", val, re.I):
                val = None
            out[key.lower()] = val
    elif kind == "coverage":
        claims = []
        for m in re.finditer(
            r"^\s*LINE\s+(\d+)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*$",
            text, re.I | re.M,
        ):
            # models sometimes emit an extra '|' field (TRUE|1 iterations|reason);
            # the direction is always the first token of group 3
            direction = m.group(3).split("|")[0].strip()
            it = re.match(r"(\d+)\s*iterations?", direction, re.I)
            claims.append({
                "line": int(m.group(1)),
                "predicate": m.group(2),
                "direction": direction.upper() if not it else "ITERATIONS",
                "iterations": int(it.group(1)) if it else None,
                "reason": m.group(4),
            })
        out["claims"] = claims
    elif kind == "failure":
        for key in ("EXCEPTION", "EXPECTED", "ACTUAL", "CAUSE", "WHY"):
            m = re.search(rf"^\s*{key}\s*:\s*(.+?)\s*$", text, re.I | re.M)
            v = m.group(1).strip() if m else None
            # a missing field must stay None rather than absorbing the next label
            if v and re.match(r"^(EXCEPTION|EXPECTED|ACTUAL|CAUSE|WHY|CONFIDENCE)\s*:",
                              v, re.I):
                v = None
            out[key.lower()] = None if (v and v.upper() == "NONE") else v
    elif kind == "suspects":
        suspects = []
        for m in re.finditer(r"^\s*SUSPECT_(\d)\s*:\s*(.+?)\s*$", text, re.I | re.M):
            body = m.group(2)
            sig, _, why = body.partition("|")
            sig = sig.strip()
            if not sig or sig.upper() in ("NONE", "N/A", "-"):
                continue
            suspects.append({"rank": int(m.group(1)), "method": sig,
                             "why": why.strip() or None})
        suspects.sort(key=lambda x: x["rank"])
        out["suspects"] = suspects
    elif kind == "done":
        for key in ("UNCOVERED", "WHY_SAFE"):
            m = re.search(rf"^\s*{key}\s*:\s*(.+?)\s*$", text, re.I | re.M)
            out[key.lower()] = m.group(1) if m else None
    return out


def run_probe(messages: List[Dict[str, str]], response: str, kind: str,
              target: str) -> Optional[Dict[str, Any]]:
    """One extra call: original context + the model's own output + the question.

    `messages` is NOT mutated -- the probe conversation is built as a copy, and
    nothing it returns is fed back into the agent loop.
    """
    # The terminal failure probe has its own gate (FAILURE_PROBE) and must not
    # require PROBE_MODE, which turns on per-step probing.
    allowed = (failure_probe_enabled() if kind == "failure"
               else suspects_probe_enabled() if kind == "suspects"
               else enabled())
    if not allowed or not kind:
        return None
    question = _question(kind, target)
    convo = list(messages) + [
        {"role": "assistant", "content": response},
        {"role": "user", "content": question},
    ]
    client = MLXClient(max_tokens=MAX_ANSWER_TOKENS)
    started = time.time()
    answer, usage = client.call(convo)
    meta = getattr(client, "last_meta", {}) or {}

    if answer.startswith("Error:"):
        print(f"  ⚠ probe failed: {answer[:80]}")
        return {"kind": kind, "target": target, "question": question,
                "answer": None, "error": answer, "usage": {},
                "finish_reason": meta.get("finish_reason"),
                "latency_s": round(time.time() - started, 3), "parsed": {}}

    parsed = parse_answer(kind, answer)
    # Print the FULL answer, not a summary. The state dict is not a safe place to
    # keep the only copy: 19,417 probe answers were lost once because the carrier
    # key was dropped between graph nodes. The log is the backup.
    print(f"  🔍 probe[{kind}] confidence={parsed.get('confidence')} "
          f"({len(answer)} chars)")
    print(f"  🔍 probe_answer_begin[{kind}]")
    print(answer)
    print("  🔍 probe_answer_end")
    return {
        "kind": kind, "target": target, "question": question, "answer": answer,
        "error": None, "usage": usage,
        "finish_reason": meta.get("finish_reason"),
        "latency_s": round(time.time() - started, 3), "parsed": parsed,
    }


def run_failure_probe(state) -> Optional[Dict[str, Any]]:
    """Fire the failure question ONCE, after the agent loop has finished.

    Uses the run's final message list, which already contains the accumulated
    tool history, RETURN values and emitted coverage — i.e. the model is asked to
    convert its own tracing into a diagnosis. Nothing is fed back into the loop,
    so the coverage run is bit-for-bit what it would have been without this.
    """
    if not failure_probe_enabled():
        return None
    messages = state.get("messages") or []
    if not messages:
        return None
    res = run_probe(messages, state.get("llm_response", ""), "failure",
                    state.get("test_name", ""))
    if res:
        p = res.get("parsed") or {}
        print(f"🎯 FAILURE probe: {p.get('exception')} | cause={p.get('cause')} "
              f"| conf={p.get('confidence')}")
    return res


def run_suspects_probe(state) -> Optional[Dict[str, Any]]:
    """Fire the top-5 suspects question ONCE, after the agent loop has finished.

    Same contract as run_failure_probe: the run's final message list (accumulated
    tool history + RETURN values + coverage + the STACK TRACE in the system
    prompt) is the evidence; nothing is fed back into the loop.
    """
    if not suspects_probe_enabled():
        return None
    messages = state.get("messages") or []
    if not messages:
        return None
    res = run_probe(messages, state.get("llm_response", ""), "suspects",
                    state.get("test_name", ""))
    if res:
        p = res.get("parsed") or {}
        top = (p.get("suspects") or [{}])
        print(f"🎯 SUSPECTS probe: {len(p.get('suspects') or [])} ranked | "
              f"top1={ (top[0].get('method') if top else None) } "
              f"| conf={p.get('confidence')}")
    return res
