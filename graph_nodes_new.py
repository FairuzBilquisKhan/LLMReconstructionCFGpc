"""Decomposed variant of `graph_nodes.py` — a new experimental arm, not a replacement.

`graph_nodes.py` asks the model to do eight jobs in one prompt. This module removes
three of them from the prompt and gives them to the harness instead:

  Edit 1 — TURN-TAKING is enforced by OpenAI `stop` sequences instead of prose.
           The model can no longer fabricate a tool response, because generation
           is cut the moment it starts one. ~20 lines of "if you find yourself
           about to type ... STOP" leave the prompt.

  Edit 6 — CONDITION COUNTS (the Cobertura *denominator*) are computed statically
           and written into the CFG marker: `<-- [CONDITION: 2 conds]`. The model
           is left with the numerator only — which conditions were evaluated, and
           to what value. The branch-arithmetic table leaves the prompt.

  Edit 7 — SERIALIZATION is done in code. The model emits one compact verdict per
           executed line (`451 1 0=T 1=F`); `a`-`e` are assembled here. The format
           section and both worked examples leave the prompt, and the whole class
           of ragged-list / `1/2`-as-hits errors becomes unrepresentable.

Everything else — the pending stack, the nonexistent-method list, DONE arbitration,
tool execution, reporting — is imported from `graph_nodes` unchanged, so fixes there
flow through automatically.

Contract preserved: `state['method_coverage']` entries are byte-identical in shape to
the frozen arm (`"LINE|HITS"` / `"LINE|HITS|(cov/tot)|(0:c/2, ...)"`), so
`evaluation_recall.py`, `reparse_logs.py`, `build_paper_tables.py` and friends need no
changes.

Selection: `main.py` imports `build_graph` from `graph_nodes`. To run this arm, make
that import conditional on an env var, or import `graph_nodes_new.build_graph`
directly. Nothing here executes on import.

Env knobs:
    NEW_STOP_SEQUENCES   JSON list of stop strings; "" disables (default: see
                         _DEFAULT_STOP_SEQUENCES)
    NEW_COND_COUNTS      "0" disables edit 6 (markers stay bare `[CONDITION]`)
    NEW_REPORT_SUFFIX    filename suffix for the .txt report (default "-decomposed")
                         so this arm cannot clobber frozen-arm reports

Self-check (no servers needed):  python graph_nodes_new.py --selftest
"""

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from langgraph.graph import StateGraph, END

from state import AnalysisState
from llm_client import MLXClient
from callgraph_tools import _canonical_sig
from trajectory_writer import traj_step
from probe import classify_step, run_probe, enabled as probe_enabled

import graph_nodes as _base
from graph_nodes import (          # reused verbatim — do not re-implement
    initialize_node,
    execute_tools_node,
    check_completion_node,
    should_continue,
    failure_mode,
    _parse_failure_block,
    _parse_method_coverage,        # fallback parser for a/b/c/d/e emissions
)


# ============================================================
# EDIT 1 — TURN-TAKING VIA STOP SEQUENCES
# ============================================================
# Each string is a *tell* that the model has started writing the tool's half of
# the conversation: the header the tool itself prints ("Method: "), the phrase
# the frozen prompt spends five lines forbidding ("Returned definition:"), and a
# fenced Java block, which the model has no legitimate reason to produce (it is
# asked for verdict rows, never for source).
_DEFAULT_STOP_SEQUENCES = [
    "Returned definition:",
    "```java",
    "\nMethod: ",
]


def default_stop_sequences() -> List[str]:
    """Stop list for this arm. `NEW_STOP_SEQUENCES=""` disables the guard entirely
    (useful for an ablation: same prompt, no mechanical enforcement)."""
    raw = os.environ.get("NEW_STOP_SEQUENCES")
    if raw is None:
        return list(_DEFAULT_STOP_SEQUENCES)
    raw = raw.strip()
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list) and all(isinstance(s, str) for s in parsed):
            return parsed
    except json.JSONDecodeError:
        pass
    print(f"⚠ NEW_STOP_SEQUENCES is not a JSON list of strings ({raw!r}); "
          f"falling back to defaults")
    return list(_DEFAULT_STOP_SEQUENCES)


class StopSequenceClient(MLXClient):
    """`MLXClient` that sends `stop` with every request.

    `MLXClient.call()` builds its payload inline and exposes no hook, and
    `llm_client.py` is shared with the frozen arm, so rather than editing it we
    inject `stop` by wrapping `requests.post` for the duration of one call. This
    keeps the parent's max_tokens/max_completion_tokens retry, usage parsing and
    `last_meta` bookkeeping as the single source of truth.

    The swap touches a module global, so it is only safe single-threaded — which
    is how this code runs: `run_parallel.py` parallelises with one `main.py`
    subprocess per job, not with threads.
    """

    def __init__(self, *args, stop: Optional[List[str]] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.stop = list(stop) if stop is not None else default_stop_sequences()

    def sampling_params(self) -> Dict[str, Any]:
        params = super().sampling_params()
        params["stop"] = self.stop
        return params

    def call(self, messages: List[Dict[str, str]]) -> Tuple[str, Dict[str, int]]:
        if not self.stop:
            return super().call(messages)

        import llm_client as _lc
        original_post = _lc.requests.post

        def _post_with_stop(url, **kwargs):
            payload = kwargs.get("json")
            if isinstance(payload, dict):
                kwargs["json"] = {**payload, "stop": self.stop}
            return original_post(url, **kwargs)

        _lc.requests.post = _post_with_stop
        try:
            return super().call(messages)
        finally:
            _lc.requests.post = original_post


# ============================================================
# EDIT 6 — STATIC CONDITION COUNTS
# ============================================================
# NOTE ON PROVENANCE: these counts come from static text analysis of the source
# line, NOT from tree-climber and NOT from Cobertura. covTask.py is oracle code
# and is deliberately not touched here. Cobertura counts conditions at bytecode
# level, so disagreements are possible (implicit null checks, compiler-generated
# branches, `assert`). Supplying the denominator is also arguably a hint the
# frozen arm does not get — this is why it is a labelled ablation arm, and why
# _atomic_condition_count returns None (marker left bare, model counts as before)
# whenever the line is not confidently classifiable.

_COND_LINE_RE = re.compile(r'^(?P<code>.*?)\s*<--\s*\[CONDITION\]\s*$')
_ANNOTATED_COND_RE = re.compile(r'<--\s*\[CONDITION:\s*(\d+)\s*conds?\]\s*$')
_NUMBERED_LINE_RE = re.compile(r'^\s*(\d+):\s?(.*)$')
_LITERAL_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
_HEAD_KW_RE = re.compile(
    r'^\s*(?:\}\s*)?(?:else\s+(?P<elseif>if)|(?P<kw>if|while|for|do|switch))\b'
)


def _strip_code_noise(code: str) -> str:
    """Remove string/char literals and comments so `&&` inside a message string
    is not counted as a boolean operator."""
    code = _LITERAL_RE.sub('""', code)
    code = re.sub(r'//.*$', '', code)
    code = re.sub(r'/\*.*?\*/', '', code)
    return code


def _strip_line_number(line: str) -> str:
    """'451:     if (x) {' -> '    if (x) {'. Returns the line unchanged if it
    carries no absolute line-number prefix."""
    m = _NUMBERED_LINE_RE.match(line)
    return m.group(2) if m else line


def _line_number_of(line: str) -> Optional[int]:
    m = _NUMBERED_LINE_RE.match(line)
    return int(m.group(1)) if m else None


def _count_ternaries(code: str) -> int:
    """Ternary `?` occurrences. Generic wildcards (`List<?>`) are removed first;
    a `?` only counts when a `:` follows it on the same line."""
    code = re.sub(r'<[^<>]*>', '', code)
    n = 0
    for m in re.finditer(r'\?', code):
        if ':' in code[m.end():]:
            n += 1
    return n


def _for_has_condition(code: str) -> bool:
    """`for (i = 0; i < n; i++)` branches; `for (;;)` does not. An enhanced for
    (`for (T x : xs)`) has no `;` and is treated as branching — the iterator's
    hasNext() is a branch point Cobertura does score."""
    m = re.search(r'for\s*\((.*)\)', code)
    if not m:
        return True
    inner = m.group(1)
    if ';' not in inner:
        return True                      # enhanced for
    parts = inner.split(';')
    return len(parts) > 1 and bool(parts[1].strip())


def _count_switch_cases(following: List[str]) -> Optional[int]:
    """Count `case` labels belonging to a switch whose header is the line above.

    Scans forward tracking brace depth and stops when the switch block closes.
    `default:` is not a condition and is not counted (matching the frozen
    prompt's 'switch (N cases) -> N conds' rule). Returns None if no case label
    is found, so an unrecognisable switch leaves the marker bare.
    """
    depth = 0
    opened = False
    cases = 0
    for raw in following[:400]:
        code = _strip_code_noise(_strip_line_number(raw))
        cases += len(re.findall(r'\bcase\b', code))
        depth += code.count('{') - code.count('}')
        if code.count('{'):
            opened = True
        if opened and depth <= 0:
            break
    return cases or None


def _atomic_condition_count(code: str,
                            following: Optional[List[str]] = None) -> Optional[int]:
    """Number of atomic boolean sub-expressions on one source line.

    Mirrors the frozen prompt's rule: `if (A)` -> 1, `if (A && B)` -> 2,
    `if (A || B || C)` -> 3, `cond ? x : y` -> 1, `switch` over N cases -> N.
    Returns None when the line cannot be classified confidently — the caller
    then leaves the marker bare and the model counts for itself, exactly as in
    the frozen arm.
    """
    src = _strip_code_noise(code)
    n_ops = src.count("&&") + src.count("||")
    n_tern = _count_ternaries(src)

    head = _HEAD_KW_RE.match(src)
    kw = None
    if head:
        kw = head.group('kw') or ('if' if head.group('elseif') else None)

    if kw == 'switch':
        return _count_switch_cases(following or [])
    if kw in ('if', 'while', 'do'):
        return 1 + n_ops + n_tern
    if kw == 'for':
        return (1 + n_ops + n_tern) if _for_has_condition(src) else ((n_ops + n_tern) or None)
    if n_tern:
        return n_tern + n_ops
    if n_ops:
        # A bare boolean expression, e.g. `boolean ok = a != null && a.isX();`
        return 1 + n_ops
    return None


def condition_counts_enabled() -> bool:
    return os.environ.get("NEW_COND_COUNTS", "1") != "0"


def annotate_condition_counts(text: str) -> str:
    """Rewrite `<-- [CONDITION]` as `<-- [CONDITION: N conds]` wherever N can be
    determined. Any other text (tool errors, prose, already-annotated markers) is
    returned untouched."""
    if not text or "[CONDITION]" not in text or not condition_counts_enabled():
        return text
    lines = text.split("\n")
    out: List[str] = []
    for i, line in enumerate(lines):
        m = _COND_LINE_RE.match(line)
        if not m:
            out.append(line)
            continue
        code = _strip_line_number(m.group('code'))
        n = _atomic_condition_count(code, lines[i + 1:i + 401])
        if n and n > 0:
            out.append(f"{m.group('code')}  <-- [CONDITION: {n} cond{'s' if n != 1 else ''}]")
        else:
            out.append(line)
    return "\n".join(out)


def condition_counts_from_body(text: str) -> Dict[int, int]:
    """{absolute_line_number: n_conditions} for a tool result's marked lines.

    Reads an existing `[CONDITION: N conds]` annotation when present, otherwise
    recomputes with the same function used to build the annotation, so the
    assembler's denominator always matches what the model was shown.
    """
    counts: Dict[int, int] = {}
    if not text:
        return counts
    lines = text.split("\n")
    for i, line in enumerate(lines):
        ln = _line_number_of(line)
        if ln is None:
            continue
        annotated = _ANNOTATED_COND_RE.search(line)
        if annotated:
            counts[ln] = int(annotated.group(1))
            continue
        m = _COND_LINE_RE.match(line)
        if not m:
            continue
        n = _atomic_condition_count(_strip_line_number(m.group('code')),
                                    lines[i + 1:i + 401])
        if n and n > 0:
            counts[ln] = n
    return counts


def _sig_suffix_match(header: str, canon: str) -> bool:
    """True if two canonical signatures name the same method, allowing one to be
    package-qualified and the other not. The boundary must be a '.' so
    'MyNumberUtils:f()' does not match 'NumberUtils:f()'."""
    if header == canon:
        return True
    for long_, short in ((header, canon), (canon, header)):
        if len(long_) > len(short) and long_.endswith(short) \
                and long_[:-len(short)].endswith('.'):
            return True
    return False


def _declared_conditions(state: AnalysisState, sig: str) -> Dict[int, int]:
    """Condition counts for the most recent fetched body of `sig`.

    The tool prints the fully-qualified signature in its `Method:` header, but
    the model may use a shorter form in its TRACE header. An exact canonical
    match wins; a class-suffix match is accepted as a fallback. Failing to match
    only costs the declared denominator — the assembler then falls back to the
    model's own condition ids — but keeping the two in agreement is cheap.
    """
    canon = _canonical_sig(sig)
    fallback: Dict[int, int] = {}
    for entry in reversed(state.get('tool_history') or []):
        result = entry.get('result') or ''
        first = result.split("\n", 1)[0]
        m = re.match(r'^\s*Method:\s*(\S.*?)\s*$', first)
        if not m:
            continue
        header = _canonical_sig(m.group(1))
        if header == canon:
            return condition_counts_from_body(result)
        if not fallback and _sig_suffix_match(header, canon):
            fallback = condition_counts_from_body(result)
    return fallback


# ============================================================
# EDIT 7 — VERDICT GRAMMAR AND DETERMINISTIC ASSEMBLY
# ============================================================
# The model emits, per executed line:
#     <line> <hits> [<cond_id>=<T|F|TF|S> ...]
# and the Cobertura entry is assembled here. Outcome -> covered branches:
#     T  evaluated, true branch only            -> 1/2
#     F  evaluated, false branch only           -> 1/2
#     TF evaluated both ways (loops, hits > 1)  -> 2/2
#     S  short-circuited, never evaluated       -> 0/2
# Total branches is always 2 per condition, so the model never does arithmetic.

_OUTCOME_COVERED = {"T": 1, "F": 1, "TF": 2, "FT": 2, "S": 0}

_TRACE_HEADER_RE = re.compile(r'^[ \t]*TRACE:[ \t]*(\S.*?)[ \t]*$', re.MULTILINE)
_TRACE_END_RE = re.compile(r'^[ \t]*(?:END|RETURN:|TRACE:|DONE\b|COVERAGE:)', re.MULTILINE)
_VERDICT_RE = re.compile(r'^\s*(\d+)\s+x?(\d+)\s*(.*?)\s*$')
_COND_TOKEN_RE = re.compile(r'\bc?(\d+)\s*=\s*(TF|FT|T|F|S)\b', re.IGNORECASE)


def _entry_for_line(line: int, hits: int,
                    verdicts: List[Tuple[int, str]],
                    n_declared: int) -> str:
    """Build one Cobertura entry string, identical in shape to the frozen arm's."""
    n_conds = max(n_declared, (max((cid for cid, _ in verdicts), default=-1) + 1))
    if n_conds <= 0:
        return f"{line}|{hits}"
    if not verdicts:
        # The line is known to branch but the model reported no outcomes. Claiming
        # 0/N would assert something it never said, so emit the line as plain
        # covered and leave the branch unclaimed (counted by the caller).
        return f"{line}|{hits}"

    seen: Dict[int, str] = {}
    for cid, code in verdicts:
        seen[cid] = code.upper()            # last write wins on a duplicated id
    total = 2 * n_conds
    covered = 0
    parts: List[str] = []
    for cid in range(n_conds):
        c = _OUTCOME_COVERED.get(seen.get(cid, "S"), 0)
        covered += c
        parts.append(f"{cid}:{c}/2")
    return f"{line}|{hits}|({covered}/{total})|({', '.join(parts)})"


def parse_trace_blocks(
    text: str,
    declared_lookup=None,
    pending_stack: Optional[List[str]] = None,
) -> Tuple[Dict[str, List[str]], Set[str], int]:
    """Parse `TRACE: <sig>` verdict blocks into Cobertura-style entries.

    Returns (coverage, popped, n_unclaimed_branch_lines). `popped` are canonical
    signatures matched against `pending_stack`, as in the frozen parser.
    Malformed rows are skipped; a block with no valid row is dropped entirely.
    """
    canon_lookup: Dict[str, str] = {}
    for s in (pending_stack or []):
        canon_lookup[s] = s
        canon_lookup[_canonical_sig(s)] = s

    results: Dict[str, List[str]] = {}
    popped: Set[str] = set()
    unclaimed = 0

    matches = list(_TRACE_HEADER_RE.finditer(text))
    for i, m in enumerate(matches):
        sig = m.group(1).strip()
        canonical = canon_lookup.get(sig) or canon_lookup.get(_canonical_sig(sig))
        if canonical:
            sig = canonical
            popped.add(canonical)

        block_start = m.end()
        hard_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        terminator = _TRACE_END_RE.search(text, block_start, hard_end)
        block = text[block_start:terminator.start() if terminator else hard_end]

        declared = declared_lookup(sig) if declared_lookup else {}
        entries: List[str] = []
        for row in block.split("\n"):
            row = row.strip()
            if not row:
                continue
            rm = _VERDICT_RE.match(row)
            if not rm:
                continue
            line, hits = int(rm.group(1)), int(rm.group(2))
            if hits <= 0:
                continue                     # plan.md: 0-hit lines are omitted
            verdicts = [(int(cid), code) for cid, code in
                        _COND_TOKEN_RE.findall(rm.group(3))]
            n_declared = declared.get(line, 0)
            if n_declared and not verdicts:
                unclaimed += 1
            entries.append(_entry_for_line(line, hits, verdicts, n_declared))

        if entries:
            results[_canonical_sig(sig)] = entries

    return results, popped, unclaimed


# ============================================================
# SYSTEM PROMPT (new — the frozen constants in graph_nodes.py are untouched)
# ============================================================

_TOOL_RESPONSES_CFG = """\
  - Method source with '  <-- [CONDITION: N conds]', '  <-- [RETURN]', or
    '  <-- [BLOCK_END]' markers → only report lines carrying one of these markers.
    N on a CONDITION line is how many conditions that line has; it is given to
    you, never recount it."""

_TOOL_RESPONSES_FULL = """\
  - Method source returned as the COMPLETE numbered body with NO markers — YOU
    decide which lines are executable, which lines branch, and how many
    conditions each branching line has."""

_SYSTEM_TEMPLATE = """\
ROLE: Java execution-path & branch-coverage analyst.

TASK: For the test below, trace every production method it reaches, fetch each
one's source via the tool, and report which lines run and how each condition
evaluates for the test's concrete arguments.

TEST NAME: {{{{test_name}}}}
TEST DEFINITION: {{{{test_definition}}}}

Use the REAL package shown in TEST NAME. Never invent placeholders like
com.example.*.

============================================================
PROTOCOL (this is a turn-based loop)
============================================================
This is a multi-turn conversation. Your turn ends after you emit a tool call:

    get_method_definition(<fully.qualified.Class:methodName(paramTypes)>)

The tool runs and its real output appears in the NEXT user turn. Never write the
tool's output yourself.

The only times you write more than a tool call on a turn are:
  (1) A TRACE block + RETURN line for ONE method whose body the tool already
      returned in a prior iteration.
  (2) The literal word DONE on its own line, once the whole path is traced.

============================================================
TOOL RESPONSES
============================================================
{tool_responses}
  - "it is built-in method" → JDK / framework. Skip; do not refetch.
  - "No method body found … This method is overloaded — available signatures: <list>." → pick one of the listed signatures and re-request with that exact form.
  - "No method body found … exists on these classes: <list>." → the method is likely inherited; re-fetch using one of the listed parent classes.
  - "No method body found …" (plain) → name/package is wrong or the method is framework/JDK code. Do not retry the same name.

Assertions: Assert.assertEquals/True/False/Same/fail are framework code — do
not fetch. assertEquals(a,b) calls a.equals(b); fetch .equals only if a's
class is project code, not a JDK type.

CONSTRUCTORS: a `new Foo(arg1, arg2)` call invokes Foo's constructor. Cobertura
and the callgraph index constructors under `<init>`, not under the class name.
Fetch with: get_method_definition(<fqcn>.Foo:<init>(arg1Type, arg2Type))
Emit TRACE under the same `<init>` name.

============================================================
TRACE FORMAT
============================================================
   TRACE: <fqcn:method(paramTypes)>
   <line> <hits> [<cond_id>=<outcome> ...]
   ...
   END
   RETURN: <fqcn:method(paramTypes)> -> <concrete_value(s)>

One row per line that ran at least once, in source order. Never list a line that
did not run. <hits> is how many times the line ran — 1 unless it is in a loop.

Condition outcomes appear ONLY on a line marked [CONDITION: N conds], and there
must be exactly N of them, ids 0-based left-to-right:

   T    evaluated; only the true branch was taken
   F    evaluated; only the false branch was taken
   TF   evaluated more than once; both branches were taken (loops)
   S    never evaluated, because an earlier condition short-circuited it

Short-circuit: in `A && B`, if A is false then B is S. In `A || B`, if A is true
then B is S.

Do NOT count branches, and do NOT compute totals or fractions. The marker gives
you N; report outcomes only.

RETURN values are fed back next iteration as "RETURN VALUES TRACED SO FAR" —
substitute them when tracing callers.

============================================================
WORKFLOW
============================================================
1. Read the test. Identify the methods it calls directly, using the REAL package
   names from TEST NAME above.
2. For each method, in depth-first order:
   2.1 Emit get_method_definition(...) — one call, or up to 5 batched calls for
       sibling callees you can already name — then stop.
   2.2 When the body returns, substitute the concrete arguments from the call
       site into the method.
   2.3 Decide which marked lines run for those inputs, and the outcome of each
       condition on them.
   2.4 If this method calls other methods, recurse — fetch them before finishing
       this method's RETURN line.
3. Emit the TRACE block and RETURN line for the method.
4. Once every reachable method has a TRACE block, write DONE on its own line.

CRITICAL RULES:
1. Strictly follow the TRACE FORMAT. One method per TRACE block, ending in END.
2. KEEP RESPONSES SHORT. A turn is at most 30 lines.
3. NEVER write DONE while reachable methods remain un-analyzed. DONE ends the run.

============================================================
EXAMPLE — fetch-and-analyze cycle across turns
============================================================
Test class: <real.project.pkg>.Validator   Call: validate(5, -3);
(<real.project.pkg> is a placeholder — use the actual package.)

STEP 1: emit a call (or up to 5 if the test calls several methods directly), stop.
    get_method_definition(<real.project.pkg>.Validator:validate(int, int))

STEP 2 (body available):
   10: public double validate(int x, int y) {{
   11:     if (x > 0 && y < 0) {{  <-- [CONDITION: 2 conds]
   12:         return reciprocals("ratio", (float) x);  <-- [RETURN]
   13:     }}
   14:     return 0.0;  <-- [RETURN]
   15: }}
  Reason: "x=5, y=-3. Line 11: cond 0 (x>0) is true, so cond 1 is evaluated too
  and y<0 is true. Line 12 runs, line 14 does not. Line 12 calls
  reciprocals('ratio', 5.0f), so validate's RETURN waits on that."
  End the turn with the next fetch (no TRACE yet):
    get_method_definition(<real.project.pkg>.Validator:reciprocals(java.lang.String, float))

STEP 3 (body available):
   20: public double reciprocals(String s, float f) {{
   21:     double base;
   22:     if (s == null) {{     <-- [CONDITION: 1 cond]
   23:         base = 0.0;      <-- [BLOCK_END]
   24:     }} else {{
   25:         base = 1.0 / f;  <-- [BLOCK_END]
   26:     }}
   27:     return base;         <-- [RETURN]
   28: }}
  Reason: "s='ratio', f=5.0. Line 22: s is not null, so cond 0 is false only.
  Line 23 does not run. Line 25 runs, base=0.2. Line 27 returns 0.2."
    TRACE: <real.project.pkg>.Validator:reciprocals(java.lang.String, float)
    22 1 0=F
    25 1
    27 1
    END
    RETURN: <real.project.pkg>.Validator:reciprocals(java.lang.String, float) -> 0.2

STEP 4 (reciprocals -> 0.2 known): emit validate, then DONE.
    TRACE: <real.project.pkg>.Validator:validate(int, int)
    11 1 0=T 1=T
    12 1
    END
    RETURN: <real.project.pkg>.Validator:validate(int, int) -> 0.2
    DONE

Substitute <real.project.pkg> with the actual package from TEST NAME.
"""

SYSTEM_PROMPT = _SYSTEM_TEMPLATE.format(tool_responses=_TOOL_RESPONSES_CFG)
FULL_METHOD_SYSTEM_PROMPT = _SYSTEM_TEMPLATE.format(tool_responses=_TOOL_RESPONSES_FULL)

# FAILURE_MODE reuses prompts/system_failure_reason.txt in the frozen arm, but that
# file specifies the a/b/c/d/e COVERAGE block. Rather than silently mixing formats,
# this arm appends an equivalent FAILURE section to the TRACE prompt.
_FAILURE_SECTION = """

============================================================
FAILURE BLOCK (emit once, immediately before DONE)
============================================================
   FAILURE: <test name>
   exception: <exception type thrown, or NONE>
   expected: <expected value, or NONE>
   actual: <actual value, or NONE>
   cause: <fqcn:method(paramTypes) and line that causes the failure>
   why: <one sentence>
"""


# ============================================================
# USER-PROMPT RETARGETING
# ============================================================
# build_prompt_node in graph_nodes.py composes the pending stack, the covered list,
# the nonexistent list and the dead-end/DONE arbitration. That logic is arm-neutral
# and hard-won, so it is reused wholesale and only its COVERAGE vocabulary is
# rewritten here. Longest patterns first.
_RETARGET = [
    ("COVERAGE BLOCKS EMITTED SO FAR", "METHODS ALREADY TRACED"),
    ("PENDING COVERAGE (fetched but no COVERAGE block yet)",
     "PENDING TRACES (fetched but no TRACE block yet)"),
    ("PENDING COVERAGE", "PENDING TRACES"),
    ("Emit the COVERAGE block after finished tracing (per system prompt format).",
     "Emit the TRACE block (verdict rows, then END) after finished tracing "
     "(per system prompt format)."),
    ("COVERAGE block", "TRACE block"),
    ("COVERAGE:", "TRACE:"),
]


def retarget_user_prompt(text: str) -> str:
    """Rewrite the reused user prompt from COVERAGE-block vocabulary to TRACE."""
    for old, new in _RETARGET:
        text = text.replace(old, new)
    return text


# ============================================================
# GRAPH NODES
# ============================================================

def build_prompt_node(state: AnalysisState) -> AnalysisState:
    """Reuse graph_nodes.build_prompt_node's block assembly, then swap in this
    arm's system prompt, annotate CONDITION markers with their condition counts
    (edit 6), and retarget the user prompt's COVERAGE wording to TRACE (edit 7)."""
    state = _base.build_prompt_node(state)

    user_content = state['messages'][1]['content']
    user_content = retarget_user_prompt(annotate_condition_counts(user_content))
    state['tool_history_prompt'] = annotate_condition_counts(
        state.get('tool_history_prompt', '')
    )

    base_prompt = (
        FULL_METHOD_SYSTEM_PROMPT if state.get('full_method_body') else SYSTEM_PROMPT
    )
    if failure_mode():
        base_prompt = base_prompt + _FAILURE_SECTION

    stack = (state.get('stack_trace') or '').strip()
    if stack:
        base_prompt = base_prompt.replace(
            "TEST DEFINITION: {{test_definition}}",
            "TEST DEFINITION: {{test_definition}}\nSTACK TRACE: {{stack_trace}}",
            1,
        )
    system_prompt = base_prompt.replace(
        "{{test_name}}", state.get('test_name', '')
    ).replace(
        "{{test_definition}}", state.get('test_definition', '')
    ).replace(
        "{{stack_trace}}", stack
    )

    state['messages'] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    print(f"📊 Prompt size (decomposed): {len(user_content):,} chars "
          f"(~{len(user_content) // 4:,} tokens)")
    return state


def llm_call_node(state: AnalysisState) -> AnalysisState:
    """Same as graph_nodes.llm_call_node, but through StopSequenceClient (edit 1)."""
    if state.get('done') or state.get('error'):
        return state

    print(f"\n[ITERATION {state['iteration'] + 1}/{state['max_iterations']}]")

    total_chars = sum(len(msg.get('content', '')) for msg in state['messages'])
    approx_tokens = total_chars // 4
    print(f"📊 Message history: {len(state['messages'])} messages, "
          f"~{approx_tokens:,} tokens (~{total_chars:,} chars)")

    if approx_tokens > 16000:
        print("⚠️  WARNING: Token count is high! May cause memory issues.")
    if os.environ.get("PRINT_TOOL_PROMPT") == "1":
        print("\n=== TOOL HISTORY SENT TO LLM (FULL) ===")
        print(state.get('tool_history_prompt', ''))
    print(f"📨 Prompt given: {state['messages']}")
    print("Calling LLM...")

    client = StopSequenceClient()
    if client.stop:
        print(f"🛑 Stop sequences: {client.stop}")
    else:
        print("🛑 Stop sequences: disabled (NEW_STOP_SEQUENCES=\"\")")

    start_time = time.time()
    response, usage = client.call(state['messages'])
    elapsed = time.time() - start_time

    if response.startswith("Error:"):
        print(f"✗ LLM error: {response}")
        state['done'] = True
        state['error'] = response
        return state

    prompt_tokens = usage.get('prompt_tokens') if usage else None
    completion_tokens = usage.get('completion_tokens') if usage else None
    if prompt_tokens is not None and completion_tokens is not None:
        total_tokens = usage.get('total_tokens') or (prompt_tokens + completion_tokens)
        print(f"📊 Tokens — Input: {prompt_tokens:,}, Output: {completion_tokens:,}, "
              f"total: {total_tokens:,}")
    else:
        print(f"📊 Tokens (estimate) — Input: ~{total_chars // 4:,}, "
              f"Output: ~{len(response) // 4:,}")

    meta = dict(getattr(client, 'last_meta', {}) or {})
    meta['sampling'] = client.sampling_params()
    meta['stop_sequences'] = client.stop
    if meta.get('finish_reason') == 'length':
        print(f"⚠ TRUNCATED: generation stopped at max_tokens "
              f"({client.max_tokens}) — response is incomplete.")
    print(f"📊 finish_reason: {meta.get('finish_reason')}")

    print(f"✓ Response received in {elapsed:.1f}s ({len(response)} chars)")
    print(f"📬 Response preview: {response}")

    state['llm_response'] = response
    traj_step(state, state['messages'], response, usage, elapsed, meta=meta)

    return state


def _extract_tool_requests(response_text: str) -> List[Dict[str, Any]]:
    """Port of the tool-call scanner inlined in graph_nodes.parse_response_node.

    Duplicated rather than imported because it is not a separate function there;
    behaviour is intentionally identical (balanced-paren scan that ignores quoted
    strings, plus the `get_method_definition: name` colon form and the
    dict-wrapped form).
    """
    tool_requests: List[Dict[str, Any]] = []
    key = "get_method_definition"
    idx = 0
    while True:
        pos = response_text.find(key, idx)
        if pos == -1:
            break
        paren_start = response_text.find('(', pos + len(key))
        if paren_start == -1:
            idx = pos + len(key)
            continue

        depth = 0
        i = paren_start
        in_single = False
        in_double = False
        content_start = paren_start + 1
        match_content = None
        while i < len(response_text):
            ch = response_text[i]
            if ch == '"' and not in_single:
                in_double = not in_double
            elif ch == "'" and not in_double:
                in_single = not in_single

            if not in_single and not in_double:
                if ch == '(':
                    depth += 1
                elif ch == ')':
                    depth -= 1
                    if depth == 0:
                        match_content = response_text[content_start:i]
                        idx = i + 1
                        break
            i += 1

        if match_content is not None:
            method_name = match_content.strip().strip('"\'')
            dict_match = re.search(r"['\"]method_name['\"]\s*:\s*['\"](.+?)['\"]",
                                   method_name)
            if dict_match:
                method_name = dict_match.group(1).strip()
            if method_name:
                tool_requests.append({
                    "type": "get_method_definition",
                    "args": {"method_name": method_name},
                })
            continue

        idx = pos + len(key)

    for match in re.findall(r"get_method_definition\s*:\s*([^\n]+)", response_text):
        method_name = match.strip().strip('"\'')
        if method_name:
            tool_requests.append({
                "type": "get_method_definition",
                "args": {"method_name": method_name},
            })
    return tool_requests


def parse_response_node(state: AnalysisState) -> AnalysisState:
    """Parse the LLM response: tool calls, RETURN values, TRACE verdicts (edit 7),
    and the DONE sentinel. DONE arbitration matches the frozen arm exactly."""
    response_text = (state['llm_response'] or '').strip()

    if "```" in response_text:
        response_text = re.sub(r"```[a-zA-Z]*", "", response_text).replace("```", "").strip()
    response_text = response_text.replace("**", "").replace("__", "")

    tool_requests = _extract_tool_requests(response_text)

    method_return_values: Dict[str, str] = state.get('method_return_values') or {}
    for raw_method, raw_value in re.findall(
        r"(?im)^RETURN:\s+(.+?)\s+->\s+(.+)$", response_text
    ):
        method_name = raw_method.strip()
        if method_name:
            method_return_values[method_name] = raw_value.strip()
    state['method_return_values'] = method_return_values

    state['current_understanding'] = response_text
    state['tool_requests'] = tool_requests
    state['needs_line_coverage'] = False

    pending = state.get('pending_methods') or []
    unclaimed = 0
    if state.get('iteration', 0) == 0:
        # Same fabrication guard as the frozen arm: on iteration 1 no method body
        # has been returned yet, so any TRACE block is invented.
        new_coverage, popped = {}, set()
        if re.search(r'(?m)^\s*(?:TRACE|COVERAGE):', response_text):
            print("⚠ TRACE block in iteration 1 ignored — "
                  "no method body has been fetched yet (fabrication guard).")
    else:
        new_coverage, popped, unclaimed = parse_trace_blocks(
            response_text,
            declared_lookup=lambda sig: _declared_conditions(state, sig),
            pending_stack=pending,
        )
        if not new_coverage:
            # A model that reverts to the frozen a/b/c/d/e format still scores.
            new_coverage, popped = _parse_method_coverage(response_text, pending)
            if new_coverage:
                print(f"↩ Fell back to COVERAGE a/b/c/d/e parsing for "
                      f"{len(new_coverage)} method(s)")

    if unclaimed:
        print(f"⚠ {unclaimed} branching line(s) reported with no condition outcomes "
              f"— emitted without branch data rather than guessing")

    if new_coverage:
        existing = state.get('method_coverage') or {}
        existing.update(new_coverage)
        state['method_coverage'] = existing
        print(f"Parsed coverage for {len(new_coverage)} method(s) this iteration "
              f"(total: {len(existing)})")
    if popped:
        state['pending_methods'] = [s for s in pending if s not in popped]
        pending = state['pending_methods']
        print(f"Popped {len(popped)} method(s) from pending stack "
              f"(remaining: {len(pending)})")

    if failure_mode():
        fb = _parse_failure_block(response_text)
        if fb:
            state['failure_prediction'] = fb
            print(f"🎯 FAILURE predicted: {fb.get('exception')} | "
                  f"cause={fb.get('cause')}")

    done_signal = bool(re.search(r'(?m)^\s*DONE\s*$', response_text))
    covered_count = len(state.get('method_coverage') or {})
    if done_signal and pending:
        print(f"⚠ DONE rejected: {len(pending)} method(s) still pending coverage "
              f"({pending[-1]!r} is the most recent)")
        done_signal = False
    elif done_signal and covered_count == 0:
        print("⚠ DONE rejected: no coverage produced yet — nothing has been traced")
        done_signal = False
    state['done'] = done_signal and not tool_requests

    if probe_enabled():
        kind, target = classify_step(tool_requests, list(new_coverage), done_signal)
        if kind:
            from trajectory_writer import traj_probe
            traj_probe(state, run_probe(state['messages'], response_text, kind, target))

    if tool_requests:
        print(f"Tool requests: {len(tool_requests)}")
    else:
        print("No tool requests found in response")
        if done_signal:
            print("✓ DONE sentinel detected — marking complete")
        elif not new_coverage:
            # With edit 1 active this is the shape an aborted fabrication takes:
            # the model began writing the tool's output and generation was cut.
            print("⚠ Empty step — no tool call, no TRACE, no DONE. If stop "
                  "sequences are enabled this is likely a fabrication that was "
                  "cut off (anti-fabrication guard).")

    return state


def generate_report_node(state: AnalysisState) -> AnalysisState:
    """graph_nodes.generate_report_node, with a filename suffix so this arm's
    reports cannot overwrite the frozen arm's for the same bug/mutant."""
    suffix = os.environ.get("NEW_REPORT_SUFFIX", "-decomposed")
    state = _base.generate_report_node(state)
    if suffix and state.get('report_path'):
        src = Path(state['report_path'])
        dst = src.with_name(f"{src.stem}{suffix}{src.suffix}")
        try:
            src.rename(dst)
            state['report_path'] = str(dst)
            print(f"✓ Report renamed for this arm: {dst}")
        except OSError as e:
            print(f"⚠ Could not apply report suffix ({e}); left at {src}")
    return state


# ============================================================
# BUILD GRAPH
# ============================================================

def build_graph() -> StateGraph:
    """Same topology as graph_nodes.build_graph; three nodes are this arm's."""
    workflow = StateGraph(AnalysisState)

    workflow.add_node("initialize", initialize_node)
    workflow.add_node("build_prompt", build_prompt_node)          # edits 6 + 7
    workflow.add_node("llm_call", llm_call_node)                  # edit 1
    workflow.add_node("parse_response", parse_response_node)      # edit 7
    workflow.add_node("execute_tools", execute_tools_node)
    workflow.add_node("check_completion", check_completion_node)
    workflow.add_node("generate_report", generate_report_node)

    workflow.set_entry_point("initialize")

    workflow.add_edge("initialize", "build_prompt")
    workflow.add_edge("build_prompt", "llm_call")
    workflow.add_edge("llm_call", "parse_response")
    workflow.add_edge("parse_response", "execute_tools")
    workflow.add_edge("execute_tools", "check_completion")

    workflow.add_conditional_edges(
        "check_completion",
        should_continue,
        {"continue": "build_prompt", "complete": "generate_report"},
    )

    workflow.add_edge("generate_report", END)

    return workflow.compile()


# ============================================================
# SELF-CHECK — pure functions only, no LLM or CFG server needed
# ============================================================

def _selftest() -> None:
    # --- edit 6: condition counting ---------------------------------------
    assert _atomic_condition_count("if (x > 0) {") == 1
    assert _atomic_condition_count("if (x > 0 && y < 0) {") == 2
    assert _atomic_condition_count("if (a || b || c) {") == 3
    assert _atomic_condition_count("} else if (a && b) {") == 2
    assert _atomic_condition_count("while (i < n) {") == 1
    assert _atomic_condition_count("for (int i = 0; i < n; i++) {") == 1
    assert _atomic_condition_count("for (;;) {") is None
    assert _atomic_condition_count("for (String s : xs) {") == 1
    assert _atomic_condition_count("return x > 0 ? 1 : 2;") == 1
    assert _atomic_condition_count('if (s.equals("a && b")) {') == 1, "literal leak"
    assert _atomic_condition_count("int y = f(x);") is None
    assert _atomic_condition_count("boolean ok = a != null && a.isX();") == 2
    assert _atomic_condition_count("switch (n) {", [
        "  case 1:", "    a();", "  case 2:", "    b();", "  default:", "}"
    ]) == 2

    # --- edit 6: marker annotation ----------------------------------------
    body = (
        "Method: p.C:m(int)\n"
        "10: public int m(int x) {\n"
        "11:     if (x > 0 && x < 5) {  <-- [CONDITION]\n"
        "12:         return 1;  <-- [RETURN]\n"
        "13:     }\n"
        "14:     return 0;  <-- [RETURN]\n"
        "15: }"
    )
    annotated = annotate_condition_counts(body)
    assert "<-- [CONDITION: 2 conds]" in annotated, annotated
    assert "<-- [RETURN]" in annotated
    assert condition_counts_from_body(body) == {11: 2}
    assert condition_counts_from_body(annotated) == {11: 2}
    assert annotate_condition_counts("no markers here") == "no markers here"

    # --- edit 7: verdict parsing and assembly -----------------------------
    text = (
        "TRACE: p.C:m(int)\n"
        "11 1 0=T 1=F\n"
        "12 1\n"
        "END\n"
        "RETURN: p.C:m(int) -> 1\n"
    )
    cov, popped, unclaimed = parse_trace_blocks(
        text, declared_lookup=lambda s: {11: 2}, pending_stack=["p.C:m(int)"]
    )
    assert cov == {"p.C:m(int)": ["11|1|(2/4)|(0:1/2, 1:1/2)", "12|1"]}, cov
    assert popped == {"p.C:m(int)"} and unclaimed == 0

    # short-circuit, loop outcomes, and the 0-hit omission rule
    cov, _, _ = parse_trace_blocks(
        "TRACE: p.C:n()\n20 3 0=TF\n21 1 0=F 1=S\n22 0\nEND\n",
        declared_lookup=lambda s: {20: 1, 21: 2},
    )
    assert cov["p.C:n()"] == ["20|3|(2/2)|(0:2/2)", "21|1|(1/4)|(0:1/2, 1:0/2)"], cov
    assert all(not e.startswith("22|") for e in cov["p.C:n()"]), "0-hit line kept"

    # a branching line reported with no outcomes stays plain rather than guessing
    cov, _, unclaimed = parse_trace_blocks(
        "TRACE: p.C:o()\n30 1\nEND\n", declared_lookup=lambda s: {30: 1}
    )
    assert cov["p.C:o()"] == ["30|1"] and unclaimed == 1, (cov, unclaimed)

    # with no declared count, the model's own ids drive the denominator
    cov, _, _ = parse_trace_blocks("TRACE: p.C:q()\n40 1 0=T 1=S\nEND\n")
    assert cov["p.C:q()"] == ["40|1|(1/4)|(0:1/2, 1:0/2)"], cov

    # two blocks in one turn, second terminated by end-of-text
    cov, _, _ = parse_trace_blocks(
        "TRACE: p.C:a()\n1 1\nEND\nTRACE: p.C:b()\n2 1\n"
    )
    assert set(cov) == {"p.C:a()", "p.C:b()"}, cov

    # signature matching for the declared denominator
    hdr = ("Method: org.a.b.NumberUtils:createNumber(java.lang.String)\n"
           "451:     if (s == null || s.isEmpty()) {  <-- [CONDITION]\n")
    st = {"tool_history": [{"result": hdr}]}
    assert _declared_conditions(st, "org.a.b.NumberUtils:createNumber(java.lang.String)") == {451: 2}
    assert _declared_conditions(st, "NumberUtils:createNumber(java.lang.String)") == {451: 2}
    assert _declared_conditions(st, "MyNumberUtils:createNumber(java.lang.String)") == {}
    assert _declared_conditions(st, "org.a.b.Other:f()") == {}

    # --- edit 7: user-prompt retargeting ----------------------------------
    assert "TRACE block" in retarget_user_prompt("emit its COVERAGE block now")
    assert "PENDING TRACES" in retarget_user_prompt("PENDING COVERAGE: none yet")
    assert "COVERAGE" not in retarget_user_prompt(
        "COVERAGE BLOCKS EMITTED SO FAR:\n  - p.C:m(int)"
    )

    # --- edit 1: stop sequences -------------------------------------------
    assert default_stop_sequences() == _DEFAULT_STOP_SEQUENCES
    os.environ["NEW_STOP_SEQUENCES"] = ""
    assert default_stop_sequences() == []
    os.environ["NEW_STOP_SEQUENCES"] = '["X"]'
    assert default_stop_sequences() == ["X"]
    del os.environ["NEW_STOP_SEQUENCES"]

    # --- prompts render ----------------------------------------------------
    assert "{{test_name}}" in SYSTEM_PROMPT and "{tool_responses}" not in SYSTEM_PROMPT
    assert "[CONDITION: 2 conds]" in SYSTEM_PROMPT
    assert "a. <executed line numbers" not in SYSTEM_PROMPT
    assert "if (x > 0 && y < 0) {" in SYSTEM_PROMPT, "brace escaping broke the example"
    assert "YOU\n    decide which lines are executable" in FULL_METHOD_SYSTEM_PROMPT

    # --- the frozen arm is untouched ---------------------------------------
    assert "COVERAGE BLOCK FORMAT" in _base.SYSTEM_PROMPT
    assert "TRACE FORMAT" not in _base.SYSTEM_PROMPT

    print("✓ graph_nodes_new selftest passed")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print(__doc__)
