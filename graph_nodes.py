import json
import re
import time
import os
from typing import List, Dict, Any, Optional, Set, Tuple
from pathlib import Path
from datetime import datetime

from langgraph.graph import StateGraph, END
from state import AnalysisState
from trajectory_writer import (
    traj_init, traj_step, traj_observe, traj_write, traj_probe,
)
from probe import (classify_step, run_probe, enabled as probe_enabled,
                   run_failure_probe, run_suspects_probe)
from llm_client import MLXClient
from callgraph_tools import load_callgraph, execute_tool, _canonical_sig


# ============================================================
# SYSTEM PROMPT
# ============================================================
SYSTEM_PROMPT = """\
ROLE: Java execution-path & branch-coverage analyst.

TASK: For the test below, trace every production method it reaches, fetch each
one's source via the tool, and emit a Cobertura-style coverage report based on
the test's concrete arguments.

TEST NAME: {{test_name}}

Use the REAL package shown in TEST NAME. Never invent placeholders like
com.example.*.

============================================================
PROTOCOL (this is a turn-based loop)
============================================================
This is a multi-turn conversation. Each of YOUR turns ends after you emit a tool
call line. The tool runs, and its real output appears in the NEXT user turn. You
must NEVER write your own version of what the tool will return.

YOUR TURN ENDS IMMEDIATELY AFTER A LINE LIKE:

    get_method_definition(<fully.qualified.Class:methodName(paramTypes)>)
    get_test_definition((<fully.qualified.Class:testName(paramTypes)>))

After that line, stop. Do not write "Returned definition:", do not paste a method
body, do not analyze a method you have not yet been shown. Wait for the next
iteration, where the tool's real output will be supplied.

The only times you write more than a tool call on a turn are:
  (1) Emitting a COVERAGE block + RETURN line for a method whose body the tool
      ALREADY returned to you in a prior iteration. Do this for ONE method at a
      time, then stop.
  (2) Writing the literal word DONE on its own line, once the entire execution
      path is traced.

If you find yourself about to type "Returned definition:" or "```java" right
after a tool call — STOP. That text belongs to the tool, not to you.

============================================================
TOOL RESPONSES
============================================================
  - Method source with '  <-- [CONDITION]', '  <-- [RETURN]', or '  <-- [BLOCK_END]' markers.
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
Emit COVERAGE under the same `<init>` name.

============================================================
COBERTURA BRANCH RULES
============================================================
Each atomic boolean sub-expression = 1 Condition, 2 branches (true / false).

  if (A)             → 1 cond, 2 branches
  if (A && B)        → 2 conds, 4 branches
  if (A || B || C)   → 3 conds, 6 branches
  cond ? x : y       → 1 cond, 2 branches
  switch (N cases)   → N conds, 2N branches

Short-circuit:
  A && B — if A is false, B never evaluated → cond 1 scores 0/2.
  A || B — if A is true,  B never evaluated → cond 1 scores 0/2.

Condition IDs are 0-based left-to-right. Per-cond coverage is 0/2, 1/2, or 2/2.

============================================================
COVERAGE BLOCK FORMAT
============================================================
   COVERAGE: <fqcn:method(paramTypes)>
   a. <executed line numbers, comma-sep; omit lines with 0 hits>
   b. <hit counts, comma-sep, parallel to (a)>
   c. <total branches on each line in (a); 0 for non-branching>
   d. <covered branches on each line in (a); 0 for non-branching>
   e. <one row per condition on a branching line>
        <line> <cond_id> <covered> <total>

(c) and (d) are index-aligned with (a). A non-branching line that DID execute
still appears in (a) and (b) with 0 in (c) and (d).

   RETURN: <fqcn:method(paramTypes)> -> <concrete_value(s)>

Fed back next iteration as "RETURN VALUES TRACED SO FAR" — substitute when
tracing callers.

============================================================
WORKFLOW
============================================================
1. Read the test. Identify the methods it calls directly, using the REAL package
   names from TEST NAME above.
2. For each method, in depth-first order:
   2.1 Emit get_method_definition(...) — one call, then stop. Wait for the next iteration.
   2.2 When the body returns, substitute the concrete arguments from the call
       site into the method.
   2.3 Determine which of the lines including '  <-- [CONDITION]', '  <-- [RETURN]', or '  <-- [BLOCK_END]' lines run for those inputs.
       Evaluate every conditional per COBERTURA BRANCH COVERAGE RULES (below).
   2.4 If this method calls other methods, recurse — fetch them before finishing
       this method's RETURN line.
3. Emit a COVERAGE block and a RETURN line for the method (formats below).
4. Once every reachable method has a COVERAGE block, write DONE on its own line.

CRITICAL RULES:
1. Strictly follow the COVERAGE BLOCK FORMAT.  
2. KEEP RESPONSES SHORT. A turn is at most 30 lines.
3. NEVER write DONE while reachable methods remain un-analyzed. DONE ends the run.

============================================================
EXAMPLE — fetch-and-analyze cycle across turns
============================================================
Test class: <real.project.pkg>.Validator   Call: validate(5, -3);
(<real.project.pkg> is a placeholder — use the actual package.)

ITER 1: emit a call (or up to 5 if the test calls several methods directly), stop.
    get_method_definition(<real.project.pkg>.Validator:validate(int, int))

ITER 2 (body available):
   10: public double validate(int x, int y) {
   11:     if (x > 0 && y < 0) {  <-- [CONDITION]
   12:         return reciprocals("ratio", (float) x);  <-- [RETURN]
   13:     }
   14:     return 0.0;  <-- [RETURN]
   15: }
  Reason: "x=5, y=-3. Line 11 (&&, 4 branches): Cond 0 (x>0) TRUE→1/2; not
  short-circuited, Cond 1 (y<0) TRUE→1/2. If True → line 12 (RETURN) runs, line
  14 skipped. Line 12 calls reciprocals('ratio',5.0f); RETURN waits on it."
  End turn with the next fetch (no COVERAGE yet — only one callee visible here,
  but you could batch siblings if there were several):
    get_method_definition(<real.project.pkg>.Validator:reciprocals(java.lang.String, float))

ITER 3 (body available):
   20: public double reciprocals(String s, float f) {
   21:     double base;
   22:     if (s == null) {     <-- [CONDITION]
   23:         base = 0.0;      <-- [BLOCK_END]
   24:     } else {
   25:         base = 1.0 / f;  <-- [BLOCK_END]
   26:     }
   27:     return base;         <-- [RETURN]
   28: }
  Reason: "s='ratio', f=5.0. Line 22 (s==null): not null → FALSE only, 1/2. Line
  23 skipped (true branch not taken, omitted). Line 25 (BLOCK_END) runs:
  base=0.2 — no branches of its own, so 0 in (c)/(d). Line 27 (RETURN) runs:
  returns 0.2. Marked lines that executed: 22, 25, 27."
    COVERAGE: <real.project.pkg>.Validator:reciprocals(java.lang.String, float)
    a. 22, 25, 27
    b. 1, 1, 1
    c. 2, 0, 0
    d. 1, 0, 0
    e.
       22 0 1 2
    RETURN: <real.project.pkg>.Validator:reciprocals(java.lang.String, float) -> 0.2

ITER 4 (reciprocals -> 0.2 known): emit validate, then DONE.
    COVERAGE: <real.project.pkg>.Validator:validate(int, int)
    a. 11, 12
    b. 1, 1
    c. 4, 0
    d. 2, 0
    e.
       11 0 1 2
       11 1 1 2
    RETURN: <real.project.pkg>.Validator:validate(int, int) -> 0.2
    DONE

Substitute <real.project.pkg> with the actual package from TEST NAME.
"""

# ============================================================
# SYSTEM PROMPT — WHOLE-METHOD (ablation baseline)
# Failure-reason mode (FAILURE_MODE=1): the coverage prompt VERBATIM plus a
# FAILURE block emitted before DONE. Kept in prompts/ rather than inline so the
# two frozen prompt constants above are not touched by this arm.
_FAILURE_PROMPT_PATH = Path(__file__).with_name("prompts") / "system_failure_reason.txt"
FAILURE_SYSTEM_PROMPT = (
    _FAILURE_PROMPT_PATH.read_text(encoding="utf-8")
    if _FAILURE_PROMPT_PATH.exists() else ""
)


def failure_mode() -> bool:
    return os.environ.get("FAILURE_MODE") == "1"


# ============================================================
# Identical task/format/Cobertura rules to SYSTEM_PROMPT, but the tool returns
# the ENTIRE numbered method body with NO '<-- [CONDITION/RETURN/BLOCK_END]'
# markers. The LLM must therefore identify the executable/branching lines itself
# instead of relying on the CFG annotation. Selected via state['full_method_body'].
FULL_METHOD_SYSTEM_PROMPT = """\
ROLE: Java execution-path & branch-coverage analyst.

TASK: For the test below, trace every production method it reaches, fetch each
one's full source via the tool, and emit a Cobertura-style coverage report based
on the test's concrete arguments.

TEST NAME: {{test_name}}
TEST DEFINITION: {{test_definition}}

Use the REAL package shown in TEST NAME. Never invent placeholders like
com.example.*.

============================================================
PROTOCOL (this is a turn-based loop)
============================================================
This is a multi-turn conversation. Each of YOUR turns ends after you emit a tool
call line. The tool runs, and its real output appears in the NEXT user turn. You
must NEVER write your own version of what the tool will return.

YOUR TURN ENDS IMMEDIATELY AFTER A LINE LIKE:

    get_method_definition(<fully.qualified.Class:methodName(paramTypes)>)


After that line, stop. Do not write "Returned definition:", do not paste a method
body, do not analyze a method you have not yet been shown. Wait for the next
iteration, where the tool's real output will be supplied.

The only times you write more than a tool call on a turn are:
  (1) Emitting a COVERAGE block + RETURN line for a method whose body the tool
      ALREADY returned to you in a prior iteration. Do this for ONE method at a
      time, then stop.
  (2) Writing the literal word DONE on its own line, once the entire execution
      path is traced.

If you find yourself about to type "Returned definition:" or "```java" right
after a tool call — STOP. That text belongs to the tool, not to you.

============================================================
TOOL RESPONSES
============================================================
  - Method source returned as the COMPLETE method body, one numbered line each
    (e.g. "450: public static Number createNumber(...)"). There are NO marker
    annotations — YOU decide which lines are executable and which lines branch.
    A line is executable if it is a statement that runs at runtime; declarations,
    `{`/`}`, comments, and blank lines are not separately counted.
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
Emit COVERAGE under the same `<init>` name.

============================================================
COBERTURA BRANCH RULES
============================================================
Each atomic boolean sub-expression = 1 Condition, 2 branches (true / false).

  if (A)             → 1 cond, 2 branches
  if (A && B)        → 2 conds, 4 branches
  if (A || B || C)   → 3 conds, 6 branches
  cond ? x : y       → 1 cond, 2 branches
  switch (N cases)   → N conds, 2N branches

Short-circuit:
  A && B — if A is false, B never evaluated → cond 1 scores 0/2.
  A || B — if A is true,  B never evaluated → cond 1 scores 0/2.

Condition IDs are 0-based left-to-right. Per-cond coverage is 0/2, 1/2, or 2/2.

============================================================
COVERAGE BLOCK FORMAT
============================================================
   COVERAGE: <fqcn:method(paramTypes)>
   a. <executed line numbers, comma-sep; omit lines with 0 hits>
   b. <hit counts, comma-sep, parallel to (a)>
   c. <total branches on each line in (a); 0 for non-branching>
   d. <covered branches on each line in (a); 0 for non-branching>
   e. <one row per condition on a branching line>
        <line> <cond_id> <covered> <total>

(c) and (d) are index-aligned with (a). A non-branching line that DID execute
still appears in (a) and (b) with 0 in (c) and (d).

   RETURN: <fqcn:method(paramTypes)> -> <concrete_value(s)>

Fed back next iteration as "RETURN VALUES TRACED SO FAR" — substitute when
tracing callers.

============================================================
WORKFLOW
============================================================
1. Read the test. Identify the methods it calls directly, using the REAL package
   names from TEST NAME above.
2. For each method, in depth-first order:
   2.1 Emit get_method_definition(...) — one call, or up to 5 batched calls
       for sibling callees you can already name from the test or a previously
       returned body — then stop. Wait for the next iteration.
   2.2 When the full body returns, substitute the concrete arguments from the
       call site into the method.
   2.3 Walk the whole method and determine which lines actually run for those
       inputs. Evaluate every conditional per COBERTURA BRANCH COVERAGE RULES
       (above).
   2.4 If this method calls other methods, recurse — fetch them before finishing
       this method's RETURN line.
3. Emit a COVERAGE block and a RETURN line for the method (formats above).
4. Once every reachable method has a COVERAGE block, write DONE on its own line.

CRITICAL RULES:
1. Strictly follow the COVERAGE BLOCK FORMAT.
2. KEEP RESPONSES SHORT. A turn is at most 30 lines.
3. NEVER write DONE while reachable methods remain un-analyzed. DONE ends the run.

============================================================
EXAMPLE — fetch-and-analyze cycle across turns
============================================================
Test class: <real.project.pkg>.Validator   Call: validate(5, -3);
(<real.project.pkg> is a placeholder — use the actual package.)

ITER 1: emit a call (or up to 5 if the test calls several methods directly), stop.
    get_method_definition(<real.project.pkg>.Validator:validate(int, int))

ITER 2 (full body available):
   10: public double validate(int x, int y) {
   11:     if (x > 0 && y < 0) {
   12:         return reciprocals("ratio", (float) x);
   13:     }
   14:     return 0.0;
   15: }
  Reason: "x=5, y=-3. Line 11 (&&, 4 branches): Cond 0 (x>0) TRUE→1/2; not
  short-circuited, Cond 1 (y<0) TRUE→1/2. If True → line 12 (return) runs, line
  14 skipped. Line 12 calls reciprocals('ratio',5.0f); RETURN waits on it."
  End turn with the next fetch (no COVERAGE yet):
    get_method_definition(<real.project.pkg>.Validator:reciprocals(java.lang.String, float))

ITER 3 (full body available):
   20: public double reciprocals(String s, float f) {
   21:     double base;
   22:     if (s == null) {
   23:         base = 0.0;
   24:     } else {
   25:         base = 1.0 / f;
   26:     }
   27:     return base;
   28: }
  Reason: "s='ratio', f=5.0. Line 22 (s==null): not null → FALSE only, 1/2. Line
  23 skipped (true branch not taken, omitted). Line 25 runs: base=0.2 — no
  branches of its own, so 0 in (c)/(d). Line 27 (return) runs: returns 0.2.
  Lines that executed: 22, 25, 27."
    COVERAGE: <real.project.pkg>.Validator:reciprocals(java.lang.String, float)
    a. 22, 25, 27
    b. 1, 1, 1
    c. 2, 0, 0
    d. 1, 0, 0
    e.
       22 0 1 2
    RETURN: <real.project.pkg>.Validator:reciprocals(java.lang.String, float) -> 0.2

ITER 4 (reciprocals -> 0.2 known): emit validate, then DONE.
    COVERAGE: <real.project.pkg>.Validator:validate(int, int)
    a. 11, 12
    b. 1, 1
    c. 4, 0
    d. 2, 0
    e.
       11 0 1 2
       11 1 1 2
    RETURN: <real.project.pkg>.Validator:validate(int, int) -> 0.2
    DONE

Substitute <real.project.pkg> with the actual package from TEST NAME.
"""

# ============================================================
# GRAPH NODES
# ============================================================

def _ints_after_marker(block: str, letter: str) -> Optional[List[int]]:
    """Parse a line starting with '<letter>.' as a comma/space-separated int list.
    Returns None if the marker is missing or any token fails to parse."""
    m = re.search(rf'^\s*{letter}\.\s*(.*?)\s*$', block, re.MULTILINE | re.IGNORECASE)
    if not m:
        return None
    payload = m.group(1).strip()
    if not payload:
        return []
    out: List[int] = []
    for p in re.split(r'[,\s]+', payload):
        if not p:
            continue
        try:
            out.append(int(p))
        except ValueError:
            return None
    return out
'''
   

   
   '''

def _parse_conditions(block: str) -> Dict[int, List[tuple]]:
    """Parse the (e) answer into {line_number: [(cond_id, covered, total), ...]}.

    Each (e) row is four whitespace-separated integers:
        <line> <condition_id> <covered_branches> <total_branches>
    Rows are newline-separated; non-numeric content is ignored. Returns {} if
    (e) is missing or contains no valid rows.
    """
    m = re.search(
        r'^\s*e\.\s*(.*?)(?=^\s*[a-d]\.|^\s*RETURN:|^\s*COVERAGE:|^\s*DONE\b|\Z)',
        block,
        re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    if not m:
        return {}
    section = m.group(1).strip()
    if not section:
        return {}
    result: Dict[int, List[tuple]] = {}
    for line, cid, cov, tot in re.findall(
        r'^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$',
        section,
        re.MULTILINE,
    ):
        result.setdefault(int(line), []).append((int(cid), int(cov), int(tot)))
    return result


_FAIL_FIELD = {k: re.compile(rf"^\s*{k}\s*:\s*(.+?)\s*$", re.I | re.M)
               for k in ("FAILURE", "exception", "expected", "actual", "cause", "why")}


def _parse_failure_block(text: str) -> Optional[Dict[str, str]]:
    """Extract the FAILURE block. Returns None if the header is absent.

    A field that the model omitted must stay None rather than swallowing the
    next label, so each captured value is rejected if it looks like a label.
    """
    if not re.search(r"(?m)^\s*FAILURE\s*:", text or ""):
        return None
    out: Dict[str, str] = {}
    for key, rx in _FAIL_FIELD.items():
        m = rx.search(text)
        v = m.group(1).strip() if m else None
        if v and re.match(r"^(FAILURE|exception|expected|actual|cause|why)\s*:", v, re.I):
            v = None
        if v and v.upper() == "NONE":
            v = None
        out[key.lower() if key != "FAILURE" else "test"] = v
    return out


def _parse_method_coverage(
    text: str,
    pending_stack: Optional[List[str]] = None,
) -> "tuple[Dict[str, List[str]], Set[str]]":
    """Parse per-method `COVERAGE: <sig>` Q&A blocks into Cobertura-style entries.

    Each block must declare a method signature on the COVERAGE: line and answer
    questions (a)-(d) as parallel int lists; (e) is optional and only applies to
    branching lines. The function assembles each line's entry as
        '<line>|<hits>'                              (non-branching)
        '<line>|<hits>|(<covered>/<total>)|(...)'    (branching)
    Malformed blocks are skipped silently.

    If `pending_stack` is provided, each LLM-emitted sig is matched against it
    (exact or whitespace-normalised). On match, the canonical sig from the stack
    is used as the dict key and added to the returned `popped` set so the caller
    can remove it from the pending list.
    """
    # Build a lookup so LLM-emitted sigs map to the canonical entry on the stack.
    canon_lookup: Dict[str, str] = {}
    if pending_stack:
        for s in pending_stack:
            canon_lookup[s] = s
            canon_lookup[_canonical_sig(s)] = s

    results: Dict[str, List[str]] = {}
    popped: Set[str] = set()
    header_re = re.compile(r'^\s*COVERAGE:\s*(\S.*?)\s*$', re.MULTILINE)
    matches = list(header_re.finditer(text))
    for i, m in enumerate(matches):
        sig = m.group(1).strip()
        canonical = canon_lookup.get(sig) or canon_lookup.get(_canonical_sig(sig))
        if canonical:
            sig = canonical
            popped.add(canonical)
        block_start = m.end()
        block_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        block = text[block_start:block_end]

        lines = _ints_after_marker(block, 'a')
        hits = _ints_after_marker(block, 'b')
        totals = _ints_after_marker(block, 'c')
        covered = _ints_after_marker(block, 'd')
        if lines is None or hits is None or totals is None or covered is None:
            continue
        n = min(len(lines), len(hits), len(totals), len(covered))
        if n == 0:
            continue
        conditions = _parse_conditions(block)
        entries: List[str] = []
        for j in range(n):
            ln, ht, tot, cov = lines[j], hits[j], totals[j], covered[j]
            if tot == 0:
                entries.append(f"{ln}|{ht}")
            else:
                cond_list = conditions.get(ln, [])
                if cond_list:
                    cond_str = ", ".join(f"{cid}:{cc}/{ct}" for cid, cc, ct in cond_list)
                    entries.append(f"{ln}|{ht}|({cov}/{tot})|({cond_str})")
                else:
                    entries.append(f"{ln}|{ht}|({cov}/{tot})")
        if entries:
            # Canonicalize the signature so '(double, int)' and '(double,int)'
            # don't both end up in state['method_coverage'] as separate keys,
            # which made COVERAGE BLOCKS EMITTED SO FAR show phantom duplicates
            # and confused the LLM into re-emitting (Gemma Math-1b failure).
            results[_canonical_sig(sig)] = entries
    return results, popped


def initialize_node(state: AnalysisState) -> AnalysisState:
    """Initialize the analysis"""
    print("\n" + "="*60)
    print("Apache Math3 Execution Path Analysis (LangGraph)")
    print("="*60)
    print(f"Callgraph: {state['callgraph_json']}")
    print(f"Max iterations: {state['max_iterations']}")
    print("="*60 + "\n")

    # Test MLX connection
    client = MLXClient()
    if not client.test_connection():
        print("✗ Cannot connect to MLX server")
        state['done'] = True
        state['error'] = "MLX server not reachable"
        return state

    print("✓ MLX server connected\n")

    # Load data
    state['callgraph'] = load_callgraph(state['callgraph_json'])

    # Write mutation id list if available
    mutation_ids_path = state.get('mutation_ids_path')
    mutation_ids = state['callgraph'].get('mutation_ids', [])
    if mutation_ids_path and mutation_ids:
        Path(mutation_ids_path).write_text("\n".join(mutation_ids) + "\n", encoding='utf-8')

    # Initialize state
    state['iteration'] = 0
    state['current_understanding'] = "Starting analysis..."
    state['lines_to_execute'] = []
    state['method_coverage'] = {}
    state['needs_line_coverage'] = False
    state['tool_requests'] = []
    state['tool_history'] = []
    state['pending_methods'] = []
    state['nonexistent_methods'] = []
    state['messages'] = []
    state['llm_response'] = ""
    state['method_return_values'] = {}
    state['done'] = False
    state['error'] = ""
    traj_init(state)

    return state


def build_prompt_node(state: AnalysisState) -> AnalysisState:
    """Build prompt for LLM"""
    iteration = state['iteration']

    # Deduplicate tool history — keep only the latest result per unique tool+args.
    # Canonicalize args['method_name'] so the same method requested with vs without
    # spaces after commas (e.g. '(double, int)' vs '(double,int)') dedupes to one
    # entry instead of showing the LLM two redundant blocks.
    def _canon_args(args: Dict[str, Any]) -> Dict[str, Any]:
        canon = dict(args or {})
        if isinstance(canon.get('method_name'), str):
            canon['method_name'] = _canonical_sig(canon['method_name'])
        return canon

    tools_seen: Dict[str, Dict] = {}
    for entry in state['tool_history']:
        req = entry.get('request', {})
        canon_args = _canon_args(req.get('args', {}))
        key = f"{req.get('type')}:{json.dumps(canon_args, sort_keys=True)}"
        tools_seen[key] = {
            'tool_type': req.get('type', 'unknown'),
            'args': req.get('args', {}),
            'result': entry.get('result', ''),
        }

    # Build compact tool-history block (400-char preview) and verbose version for debug
    if tools_seen:
        compact_lines = ["METHODS RETRIEVED SO FAR:"]
        verbose_lines = ["METHODS RETRIEVED SO FAR:"]
        for idx, data in enumerate(tools_seen.values(), 1):
            header = f"\n[{idx}] {data['tool_type']}({data['args']})\n{'-' * 50}"
            compact_lines.append(header)
            compact_lines.append(data['result'])
            verbose_lines.append(header)
            verbose_lines.append(data['result'])
    else:
        compact_lines = ["METHODS RETRIEVED SO FAR: None — this is your first iteration."]
        verbose_lines = compact_lines[:]

    tool_history_block = "\n".join(compact_lines)
    state['tool_history_prompt'] = "\n".join(verbose_lines)

    # Per-iteration directive
    if iteration == 0:
        directive = (
            "Begin. Identify every method called by the test and "
            "request the first method's body using get_method_definition(...)."
        )
    else:
        n = len(tools_seen)
        directive = (
            f"Please emit the COVERAGE block of the retrieved methods. "
            "Fetch any remaining methods you still need to analyze using get_method_definition(...)."
        )

    # Build return values table for the prompt
    method_return_values = state.get('method_return_values') or {}
    if method_return_values:
        rv_rows = "\n".join(
            f"  {name}  ->  {value}"
            for name, value in method_return_values.items()
        )
        rv_block = f"RETURN VALUES TRACED SO FAR:\n{rv_rows}"
    else:
        rv_block = "RETURN VALUES TRACED SO FAR: None yet."

    # Methods that already have a COVERAGE block accepted into state['method_coverage'].
    # Surfacing this prevents the LLM from re-emitting COVERAGE for a method it's
    # already covered, and gives it a clear "what's done vs. what's left" picture
    # alongside the pending stack.
    #
    # IMPORTANT: state keys are canonical (no spaces inside the param list, see
    # _canonical_sig). But the LLM emits signatures with spaces after commas
    # ("(double, int)"). If we showed the canonical form here the LLM would
    # read its own emit as a *different* method and re-emit forever (observed
    # on Gemma Math-1b). Display with spaces after commas so the listed form
    # matches the LLM's own emit format.
    def _display_sig(sig: str) -> str:
        # Re-insert a space after each comma inside the parameter list only.
        if "(" not in sig or ")" not in sig:
            return sig
        head, rest = sig.split("(", 1)
        params, tail = rest.rsplit(")", 1)
        params = ", ".join(p.strip() for p in params.split(","))
        return f"{head}({params}){tail}"

    covered_methods = list((state.get('method_coverage') or {}).keys())
    if covered_methods:
        covered_rows = "\n".join(f"  - {_display_sig(sig)}" for sig in covered_methods)
        covered_block = f"COVERAGE BLOCKS EMITTED SO FAR:\n{covered_rows}"
    else:
        covered_block = "COVERAGE BLOCKS EMITTED SO FAR: None yet."

    # Non-existent methods the LLM has already requested (no fetchable body).
    # Surfaced up front — with the full list, no cap — so the model stops
    # re-requesting dead names. Displayed with spaces after commas (_display_sig)
    # so the listed form matches the LLM's own emit format.
    nonexistent = state.get('nonexistent_methods') or []
    if nonexistent:
        ne_rows = "\n".join(f"  - {_display_sig(s)}" for s in nonexistent)
        nonexistent_block = (
            "NON-EXISTENT METHODS (already tried — no method body found or "
            "built-in; do NOT request any of these again):\n"
            f"{ne_rows}"
        )
    else:
        nonexistent_block = "NON-EXISTENT METHODS: none yet."

    # Pending-coverage stack: methods we've fetched but not yet emitted COVERAGE for.
    # Surface the top of the stack with an explicit "finish this now" directive so
    # the LLM can naturally unwind the call chain (depth-first).
    pending = state.get('pending_methods') or []
    covered_count = len(covered_methods)
    if pending:
        pending_lines = "\n".join(f"  - {_display_sig(s)}" for s in pending)
        pending_block = (
            "PENDING COVERAGE (fetched but no COVERAGE block yet):\n"
            f"{pending_lines}\n\n"
            f"Most recent: {_display_sig(pending[-1])}\n"
            "If all of its callees are traced, emit its COVERAGE block now. "
            "Otherwise fetch the next callee."
        )
    elif covered_count == 0:
        # Empty stack with zero coverage means nothing real has been traced yet —
        # NOT that the analysis is finished. Do not let the LLM read this as "done".
        pending_block = (
            "PENDING COVERAGE: none yet — you have NOT produced any coverage.\n"
            "Do NOT write 'DONE'. Continue fetching the methods you "
            "identified from the test."
        )
    else:
        # Stack is empty but we HAVE produced coverage. Decide between two
        # phrasings based on whether the last few tool calls were productive
        # or all dead ends (REPEAT BLOCKED / no method body). If every recent
        # lookup is dead, the LLM has exhausted reachable methods and should
        # be allowed to emit DONE — otherwise it re-emits the last COVERAGE
        # block forever (Gemma Math-1b failure mode).
        recent_results = [
            (e.get('result') or '')
            for e in (state.get('tool_history') or [])[-3:]
        ]
        all_dead_ends = bool(recent_results) and all(
            ('REPEAT BLOCKED' in r) or ('No method body found' in r)
            for r in recent_results
        )
        if all_dead_ends:
            pending_block = (
                f"PENDING COVERAGE: none — you have produced {covered_count} "
                f"COVERAGE block(s) and every recent fetch failed (REPEAT "
                f"BLOCKED or no body). The remaining methods are unreachable "
                f"(framework code, JDK, or inherited and not indexed). "
                f"Write DONE on its own line now to end the analysis. Do NOT "
                f"re-emit a COVERAGE block you have already produced."
            )
        else:
            pending_block = (
                f"PENDING COVERAGE: none right now — you have produced "
                f"{covered_count} COVERAGE block(s) so far.\n"
                "Re-check the methods you identified "
                "from the test: if any are still un-fetched, call "
                "get_method_definition(...) for the next one. "
                "Only write 'DONE' once every method executed for the test has a "
                "COVERAGE block."
            )

    prompt = f"""\
ITERATION {iteration + 1}

{tool_history_block}

{nonexistent_block}

{rv_block}

{covered_block}

{pending_block}

NEXT STEP: {directive}

To fetch a method body:
  get_method_definition(<fully.qualified.Class:method(paramTypes)>)

After tracing each method, declare its return value on its own line:
  RETURN: <fully.qualified.Class:method(paramTypes)> -> <return_value>

Emit the COVERAGE block after finished tracing (per system prompt format).

When tracing is complete for the test given, write 'DONE' on its own line.\
"""

    # Debug logging
    print(state['tool_history'][-1]['result'] if state['tool_history'] else "No tools called yet.")
    print(f"📊 Tool history entries: {len(state['tool_history'])}")
    print(f"📊 Prompt size: {len(prompt):,} chars (~{len(prompt)//4:,} tokens)")

    # Pick the marker-free whole-method prompt when running the ablation baseline,
    # otherwise the CFG-annotated prompt (default).
    base_prompt = (
        FAILURE_SYSTEM_PROMPT if failure_mode() and FAILURE_SYSTEM_PROMPT
        else FULL_METHOD_SYSTEM_PROMPT if state.get('full_method_body')
        else SYSTEM_PROMPT
    )
    # Fault-localization input: when a stack trace is supplied, insert ONE line
    # after TEST DEFINITION. With no stack trace the prompt is byte-identical to
    # the frozen constant -- the Option-A collapse showed how sensitive both
    # models are to larger prompt edits, so this stays minimal and conditional.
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
        {"role": "user", "content": prompt},
    ]

    return state


def llm_call_node(state: AnalysisState) -> AnalysisState:
    """Call LLM"""
    if state.get('done') or state.get('error'):
        return state

    print(f"\n[ITERATION {state['iteration'] + 1}/{state['max_iterations']}]")

    total_chars = sum(len(msg.get('content', '')) for msg in state['messages'])
    approx_tokens = total_chars // 4
    print(f"📊 Message history: {len(state['messages'])} messages, ~{approx_tokens:,} tokens (~{total_chars:,} chars)")

    if approx_tokens > 16000:
        print("⚠️  WARNING: Token count is high! May cause memory issues.")
    if os.environ.get("PRINT_TOOL_PROMPT") == "1":
        print("\n=== TOOL HISTORY SENT TO LLM (FULL) ===")
        print(state.get('tool_history_prompt', ''))
    print(f"📨 Prompt given: {state['messages']}")
    print("Calling LLM...")

    client = MLXClient()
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
        # Server did not return a usable usage block; fall back to char/4 estimate
        print(f"📊 Tokens (estimate) — Input: ~{total_chars // 4:,}, "
              f"Output: ~{len(response) // 4:,}")

    meta = dict(getattr(client, 'last_meta', {}) or {})
    meta['sampling'] = client.sampling_params()
    # 'length' means the server truncated the generation at max_tokens — a
    # truncated COVERAGE block otherwise looks identical to a wrong prediction.
    if meta.get('finish_reason') == 'length':
        print(f"⚠ TRUNCATED: generation stopped at max_tokens "
              f"({client.max_tokens}) — response is incomplete.")
    print(f"📊 finish_reason: {meta.get('finish_reason')}")

    print(f"✓ Response received in {elapsed:.1f}s ({len(response)} chars)")
    print(f"📬 Response preview: {response}")

    state['llm_response'] = response
    traj_step(state, state['messages'], response, usage, elapsed, meta=meta)

    return state


def parse_response_node(state: AnalysisState) -> AnalysisState:
    """Parse LLM response"""
    response = state['llm_response']

    response_text = response.strip()

    # Handle markdown code blocks (retain text but strip fences)
    if "```" in response_text:
        response_text = re.sub(r"```[a-zA-Z]*", "", response_text).replace("```", "").strip()

    # Strip markdown emphasis (** for bold, __ for bold-alt) so anchored markers
    # like `**a.**` or `__COVERAGE:__` still match the parsers. Italic single-`*`
    # is left alone to avoid clobbering Java pointers, comments, or wildcards
    # the LLM might include.
    response_text = response_text.replace("**", "").replace("__", "")

    # Parse tool requests from plain text (expects get_method_definition calls)
    tool_requests = []

    # 1) Extract calls like get_method_definition(<expr>) using a small scanner
    key = "get_method_definition"
    idx = 0
    while True:
        pos = response_text.find(key, idx)
        if pos == -1:
            break
        # find the first '(' after the key
        paren_start = response_text.find('(', pos + len(key))
        if paren_start == -1:
            idx = pos + len(key)
            continue

        # scan forward to find the matching ')' handling nested parentheses and ignoring quoted strings
        depth = 0
        i = paren_start
        in_single = False
        in_double = False
        content_start = paren_start + 1
        match_content = None
        while i < len(response_text):
            ch = response_text[i]
            # handle string quoting to avoid closing paren inside strings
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
            # Handle LLM wrapping the arg as a Python dict:
            # get_method_definition({'method_name': 'Foo:bar()'})
            dict_match = re.search(r"['\"]method_name['\"]\s*:\s*['\"](.+?)['\"]", method_name)
            if dict_match:
                method_name = dict_match.group(1).strip()
            if method_name:
                tool_requests.append({
                    "type": "get_method_definition",
                    "args": {"method_name": method_name}
                })
            continue

        # if we reach here, no balanced paren found — move on
        idx = pos + len(key)

    # 2) Also support a colon-style request: get_method_definition: SomeMethod
    for match in re.findall(r"get_method_definition\s*:\s*([^\n]+)", response_text):
        method_name = match.strip().strip('"\'')
        if method_name:
            tool_requests.append({
                "type": "get_method_definition",
                "args": {"method_name": method_name}
            })

    # Parse RETURN: <method> -> <value> declarations emitted by the LLM after each
    # method trace. Last-write-wins: a later RETURN for the same method overwrites
    # the earlier one, so the LLM can revise an initial sloppy answer.
    method_return_values: Dict[str, str] = state.get('method_return_values') or {}
    for raw_method, raw_value in re.findall(
        r"(?im)^RETURN:\s+(.+?)\s+->\s+(.+)$", response_text
    ):
        method_name = raw_method.strip()
        return_value = raw_value.strip()
        if method_name:
            method_return_values[method_name] = return_value
    state['method_return_values'] = method_return_values

    state['current_understanding'] = response_text
    state['tool_requests'] = tool_requests
    state['needs_line_coverage'] = False

    # Incrementally collect per-method coverage emitted this iteration.
    # Last-write wins per method signature; matched sigs are popped from the stack.
    #
    # Skip parsing on iteration 1: parse_response_node runs before this turn's
    # tool calls are executed, so on iteration 1 the LLM has not yet received any
    # method body. Any COVERAGE block it emits at that point must be fabricated
    # (the model imagining the source) and is discarded to keep junk out of
    # state['method_coverage'].
    pending = state.get('pending_methods') or []
    if state.get('iteration', 0) == 0:
        new_coverage, popped = {}, set()
        if re.search(r'(?m)^\s*COVERAGE:', response_text):
            print("⚠ COVERAGE block in iteration 1 ignored — "
                  "no method body has been fetched yet (fabrication guard).")
    else:
        new_coverage, popped = _parse_method_coverage(response_text, pending)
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

    # Termination: explicit DONE sentinel (uppercase, on its own line), no pending
    # tool calls, methods still owed a COVERAGE block, AND at least one method
    # actually covered. The last condition guards the case where the LLM's first
    # fetches are all java.* built-ins (which never enter the pending stack), so
    # the stack stays empty and "DONE" would otherwise be wrongly accepted.
    # FAILURE block (failure-reason mode). Parsed before the DONE check so a run
    # that emits it is recorded even if DONE is later rejected.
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

    # Read-only introspection: ask the model to justify the step it just took.
    # Off unless PROBE_MODE=1. Nothing here feeds back into the loop, so the
    # trajectory is identical to a non-probed run.
    if probe_enabled():
        kind, target = classify_step(tool_requests, list(new_coverage), done_signal)
        if kind:
            traj_probe(state, run_probe(state['messages'], response_text,
                                        kind, target))

    if tool_requests:
        print(f"Tool requests: {len(tool_requests)}")
    else:
        print("No tool requests found in response")
        if done_signal:
            print("✓ DONE sentinel detected — marking complete")

    return state


def execute_tools_node(state: AnalysisState) -> AnalysisState:
    """Execute tool requests"""
    requests_list = state.get('tool_requests', [])

    if not requests_list:
        if state.get('method_coverage'):
            print(f"⚠ No tool requests (coverage so far: {len(state['method_coverage'])} method(s))")
        else:
            print("⚠ No tool requests made")
        return state

    # Dedupe within the iteration: a flailing LLM can emit the same
    # get_method_definition(name) a hundred times in one turn (seen in Lang-9b
    # iter 12 — 147 requests, almost all duplicates of junit Assert variants).
    # Collapse to first-seen, preserving order.
    seen = set()
    deduped = []
    for req in requests_list:
        key = (req.get('type'), repr(sorted((req.get('args') or {}).items())))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(req)

    # Hard cap. Genuine iterations rarely need more than a handful of fetches;
    # anything above this is almost always pathological.
    MAX_REQUESTS_PER_ITERATION = 5
    dropped_dup = len(requests_list) - len(deduped)
    if len(deduped) > MAX_REQUESTS_PER_ITERATION:
        dropped_cap = len(deduped) - MAX_REQUESTS_PER_ITERATION
        deduped = deduped[:MAX_REQUESTS_PER_ITERATION]
    else:
        dropped_cap = 0

    if dropped_dup or dropped_cap:
        print(
            f"⚠ Trimmed tool requests: {len(requests_list)} → {len(deduped)} "
            f"(deduped {dropped_dup}, capped {dropped_cap})"
        )

    requests_list = deduped

    # Cross-iteration repeat detection (Fix 3). A flailing LLM (seen on Math-18b
    # CMAESOptimizer:optimize, Math-1b BigFraction:BigFraction) will re-emit the
    # exact same failing get_method_definition call for 14 iterations in a row,
    # burning the whole run. Catch repeats whose past result was "not found" or
    # "built-in", and short-circuit them with a stronger directive instead of
    # re-asking the tool.
    # Canonicalize args['method_name'] before hashing so that whitespace-only
    # variants of the same call ('(double, int)' vs '(double,int)') resolve to
    # the same key and REPEAT BLOCKED fires correctly.
    def _canon_request_key(tool_type: str, args: Dict[str, Any]) -> Tuple[str, str]:
        canon = dict(args or {})
        if isinstance(canon.get('method_name'), str):
            canon['method_name'] = _canonical_sig(canon['method_name'])
        return (tool_type, repr(sorted(canon.items())))

    past_failed_args = set()
    failure_markers = ("No method body found", "it is built-in method")
    for entry in state.get('tool_history') or []:
        past_req = entry.get('request', {}) or {}
        past_args = past_req.get('args', {}) or {}
        past_result = entry.get('result', '') or ''
        if any(marker in past_result for marker in failure_markers):
            past_failed_args.add(_canon_request_key(past_req.get('type'), past_args))

    print(f"\nExecuting {len(requests_list)} tool request...")

    for i, req in enumerate(requests_list):
        tool_type = req.get('type')
        args = req.get('args', {})
        repeat_key = _canon_request_key(tool_type, args or {})

        print(f"  {i+1}. {tool_type}({args})")

        if repeat_key in past_failed_args:
            method_name = (args or {}).get('method_name', '')
            result = (
                f"REPEAT BLOCKED: you already requested '{method_name}' in a "
                f"prior iteration and it returned no method body. Do NOT retry "
                f"this exact name. Either (a) the method is inherited from a "
                f"parent class — try fetching it on the parent, (b) it lives "
                f"in a different package, or (c) it is framework/JDK code and "
                f"cannot be analyzed. Move on to the next method in the test, "
                f"or emit DONE if no other methods remain."
            )
            print(f"     ⊘ {result[:100]}...")
        else:
            result = execute_tool(state, tool_type, args)
            print(f"     → {result[:100]}...")

        if 'tool_history' not in state or state['tool_history'] is None:
            state['tool_history'] = []

        state['tool_history'].append({
            'iteration': state['iteration'],
            'request': req,
            'result': result,
        })
        traj_observe(state, req, result)

        # Record a requested name that returned no fetchable body — truly missing
        # ("No method body found") or built-in ("it is built-in method"), per
        # failure_markers — so build_prompt_node can warn the LLM off re-asking
        # it. Dedupe by canonical signature; store the raw name for display.
        if any(marker in result for marker in failure_markers):
            method_name = (args or {}).get('method_name', '')
            if method_name:
                nonexistent = state.setdefault('nonexistent_methods', [])
                canon = _canonical_sig(method_name)
                if all(_canonical_sig(x) != canon for x in nonexistent):
                    nonexistent.append(method_name)

        # If the tool returned a method body, push its canonical sig onto the
        # pending stack so we know we still owe it a COVERAGE block.
        m = re.search(r'^\s*Method:\s*(\S.*?)\s*$', result, re.MULTILINE)
        if m:
            canonical = m.group(1).strip()
            pending = state.setdefault('pending_methods', [])
            if canonical not in pending:
                pending.append(canonical)
                print(f"     ↪ pending stack push: {canonical} (depth: {len(pending)})")

    return state


def check_completion_node(state: AnalysisState) -> AnalysisState:
    """Check if analysis should continue or end and update state"""
    if state.get('done', False):
        print("\n✓ Analysis marked complete by LLM!")
        return state

    if state['iteration'] >= state['max_iterations'] - 1:
        if state.get('needs_line_coverage', False):
            state['max_iterations'] += 3
            print(
                f"\n⚠ Extending max iterations to {state['max_iterations']} "
                "to finish line-level coverage."
            )
        else:
            print(f"\n⚠ Reached max iterations ({state['max_iterations']})")
            state['done'] = True
            return state

    state['iteration'] += 1
    return state


def should_continue(state: AnalysisState) -> str:
    """Router function to decide next step"""
    if state.get('done', False) or state.get('error'):
        return "complete"
    return "continue"


def generate_report_node(state: AnalysisState) -> AnalysisState:
    """Generate final report"""
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print(f"Iterations: {state['iteration'] + 1}")
    print(f"Tool calls: {len(state.get('tool_history', []))}")
    print(f"Execution path identified: {len(state['lines_to_execute'])} methods/lines")

    state['done'] = True
    mutation_id = state.get('mutation_id', 'None')
    report = f"""Apache Math3 Execution Path Analysis Report (LangGraph)
Generated: {datetime.now().isoformat()}

Mutation ID: {state.get('mutation_id', 'None')}

Methods/Lines to Execute:
"""
    if state['lines_to_execute']:
        for i, line in enumerate(state['lines_to_execute'], 1):
            report += f"{i}. {line}\n"
    else:
        report += "None identified\n"

    report += f"\n{'='*60}\nFINAL COVERAGE OUTPUT\n{'='*60}\n\n"
    method_coverage = state.get('method_coverage') or {}
    report += json.dumps({"method_coverage": method_coverage}, indent=2) + "\n"

    report += f"\n{'='*60}\nTOOL EXECUTION HISTORY\n{'='*60}\n\n"

    tool_history_items = state.get('tool_history', [])
    if len(tool_history_items) > 100:
        print(f"⚠️  WARNING: tool_history has {len(tool_history_items)} entries — showing first 100.")
        tool_history_items = tool_history_items[:100]

    for i, entry in enumerate(tool_history_items, 1):
        req = entry.get('request', {})
        result = entry.get('result', '')
        report += f"{i}. {req.get('type')}({req.get('args', {})})\n"
        report += f"   Result: {result[:300]}...\n\n"

    output_dir = Path(state['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    project_name = state.get('project_name', 'unknown')
    bug_number = state.get('bug_number', 'unknown')
    report_path = output_dir / f"langgraph_analysis_{project_name}_{bug_number}_{mutation_id}.txt"
    report_path.write_text(report, encoding='utf-8')

    state['report_path'] = str(report_path)

    # terminal failure-reason probe (FAILURE_PROBE=1); no effect on the loop
    fp = run_failure_probe(state)
    if fp:
        state['failure_prediction'] = fp.get('parsed') or {}
        state['failure_probe_raw'] = fp.get('answer')

    # terminal top-5 suspicious-methods probe (SUSPECTS_PROBE=1)
    sp = run_suspects_probe(state)
    if sp:
        state['suspects_prediction'] = sp.get('parsed') or {}

    traj_write(state)

    print(f"\n✓ Report saved to: {report_path}")
    print("✓ Graph execution complete - returning to main()")

    return state


# ============================================================
# BUILD GRAPH
# ============================================================

def build_graph() -> StateGraph:
    """Build the LangGraph workflow"""
    workflow = StateGraph(AnalysisState)

    # Add nodes
    workflow.add_node("initialize", initialize_node)
    workflow.add_node("build_prompt", build_prompt_node)
    workflow.add_node("llm_call", llm_call_node)
    workflow.add_node("parse_response", parse_response_node)
    workflow.add_node("execute_tools", execute_tools_node)
    workflow.add_node("check_completion", check_completion_node)
    workflow.add_node("generate_report", generate_report_node)

    # Set entry point
    workflow.set_entry_point("initialize")

    # Add edges
    workflow.add_edge("initialize", "build_prompt")
    workflow.add_edge("build_prompt", "llm_call")
    workflow.add_edge("llm_call", "parse_response")
    workflow.add_edge("parse_response", "execute_tools")
    workflow.add_edge("execute_tools", "check_completion")

    # Conditional edge based on completion check
    workflow.add_conditional_edges(
        "check_completion",
        should_continue,
        {
            "continue": "build_prompt",
            "complete": "generate_report"
        }
    )

    workflow.add_edge("generate_report", END)

    return workflow.compile()
