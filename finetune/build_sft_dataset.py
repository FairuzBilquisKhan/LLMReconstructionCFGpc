#!/usr/bin/env python3
"""build_sft_dataset.py — build a LLaMA-Factory alpaca-format SFT dataset from
the dynamic coverage oracle. No teacher model is used anywhere.

The gold answer for every record is derived deterministically from
data/output/<Proj>_Method_Coverage.json, so targets are correct by construction
rather than filtered for correctness after the fact.

Why the prompts are generated rather than templated
---------------------------------------------------
graph_nodes.build_prompt_node reassigns state['messages'] to exactly
[system, user] on every iteration (graph_nodes.py:744) — history is flattened
into the user turn as text and assistant turns are discarded. Inference is
therefore single-turn, so:

    one agent iteration  ==  one alpaca record

We call build_prompt_node itself instead of reimplementing its five dynamic
blocks. That keeps training prompts byte-identical to inference prompts even if
graph_nodes.py changes later.

Record shape: one record per AGENT TURN
--------------------------------------
Each record's target is what the agent should say on one turn:

    [Reason: ...]                       (only with --reason template)
    COVERAGE: <method whose subtree is now fully fetched>
    a./b./c./d./e.
    RETURN: <method> -> <symbolic value>
    ... more COVERAGE blocks if the depth-first unwind completed several ...
    get_method_definition(<next method>)     <- AT MOST ONE

Turns are laid out as a depth-first traversal: descend by fetching one method
per turn, then unwind, emitting COVERAGE for each method once everything it
calls has been fetched. That mirrors the system prompt's workflow step 2.4
("recurse -- fetch them before finishing this method's RETURN line").

Exactly one fetch per turn is deliberate. The oracle records WHICH methods
executed, not a fetch schedule, so any batch size would be invented supervision
-- and batching leaks the answer, since grouping three callees in one target
tells the model all three execute before it has reasoned about any of them.

Components
----------
  turn  the per-turn record described above
  d4    termination -> target is DONE (emitted only when nothing is pending;
        parse_response_node rejects DONE while the pending stack is non-empty)

Line-level negatives need no component of their own: marked-but-unexecuted lines
are already absent from every COVERAGE target, which is what teaches the model
not to mark everything. That is also why methods with partial coverage must NOT
be filtered out.

NOTE ON THE ITERATION BUDGET: trajectories here are as long as the mutant needs
(a 30-method oracle yields ~30 turns). main.py caps inference at 15 iterations,
so long traces cannot complete at eval time under the current setting. Dataset
construction and that cap are independent decisions; raise max_iterations if you
want long traces to finish.

Targets are restricted to the CFG marker universe (markers n oracle). The system
prompt tells the model to analyse only marked lines; scoring reconciles the rest
via expand_coverage.py. Training on unmarked lines would make the model emit
lines it was told to ignore.

Usage
-----
  # smoke test
  python finetune/build_sft_dataset.py --projects Gson --limit 5 --out data/sft

  # answer-only control (no Reason: prefix) -- run this first
  python finetune/build_sft_dataset.py --projects Math,Gson --reason none

  # with programmatically derived rationales
  python finetune/build_sft_dataset.py --projects Math,Gson --reason template

Outputs into --out:
  sft_train.json, sft_val.json   alpaca records
  manifest.json                  counts, split, caps, provenance
  dataset_info_snippet.json      paste into LLaMA-Factory/data/dataset_info.json
  cfg_cache.json                 memoised tool output (safe to delete)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from callgraph_tools import (  # noqa: E402
    load_callgraph,
    execute_tool,
    _bug_version_from_mutation_id,
)
from callgraph_tools import (  # noqa: E402
    _generate_coverage_questions,
    _prefix_line_numbers,
)
from graph_nodes import (  # noqa: E402
    build_prompt_node,
    parse_response_node,
    _canonical_sig,
)
from mutation_resolver import (  # noqa: E402
    load_mutation_info,
    apply_mutations,
    target_file_to_class,
)
from tier1_channels import (  # noqa: E402
    derive_outcomes,
    outcomes_block,
    find_negatives,
    negatives_block,
)

# Projects reported in the NavBench paper that must never appear in training
# data. Overriding this invalidates the generalization claim in Table II/III.
HELD_OUT_PROJECTS = {"Lang", "Chart", "Cli", "Csv"}

# The authoritative, unaltered coverage oracle. data/output/<Proj>_Method_Coverage.json
# is a DERIVED copy: reparse_logs.py, recover_coverage.py and add_model_coverage.py
# all write there, and the per-model files interleave model predictions with GT in
# the same records. The two agree today (verified byte-identical across all six
# projects, 7,373 mutants) but only this directory is the source of truth.
#
# It also carries four fields the derived copy drops: mutator, method_mutated,
# mutation, and coverage.coverage_success.
DEFAULT_ORACLE_DIR = Path("/mnt/data/mutated_codes")

ORACLE_ENTRY = re.compile(r"^(\d+)\|(\d+)(?:\|\((\d+)/(\d+)\)\|\((.+)\))?$")
MARKED_LINE = re.compile(r"^\s*(\d+):.*<-- \[(\w+)\]")
SRC_LINE = re.compile(r"^\s*(\d+):(.*)$")
METHOD_HEADER = re.compile(r"^\s*Method:\s*(\S.*?)\s*$", re.MULTILINE)

DEAD_RESULT = ("No method body found", "it is built-in method", "REPEAT BLOCKED")

# callgraph_tools catches covTask's SystemExit and returns this string instead,
# so a dead CFG server looks like a marker-less method rather than an error. Left
# unchecked, a whole build silently yields zero records. Detect and abort.
CFG_UNREACHABLE = "tree-climber server is not reachable"


def cfg_server_alive() -> bool:
    """True if the CFG server can parse a trivial Java method right now."""
    from covTask import fetch_cfg, DEFAULT_SERVER
    probe = "class _P { int f(int x){ if (x>0) { return 1; } return 0; } }"
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            return bool(fetch_cfg(probe, DEFAULT_SERVER))
    except SystemExit:
        return False
    except Exception:
        return False


def preflight_cfg() -> None:
    """Parse a trivial Java method before doing any work."""
    from covTask import DEFAULT_SERVER
    if not cfg_server_alive():
        raise SystemExit(
            f"tree-climber CFG server at {DEFAULT_SERVER} is not reachable.\n"
            f"Start it before building -- every method needs one /parse call.\n"
            f"(covTask.DEFAULT_SERVER is {DEFAULT_SERVER}; the usage string it "
            f"prints on failure says port 8001 and is stale.)")


# ---------------------------------------------------------------------------
# oracle parsing
# ---------------------------------------------------------------------------

def parse_oracle_entries(cov: List[str]) -> Dict[int, Dict[str, Any]]:
    """['380|1|(1/2)|(0:1/2)', ...] -> {380: {hits, cov_br, tot_br, conds}}"""
    out: Dict[int, Dict[str, Any]] = {}
    for s in cov:
        m = ORACLE_ENTRY.match(s.strip())
        if not m:
            continue
        line, hits, cov_br, tot_br, conds = m.groups()
        rec: Dict[str, Any] = {
            "hits": int(hits),
            "cov_br": int(cov_br) if cov_br else 0,
            "tot_br": int(tot_br) if tot_br else 0,
            "conds": [],
        }
        if conds:
            for c in conds.split(","):
                cid, frac = c.strip().split(":")
                covered, total = frac.split("/")
                rec["conds"].append((int(cid), int(covered), int(total)))
        out[int(line)] = rec
    return out


def parse_tool_output(result: str) -> Tuple[Dict[int, str], Dict[int, str], str]:
    """Split a get_method_definition result into markers, source and canonical sig."""
    markers: Dict[int, str] = {}
    src: Dict[int, str] = {}
    for ln in result.split("\n"):
        m = SRC_LINE.match(ln)
        if not m:
            continue
        n, text = int(m.group(1)), m.group(2)
        src[n] = text.split("<--")[0].rstrip()
        mk = MARKED_LINE.match(ln)
        if mk:
            markers[n] = mk.group(2)
    header = METHOD_HEADER.search(result)
    return markers, src, (header.group(1).strip() if header else "")


# ---------------------------------------------------------------------------
# gold target construction
# ---------------------------------------------------------------------------

def coverage_block(sig: str, keep: List[int], ora: Dict[int, Dict]) -> str:
    """Deterministic oracle -> COVERAGE block. This is the whole 'no teacher' idea."""
    a, b, c, d, rows = [], [], [], [], []
    for L in keep:
        r = ora[L]
        a.append(str(L))
        b.append(str(r["hits"]))
        c.append(str(r["tot_br"]))
        d.append(str(r["cov_br"]))
        for cid, covered, total in r["conds"]:
            rows.append(f"   {L} {cid} {covered} {total}")
    out = [
        f"COVERAGE: {sig}",
        f"a. {', '.join(a)}",
        f"b. {', '.join(b)}",
        f"c. {', '.join(c)}",
        f"d. {', '.join(d)}",
        "e.",
    ]
    out.extend(rows)
    return "\n".join(out)


_PHRASINGS = [
    "{n} `{code}` is {tf} only (c{cid} 1/2), so line {nxt} {verb}.",
    "At {n}, `{code}` evaluates {tf} -- 1 of 2 branches -- and {nxt} {verb}.",
    "{n} takes the {tf_l} branch of `{code}` (c{cid} 1/2); {nxt} {verb}.",
    "`{code}` at {n} is {tf} (c{cid} 1/2) so {nxt} {verb}.",
]


def render_reason(sig: str, markers: Dict[int, str], src: Dict[int, str],
                  ora: Dict[int, Dict], max_clauses: int = 4) -> str:
    """Programmatic rationale. Clauses are ranked by information value, not line
    order: truncating in line order systematically drops compound conditionals,
    which are the hardest construct (Table V: if-comp 85% branch miss)."""
    rng = random.Random(hashlib.md5(sig.encode()).hexdigest())
    scored: List[Tuple[int, str]] = []

    for n in sorted(markers):
        tag, rec, code = markers[n], ora.get(n), src.get(n, "").strip()
        if tag != "CONDITION":
            continue
        if rec is None:
            scored.append((1, f"{n} `{code}` is never reached."))
            continue

        conds = rec["conds"]
        if not conds:
            continue
        op = "&&" if "&&" in code else ("||" if "||" in code else None)

        # Only claim something about the next line when the guarded block
        # actually starts there. For a single-line `if (x) stmt;` the guarded
        # statement is on THIS line, so n+1 says nothing and the claim would be
        # false -- never train on that.
        nxt = n + 1
        block_follows = code.rstrip().endswith("{")
        ran = nxt in ora
        tail = (f", and line {nxt} {'runs' if ran else 'is skipped'}"
                if block_follows else "")

        # short-circuit: a condition that was never evaluated, after one that was
        sc = next(((i, cid) for i, (cid, cov, _t) in enumerate(conds)
                   if cov == 0 and i > 0), None)

        if sc and op:
            i, cid = sc
            prev = conds[i - 1][0]
            was = "FALSE" if op == "&&" else "TRUE"
            clause = (f"{n} `{code}`: c{cid} is never evaluated, so {op} "
                      f"short-circuits -- c{prev} was {was} "
                      f"({rec['cov_br']}/{rec['tot_br']}){tail}.")
            weight = 5
        elif len(conds) == 1:
            cid, cov, _t = conds[0]
            if cov == 1:
                taken = "TRUE" if ran else "FALSE"
                clause = rng.choice(_PHRASINGS).format(
                    n=n, code=code, tf=taken, tf_l=taken.lower(), cid=cid,
                    nxt=nxt, verb="runs" if ran else "is skipped")
                if not block_follows:      # drop the unsupported n+1 clause
                    clause = (f"{n} `{code}` is {taken} only "
                              f"(c{cid} 1/2, {rec['hits']} hits).")
                weight = 3
            elif cov == 2:
                clause = (f"{n} `{code}` is taken both ways over "
                          f"{rec['hits']} hits (c{cid} 2/2).")
                weight = 2
            else:
                clause = f"{n} `{code}` has no branch covered (0/{rec['tot_br']})."
                weight = 2
        else:
            detail = ", ".join(f"c{cid} {cov}/2" for cid, cov, _t in conds)
            clause = (f"{n} `{code}` has {len(conds)} conditions ({detail}) over "
                      f"{rec['hits']} hits -> {rec['cov_br']}/{rec['tot_br']}{tail}.")
            weight = 4

        scored.append((weight, clause))

    scored.sort(key=lambda t: -t[0])
    clauses = [c for _, c in scored[:max_clauses]]
    return ("Reason: " + " ".join(clauses)) if clauses else ""


def return_line(sig: str, markers: Dict[int, str], src: Dict[int, str],
                ora: Dict[int, Dict]) -> str:
    """Symbolic return, or "" when it cannot be derived.

    The oracle records no runtime values, but it does record WHICH return
    statement executed, which is enough for a symbolic answer. When nothing is
    derivable we emit no RETURN line at all rather than assert a value: training
    on a wrong `-> void` would teach the model to fabricate return values, and
    those values are fed back into later prompts as context.
    """
    def expr_at(n: int) -> str:
        e = src.get(n, "").strip().rstrip(";")
        return e[len("return"):].strip() if e.startswith("return") else ""

    # 1. an executed RETURN-marked line
    for n in sorted(n for n, t in markers.items() if t == "RETURN" and n in ora):
        if (e := expr_at(n)):
            return f"RETURN: {sig} -> {e}"
    # 2. any executed line that is textually a return
    for n in sorted(n for n in ora if src.get(n, "").strip().startswith("return")):
        if (e := expr_at(n)):
            return f"RETURN: {sig} -> {e}"
    # 3. no return statement anywhere in the body => genuinely void
    if not any(t.strip().startswith("return") for t in src.values()):
        return f"RETURN: {sig} -> void"
    # 4. a return exists but we cannot tell which value: say nothing
    return ""


# ---------------------------------------------------------------------------
# trajectory ordering (a design choice, not ground truth -- see docstring)
# ---------------------------------------------------------------------------

def order_methods(oracle: Dict[str, List[str]], bodies: Dict[str, str],
                  test_def: str) -> Tuple[List[str], Dict[str, int]]:
    """Approximate depth-first traversal over oracle methods.

    Returns (fetch_order, ready_at) where:
      fetch_order  pre-order -- the sequence of get_method_definition calls
      ready_at     sig -> index in fetch_order of the LAST method in sig's
                   subtree. A method's COVERAGE block can only be emitted once
                   everything it calls has been fetched, which is exactly the
                   depth-first unwind the system prompt describes ("2.4 If this
                   method calls other methods, recurse -- fetch them before
                   finishing this method's RETURN line").

    The oracle gives a SET of executed methods, not an order or a call graph
    (<Proj>-all_methods.json has no edges). Callees are approximated by textual
    containment of simple method names, seeded from the test body. This ordering
    is a design choice, not ground truth -- state it as such in any write-up.
    """
    sigs = list(oracle.keys())
    simple = {s: s.split(":")[-1].split("(")[0] for s in sigs}
    seen: set = set()
    order: List[str] = []
    ready: Dict[str, int] = {}

    def visit(sig: str, depth: int = 0) -> None:
        if sig in seen or depth > 12:
            return
        seen.add(sig)
        order.append(sig)
        body = bodies.get(sig, "")
        for other in sigs:
            if other not in seen and simple[other] and simple[other] in body:
                visit(other, depth + 1)
        ready[sig] = len(order) - 1        # last fetch index in my subtree

    for sig in sigs:
        if simple[sig] and simple[sig] in test_def:
            visit(sig)
    for sig in sigs:                       # anything not textually reachable
        if sig not in seen:
            visit(sig)
    return order, ready


# ---------------------------------------------------------------------------
# record assembly
# ---------------------------------------------------------------------------

def build_method_view(sig: str, body: str, start_line: int,
                      mutations: List[Dict[str, Any]],
                      stats: Dict[str, int]) -> str:
    """Produce the exact string get_method_definition would return, but with the
    mutation resolved from <Proj>_mutation_info.json instead of the embedded
    `mutation` field.

    Order matters: the mutation is applied to the SOURCE first, then tree-climber
    computes CFG markers on the mutated body. Doing it the other way would mark
    the unmutated control flow -- and a ROR/COR mutation changes exactly that.

    Formatting reuses callgraph_tools' own helpers so the output is byte-identical
    in shape to the live tool; only the mutation step differs.
    """
    body, n = apply_mutations(body, sig, start_line, mutations, stats)
    stats["methods_mutated"] += bool(n)
    questions = _generate_coverage_questions(body)
    questions = _prefix_line_numbers(questions, start_line)
    return f"Method: {sig}\n{questions}"


def make_record(state: Dict[str, Any], output: str, buf: io.StringIO,
                meta: Dict[str, Any]) -> Dict[str, Any]:
    with redirect_stdout(buf):
        state = build_prompt_node(state)
    return {
        "system": state["messages"][0]["content"],
        "instruction": state["messages"][1]["content"],
        "output": output,
        "_meta": meta,
    }


def validate_turn(record: Dict[str, Any], expected: Dict[str, List[str]],
                  buf: io.StringIO) -> bool:
    """Round-trip a whole turn (possibly several COVERAGE blocks) through the
    same parser used at eval time. _parse_method_coverage uses finditer, so it
    handles multiple blocks in one response."""
    if not expected:
        return True
    vs: Dict[str, Any] = {
        "llm_response": record["output"],
        "method_coverage": {},
        "method_return_values": {},
        "pending_methods": list(expected),
        "tool_history": [],
        "iteration": 1,
    }
    try:
        with redirect_stdout(buf):
            vs = parse_response_node(vs)
    except Exception:
        return False
    got = vs.get("method_coverage") or {}
    return all(got.get(k) == v for k, v in expected.items())


def validate(record: Dict[str, Any], sig: str, expected: List[str],
             buf: io.StringIO) -> bool:
    """Round-trip the gold target through the same parser used at eval time."""
    # iteration must be >= 1: parse_response_node discards COVERAGE blocks on
    # iteration 0 as fabrication (graph_nodes.py:911), since no body has been
    # fetched yet at that point. pending_methods seeds the canonical-sig lookup.
    vs: Dict[str, Any] = {
        "llm_response": record["output"],
        "method_coverage": {},
        "method_return_values": {},
        "pending_methods": [sig],
        "tool_history": [],
        "iteration": 1,
    }
    try:
        with redirect_stdout(buf):
            vs = parse_response_node(vs)
    except Exception:
        return False
    got = (vs.get("method_coverage") or {}).get(_canonical_sig(sig))
    return got == expected


# ---------------------------------------------------------------------------
# main build
# ---------------------------------------------------------------------------

def load_oracle_mutants(proj: str, oracle_dir: Path, operators: Optional[set],
                        stats: Dict[str, int]) -> List[Dict[str, Any]]:
    """Flatten <Proj>_All_Bugs_Merged.json into one list of mutant records.

    Shape: {"metadata": ..., "bugs": {bug_id: {"metadata":..., "mutants": [...]}}}
    Each mutant carries mutant_id, mutator, method_mutated, mutation, coverage
    and method_coverage.
    """
    path = oracle_dir / f"{proj}_All_Bugs_Merged.json"
    if not path.exists():
        print(f"  !! missing oracle {path}")
        return []
    doc = json.load(open(path))
    out: List[Dict[str, Any]] = []
    for _bug_id, bug in (doc.get("bugs") or {}).items():
        for m in bug.get("mutants") or []:
            # coverage_success is the oracle's own flag for a run whose coverage
            # collection failed (crash / timeout). It aligns exactly with an
            # empty method_coverage across all six projects, but it is the
            # semantically correct filter, so use it.
            if not (m.get("coverage") or {}).get("coverage_success"):
                stats["coverage_failed"] += 1
                continue
            if not (m.get("method_coverage") or {}):
                stats["empty_oracle"] += 1
                continue
            ops = {o.strip() for o in (m.get("mutator") or "").split(",") if o.strip()}
            if operators and not (ops & operators):
                stats["operator_filtered"] += 1
                continue
            out.append(m)
    return out


def build_for_project(proj: str, args, cache: Dict[str, str],
                      stats: Dict[str, int]) -> List[Dict[str, Any]]:
    raw = REPO / "data" / "raw" / f"{proj}-all_methods.json"
    tdf = REPO / "data" / "raw" / f"{proj}_test_def.json"
    for p in (raw, tdf):
        if not p.exists():
            print(f"  !! missing {p}, skipping {proj}")
            return []

    buf = io.StringIO()
    with redirect_stdout(buf):
        cg = load_callgraph(str(raw))

    tests = {}
    for e in json.load(open(tdf)):
        defs = e.get("test_definitions") or []
        code = defs[0].get("code", "") if defs else ""
        name = (e.get("failed_tests") or [""])[0]
        tests[e["project_bug_name"]] = (name, code)

    bodies_by_ver = cg.get("method_bodies_by_version", {})
    starts_by_ver = cg.get("method_start_lines_by_version", {})
    # Authoritative mutation source. The `mutation` field embedded in
    # <Proj>-all_methods.json lacks target_file and resolves for only 4-14% of
    # mutated methods on most projects -- see finetune/mutation_resolver.py.
    mut_info = load_mutation_info(proj, REPO / "data" / "raw")
    if not mut_info:
        print(f"  !! no {proj}_mutation_info.json -- bodies will NOT be mutated")
    oracle_rows = load_oracle_mutants(proj, args.oracle_dir, args.operators, stats)

    by_version: Dict[str, List[Dict]] = defaultdict(list)
    for row in oracle_rows:
        mid = row.get("mutant_id") or ""
        by_version[_bug_version_from_mutation_id(mid)].append(row)

    rng = random.Random(args.seed)
    records: List[Dict[str, Any]] = []
    per_method_count: Dict[str, int] = defaultdict(int)
    n_mutants = 0

    for version in sorted(by_version):
        if version not in tests:
            stats["no_test_def"] += 1
            continue
        test_name, test_def = tests[version]
        if not test_def.strip():
            stats["empty_test_def"] += 1
            continue

        rows = by_version[version]
        rng.shuffle(rows)
        rows = rows[: args.max_per_version]

        for row in rows:
            if args.limit and n_mutants >= args.limit:
                return records
            mid = row["mutant_id"]
            oracle = row["method_coverage"]
            mutators = sorted({o.strip() for o in (row.get("mutator") or "").split(",")
                               if o.strip()})
            # Simple names of the methods the mutation actually landed in, e.g.
            # ["peekNumber()"]. Used to tag records that sit at a mutation site so
            # they can be stratified or reported on separately (paper RQ3).
            mutated = [m.split("(")[0] for m in (row.get("method_mutated") or [])]
            bodies = bodies_by_ver.get(version, {})
            start_lines = starts_by_ver.get(version, {})
            mutations = mut_info.get(mid, [])
            # Classes this mutant actually touches. A method is mutation-affected
            # iff its class is here AND a mutation line falls inside its body --
            # checked exactly in _mut_key below, so the cache can never share a
            # mutated body between mutants.
            mut_classes = {
                target_file_to_class(mu.get("target_file", "")) for mu in mutations
            }

            def _mut_key(sig: str) -> str:
                """Per-mutant cache key when a mutation lands in this method,
                per-version otherwise (bodies are then identical across mutants
                of the version, which is ~85% of pairs)."""
                if sig.split(":", 1)[0] not in mut_classes:
                    return f"{version}||{sig}"
                s = start_lines.get(sig, 1)
                e = s + len(bodies.get(sig, "").splitlines()) - 1
                for mu in mutations:
                    if target_file_to_class(mu.get("target_file", "")) != sig.split(":", 1)[0]:
                        continue
                    try:
                        if s <= int(mu.get("line")) <= e:
                            return f"{mid}||{sig}"
                    except (TypeError, ValueError):
                        return f"{mid}||{sig}"      # be conservative
                return f"{version}||{sig}"

            # Restrict to methods the callgraph can actually serve. Dict
            # membership predicts get_method_definition success exactly
            # (verified across Gson/Math/Lang), so filtering up front keeps the
            # DFS indices consistent with what will really be fetched.
            servable = {s: c for s, c in oracle.items() if s in bodies}
            stats["unresolved_method"] += len(oracle) - len(servable)
            if not servable:
                stats["no_servable_methods"] += 1
                continue

            # Whole-trajectory cap: a mutant is skipped only if EVERY method in
            # it is already at the cap. Dropping individual methods mid-DFS would
            # produce trajectories whose prompts and targets disagree.
            if all(per_method_count[s] >= args.max_per_method for s in servable):
                stats["method_cap"] += 1
                continue

            order, ready = order_methods(servable, bodies, test_def)

            # COVERAGE for a method becomes emittable on the turn AFTER the last
            # fetch in its subtree. Deepest-first within a turn, matching the
            # depth-first unwind.
            due: Dict[int, List[str]] = defaultdict(list)
            for s, t_idx in ready.items():
                due[t_idx].append(s)
            pos = {s: i for i, s in enumerate(order)}
            for t_idx in due:
                due[t_idx].sort(key=lambda s: -pos[s])

            state: Dict[str, Any] = {
                "callgraph": cg,
                "iteration": 0,
                "test_name": test_name,
                "test_definition": test_def,
                "mutation_id": mid,          # mandatory: selects the bug version
                "full_method_body": False,
                "tool_history": [],
                "pending_methods": [],
                "method_coverage": {},
                "method_return_values": {},
            }
            base_meta = {"project": proj, "version": version, "mutant_id": mid,
                         "mutators": mutators}
            fetched: Dict[str, Tuple[Dict[int, str], Dict[int, str], str]] = {}
            failed: set = set()
            turn_records: List[Dict[str, Any]] = []
            covered_here: List[str] = []
            pending_cov: List[str] = []
            t = 0
            aborted = False
            loops = 0                 # guard counter, independent of iteration

            # One record per agent turn: COVERAGE for whatever the depth-first
            # unwind has completed, plus AT MOST ONE get_method_definition.
            while t < len(order) or pending_cov:
                parts: List[str] = []
                cov_sigs: List[str] = []
                expected: Dict[str, List[str]] = {}
                for s in pending_cov:
                    if s in failed:
                        continue
                    markers, src, canon = fetched[s]
                    ora = parse_oracle_entries(servable[s])
                    keep = sorted(set(markers) & set(ora))
                    if not keep:
                        stats["no_marker_oracle_overlap"] += 1
                        continue
                    if args.reason == "template":
                        r = render_reason(canon, markers, src, ora, args.max_clauses)
                        if r:
                            parts.append(r)
                    neg: List[str] = []
                    if args.channels == "tier1":
                        outs, tal = derive_outcomes(src, ora, keep)
                        for k, v in tal.items():
                            stats[f"outcome_{k}"] += v
                        # OUTCOMES comes BEFORE COVERAGE: the per-condition
                        # direction is the evidence the coverage answer follows
                        # from, and a target that states the answer first trains
                        # post-hoc justification instead of reasoning. The
                        # COVERAGE parser is order-insensitive (finditer over
                        # 'COVERAGE:' blocks), so this costs nothing.
                        if (ob := outcomes_block(canon, keep, ora, outs,
                                                 args.bucket_hits)):
                            parts.append(ob)
                        # executed set is the full oracle, not `servable`: a
                        # method the callgraph cannot serve still ran, and
                        # labelling it not-executed would be a false negative.
                        neg = find_negatives(bodies.get(s, ""), list(bodies),
                                             set(oracle), args.max_negatives)
                    parts.append(coverage_block(canon, keep, ora))
                    if neg:
                        # a decision, like COVERAGE -- so it follows the evidence
                        stats["negatives_emitted"] += len(neg)
                        parts.append(negatives_block(neg))
                    if (rl := return_line(canon, markers, src, ora)):
                        parts.append(rl)
                    cov_sigs.append(s)
                    expected[canon] = [
                        e for e in servable[s]
                        if (ORACLE_ENTRY.match(e.strip())
                            and int(ORACLE_ENTRY.match(e.strip()).group(1)) in keep)
                    ]

                if t < len(order):
                    parts.append(f"get_method_definition({order[t]})")

                if parts:
                    rec = make_record(
                        state, "\n".join(parts), buf,
                        dict(base_meta, component="turn",
                             covers=[fetched[s][2] for s in cov_sigs],
                             fetches=order[t] if t < len(order) else None,
                             at_mutation_site=any(
                                 m and any(m in s for s in cov_sigs)
                                 for m in mutated)))
                    if args.validate and not validate_turn(rec, expected, buf):
                        stats["failed_roundtrip"] += 1
                        aborted = True       # a bad turn poisons the trajectory
                        break
                    turn_records.append(rec)

                # apply this turn's coverage to the state
                for s in cov_sigs:
                    canon = fetched[s][2]
                    state["method_coverage"][canon] = servable[s]
                    if canon in state["pending_methods"]:
                        state["pending_methods"].remove(canon)
                    covered_here.append(s)
                pending_cov = []

                # apply this turn's single fetch
                if t < len(order):
                    sig = order[t]
                    key = _mut_key(sig)
                    if key in cache:
                        result = cache[key]
                    else:
                        try:
                            with redirect_stdout(buf):
                                result = build_method_view(
                                    sig, bodies[sig],
                                    start_lines.get(sig, 1),
                                    mutations, stats)
                        except SystemExit:
                            print("  !! tree-climber unreachable (8010) -- aborting")
                            raise
                        except Exception:
                            stats["tool_error"] += 1
                            result = "No method body found"
                        cache[key] = result

                    if CFG_UNREACHABLE in result:
                        # callgraph_tools.py:235 turns ANY SystemExit from
                        # covTask.fetch_cfg into this one string, and fetch_cfg
                        # exits on connection errors, HTTP errors AND parse
                        # failures alike. Probe the server to tell a real outage
                        # from a method tree-climber simply cannot handle (e.g.
                        # "Return statement must have an exit node").
                        if cfg_server_alive():
                            stats["cfg_parse_failed"] += 1
                            cache.pop(key, None)   # don't memoise a soft failure
                            failed.add(sig)
                            pending_cov = due.get(t, [])
                            t += 1
                            state["iteration"] += 1
                            continue
                        raise SystemExit(
                            f"tree-climber CFG server is unreachable (died at "
                            f"{sig}). Restart it and rerun; cfg_cache.json makes "
                            f"the rerun cheap.")

                    if any(m in result for m in DEAD_RESULT):
                        stats["unresolved_method"] += 1
                        failed.add(sig)
                    else:
                        markers, src, canon = parse_tool_output(result)
                        if not markers:
                            stats["no_markers"] += 1
                            failed.add(sig)
                        else:
                            canon = canon or _canonical_sig(sig)
                            fetched[sig] = (markers, src, canon)
                            state["tool_history"].append({
                                "iteration": state["iteration"],
                                "request": {"type": "get_method_definition",
                                            "args": {"method_name": sig}},
                                "result": result,
                            })
                            state["pending_methods"].append(canon)
                    pending_cov = due.get(t, [])
                    t += 1

                # Only count a turn the agent actually took. `parts` is empty
                # when the sole method due for COVERAGE had a failed fetch;
                # incrementing there would leave a hole in the ITERATION numbers
                # and make every later record claim a turn index the agent would
                # never reach at inference.
                if parts:
                    state["iteration"] += 1
                loops += 1
                if loops > 200:                   # runaway guard
                    stats["trajectory_too_long"] += 1
                    aborted = True
                    break

            if aborted or not covered_here:
                stats["empty_trajectory"] += int(not aborted)
                n_mutants += 1
                continue

            # Only emit DONE when nothing is still owed a COVERAGE block.
            # parse_response_node rejects DONE while pending_methods is non-empty
            # (graph_nodes.py:936), so training on such a record would teach the
            # model to terminate in a state the runtime refuses to accept.
            # A method that was fetched but had no marker/oracle overlap stays
            # pending forever, which is exactly when this fires.
            if "d4" in args.components:
                if state["pending_methods"]:
                    stats["done_skipped_pending"] += 1
                else:
                    turn_records.append(make_record(
                        state, "DONE", buf,
                        dict(base_meta, component="d4", covers=[], fetches=None,
                             at_mutation_site=False)))

            records.extend(turn_records)
            for s in covered_here:
                per_method_count[s] += 1
            n_mutants += 1

    return records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projects", default="Math,Gson",
                    help="comma-separated training projects (default: Math,Gson)")
    ap.add_argument("--allow-held-out", action="store_true",
                    help="permit paper-reported projects in TRAINING data "
                         "(invalidates generalization claims)")
    ap.add_argument("--components", default="turn,d4",
                    help="turn=one record per agent turn (COVERAGE blocks + at "
                         "most one get_method_definition), d4=DONE record. "
                         "Legacy d1/d2 are accepted as aliases for turn.")
    ap.add_argument("--reason", choices=["none", "template"], default="none",
                    help="none = answer-only control (default)")
    ap.add_argument("--max-clauses", type=int, default=4)
    ap.add_argument("--max-per-version", type=int, default=30)
    ap.add_argument("--max-per-method", type=int, default=40)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=0, help="max mutants per project")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-validate", dest="validate", action="store_false")
    ap.add_argument("--oracle-dir", default=str(DEFAULT_ORACLE_DIR),
                    help=f"dir holding <Proj>_All_Bugs_Merged.json, the "
                         f"authoritative oracle (default: {DEFAULT_ORACLE_DIR})")
    ap.add_argument("--operators", default="",
                    help="only keep mutants using these Major operators, e.g. "
                         "ROR,COR (default: all). ROR/COR create the most branch "
                         "divergence -- see paper Table IV.")
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="drop records longer than this (0 = keep all). Bounds "
                         "peak GPU memory: gemma-3 logits are seq_len x 262208 "
                         "x 4 bytes, so a 24k-token record needs ~24 GiB alone.")
    ap.add_argument("--chars-per-token", type=float, default=2.65,
                    help="chars->tokens ratio for --max-tokens. 2.65 is measured "
                         "against the real gemma3 tokenizer on this data; Java "
                         "tokenizes far worse than prose, so 3.5+ underestimates.")
    ap.add_argument("--channels", choices=["none", "tier1"], default="none",
                    help="none = frozen COVERAGE-only target (default). tier1 "
                         "adds OUTCOMES (per-condition direction derived from "
                         "the oracle + source) and NOT_EXECUTED (methods called "
                         "from the inspected body that never ran) as separate "
                         "blocks. COVERAGE itself is untouched, so the gold "
                         "round-trip through parse_response_node still holds.")
    ap.add_argument("--bucket-hits", action="store_true",
                    help="with --channels tier1, add a bucketed hit line "
                         "(ONE/FEW/MANY) to OUTCOMES. Exact counts stay in "
                         "COVERAGE b. -- this is additive, not a replacement.")
    ap.add_argument("--max-negatives", type=int, default=4,
                    help="cap on NOT_EXECUTED signatures per method block")
    ap.add_argument("--out", default="data/sft")
    args = ap.parse_args()

    args.components = {c.strip() for c in args.components.split(",") if c.strip()}
    if args.components & {"d1", "d2"}:       # legacy names
        args.components = (args.components - {"d1", "d2"}) | {"turn"}
    args.oracle_dir = Path(args.oracle_dir)
    args.operators = {o.strip().upper() for o in args.operators.split(",")
                      if o.strip()} or None
    if not args.oracle_dir.exists():
        print(f"REFUSING: oracle dir {args.oracle_dir} does not exist.",
              file=sys.stderr)
        return 2
    projects = [p.strip() for p in args.projects.split(",") if p.strip()]

    bad = sorted(set(projects) & HELD_OUT_PROJECTS)
    if bad and not args.allow_held_out:
        print(f"REFUSING: {bad} are reported in the NavBench paper and are "
              f"reserved for evaluation.\nTraining on them invalidates the "
              f"Table II/III comparison. Pass --allow-held-out to override.",
              file=sys.stderr)
        return 2
    if bad:
        print(f"!! WARNING: training on held-out project(s) {bad}. "
              f"Fine-tuned numbers on them are NOT reportable.\n")

    preflight_cfg()

    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    # Cache schema version. BUMP THIS whenever the cached string can change for
    # the same key -- otherwise a stale cache silently poisons the build. It has
    # already happened once: caches written before the mutation resolver landed
    # held UNMUTATED bodies under per-mutant keys, and reusing them would have
    # produced a dataset that looked correct and was not.
    CACHE_VERSION = 2
    cache_path = out / "cfg_cache.json"
    cache = {}
    if cache_path.exists():
        try:
            loaded = json.loads(cache_path.read_text())
        except Exception:
            loaded = {}
        if loaded.get("__version__") == CACHE_VERSION:
            cache = loaded
        elif loaded:
            print(f"⚠ discarding cfg_cache.json written by an older schema "
                  f"(v{loaded.get('__version__')} != v{CACHE_VERSION}) — "
                  f"it may contain bodies without mutations applied")
    cache["__version__"] = CACHE_VERSION

    stats: Dict[str, int] = defaultdict(int)
    all_records: List[Dict[str, Any]] = []
    aborted: Optional[str] = None
    try:
        for proj in projects:
            print(f"building {proj} ...")
            recs = build_for_project(proj, args, cache, stats)
            print(f"  {proj}: {len(recs)} records")
            all_records.extend(recs)
    except SystemExit as exc:
        # Never throw away completed work: a project that finished before the
        # failure is still written, and the manifest records that the run was
        # partial so it can't be mistaken for a full build.
        aborted = str(exc)
        print(f"\n!! ABORTED: {aborted}")
        print(f"!! writing the {len(all_records)} records built before the failure")
    except KeyboardInterrupt:
        aborted = "interrupted by user"
        print(f"\n!! interrupted -- writing {len(all_records)} records built so far")
    finally:
        cache_path.write_text(json.dumps(cache))

    if not all_records:
        print("no records built; nothing written")
        return 1 if aborted else 0

    # split by bug version, never by mutant: mutants of one version share bodies
    versions = sorted({r["_meta"]["version"] for r in all_records})
    random.Random(args.seed).shuffle(versions)
    # max(1, ...) so a small run still gets a val split -- but honour val_frac=0.
    n_val = (max(1, int(len(versions) * args.val_frac))
             if versions and args.val_frac > 0 else 0)
    val_versions = set(versions[:n_val])

    seen: set = set()
    train, val = [], []
    for r in all_records:
        # The system prompt MUST be part of the key. The ITERATION 1 instruction
        # is byte-identical for every task (no bodies retrieved yet, fixed
        # directive), so the failing test is identified only by `system`.
        # Keying on (instruction, output) alone collapsed different tests that
        # happened to share a first fetch and silently dropped their opening turn.
        k = hashlib.md5(
            (r["system"] + r["instruction"] + r["output"]).encode()).hexdigest()
        if k in seen:
            stats["duplicate"] += 1
            continue
        seen.add(k)
        (val if r["_meta"]["version"] in val_versions else train).append(r)

    # Drop over-length records rather than letting the trainer truncate them.
    # LLaMA-Factory keeps the target and truncates the SOURCE from its head
    # (supervised.py:79), which cuts the tail -- PENDING COVERAGE and NEXT STEP,
    # the state the answer depends on. A truncated record is a corrupted example.
    # It also bounds peak memory: the fp32 logits tensor is seq_len x 262,208 x 4
    # bytes for gemma-3, so a 24k-token record needs ~24 GiB on its own and OOMs
    # even with liger enabled.
    if args.max_tokens:
        def too_long(r):
            approx = (len(r["system"]) + len(r["instruction"]) + len(r["output"])) / args.chars_per_token
            return approx > args.max_tokens
        before_n = len(train), len(val)
        train = [r for r in train if not too_long(r)]
        val = [r for r in val if not too_long(r)]
        stats["over_max_tokens"] += (before_n[0] - len(train)) + (before_n[1] - len(val))
        print(f"dropped {stats['over_max_tokens']} record(s) over ~{args.max_tokens} tokens "
              f"(chars/{args.chars_per_token})")

    def strip(rs):
        return [{k: v for k, v in r.items() if k != "_meta"} for r in rs]

    (out / "sft_train.json").write_text(json.dumps(strip(train), indent=1))
    (out / "sft_val.json").write_text(json.dumps(strip(val), indent=1))

    # Stats over the DEDUPED set actually written, not the raw generated set --
    # 75% of raw records can be duplicates, so raw counts badly overstate things.
    comp = defaultdict(int)
    ops = defaultdict(int)
    at_site = 0
    for r in train + val:
        comp[r["_meta"]["component"]] += 1
        for o in r["_meta"].get("mutators") or []:
            ops[o] += 1
        at_site += bool(r["_meta"].get("at_mutation_site"))

    manifest = {
        "partial_build": aborted,   # None on a clean run
        "oracle_dir": str(args.oracle_dir),
        "oracle_files": [f"{p}_All_Bugs_Merged.json" for p in projects],
        "operator_filter": sorted(args.operators) if args.operators else None,
        "projects": projects,
        "held_out_never_trained": sorted(HELD_OUT_PROJECTS - set(projects)),
        "do_not_report_finetuned_on": sorted(set(projects) & HELD_OUT_PROJECTS),
        "components": sorted(args.components),
        "reason_mode": args.reason,
        # Tier 1 = derivable from the existing Cobertura oracle + source. The
        # OUTCOMES direction for a compound condition is NOT derivable this way
        # and is omitted, not guessed; that is what a Tier-2 instrumented run
        # would add.
        "channels": args.channels,
        "bucket_hits": bool(args.bucket_hits),
        "caps": {"max_per_version": args.max_per_version,
                 "max_per_method": args.max_per_method},
        "counts": {"train": len(train), "val": len(val),
                   "by_component": dict(comp),
                   "by_mutation_operator": dict(sorted(ops.items(),
                                                       key=lambda kv: -kv[1])),
                   "at_mutation_site": at_site},
        "validation_roundtrip": args.validate,
        "dropped": dict(stats),
        "val_versions": sorted(val_versions),
        "seed": args.seed,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # A complete dataset_info.json so this directory can be passed straight to
    # LLaMA-Factory as --dataset_dir, with no edits to its own data/ folder.
    cols = {"prompt": "instruction", "response": "output", "system": "system"}
    (out / "dataset_info.json").write_text(json.dumps({
        "navbench_sft_train": {"file_name": "sft_train.json", "columns": cols},
        "navbench_sft_val": {"file_name": "sft_val.json", "columns": cols},
    }, indent=2))

    print(f"\ntrain={len(train)}  val={len(val)}  by_component={dict(comp)}")
    print(f"dropped: {dict(stats)}")
    print(f"wrote {out}/sft_train.json, sft_val.json, manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
