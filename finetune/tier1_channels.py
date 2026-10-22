"""
tier1_channels.py -- Tier-1 target channels for the SFT dataset.

"Tier 1" means: derivable from artifacts that already exist (the Cobertura
oracle in `<Proj>_Method_Coverage.json` / `*_All_Bugs_Merged.json`, plus the
method source and CFG markers returned by `get_method_definition`). Nothing here
needs a new instrumented oracle run -- that is Tier 2 (per-line variable state),
and it is deliberately not implemented here.

Three channels:

  1. BRANCH OUTCOME  -- which way a condition actually went, appended as a fifth
     column on the existing `e.` rows:  `<line> <cond_id> <covered> <total> <T|F|TF>`
     The oracle records that condition 0 took 1 of 2 outcomes; it does not record
     *which*. Direction is recovered structurally: locate the then/else regions of
     the conditional in the source, then ask which of them contain covered lines.

  2. HIT BUCKET      -- `b.` becomes ONE / FEW / MANY instead of an exact count.
     Exact loop-trip counts depend on input sizes the model cannot see from
     source; supervising them teaches noise. (TRACED's RQ3 makes the same
     argument for concrete variable values.)

  3. NOT_EXECUTED    -- methods the agent can see being called from a method it
     inspected, which the failing test never entered. Currently this fact exists
     only as silence in the target.

Honesty rules, enforced in code rather than by convention:

  * Direction is emitted ONLY for a line carrying exactly one condition with two
    branches. Compound conditions (`A && B && C`) report several condition ids at
    one line and short-circuit, so which clause was responsible for a non-taken
    branch is not recoverable from coverage counts. Those rows get `?`. Resolving
    them is exactly what the Tier-2 instrumented run buys.
  * Every derived direction is cross-checked against the oracle's own
    covered/total branch counts. A derivation that disagrees is discarded as `?`
    rather than trusted. `derive_outcomes` returns the tally so the disagreement
    rate can be reported instead of assumed.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# hit buckets
# ---------------------------------------------------------------------------

FEW_MAX = 10


def hit_bucket(hits: int) -> str:
    """Exact hit count -> coarse bucket. See module docstring for why."""
    if hits <= 1:
        return "ONE"
    if hits <= FEW_MAX:
        return "FEW"
    return "MANY"


# ---------------------------------------------------------------------------
# branch outcome direction
# ---------------------------------------------------------------------------

UNKNOWN = "?"

# A conditional whose body may be a brace block or a single statement.
_IF = re.compile(r"^\s*(\}\s*)?(else\s+if|if)\s*\(")
_ELSE = re.compile(r"^\s*(\}\s*)?else\b(?!\s*if)")
_LOOP = re.compile(r"^\s*(while|for)\s*\(")
_DO = re.compile(r"^\s*(\}\s*)?do\b")


def _indent(text: str) -> int:
    return len(text) - len(text.lstrip())


def _is_code(text: str) -> bool:
    """Blank lines, brace-only lines and comments carry no coverage of their own."""
    s = text.strip()
    if not s or s in ("{", "}", "};", ")", ");"):
        return False
    return not (s.startswith("//") or s.startswith("/*") or s.startswith("*"))


def _region_after(line: int, src: Dict[int, str], stop: int) -> List[int]:
    """Lines belonging to the block opened at `line`, by indentation.

    Deliberately indentation-based rather than a real brace parser: the source
    handed to the agent is a method view, so it is already well-formed and
    consistently indented, and a mis-parse here degrades to UNKNOWN via the
    cross-check below rather than to a wrong label.
    """
    base = _indent(src[line])
    body: List[int] = []
    n = line + 1
    while n <= stop:
        text = src.get(n)
        if text is None:
            n += 1
            continue
        if not _is_code(text):
            n += 1
            continue
        if _indent(text) <= base:
            break
        body.append(n)
        n += 1
    return body


def _else_region(line: int, src: Dict[int, str], stop: int) -> List[int]:
    """The `else` arm matching the conditional opened at `line`, if any."""
    base = _indent(src[line])
    n = line + 1
    # walk past the then-block
    while n <= stop:
        text = src.get(n)
        if text is None or not _is_code(text):
            # a closing brace at base indent may carry the `else`
            if text is not None and _ELSE.match(text) and _indent(text) <= base:
                return _region_after(n, src, stop)
            n += 1
            continue
        if _indent(text) <= base:
            break
        n += 1
    while n <= stop:
        text = src.get(n)
        if text is None:
            n += 1
            continue
        if _ELSE.match(text):
            return _region_after(n, src, stop)
        if _is_code(text):
            break
        n += 1
    return []


def _first_code_after_block(line: int, src: Dict[int, str], stop: int) -> Optional[int]:
    """First executable line at or below the conditional's own indentation."""
    base = _indent(src[line])
    body = _region_after(line, src, stop)
    n = (body[-1] if body else line) + 1
    while n <= stop:
        text = src.get(n)
        if text is not None and _is_code(text) and _indent(text) <= base:
            return n
        n += 1
    return None


def derive_line_outcome(line: int, src: Dict[int, str],
                        covered: Set[int]) -> str:
    """T / F / TF / '?' for the two-branch condition at `line`.

    `covered` is the set of lines the oracle reports as executed. The rule is
    just: did the then-arm run, did the else-arm run.
    """
    text = src.get(line)
    if text is None:
        return UNKNOWN
    stop = max(src)

    is_branch = bool(_IF.match(text) or _LOOP.match(text) or _DO.match(text))
    if not is_branch:
        # ternaries and other in-expression conditions: both arms sit on one
        # line, so covered-line data cannot separate them.
        return UNKNOWN

    then_lines = _region_after(line, src, stop)
    else_lines = _else_region(line, src, stop)

    took_true = any(n in covered for n in then_lines)
    took_false = any(n in covered for n in else_lines)

    if not took_false and not else_lines:
        # No else arm: FALSE is observable only as "reached the condition but
        # skipped the body, and execution continued past the block".
        #
        # Note what is deliberately NOT inferred here: a loop whose body ran and
        # whose following line is covered has *usually* also evaluated its guard
        # false, but not if it left via break/return. That inference cost 17.5%
        # disagreement with the oracle counts on Math, so it is gone -- the
        # covered/total counts answer that case directly (see derive_outcomes).
        nxt = _first_code_after_block(line, src, stop)
        if line in covered and not took_true and nxt is not None and nxt in covered:
            took_false = True

    if took_true and took_false:
        return "TF"
    if took_true:
        return "T"
    if took_false:
        return "F"
    return UNKNOWN


def derive_outcomes(src: Dict[int, str], ora: Dict[int, Dict],
                    keep: Optional[List[int]] = None,
                    ) -> Tuple[Dict[Tuple[int, int], str], Dict[str, int]]:
    """{(line, cond_id): outcome} plus a tally of how the derivation went.

    Only single-condition, two-branch lines are eligible. The oracle's own counts
    are authoritative and are consulted first:

        covered == 2 of 2  ->  both outcomes taken; 'TF' follows from the counts
                               alone, no source inspection needed
        covered == 1 of 2  ->  exactly one outcome taken; which one is not in the
                               counts, so the then/else regions decide it

    In the second case the structural result is accepted only when it names
    exactly one direction. A derivation that reports both (or neither) is a
    disagreement with the counts, so it is discarded as '?' and tallied -- the
    disagreement rate is reported rather than assumed.
    """
    covered_lines = set(ora)
    out: Dict[Tuple[int, int], str] = {}
    tally = {"eligible": 0, "skipped_multi": 0, "skipped_nonbinary": 0,
             "from_counts": 0, "derived": 0, "conflict": 0, "undetermined": 0}

    lines = keep if keep is not None else sorted(ora)
    for L in lines:
        rec = ora.get(L)
        if not rec or not rec["conds"]:
            continue
        if len(rec["conds"]) > 1:
            tally["skipped_multi"] += len(rec["conds"])
            for cid, _c, _t in rec["conds"]:
                out[(L, cid)] = UNKNOWN
            continue
        cid, cov_br, tot_br = rec["conds"][0]
        if tot_br != 2:
            tally["skipped_nonbinary"] += 1
            out[(L, cid)] = UNKNOWN
            continue

        tally["eligible"] += 1

        if cov_br == 2:
            out[(L, cid)] = "TF"
            tally["from_counts"] += 1
            continue
        if cov_br != 1:
            out[(L, cid)] = UNKNOWN
            tally["undetermined"] += 1
            continue

        got = derive_line_outcome(L, src, covered_lines)
        if got in ("T", "F"):
            tally["derived"] += 1
        elif got == "TF":
            got = UNKNOWN
            tally["conflict"] += 1
        else:
            tally["undetermined"] += 1
        out[(L, cid)] = got

    return out, tally


# ---------------------------------------------------------------------------
# method-level negatives
# ---------------------------------------------------------------------------

_SIMPLE = re.compile(r"^(?:[\w.$]+):([\w<>$]+)\(")


def _simple_name(sig: str) -> str:
    m = _SIMPLE.match(sig)
    return m.group(1) if m else ""


def find_negatives(body: str, callgraph_sigs: List[str], executed: Set[str],
                   limit: int = 4) -> List[str]:
    """Methods called from `body` that the failing test never entered.

    Two restrictions, both about only asserting what the agent could actually
    determine:

    * Only call sites visible in the inspected body count. Whole-project
      non-execution is not a decision the agent faces and would swamp the record.
    * The call token must resolve to exactly ONE callgraph signature. Matching on
      simple name alone makes `x.equals(y)` name every `equals(Object)` in the
      project, and declaring all of them not-executed is arbitrary -- the agent
      has no way to pick the intended receiver either. Ambiguous names are
      dropped rather than guessed.
    """
    if not body:
        return []
    called = set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", body))

    by_name: Dict[str, List[str]] = {}
    for sig in callgraph_sigs:
        name = _simple_name(sig)
        if name:
            by_name.setdefault(name, []).append(sig)

    hits: List[str] = []
    for name in called:
        cands = by_name.get(name)
        if not cands or len(cands) != 1:
            continue                      # unknown, or ambiguous receiver
        sig = cands[0]
        if sig not in executed:
            hits.append(sig)
    hits.sort()
    return hits[:limit]


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------

def outcomes_block(sig: str, keep: List[int], ora: Dict[int, Dict],
                   outcomes: Dict[Tuple[int, int], str],
                   bucket_hits: bool = True) -> str:
    """OUTCOMES block -- emitted *after* COVERAGE, never inside it.

    The COVERAGE a-e schema is frozen: `graph_nodes.parse_response_node` reads it
    at eval time and the builder round-trips every gold target through that same
    parser, which is what makes "correct by construction" true. Adding a fifth
    column to `e.` or replacing exact hits in `b.` would break that round-trip.
    So the new information goes in its own block, which the existing parser
    ignores and every existing scorer is unaffected by.

    Rows with no recoverable direction are omitted rather than emitted as '?':
    a target should assert only what the oracle supports.
    """
    rows = []
    for L in keep:
        for cid, _cov, _tot in ora[L]["conds"]:
            o = outcomes.get((L, cid), UNKNOWN)
            if o != UNKNOWN:
                rows.append(f"   {L} {cid} {o}")
    if bucket_hits:
        buckets = ", ".join(hit_bucket(ora[L]["hits"]) for L in keep)
        rows.append(f"   hits: {buckets}")
    if not rows:
        return ""
    return "\n".join([f"OUTCOMES: {sig}"] + rows)


def negatives_block(sigs: List[str]) -> str:
    """Methods visible from the inspected body that the failing test never ran."""
    if not sigs:
        return ""
    return "NOT_EXECUTED: " + "\n              ".join(sigs)
