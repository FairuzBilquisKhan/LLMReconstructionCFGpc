#!/usr/bin/env python3
"""annotate_coverage.py — render method source with Stage-1 coverage overlaid.

Third evidence format for the Stage-2 FL agent. Where coverage_features.py
reduces a method to a row of numbers, this keeps the SOURCE and marks which
lines the coverage prediction says executed:

      421  public String format(Object obj) { [covered]
      422      if (obj == null) { [covered] br=1/2
      423          return "";
      424      }

    [covered]   the line executed (or is predicted to have)
    br=C/T      C of T branches on that line were taken
    (no mark)   the line did not execute

Bodies come from the callgraph (data/raw/<P>-all_methods_new.json), whose 'lines'
field is a "start-end" span, so body line i maps to source line start+i-1.

Budgeting matters: a bug's candidate methods can run to thousands of source
lines, so methods are truncated around their covered lines and the whole block
is capped. Both limits are reported in the rendered text rather than hidden,
because a silently truncated body would look like an uncovered one.
"""
from __future__ import annotations

import json
import re
from typing import Optional

ENTRY = re.compile(r"^\s*(\d+)\s*\|\s*(\d+)(?:\s*\|\s*\((\d+)\s*/\s*(\d+)\))?")


def parse_span(span) -> Optional[tuple[int, int]]:
    if isinstance(span, str) and "-" in span:
        try:
            lo, hi = (int(x) for x in span.split("-", 1))
            return lo, hi
        except ValueError:
            return None
    if isinstance(span, (list, tuple)) and len(span) == 2:
        return int(span[0]), int(span[1])
    return None


def parse_entries(entries) -> dict[int, dict]:
    """{source_line: {hits, br_cov, br_tot}} from predicted Cobertura entries."""
    out = {}
    for e in entries or []:
        m = ENTRY.match(str(e))
        if not m:
            continue
        line = int(m.group(1))
        rec = {"hits": int(m.group(2)), "br_cov": None, "br_tot": None}
        if m.group(3) is not None:
            rec["br_cov"], rec["br_tot"] = int(m.group(3)), int(m.group(4))
        out[line] = rec
    return out


# "covered" (default): '[covered] br=C/T', unmarked otherwise -- the format since 2026-09-15.
# "hits": the earlier format, '> h=N br=C/T' on executed lines and '.' on other body lines
# (blank when the method has no prediction). Kept to reproduce the hit=N FL arm exactly.
MARK_STYLE = "covered"


def annotate_method(sig: str, body: str, span, entries,
                    context: int = 3, max_lines: int = 150) -> str:
    """One method's source with coverage marks.

    `context` keeps N lines either side of a covered line; the rest is elided so
    a long method does not crowd out the other candidates.
    """
    sp = parse_span(span)
    if not body or not sp:
        return f"Method: {sig}\n  (source unavailable)"
    start, _ = sp
    cov = parse_entries(entries)
    src = body.splitlines()

    keep = set()
    if cov:
        for i in range(len(src)):
            ln = start + i
            if any(abs(ln - c) <= context for c in cov):
                keep.add(i)
    else:
        keep = set(range(min(len(src), max_lines)))

    out = [f"Method: {sig}"]
    if not cov:
        out.append("  (no line-level coverage predicted for this method)")
    shown = 0
    prev_kept = True
    for i, text in enumerate(src):
        ln = start + i
        if i not in keep:
            if prev_kept:
                out.append("        ...")
            prev_kept = False
            continue
        prev_kept = True
        if shown >= max_lines:
            out.append(f"        ... ({len(src) - i} more lines not shown)")
            break
        shown += 1
        c = cov.get(ln)
        if MARK_STYLE == "hits":
            if c:
                mark = ">"
                note = f"h={c['hits']}"
                if c["br_tot"]:
                    note += f" br={c['br_cov']}/{c['br_tot']}"
            elif cov:
                mark, note = ".", ""
            else:
                mark, note = " ", ""
            out.append(f"  {ln:5d} {text.rstrip()} {mark} {note:12}")
            continue
        note = ""
        if c:
            note = "[covered]"
            if c["br_tot"]:
                note += f" br={c['br_cov']}/{c['br_tot']}"
        out.append(f"  {ln:5d} {text.rstrip()} {note}".rstrip())
    return "\n".join(out)


def render_annotated(pred_coverage: dict, cg_methods: dict,
                     max_methods: int = 12, max_total_lines: int = 400,
                     context: int = 3, max_lines: int = 150) -> str:
    """All candidate methods for one bug, annotated, under a global line budget."""
    if not pred_coverage:
        return "  (no coverage predicted for this test)"
    blocks, used, skipped = [], 0, 0
    for sig in sorted(pred_coverage):
        if len(blocks) >= max_methods or used >= max_total_lines:
            skipped += 1
            continue
        m = cg_methods.get(sig)
        if not m:
            # signature not in the callgraph: still name it, with its numbers
            ents = pred_coverage[sig]
            blocks.append(f"Method: {sig}\n  (body unavailable; predicted lines: "
                          f"{', '.join(str(k) for k in sorted(parse_entries(ents)))})")
            used += 2
            continue
        blk = annotate_method(sig, m.get("body", ""), m.get("lines"),
                              pred_coverage[sig], context=context,
                              max_lines=max_lines)
        blocks.append(blk)
        used += blk.count("\n") + 1
    txt = "\n\n".join(blocks)
    if skipped:
        txt += (f"\n\n  ... {skipped} further covered method(s) omitted for space; "
                f"fetch them with get_method_definition if needed.")
    return txt


_CG_CACHE: dict = {}


def render_method_list(rows) -> str:
    """Names of the methods Stage 1 predicted EXECUTED or went and FETCHED.

    Takes candidate rows from coverage_features.py, not the raw coverage dict.
    Keying off the coverage dict alone silently dropped every method Stage 1
    opened and then predicted nothing for -- 197 rows here, and 21.3% of them
    contain the faulty method, nearly as target-dense as the covered rows. A
    method worth opening but not worth marking is a real signal, and the
    coverage dict has no way to express it.

    Stack-frame-only candidates are deliberately NOT included: the failing
    stack trace is already given verbatim in its own prompt section, so adding
    its frames here would feed the agent the same evidence twice.

    Signature order, never ranked, so the agent does not inherit an ordering from
    us. The source and the coverage marks are NOT here: they arrive through
    get_method_definition, so the agent has to navigate to them exactly as the
    features arm does, and the only difference between the two arms is what the
    tool hands back.
    """
    sigs = sorted({r["method"] for r in rows or []
                   if r.get("covered") == "1" or r.get("was_fetched") == "1"})
    if not sigs:
        return "  (none predicted for this test)"
    return "\n".join(f"  {sig}" for sig in sigs)


def overlay_coverage(marked: str, entries) -> str:
    """Append the Stage-1 coverage marks to CFG-marked tool output.

    `marked` is get_method_definition's return value -- 'Method: <sig>' followed
    by 'NNN: <source>  <-- [CONDITION]' rows. Each source row gains the coverage
    mark AFTER the CFG marker:

        215         if (format == null) {  <-- [CONDITION] > h=1 br=2/2

    Non-source rows (the header, inherited-signature NOTEs, error strings) pass
    through untouched. With no prediction for the method the marks are blank
    rather than '.', so "not predicted executed" never masquerades as "no
    prediction exists" -- the same missingness rule coverage_features.py uses.
    """
    cov = parse_entries(entries)
    out = []
    for line in (marked or "").splitlines():
        m = re.match(r"^(\s*)(\d+):(.*)$", line)
        if not m:
            out.append(line)
            continue
        c = cov.get(int(m.group(2)))
        if MARK_STYLE == "hits":
            if not cov:
                mark, note = " ", ""
            elif c:
                mark = ">"
                note = f"h={c['hits']}"
                if c["br_tot"]:
                    note += f" br={c['br_cov']}/{c['br_tot']}"
            else:
                mark, note = ".", ""
            out.append(f"{line.rstrip()} {mark} {note}".rstrip())
            continue
        note = ""
        if c:
            note = "[covered]"
            if c["br_tot"]:
                note += f" br={c['br_cov']}/{c['br_tot']}"
        out.append(f"{line.rstrip()} {note}".rstrip())
    return "\n".join(out)


def load_cg(project: str, version: str, mutation_id: str = "") -> dict:
    """Callgraph entries for one bug version, keyed by signature.

    With `mutation_id` the bodies come back MUTATED. The FL agent's own tool
    (get_method_definition) already applies the mutation, so leaving the
    annotated evidence pristine would show the agent one source and hand it a
    different one the moment it fetched anything — the annotated arm would then
    be measuring that inconsistency rather than the value of annotation.
    """
    if project not in _CG_CACHE:
        _CG_CACHE[project] = json.load(open(f"data/raw/{project}-all_methods_new.json"))
    out = {m["method"]: m for m in _CG_CACHE[project].get(version, [])}
    if not mutation_id:
        return out
    from mutant_labels import mutation_info
    muts = (mutation_info(project).get(mutation_id) or {}).get("mutations") or []
    if not muts:
        return out
    from mutation_resolver import apply_mutations
    mutated = {}
    for sig, m in out.items():
        span = m.get("lines")
        start = 1
        if isinstance(span, str) and "-" in span:
            try:
                start = int(span.split("-", 1)[0])
            except ValueError:
                start = 1
        body, n = apply_mutations(m.get("body", ""), sig, start, muts)
        mutated[sig] = {**m, "body": body} if n else m
    return mutated


if __name__ == "__main__":
    import sys
    proj = sys.argv[1] if len(sys.argv) > 1 else "Lang"
    ver = sys.argv[2] if len(sys.argv) > 2 else "Lang-43"
    key = f"{ver}b_unmutated_google-gemma-3-12b-it_run_20_method_coverage"
    preds = {}
    for rec in json.load(open(f"data/output/{proj}_Method_Coverage_google-gemma-3-12b-it.json")):
        if key in rec and isinstance(rec[key], dict):
            preds = rec[key]
            break
    print(render_annotated(preds, load_cg(proj, ver)))
