#!/usr/bin/env python3
"""fl_agent.py — Stage 2: a standalone agentic loop for fault localization.

Separate from the coverage agent on purpose. graph_nodes.py's prompt is frozen
and has twice proved brittle to edits (adding a task to it collapsed coverage
emission from 76% to 11%), so Stage 2 lives here with its own prompt, its own
loop, and no import of graph_nodes.

  Stage 1  coverage agent (already run)      -> predicted Cobertura coverage
  evidence one of three renderings of that prediction (--mode)
  Stage 2  THIS FILE                         -> ranked top-5 suspicious methods

Evidence modes -- identical loop, identical tool, only the evidence block differs,
so the three arms isolate what the FORM of the coverage evidence is worth:
  features    a numeric feature row per candidate method (coverage_features.py)
  annotated   the list of covered method NAMES, with every tool return carrying
              BOTH the CFG markers and the coverage marks:
                  215  if (format == null) {  <-- [CONDITION] > h=1 br=2/2
              Same loop and same tool as features, so the two arms differ only in
              what get_method_definition hands back.
  none        the covered methods' SOURCE, handed over up front, SINGLE TURN and
              NO TOOL. Not a no-evidence control -- the no-navigation condition:
              the model is given the bodies the other two arms have to navigate
              to, and is told only that these methods ran, not where that came
              from.

The loop is deliberately minimal: read evidence -> fetch a body -> revise ->
emit a RANKING block. Tool access is the same get_method_definition the coverage
agent uses (reused from callgraph_tools), so the two stages see identical code.

Control arm: --no-features runs the same agent with the same tool and stack trace
but an empty COVERAGE EVIDENCE section, which is what isolates the contribution
of Stage 1.

--mutated switches the instance unit from one-per-bug (56 Lang instances, too few
to separate any arm -- every pairwise p > 0.28) to one-per-mutant (~630). Three
things change with it and nothing else does:
  source     get_method_definition is passed the REAL mutant id instead of
             '<ver>_unmutated', so every body the agent fetches carries the
             injected mutation -- the agent sees exactly what Stage 1 saw.
  trace      the mutant's own failure trace where the oracle recorded one
             (~53%), the bug's unmutated trace otherwise. Which one was used is
             stored per run as trace_source and must be stratified on when
             scoring: a mutant can fail differently from its host bug.
  targets    two ground truths, scored separately by score_fl.py --mutated --
             the injected mutation and the original Defects4J bug. They coincide
             for ~36% of mutants, so they are not independent evidence.

    python fl_agent.py --project Lang --model google/gemma-3-12b-it \\
        --url http://localhost:8001/v1 --features data/output/analysis_sft/features_Lang_run20.csv
    python fl_agent.py ... --no-features        # control arm
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from llm_client import MLXClient
from score_suspects import stack_traces, is_testclass
from annotate_coverage import (render_annotated, load_cg, render_method_list,
                               overlay_coverage)

PROMPTS = {
    "features": Path(__file__).with_name("prompts") / "system_fault_localization.txt",
    # 'none' has its OWN prompt. It used to share the features template with the
    # evidence block replaced by '(not provided)', which left the model told that
    # a coverage profile existed, given 28 lines explaining how to read its
    # columns, and shown a worked example reasoning from them -- with nothing
    # there. 9.0% of those runs went on to quote feature values they were never
    # shown ("fetch_rank=1", "hits/max_hits = 3/3"). That is a confabulation
    # control, not a no-evidence control.
    "none": Path(__file__).with_name("prompts") / "system_fault_localization_none.txt",
    "annotated": Path(__file__).with_name("prompts")
                 / "system_fault_localization_annotated.txt",
    # covsrc: the ORIGINAL annotated arm -- coverage-overlaid SOURCE in the
    # prompt, plain CFG-marked tool returns -- but listing covered U fetched
    # rather than covered alone.
    "covsrc": Path(__file__).with_name("prompts")
              / "system_fault_localization_covsrc.txt",
    # gtsrc: the oracle arm -- identical to covsrc except the overlay is the REAL
    # recorded coverage, so it is the upper bound on what better Stage-1 output
    # could buy. Its prompt drops every "this is a prediction" hedge, because
    # here it isn't one.
    "gtsrc": Path(__file__).with_name("prompts")
             / "system_fault_localization_gtsrc.txt",
    # --single-turn variants: same evidence, ONE turn, no tool. Selected by
    # appending '1' to the mode, so the multi-turn prompts stay untouched.
    "covsrc1": Path(__file__).with_name("prompts")
               / "system_fault_localization_covsrc1.txt",
    "gtsrc1": Path(__file__).with_name("prompts")
              / "system_fault_localization_gtsrc1.txt",
}
TOOL_CALL = re.compile(r"get_method_definition\s*\(\s*([^)]*\))\s*\)?", re.I)
SUSPECT = re.compile(r"^\s*SUSPECT_(\d)\s*:\s*(.+?)\s*$", re.I | re.M)
CONF = re.compile(r"^\s*CONFIDENCE\s*:\s*(high|medium|low)\s*$", re.I | re.M)
DONE = re.compile(r"^\s*DONE\s*$", re.M)

FEATURE_COLS = ["n_exec_lines", "total_hits", "max_hits", "n_partial_branches",
                "n_zero_branches", "branch_cov_ratio", "branch_data_present",
                "fetch_rank", "frame_rank", "return_value"]
LABELS = {"n_exec_lines": "exec_lines", "total_hits": "hits", "max_hits": "max_hits",
          "n_partial_branches": "partial_branches", "n_zero_branches": "zero_branches",
          "branch_cov_ratio": "branch_ratio", "branch_data_present": "branch_data",
          "fetch_rank": "fetch_rank", "frame_rank": "frame_rank",
          "return_value": "return_value"}


def load_features(path: str) -> dict[str, list[dict]]:
    rows = collections.defaultdict(list)
    with open(path) as fh:
        for r in csv.DictReader(fh):
            rows[r["bug"]].append(r)
    return rows


def render_features(rows: list[dict]) -> str:
    """Unranked: emitted in signature order, never sorted by any heuristic, so the
    agent does the ranking rather than inheriting ours."""
    if not rows:
        return "  (none available)"
    out = []
    for r in sorted(rows, key=lambda r: r["method"]):
        cells = " ".join(f"{LABELS[c]}={r.get(c, '')}" for c in FEATURE_COLS)
        out.append(f"  {r['method']} | {cells}")
    return "\n".join(out)


def render_covered_bodies(rows: list[dict], cg_methods: dict,
                          max_methods: int = 12, max_total_lines: int = 400) -> str:
    """Source of the methods Stage 1 predicted the failing test EXECUTES.

    Signature order, never sorted by any heuristic, so the model does the ranking
    rather than inheriting ours -- same rule as render_features. No coverage
    marks and no provenance: the arm states which methods ran, nothing about
    where that came from or how confident it is.
    """
    covered = [r for r in rows if str(r.get("covered", "")) == "1"] or rows
    blocks, used, skipped = [], 0, 0
    for r in sorted(covered, key=lambda r: r["method"]):
        sig = r["method"]
        if len(blocks) >= max_methods or used >= max_total_lines:
            skipped += 1
            continue
        m = cg_methods.get(sig)
        if not m or not (m.get("body") or "").strip():
            blocks.append(f"Method: {sig}\n   (source unavailable)")
            used += 2
            continue
        span, start = m.get("lines"), 1
        if isinstance(span, str) and "-" in span:
            try:
                start = int(span.split("-", 1)[0])
            except ValueError:
                start = 1
        lines = (m["body"] or "").strip("\n").splitlines()
        body = "\n".join(f"  {start + i:5d}: {t.rstrip()}"
                          for i, t in enumerate(lines))
        blocks.append(f"Method: {sig}\n{body}")
        used += len(lines) + 1
    if not blocks:
        return "  (none)"
    txt = "\n\n".join(blocks)
    if skipped:
        txt += f"\n\n  ... {skipped} further method(s) omitted for space."
    return txt


def clean_sig(sig: str) -> str:
    """The prompt shows <fully.qualified.Class:method(...)> as a placeholder and
    models copy the angle brackets verbatim; strip them, touch nothing else."""
    t = (sig or "").strip()
    if t.startswith("<"):
        t = t[1:]
    if t.endswith(">"):
        t = t[:-1]
    # models also bracket just the class: '<org.a.b.C>:m(int)'. Only collapse
    # '>:' -> ':' ; a bare '>' elsewhere may belong to a generic or to <init>.
    t = t.replace(">:", ":")
    # Single-turn arms with no tool feedback drift into other signature spellings
    # -- regex-escaped dots, JVM descriptors, '#'/'::' separators. Normalise the
    # spelling only; a signature that was already well formed is untouched.
    t = t.replace("\\.", ".").replace("\\", "")
    t = t.replace("::", ":").replace("#", ":")
    if "/" in t.split("(")[0]:
        head, _, tail = t.partition("(")
        t = head.replace("/", ".") + ("(" + tail if tail else "")
    return t.strip()


def parse_ranking(text: str) -> dict | None:
    sus = []
    for m in SUSPECT.finditer(text or ""):
        sig, _, why = m.group(2).partition("|")
        sig = clean_sig(sig)
        if not sig or sig.upper() in ("NONE", "N/A", "-"):
            continue
        sus.append({"rank": int(m.group(1)), "method": sig, "why": why.strip() or None})
    if not sus:
        return None
    sus.sort(key=lambda x: x["rank"])
    c = CONF.search(text or "")
    return {"suspects": sus, "confidence": c.group(1).lower() if c else None}


def run_one(job) -> dict:
    bug, test_name, test_def, trace, evidence, args, tools, extra = job
    key = f"{args.mode}1" if getattr(args, "single_turn", False) else args.mode
    system = PROMPTS[key].read_text(encoding="utf-8")
    system = (system.replace("{{test_name}}", test_name)
                    .replace("{{test_definition}}", test_def)
                    .replace("{{stack_trace}}", trace)
                    .replace("{{coverage_features}}", evidence)
                    .replace("{{covered_methods}}", evidence)
                    .replace("{{covered_method_list}}", evidence))

    client = MLXClient()

    if args.mode == "none" or getattr(args, "single_turn", False):
        # Single-shot arm: the covered method bodies are already in the prompt,
        # so there is nothing to fetch and no loop. This is the no-navigation
        # condition -- it hands the model the bodies the agentic arms have to
        # navigate to, which is the direct test of whether localization is
        # bottlenecked on navigation rather than on reasoning.
        t0 = time.time()
        ask = ("You have the failing test, the stack trace and the source of every "
               "method it executes. Reply with the RANKING block (five SUSPECT "
               "lines, then CONFIDENCE, then DONE) and nothing else — do not "
               "restate the test, the trace or the method bodies.")
        resp, usage = client.call(
            [{"role": "system", "content": system},
             {"role": "user", "content": ask}])
        meta = getattr(client, "last_meta", {}) or {}
        step = {"step": 1, "response": resp, "usage": usage,
                "latency_s": round(time.time() - t0, 3),
                "finish_reason": meta.get("finish_reason"),
                "actions": [], "observations": []}
        if resp.startswith("Error:"):
            step["error"] = resp
        return {"bug": bug, "test": test_name, "arm": args.mode, "model": args.model,
                "iterations": 1, "steps": [step], "ranking": parse_ranking(resp),
                "evidence_chars": len(evidence), **extra}

    history: list[dict] = []          # [(request, result), ...] rendered each turn
    steps = []
    ranking = None
    for it in range(args.max_iterations):
        hist_txt = "METHODS RETRIEVED SO FAR:\n" + (
            "\n".join(f"\n[{i}] get_method_definition({q})\n{'-'*40}\n{r}"
                      for i, (q, r) in enumerate(history, 1))
            if history else " None — this is your first iteration.")
        last = (it == args.max_iterations - 1)
        ask = ("This is your FINAL turn. Emit the RANKING block followed by DONE now, "
               "using the evidence you already have. Do not call the tool."
               if last else
               "Fetch a candidate body with get_method_definition(...), or emit the "
               "RANKING block followed by DONE if further fetching will not change "
               "your ranking.")
        user = f"ITERATION {it+1}\n\n{hist_txt}\n\n{ask}"
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
        t0 = time.time()
        resp, usage = client.call(msgs)
        meta = getattr(client, "last_meta", {}) or {}
        step = {"step": it + 1, "response": resp, "usage": usage,
                "latency_s": round(time.time() - t0, 3),
                "finish_reason": meta.get("finish_reason"),
                "actions": [], "observations": []}
        if resp.startswith("Error:"):
            step["error"] = resp
            steps.append(step)
            break

        ranking = parse_ranking(resp)
        if ranking and DONE.search(resp):
            steps.append(step)
            break

        m = TOOL_CALL.search(resp)
        if m:
            sig = clean_sig(m.group(1))
            if any(q == sig for q, _ in history):
                # Do NOT silently drop it: an unchanged prompt makes a
                # near-deterministic policy re-emit the same call forever.
                result = (f"ALREADY RETRIEVED: '{sig}' is already in your history "
                          f"above. Do not request it again. Fetch a DIFFERENT "
                          f"candidate, or emit the RANKING block now.")
            else:
                result = tools(sig)
            step["actions"].append({"type": "get_method_definition",
                                    "args": {"method_name": sig}})
            step["observations"].append({"text": result})
            history.append((sig, result))
        elif ranking:
            steps.append(step)
            break
        steps.append(step)

    return {"bug": bug, "test": test_name, "arm": args.mode, "model": args.model,
            "iterations": len(steps), "steps": steps, "ranking": ranking,
            "evidence_chars": len(evidence), **extra}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="Lang")
    ap.add_argument("--model", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--features", default="",
                    help="Stage-1 feature table; defaults to the unmutated or "
                         "mutated table for --project/--coverage-run")
    ap.add_argument("--mutated", action="store_true",
                    help="one instance per mutant instead of per bug; fetches "
                         "bodies with the mutation applied")
    ap.add_argument("--mode",
                    choices=["features", "annotated", "none", "covsrc",
                             "gtsrc"],
                    default=None,
                    help="how the Stage-1 prediction is shown to the agent "
                         "(default: features)")
    ap.add_argument("--no-features", action="store_true",
                    help="deprecated alias for --mode none")
    ap.add_argument("--max-methods", type=int, default=12)
    ap.add_argument("--max-total-lines", type=int, default=400)
    ap.add_argument("--single-turn", action="store_true",
                    help="covsrc/gtsrc only: ONE turn, no tool, and the coverage "
                         "evidence is sent COMPLETE -- every method, every line, "
                         "nothing elided (there is no second chance to fetch)")
    ap.add_argument("--coverage-run", default="20",
                    help="Stage-1 run number whose coverage is annotated")
    ap.add_argument("--mark-style", choices=["covered", "hits"], default="covered",
                    help="coverage marks in covsrc evidence: '[covered]' (default) or the earlier "
                         "'> h=N' / '.' format, which also selects the matching prompt "
                         "(system_fault_localization_covsrc_hits.txt)")
    ap.add_argument("--coverage-model", default="",
                    help="Stage-1 coverage file slug (data/output/<P>_Method_Coverage_<slug>.json); "
                         "defaults to --model with '/' -> '-'. Set it when Stage 1 and Stage 2 "
                         "differ, e.g. mini-swe-google-gemma-3-12b-it-cfg")
    ap.add_argument("--max-iterations", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    if args.no_features:
        if args.mode not in (None, "none"):
            ap.error(f"--no-features is an alias for --mode none, but --mode "
                     f"{args.mode} was also given; pass only one")
        args.mode = "none"
    if args.mode is None:
        args.mode = "features"
    tag = "fl_mut" if args.mutated else "fl"
    if args.mark_style == "hits":
        if args.mode != "covsrc" or args.single_turn:
            ap.error("--mark-style hits is only defined for multi-turn --mode covsrc")
        import annotate_coverage
        annotate_coverage.MARK_STYLE = "hits"
        PROMPTS["covsrc"] = PROMPTS["covsrc"].with_name("system_fault_localization_covsrc_hits.txt")
    args.coverage_model = args.coverage_model or args.model.replace("/", "-")
    args.features = args.features or (
        f"data/output/analysis_sft/features_{args.project}_mut_run{args.coverage_run}.csv"
        if args.mutated else
        f"data/output/analysis_sft/features_{args.project}_run{args.coverage_run}.csv")
    args.out_dir = args.out_dir or (
        f"data/{tag}/{{arm}}1" if args.single_turn else f"data/{tag}/{{arm}}")

    os.environ.update(LLM_BASE_URL=args.url, LLM_MODEL=args.model,
                      OPENAI_API_KEY="not set")

    import callgraph_tools
    cg = callgraph_tools.load_callgraph(f"data/raw/{args.project}-all_methods.json")

    def make_tools(mutation_id, test_name, test_def, coverage=None):
        """Same tool the coverage agent uses, so both stages see identical code.

        mutation_id is '<ver>_unmutated' for the unmutated arm (no mutation is
        found under that id, so the pristine body comes back) and the RAW
        pipe-form mutant id for --mutated -- callgraph_tools keys
        <Proj>_mutation_info.json on the pipe form, so normalising it here would
        silently hand the agent unmutated source."""
        def fetch(sig):
            try:
                out = callgraph_tools.get_method_definition(
                    cg, sig, mutation_id,
                    test_definition=test_def, test_name=test_name)
            except Exception as e:                           # noqa: BLE001
                return f"Error: {e}"
            if coverage is None or not out.startswith(("Method:", "NOTE:")):
                return out
            # Key the overlay off the RESOLVED signature in the tool's own header,
            # not the one the model asked for: get_method_definition silently
            # redirects inherited and overloaded requests, and keying off the
            # request would then overlay one method's coverage onto another's body.
            m = re.search(r"^\s*Method:\s*(\S.*?)\s*$", out, re.M)
            return overlay_coverage(out, coverage.get(m.group(1).strip()) if m else None)
        return fetch

    # All three arms read the feature table now: features renders the rows, none
    # reads `covered` to decide whose SOURCE to hand over, annotated reads
    # `covered`/`was_fetched` to decide which NAMES to list. Sharing one source
    # is also what puts every arm on an identical instance list.
    feats = {}
    if args.mode in ("features", "none", "annotated", "covsrc", "gtsrc"):
        if not Path(args.features).exists():
            ap.error(f"--mode {args.mode} needs a feature table; {args.features} "
                     f"does not exist (build it with coverage_features.py, or "
                     f"pass --features)")
        feats = load_features(args.features)
    traces = stack_traces(args.project)
    tests = {}
    for e in json.load(open(f"data/raw/{args.project}_test_def.json")):
        td = e.get("test_definitions") or ""
        if isinstance(td, list):
            td = td[0] if td else ""
        tests[str(e["bug_number"])] = ((e.get("failed_tests") or [""])[0] or "", str(td))

    mut_tests, mut_tr, version_of, bug_of, safe_name = {}, {}, None, None, None
    if args.mutated:
        from mutant_labels import (mutant_tests, mutant_traces, version_of,
                                   bug_of, safe_name)
        mut_tests = mutant_tests(args.project)
        mut_tr = mutant_traces(args.project)
    else:
        version_of = lambda v: v                              # noqa: E731
        bug_of = lambda v: v.partition("-")[2]                # noqa: E731
        safe_name = lambda v: v                               # noqa: E731

    arm = args.mode
    out = Path(args.out_dir.format(arm=arm))
    out.mkdir(parents=True, exist_ok=True)

    # annotated mode needs the raw Stage-1 coverage (not the feature rows) plus
    # the callgraph bodies to overlay it on. none no longer needs it: since it
    # renders the covered methods' source it reads the feature rows like the
    # features arm, which is also what keeps the two on an identical instance
    # list.
    # still loaded for annotated: the per-line coverage overlay on tool returns.
    gtcov = {}
    if args.mode == "gtsrc":
        from coverage_features import load_gt_coverage
        gtcov = load_gt_coverage(args.project, args.coverage_model, args.mutated)
        print(f"  gtsrc mode: ground-truth coverage for {len(gtcov)} instances")

    preds = {}
    if args.mode in ("annotated", "covsrc"):
        from coverage_features import load_predictions, load_mutant_predictions
        loader = load_mutant_predictions if args.mutated else load_predictions
        preds = loader(args.project, args.coverage_model, args.coverage_run)
        if not preds:
            ap.error(f"no Stage-1 run-{args.coverage_run} predictions for "
                     f"{args.project}/{args.coverage_model} "
                     f"({'mutated' if args.mutated else 'unmutated'} records) -- "
                     f"nothing to define the instance list")
        print(f"  annotated mode: {len(preds)} coverage predictions loaded")

    instances = sorted(feats)

    jobs = []
    for ver in instances:
        bug = bug_of(ver)
        # The mutation-info file carries the test alongside the mutant; fall back
        # to the project test_def only when it does not.
        name, td = mut_tests.get(ver) or tests.get(bug, ("", ""))
        if not td.strip():
            continue
        if (out / f"{safe_name(ver)}.json").exists():
            continue
        own = mut_tr.get(ver, "")
        trace = own or traces.get(bug, "")
        if args.mode == "none":
            evidence = render_covered_bodies(
                feats[ver],
                load_cg(args.project, version_of(ver), ver if args.mutated else ""),
                max_methods=args.max_methods,
                max_total_lines=args.max_total_lines)
        elif args.mode == "annotated":
            evidence = render_method_list(feats[ver])
        elif args.mode == "gtsrc":
            # Every GT-covered method, test classes dropped. No `fetched` notion
            # here: the oracle has no navigation history, only what really ran.
            shown = {sig: ents for sig, ents in (gtcov.get(ver) or {}).items()
                     if not is_testclass(sig)}
            evidence = render_annotated(
                shown, load_cg(args.project, version_of(ver),
                               ver if args.mutated else ""),
                max_methods=args.max_methods,
                max_total_lines=args.max_total_lines,
                **({"context": 10**9, "max_lines": 10**9} if args.single_turn else {}))
        elif args.mode == "covsrc":
            # covered U fetched. A fetched-but-uncovered method maps to None, so
            # annotate_method renders its whole body with blank marks and says
            # so, rather than being dropped for having no coverage entries.
            cov = preds.get(ver, {})
            shown = {r["method"]: cov.get(r["method"])
                     for r in feats[ver]
                     if r["covered"] == "1" or r["was_fetched"] == "1"}
            evidence = render_annotated(
                shown, load_cg(args.project, version_of(ver),
                               ver if args.mutated else ""),
                max_methods=args.max_methods,
                max_total_lines=args.max_total_lines,
                **({"context": 10**9, "max_lines": 10**9} if args.single_turn else {}))
        else:
            evidence = render_features(feats[ver])
        # mutation_id: the raw mutant id under --mutated, the unmutated sentinel
        # otherwise. This is the only thing that decides whether the bodies the
        # agent fetches carry the injected mutation.
        mid = ver if args.mutated else f"{ver}_unmutated"
        extra = {"version": version_of(ver), "mutant_id": ver if args.mutated else "",
                 "trace_source": ("mutant" if own else "bug") if args.mutated else "bug",
                 "mutated": int(args.mutated)}
        jobs.append((ver, name, td, trace, evidence, args,
                     make_tools(mid, name, td,
                                preds.get(ver, {}) if args.mode == "annotated" else None),
                     extra))
    if args.limit:
        jobs = jobs[:args.limit]
    if args.mode == "none":
        args.max_iterations = 1
    if args.single_turn:
        if args.mode not in ("covsrc", "gtsrc"):
            ap.error("--single-turn applies to --mode covsrc or gtsrc")
        args.max_iterations = 1
        # No tool means no second chance, so every budget comes off: all methods,
        # all lines, no elision. Measured worst case is ~16.7k chars (~4.2k
        # tokens) against a 24k window, so this cannot overflow for Lang.
        args.max_methods = args.max_total_lines = 10 ** 9
    unit = "mutants" if args.mutated else "bugs"
    own_n = sum(1 for j in jobs if j[7]["trace_source"] == "mutant")
    print(f"{args.project} FL / {arm}{' / mutated' if args.mutated else ''}: "
          f"{len(jobs)} {unit}, workers={args.workers}, "
          f"max_iter={args.max_iterations}")
    if args.mutated:
        print(f"  stack trace: {own_n} own / {len(jobs) - own_n} fell back to the "
              f"bug's unmutated trace")

    def work(j):
        r = run_one(j)
        (out / f"{safe_name(r['bug'])}.json").write_text(json.dumps(r, indent=1))
        return r

    done = ranked = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(work, jobs):
            done += 1
            ranked += bool(r["ranking"])
            if done % 10 == 0:
                print(f"  {done}/{len(jobs)}  ranked={ranked}", flush=True)
    print(f"{arm} complete: {done} runs, {ranked} produced a ranking -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
