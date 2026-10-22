#!/usr/bin/env python3
"""coverage_features.py — Stage 1 output -> feature table for Stage 2 (fault localization).

Stage 1 (already run) is the coverage agent. This turns its output into one row
per (bug, candidate method), which the Stage-2 FL agent consumes as evidence.

Inputs, all existing -- nothing is re-run:
  coverage prediction  data/output/<P>_Method_Coverage_<model>.json, key
                       '<ver>b_unmutated_<model>_run_<N>_method_coverage'
  navigation evidence  data/trajectories/run20_unmut/<P>.jsonl.gz (fetch order,
                       failed fetches, RETURN values)
  stack trace          the unmutated oracle (frame membership + rank)
  structural           data/raw/<P>-all_methods.json (body span, branch count)
  label                faulty methods from faulty_lines.json diff hunk headers

Candidate set: predicted-covered U fetched U stack frames, test classes dropped.
Deliberately NOT expanded beyond that -- so Top-k is over a small set and the
ceiling is reported alongside every number.

Rows key on the FULL signature, not class+name: overloads have different spectra
and collapsing them would average away the signal. Scoring still matches on bare
names, so labels are assigned by bare-name membership.

MISSINGNESS IS EXPLICIT. Only ~46% of predicted entries carry the branch fields,
so every branch feature has a '*_present' companion; without it "no partial
branches" and "no branch data emitted" collapse to the same value and any
feature ablation would silently lie.

    python coverage_features.py --project Lang --run 20 \\
        --out data/output/analysis_sft/features_Lang_run20.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
import re
import sys

from score_suspects import (faulty_methods, stack_traces, project_frames, bare,
                            is_testclass)

ENTRY = re.compile(r"^\s*(\d+)\s*\|\s*(\d+)(?:\s*\|\s*\((\d+)\s*/\s*(\d+)\))?(.*)$")
RET = re.compile(r"^[ \t]*RETURN[ \t]*:[ \t]*(\S.*?)[ \t]*->[ \t]*(.*?)[ \t]*$", re.I | re.M)
METHOD_HDR = re.compile(r"^\s*Method:\s*(\S.*?)\s*$", re.M)
NULLISH = {"null", "0", "0.0", "false", "none", "empty", "\"\"", "nan", "-1"}


def spectrum(entries) -> dict:
    """Per-method features from the predicted Cobertura entries."""
    f = {"n_exec_lines": 0, "total_hits": 0, "max_hits": 0, "n_branch_lines": 0,
         "br_cov": 0, "br_tot": 0, "n_partial_branches": 0, "n_zero_branches": 0,
         "branch_data_present": 0}
    for e in entries or []:
        m = ENTRY.match(str(e))
        if not m:
            continue
        f["n_exec_lines"] += 1
        h = int(m.group(2))
        f["total_hits"] += h
        f["max_hits"] = max(f["max_hits"], h)
        if m.group(3) is not None:
            f["branch_data_present"] = 1
            cov, tot = int(m.group(3)), int(m.group(4))
            f["n_branch_lines"] += 1
            f["br_cov"] += cov
            f["br_tot"] += tot
            if 0 < cov < tot:
                f["n_partial_branches"] += 1
            elif cov == 0 and tot > 0:
                f["n_zero_branches"] += 1
    f["branch_cov_ratio"] = round(f["br_cov"] / f["br_tot"], 4) if f["br_tot"] else ""
    f["loop_involved"] = int(f["max_hits"] > 1)
    return f


def structural(cg_methods: dict, sig: str) -> dict:
    m = cg_methods.get(sig)
    size = ""
    if m:
        span = m.get("lines")
        if isinstance(span, str) and "-" in span:
            try:
                lo, hi = (int(x) for x in span.split("-", 1))
                size = hi - lo + 1
            except ValueError:
                pass
    return {"method_size": size,
            "is_constructor": int("<init>" in sig or "<clinit>" in sig),
            "in_callgraph": int(m is not None)}


def load_predictions(project: str, model: str, run: str) -> dict:
    """{'Lang-10': {sig: [entries]}} from the unmutated run key."""
    path = f"data/output/{project}_Method_Coverage_{model}.json"
    suffix = f"_unmutated_{model}_run_{run}_method_coverage"
    out = {}
    for rec in json.load(open(path)):
        for k, v in rec.items():
            if k.endswith(suffix) and isinstance(v, dict) and v:
                ver = k[: -len(suffix)].rstrip("b")      # 'Lang-10b' -> 'Lang-10'
                out[ver] = v
    return out


def load_mutant_predictions(project: str, model: str, run: str) -> dict:
    """{'Lang-10_104|121': {sig: [entries]}} from the MUTATED records.

    Mutated records are shaped differently from unmutated ones: the mutant id is
    its own 'mutant_id' field and the coverage key carries no version prefix, so
    the unmutated suffix match above finds none of them.
    """
    path = f"data/output/{project}_Method_Coverage_{model}.json"
    key = f"{model}_run_{run}_method_coverage"
    out = {}
    for rec in json.load(open(path)):
        mid = rec.get("mutant_id")
        v = rec.get(key)
        if mid and isinstance(v, dict) and v:
            out[mid] = v
    return out


def load_gt_coverage(project: str, model: str, mutated: bool) -> dict:
    """The REAL Cobertura coverage, from the canonical place the pipeline scores
    against -- not the oracle dumps.

      mutated    record['method_coverage'], keyed by mutant_id
      unmutated  record['<ver>b_unmutated_method_coverage'] (appended by
                 append_unmutated_gt.py from the *_filtered.json)

    Both are already in colon + Java-parameter form, so they join to the
    callgraph directly. NOTE the output-file GT is a strict SUBSET of the
    /mnt/data/mutated_codes4 dumps -- anonymous and inner classes are stripped
    from it. That is the GT every published recall number is computed against,
    so it is the one an oracle-evidence arm must use; using the richer dump
    would score the arm against a different ground truth than it was shown.
    """
    path = f"data/output/{project}_Method_Coverage_{model}.json"
    out = {}
    suffix = "_unmutated_method_coverage"
    for rec in json.load(open(path)):
        if mutated:
            mid, cov = rec.get("mutant_id"), rec.get("method_coverage")
            if mid and isinstance(cov, dict) and cov:
                out[mid] = cov
        else:
            for k, v in rec.items():
                if k.endswith(suffix) and isinstance(v, dict) and v:
                    out[k[: -len(suffix)].rstrip("b")] = v
    return out


def load_trajectories(pat: str, full_id: bool = False) -> dict:
    """{'Lang-10': {fetch_rank, failed, returns}} keyed by bug version."""
    out = {}
    for f in glob.glob(pat):
        for line in gzip.open(f, "rt"):
            t = json.loads(line)
            iid = str(t.get("instance_id", ""))
            ver = iid if full_id else iid.split("_")[0]
            rank, order, failed, returns = 0, {}, set(), {}
            for st in t.get("steps") or []:
                for act, ob in zip(st.get("actions") or [], st.get("observations") or []):
                    name = (act.get("args") or {}).get("method_name", "")
                    if ob.get("status") != "ok" and name:
                        failed.add(bare(name))
                for ob in st.get("observations") or []:
                    m = METHOD_HDR.search(ob.get("text", ""))
                    if m:
                        k = m.group(1).strip()
                        if k not in order:
                            rank += 1
                            order[k] = rank
                for sig, val in RET.findall(st.get("response") or ""):
                    returns[bare(sig)] = val.strip()
            out[ver] = {"order": order, "failed": failed, "returns": returns,
                        "steps": t["outcome"]["iterations"],
                        "covered": t["outcome"]["methods_covered"]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="Lang")
    ap.add_argument("--model", default="google-gemma-3-12b-it")
    ap.add_argument("--run", default="20")
    ap.add_argument("--traj", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--mutated", action="store_true",
                    help="one row per (mutant, candidate method) instead of per "
                         "(bug, candidate method); adds the label_mutated column")
    a = ap.parse_args()

    proj = a.project
    a.traj = a.traj or (f"data/trajectories/run{a.run}/{{p}}.jsonl.gz" if a.mutated
                        else f"data/trajectories/run{a.run}_unmut/{{p}}.jsonl.gz")
    a.out = a.out or ("data/output/analysis_sft/features_{p}_mut_run{r}.csv" if a.mutated
                      else "data/output/analysis_sft/features_{p}_run{r}.csv")

    gt = faulty_methods(proj)
    traces = stack_traces(proj)
    # Loaded once: the mutated mode iterates ~670 instances and re-reading this
    # ~100MB callgraph per instance made the table take longer to build than the
    # agent run it feeds.
    all_methods = json.load(open(f"data/raw/{proj}-all_methods.json"))
    by_version = {v: {m["method"]: m for m in entries or []}
                  for v, entries in all_methods.items()}
    cg = by_version.get(f"{proj}-1", {})

    if a.mutated:
        from mutant_labels import (mutated_methods, mutant_traces, bug_of,
                                   version_of)
        preds = load_mutant_predictions(proj, a.model, a.run)
        trajs = load_trajectories(a.traj.format(p=proj), full_id=True)
        mut_gt = mutated_methods(proj)
        mut_tr = mutant_traces(proj)
    else:
        preds = load_predictions(proj, a.model, a.run)
        trajs = load_trajectories(a.traj.format(p=proj))
        mut_gt, mut_tr = {}, {}
        bug_of = lambda v: v.partition("-")[2]          # noqa: E731
        version_of = lambda v: v                        # noqa: E731

    print(f"{proj} run{a.run}{' mutated' if a.mutated else ''}: {len(preds)} coverage "
          f"predictions, {len(trajs)} trajectories, {len(traces)} stack traces, "
          f"{len(gt)} bugs with ground truth")

    rows, stats = [], {"instances": 0, "positives": 0, "reachable_gt": 0,
                       "mut_labelled": 0, "reachable_mut": 0, "own_trace": 0}
    for ver in sorted(preds):
        bug = bug_of(ver)
        if bug not in gt:
            continue
        cov = preds[ver]
        tj = trajs.get(ver, {"order": {}, "failed": set(), "returns": {}})
        # The mutant's OWN failure trace where the oracle recorded one; the bug's
        # unmutated trace otherwise. A mutant can fail differently from the bug
        # it was injected into, so which one was used is recorded per row.
        own = mut_tr.get(ver, "") if a.mutated else ""
        stats["own_trace"] += bool(own)
        frames = project_frames(own or traces.get(bug, ""))
        frank = {k: i + 1 for i, k in enumerate(frames)}
        cgv = by_version.get(version_of(ver)) or cg

        # candidate set (NOT expanded): predicted-covered U fetched U stack frames
        cands = {}
        for sig in cov:
            cands[sig] = cov[sig]
        for sig in tj["order"]:
            cands.setdefault(sig, None)
        for k in frames:
            if not any(bare(s) == k for s in cands):
                cands[f"{k[0]}:{k[1]}"] = None          # frame-only, no signature
        cands = {s: v for s, v in cands.items() if not is_testclass(s)}
        if not cands:
            continue

        truth = gt[bug]["keys"]
        mrec = mut_gt.get(ver, {"keys": set(), "source": "none"})
        mtruth = mrec["keys"]
        stats["instances"] += 1
        stats["reachable_gt"] += int(any(bare(s) in truth for s in cands))
        if mtruth:
            stats["mut_labelled"] += 1
            stats["reachable_mut"] += int(any(bare(s) in mtruth for s in cands))
        for sig, ents in sorted(cands.items()):
            k = bare(sig)
            rv = tj["returns"].get(k, "")
            row = {
                "bug": ver, "method": sig,
                "covered": int(ents is not None),
                **spectrum(ents),
                "was_fetched": int(sig in tj["order"]),
                "fetch_rank": tj["order"].get(sig, ""),
                "fetch_failed": int(k in tj["failed"]),
                "in_stack_trace": int(k in frank),
                "frame_rank": frank.get(k, ""),
                "return_value": rv[:40],
                "return_nullish": int(rv.strip().lower() in NULLISH) if rv else "",
                "return_present": int(bool(rv)),
                **structural(cgv, sig),
                "n_candidates": len(cands),
                "label_faulty": int(k in truth),
            }
            if a.mutated:
                row.update(version=version_of(ver),
                           label_mutated=int(k in mtruth),
                           mut_label_source=mrec["source"],
                           trace_source="mutant" if own else "bug")
            row.pop("br_cov", None)
            row.pop("br_tot", None)
            rows.append(row)
            stats["positives"] += row["label_faulty"]

    out = a.out.format(p=proj, r=a.run)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n = stats["instances"]
    print(f"\nrows {len(rows)} | instances {n} | positives {stats['positives']}"
          f" | candidates/instance {len(rows)/n:.1f}")
    print(f"CEILING (bug target): the faulty method is in the candidate set for "
          f"{stats['reachable_gt']}/{n} instances ({stats['reachable_gt']/n:.0%}) "
          f"— Stage 2 cannot beat this")
    if a.mutated:
        ml, rm = stats["mut_labelled"], stats["reachable_mut"]
        print(f"CEILING (mutation target): {rm}/{ml} ({rm/ml:.0%}) — "
              f"{n - ml} mutants have NO resolvable method (inner-class sites the "
              f"callgraph does not carry) and are excluded from that denominator")
        print(f"stack trace: {stats['own_trace']}/{n} mutants used their OWN "
              f"failure trace, the rest fell back to the bug's unmutated trace")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
