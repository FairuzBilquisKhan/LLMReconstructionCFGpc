#!/usr/bin/env python3
"""venn_suspects.py — how much of a Stage-2 ranking survives a re-run?

Elements are POOLED (instance, method) pairs: one element per suspect a pass
named, tagged with the instance it was named for. A circle is one pass's whole
top-k output. The intersection is therefore "suspects this arm names again when
you run it a second time", pooled over every instance.

Pooling flatters stability and the figure says so. For cov only at k=5 the
pooled overlap is 45%, but only 6% of INSTANCES have an identical top-5 set --
the union is carried by instances that partly agree. The per-instance Jaccard
is printed under each panel so the two are never read as the same claim.

Methods are compared on bare (class, name), so overload spellings that differ
only in parameter rendering are not counted as disagreements.

    python venn_suspects.py                 # passes figure  -> venn_suspects.png
    python venn_suspects.py --figure arms    # arms figure    -> venn_arms.png

--figure arms turns the same machinery on a different question: instead of one
arm re-run, three DIFFERENT single-turn arms on the same instances. All three see
one turn and no tool, so the only thing that varies is what the evidence block
contains -- plain bodies, predicted-coverage marks, or real-coverage marks.
"""
from __future__ import annotations

import argparse
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib_venn import venn2, venn3

from mutant_labels import mutated_methods
from score_fl import load_arm
from score_suspects import bare, faulty_methods

GT = faulty_methods("Lang")
MG = mutated_methods("Lang")


def topk(d: str, k: int, mut: bool) -> dict:
    rows = load_arm(d, GT, MG, "bug") if mut else load_arm(d, GT)
    return {r["bug"]: [bare(s["method"]) for s in r["suspects"][:k]] for r in rows}


def pooled(dirs, k, mut):
    """(sets of (instance, method) pairs, shared instance keys, per-instance Jaccard)"""
    ps = [topk(d, k, mut) for d in dirs]
    keys = sorted(set.intersection(*[set(p) for p in ps]))
    sets = [{(b, m) for b in keys for m in p[b]} for p in ps]
    jac = []
    for b in keys:
        ss = [set(p[b]) for p in ps]
        u = set.union(*ss)
        jac.append(len(set.intersection(*ss)) / len(u) if u else 1.0)
    return sets, keys, jac


def panel(ax, dirs, k, mut, title, labels):
    sets, keys, jac = pooled(dirs, k, mut)
    core = len(set.intersection(*sets))
    union = len(set.union(*sets))
    (venn3 if len(sets) == 3 else venn2)(sets, set_labels=labels, ax=ax)
    ax.set_title(f"{title}\nk={k}  ·  n={len(keys)} instances", fontsize=10, pad=14)
    ax.text(0.5, -0.05,
            f"core {core}/{union} = {core/union:.0%} of union   ·   "
            f"per-instance Jaccard {statistics.mean(jac):.2f}   ·   "
            f"identical sets {sum(1 for j in jac if j == 1)/len(jac):.0%}",
            transform=ax.transAxes, ha="center", va="top", fontsize=8, color="#444")


ARMS = {
    # label -> (unmutated dir, mutated dir)
    "unannotated\n(bodies only)": ("data/fl/none", "data/fl_mut/none"),
    "cov+fetched\n(predicted marks)": ("data/fl/covsrc1", "data/fl_mut/covsrc1"),
    "GT cov\n(real marks)": ("data/fl/gtsrc1", "data/fl_mut/gtsrc1"),
}


def figure_arms(out: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 11))
    labels = tuple(ARMS)
    for row, (lvl, idx, n) in enumerate((("unmutated", 0, 56), ("mutated", 1, 633))):
        for ax, k in zip(axes[row], (1, 3, 5)):
            dirs = [v[idx] for v in ARMS.values()]
            panel(ax, dirs, k, lvl == "mutated",
                  f"three single-turn arms ({lvl})", labels)
    fig.suptitle("Do different kinds of coverage evidence pick different methods?\n"
                 "top-k suspects, pooled (instance, method) pairs · single turn, no "
                 "tool · Lang · gemma-3-12b-it", fontsize=13)
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    fig.subplots_adjust(hspace=0.45)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", choices=["passes", "arms"], default="passes")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.figure == "arms":
        figure_arms(a.out or "data/output/venn_arms.png")
        return 0
    a.out = a.out or "data/output/venn_suspects.png"

    fig, axes = plt.subplots(2, 3, figsize=(16, 11))
    U3 = ["data/fl/gtsrc", "data/fl/gtsrc_r2", "data/fl/gtsrc_r3"]
    for ax, k in zip(axes[0], (1, 3, 5)):
        panel(ax, U3, k, False, "GT cov, multi-turn (unmutated, 3 passes)",
              ("pass 1", "pass 2", "pass 3"))
    for ax, (dirs, t) in zip(axes[1], (
            (["data/fl_mut/covsrc", "data/fl_mut/covsrc_r2"], "cov only, multi-turn"),
            (["data/fl_mut/gtsrc", "data/fl_mut/gtsrc_r2"], "GT cov, multi-turn"),
            (["data/fl_mut/gtsrc1", "data/fl_mut/gtsrc1_r2"], "GT cov, SINGLE turn"))):
        panel(ax, dirs, 5, True, f"{t} (mutated, 2 passes)", ("pass 1", "pass 2"))

    fig.suptitle("Do the same methods come back? Top-k suspect overlap across "
                 "identical re-runs\npooled (instance, method) pairs · Lang · "
                 "gemma-3-12b-it, temperature 0.2", fontsize=13)
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    fig.subplots_adjust(hspace=0.45)
    fig.savefig(a.out, dpi=150)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
