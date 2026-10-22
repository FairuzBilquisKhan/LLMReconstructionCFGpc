#!/usr/bin/env python3
"""mutation_funnel.py — navigation vs reasoning decomposition per mutant.

For every mutant the funnel asks three nested questions of a model's run:
  REACHED   did the trajectory ever fetch a method body containing the mutated
            line? (navigation — the hard ceiling on fault localization)
  COVERED   given reached, did the model emit a COVERAGE block for a method of
            the mutated class?
  MARKED    given covered, do its predicted lines include the mutation site?

Sites come from data/raw/<P>_mutation_info.json (target_file + line). REACHED is
read from the trajectory observations (fetched bodies carry line numbers);
COVERED/MARKED from the model's prediction dict in the Method_Coverage JSON.

Also prints SELECTIVITY on marked runs: |predicted lines| / |body lines shown| —
a model that marks nearly the whole method "hits" the site without
discriminating (the advisor's "maybe got there by chance").
"""
import collections, glob, gzip, json, re, sys

PAIRS = {"Chart": "run_2", "Cli": "run_2", "Csv": "run_2", "Lang": "run_5"}
SFT_KEY, SFT_MODEL = "run_1", "navbench-gemma3-12b-sft"
BASE_MODEL = "google-gemma-3-12b-it"
METH = re.compile(r"^\s*Method:\s*(\S.*?)\s*$", re.M)
NUMLINE = re.compile(r"^\s*(\d+):", re.M)


def sites(proj):
    out = {}
    for entry in json.load(open(f"data/raw/{proj}_mutation_info.json")):
        for m in entry.get("mutants", []):
            s = []
            for mu in m.get("mutations", []):
                cls = mu["target_file"].replace("/", ".").removesuffix(".java")
                s.append((cls, int(mu["line"])))
            out[m["mutant_id"]] = s
    return out


def preds(proj, model, run):
    key = f"{model}_{run}_method_coverage"
    out = {}
    for rec in json.load(open(f"data/output/{proj}_Method_Coverage_{model}.json")):
        p = rec.get(key)
        out[rec.get("mutant_id", "")] = p if isinstance(p, dict) else {}
    return out


def pred_lines(pred, cls):
    """{line} predicted for any method of the mutated class."""
    lines = set()
    for sig, entries in pred.items():
        if not sig.split(":")[0].strip().endswith(cls.split(".")[-1]):
            continue
        if cls.split(".")[-2] not in sig and cls not in sig:
            pass  # bare-class fallback is fine; suffix match above is the filter
        for e in entries or []:
            if isinstance(e, str):
                try:
                    lines.add(int(e.split("|")[0].strip()))
                except ValueError:
                    pass
    return lines


def main():
    print(f"{'project':8}{'model':5}{'n':>6}{'reached':>9}{'covered|r':>11}"
          f"{'marked|c':>10}{'end-to-end':>12}{'selectivity':>13}")
    print("-" * 76)
    agg = collections.defaultdict(collections.Counter)
    sel_agg = collections.defaultdict(list)
    for proj, brun in PAIRS.items():
        site = sites(proj)
        pr = {"sft": preds(proj, SFT_MODEL, SFT_KEY),
              "base": preds(proj, BASE_MODEL, brun)}
        runsel = {"sft": ("1", "navbench"), "base": (brun.split("_")[1], "google")}
        for model, (runno, tag) in runsel.items():
            c = collections.Counter(); sel = []
            for line in gzip.open(f"data/trajectories/{proj}.jsonl.gz", "rt"):
                t = json.loads(line)
                if tag not in (t["model"] or "") or str(t["run"]) != runno:
                    continue
                mid = t["instance_id"]
                if mid not in site or not site[mid]:
                    continue
                c["n"] += 1
                # fetched bodies containing a mutated line, per class
                reached = False; body_lines = {}
                for s in t["steps"]:
                    for o in s["observations"]:
                        m = METH.search(o["text"])
                        if not m:
                            continue
                        cls_sig = m.group(1).split(":")[0]
                        nums = {int(x) for x in NUMLINE.findall(o["text"])}
                        body_lines.setdefault(cls_sig, set()).update(nums)
                for cls, ln in site[mid]:
                    for cls_sig, nums in body_lines.items():
                        if cls_sig.endswith(cls.split(".")[-1]) and ln in nums:
                            reached = True
                if not reached:
                    continue
                c["reached"] += 1
                p = pr[model].get(mid, {})
                got = pl = None
                for cls, ln in site[mid]:
                    pl = pred_lines(p, cls)
                    if pl:
                        got = (cls, ln, pl)
                        break
                if not got:
                    continue
                c["covered"] += 1
                cls, ln, pl = got
                if any(ln2 in pred_lines(p, c2) for c2, ln2 in site[mid]):
                    c["marked"] += 1
                    shown = set()
                    for cls_sig, nums in body_lines.items():
                        if cls_sig.endswith(cls.split(".")[-1]):
                            shown |= nums
                    if shown:
                        sel.append(len(pl & shown) / len(shown))
            agg[model].update(c); sel_agg[model].extend(sel)
            if c["n"]:
                print(f"{proj:8}{model:5}{c['n']:>6}"
                      f"{c['reached']/c['n']:>8.1%}"
                      f"{(c['covered']/c['reached'] if c['reached'] else 0):>11.1%}"
                      f"{(c['marked']/c['covered'] if c['covered'] else 0):>10.1%}"
                      f"{c['marked']/c['n']:>12.1%}"
                      f"{(sum(sel)/len(sel) if sel else float('nan')):>13.2f}")
        print("-" * 76)
    for model in ("base", "sft"):
        c = agg[model]; sel = sel_agg[model]
        print(f"{'ALL':8}{model:5}{c['n']:>6}{c['reached']/c['n']:>8.1%}"
              f"{(c['covered']/c['reached'] if c['reached'] else 0):>11.1%}"
              f"{(c['marked']/c['covered'] if c['covered'] else 0):>10.1%}"
              f"{c['marked']/c['n']:>12.1%}"
              f"{(sum(sel)/len(sel) if sel else float('nan')):>13.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
