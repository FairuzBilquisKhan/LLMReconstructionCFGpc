"""
Recall (capture-percentage) evaluation of each LLM run against the actual
method coverage.

Input format (per entry in the JSON list):
  {
    "mutant_id": "...",
    "method_coverage": {method: [entry, ...]},          # ground truth
    "{model}_run_{i}_method_coverage": {method: [entry, ...]},
    ...
  }

For every "{model}_run_{i}_method_coverage" key we compute three recall scores
and insert them right after that key. Recall is one-directional —
    recall = |GT ∩ LLM| / |GT|
i.e. "what fraction of the ground truth did the LLM capture". Hallucinated
extra methods/lines/branches do NOT lower the score (they are not in GT).
Values are fractions in [0, 1]; multiply by 100 for a percentage.

  {model}_run_{i}_method_recall
      Fraction of ground-truth method names the LLM captured. Matching is by
      BARE method name (just the identifier — no class, package, or parameter
      types), so overloads and same-named methods across classes collapse into
      one name. Initializers (<init> constructors and <clinit> static
      initializers) are excluded from the ground-truth method set.

  {model}_run_{i}_line_recall
      Macro-averaged per-method fraction of ground-truth line numbers captured,
      over the methods matched by name. (Computed only for matched methods so it
      measures line capture independently of method capture.)

  {model}_run_{i}_branch_recall
      Macro-averaged per-method fraction of ground-truth (line, condition_id)
      branch ids captured, over the matched methods. Condition ids come from the
      4th coverage field, e.g. '(0:1/2, 1:1/2)' -> ids 0 and 1.

The annotated JSON is written back in place (atomic temp + rename) and a flat
CSV (one row per mutant, one column per discovered recall field) is written.
"""

import csv
import json
import math
import os
import re
import tempfile
from pathlib import Path

'''inputs = ["data/output/Lang_Method_Coverage_neuralmagic-Meta-Llama-3.1-8B-Instruct-FP8.json", "data/output/Lang_Method_Coverage_google-gemma-3-12b-it.json", "data/output/Lang_Method_Coverage_gpt-4o-mini.json",
 "data/output/Lang_Method_Coverage_Qwen-Qwen2.5-Coder-14B-Instruct.json", "data/output/Lang_Method_Coverage_RedHatAI-DeepSeek-Coder-V2-Lite-Instruct-FP8.json"]'''
inputs = ["data/output/Lang_Method_Coverage_mistralai-Ministral-3-14B-Instruct-2512.json"]

for input_file in inputs:

    INPUT_FILE = Path(input_file).resolve()
    input_stem = input_file.split("_")[-1].split(".")[0]
    CSV_OUTPUT_FILE = Path(f"data/output/{input_stem}_recall.csv").resolve()

    RECALL_SUFFIXES = (
        "method_recall",
        "line_recall",
        "branch_recall",
    )
    RECALL_KEY_RE = re.compile(
        r"^(?P<model>.+)_run_(?P<run>\d+)_(?P<suffix>"
        + "|".join(RECALL_SUFFIXES)
        + r")$"
    )

    RUN_KEY_RE = re.compile(r"^(?P<model>.+)_run_(?P<run>\d+)_method_coverage$")
    ACTUAL_KEY = "method_coverage"

    # Bare method names that are auto-generated initializers, excluded from the
    # ground-truth method set.
    INITIALIZER_NAMES = {"<init>", "<clinit>"}


    # ----------------------------------------------------------------------------
    # Signature extraction
    # ----------------------------------------------------------------------------

    def bare_method_name(name):
        """Reduce a fully-qualified signature to just the method identifier.

        'org.apache.commons.lang3.StringUtils:replaceEach(java.lang.String,...)'
            -> 'replaceEach'
        '...FastDateFormat:<clinit>()' -> '<clinit>'
        """
        base = name.split("(", 1)[0]
        base = base.replace(":", ".")
        parts = [p for p in base.split(".") if p]
        return parts[-1] if parts else base


    def method_names_bare(cov_dict):
        """Set of bare method names in the dict, excluding <init>/<clinit>."""
        if not isinstance(cov_dict, dict):
            return set()
        names = set()
        for m in cov_dict:
            n = bare_method_name(m)
            if n not in INITIALIZER_NAMES:
                names.add(n)
        return names


    def line_set(entry):
        """{line} from a 'line|hits|...' entry."""
        return {entry.split("|", 1)[0].strip()}


    def branch_set(entry):
        """{(line, condition_id), ...} from the 4th field, e.g. '(0:1/2, 1:1/2)'."""
        parts = entry.split("|")
        line = parts[0].strip() if parts else ""
        out = set()
        if len(parts) >= 4:
            for cid in re.findall(r"(\d+)\s*:\s*\d+\s*/\s*\d+", parts[3]):
                out.add((line, cid))
        return out


    def coverage_by_bare_name(cov_dict, signature_fn):
        """Build {bare_method_name: set(signatures)}, merging methods that share a
        bare name. Initializers are excluded; signature_fn returns a set per entry."""
        out = {}
        if not isinstance(cov_dict, dict):
            return out
        for method, entries in cov_dict.items():
            name = bare_method_name(method)
            if name in INITIALIZER_NAMES or not isinstance(entries, list):
                continue
            bucket = out.setdefault(name, set())
            for e in entries:
                if isinstance(e, str):
                    bucket |= signature_fn(e.strip())
        return out


    # ----------------------------------------------------------------------------
    # Recall metrics
    # ----------------------------------------------------------------------------

    def recall(gt, captured):
        """|gt ∩ captured| / |gt|. NaN if gt is empty."""
        if not gt:
            return float("nan")
        return len(gt & captured) / len(gt)


    def matched_set_recall(matched_names, gt_by_name, llm_by_name):
        """Macro-average per-method recall over `matched_names` (methods present by
        name on both sides). Methods with no GT signatures are skipped. NaN if none
        qualify -- e.g. no matched method has any branch to capture."""
        scores = []
        for name in matched_names:
            gt_sigs = gt_by_name.get(name, set())
            if not gt_sigs:
                continue
            scores.append(recall(gt_sigs, llm_by_name.get(name, set())))
        if not scores:
            return float("nan")
        return sum(scores) / len(scores)


    def clean_for_json(x):
        """JSON has no NaN -- coerce non-finite floats to None."""
        if isinstance(x, float) and not math.isfinite(x):
            return None
        return x


    # ----------------------------------------------------------------------------
    # Annotation + output
    # ----------------------------------------------------------------------------

    def annotate_entry(entry):
        """Return a new dict with recall fields inserted after each run key."""
        actual_cov = entry.get(ACTUAL_KEY, {})
        actual_names = method_names_bare(actual_cov)
        actual_lines = coverage_by_bare_name(actual_cov, line_set)
        actual_branches = coverage_by_bare_name(actual_cov, branch_set)

        new_entry = {}
        for key, value in entry.items():
            new_entry[key] = value
            m = RUN_KEY_RE.match(key)
            if not m:
                continue
            prefix = f"{m.group('model')}_run_{m.group('run')}"

            pred_names = method_names_bare(value)
            pred_lines = coverage_by_bare_name(value, line_set)
            pred_branches = coverage_by_bare_name(value, branch_set)
            matched = actual_names & pred_names

            new_entry[f"{prefix}_method_recall"] = clean_for_json(
                recall(actual_names, pred_names)
            )
            new_entry[f"{prefix}_line_recall"] = clean_for_json(
                matched_set_recall(matched, actual_lines, pred_lines)
            )
            new_entry[f"{prefix}_branch_recall"] = clean_for_json(
                matched_set_recall(matched, actual_branches, pred_branches)
            )
        return new_entry


    def collect_recall_columns(data):
        """Discover every (model, run) pair present and return ordered column names:
        three per pair, sorted by model then run, in RECALL_SUFFIXES order."""
        pairs = set()
        for entry in data:
            for key in entry.keys():
                m = RECALL_KEY_RE.match(key)
                if m:
                    pairs.add((m.group("model"), int(m.group("run"))))
        columns = []
        for model, run in sorted(pairs):
            for suffix in RECALL_SUFFIXES:
                columns.append(f"{model}_run_{run}_{suffix}")
        return columns


    def write_recall_csv(path, data):
        """Write a flat CSV: mutant_id + one column per discovered recall field."""
        columns = collect_recall_columns(data)
        header = ["mutant_id"] + columns
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for entry in data:
                row = [entry.get("mutant_id", "")]
                for col in columns:
                    row.append(entry.get(col, ""))
                writer.writerow(row)


    def atomic_write_json(path, data):
        """Write JSON to a temp file in the same dir and rename over the target."""
        path = Path(path)
        fd, tmp_path = tempfile.mkstemp(
            prefix=path.stem + ".", suffix=".tmp", dir=str(path.parent)
        )
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp_path, path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise


    def main():
        with INPUT_FILE.open() as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON list at the top level of {INPUT_FILE}")

        annotated = [annotate_entry(e) for e in data]
        atomic_write_json(INPUT_FILE, annotated)
        write_recall_csv(CSV_OUTPUT_FILE, annotated)

        total_runs = sum(
            sum(1 for k in e if RUN_KEY_RE.match(k)) for e in annotated
        )
        print(
            f"Annotated {len(annotated)} entries / {total_runs} model-run coverages."
            f"  Wrote {INPUT_FILE}"
        )
        print(f"Wrote recall CSV: {CSV_OUTPUT_FILE}")


    if __name__ == "__main__":
        main()
