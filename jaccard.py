"""
Per-method Jaccard similarity between the actual method coverage and each
LLM run's predicted coverage, stored in gpt_results.json.

Input format (per entry in the JSON list):
  {
    "mutant_id": "...",
    "method_coverage": {method: [entry, ...]},          # actual coverage
    "{model}_run_{i}_method_coverage": {method: [entry, ...]},
    ...
  }

For every "{model}_run_{i}_method_coverage" key we compute three Jaccard
scores and insert them right after that key:

  {model}_run_{i}_method_jaccard_similarity
      Jaccard over the set of method names only (presence/absence).

  {model}_run_{i}_method_line_jaccard_similarity
      Macro-averaged per-method Jaccard using line numbers as the entry
      signature. Methods on only one side score 0 (penalty for missing /
      hallucinated methods).

  {model}_run_{i}_method_line_branch_jaccard_similarity
      Same as above but using (line, branch) as the signature -- this is
      the original compute_jaccard.py logic.

The result is written back to gpt_results.json (atomic temp + rename).
"""

import csv
import json
import math
import os
import re
import tempfile
from pathlib import Path

INPUT_FILE = Path("data/output/Lang_Method_Coverage_google-gemma-3-12b-it.json").resolve()
CSV_OUTPUT_FILE = Path("data/output/gemma-3-12b-it.csv").resolve()

SIM_SUFFIXES = (
    "method_jaccard_similarity",
    "method_line_jaccard_similarity",
    "method_line_branch_jaccard_similarity",
)
SIM_KEY_RE = re.compile(
    r"^(?P<model>.+)_run_(?P<run>\d+)_(?P<suffix>"
    + "|".join(SIM_SUFFIXES)
    + r")$"
)

RUN_KEY_RE = re.compile(r"^(?P<model>.+)_run_(?P<run>\d+)_method_coverage$")
ACTUAL_KEY = "method_coverage"


def normalize_method(name):
    """Reduce a fully-qualified method signature to  ClassName.methodName.

    Strips the argument list and treats ':' and '.' as equivalent separators
    so the same method written in different styles by different models is
    recognized as the same key.
    """
    base = name.split("(", 1)[0]
    base = base.replace(":", ".")
    parts = base.split(".")
    if len(parts) >= 2:
        return parts[-2] + "." + parts[-1]
    return base


def line_signature(entry):
    """Return just the line number from a 'line|hits|branch|path' entry."""
    return entry.split("|", 1)[0].strip()


def line_branch_signature(entry):
    """Return 'line|branch' from a 'line|hits|branch|path' entry."""
    parts = entry.split("|")
    line = parts[0].strip() if parts else ""
    branch = parts[2].strip() if len(parts) >= 3 else ""
    return f"{line}|{branch}"


def coverage_to_method_sets(cov_dict, signature_fn):
    """Build {normalized_method: set(signatures)} using signature_fn per entry."""
    out = {}
    if not isinstance(cov_dict, dict):
        return out
    for method, entries in cov_dict.items():
        m = normalize_method(method)
        if not isinstance(entries, list):
            continue
        bucket = out.setdefault(m, set())
        for e in entries:
            if isinstance(e, str):
                bucket.add(signature_fn(e.strip()))
    return out


def coverage_to_method_names(cov_dict):
    """Return the set of normalized method names that appear in the dict."""
    if not isinstance(cov_dict, dict):
        return set()
    return {normalize_method(m) for m in cov_dict.keys()}


def jaccard(a, b):
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def method_name_jaccard(actual_names, model_names):
    """Jaccard over the method-name sets. NaN if neither side has any method."""
    if not actual_names and not model_names:
        return float("nan")
    return jaccard(actual_names, model_names)


def per_method_jaccard(actual_methods, model_methods):
    """Macro-average per-method Jaccard across the union of method names.

    Methods present on only one side score 0 (penalty for missing /
    hallucinated methods). Returns NaN if neither side has any method.
    """
    all_methods = set(actual_methods) | set(model_methods)
    if not all_methods:
        return float("nan")
    scores = [
        jaccard(actual_methods.get(m, set()), model_methods.get(m, set()))
        for m in all_methods
    ]
    return sum(scores) / len(scores)


def clean_for_json(x):
    """JSON has no NaN -- coerce non-finite floats to None."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def annotate_entry(entry):
    """Return a new dict with similarity fields inserted after each run key."""
    actual_cov = entry.get(ACTUAL_KEY, {})
    actual_names = coverage_to_method_names(actual_cov)
    actual_line = coverage_to_method_sets(actual_cov, line_signature)
    actual_line_branch = coverage_to_method_sets(actual_cov, line_branch_signature)

    new_entry = {}
    for key, value in entry.items():
        new_entry[key] = value
        m = RUN_KEY_RE.match(key)
        if not m:
            continue
        prefix = f"{m.group('model')}_run_{m.group('run')}"
        pred_names = coverage_to_method_names(value)
        pred_line = coverage_to_method_sets(value, line_signature)
        pred_line_branch = coverage_to_method_sets(value, line_branch_signature)

        new_entry[f"{prefix}_method_jaccard_similarity"] = clean_for_json(
            method_name_jaccard(actual_names, pred_names)
        )
        new_entry[f"{prefix}_method_line_jaccard_similarity"] = clean_for_json(
            per_method_jaccard(actual_line, pred_line)
        )
        new_entry[f"{prefix}_method_line_branch_jaccard_similarity"] = clean_for_json(
            per_method_jaccard(actual_line_branch, pred_line_branch)
        )
    return new_entry


def collect_similarity_columns(data):
    """Discover every (model, run) pair present across all entries.

    Returns an ordered list of column names: three per (model, run), sorted
    alphabetically by model and numerically by run, with the three suffixes
    grouped together in SIM_SUFFIXES order.
    """
    pairs = set()
    for entry in data:
        for key in entry.keys():
            m = SIM_KEY_RE.match(key)
            if m:
                pairs.add((m.group("model"), int(m.group("run"))))
    columns = []
    for model, run in sorted(pairs):
        for suffix in SIM_SUFFIXES:
            columns.append(f"{model}_run_{run}_{suffix}")
    return columns


def write_similarity_csv(path, data):
    """Write a flat CSV: mutant_id + one column per discovered similarity field."""
    sim_columns = collect_similarity_columns(data)
    header = ["mutant_id"] + sim_columns
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for entry in data:
            row = [entry.get("mutant_id", "")]
            for col in sim_columns:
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
    write_similarity_csv(CSV_OUTPUT_FILE, annotated)

    run_keys_per_entry = [
        sum(1 for k in e if RUN_KEY_RE.match(k)) for e in annotated
    ]
    total_runs = sum(run_keys_per_entry)
    print(
        f"Annotated {len(annotated)} entries / {total_runs} model-run coverages."
        f"  Wrote {INPUT_FILE}"
    )
    print(f"Wrote similarity CSV: {CSV_OUTPUT_FILE}")


if __name__ == "__main__":
    main()
