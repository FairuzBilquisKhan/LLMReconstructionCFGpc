import json
import pandas as pd
from pathlib import Path

# ---------- CONFIG ----------
INPUT_JSON = "data/raw/Lang_mutation_info.json"          # change this to your JSON file name
OUTPUT_EXCEL = "mutant_coverage.xlsx"

COLUMNS = [
    "mutant_id",
    "target_file",
    "line",
    "mutator",
    "offset",
    "before",
    "after",
    "gt_covered",
    "Qwen2.5-Coder-14B-Instruct_covered",
    "DeepSeek-Coder-V2-Lite-Instruct-FP8_covered",
    "gemma-3-12b-it_covered",
    "gpt-4o-mini_covered",
    "Ministral-3-14B-Instruct-2512_covered",
]

# ---------- LOAD JSON ----------
with open(INPUT_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

# If the JSON is a single dictionary, wrap it in a list
if isinstance(data, dict):
    data = [data]

rows = []

# ---------- FLATTEN JSON ----------
for project in data:
    mutants = project.get("mutants", [])

    for mutant in mutants:
        mutant_id = mutant.get("mutant_id", "")

        mutations = mutant.get("mutations", [])

        for mutation in mutations:
            row = {}

            # Add mutant_id from parent object
            row["mutant_id"] = mutant_id

            # Add all requested columns from mutation object
            for col in COLUMNS:
                if col == "mutant_id":
                    continue
                row[col] = mutation.get(col, "")

            rows.append(row)

# ---------- CREATE DATAFRAME ----------
df = pd.DataFrame(rows, columns=COLUMNS)

# ---------- SAVE TO EXCEL ----------
df.to_excel(OUTPUT_EXCEL, index=False)

print(f"Excel file created successfully: {OUTPUT_EXCEL}")
print(f"Total rows written: {len(df)}")