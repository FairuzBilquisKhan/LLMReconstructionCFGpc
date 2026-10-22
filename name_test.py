import csv
import json
import math
import os
import re
import tempfile
from pathlib import Path

inputs = ["data/output/Lang_Method_Coverage_google-gemma-3-12b-it.json", "data/output/Lang_Method_Coverage_gpt-4o-mini.json",
 "data/output/Lang_Method_Coverage_Qwen-Qwen2.5-Coder-14B-Instruct.json", "data/output/Lang_Method_Coverage_RedHatAI-DeepSeek-Coder-V2-Lite-Instruct-FP8.json"]

for input_file in inputs:

    INPUT_FILE = Path(input_file).resolve()
    input_stem = input_file.split("_")[-1].split(".")[0]

    print(f"Processing {input_stem}...")