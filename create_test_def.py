#!/usr/bin/env python3
"""
Script to create a JSON dataset combining:
1. Project-bug names and mutant IDs from method_def folder
2. Failed test definitions from bug_dataset.csv
3. Test definitions fetched from the actual project test directories (optional)
"""

import json
import os
import csv
import subprocess
import re
import concurrent.futures
from pathlib import Path
from typing import Dict, List, Any, Tuple
import tempfile
import shutil

# Configuration
METHOD_DEF_FOLDER = '/mnt/data/mutated_codes/'
BUG_DATASET_CSV = "/mnt/data/CodeReasoning/CodeReasoning_modified/data/bug_dataset.csv"

FETCH_TEST_CODE = True  # Set to True if you want to checkout Defects4J and extract test code
USE_DEFECTS4J_CHECKOUT = True  # Use `defects4j checkout` for bug-specific test sources
DEFECTS4J_HOME = os.environ.get("DEFECTS4J_HOME", "")  # Optional path to your defects4j clone
CHECKOUT_BASE_DIR = os.environ.get("D4J_CHECKOUT_DIR", "")  # Optional persistent checkout directory
for j in range(1, 2):
    if j == 1:
        TARGET_BUGS = {f"Math-{i}" for i in range(1, 107)} # Only include Math bugs 1-106 as per the original dataset; adjust as needed
        OUTPUT_JSON = "data/raw/Math_test_def.json"
    else:
        TARGET_BUGS = {f"Gson-{i}" for i in range(1, 18)} # Only include Lang bugs 1-64 as per the original dataset; adjust as needed
        OUTPUT_JSON = "data/raw/Gson_test_def.json"
    # Defects4J projects mapping
    PROJECTS_INFO = {
        "Chart": {"repo": "jfree/jfreechart", "test_dir": "src/test/java"},
        "Cli": {"repo": "apache/commons-cli", "test_dir": "src/test"},
        "Closure": {"repo": "google/closure-compiler", "test_dir": "test"},
        "Csv": {"repo": "apache/commons-csv", "test_dir": "src/test"},
        "Gson": {"repo": "google/gson", "test_dir": "gson/src/test"},
        "JacksonDatabind": {"repo": "FasterXML/jackson-databind", "test_dir": "src/test"},
        "Jsoup": {"repo": "jhy/jsoup", "test_dir": "src/test"},
        "Lang": {"repo": "apache/commons-lang", "test_dir": "src/test"},
        "Math": {"repo": "apache/commons-math", "test_dir": "src/test/java"}
    }

    CHECKOUT_CACHE: Dict[Tuple[str, str], str] = {}
    CHECKOUT_CREATED: List[str] = []
    TEST_DIR_CACHE: Dict[str, str] = {}


    def defects4j_binary() -> str:
        """Return the path to the defects4j executable."""
        return (
            os.path.join(DEFECTS4J_HOME, "framework", "bin", "defects4j")
            if DEFECTS4J_HOME
            else "defects4j"
        )


    def get_test_dir(repo_dir: str, project_name: str) -> str:
        """
        Ask Defects4J for the actual test source dir of this checkout.

        The layout is not stable across bug versions (e.g. Math 85-106 use
        'src/test' while Math 1-84 use 'src/test/java'), so we query
        `defects4j export -p dir.src.tests` per checkout instead of relying on a
        single hardcoded path. Falls back to PROJECTS_INFO if the export fails.
        """
        if repo_dir in TEST_DIR_CACHE:
            return TEST_DIR_CACHE[repo_dir]

        test_dir = ""
        try:
            out = subprocess.run(
                [defects4j_binary(), "export", "-p", "dir.src.tests", "-w", repo_dir],
                check=True,
                capture_output=True,
                text=True,
            )
            test_dir = out.stdout.strip()
        except Exception as e:
            print(f"Error exporting dir.src.tests for {repo_dir}: {e}")

        if not test_dir:
            info = PROJECTS_INFO.get(project_name, {})
            test_dir = info.get("test_dir", "")

        TEST_DIR_CACHE[repo_dir] = test_dir
        return test_dir


    def load_bug_dataset() -> Dict[str, List[str]]:
        """Load the bug_dataset.csv and return a dict mapping bug_id to failed tests."""
        bug_to_tests = {}
        
        try:
            with open(BUG_DATASET_CSV, 'r') as f:
                reader = csv.reader(f)
                next(reader)  # Skip header
                for row in reader:
                    if len(row) >= 2:
                        bug_name = row[0].strip()
                        test_list = row[1].strip()
                        # Split multiple tests by semicolon (CSV uses ';' between tests)
                        tests = [t.strip() for t in test_list.split(";")]
                        bug_to_tests[bug_name] = tests
        except Exception as e:
            print(f"Error loading bug dataset: {e}")
        
        return bug_to_tests


    def load_mutant_ids_from_method_def() -> Dict[str, Dict[str, Any]]:
        """
        Load all JSON files from method_def folder and extract mutant IDs.
        Returns dict mapping project_name to project data with mutant_ids and bug details.
        """
        project_data = {}
        
        if not os.path.exists(METHOD_DEF_FOLDER):
            print(f"Method def folder not found: {METHOD_DEF_FOLDER}")
            return project_data
        
        for filename in os.listdir(METHOD_DEF_FOLDER):
            if filename.endswith("_All_Bugs_Merged_unique_cov.json"):
                filepath = os.path.join(METHOD_DEF_FOLDER, filename)
                # Extract project name (e.g., "Closure" from "Closure_All_Bugs_Merged.json")
                project_name = filename.replace("_All_Bugs_Merged_unique_cov.json", "")
                try:
                    with open(filepath, 'r') as f:
                        data = json.load(f)
                        
                        # Extract metadata and bugs
                        metadata = data.get("metadata", {})
                        bugs = data.get("bugs", {})
                        
                        # Build bug-to-mutants mapping
                        bug_mutants = {}
                        for bug_num, bug_data in bugs.items():
                            mutant_ids: List[str] = []
                            if isinstance(bug_data, dict):
                                mutants = bug_data.get("mutants", [])
                                if isinstance(mutants, list):
                                    for mutant in mutants:
                                        if isinstance(mutant, dict) and "mutant_id" in mutant:
                                            mutant_ids.append(mutant["mutant_id"])
                            bug_mutants[bug_num] = {
                                "mutant_ids": mutant_ids,
                                "data": bug_data
                            }
                        
                        project_data[project_name] = {
                            "metadata": metadata,
                            "bug_mutants": bug_mutants,
                            "raw_data": data
                        }
                        
                        total_mutants = metadata.get("total_mutants", 0)
                        total_bugs = metadata.get("total_bugs", 0)
                        print(f"Loaded {project_name}: {total_bugs} bugs, {total_mutants} total mutants")
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
        
        return project_data


    def get_test_definition(test_path: str, project_name: str, temp_dir: str) -> Dict[str, str]:
        """
        Clone the project and find the test definition from the source code.
        
        Args:
            test_path: Full test path (e.g., "org.jfree.chart.util.junit.ShapeListTests::testSerialization")
            project_name: Name of the project
            temp_dir: Temporary directory for cloning
        
        Returns:
            Dict with test definition code or placeholder if not found
        """
        # Parse test path
        parts = test_path.split("::")
        if len(parts) != 2:
            return {
                "test_path": test_path,
                "class": "",
                "method": "",
                "code": "",
                "status": "invalid_format"
            }
        
        class_path = parts[0].replace(".", "/")
        method_name = parts[1]
        class_name = parts[0].split(".")[-1]
        
        # Return basic structure even without fetching code
        return {
            "test_path": test_path,
            "class": parts[0],
            "method": method_name,
            "code": "",
            "status": "not_fetched"
        }


    def extract_method_source(file_content: str, method_name: str) -> str:
        """Extract a Java method body using simple brace matching."""
        # Match method declaration line (very small parser; works for most test methods)
        pattern = re.compile(r"^\s*(?:@\w+\s*)*(?:public|protected|private)?\s*(?:static\s*)?(?:final\s*)?\w+[\w<>\[\]]*\s+" + re.escape(method_name) + r"\s*\([^)]*\)\s*\{", re.MULTILINE)
        match = pattern.search(file_content)
        if not match:
            # Fallback: allow throws and more relaxed return types
            fallback_pattern = re.compile(
                r"^\s*(?:@\w+\s*)*(?:public|protected|private)?\s*(?:static\s*)?(?:final\s*)?[\w<>\[\].,\s]+\s+"
                + re.escape(method_name)
                + r"\s*\([^)]*\)\s*(?:throws[^\{]*)?\{",
                re.MULTILINE,
            )
            match = fallback_pattern.search(file_content)
            if not match:
                # Last-resort: locate method name and try to parse braces from there
                name_pattern = re.compile(r"\b" + re.escape(method_name) + r"\s*\(")
                name_match = name_pattern.search(file_content)
                if not name_match:
                    return ""
                match = name_match

        start_idx = match.start()
        brace_count = 0
        i = match.end() - 1
        while i < len(file_content):
            if file_content[i] == "{":
                brace_count += 1
            elif file_content[i] == "}":
                brace_count -= 1
                if brace_count == 0:
                    return file_content[start_idx:i + 1].strip()
            i += 1
        return ""


    def find_test_file(repo_dir: str, test_dir: str, class_path: str, class_name: str, package_name: str) -> str:
        """Find a test file by class path or filename as fallback."""
        primary_path = os.path.join(repo_dir, test_dir, class_path)
        if os.path.exists(primary_path):
            return primary_path

        test_root = os.path.join(repo_dir, test_dir)
        if not os.path.exists(test_root):
            return ""

        candidates: List[str] = []
        target_filename = f"{class_name}.java"
        for root, _, files in os.walk(test_root):
            if target_filename in files:
                candidates.append(os.path.join(root, target_filename))

        if not candidates:
            return ""

        # Prefer matching package declaration if available
        for candidate in candidates:
            try:
                with open(candidate, "r", encoding="utf-8", errors="ignore") as f:
                    head = f.read(2048)
                if package_name and f"package {package_name}" in head:
                    return candidate
            except Exception:
                continue

        return candidates[0]


    def ensure_repo_checked_out(project_name: str, base_dir: str) -> str:
        """Clone repo if needed and return local path."""
        info = PROJECTS_INFO.get(project_name)
        if not info:
            return ""

        repo_dir = os.path.join(base_dir, project_name)
        if os.path.exists(repo_dir):
            return repo_dir

        repo_url = f"https://github.com/{info['repo']}.git"
        try:
            subprocess.run(["git", "clone", "--depth", "1", repo_url, repo_dir], check=True)
            return repo_dir
        except Exception as e:
            print(f"Error cloning {project_name}: {e}")
            return ""


    def ensure_defects4j_checkout(project_name: str, bug_number: str, base_dir: str) -> str:
        """Checkout a Defects4J project bug version and return local path."""
        cache_key = (project_name, bug_number)
        if cache_key in CHECKOUT_CACHE:
            return CHECKOUT_CACHE[cache_key]

        checkout_root = CHECKOUT_BASE_DIR or base_dir
        checkout_dir = os.path.join(checkout_root, f"{project_name}-{bug_number}b")
        if os.path.exists(checkout_dir):
            CHECKOUT_CACHE[cache_key] = checkout_dir
            return checkout_dir

        defects4j_bin = defects4j_binary()

        try:
            subprocess.run(
                [
                    defects4j_bin,
                    "checkout",
                    "-p",
                    project_name,
                    "-v",
                    f"{bug_number}b",
                    "-w",
                    checkout_dir,
                ],
                check=True,
            )
            CHECKOUT_CACHE[cache_key] = checkout_dir
            CHECKOUT_CREATED.append(checkout_dir)
            return checkout_dir
        except Exception as e:
            print(f"Error running defects4j checkout for {project_name}-{bug_number}b: {e}")
            return ""


    def prefetch_defects4j_checkouts(bug_to_tests: Dict[str, List[str]], base_dir: str) -> None:
        """Prefetch Defects4J checkouts in parallel for all bugs with tests."""
        targets: List[Tuple[str, str]] = []
        for bug_id in bug_to_tests.keys():
            if bug_id not in TARGET_BUGS:
                continue
            parts = bug_id.split("-")
            if len(parts) >= 2:
                targets.append((parts[0], parts[1]))

        if not targets:
            return

        max_workers = min(8, max(1, len(targets)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(ensure_defects4j_checkout, project, bug, base_dir)
                for project, bug in targets
            ]
            for future in concurrent.futures.as_completed(futures):
                _ = future.result()


    def fetch_test_definition_from_repo(
        test_path: str,
        project_name: str,
        bug_number: str,
        temp_dir: str,
    ) -> Dict[str, str]:
        """
        Fetch test definition from GitHub repo (advanced feature).
        
        Args:
            test_path: Full test path
            project_name: Name of the project
            temp_dir: Temporary directory for cloning
        
        Returns:
            Dict with test definition code
        """
        if project_name not in PROJECTS_INFO:
            return get_test_definition(test_path, project_name, temp_dir)

        parts = test_path.split("::")
        if len(parts) != 2:
            return get_test_definition(test_path, project_name, temp_dir)

        if USE_DEFECTS4J_CHECKOUT:
            repo_dir = ensure_defects4j_checkout(project_name, bug_number, temp_dir)
        else:
            repo_dir = ensure_repo_checked_out(project_name, temp_dir)
        if not repo_dir:
            return {
                "test_path": test_path,
                "class": parts[0],
                "method": parts[1],
                "code": "",
                "status": "repo_checkout_failed"
            }

        class_path = parts[0].replace(".", "/") + ".java"
        class_name = parts[0].split(".")[-1]
        package_name = ".".join(parts[0].split(".")[:-1])
        if USE_DEFECTS4J_CHECKOUT:
            test_dir = get_test_dir(repo_dir, project_name)
        else:
            test_dir = PROJECTS_INFO[project_name]["test_dir"]
        test_file_path = find_test_file(repo_dir, test_dir, class_path, class_name, package_name)

        if not test_file_path:
            return {
                "test_path": test_path,
                "class": parts[0],
                "method": parts[1],
                "code": "",
                "status": "test_file_not_found"
            }

        try:
            with open(test_file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            method_src = extract_method_source(content, parts[1])
            return {
                "test_path": test_path,
                "class": parts[0],
                "method": parts[1],
                "code": method_src,
                "status": "ok" if method_src else "method_not_found"
            }
        except Exception as e:
            return {
                "test_path": test_path,
                "class": parts[0],
                "method": parts[1],
                "code": "",
                "status": f"read_error: {e}"
            }


    def create_dataset(project_data: Dict, bug_to_tests: Dict, temp_dir: str) -> List[Dict[str, Any]]:
        """
        Create the final dataset combining all information.
        """
        dataset = []
        
        for project_name, proj_info in project_data.items():
            bug_mutants = proj_info.get("bug_mutants", {})
            
            # Get list of bugs for this project from bug_to_tests
            project_bugs = {
                k: v
                for k, v in bug_to_tests.items()
                if k.startswith(project_name) and k in TARGET_BUGS
            }
            
            for bug_id, tests in project_bugs.items():
                # Extract bug number (e.g., "6" from "Chart-6")
                bug_parts = bug_id.split("-")
                if len(bug_parts) >= 2:
                    bug_num = bug_parts[1]
                    
                    # Get mutant IDs for this specific bug
                    bug_mutant_data = bug_mutants.get(bug_num, {})
                    mutant_ids = bug_mutant_data.get("mutant_ids", [])
                    
                    dataset_entry = {
                        "project_bug_name": bug_id,
                        "project_name": project_name,
                        "bug_number": bug_num,
                        "mutant_ids": mutant_ids,
                        "num_mutants": len(mutant_ids),
                        "failed_tests": tests,
                        "num_failed_tests": len(tests),
                        "test_definitions": []
                    }
                    
                    # Build test definitions
                    for test in tests:
                        if FETCH_TEST_CODE:
                            test_def = fetch_test_definition_from_repo(
                                test,
                                project_name,
                                bug_num,
                                temp_dir,
                            )
                        else:
                            test_def = get_test_definition(test, project_name, temp_dir)
                        dataset_entry["test_definitions"].append(test_def)
                    
                    dataset.append(dataset_entry)
        
        return dataset


    def main():
        """Main execution function."""
        print("=" * 80)
        print("Creating Defects4J Dataset")
        print("=" * 80)
        
        # Step 1: Load bug dataset
        print("\n[1] Loading bug dataset from CSV...")
        bug_to_tests = load_bug_dataset()
        print(f"✓ Loaded {len(bug_to_tests)} bugs")
        
        # Step 2: Load mutant IDs from method_def JSONs
        print("\n[2] Loading mutant IDs from method_def folder...")
        project_data = load_mutant_ids_from_method_def()
        print(f"✓ Loaded {len(project_data)} projects")
        
        # Step 3: Create combined dataset
        print("\n[3] Creating combined dataset...")
        temp_dir = tempfile.mkdtemp(prefix="defects4j_repos_") if FETCH_TEST_CODE else ""
        if FETCH_TEST_CODE and USE_DEFECTS4J_CHECKOUT:
            print("  Prefetching Defects4J checkouts in parallel...")
            prefetch_defects4j_checkouts(bug_to_tests, temp_dir)

        dataset = create_dataset(project_data, bug_to_tests, temp_dir)
        print(f"✓ Created dataset with {len(dataset)} entries")

        if FETCH_TEST_CODE and USE_DEFECTS4J_CHECKOUT and CHECKOUT_CREATED:
            for checkout_dir in CHECKOUT_CREATED:
                shutil.rmtree(checkout_dir, ignore_errors=True)

        if FETCH_TEST_CODE and temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)
        
        # Step 4: Save to JSON
        print("\n[4] Saving dataset to JSON...")
        try:
            with open(OUTPUT_JSON, 'w') as f:
                json.dump(dataset, f, indent=2)
            print(f"✓ Dataset saved to: {OUTPUT_JSON}")
            print(f"  File size: {os.path.getsize(OUTPUT_JSON) / 1024:.2f} KB")
            print(f"  Total entries: {len(dataset)}")
            
            # Print summary
            print("\n" + "=" * 80)
            print("Dataset Summary by Project:")
            print("=" * 80)
            project_summary = {}
            for entry in dataset:
                proj = entry["project_name"]
                if proj not in project_summary:
                    project_summary[proj] = {"bugs": 0, "mutants": 0, "tests": 0}
                project_summary[proj]["bugs"] += 1
                project_summary[proj]["mutants"] += entry["num_mutants"]
                project_summary[proj]["tests"] += entry["num_failed_tests"]
            
            print(f"{'Project':<20} {'Bugs':<10} {'Mutants':<12} {'Tests':<10}")
            print("-" * 52)
            for proj in sorted(project_summary.keys()):
                stats = project_summary[proj]
                print(f"{proj:<20} {stats['bugs']:<10} {stats['mutants']:<12} {stats['tests']:<10}")
            
            print("-" * 52)
            total_bugs = sum(p["bugs"] for p in project_summary.values())
            total_mutants = sum(p["mutants"] for p in project_summary.values())
            total_tests = sum(p["tests"] for p in project_summary.values())
            print(f"{'TOTAL':<20} {total_bugs:<10} {total_mutants:<12} {total_tests:<10}")
            
            print("\n" + "=" * 80)
            print("Dataset Structure:")
            print("=" * 80)
            print(f"Each entry contains:")
            print(f"  - project_bug_name: Bug identifier (e.g., 'Chart-6')")
            print(f"  - project_name: Project name")
            print(f"  - bug_number: Bug number within the project")
            print(f"  - mutant_ids: List of mutant IDs from method_def")
            print(f"  - num_mutants: Count of mutants")
            print(f"  - failed_tests: List of failing test paths")
            print(f"  - num_failed_tests: Count of failing tests")
            print(f"  - test_definitions: Parsed test information")
            
            if FETCH_TEST_CODE:
                print("\n⚠ Test code fetching is enabled (FETCH_TEST_CODE=True)")
                if USE_DEFECTS4J_CHECKOUT:
                    print("  Using Defects4J checkout per bug version")
                    if DEFECTS4J_HOME:
                        print(f"  DEFECTS4J_HOME: {DEFECTS4J_HOME}")
                    if CHECKOUT_BASE_DIR:
                        print(f"  D4J_CHECKOUT_DIR: {CHECKOUT_BASE_DIR}")
            else:
                print("\n✓ Test code fetching is disabled (FETCH_TEST_CODE=False)")
                print("  Set FETCH_TEST_CODE=True to checkout Defects4J and fetch actual test code")
                
        except Exception as e:
            print(f"✗ Error saving dataset: {e}")
            return False
        
        return True


    if __name__ == "__main__":
        main()
