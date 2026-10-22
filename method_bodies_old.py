import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


# ── Configuration ──────────────────────────────────────────────────────────────

DEFECTS4J = "defects4j"
JAVACG_JAR = "/Users/quibliss/research/defects4j_codes/defects4j_analysis_tools/java-callgraph/target/javacg-0.1-SNAPSHOT-static.jar"

for i in range(0, 2):
    if i == 0:
        BUGS = [("Csv", str(i)) for i in range(1, 17)]  # Process Csv-1 to Csv-16 for now; adjust as needed
    elif i == 1:
        BUGS = [("Gson", str(i)) for i in range(1, 18)]  # Process Gson-1 to Gson-1
    MAX_WORKERS = 9  # Number of bugs to process in parallel
    WORK_DIR = Path("/Users/quibliss/research/Callgraph_Dataset2")
    OUTPUT_DIR = WORK_DIR / "method_def"
    MUTATION_DIR = Path("/Users/quibliss/Desktop/desk/second/serverData/method_def")


    # ── Step 1: Generate callgraph ─────────────────────────────────────────────────

    def checkout_and_compile(project, bug_id, bug_dir):
        subprocess.run(
            [DEFECTS4J, "checkout", "-p", project, "-v", f"{bug_id}b", "-w", str(bug_dir)],
            check=True,
        )
        subprocess.run([DEFECTS4J, "compile"], check=True, cwd=bug_dir)


    def generate_callgraph(bug_dir):
        classes_dir = bug_dir / subprocess.run(
            [DEFECTS4J, "export", "-p", "dir.bin.classes"],
            capture_output=True, text=True, check=True, cwd=bug_dir,
        ).stdout.strip()

        jar = bug_dir / "classes.jar"
        subprocess.run(["jar", "cf", str(jar), "-C", str(classes_dir), "."], check=True)

        callgraph = bug_dir / "callgraph.txt"
        with callgraph.open("w") as f:
            subprocess.run(["java", "-jar", JAVACG_JAR, str(jar)], stdout=f, check=True, timeout=120)
        return callgraph


    def get_src_dir(bug_dir):
        rel = subprocess.run(
            [DEFECTS4J, "export", "-p", "dir.src.classes"],
            capture_output=True, text=True, check=True, cwd=bug_dir,
        ).stdout.strip()
        return bug_dir / rel


    # ── Step 2: Collect unique methods ─────────────────────────────────────────────

    def find_java_file(src_dir, class_name):
        path = src_dir / Path(*class_name.split(".")).with_suffix(".java")
        if path.exists():
            return path
        hits = list(src_dir.rglob(f"{class_name.split('.')[-1]}.java"))
        return hits[0] if hits else None


    def collect_unique_methods(callgraph_path, src_dir):
        """
        Return unique 'class:method(params)' keys for project methods.
        Collects both caller (M: prefix) and callee ((X) prefix) sides.
        The source-file check filters out external/JDK classes naturally.
        """
        seen, methods = set(), []
        with callgraph_path.open() as f:
            for raw in f:
                line = raw.strip()
                if not line.startswith("M:"):
                    continue
                parts = line.split()
                raw_keys = [parts[0][2:]]                       # caller: strip 'M:'
                if len(parts) > 1:
                    raw_keys.append(re.sub(r"^\([A-Z]\)", "", parts[1]))  # callee: strip '(X)'
                for raw_key in raw_keys:
                    if ":" not in raw_key:
                        continue
                    cls, rest = raw_key.split(":", 1)
                    cls = cls.split("$")[0]                     # strip inner-class suffix
                    key = f"{cls}:{rest}"
                    if key in seen:
                        continue
                    if find_java_file(src_dir, cls):
                        seen.add(key)
                        methods.append(key)
        return methods


    # ── Steps 3 & 4: Extract method body from source ───────────────────────────────

    PARAM_MODIFIERS = {"final", "volatile", "transient"}


    def normalize_params(raw):
        """Return a list of simple type names extracted from a comma-separated
        parameter blob. Handles:
        - parameter modifiers (final, volatile, transient)
        - parameter annotations (@NotNull, @Min(0), ...)
        - generics (List<String>, Map<K, V>, nested)
        - varargs (Foo... -> Foo[])
        - fully-qualified types (java.math.BigInteger -> BigInteger)
        - array suffixes preserved (Object[] stays Object[])
        """
        if not raw.strip():
            return []
        result = []
        for p in raw.split(","):
            p = p.strip()
            # Strip generics, iteratively to handle nested (Map<K, List<V>>)
            while "<" in p and ">" in p:
                new_p = re.sub(r"<[^<>]*>", "", p)
                if new_p == p:
                    break
                p = new_p
            # Strip parameter annotations (@NotNull, @Min(0), etc.)
            p = re.sub(r"@\w+(?:\([^)]*\))?\s*", "", p).strip()
            # Varargs -> array
            p = p.replace("...", "[]")
            # Tokenize and drop parameter modifiers
            tokens = [t for t in p.split() if t not in PARAM_MODIFIERS]
            if not tokens:
                continue
            type_token = tokens[0]
            # Strip FQN prefix but preserve array suffix
            if "[" in type_token:
                base, bracket, rest = type_token.partition("[")
                type_token = base.split(".")[-1] + bracket + rest
            else:
                type_token = type_token.split(".")[-1]
            result.append(type_token)
        return result

    def extract_body(content, match_start):
        brace = content.find("{", match_start)
        if brace == -1:
            return None, None
        depth, i = 1, brace + 1
        while i < len(content) and depth:
            if content[i] == "{":
                depth += 1
            elif content[i] == "}":
                depth -= 1
            i += 1
        if depth:
            return None, None
        start_line = content.count("\n", 0, match_start) + 1
        end_line = content.count("\n", 0, i) + 1
        return content[match_start:i], f"{start_line}-{end_line}"





    def find_method_body(src_dir, cls, method_name, callgraph_params):
        java_file = find_java_file(src_dir, cls)
        if not java_file:
            return None, None
        content = java_file.read_text(encoding="utf-8", errors="ignore")

        if method_name == "<clinit>":
            m = re.search(r"^[ \t]*static\s*\{", content, re.MULTILINE)
            return extract_body(content, m.start()) if m else (None, None)

        search_name = cls.split(".")[-1] if method_name == "<init>" else method_name
        cg_params = normalize_params(callgraph_params)

        pattern = re.compile(
            r"^[ \t]*(?:[\w @<>.,\[\]?]+\s+)?"
            + re.escape(search_name)
            + r"\s*\((?P<params>[^)]*)\)\s*(?:throws\s+[^{]+)?{",
            re.MULTILINE,
        )
        candidates = list(pattern.finditer(content))

        # Strict pass: exact type-name match
        for m in candidates:
            if normalize_params(m.group("params")) == cg_params:
                return extract_body(content, m.start())

        # Loose pass: same arity, but ONLY if unambiguous.
        # Returning the first arity-matched candidate (as the previous code did)
        # silently mis-assigned bodies across overloaded methods.
        arity_matches = [
            m for m in candidates
            if len(normalize_params(m.group("params"))) == len(cg_params)
        ]
        if len(arity_matches) == 1:
            return extract_body(content, arity_matches[0].start())

        # Ambiguous (multiple overloads share this arity) or no match — refuse
        # to guess. Downstream will treat this method as "body not available",
        # which is correct: we don't know which body belongs here.
        return None, None

    # ── Step 5: Enrich with mutations ──────────────────────────────────────────────

    def load_mutations(project, bug_id):
        """Return {method_sig: [mutation_strings]} for the given bug."""
        json_file = MUTATION_DIR / f"{project}_All_Bugs_Merged.json"
        if not json_file.exists():
            return {}
        data = json.loads(json_file.read_text())
        for bug in data.get("bugs", {}).values():
            meta = bug.get("metadata", {})
            if str(meta.get("project")) != project or str(meta.get("bug_id")) != str(bug_id):
                continue
            method_map = {}
            for mutant in bug.get("mutants", []):
                mid = mutant.get("mutant_id", "")
                for part in (mutant.get("mutation") or "").split("||"):
                    part = part.strip()
                    if "|==>" not in part:
                        continue
                    left, right = part.split("|==>", 1)
                    try:
                        sig, line, orig = left.strip().rsplit(":", 2)
                    except ValueError:
                        continue
                    sig = sig.replace("@", ":").strip()
                    method_map.setdefault(sig, []).append(
                        f"{mid}:{line.strip()}:{orig.strip()} |==> {right.strip()}"
                    )
            return method_map
        return {}


    def enrich_with_mutations(entries, mutations):
        count = 0
        for entry in entries:
            if entry["method"] in mutations:
                entry["mutation"] = mutations[entry["method"]]
                count += 1
        return count


    # ── Main pipeline ───────────────────────────────────────────────────────────────

    def process_bug(project, bug_id):
        bug_name = f"{project}-{bug_id}b"
        bug_dir = WORK_DIR / bug_name
        out_file = OUTPUT_DIR / f"{bug_name}_methods.json"

        try:
            if bug_dir.exists():
                shutil.rmtree(bug_dir)

            # Step 1
            print(f"  [{bug_name}] Checkout, compile, generate callgraph...")
            checkout_and_compile(project, bug_id, bug_dir)
            callgraph = generate_callgraph(bug_dir)
            src_dir = get_src_dir(bug_dir)

            # Step 2
            methods = collect_unique_methods(callgraph, src_dir)
            print(f"  [{bug_name}] {len(methods)} unique methods in callgraph")

            # Steps 3 & 4
            entries = []
            for key in methods:
                cls, rest = key.split(":", 1)
                m = re.match(r"(?P<method><(?:init|clinit)>|\w+)\((?P<params>[^)]*)\)", rest)
                if not m:
                    continue
                body, lines = find_method_body(src_dir, cls, m.group("method"), m.group("params"))
                if body:
                    entries.append({"method": key, "lines": lines or "", "body": body})

            print(f"  [{bug_name}] {len(entries)} method bodies extracted")
            out_file.write_text(json.dumps({bug_name: entries}, indent=2, ensure_ascii=False))

            # Step 5
            mutations = load_mutations(project, bug_id)
            enriched = enrich_with_mutations(entries, mutations)
            if enriched:
                out_file.write_text(json.dumps({bug_name: entries}, indent=2, ensure_ascii=False))
            print(f"  [{bug_name}] {enriched} methods enriched with mutations")

            return True

        except Exception as e:
            print(f"  [{bug_name}] FAILED: {e}")
            return False
        finally:
            if bug_dir.exists():
                shutil.rmtree(bug_dir)


    def main():
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        succeeded, failed = [], []

        print(f"Processing {len(BUGS)} bugs with {MAX_WORKERS} parallel workers...")
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(process_bug, project, bug_id): f"{project}-{bug_id}b"
                for project, bug_id in BUGS
            }
            for future in as_completed(futures):
                bug_name = futures[future]
                try:
                    ok = future.result()
                except Exception as e:
                    print(f"  [{bug_name}] CRASHED: {e}")
                    ok = False
                (succeeded if ok else failed).append(bug_name)

        print(f"\nSucceeded: {len(succeeded)}  Failed: {len(failed)}")
        if failed:
            print("Failed:", ", ".join(failed))


    if __name__ == "__main__":
        main()
