import json
import os
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import re
from typing import Dict, List, Set, Tuple

# --- Configuration ---
REPO_ROOT = Path(__file__).resolve().parent
DEFECTS4J_EXECUTABLE = os.environ.get("DEFECTS4J_EXECUTABLE", "defects4j")
BUGS_TO_PROCESS = [
    ("Lang", "1"), ("Lang", "2"), ("Lang", "3"), ("Lang", "4"), ("Lang", "5"), ("Lang", "6"), ("Lang", "7"), 
    ("Lang", "8"), ("Lang", "9"), ("Lang", "10"), ("Lang", "11"), ("Lang", "12"), ("Lang", "13"), ("Lang", "14"), 
    ("Lang", "15"), ("Lang", "16"), ("Lang", "17"), ("Lang", "18"), ("Lang", "19"), ("Lang", "20"), ("Lang", "21"), 
    ("Lang", "22"), ("Lang", "23"), ("Lang", "24"), ("Lang", "25"), ("Lang", "26"), ("Lang", "27"), ("Lang", "28"), 
    ("Lang", "29"), ("Lang", "30"), ("Lang", "31"), ("Lang", "32"), ("Lang", "33"), ("Lang", "34"), ("Lang", "35"), 
    ("Lang", "36"), ("Lang", "37"), ("Lang", "38"), ("Lang", "39"), ("Lang", "40"), ("Lang", "41"), ("Lang", "42"), 
    ("Lang", "43"), ("Lang", "44"), ("Lang", "45"), ("Lang", "46"), ("Lang", "47"), ("Lang", "48"), ("Lang", "49"), 
    ("Lang", "50"), ("Lang", "51"), ("Lang", "52"), ("Lang", "53"), ("Lang", "54"), ("Lang", "55"), ("Lang", "56"), 
    ("Lang", "57"), ("Lang", "58"), 
    ("Lang", "59"), ("Lang", "60"), ("Lang", "61"), ("Lang", "62"), ("Lang", "63"), ("Lang", "64"), ("Lang", "65")]

BASE_CHECKOUT_DIR = Path(os.environ.get("BASE_CHECKOUT_DIR", str(REPO_ROOT / "d4j_checkouts")))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", str(BASE_CHECKOUT_DIR / "method_def")))
MUTATION_JSON_PATH = '/mnt/data/miniSWEtask/Lang_All_Bugs_Merged.json'

JAVA_CALLGRAPH_JAR_NAME = "javacg-0.1-SNAPSHOT-static.jar"


def run_command(command: List[str], working_dir: Path, step_name: str = "Command") -> bool:
    """Run a shell command and return True on success."""
    print(f"    Running: {' '.join(command)}")
    try:
        subprocess.run(command, check=True, cwd=working_dir)
        return True
    except subprocess.CalledProcessError as exc:
        print(f"    Error during {step_name}: {exc}")
        return False
    except FileNotFoundError:
        print(f"    Error: The command '{command[0]}' was not found.")
        return False


def resolve_java_callgraph_jar() -> Path | None:
    """Resolve the java-callgraph JAR path from env or common local locations."""
    env_path = os.environ.get("JAVA_CALLGRAPH_JAR")
    candidates: List[Path] = []
    if env_path:
        candidates.append(Path(env_path))

    candidates.extend([
        REPO_ROOT / "tools" / JAVA_CALLGRAPH_JAR_NAME,
        REPO_ROOT / "tools" / "java-callgraph" / "target" / JAVA_CALLGRAPH_JAR_NAME,
        Path.home() / ".local" / "share" / "javacg" / JAVA_CALLGRAPH_JAR_NAME,
    ])

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def ensure_prereqs() -> bool:
    """Check required external tools and print helpful guidance if missing."""
    if not shutil.which(DEFECTS4J_EXECUTABLE):
        print(
            f"    Error: '{DEFECTS4J_EXECUTABLE}' not found on PATH. "
            "Install Defects4J and ensure it's available."
        )
        return False

    jar_path = resolve_java_callgraph_jar()
    if not jar_path:
        print("    Error: java-callgraph JAR not found.")
        print("    Provide it via the JAVA_CALLGRAPH_JAR environment variable, or place it at:")
        print(f"      - {REPO_ROOT / 'tools' / JAVA_CALLGRAPH_JAR_NAME}")
        print(f"      - {REPO_ROOT / 'tools' / 'java-callgraph' / 'target' / JAVA_CALLGRAPH_JAR_NAME}")
        print("    Build instructions (example):")
        print("      git clone https://github.com/gousiosg/java-callgraph tools/java-callgraph")
        print("      cd tools/java-callgraph && mvn -DskipTests package")
        print("      export JAVA_CALLGRAPH_JAR=$PWD/target/javacg-0.1-SNAPSHOT-static.jar")
        return False

    return True


def create_jar_from_project(work_dir: Path) -> Path | None:
    """Create a JAR file from the compiled classes in the project."""
    try:
        proc = subprocess.run(
            [DEFECTS4J_EXECUTABLE, "export", "-p", "dir.bin.classes"],
            capture_output=True,
            text=True,
            check=True,
            cwd=work_dir,
        )
        classes_dir = work_dir / proc.stdout.strip()

        if not classes_dir.exists():
            print(f"    Classes directory doesn't exist: {classes_dir}")
            return None

        class_files = list(classes_dir.rglob("*.class"))
        print(f"    Found {len(class_files)} .class files")

        if len(class_files) == 0:
            print("    No .class files found to analyze")
            return None

        jar_file = work_dir / "project_classes.jar"
        jar_cmd = ["jar", "cf", str(jar_file), "-C", str(classes_dir), "."]
        subprocess.run(jar_cmd, capture_output=True, text=True, check=True)

        if jar_file.exists():
            print(f"    JAR created: {jar_file} ({jar_file.stat().st_size} bytes)")
            return jar_file
        print("    JAR file not created")
        return None
    except Exception as exc:
        print(f"    Error creating JAR: {exc}")
        return None


def get_src_classes_dir(work_dir: Path) -> Path | None:
    """Return the source classes directory for the project using defects4j export."""
    try:
        proc = subprocess.run(
            [DEFECTS4J_EXECUTABLE, "export", "-p", "dir.src.classes"],
            capture_output=True,
            text=True,
            check=True,
            cwd=work_dir,
        )
        src_dir = work_dir / proc.stdout.strip()
        if src_dir.exists():
            return src_dir
        print(f"    Source dir not found: {src_dir}")
        return None
    except Exception as exc:
        print(f"    Error finding source dir: {exc}")
        return None


def generate_complete_call_graph(work_dir: Path, graph_name: str = "complete_callgraph") -> Path | None:
    """Generate the complete static call graph for the project."""
    print("    Generating complete call graph...")

    jar_path = resolve_java_callgraph_jar()
    if not jar_path:
        print("    java-callgraph JAR not found. Set JAVA_CALLGRAPH_JAR or place it under tools/.")
        return None

    jar_file = create_jar_from_project(work_dir)
    if not jar_file:
        return None

    output_file = work_dir / f"{graph_name}.txt"
    callgraph_cmd = ["java", "-jar", str(jar_path), str(jar_file)]

    try:
        with output_file.open("w", encoding="utf-8") as f_out:
            result = subprocess.run(
                callgraph_cmd,
                stdout=f_out,
                stderr=subprocess.PIPE,
                text=True,
                timeout=120,
            )

        if result.returncode == 0 and output_file.stat().st_size > 0:
            print(f"    Complete call graph generated: {output_file}")
            return output_file
        print("    Call graph generation failed")
        return None
    except Exception as exc:
        print(f"    Error generating call graph: {exc}")
        return None


def remove_comments(content: str) -> str:
    """Remove Java comments from source code."""
    content = re.sub(r"/\*.*?\*/", "", content, flags=re.DOTALL)
    content = re.sub(r"//.*$", "", content, flags=re.MULTILINE)
    return content


def is_java_builtin_method(method_name: str) -> bool:
    """Check if method is a Java built-in method."""
    cleaned = re.sub(r"^\([A-Z]\)", "", method_name)
    cleaned = cleaned.split(":", 1)[0] if ":" in cleaned else cleaned
    builtin_patterns = [
        "java.",
        "javax.",
        "sun.",
        "com.sun.",
        "org.omg.",
        "org.w3c.",
        "org.xml.",
        "jdk.",
        "com.oracle.",
    ]
    return any(cleaned.startswith(pattern) for pattern in builtin_patterns)


def normalize_callgraph_endpoint(endpoint: str) -> str:
    """Normalize javacg endpoint to 'fully.qualified.Class:method(params)' (keep kind prefix)."""
    s = endpoint.strip()
    kind_prefix = ""
    kind_match = re.match(r"^\((?P<kind>[A-Z])\)\s*", s)
    if kind_match:
        kind_prefix = f"({kind_match.group('kind')})"
        s = s[kind_match.end():]

    s = re.sub(r"^(?:M:|\(M\)|C:)\s*", "", s)
    s = s.strip("<>")
    if ":" in s:
        cls_part, rest = s.split(":", 1)
    else:
        m = re.match(r"(?P<class>[\w.$]+)\.(?P<method>\w+)\s*\((?P<params>[^)]*)\)", s)
        if m:
            cls_part = m.group("class")
            method = m.group("method")
            params = m.group("params")
            return f"{kind_prefix}{cls_part}:{method}({params})"
        return s

    cls_part = cls_part.strip()
    if "$" in cls_part:
        cls_part = cls_part.split("$", 1)[0]

    m = re.search(
        r"(?:\b|:)\s*(?:[\w<>\[\]., ?]+\s+)?(?P<method>\w+)\s*\((?P<params>[^)]*)\)",
        rest,
    )
    if not m:
        m2 = re.search(r"(?P<method>\w+)\s*\((?P<params>[^)]*)\)", rest)
        if not m2:
            return f"{kind_prefix}{cls_part}:{rest.strip()}"
        method = m2.group("method")
        params = m2.group("params")
    else:
        method = m.group("method")
        params = m.group("params")

    return f"{kind_prefix}{cls_part}:{method}({params})"


def parse_method_key(method_key: str) -> Tuple[str, str, str]:
    """Return (class_part, method_name, params) from a normalized method key."""
    cleaned_key = re.sub(r"^\([A-Z]\)", "", method_key)
    class_part, rest = cleaned_key.split(":", 1)
    method_match = re.match(r"(?P<method>\w+)\((?P<params>[^)]*)\)", rest)
    if method_match:
        return class_part, method_match.group("method"), method_match.group("params")
    return class_part, rest, ""


def strip_kind_prefix(method_key: str) -> str:
    """Remove leading kind prefix like '(I)' from a method key."""
    return re.sub(r"^\([A-Z]\)", "", method_key)


def human_readable_method(method_key: str) -> str:
    """Translate <init>/<clinit> to human-readable method names."""
    class_part, method_name, params = parse_method_key(method_key)
    if method_name == "<init>":
        ctor = class_part.split(".")[-1]
        return f"{class_part}:{ctor}({params})"
    if method_name == "<clinit>":
        return f"{class_part}:static_initializer()"
    return f"{class_part}:{method_name}({params})"


def parse_mutation_entry(entry: str) -> Tuple[str, str, str, str] | None:
    """Parse a mutation entry into (method_sig, line, original, mutated)."""
    if "|==>" not in entry:
        return None
    left, right = entry.split("|==>", 1)
    left = left.strip()
    right = right.strip()
    try:
        method_sig, line, original = left.rsplit(":", 2)
    except ValueError:
        return None
    method_sig = method_sig.replace("@", ":").strip()
    return method_sig, line.strip(), original.strip(), right


def load_mutation_index() -> Dict[Tuple[str, str], Dict[str, List[str]]]:
    """Load the mutation index from JSON files in MUTATION_JSON_PATH directory."""
    if MUTATION_JSON_PATH is None:
        print("    Mutation directory not configured; skipping enrichment.")
        return {}

    if not MUTATION_JSON_PATH.exists():
        print(f"    Mutation directory not found: {MUTATION_JSON_PATH}")
        return {}

    index: Dict[Tuple[str, str], Dict[str, List[str]]] = {}
    
    # Find all JSON files in the directory
    json_files = list(MUTATION_JSON_PATH.glob("*.json"))
    if not json_files:
        print(f"    No JSON files found in: {MUTATION_JSON_PATH}")
        return {}
    
    print(f"    Found {len(json_files)} JSON files in mutation directory")
    
    for json_file in json_files:
        print(f"    Loading mutations from {json_file.name}...")
        try:
            with json_file.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as exc:
            print(f"    Error loading {json_file.name}: {exc}")
            continue
        
        for bug_data in data.get("bugs", {}).values():
            meta = bug_data.get("metadata", {})
            project = str(meta.get("project", ""))
            bug_id = str(meta.get("bug_id", ""))
            if not project or not bug_id:
                continue
            key = (project, bug_id)
            method_map: Dict[str, List[str]] = index.setdefault(key, defaultdict(list))

            for mutant in bug_data.get("mutants", []):
                mutant_id = mutant.get("mutant_id")
                mutation_field = mutant.get("mutation") or ""
                if not mutant_id or not mutation_field:
                    continue
                for part in mutation_field.split("||"):
                    entry = part.strip()
                    if not entry:
                        continue
                    parsed = parse_mutation_entry(entry)
                    if not parsed:
                        continue
                    method_sig, line, original, mutated = parsed
                    method_map[method_sig].append(f"{mutant_id}:{line}:{original} |==> {mutated}")

    total_methods = sum(len(v) for v in index.values())
    print(f"    Loaded mutations for {total_methods} methods across {len(index)} bugs")
    return index


def collect_methods_from_callgraph(callgraph_path: Path) -> Set[str]:
    """Collect unique method keys from a callgraph file."""
    methods: Set[str] = set()
    with callgraph_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or not re.match(r"^(?:M:|\(M\))", line):
                continue
            caller_key = None
            callee_key = None

            if "->" in line:
                caller_part, callee_part = line.split("->", 1)
                caller_key = normalize_callgraph_endpoint(caller_part.strip())
                callee_key = normalize_callgraph_endpoint(callee_part.strip())
            else:
                m = re.match(r"^(M:.*?\))\s+((?:\(M\)|M:).*)$", line)
                if m:
                    caller_key = normalize_callgraph_endpoint(m.group(1).strip())
                    callee_key = normalize_callgraph_endpoint(m.group(2).strip())
                else:
                    parts = line.split()
                    if len(parts) >= 2:
                        caller_key = normalize_callgraph_endpoint(parts[0])
                        callee_key = normalize_callgraph_endpoint(parts[1])

            for key in (caller_key, callee_key):
                if not key:
                    continue
                if is_java_builtin_method(key):
                    continue
                try:
                    class_part, method_name, _ = parse_method_key(key)
                except ValueError:
                    continue
                # Keep constructors and class initializers for human-readable translation
                if method_name == class_part.split(".")[-1]:
                    continue
                methods.add(key)

    print(f"    Collected {len(methods)} unique methods from callgraph")
    return methods


def find_method_body_in_project(src_dir: Path, method_key: str) -> Tuple[str, str] | Tuple[str, None]:
    """Find the method body and line range in the project's source."""
    try:
        class_part, method_name, _ = parse_method_key(method_key)
    except ValueError:
        return "BODY_NOT_FOUND", None

    java_file = resolve_java_file_for_method(src_dir, class_part)
    if not java_file:
        return "BODY_NOT_FOUND", None

    try:
        content = java_file.read_text(encoding="utf-8", errors="ignore")
        if method_name == "<clinit>":
            return find_static_initializer(content)

        params = parse_method_key(method_key)[2]
        normalized_params = normalize_params(params)

        candidate_name = method_name
        if method_name == "<init>":
            candidate_name = class_part.split(".")[-1]

        candidates = iter_method_candidates(content, candidate_name)
        for match, param_blob in candidates:
            if normalize_params(param_blob) != normalized_params:
                continue
            return extract_body_and_lines(content, match.start())

        return "BODY_NOT_FOUND", None
    except Exception:
        return "BODY_NOT_FOUND", None


def iter_method_candidates(content: str, method_name: str):
    """Yield (match, params_blob) for method/constructor candidates."""
    header_re = re.compile(
        r"(^[ \t]*"
        r"(?:public|protected|private|static|final|synchronized|abstract|native|strictfp|\s)*[ \t]*"
        r"(?:<[^>]+>\s*)?"
        r"(?:[\w\[\]<>.?]+\s+)?"
        r"(" + re.escape(method_name) + r")\s*\((?P<params>[^)]*)\)\s*"
        r"(?:throws\s+[^\{]+)?\{)",
        re.MULTILINE,
    )
    for match in header_re.finditer(content):
        yield match, match.group("params")


def normalize_params(params: str) -> List[str]:
    """Normalize parameter list for signature comparison."""
    params = params.strip()
    if not params:
        return []
    parts = [p.strip() for p in params.split(",") if p.strip()]
    normalized = []
    for part in parts:
        part = re.sub(r"<[^>]+>", "", part)
        part = part.replace("...", "[]")
        tokens = part.split()
        type_token = tokens[0] if tokens else part
        type_token = type_token.replace("[]", "[]")
        type_token = type_token.split(".")[-1]
        normalized.append(type_token)
    return normalized


def extract_body_and_lines(content: str, header_start: int) -> Tuple[str, str] | Tuple[str, None]:
    """Extract method body and line range starting from header_start."""
    body_start = content.find("{", header_start)
    if body_start == -1:
        return "BODY_NOT_FOUND", None
    brace = 1
    i = body_start + 1
    L = len(content)
    while i < L and brace > 0:
        ch = content[i]
        if ch == "{":
            brace += 1
        elif ch == "}":
            brace -= 1
        i += 1
    if brace != 0:
        return "BODY_NOT_FOUND", None
    start_line = content.count("\n", 0, header_start) + 1
    end_line = content.count("\n", 0, i) + 1
    return content[header_start:i], f"{start_line}-{end_line}"


def find_static_initializer(content: str) -> Tuple[str, str] | Tuple[str, None]:
    """Find the first static initializer block and return body and lines."""
    static_re = re.compile(r"(^[ \t]*static\s*\{)", re.MULTILINE)
    match = static_re.search(content)
    if not match:
        return "BODY_NOT_FOUND", None
    return extract_body_and_lines(content, match.start())


def resolve_java_file_for_method(src_dir: Path, class_part: str) -> Path | None:
    """Resolve the Java source file for a class within src_dir."""
    pkg_path = Path(*class_part.split("."))
    java_file = src_dir / f"{pkg_path}.java"
    if java_file.exists():
        return java_file

    candidates = list(src_dir.rglob(f"{class_part.split('.')[-1]}.java"))
    if candidates:
        return candidates[0]
    return None


def write_methods_json(project_name: str, methods: Dict[str, Dict[str, str]], output_file: Path) -> None:
    """Write method data to JSON file with project as top-level key."""
    entries: List[Dict[str, str]] = []
    seen: Set[str] = set()
    for method_name, data in methods.items():
        normalized = human_readable_method(strip_kind_prefix(method_name))
        if normalized in seen:
            continue
        seen.add(normalized)
        entries.append({
            "method": normalized,
            "lines": data.get("lines", ""),
            "body": data.get("body", ""),
        })

    payload = {project_name: entries}

    with output_file.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    print(f"    Wrote {len(methods)} methods to {output_file}")


def enrich_json_files(mutation_index: Dict[Tuple[str, str], Dict[str, List[str]]]) -> None:
    """Enrich generated JSON files with mutation info."""
    json_files = sorted(OUTPUT_DIR.glob("*_methods.json"))
    if not json_files:
        print("    No JSON files found for enrichment")
        return

    updated_files = 0
    for json_file in json_files:
        bug_key = parse_bug_key_from_filename(json_file.name)
        if not bug_key:
            continue
        bug_mutations = mutation_index.get(bug_key, {})
        if not bug_mutations:
            continue
        print(f"    Enriching {json_file.name} with mutations for project={bug_key[0]}, bug_id={bug_key[1]}")
        with json_file.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        changed = False
        for project_name, methods in data.items():
            if not isinstance(methods, list):
                continue
            methods = dedupe_method_entries(methods)
            data[project_name] = methods
            for entry in methods:
                if not isinstance(entry, dict):
                    continue
                method_name = entry.get("method")
                if not method_name:
                    continue
                mutations = bug_mutations.get(method_name)
                if mutations:
                    entry["mutation"] = mutations
                    changed = True

        if changed:
            with json_file.open("w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, ensure_ascii=False)
            updated_files += 1

    print(f"    Enriched {updated_files} JSON files with mutation data")


def parse_bug_key_from_filename(filename: str) -> Tuple[str, str] | None:
    """Parse (project, bug_id) from a filename like Math-5b_methods.json."""
    match = re.match(r"^(?P<project>[^-]+)-(?P<bug_id>\d+)b_methods\.json$", filename)
    if not match:
        return None
    return match.group("project"), match.group("bug_id")


def dedupe_method_entries(entries: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Remove duplicate method entries by method signature, preserving order."""
    seen: Set[str] = set()
    deduped: List[Dict[str, object]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        method_name = entry.get("method")
        if not isinstance(method_name, str):
            continue
        if method_name in seen:
            continue
        seen.add(method_name)
        deduped.append(entry)
    return deduped


def process_bug(project_id: str, bug_id: str) -> Tuple[str, bool]:
    """Checkout the project, build callgraph, and write method bodies JSON."""
    bug_name = f"{project_id}-{bug_id}b"
    bug_dir = BASE_CHECKOUT_DIR / bug_name

    try:
        if bug_dir.exists():
            shutil.rmtree(bug_dir)

        checkout_cmd = [
            DEFECTS4J_EXECUTABLE,
            "checkout",
            "-p",
            project_id,
            "-v",
            f"{bug_id}b",
            "-w",
            str(bug_dir),
        ]
        if not run_command(checkout_cmd, BASE_CHECKOUT_DIR, "Checkout"):
            return bug_name, False

        if not run_command([DEFECTS4J_EXECUTABLE, "compile"], bug_dir, "Compile"):
            return bug_name, False

        callgraph_path = generate_complete_call_graph(bug_dir)
        if not callgraph_path or not callgraph_path.exists():
            print("    Failed to generate call graph")
            return bug_name, False

        src_dir = get_src_classes_dir(bug_dir)
        if not src_dir:
            return bug_name, False

        callgraph_methods = collect_methods_from_callgraph(callgraph_path)
        if not callgraph_methods:
            print("    No methods found in callgraph")
            return bug_name, False

        methods: Dict[str, Dict[str, str]] = {}
        for method_key in sorted(callgraph_methods):
            try:
                class_part, _, _ = parse_method_key(method_key)
            except ValueError:
                continue
            if not resolve_java_file_for_method(src_dir, class_part):
                continue
            body, lines = find_method_body_in_project(src_dir, method_key)
            if body == "BODY_NOT_FOUND":
                continue
            methods[method_key] = {
                "body": body,
                "lines": lines or "",
            }

        if not methods:
            print("    No method bodies resolved")
            return bug_name, False

        output_file = OUTPUT_DIR / f"{bug_name}_methods.json"
        write_methods_json(bug_name, methods, output_file)
        return bug_name, True
    finally:
        if bug_dir.exists():
            shutil.rmtree(bug_dir)


def main() -> None:
    print("------------------ METHOD BODY JSON GENERATION ------------------")
    if not ensure_prereqs():
        return
    BASE_CHECKOUT_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    default_workers = max(1, (os.cpu_count() or 1) - 1)
    user_input = input(f"Enter number of workers (default {default_workers}): ").strip()
    workers = default_workers
    if user_input:
        try:
            workers = max(1, int(user_input))
        except ValueError:
            print("    Invalid worker count, using default.")

    succeeded, failed = [], []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(process_bug, project, bug): (project, bug)
            for project, bug in BUGS_TO_PROCESS
        }

        for future in as_completed(futures):
            bug_name, success = future.result()
            print(f"------------------ PROCESSING: {bug_name} ------------------")
            if success:
                succeeded.append(bug_name)
                print(f"    JSON generated for {bug_name}")
            else:
                failed.append(bug_name)
                print(f"    JSON generation failed for {bug_name}")

    print("\n--- ENRICHING WITH MUTATIONS ---")
    mutation_index = load_mutation_index()
    if mutation_index:
        enrich_json_files(mutation_index)

    print("\n--- FINAL SUMMARY ---")
    print(f"  Succeeded: {len(succeeded)}")
    print(f"  Failed: {len(failed)}")


if __name__ == "__main__":
    main()
