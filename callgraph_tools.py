import json
import re
import importlib.util
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

from state import AnalysisState


def _canonical_sig(sig: str) -> str:
    """Canonical form for a method signature: no spaces inside the parameter list.

    Both the callgraph JSON keys and LLM-requested names go through this so that
    whitespace differences (e.g. 'CharSequence, int' vs 'CharSequence,int') never
    cause a lookup miss.
    """
    if '(' not in sig:
        return sig.strip()
    paren = sig.index('(')
    prefix = sig[:paren].strip()
    rest = sig[paren:]
    rest = re.sub(r'\s*,\s*', ',', rest)   # remove spaces around commas
    rest = re.sub(r'\(\s+', '(', rest)     # remove space after opening paren
    rest = re.sub(r'\s+\)', ')', rest)     # remove space before closing paren
    return prefix + rest


def _bug_version_from_mutation_id(mutation_id: str) -> str:
    """Extract the bug-version prefix from a mutation ID.

    e.g. 'Lang-3_349|371'  -> 'Lang-3'
         'Lang-43_9_23_3'  -> 'Lang-43'
         'Math-5_2_25_231' -> 'Math-5'
    """
    if not mutation_id:
        return ""
    m = re.match(r'^([A-Za-z]+-\d+)[_|]', mutation_id)
    return m.group(1) if m else ""


def _parse_start_line(lines_field: Any) -> int:
    """Parse the 'lines' field (e.g. '41-43') and return the starting source line.
    Falls back to 1 if missing or malformed."""
    if not isinstance(lines_field, str) or not lines_field.strip():
        return 1
    try:
        return int(lines_field.split('-')[0].strip())
    except (ValueError, IndexError):
        return 1


def _prefix_line_numbers(text: str, start_line: int) -> str:
    """Replace covTask's body-relative line numbering (e.g. '   3 | code')
    with absolute source-file line numbers (e.g. '<start_line+2>: code').

    Rows that don't match covTask's '   N | ' pattern (header lines like
    'Coverage Task:', blank lines, etc.) are left unchanged so the LLM sees
    exactly one numbering scheme on the code rows and no spurious numbers
    on headers. Returns text unchanged if empty or an error string.
    """
    if not text or text.startswith("Error:"):
        return text
    pattern = re.compile(r'^\s*(\d+)\s*\|\s?')
    out_lines = []
    for line in text.splitlines():
        m = pattern.match(line)
        if m:
            body_line = int(m.group(1))
            absolute = start_line + body_line - 1
            out_lines.append(f"{absolute}: {line[m.end():]}")
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def load_callgraph(json_path: str) -> Dict[str, Any]:
    """Load callgraph from JSON.

    Supports two formats:
      - Versioned dict: {"Lang-3": [{method, body, mutation}, ...], "Lang-10": [...], ...}
      - Flat list:      [{method, body, mutation}, ...]

    Returns:
      method_bodies_by_version  — {version: {method_name: body}} for versioned JSONs.
      method_bodies             — {method_name: body} fallback for flat-list JSONs.
      mutations                 — {method_name: {mutation_id: {line, original, mutated}}}
      mutation_ids              — sorted list of all mutation IDs found.
    """
    method_bodies_by_version: Dict[str, Dict[str, str]] = {}
    method_bodies: Dict[str, str] = {}   # used only for flat-list JSONs
    method_start_lines_by_version: Dict[str, Dict[str, int]] = {}
    method_start_lines: Dict[str, int] = {}
    mutation_index: Dict[str, Dict[str, Dict[str, Any]]] = {}
    mutation_ids: List[str] = []

    def _process_entry(entry: Dict, bodies: Dict[str, str], start_lines: Dict[str, int]) -> None:
        if not isinstance(entry, dict):
            return
        method_name = _canonical_sig(entry.get('method', '').strip())
        body = entry.get('body', '')
        if method_name and body and body != 'BODY_NOT_FOUND':
            bodies[method_name] = body
            start_lines[method_name] = _parse_start_line(entry.get('lines'))
        for raw_mut in (entry.get('mutation') or []):
            parsed = _parse_mutation_entry(raw_mut)
            if not parsed:
                continue
            mut_id, line_no, original, mutated = parsed
            mutation_index.setdefault(method_name, {})[mut_id] = {
                "line": line_no, "original": original, "mutated": mutated,
            }
            mutation_ids.append(mut_id)

    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if isinstance(data, dict) and any(isinstance(v, list) for v in data.values()):
            # Versioned format — iterate directly over the existing structure.
            for version, entries in data.items():
                if not isinstance(entries, list):
                    continue
                version_bodies: Dict[str, str] = {}
                version_start_lines: Dict[str, int] = {}
                for entry in entries:
                    _process_entry(entry, version_bodies, version_start_lines)
                if version_bodies:
                    method_bodies_by_version[version] = version_bodies
                    method_start_lines_by_version[version] = version_start_lines
        else:
            # Flat list (or dict with a single 'methods'/'data'/'items' key).
            entries = data if isinstance(data, list) else \
                data.get('methods', data.get('data', data.get('items', [])))
            for entry in entries:
                _process_entry(entry, method_bodies, method_start_lines)

        total = sum(len(v) for v in method_bodies_by_version.values()) or len(method_bodies)
        print(f"✓ Loaded callgraph JSON: {total} method bodies "
              f"across {len(method_bodies_by_version) or 1} version(s)")

        # Authoritative mutation source, loaded from the sibling
        # <Proj>_mutation_info.json. The `mutation` field embedded in
        # <Proj>-all_methods.json has no target_file, so its line arithmetic can
        # land in a different class and the mutation is then silently dropped —
        # measured as applied for only 4.0% of Math and 9.2% of Gson mutated
        # methods, vs 76-95% here. See mutation_resolver.py.
        mutation_info = _load_sibling_mutation_info(json_path)
        if mutation_info:
            print(f"✓ Loaded mutation info: {len(mutation_info)} mutant(s)")

        return {
            'method_bodies_by_version': method_bodies_by_version,
            'method_bodies': method_bodies,
            'method_start_lines_by_version': method_start_lines_by_version,
            'method_start_lines': method_start_lines,
            'mutations': mutation_index,
            'mutation_ids': sorted(set(mutation_ids)),
            'mutation_info': mutation_info,
        }
    except Exception as e:
        print(f"✗ Error loading callgraph JSON: {e}")
    return {
        'method_bodies_by_version': {}, 'method_bodies': {},
        'method_start_lines_by_version': {}, 'method_start_lines': {},
        'mutations': {}, 'mutation_ids': [], 'mutation_info': {},
    }


def _load_sibling_mutation_info(json_path: str) -> Dict[str, Any]:
    """Locate <Proj>_mutation_info.json next to <Proj>-all_methods.json.

    Returns {mutant_id: [mutation, ...]}, or {} when the file is absent — in
    which case get_method_definition falls back to the embedded `mutation`
    field, preserving the previous behaviour.
    """
    try:
        from mutation_resolver import load_mutation_info
        p = Path(json_path)
        stem = p.name
        for suffix in ('-all_methods_new.json', '_all_methods_new.json'):
            if stem.endswith(suffix):
                return load_mutation_info(stem[: -len(suffix)], p.parent)
        return {}
    except Exception as e:  # never let this break callgraph loading
        print(f"⚠ mutation info not loaded: {e}")
        return {}


def _parse_mutation_entry(entry: str) -> Optional[Tuple[str, int, str, str]]:
    """Parse a mutation entry string into (mutation_id, line, original, mutated)."""
    if not isinstance(entry, str) or ":" not in entry:
        return None

    # Example: Math-5_2|25|231:5:imaginary == 0.0 |==> imaginary >= 0.0
    match = re.match(r"^(?P<mid>[^:]+):(?P<line>\d+):(?P<orig>.*?)(?:\s*\|?==>\s*)(?P<mut>.*)$", entry)
    if not match:
        return None

    mutation_id_raw = match.group("mid").strip()
    mutation_id = mutation_id_raw.replace("|", "_")
    line_no = int(match.group("line"))
    original = match.group("orig").strip()
    mutated = match.group("mut").strip()
    return mutation_id, line_no, original, mutated


def _apply_mutation(body: str, line_no: int, original: str, mutated: str, start_line: int = 1) -> str:
    """Apply a single-line mutation to the method body.

    `line_no` is the absolute source-file line number (matches the 'lines' field
    in the callgraph JSON). `start_line` is the first source line of the method,
    so the body row to edit is `line_no - start_line`.
    """
    if not body:
        return body
    lines = body.splitlines()
    idx = line_no - start_line
    if 0 <= idx < len(lines):
        lines[idx] = lines[idx].replace(original, mutated) + '  // MUTATION: ' + mutated
    return "\n".join(lines)


# Lazily imported covTask module (the script that talks to tree-climber and
# produces the annotated-body coverage task).
_covtask_module = None


def _get_covtask():
    """Import covTask.py as a module and cache it."""
    global _covtask_module
    if _covtask_module is not None:
        return _covtask_module
    covtask_path = Path(__file__).resolve().parent / 'covTask.py'
    if not covtask_path.exists():
        raise FileNotFoundError("covTask.py not found next to main.py")
    spec = importlib.util.spec_from_file_location("covTask", covtask_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _covtask_module = mod
    return mod


def _generate_coverage_questions(method_body: str) -> str:
    """Call covTask.py functions in-process and return the annotated coverage task string.
    No file is written — the result is returned directly as a string.
    """
    try:
        covtask = _get_covtask()
    except FileNotFoundError as e:
        return f"Error: {e}"
    except Exception as e:
        return f"Error: could not load covTask.py: {e}"

    code = method_body
    # tree-climber needs a full class definition; wrap bare methods.
    if not code.strip().startswith('class '):
        submit_code = 'class _Wrapper {\n' + code + '\n}'
        prefix_lines = 1
    else:
        submit_code = code
        prefix_lines = 0

    try:
        cfg_data = covtask.fetch_cfg(submit_code, covtask.DEFAULT_SERVER)
        coverage_lines = covtask.inspect_execution_java(cfg_data, submit_code, prefix_lines)
        return covtask.format_coverage_task(code, coverage_lines)
    except SystemExit:
        return "Error: tree-climber server is not reachable."
    except Exception as e:
        return f"Error: covTask failed: {e}"


def _number_body_absolute(body: str, start_line: int) -> str:
    """Number every line of a raw method body with ABSOLUTE source-file line
    numbers (first body line == start_line), e.g. '450: public static ...'.

    This mirrors the line numbers the CFG-annotated path produces (covTask numbers
    the same lines from 1 and _prefix_line_numbers shifts them by start_line), so a
    COVERAGE block emitted in full-method mode lines up with the runtime
    ground-truth XML exactly as it does in CFG mode — only the '<-- [...]' markers
    are absent. No lines are trimmed or skipped: the LLM sees the whole method.
    """
    return "\n".join(
        f"{start_line + i}: {line}" for i, line in enumerate(body.splitlines())
    )


def get_method_definition(
    callgraph: Dict[str, Any],
    method_name: str,
    mutation_id: Optional[str] = None,
    test_definition: str = "",
    test_name: str = "",
    full_method_body: bool = False,
) -> str:
    """Look up a method body in the callgraph and return it to the LLM.

    Two modes:
      - Default (full_method_body=False): pass the body through covTask.py and
        return the CFG-annotated coverage task (source + '<-- [CONDITION/RETURN/
        BLOCK_END]' markers). The raw body is never returned directly.
      - full_method_body=True: return the WHOLE method body, numbered with
        absolute source lines and NO markers — the ablation baseline that skips
        tree-climber entirely."""
    method_bodies = callgraph['method_bodies']
    mutation_index = callgraph.get('mutations', {})

    def _ensure_colon_qualified(raw_name: str) -> str:
        raw_name = (raw_name or "").strip()
        if not raw_name:
            return raw_name
        # If already contains a class:method separator, keep it
        if ':' in raw_name:
            return raw_name
        # Otherwise, change the class/method separator into ':' without touching dots in params
        paren_idx = raw_name.find('(')
        if paren_idx != -1:
            prefix = raw_name[:paren_idx]
            suffix = raw_name[paren_idx:]
            if '.' in prefix:
                class_part, method_part = prefix.rsplit('.', 1)
                return f"{class_part}:{method_part}{suffix}"
            return raw_name
        if '.' in raw_name:
            class_part, method_part = raw_name.rsplit('.', 1)
            return f"{class_part}:{method_part}"
        return raw_name

    def _ensure_parentheses(raw_name: str) -> str:
        raw_name = (raw_name or "").strip()
        if not raw_name:
            return raw_name
        if "(" in raw_name and ")" in raw_name:
            return raw_name
        if "(" in raw_name and ")" not in raw_name:
            return f"{raw_name})"
        return f"{raw_name}()"

    def _normalize_param_types(signature: str) -> str:
        if "(" not in signature or ")" not in signature:
            return signature

        java_lang_types = {
            "String",
            "Object",
            "CharSequence",
            "Integer",
            "Long",
            "Double",
            "Float",
            "Short",
            "Byte",
            "Boolean",
            "Character",
            "Number",
            "Comparable",
            "Iterable",
            "Throwable",
            "Exception",
            "RuntimeException",
            "StringBuilder",
            "StringBuffer",
        }

        prefix, rest = signature.split("(", 1)
        params_blob, tail = rest.rsplit(")", 1)
        if not params_blob.strip():
            return signature

        normalized_params = []
        for raw_param in params_blob.split(","):
            param = raw_param.strip()
            if not param:
                continue

            array_suffix = ""
            while param.endswith("[]"):
                array_suffix += "[]"
                param = param[:-2].strip()

            if param.endswith("..."):
                param = param[:-3].strip()
                array_suffix += "[]"

            if "." not in param and param in java_lang_types:
                param = f"java.lang.{param}"

            normalized_params.append(f"{param}{array_suffix}")

        return f"{prefix}({', '.join(normalized_params)}){tail}"

    method_name = (method_name or "").strip()
    if not method_name:
        return "No method body found for empty method name."

    # Return the test body ONLY when the caller is asking for the test method
    # itself. Previously this was a naive `'test' in name.lower()` substring
    # check, which mis-fired for every helper on a class whose name contained
    # "Test" (e.g. FastDateFormat_ParserTest:sdfAndFdp) — the LLM then got the
    # test body back instead of the real helper and proceeded to hallucinate.
    def _method_part(sig: str) -> str:
        # Split off the class/qualifier and return just the bare method name
        # (no params). Accepts 'a.b.C:m(...)', 'a.b.C::m(...)', 'a.b.C.m(...)',
        # or a bare 'm(...)' / 'm'.
        s = sig.strip().replace('::', ':')
        head = s.split('(', 1)[0]
        if ':' in head:
            head = head.rsplit(':', 1)[1]
        elif '.' in head:
            head = head.rsplit('.', 1)[1]
        return head.strip().lower()

    if test_name and _method_part(method_name) == _method_part(test_name):
        return test_definition

    if is_builtin_method(method_name):
        return "it is built-in method"

    normalized = _ensure_parentheses(_ensure_colon_qualified(method_name))
    normalized = _canonical_sig(_normalize_param_types(normalized))
    method_name = normalized

    # Pick the right body dict.
    # For versioned JSONs (Lang-all_methods.json), use the version's own section.
    # For flat JSONs, fall back to method_bodies.
    bug_version = _bug_version_from_mutation_id(mutation_id) if mutation_id else ""
    method_bodies_by_version = callgraph.get('method_bodies_by_version', {})
    bodies = method_bodies_by_version.get(bug_version) or callgraph.get('method_bodies', {})

    method_start_lines_by_version = callgraph.get('method_start_lines_by_version', {})
    start_lines = method_start_lines_by_version.get(bug_version) or callgraph.get('method_start_lines', {})

    # mutation_index keys use underscores; normalise pipes before lookup.
    mutation_id_norm = mutation_id.replace("|", "_") if mutation_id else ""

    # Mutations resolved from <Proj>_mutation_info.json, keyed by the RAW
    # (pipe-form) mutant id. Preferred over the embedded `mutation` field because
    # it carries target_file, which is what disambiguates the class.
    mutation_info = callgraph.get('mutation_info') or {}
    info_mutations = mutation_info.get(mutation_id) if mutation_id else None

    def _build_result(sig: str) -> Optional[str]:
        body = bodies.get(sig)
        if body is None:
            return None
        start_line = start_lines.get(sig, 1)
        if info_mutations:
            from mutation_resolver import apply_mutations
            body, _n = apply_mutations(body, sig, start_line, info_mutations)
        elif mutation_id_norm:
            # Fallback for projects with no <Proj>_mutation_info.json.
            mutation = mutation_index.get(sig, {}).get(mutation_id_norm)
            if mutation:
                body = _apply_mutation(
                    body, mutation["line"], mutation["original"], mutation["mutated"], start_line
                )
        if full_method_body:
            # Whole-method baseline: no CFG markers, no tree-climber — just the
            # full numbered body for the LLM to reason over.
            questions = _number_body_absolute(body, start_line)
        else:
            questions = _generate_coverage_questions(body)
            questions = _prefix_line_numbers(questions, start_line)
        return f"Method: {sig}\n{questions}"

    # 1. Exact match
    result = _build_result(method_name)
    if result:
        return result

    # 1b. Constructor fallback: LLMs often request `Class:Class(params)` for
    # constructors because that mirrors Java source syntax. The callgraph
    # indexes constructors as `Class:<init>(params)` (JVM internal name), so
    # the exact match misses every time. If the method-name half equals the
    # class's simple name, retry with `<init>` substituted in.
    class_part, sep, after = method_name.partition(":")
    if sep and after:
        method_name_only = after.split("(", 1)[0].strip()
        simple_class = class_part.rsplit(".", 1)[-1] if "." in class_part else class_part
        if method_name_only and method_name_only == simple_class:
            paren_part = after[len(method_name_only):]  # '(params)' or ''
            init_sig = _canonical_sig(
                _normalize_param_types(f"{class_part}:<init>{paren_part}")
            )
            result = _build_result(init_sig)
            if result:
                # Sanity-check arity: the indexed <init> body must declare the
                # same number of parameters as the LLM requested. If not, the
                # callgraph has a constructor under that key but it's a
                # different overload — tell the LLM clearly instead of silently
                # returning the wrong body.
                req_inside_m = re.search(r'\s*\(([^)]*)\)', method_name)
                req_inside = req_inside_m.group(1) if req_inside_m else ""
                req_arity = len([p for p in req_inside.split(",") if p.strip()])

                body_decl = bodies.get(init_sig, "")
                body_inside_m = re.search(r'\s*\(([^)]*)\)', body_decl.splitlines()[0]
                                          if body_decl else "")
                body_inside = body_inside_m.group(1) if body_inside_m else ""
                body_arity = len([p for p in body_inside.split(",") if p.strip()])

                if req_arity == body_arity:
                    return result
                return (
                    f"No method body found for '{method_name}'. The callgraph "
                    f"has an `<init>` entry for that key, but its body declares "
                    f"{body_arity} parameter(s) while you requested "
                    f"{req_arity}. The constructor you want is indexed under a "
                    f"different signature or does not exist in this project "
                    f"version — move on."
                )

    # 1b. Nested-class notation. Source (and therefore the model) writes
    # `Outer.Inner`; the callgraph indexes nested classes as `Outer$Inner`.
    # Java convention makes this unambiguous: package segments are lowercase,
    # class names are capitalised, so everything from the first capitalised
    # segment onward joins with '$'. Without this, every nested-class method is
    # unreachable for the model even though it is present in the data.
    if ":" in method_name and "$" not in method_name.split(":", 1)[0]:
        _cls, _, _rest = method_name.partition(":")
        segs = _cls.split(".")
        first_cap = next((i for i, seg in enumerate(segs) if seg[:1].isupper()), None)
        if first_cap is not None and first_cap < len(segs) - 1:
            nested = ".".join(segs[:first_cap] + ["$".join(segs[first_cap:])])
            result = _build_result(_canonical_sig(f"{nested}:{_rest}"))
            if result:
                return result

    # 2. No-arg fallback when caller omitted parentheses
    if "(" not in method_name or ")" not in method_name:
        no_arg = _canonical_sig(_ensure_parentheses(method_name))
        result = _build_result(no_arg)
        if result:
            return result

    # 3. Partial match within the same version
    method_lower = method_name.lower()
    matches = []
    for sig in bodies:
        if method_lower in sig.lower():
            r = _build_result(sig)
            if r:
                matches.append(r)
    if matches:
        return "\n\n".join(matches[:2])

    # 4. Tail-match: ignore the first 4 dotted package segments
    # (e.g. 'org.apache.commons.lang3.' or 'org.apache.commons.lang.')
    # and compare the remaining '<subpackage>.<Class>:<method>(<params>)'.
    def _tail_after_4_segments(sig: str) -> str:
        cls_part, _, rest = sig.partition(":")
        segments = cls_part.split(".")
        if len(segments) <= 4:
            return sig
        tail_cls = ".".join(segments[4:])
        return f"{tail_cls}:{rest}" if rest else tail_cls

    requested_tail = _tail_after_4_segments(method_name).lower()
    if requested_tail and requested_tail != method_name.lower():
        for sig in bodies:
            if _tail_after_4_segments(sig).lower() == requested_tail:
                r = _build_result(sig)
                if r:
                    return r

    # 5. Name-only fallback: the parameters didn't match any signature, so retry
    # on the 'Class:method' name alone (parameters stripped). Recovers the common
    # case where the LLM guessed the wrong parameter types (e.g. translate(String)
    # when the real method is translate(CharSequence,int,Writer)).
    def _name_only(sig: str) -> str:
        return sig.split("(", 1)[0].strip().lower()

    requested_name = _name_only(method_name)
    if requested_name and ":" in requested_name:
        name_matches = [sig for sig in bodies if _name_only(sig) == requested_name]
        if len(name_matches) == 1:
            result = _build_result(name_matches[0])
            if result:
                return result
        elif len(name_matches) > 1:
            sigs = ", ".join(sorted(name_matches)[:6])
            return (
                f"No method body found for '{method_name}'. This method is overloaded — "
                f"available signatures: {sigs}. "
                f"Re-request with the correct parameter types."
            )

    # 5b. Inherited-method resolution. The requested class genuinely declares no
    # such method, but another class does -- overwhelmingly a superclass
    # (PiePlot3D:getStartAngle -> PiePlot:getStartAngle,
    #  CategoryPlot:getParent -> Plot:getParent). Step 6 below only NAMES those
    # classes and asks the model to retry; measured behaviour is that it
    # re-sends the identical request 84% of the time instead, so advising is not
    # enough -- resolve it here and hand back the body.
    #
    # There is no class-hierarchy data available (the Defects4J checkouts are
    # deleted after extraction), so the parent is INFERRED from Java naming:
    # a subclass name usually extends its parent's name (PiePlot3D <- PiePlot)
    # and sits in the same package. Ambiguous cases fall through to step 6
    # unchanged rather than guessing.
    def _simple(cls: str) -> str:
        return cls.split(".")[-1]

    def _pkg(cls: str) -> str:
        return cls.rsplit(".", 1)[0] if "." in cls else ""

    def _params_of(sig: str) -> list:
        inside = sig[sig.find("(") + 1:sig.rfind(")")] if "(" in sig else ""
        return [t.strip().split(".")[-1].lower()
                for t in inside.split(",") if t.strip()]

    if ":" in method_name:
        req_cls, _, req_rest = method_name.partition(":")
        req_cls = req_cls.strip()
        req_meth = req_rest.split("(", 1)[0].strip()
        req_params = _params_of(method_name)
        req_simple, req_pkg = _simple(req_cls), _pkg(req_cls)

        scored = []
        for sig in bodies:
            if ":" not in sig:
                continue
            cand_cls, _, cand_rest = sig.partition(":")
            if cand_rest.split("(", 1)[0].strip() != req_meth:
                continue
            if cand_cls == req_cls:
                continue
            cand_simple = _simple(cand_cls)
            score = 0
            # strongest signal: the requested class name extends the candidate's
            # (PiePlot3D startswith PiePlot); also accept the common Plot suffix
            if req_simple != cand_simple and req_simple.startswith(cand_simple):
                score += 4
            elif req_simple.endswith(cand_simple):
                score += 2
            if _pkg(cand_cls) == req_pkg:
                score += 2
            cand_params = _params_of(sig)
            if cand_params == req_params:
                score += 3
            elif len(cand_params) == len(req_params):
                score += 1
            scored.append((score, sig))

        if scored:
            best = max(sc for sc, _ in scored)
            top = [sig for sc, sig in scored if sc == best]
            # require a decisive, unique winner; anything else is left to step 6
            if best >= 5 and len(top) == 1:
                result = _build_result(top[0])
                if result:
                    print("-" * 84)
                    print(f"{normalized}  ->  resolved on {top[0].split(':')[0]}")
                    return (
                        f"NOTE: '{method_name}' is not declared on that class; it is "
                        f"inherited. Resolved to '{top[0]}'. Use THAT signature in your "
                        f"COVERAGE block.\n\n{result}"
                    )

    # 6. Cross-class name search (Fix 4). When the requested Class:method
    # genuinely has no signature on that class, the real definition often
    # lives on a parent class (e.g. CMAESOptimizer:optimize is actually
    # BaseAbstractMultivariateOptimizer:optimize). Surface every class in the
    # callgraph that exposes a method with the requested *simple* name so the
    # LLM can retarget instead of looping on the wrong class.
    requested_method_only = ""
    if ":" in method_name:
        requested_method_only = method_name.split(":", 1)[1].split("(", 1)[0].strip()
    if requested_method_only:
        target_lower = requested_method_only.lower()
        candidate_classes = []
        seen_classes = set()
        for sig in bodies:
            if ":" not in sig:
                continue
            cls_part, _, rest = sig.partition(":")
            sig_method = rest.split("(", 1)[0].strip()
            if sig_method.lower() == target_lower and cls_part not in seen_classes:
                seen_classes.add(cls_part)
                candidate_classes.append(cls_part)
        if candidate_classes:
            shown = ", ".join(sorted(candidate_classes)[:6])
            extra = ""
            if len(candidate_classes) > 6:
                extra = f" (and {len(candidate_classes) - 6} more)"
            print("------------------------------------------------------------------------------------")
            print(normalized)
            return (
                f"No method body found for '{method_name}'. The method "
                f"'{requested_method_only}' is not defined on that class, but it "
                f"exists on these classes (likely a parent or unrelated class): "
                f"{shown}{extra}. If one is a parent of the requested class, "
                f"re-fetch with that class name. Otherwise stop pursuing this "
                f"method."
            )

    available = list(bodies.keys())[:5]
    print("------------------------------------------------------------------------------------")
    print(normalized)
    return (
        f"No method body found for '{method_name}'. The method does not exist "
        f"on that class. Either it lives on a parent class (try fetching it "
        f"there), in a different package, or is framework code. Do NOT retry "
        f"this exact name; move on or emit DONE."
    )


def is_builtin_method(method_signature: str) -> bool:
    """Check if a method is from Java standard library (built-in)"""
    builtin_prefixes = (
        'java.lang.',
        'java.util.',
        'java.io.',
        'java.math.',
        'java.nio.',
        'java.text.',
        'java.net.',
        'javax.',
        '(S)java.lang.',
        '(S)java.util.',
        '(S)java.math.',
        '(S)java.io.',
        '(I)java.lang.',
        '(I)java.util.',
        '(O)java.lang.',
        '(O)java.util.',
        '(O)java.io.',
        '(O)java.math.',
    )
    return any(method_signature.startswith(prefix) for prefix in builtin_prefixes)


def _extract_method_body(source_code: str, method_name: str) -> str:
    """Extract a Java method body by name from a source file"""
    pattern = (
        r"(?:public|protected|private|static|\s)+[\w\<\>\[\]]+\s+"
        + method_name
        + r"\s*\([^\)]*\)\s*\{"
    )
    match = re.search(pattern, source_code)
    if not match:
        return ""
    start_index = match.start()
    brace_count = 0
    for i in range(match.end() - 1, len(source_code)):
        if source_code[i] == '{':
            brace_count += 1
        elif source_code[i] == '}':
            brace_count -= 1
            if brace_count == 0:
                return source_code[start_index:i + 1]
    return ""


def _with_line_numbers(code: str) -> str:
    """Prefix code with 1-based line numbers for reliable coverage mapping.

    CRITICAL: Strip leading/trailing blank lines from callgraph JSON to prevent line drift.
    The callgraph JSON method bodies often have leading/trailing blank lines that misalign
    the line numbers reported in COVERAGE blocks vs the runtime ground-truth XML.
    """
    lines = code.splitlines()
    # Trim leading blank lines
    start_idx = 0
    for i, line in enumerate(lines):
        if line.strip():
            start_idx = i
            break
    # Trim trailing blank lines
    end_idx = len(lines)
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].strip():
            end_idx = i + 1
            break
    lines = lines[start_idx:end_idx]
    width = max(2, len(str(len(lines))))
    return "\n".join(f"{i:>{width}}: {line}" for i, line in enumerate(lines, start=1))


def execute_tool(state: AnalysisState, tool_type: str, args: Dict[str, Any]) -> str:
    """Execute a tool request"""
    if tool_type == "get_method_definition":
        method_name = args.get("method_name", "")
        return get_method_definition(
            state['callgraph'],
            method_name,
            state.get('mutation_id'),
            state.get('test_definition', ''),
            state.get('test_name', ''),
            state.get('full_method_body', False),
        )
    return f"Unknown tool: {tool_type}"
