#!/usr/bin/env python3
"""java_methods.py — parse every method/constructor/initializer out of Java source.

Replaces the regex header-matching in method_bodies.py, which had four defects
confirmed against the generated data:

  * OVERLOADS got each other's bodies. Parameter types were compared after
    stripping packages and the FIRST textual match won, so
    MutableFloat:compareTo(Object) and compareTo(MutableFloat) were stored with
    identical source -- 37 such pairs in Lang-8 alone.
  * METHODS WERE DROPPED. The header pattern allowed a single token for the
    return type, so `Map<String, Integer> counts(..)` and
    `@Deprecated public void legacy(..)` never matched. Of 112,465 stored
    methods only 248 (0.22%) had a multi-arg generic return type and zero had an
    annotated header.
  * INNER CLASSES were collapsed (`Outer$Inner` -> `Outer`), so nested-class
    methods were misfiled and deduped away -- Lang-8 kept 6 `$` entries of 2,013.
  * <init>/<clinit> names were mangled into `Bar:<init>(String)()`.

A syntax tree has none of these problems: each declaration node IS its own body,
nesting is explicit, and constructors are a distinct node type.

It also records the class hierarchy (`extends` / `implements`), which the regex
version never captured. callgraph_tools needs it to resolve inherited methods
exactly (PiePlot3D:drawBackground -> Plot:drawBackground) instead of guessing
from class-name prefixes.

Signatures are emitted in the callgraph's own form so they join directly:
    fully.qualified.Outer$Inner:method(java.lang.String,int)
    fully.qualified.Bar:<init>(int)
    fully.qualified.Bar:<clinit>()

Usage:
    from java_methods import parse_java_file
    methods, classes = parse_java_file(Path("src/org/foo/Bar.java"))
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

from tree_sitter_languages import get_parser

_PARSER = get_parser("java")

# java.lang is implicitly imported; these are the types that appear unqualified
# most often in signatures and must be expanded to match callgraph entries.
JAVA_LANG = {
    "String", "Object", "Integer", "Long", "Double", "Float", "Boolean", "Byte",
    "Short", "Character", "Number", "CharSequence", "Comparable", "Runnable",
    "Throwable", "Exception", "RuntimeException", "Error", "Class", "Iterable",
    "StringBuilder", "StringBuffer", "Math", "System", "Thread", "Enum",
}
PRIMITIVES = {"int", "long", "double", "float", "boolean", "byte", "short",
              "char", "void"}


def _text(node, src: bytes) -> str:
    return src[node.start_byte:node.end_byte].decode("utf-8", "replace")


def _collect_imports(root, src: bytes) -> Dict[str, str]:
    """{SimpleName: fully.qualified.Name} from single-type imports."""
    out: Dict[str, str] = {}
    for n in root.children:
        if n.type != "import_declaration":
            continue
        raw = _text(n, src).replace("import", "").replace("static", "")
        raw = raw.replace(";", "").strip()
        if raw.endswith(".*") or not raw:
            continue
        out[raw.split(".")[-1]] = raw
    return out


def _qualify(type_str: str, imports: Dict[str, str], package: str) -> str:
    """Expand a source-level type to its fully-qualified callgraph form."""
    t = type_str.strip()
    arr = ""
    while t.endswith("[]"):
        arr += "[]"
        t = t[:-2].strip()
    # varargs are arrays in the descriptor. Loop: the spread_parameter's own
    # type text may already carry the "...", so a single strip can leave one.
    while t.endswith("..."):
        if not arr:
            arr = "[]"
        t = t[:-3].strip()
    if "<" in t:                   # erase generics: List<String> -> List
        t = t[:t.index("<")].strip()
    if "." in t or t in PRIMITIVES:
        return t + arr
    if t in imports:
        return imports[t] + arr
    if t in JAVA_LANG:
        return "java.lang." + t + arr
    # a type parameter (T, E, K) erases to Object; anything else is same-package
    if len(t) <= 2 and t.isupper():
        return "java.lang.Object" + arr
    return (f"{package}.{t}" if package else t) + arr


def _params(node, src: bytes, imports, package) -> str:
    plist = node.child_by_field_name("parameters")
    if plist is None:
        return ""
    out: List[str] = []
    for p in plist.named_children:
        if p.type not in ("formal_parameter", "spread_parameter"):
            continue
        tnode = p.child_by_field_name("type")
        raw = _text(tnode, src) if tnode is not None else _text(p, src).split()[0]
        if p.type == "spread_parameter":
            raw += "..."
        out.append(_qualify(raw, imports, package))
    return ",".join(out)


def parse_java_file(path: Path) -> Tuple[List[Dict], Dict[str, Dict]]:
    """Return (methods, classes).

    methods: [{method, lines, body, kind}]  -- every declaration in the file
    classes: {fqcn: {"extends": fqcn|None, "implements": [fqcn]}}
    """
    src = path.read_bytes()
    tree = _PARSER.parse(src)
    root = tree.root_node

    package = ""
    for n in root.children:
        if n.type == "package_declaration":
            package = _text(n, src).replace("package", "").replace(";", "").strip()
            break
    imports = _collect_imports(root, src)

    methods: List[Dict] = []
    classes: Dict[str, Dict] = {}

    def line_range(n) -> str:
        return f"{n.start_point[0] + 1}-{n.end_point[0] + 1}"

    def visit(node, outer: str) -> None:
        for child in node.named_children:
            t = child.type
            if t in ("class_declaration", "interface_declaration",
                     "enum_declaration", "record_declaration"):
                nm = child.child_by_field_name("name")
                if nm is None:
                    continue
                simple = _text(nm, src)
                # nested classes use the callgraph's Outer$Inner form
                fq = f"{outer}${simple}" if outer else (
                    f"{package}.{simple}" if package else simple)
                sup = child.child_by_field_name("superclass")
                ifaces = child.child_by_field_name("interfaces")
                classes[fq] = {
                    "extends": _qualify(
                        _text(sup, src).replace("extends", "").strip(),
                        imports, package) if sup is not None else None,
                    "implements": [
                        _qualify(x, imports, package)
                        for x in (_text(ifaces, src)
                                  .replace("implements", "").split(","))
                        if x.strip()
                    ] if ifaces is not None else [],
                }
                body = child.child_by_field_name("body")
                if body is not None:
                    visit(body, fq)
                continue

            if t == "method_declaration":
                nm = child.child_by_field_name("name")
                if nm is None or not outer:
                    continue
                methods.append({
                    "method": f"{outer}:{_text(nm, src)}"
                              f"({_params(child, src, imports, package)})",
                    "lines": line_range(child),
                    "body": _text(child, src),
                    "kind": "method",
                })
            elif t == "constructor_declaration":
                if not outer:
                    continue
                methods.append({
                    "method": f"{outer}:<init>"
                              f"({_params(child, src, imports, package)})",
                    "lines": line_range(child),
                    "body": _text(child, src),
                    "kind": "constructor",
                })
            elif t == "static_initializer":
                if not outer:
                    continue
                methods.append({
                    "method": f"{outer}:<clinit>()",
                    "lines": line_range(child),
                    "body": _text(child, src),
                    "kind": "static_init",
                })
            else:
                visit(child, outer)

    visit(root, "")
    return methods, classes


if __name__ == "__main__":
    import sys, json
    ms, cs = parse_java_file(Path(sys.argv[1]))
    print(json.dumps({"methods": ms, "classes": cs}, indent=1)[:4000])
