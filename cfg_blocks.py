"""
cfg_blocks.py — resolve a Java method to its tree-climber CFG and categorize the
"coverage block" that owns a given source line.

This is the shared backend for the failure analysis: given a (mutant version,
method signature, source line), it answers two questions:

  1. Which CFG basic-block node owns that line? (the "coverage block")
  2. What syntactic construct is that block?  (for / while / if / switch /
     ternary / return / call / ... )

It reconstructs each method through the EXACT same path the LLM saw during the
experiment — callgraph_tools resolves the body + start line, the single-line
mutation is applied, the body is `.strip()`-ed and wrapped in `class _Wrapper`,
and tree-climber parses it — so the absolute source-line numbers produced here
line up 1:1 with the ground-truth / predicted coverage line numbers.

tree-climber's CFG labels each node with a control-flow ROLE
(ENTRY/EXIT/STATEMENT/LOOP_HEADER/CONDITION/RETURN). We refine that coarse role
into a fine syntactic category using (a) the block's source text and (b) the
branch-condition count carried in the coverage entry itself (a line with >1
condition id is a compound `&&`/`||` predicate). No extra parser dependency is
required; tree-sitter is not installed in this venv.

Resolution caveat: ~23% of ground-truth methods (inner classes such as
`Foo$Bar:baz`, and a few others) have NO body in the callgraph at all — the LLM
could never fetch them, so they are reported as failure_class == 'body_unavailable'
rather than being force-fit into a construct bucket.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import covTask
from callgraph_tools import (
    _apply_mutation,
    _bug_version_from_mutation_id,
    _canonical_sig,
    load_callgraph,
)

# tree-climber roles we never categorize (synthetic boundary nodes).
_SKIP_ROLES = {"ENTRY", "EXIT"}


# ---------------------------------------------------------------------------
# Data carried per CFG node, keyed by absolute source line.
# ---------------------------------------------------------------------------

@dataclass
class NodeInfo:
    """One CFG node, projected onto an absolute source line."""

    role: str                     # tree-climber node_type
    abs_line: int                 # absolute source-file line
    source_line: str              # text of that line in the (mutated) body
    n_successors: int             # out-degree (>1 ⇒ branch/fan-out)
    has_calls: bool               # metadata.function_calls non-empty


# Priority for picking ONE representative node when several map to one line.
# Branch/loop/return nodes win over plain statements; calls beat assignments.
_ROLE_PRIORITY = {
    "CONDITION": 5,
    "LOOP_HEADER": 5,
    "RETURN": 4,
    "STATEMENT": 1,
}


def _role_rank(node: NodeInfo) -> int:
    base = _ROLE_PRIORITY.get(node.role, 0)
    # A statement that fans out or makes a call is more "interesting" than a
    # plain assignment on the same line.
    if base <= 1 and (node.n_successors > 1 or node.has_calls):
        base += 1
    return base


# ---------------------------------------------------------------------------
# Resolver
# ---------------------------------------------------------------------------

@dataclass
class _Resolved:
    final_sig: str
    body: str          # already mutated
    start_line: int


class BlockResolver:
    """Resolve methods to CFGs and categorize lines, with per-method caching."""

    def __init__(self, callgraph_path: str, server: str = covTask.DEFAULT_SERVER):
        self.callgraph = load_callgraph(callgraph_path)
        self.server = server
        # cache: (version, final_sig, mutation_id_norm)
        #     -> ({abs_line: NodeInfo}, {abs_marker_line}, {abs_marker_line: tag}) | None
        # tag is covTask's CFG-role marker: 'CONDITION' / 'RETURN' / 'BLOCK_END'.
        self._cfg_cache: Dict[
            Tuple[str, str, str],
            Optional[Tuple[Dict[int, NodeInfo], Set[int], Dict[int, str]]],
        ] = {}
        # cache: (version, raw_sig, mutation_id_norm) -> _Resolved | None
        self._body_cache: Dict[Tuple[str, str, str], Optional[_Resolved]] = {}
        self._name_only_index: Dict[str, Dict[str, List[str]]] = {}

    # -- body resolution ----------------------------------------------------

    def _version_bodies(self, version: str) -> Dict[str, str]:
        return self.callgraph["method_bodies_by_version"].get(version, {})

    def _version_start_lines(self, version: str) -> Dict[str, int]:
        return self.callgraph["method_start_lines_by_version"].get(version, {})

    def _name_only_lookup(self, version: str, sig: str) -> Optional[str]:
        """Recover a sig whose name (Class:method, params stripped) is unique."""
        idx = self._name_only_index.get(version)
        if idx is None:
            idx = {}
            for k in self._version_bodies(version):
                name = k.split("(", 1)[0].strip().lower()
                idx.setdefault(name, []).append(k)
            self._name_only_index[version] = idx
        name = _canonical_sig(sig).split("(", 1)[0].strip().lower()
        cands = idx.get(name, [])
        return cands[0] if len(cands) == 1 else None

    def resolve_body(
        self, version: str, sig: str, mutation_id: Optional[str]
    ) -> Optional[_Resolved]:
        """Return the mutated body + start line for a GT signature, or None if the
        callgraph has no body for it (inner classes, missing methods, ...)."""
        mut_norm = (mutation_id or "").replace("|", "_")
        key = (version, sig, mut_norm)
        if key in self._body_cache:
            return self._body_cache[key]

        bodies = self._version_bodies(version)
        start_lines = self._version_start_lines(version)
        canon = _canonical_sig(sig)

        final_sig = canon if canon in bodies else self._name_only_lookup(version, sig)
        if not final_sig or final_sig not in bodies:
            self._body_cache[key] = None
            return None

        body = bodies[final_sig]
        start_line = start_lines.get(final_sig, 1)

        mutation = self.callgraph.get("mutations", {}).get(final_sig, {}).get(mut_norm)
        if mutation:
            body = _apply_mutation(
                body, mutation["line"], mutation["original"],
                mutation["mutated"], start_line,
            )

        resolved = _Resolved(final_sig=final_sig, body=body, start_line=start_line)
        self._body_cache[key] = resolved
        return resolved

    # -- CFG parse ----------------------------------------------------------

    def _parse(
        self, version: str, sig: str, mutation_id: Optional[str]
    ) -> Optional[Tuple[Dict[int, NodeInfo], Set[int]]]:
        """Resolve + parse a method once, returning (line_map, marker_lines).

        line_map maps every absolute source line to its representative CFG node
        (used for categorization). marker_lines is covTask's block-END marker
        set in absolute coordinates — exactly the lines the LLM was shown as
        [EXECUTABLE] and predicts from (used to bound expansion). Cached per
        (version, final_sig, mutation_id); None if unresolved/unparsable."""
        resolved = self.resolve_body(version, sig, mutation_id)
        if resolved is None:
            return None

        mut_norm = (mutation_id or "").replace("|", "_")
        cache_key = (version, resolved.final_sig, mut_norm)
        if cache_key in self._cfg_cache:
            return self._cfg_cache[cache_key]

        code = resolved.body.strip()
        if not code.startswith("class "):
            submit_code = "class _Wrapper {\n" + code + "\n}"
            prefix_lines = 1
        else:
            submit_code = code
            prefix_lines = 0

        try:
            cfg = covTask.fetch_cfg(submit_code, self.server)
        except SystemExit:
            # covTask.fetch_cfg sys.exits on connection/parse error.
            self._cfg_cache[cache_key] = None
            return None
        except Exception:
            self._cfg_cache[cache_key] = None
            return None

        body_lines = code.splitlines()
        line_map: Dict[int, NodeInfo] = {}
        for node in (cfg.get("nodes") or {}).values():
            role = node.get("node_type", "")
            if role in _SKIP_ROLES:
                continue
            idx = node.get("start_index")
            if idx is None:
                continue
            body_rel = covTask._byte_offset_to_line(submit_code, idx) - prefix_lines
            if body_rel < 1:
                continue
            abs_line = resolved.start_line + body_rel - 1
            src = body_lines[body_rel - 1].strip() if body_rel - 1 < len(body_lines) else ""
            meta = node.get("metadata") or {}
            info = NodeInfo(
                role=role,
                abs_line=abs_line,
                source_line=src,
                n_successors=len(node.get("successors", []) or []),
                has_calls=bool(meta.get("function_calls")),
            )
            # Keep the highest-priority node when several share a line.
            prev = line_map.get(abs_line)
            if prev is None or _role_rank(info) > _role_rank(prev):
                line_map[abs_line] = info

        # Block markers (same selection covTask shows the LLM), absolute, with
        # their CFG-role tag (CONDITION / RETURN / BLOCK_END).
        try:
            marker_map = covTask.inspect_execution_java(cfg, submit_code, prefix_lines)
        except Exception:
            marker_map = {}
        marker_tags = {
            resolved.start_line + bl - 1: tag for bl, tag in marker_map.items()
        }
        markers = set(marker_tags)

        result = (line_map, markers, marker_tags)
        self._cfg_cache[cache_key] = result
        return result

    def cfg_lines(
        self, version: str, sig: str, mutation_id: Optional[str]
    ) -> Optional[Dict[int, NodeInfo]]:
        """Map absolute source line -> representative CFG NodeInfo (or None)."""
        parsed = self._parse(version, sig, mutation_id)
        return parsed[0] if parsed is not None else None

    def true_markers(
        self, version: str, sig: str, mutation_id: Optional[str]
    ) -> Optional[Set[int]]:
        """covTask's block marker lines (absolute) — the lines the LLM is shown
        as markers and predicts from. None if the body could not be parsed."""
        parsed = self._parse(version, sig, mutation_id)
        return parsed[1] if parsed is not None else None

    def marker_tags(
        self, version: str, sig: str, mutation_id: Optional[str]
    ) -> Optional[Dict[int, str]]:
        """{absolute marker line -> CFG-role tag} where tag is covTask's
        'CONDITION' / 'RETURN' / 'BLOCK_END'. None if the body could not be
        parsed. Same line set as true_markers()."""
        parsed = self._parse(version, sig, mutation_id)
        return parsed[2] if parsed is not None else None

    # -- categorization -----------------------------------------------------

    def categorize_line(
        self,
        version: str,
        sig: str,
        mutation_id: Optional[str],
        abs_line: int,
        cond_ids: Optional[Set[str]] = None,
    ) -> Tuple[str, str]:
        """Return (failure_class, category) for a failing line.

        failure_class:
          'body_unavailable' — no callgraph body (LLM could never fetch it)
          'unmapped_line'    — body parsed but no CFG node owns this line
          'traceable'        — mapped to a CFG block, `category` is the construct
        """
        lines = self.cfg_lines(version, sig, mutation_id)
        if lines is None:
            return ("body_unavailable", "body_unavailable")
        node = lines.get(abs_line)
        if node is None:
            return ("unmapped_line", "unmapped_line")
        return ("traceable", classify_construct(node, cond_ids))


# ---------------------------------------------------------------------------
# Construct classification (pure function — easy to unit-test / swap out)
# ---------------------------------------------------------------------------

_RE_FOR = re.compile(r"\bfor\s*\(")
_RE_WHILE = re.compile(r"\bwhile\s*\(")
_RE_DO = re.compile(r"\bdo\b")
_RE_IF = re.compile(r"\bif\s*\(")
_RE_ELSE_IF = re.compile(r"\belse\s+if\b")
_RE_SWITCH = re.compile(r"\bswitch\s*\(")
_RE_CASE = re.compile(r"\b(case\b|default\s*:)")
_RE_TERNARY = re.compile(r"\?[^:]*:")
_RE_THROW = re.compile(r"\bthrow\b")
_RE_BREAK_CONT = re.compile(r"\b(break|continue)\b")
_RE_TRY = re.compile(r"\b(try|catch|finally)\b")
_RE_ASSIGN = re.compile(r"[^=!<>]=[^=]")


def _loop_kind(src: str) -> str:
    if _RE_FOR.search(src):
        # enhanced-for (for-each) uses a colon and no semicolons in the header.
        header = src[src.find("for"):]
        return "for-each" if (":" in header and ";" not in header) else "for"
    if _RE_WHILE.search(src):
        return "while"
    if _RE_DO.search(src):
        return "do-while"
    return "loop:other"


def classify_construct(node: NodeInfo, cond_ids: Optional[Set[str]] = None) -> str:
    """Map a CFG block node to a fine syntactic category.

    `cond_ids` are the branch condition ids recorded for the line in the
    coverage data (e.g. {'0','1'} for `a && b`). More than one ⇒ compound
    predicate, which we tag explicitly since those are the hardest branch
    cases for the LLM.
    """
    src = node.source_line or ""
    compound = (cond_ids is not None and len(cond_ids) > 1) or bool(
        re.search(r"&&|\|\|", src)
    )

    if node.role == "LOOP_HEADER" or _RE_FOR.search(src) or _RE_WHILE.search(src):
        kind = _loop_kind(src)
        return f"{kind}-compound" if compound else kind

    if node.role == "CONDITION":
        if _RE_SWITCH.search(src):
            base = "switch"
        elif _RE_CASE.search(src):
            base = "switch-case"
        elif _RE_ELSE_IF.search(src):
            base = "else-if"
        elif _RE_IF.search(src):
            base = "if"
        elif _RE_TERNARY.search(src):
            base = "ternary"
        else:
            base = "condition:other"
        return f"{base}-compound" if compound and base not in ("switch", "switch-case") else base

    if node.role == "RETURN":
        return "return"

    # STATEMENT and anything else: refine by source / metadata.
    if _RE_TRY.search(src):
        return "try-catch"
    if _RE_THROW.search(src):
        return "throw"
    if _RE_BREAK_CONT.search(src):
        return "break-continue"
    if _RE_TERNARY.search(src):
        return "ternary"
    if node.has_calls:
        return "method-call"
    if _RE_ASSIGN.search(src):
        return "assignment"
    return "statement:other"
