"""
mistral_format_audit.py — scan experiment logs, extract ONLY the LLM responses
(the text after '📬 Response preview:'), and categorize every coverage block the
model emitted by whether the production parser (_parse_method_coverage in
graph_nodes.py) can read it — and if not, WHY.

The parser's gates:
  - header: ^\\s*COVERAGE:  (line start, case-sensitive, no markdown prefix)
  - a./b./c./d. lines whose payload is a pure int list (any non-int -> block dropped)

Run:  python mistral_format_audit.py [glob ...]   (default: all *Ministral* logs)
"""

from __future__ import annotations

import glob
import re
import sys
from collections import Counter, defaultdict

# ---- response extraction --------------------------------------------------
RESP_MARK = "📬 Response preview:"
CONTROL = re.compile(
    r'^(📨|📬|📊|🚀|🔧|📥|✓|⚠|\[ITERATION|Calling LLM|Parsed coverage|'
    r'Popped |No tool|Iterations:|Tool calls:|Execution path|'
    r'ANALYSIS COMPLETE|SUCCESS!|={10,})'
)


def iter_responses(path):
    """Yield each LLM response (string) from one log file."""
    buf, in_resp = [], False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if in_resp:
                if CONTROL.match(line):
                    yield "\n".join(buf)
                    buf, in_resp = [], False
                    # fallthrough: this control line might also start nothing
                else:
                    buf.append(line)
                    continue
            idx = line.find(RESP_MARK)
            if idx != -1:
                in_resp = True
                buf = [line[idx + len(RESP_MARK):].lstrip()]
    if in_resp:
        yield "\n".join(buf)


# ---- parser mirror --------------------------------------------------------
STRICT_HEADER = re.compile(r'^[ \t]*COVERAGE:\s*\S', re.MULTILINE)


def _ints_after(block, letter):
    m = re.search(rf'^\s*{letter}\.\s*(.*?)\s*$', block, re.MULTILINE | re.IGNORECASE)
    if not m:
        return None
    payload = m.group(1).strip()
    if not payload:
        return []
    out = []
    for p in re.split(r'[,\s]+', payload):
        if not p:
            continue
        try:
            out.append(int(p))
        except ValueError:
            return None
    return out


def strict_block_ok(block):
    a = _ints_after(block, 'a')
    b = _ints_after(block, 'b')
    c = _ints_after(block, 'c')
    d = _ints_after(block, 'd')
    if a is None or b is None or c is None or d is None:
        return False
    return min(len(a), len(b), len(c), len(d)) > 0


# ---- loose detector: any line that is a coverage header in any form -------
LOOSE_HEADER = re.compile(r'^[ \t>*#`\-\.\)\d]*coverage\b', re.IGNORECASE)


def header_variant(line):
    """Why the strict header regex misses this coverage header line."""
    if "`" in line:
        return "fenced (backticks)"
    if re.match(r'^[ \t]*#+', line):
        return "markdown heading (#)"
    if re.match(r'^[ \t]*\*', line) or "**COVERAGE" in line or "**Coverage" in line.title():
        return "bold (**)"
    if re.match(r'^[ \t]*[-*+]\s', line):
        return "list item (- )"
    if re.match(r'^[ \t]*\d+[.\)]\s', line):
        return "numbered list (1. )"
    # case-sensitive 'COVERAGE:' absent but a coverage word present
    if not re.search(r'COVERAGE:', line):
        if re.search(r'\bCOVERAGE\b(?!:)', line):
            return "keyword variant / no colon (COVERAGE <x>)"
        if re.search(r'coverage:', line, re.IGNORECASE):
            return "case mismatch (Coverage:/coverage:)"
        return "no colon / other"
    # 'COVERAGE:' present but not at line start
    return "inline (COVERAGE: mid-line)"


def field_variant(block):
    """Why a strict-header block still fails the a-d gate."""
    def has(pat):
        return re.search(pat, block, re.MULTILINE | re.IGNORECASE)
    # alternate markers
    if has(r'^\s*a\)') or has(r'^\s*\(a\)'):
        return "fields use 'a)' not 'a.'"
    if has(r'^\s*\*+\s*a\.') or has(r'^\s*[-*+]\s+a\.'):
        return "fields bold/bulleted"
    if not has(r'^\s*a\.'):
        return "no a./b./c./d. markers (prose or table)"
    # a. exists but didn't parse as ints
    if _ints_after(block, 'a') is None:
        return "a-d payload has non-int tokens"
    # a present & int, but some of b/c/d missing
    return "b/c/d missing or non-int"


def main():
    patterns = sys.argv[1:] or ["**/experiment_log_*Ministral*.txt"]
    files = []
    for p in patterns:
        files += glob.glob(p, recursive=True)
    files = sorted(set(files))
    print(f"scanning {len(files)} logs ...")

    blocks = 0
    parsed_ok = 0
    cat = Counter()
    examples = defaultdict(list)
    nfiles = 0
    for fp in files:
        nfiles += 1
        if nfiles % 500 == 0:
            print(f"  [{nfiles}/{len(files)}] blocks={blocks} parsed={parsed_ok}")
        for resp in iter_responses(fp):
            # find every coverage header (loose) line by line
            # A real coverage block header names a method signature -> has '('.
            hdrs = [(mo.start(), mo.group())
                    for mo in re.finditer(r'^.*coverage\b.*$', resp,
                                          re.MULTILINE | re.IGNORECASE)
                    if LOOSE_HEADER.match(mo.group()) and "(" in mo.group()]
            for j, (pos, line) in enumerate(hdrs):
                blocks += 1
                end = hdrs[j + 1][0] if j + 1 < len(hdrs) else len(resp)
                block = resp[pos:end]
                if STRICT_HEADER.match(line):
                    if strict_block_ok(block):
                        parsed_ok += 1
                        continue
                    c = "FIELD: " + field_variant(block)
                    ex = " ⏎ ".join(block.strip().splitlines()[:7])[:240]
                else:
                    c = "HEADER: " + header_variant(line)
                    ex = line.strip()[:120]
                cat[c] += 1
                if len(examples[c]) < 3:
                    examples[c].append(ex)

    print("\n" + "=" * 72)
    print(f"coverage blocks emitted (loose): {blocks}")
    print(f"parsed OK by production parser : {parsed_ok}  ({100*parsed_ok/max(blocks,1):.1f}%)")
    lost = blocks - parsed_ok
    print(f"UNPARSED (parser can't access) : {lost}  ({100*lost/max(blocks,1):.1f}%)")
    print("=" * 72)
    print("breakdown of unparsed blocks by format:")
    for c, n in cat.most_common():
        print(f"  {n:6d}  ({100*n/max(lost,1):5.1f}%)  {c}")
        for ex in examples[c]:
            print(f"            e.g. {ex!r}")


if __name__ == "__main__":
    main()
