'''
Generate a coverage task for a single Java method.

Requires tree-climber's backend server to be running:
    git clone https://github.com/bstee615/tree-climber
    cd tree-climber
    uv sync
    uv run -m uvicorn tree_climber.viz.app:app --reload --host 0.0.0.0 --port 8000

Usage:
    python covTask.py --method "public int add(int a, int b) { ... }"
    python covTask.py --method "..."  --output my_task.txt
    python covTask.py --method "..."  --server http://localhost:8000

A coverage task asks: given a specific input, which lines are executed?

The line-selection heuristic mirrors the original inspect_execution() logic:
pick the *last non-trivial statement of each basic block*. In tree-climber's
CFG each node is one statement, so a basic block is a maximal linear chain
(one predecessor, one successor). A node is the representative of its block
— and therefore selected — when it is the last node before a branch or join.

Each selected line is annotated with a typed marker that tells the LLM what
CFG role the line plays:

    <-- [CONDITION]   branch point (if / while / for / ?: / switch). Has
                      multiple successors; carries the branches scored in
                      Cobertura's (c)/(d)/(e) fields.
    <-- [RETURN]      method exit. Determines the return value; no branches.
    <-- [BLOCK_END]   last statement before a join point. Not branching,
                      not exiting; just where one basic block ends because
                      the next line is reachable from multiple predecessors.

Selection criteria (mapped to tags):
    ntype == CONDITION                             → CONDITION
    len(successors) > 1 (fans out, not labelled)   → CONDITION
    ntype == RETURN                                → RETURN
    successor has >1 predecessors (join below)     → BLOCK_END

ENTRY and EXIT nodes are always skipped. If multiple CFG nodes share a
source line, the more informative tag wins (CONDITION > RETURN > BLOCK_END).
'''

import argparse
import sys
from pathlib import Path

try:
    import requests
except ImportError:
    print('Error: "requests" is not installed. Run: pip install requests', file=sys.stderr)
    sys.exit(1)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_SERVER = 'http://localhost:8010'
SKIP_NODE_TYPES = {'ENTRY', 'EXIT'}

# ---------------------------------------------------------------------------
# CFG via tree-climber HTTP API
# ---------------------------------------------------------------------------

def fetch_cfg(code: str, server: str) -> dict:
    '''POST to /parse and return the cfg dict on success.'''
    url = f'{server.rstrip("/")}/parse'
    try:
        response = requests.post(
            url,
            json={'source_code': code, 'language': 'java'},
            timeout=10,
        )
        response.raise_for_status()
    except requests.ConnectionError:
        print(
            f'Error: could not connect to tree-climber server at {server}.\n'
            'Make sure the server is running:\n'
            '  uv run -m uvicorn tree_climber.viz.app:app --reload --host 0.0.0.0 --port 8001',
            file=sys.stderr,
        )
        sys.exit(1)
    except requests.HTTPError as e:
        #print(f'Error: tree-climber server returned an error: {e}', file=sys.stderr)
        sys.exit(1)

    data = response.json()
    if not data.get('success'):
        #print(f'Error: tree-climber failed to parse: {data.get("error")}', file=sys.stderr)
        sys.exit(1)

    return data.get('cfg') or {}


# ---------------------------------------------------------------------------
# Coverage-line selection
# ---------------------------------------------------------------------------

def _byte_offset_to_line(source: str, offset: int) -> int:
    '''Return 1-indexed line number for a byte offset in source.'''
    return source[:offset].count('\n') + 1


_TAG_PRIORITY = {'CONDITION': 3, 'RETURN': 2, 'BLOCK_END': 1}


def inspect_execution_java(cfg_data: dict, source: str, prefix_lines: int) -> dict[int, str]:
    '''
    Select the last statement of each basic block and tag it with its CFG
    role. Returns {line_number: tag} where tag is one of:
        'CONDITION', 'RETURN', 'BLOCK_END'  (see module docstring).

    ENTRY and EXIT nodes are always skipped.
    prefix_lines: lines added by auto class-wrapping, subtracted from every
                  recovered line number.
    '''
    nodes = cfg_data.get('nodes', {})

    # Predecessor-count map from the graph.
    pred_count = {nid: len(n.get('predecessors', [])) for nid, n in nodes.items()}

    def line_of(node) -> int | None:
        idx = node.get('start_index')
        if idx is None:
            return None
        ln = _byte_offset_to_line(source, idx) - prefix_lines
        return ln if ln >= 1 else None

    line_map: dict[int, str] = {}

    for nid, node in nodes.items():
        ntype = node.get('node_type', '')

        if ntype in SKIP_NODE_TYPES:
            continue

        successors = node.get('successors', [])

        # Pick the most specific tag the node qualifies for. CONDITION wins
        # over RETURN wins over BLOCK_END.
        if ntype == 'CONDITION' or len(successors) > 1:
            tag = 'CONDITION'
        elif ntype == 'RETURN':
            tag = 'RETURN'
        elif any(pred_count.get(str(s), 0) > 1 for s in successors):
            tag = 'BLOCK_END'
        else:
            continue  # node does not end a basic block

        ln = line_of(node)
        if ln is None:
            continue

        # If two CFG nodes land on the same source line, keep the higher-
        # priority tag.
        existing = line_map.get(ln)
        if existing is None or _TAG_PRIORITY[tag] > _TAG_PRIORITY[existing]:
            line_map[ln] = tag

    return line_map


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def format_coverage_task(code: str, coverage_map: dict[int, str]) -> str:
    source_lines = code.splitlines()
    annotated = []
    for i, line in enumerate(source_lines, start=1):
        tag = coverage_map.get(i)
        marker = f'  <-- [{tag}]' if tag else ''
        annotated.append(f'{i:4d} | {line}{marker}')
    return '\n'.join(annotated)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Generate a coverage task for a Java method.'
    )
    parser.add_argument(
        '--method', '-m',
        default=None,
        help='Java method definition as a plain string. Reads from stdin if omitted.'
    )
    parser.add_argument(
        '--output', '-o',
        default='coverage_task.txt',
        help='Output .txt file path (default: coverage_task.txt).'
    )
    parser.add_argument(
        '--server', '-s',
        default=DEFAULT_SERVER,
        help=f'tree-climber server URL (default: {DEFAULT_SERVER}).'
    )
    args = parser.parse_args()

    # Read method source
    if args.method:
        code = args.method
    else:
        print('Paste the Java method and press Ctrl+D when done:')
        code = sys.stdin.read()

    if not code.strip():
        print('Error: no method source provided.', file=sys.stderr)
        sys.exit(1)

    # tree-climber requires a full class definition.
    # Wrap bare methods automatically and track the added line offset.
    if not code.strip().startswith('class '):
        prefix       = 'class _Wrapper {\n'
        submit_code  = prefix + code + '\n}'
        prefix_lines = 1
    else:
        submit_code  = code
        prefix_lines = 0

    # Fetch CFG and analyse
    cfg_data = fetch_cfg(submit_code, args.server)
    coverage_map = inspect_execution_java(cfg_data, submit_code, prefix_lines)

    if not coverage_map:
        print('Warning: no coverage lines found. Check that the input is a valid Java method.')

    # Write result annotated against the original unwrapped code
    out_path = Path(args.output)
    task_text = format_coverage_task(code, coverage_map)
    out_path.write_text(task_text)
    print(f'Coverage task written to: {out_path}')


if __name__ == '__main__':
    main()