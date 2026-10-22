from typing import List, Dict, Any, TypedDict, Optional


class AnalysisState(TypedDict):
    """State object passed through the graph"""

    # Configuration
    callgraph_json: str
    output_dir: str
    max_iterations: int
    test_name: str
    test_definition: str
    project_name: str
    bug_number: str
    mutation_id: Optional[str]
    mutation_ids_path: str
    mutation_coverage_path: str

    # When True, the LLM is fed the WHOLE method body (numbered, no CFG markers)
    # instead of the tree-climber CFG-annotated coverage task. This is the
    # ablation baseline: whole-method reasoning vs. CFG-guided reasoning. Default
    # (False) keeps the CFG-annotated behaviour and is the project's main mode.
    full_method_body: bool

    # Data loaded from disk
    callgraph: Dict[str, Any]

    # Analysis state
    iteration: int
    current_understanding: str
    lines_to_execute: List[str]
    method_coverage: Dict[str, List[str]]
    needs_line_coverage: bool
    tool_requests: List[Dict[str, Any]]  # Current iteration tool requests

    # Tool execution tracking
    tool_history: List[Dict[str, Any]]  # Manually managed list (no auto-append)
    pending_methods: List[str]  # Stack of fetched canonical sigs awaiting a COVERAGE block

    # Method names the LLM requested that returned no fetchable body — either
    # "No method body found" (truly missing) or "it is built-in method" (JDK/
    # framework). Accumulated across iterations and shown in the user prompt so
    # the model stops re-requesting dead methods. Declared here (not just set in
    # a node) so LangGraph propagates it — see the trajectory note below.
    nonexistent_methods: List[str]

    # LLM interaction
    messages: List[Any]  # Chat history (managed manually)
    llm_response: str  # Current LLM response

    # Return value tracking: {method_name: latest_return_value}.
    # Last-write wins — a later RETURN: line for the same method overwrites the
    # earlier one so the LLM can revise an initial sloppy answer (e.g. 'Date' →
    # 'java.util.Date'). Empirically the second emission is almost always the
    # better one.
    method_return_values: Dict[str, str]

    # Trajectory recording (trajectory_writer.py). MUST be declared here:
    # LangGraph only propagates channels present in this TypedDict, so a key
    # merely set with state[...] = ... inside a node is dropped before the next
    # node runs — which silently produced 1626 zero-step trajectories.
    trajectory: List[Dict[str, Any]]
    _traj_sampling: Dict[str, Any]

    # Failure-reason mode: the model's final FAILURE block, if it emitted one.
    failure_prediction: Optional[Dict[str, Any]]

    # Fault-localization mode: JUnit stack trace of the failing test (input),
    # and the model's ranked top-5 suspicious methods (output).
    stack_trace: str
    suspects_prediction: Optional[Dict[str, Any]]

    # Status
    done: bool
    done_rejection_reason: Optional[str]
    error: str
