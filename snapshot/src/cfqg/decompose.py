from .entities import register_core_fe_entities
from .graph_store import path_text
from .llm_client import LLMError
from .parsers import ParseError, parse_decomposition


def decompose_node(claim, node, graph, llm, prompts, trace, cfg, step):
    if node.kind == "entity":
        node.decomposition_status = "not_applicable"
        return
    if node.decomposition_status != "pending":
        return
    used = trace.totals["calls_by_stage"].get("decomposition", 0)
    if used >= cfg["decomposition"]["max_calls_per_claim"]:
        node.decomposition_status = "skipped_budget"
        trace.event("decomposition_skipped_budget", step=step, node_id=node.id)
        return
    system, user = prompts.render("decomposition", original_claim=claim, predicate=node.predicate or "none", text=node.text,
                                  kind=node.kind, optional_discovery_context="Discovery Context:\n" + path_text(graph.path(node.id)))
    response = None
    try:
        response = llm.call("decomposition", system, user)
        frame, elements = parse_decomposition(response.text)
    except (LLMError, ParseError) as exc:
        node.decomposition_status = "failed"
        trace.event("decomposition_failed", step=step, node_id=node.id, error=str(exc), call_id=response.call_id if response else getattr(exc, "call_id", None))
        return
    node.decomposition_status = "completed"
    graph.decompositions[node.id] = {"frame": frame, "core_fes": elements, "call_id": response.call_id}
    graph.add_slots(node, elements, step)
    register_core_fe_entities(graph, node, elements, step, trace)
    trace.event("decomposition_completed", step=step, node_id=node.id, call_id=response.call_id, frame=frame, core_fes=elements)
