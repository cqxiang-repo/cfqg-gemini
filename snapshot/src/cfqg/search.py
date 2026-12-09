from .admission import hard_admission
from .decompose import decompose_node
from .entities import infer_subkind, recover_roles, register_initial, register_mentions
from .expand import expand_one
from .llm_client import LLMError
from .parsers import ParseError, parse_expansion
from .schema import plain


def state_snapshot(graph, attempted, step, rng, trace):
    return plain({"step": step, "expansion_calls": trace.totals["calls_by_stage"].get("expansion", 0),
                  "decomposition_calls": trace.totals["calls_by_stage"].get("decomposition", 0),
                  "graph": graph.snapshot(), "attempted_actions": sorted(attempted), "rng_state": rng.getstate(), "cumulative_totals": trace.totals})


def search_claim(claim, graph, cfg, registry, llm, prompts, trace, rng):
    for node_id in list(graph.initial_roots):
        node = graph.nodes[node_id]
        if node.kind in {"situation", "state"}:
            register_initial(graph, node, trace)
            decompose_node(claim, node, graph, llm, prompts, trace, cfg, 0)
    attempted, completed_step, stop_reason = set(), 0, "budget_exhausted"
    initial = state_snapshot(graph, attempted, 0, rng, trace)
    trace.dump("graph_initial.json", initial)
    trace.event("initial_state", state=initial)
    trace.checkpoint(0, initial)
    for step in range(1, cfg["search"]["max_expansion_calls"] + 1):
        pool = registry.legal_actions(graph, attempted, cfg["search"]["max_atomic_depth"])
        if not pool:
            stop_reason = "empty_frontier"
            trace.event("search_stopped", step=completed_step, reason=stop_reason)
            break
        action = rng.choice(pool)
        attempted.add(action)
        trace.event("action_selected", step=step, pre_step_action_pool=pool, selected_action=action)
        before = graph.snapshot()
        response, parsed, error = None, None, None
        admission = {"accepted": False, "rejection_reason": None, "sanitized_entity_mentions": [], "warnings": []}
        try:
            response = expand_one(claim, graph, action, registry, llm, prompts)
            parsed = parse_expansion(response.text)
            admission = hard_admission(action, parsed, graph, registry, cfg["search"]["max_atomic_depth"])
        except (LLMError, ParseError) as exc:
            error = str(exc)
            admission["rejection_reason"] = "api_or_format_error: " + error
        if admission["accepted"]:
            parent = graph.nodes[action[0]]
            child = graph.add_node(text=parsed["text"], kind=parsed["kind"], roles=recover_roles(parsed["text"]),
                                   entity_subkind=infer_subkind(parsed["text"]) if parsed["kind"] == "entity" else "unknown",
                                   atomic_depth=parent.atomic_depth + 1, created_at_step=step,
                                   creation_ref=f"step:{step}:{action[0]}:{action[1]}",
                                   decomposition_status="not_applicable" if parsed["kind"] == "entity" else "pending")
            graph.add_edge(parent.id, child.id, action[1], "atomic", step)
            if child.kind in {"situation", "state"}:
                trace.event("new_node_role_recovery", step=step, node_id=child.id, roles=child.roles,
                            limitation="Only explicit locally recognized active clauses receive roles; ambiguous roles remain none.")
                register_mentions(graph, child, admission["sanitized_entity_mentions"], step, trace)
                decompose_node(claim, child, graph, llm, prompts, trace, cfg, step)
        completed_step = step
        state = state_snapshot(graph, attempted, step, rng, trace)
        after = graph.snapshot()
        trace.event("step_completed", step=step, selected_action=action, call_id=response.call_id if response else None,
                    parsed_expansion=parsed, error=error, admission_result=admission,
                    nodes_added=after["nodes"][len(before["nodes"]):], edges_added=after["edges"][len(before["edges"]):],
                    slots_added=after["slots"][len(before["slots"]):], state_after=state)
        if step in cfg["search"]["checkpoints"]:
            trace.checkpoint(step, state)
    final = state_snapshot(graph, attempted, completed_step, rng, trace)
    trace.dump("graph_final.json", final)
    trace.event("search_finished", completed_step=completed_step, stop_reason=stop_reason)
    return final, stop_reason
