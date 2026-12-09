from .parsers import parse_families


def global_cluster(claim, candidates, evaluations, cfg, llm, prompts, trace):
    evaluations = {e.candidate_id: e for e in evaluations}
    valid = [c for c in candidates if evaluations[c.id].valid]
    if not valid:
        trace.dump("families.json", [])
        return []
    blocks = "\n".join(f"[{c.id}]\ncandidate: {c.text}\naspect: {evaluations[c.id].checkable_aspect}\n[/{c.id}]" for c in valid)
    system, user = prompts.render("family", original_claim=claim, valid_candidate_blocks=blocks)
    if len(system) + len(user) > cfg["family"]["max_input_characters"]:
        trace.event("family_failed", reason="batch_too_large", input_characters=len(system) + len(user))
        raise ValueError("batch_too_large: global Family input exceeds configured max_input_characters; no silent chunking")
    response = llm.call("family", system, user)
    normalizations = []
    families = parse_families(response.text, [c.id for c in valid], normalizations)
    if normalizations:
        trace.event("family_order_normalized", call_id=response.call_id, normalizations=normalizations, raw_response_preserved=True)
    trace.dump("families.json", families)
    trace.event("global_family_completed", call_id=response.call_id, families=families)
    return families
