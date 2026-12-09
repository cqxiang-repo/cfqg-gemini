from .utils import has_span, normalize


def hard_admission(action, parsed, graph, registry, max_depth):
    source_id, relation_name = action
    source, relation = graph.nodes[source_id], registry.by_name[relation_name]
    result = {"accepted": False, "rejection_reason": None, "sanitized_entity_mentions": [], "warnings": []}
    if not registry.eligible(source, relation, max_depth):
        result["rejection_reason"] = "illegal_action_structure"
    elif parsed["kind"] not in registry.target_kinds(relation_name):
        result["rejection_reason"] = "target_kind_not_allowed"
    elif not parsed["text"].strip() or normalize(parsed["text"]) == normalize(source.text):
        result["rejection_reason"] = "empty_or_identical_target"
    elif parsed["kind"] == "entity" and parsed["entity_mentions"]:
        result["rejection_reason"] = "entity_target_must_have_no_mentions"
    else:
        result["accepted"] = True
        seen = set()
        for mention in parsed["entity_mentions"]:
            key = normalize(mention)
            if key in {"a", "b"} or key in seen:
                continue
            if has_span(parsed["text"], mention):
                result["sanitized_entity_mentions"].append(mention)
                seen.add(key)
            else:
                result["warnings"].append(f"mention_not_in_target:{mention}")
    return result
