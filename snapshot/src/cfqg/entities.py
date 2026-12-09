"""Conservative, auditable local entity rules. No private-fact inference."""
import re

from .utils import has_span, normalize

# A small transparent vocabulary, not an open-domain entity classifier.
VOCABULARY = {
    "artifact": {"car", "vehicle", "tent", "paper", "document", "basketball", "bicycle", "bike", "book", "phone", "laptop", "computer", "key", "keys", "game", "汽车", "车", "帐篷", "论文", "篮球", "自行车", "书", "手机", "钥匙"},
    "place": {"school", "classroom", "stadium", "hospital", "restaurant", "学校", "教室", "体育场", "医院", "餐厅"},
    "person": {"teacher", "classmate", "nurse", "doctor", "老师", "同学", "护士", "医生"},
    "animal": {"dog", "cat", "horse", "狗", "猫", "马"},
}
ENTITY_HEADS = sorted(set.union(*VOCABULARY.values()), key=len, reverse=True)
PARTICIPANTS = {"a", "b", "other", "none", "they", "he", "she", "we", "i", "you", "a and b", "b and a", "我", "你", "我们"}


def infer_subkind(text):
    # An exact final noun is required; "car speed" must not become a car.
    cleaned = normalize(text).rstrip(" .。")
    found = set()
    for subkind, words in VOCABULARY.items():
        for word in words:
            if cleaned == word or (cleaned.endswith(" " + word) and has_span(cleaned, word)) or (not word.isascii() and cleaned.endswith(word)):
                found.add(subkind)
    return next(iter(found)) if len(found) == 1 else "unknown"


def explicit_entity_phrase(value):
    cleaned = normalize(value).rstrip(" .。")
    if cleaned in PARTICIPANTS:
        return False
    # Propositions, times and pure attributes are intentionally not made entities.
    if re.search(r"\b(?:is|was|were|felt|wanted|because|after|before|told|said|last|yesterday|tomorrow)\b", cleaned):
        return False
    return infer_subkind(cleaned) != "unknown"


def recover_roles(text):
    # Deliberately small active-clause patterns. Never copy parent roles or infer
    # an actor merely from a sentence-initial participant (passives/quotes differ).
    active = r"borrowed|returned|helped|inspected|unlocked|opened|closed|sent|gave|told|asked|thanked|visited|met|went|played|set up|used|carried|revised|called"
    shared = re.match(rf"^([AB]) and ([AB]) (?:{active})\b", text)
    if shared and shared[1] != shared[2]:
        return {"x": shared[1], "others": [shared[2]]}
    actor = re.match(rf"^([AB]) (?:{active})\b", text)
    if not actor:
        return {"x": "none", "others": []}
    x = actor[1]
    other = "B" if x == "A" else "A"
    direct = re.match(rf"^[AB] (?:helped|told|asked|thanked|visited|met|called) {other}(?!['’]s)\b", text)
    explicit = re.search(rf"\b(?:to|from|with) {other}(?!['’]s)\b", text)
    return {"x": x, "others": [other] if direct or explicit else []}


def register_mentions(graph, parent, mentions, step, trace):
    existing = {normalize(graph.nodes[e.target_id].text) for e in graph.edges if e.source_id == parent.id and e.edge_type == "entity_reference"}
    accepted = []
    for mention in mentions:
        key = normalize(mention)
        if key in existing or key in PARTICIPANTS:
            continue
        if not has_span(parent.text, mention):
            trace.event("entity_warning", node_id=parent.id, mention=mention, reason="not_in_parent_text", step=step)
            continue
        node = graph.add_node(text=mention, kind="entity", entity_subkind=infer_subkind(mention), atomic_depth=parent.atomic_depth,
                              created_at_step=step, creation_ref=f"entity:{parent.id}", decomposition_status="not_applicable")
        graph.add_edge(parent.id, node.id, "entity_reference", "entity_reference", step)
        existing.add(key)
        accepted.append(node.id)
        trace.event("entity_registered", step=step, parent_id=parent.id, node_id=node.id, mention=mention, entity_subkind=node.entity_subkind)
    return accepted


def initial_mentions(text):
    # Capture owner + modifiers + known head without extending beyond the noun.
    heads = "|".join(re.escape(x) for x in ENTITY_HEADS if x.isascii())
    owned = re.compile(r"\b[AB]['’]s\s+(?:[a-zA-Z-]+\s+){0,3}(?:" + heads + r")\b", re.I)
    mentions = [m.group(0) for m in owned.finditer(text)]
    for word in ENTITY_HEADS:
        if has_span(text, word) and not any(has_span(m, word) for m in mentions):
            match = re.search(re.escape(word), text, re.I)
            mentions.append(match.group(0))
    return mentions


def register_initial(graph, parent, trace):
    mentions = initial_mentions(parent.text)
    register_mentions(graph, parent, mentions, 0, trace)
    trace.event("initial_entity_coverage", node_id=parent.id, explicit_mentions=mentions,
                limitation="Conservative local vocabulary/owner-span rules; open-domain recall is not guaranteed.")


def register_core_fe_entities(graph, parent, elements, step, trace):
    mentions = []
    for fe in elements:
        if fe.value and has_span(parent.text, fe.value):
            if explicit_entity_phrase(fe.value):
                mentions.append(fe.value)
            elif normalize(fe.value) not in PARTICIPANTS:
                trace.event("fe_entity_skipped", step=step, node_id=parent.id, role=fe.role, value=fe.value, reason="not_confident_entity_phrase")
    return register_mentions(graph, parent, mentions, step, trace)
