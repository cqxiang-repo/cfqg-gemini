"""DAG admission with conservative identity and weighted provenance paths."""
from dataclasses import asdict, dataclass, replace
from heapq import heappop, heappush
import re
from types import SimpleNamespace
from unicodedata import normalize

from .analysis import qualified_state
from .schema import names


NODE_KINDS = {"situation", "state"}
EPISODE = "contextual_episode"
FOCAL_TAIL = {"xAttr", "xReact", "xWant", "xIntent", "oReact", "oWant"}
EARLIER = {"isAfter", "xNeed", "xReason"}
LATER = {"isBefore", "Causes", "xEffect", "oEffect"}


def numeric_values(text):
    return set(re.findall(r"\d+(?:[.,]\d+)*", text))


def text_key(text):
    # Preserve role capitalization, modality, negation, and meaningful punctuation.
    return " ".join(normalize("NFKC", text).split()).removesuffix(".")


@dataclass(frozen=True)
class Node:
    id: str
    text: str
    kind: str
    x: str | None
    others: tuple[str, ...]
    depth: int
    origin: str
    epistemic_status: str
    step: int
    context: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class EntityAnchor:
    id: str
    source_node_id: str
    mention_text: str
    span: tuple[int, int]
    source_ref: str
    epistemic_status: str
    entity_subkind: str | None = None


@dataclass(frozen=True)
class ExplorationAnchor:
    ref: str
    node: Node
    relation: str
    focus_text: str | None = None
    assumptions: tuple[str, ...] = ()
    entity: EntityAnchor | None = None

    @property
    def key(self):
        context = {text_key(text) for _, text in self.node.context}
        context.update(text_key(text) for text in self.assumptions)
        return self.ref, text_key(self.focus_text or ""), self.relation, tuple(sorted(context))

    def provenance(self):
        return dict(anchor_ref=self.ref, focus_text=self.focus_text, assumptions=list(self.assumptions),
                    source_kind=self.node.kind,
                    reading_status="proposed_reading" if self.focus_text else "source_text")


class Rejected(ValueError):
    def __init__(self, code, reason):
        super().__init__(reason)
        self.code = code


class Graph:
    def __init__(self, registry, max_depth):
        self.registry, self.max_depth = registry, max_depth
        self.nodes, self.edges, self.slots = {}, {}, {}
        self.entity_anchors, self._mention_spans = {}, {}
        self._keys, self._forms, self._edge_keys, self._children, self._routes = {}, set(), set(), {}, {}
        self._slot_keys = set()

    @staticmethod
    def key(draft, status, context):
        return (text_key(draft.text), draft.kind, draft.x, tuple(sorted(draft.others)), status,
                tuple((source, text_key(condition)) for source, condition in context))

    def _create(self, draft, step, depth, origin, status, context):
        node = Node(f"N{len(self.nodes)}", draft.text, draft.kind, draft.x, tuple(draft.others),
                    depth, origin, status, step, context)
        self.nodes[node.id] = node
        self._children[node.id] = []
        self._keys[self.key(draft, status, context)] = node.id
        self._forms.add(text_key(draft.text))
        return node

    def add_root(self, draft):
        node = self._create(draft, 0, 0, "claim", "claim_asserted", ())
        self._routes[node.id] = ()
        return node

    def eligibility(self, node, name):
        relation = self.registry.by_name.get(name)
        if relation is None:
            return "unknown_relation"
        if relation["output_mode"] != "proposition":
            return "filler_only"
        if node.depth >= self.max_depth:
            return "max_depth"
        if node.kind not in relation["input_kinds"]:
            return "head_kind"
        if not self.registry.eligible(
            SimpleNamespace(kind=node.kind, atomic_depth=node.depth, entity_subkind=None,
                            roles={"x": node.x or "unknown", "others": node.others}), relation, self.max_depth
        ):
            return "head_roles_or_scope"
        if not NODE_KINDS.intersection(self.registry.target_kinds(name)):
            return "tail_kind"
        return None

    def legal_relations(self, node_id):
        return [name for name in sorted(self.registry.by_name) if self.eligibility(self.nodes[node_id], name) is None]

    def register_mention(self, node_id, source_ref, mention_text, subkind=None):
        node = self.nodes.get(node_id)
        if node is None:
            raise ValueError("unknown mention source node")
        if source_ref != node_id:
            slot = self.slots.get(source_ref)
            if (not slot or slot["node_id"] != node_id or slot["fill_status"] != "filled"
                    or text_key(slot["value"] or "") != text_key(mention_text)):
                raise ValueError("mention FE must be filled with the cited text")
        mention_text = mention_text.strip()
        if not mention_text:
            raise ValueError("mention must have literal source text")
        left = r"(?<!\w)" if mention_text[0].isalnum() else ""
        right = r"(?!\w)" if mention_text[-1].isalnum() else ""
        match = re.search(left + re.escape(mention_text) + right, node.text, re.I)
        if not match:
            raise ValueError("mention is absent from the source node text")
        kinds = {kind for r in self.registry.by_name.values() for kind in r.get("entity_subkinds") or []}
        if subkind is not None and subkind not in kinds:
            raise ValueError("unknown entity subkind")
        key = node_id, match.span()
        anchor_id = self._mention_spans.get(key)
        if anchor_id:
            previous = self.entity_anchors[anchor_id]
            if subkind and previous.entity_subkind is None:
                self.entity_anchors[anchor_id] = replace(previous, entity_subkind=subkind)
            elif subkind is not None and previous.entity_subkind != subkind:
                raise ValueError("mention already has a different entity subkind")
            return self.entity_anchors[anchor_id]
        anchor_id = f"M{len(self.entity_anchors) + 1}"
        anchor = EntityAnchor(anchor_id, node_id, match[0], match.span(), source_ref, node.epistemic_status, subkind)
        self.entity_anchors[anchor_id] = anchor
        self._mention_spans[key] = anchor_id
        return anchor

    def exploration_eligibility(self, anchor, name):
        relation = self.registry.by_name.get(name)
        if relation is None:
            return "unknown_relation"
        if relation["output_mode"] != "proposition":
            return "filler_only"
        if anchor.node.depth >= self.max_depth:
            return "max_depth"
        if relation["category"] == "physical":
            if anchor.entity is None:
                return "entity_anchor_required"
            if relation.get("entity_subkinds") and anchor.entity.entity_subkind not in relation["entity_subkinds"]:
                return "entity_subkind_required"
            return None
        if anchor.entity is not None:
            return "proposition_anchor_required"
        if "x" in relation["requires"] and not anchor.node.x:
            return "head_roles_or_scope"
        if "other" in relation["requires"] and not anchor.node.others:
            return "head_roles_or_scope"
        if not NODE_KINDS.intersection(self.registry.target_kinds(name)):
            return "tail_kind"
        return None

    def subject(self, node, relation):
        requires = self.registry.by_name[relation]["requires"]
        if "other" in requires:
            return node.others[0]
        return node.x if "x" in requires else None

    def _candidate_checks(self, draft, head, claim):
        if numeric_values(draft.text) - numeric_values(claim + "\n" + head.text):
            raise Rejected("unsupported_value", "new numeric value is unsupported by Claim or Head")
        if not text_key(draft.text) or text_key(draft.text) == text_key(head.text):
            raise Rejected("self_copy", "self-copy")

    def admit(self, draft, head, relation, step, claim, *, conditions=(), anchor=None):
        self._candidate_checks(draft, head, claim)
        if draft.kind not in self.registry.target_kinds(relation):
            raise Rejected("tail_kind", "unsupported tail kind for relation")
        subject = self.subject(head, relation)
        if subject and relation != "xNeed" and subject not in draft.roles:
            raise Rejected("role_mismatch", "relation subject is missing from Tail")
        if subject and relation in FOCAL_TAIL and draft.x != subject:
            raise Rejected("role_mismatch", "Tail focus disagrees with the relation subject")
        # Screen explicit head-relative surface markers. Semantic correctness remains unaudited.
        prefix = draft.text.lstrip().casefold()
        if ((relation in EARLIER and re.match(r"^(?:afterward|after the (?:head|current) (?:event|situation))\b", prefix))
                or (relation in LATER and re.match(r"^(?:beforehand|before the (?:head|current) (?:event|situation))\b", prefix))):
            raise Rejected("direction_mismatch", "explicit temporal marker reverses the relation")
        if relation == "Causes" and re.match(r"^(?:as part of\b|one (?:step|component) (?:of|is)\b|a subevent\b)", prefix):
            raise Rejected("direction_mismatch", "Causes requires a consequence, not a constituent")
        inherited = {text_key(text) for _, text in head.context}
        added = {text_key(text): text for text in conditions if text_key(text) not in inherited}
        context = head.context + tuple((head.id, added[key]) for key in sorted(added))
        provenance = anchor.provenance() if anchor else {}
        if anchor:
            provenance["extra_conditions"] = list(added.values())
            if anchor.entity:
                provenance["mention_text"] = anchor.entity.mention_text
        return self._connect(draft, head, relation, step, "hypothetical", context, subject=subject, **provenance)

    def ground(self, draft, head, step, claim):
        self._candidate_checks(draft, head, claim)
        if numeric_values(draft.basis + "\n" + (draft.condition or "")) - numeric_values(claim + "\n" + head.text):
            raise Rejected("unsupported_value", "new numeric value in episode basis or condition")
        if draft.grounding == "claim_conditioned":
            if qualified_state(head.text) or (head.origin == "claim" and qualified_state(claim)):
                raise Rejected("qualified_state", "qualified state requires an explicit episode condition")
            if names(draft.text) - names(head.text):
                raise Rejected("role_mismatch", "new A/B participant requires an explicit episode condition")
        condition = draft.condition
        if head.origin != "claim":
            # A model-generated state cannot directly license a fact about the original claim.
            prerequisite = f"Source state holds: {head.text}"
            condition = f"{prerequisite} And: {condition}" if condition else prerequisite
        context = head.context + ((head.id, condition),) if condition else head.context
        status = "conditional_hypothesis" if condition else "claim_conditioned"
        return self._connect(draft, head, EPISODE, step, status, context,
                             basis=draft.basis, condition=condition)

    def _connect(self, draft, head, relation, step, status, context, **evidence):
        key = self.key(draft, status, context)
        node_id = self._keys.get(key)
        conflict = node_id is None and text_key(draft.text) in self._forms
        # Guard exact ancestor recurrence even if its epistemic label is different.
        if any(self.key(other, status, other.context) == key and self._reaches(other.id, head.id)
               for other in self.nodes.values() if text_key(other.text) == text_key(draft.text)):
            raise Rejected("cycle_rejected", "candidate would return to an ancestor")
        reading = (evidence.get("anchor_ref"), text_key(evidence.get("focus_text") or ""),
                   tuple(sorted({text_key(x) for x in evidence.get("assumptions", [])})))
        edge_key = head.id, relation, node_id, evidence.get("subject"), key[-1], reading
        if node_id is not None and edge_key in self._edge_keys:
            raise Rejected("duplicate_edge", "edge already exists in this context")
        created = node_id is None
        if created:
            episode = relation == EPISODE
            node_id = self._create(draft, step, head.depth + int(not episode),
                                   EPISODE if episode else "expansion", status, context).id
            edge_key = head.id, relation, node_id, evidence.get("subject"), key[-1], reading
        edge_id = f"E{len(self.edges) + 1}"
        edge = dict(id=edge_id, head=head.id, tail=node_id, relation=relation, step=step,
                    **{k: v for k, v in evidence.items() if v is not None})
        self.edges[edge_id] = edge
        self._edge_keys.add(edge_key)
        self._children[head.id].append(edge_id)
        self._update_routes()
        status = "conflicting_candidate" if conflict else ("node_created" if created else "node_reused_edge_added")
        return dict(status=status, node_id=node_id, edge_id=edge_id, created=created, semantic_review="unchecked")

    def _reaches(self, source, target):
        seen, pending = set(), [source]
        while pending:
            node_id = pending.pop()
            if node_id == target:
                return True
            if node_id not in seen:
                seen.add(node_id)
                pending.extend(self.edges[e]["tail"] for e in self._children[node_id])
        return False

    def _update_routes(self):
        """Choose minimal ATOMIC cost, then hops, then numeric edge insertion order."""
        queue = [(0, 0, (), "N0")]
        new_routes = {}
        while queue:
            cost, hops, route, node_id = heappop(queue)
            if node_id in new_routes:
                continue
            new_routes[node_id] = tuple(f"E{order}" for order in route)
            if self.nodes[node_id].depth != cost:
                self.nodes[node_id] = replace(self.nodes[node_id], depth=cost)
            for edge_id in self._children[node_id]:
                edge = self.edges[edge_id]
                if edge["tail"] not in new_routes:
                    heappush(queue, (cost + (edge["relation"] != EPISODE), hops + 1,
                                     (*route, int(edge_id[1:])), edge["tail"]))
        self._routes = new_routes

    def add_slot(self, node_id, slot, step):
        key = node_id, slot["detection"], slot["fe"]
        if key in self._slot_keys:
            return None
        self._slot_keys.add(key)
        slot_id = f"S{len(self.slots) + 1}"
        self.slots[slot_id] = dict(slot, id=slot_id, node_id=node_id, step=step)
        return slot_id

    def local_context(self, node_id):
        """Recent shortest-path edges plus all inherited branch assumptions."""
        lines = []
        for edge_id in self._routes.get(node_id, ())[-2:]:
            edge = self.edges[edge_id]
            parent = self.nodes[edge["head"]]
            lines.append(f"{parent.id}: {parent.text} → {edge['relation']} → {edge['tail']}")
        lines.extend(f"Branch assumption ({source}): {text}" for source, text in self.nodes[node_id].context)
        return "\n".join(lines)

    def route_to(self, node_id):
        return self._routes[node_id]

    def path_nodes(self, edges):
        current = "N0"
        nodes = [current]
        for ref in edges:
            edge = self.edges.get(ref)
            if edge is None or edge["head"] != current:
                raise ValueError("support path must follow consecutive graph edges from N0")
            current = edge["tail"]
            nodes.append(current)
        return nodes

    def new_items(self, since_step):
        result = {key: [item for item in items if item["step"] > since_step]
                  for key, items in self.export().items() if key in {"nodes", "edges", "slots"}}
        result["slots"] = [{k: v for k, v in item.items() if k != "definition"} for item in result["slots"]]
        return result

    def export(self):
        return dict(root_id="N0" if self.nodes else None, nodes=[asdict(n) for n in self.nodes.values()],
                    edges=list(self.edges.values()), slots=list(self.slots.values()))
