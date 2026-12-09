"""Typed ATOMIC admission, local contexts, and Frame-Guided Decomposition."""
from collections import defaultdict, deque
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from cfqg.registry import Registry
from cfqg.utils import normalize
from .model import pack
from .schema import Action, ClaimDraft, Expansion, Fallback, SlotDraft


ROOT = "N0"


def actors(node):
    return {entity for refs in node["participants"].values() for entity in refs}


def satisfies(spec, node):
    return (set(spec.actor_scope) <= actors(node)
            and set(spec.object_scope) <= set(node["object_refs"]))


class SemanticStore:
    def __init__(self, registry, config, trace):
        self.registry, self.config, self.trace = registry, config, trace
        self.nodes, self.edges, self.slots, self.entities = {}, {}, {}, {}
        self.node_keys, self.edge_keys, self.slot_keys = {}, {}, {}
        self.by_head, self.by_tail, self.by_node = defaultdict(list), defaultdict(list), defaultdict(list)

    def initialize(self, original, claim_id, draft: ClaimDraft):
        proposed = {item.id: item.model_dump() for item in draft.entities}
        if len(proposed) != len(draft.entities):
            raise ValueError("duplicate entity ID")
        # A and B are protocol identities even when the claim names neither actor.
        entities = {}
        for ref, label in (("A", "claimant A"), ("B", "verifier B")):
            explicit = proposed.pop(ref, None)
            if explicit and normalize(explicit["kind"]) not in {"person", "human", "人", "人物"}:
                raise ValueError(f"{ref} is reserved for a person")
            entities[ref] = {"id": ref, "kind": "person", "label": explicit["label"] if explicit else label}
        entities.update(proposed)
        root = draft.root
        roles = root.atomic_roles
        if roles.x is None and roles.others:
            participants = {ref for refs in root.participants.values() for ref in refs}
            if len(roles.others) == len(set(roles.others)) and set(roles.others) <= participants:
                # Other is relative to X. Preserve the participants and make the
                # undefined binding empty rather than inventing a focal actor.
                root = root.model_copy(update={"atomic_roles": roles.model_copy(update={"others": []})})
                self.trace.event("protocol_normalized", stage="analysis", kind="no_focal_atomic_others")
        self.validate_node(root, entities)
        if draft.root.kind == "entity":
            raise ValueError("a supported claim must express a situation or state")
        if not draft.commitments:
            raise ValueError("supported claim lacks a commitment")
        if len({c.id for c in draft.commitments}) != len(draft.commitments):
            raise ValueError("duplicate commitment draft ID")
        if any(item.source_span not in original for item in draft.commitments):
            raise ValueError("commitment source_span must be a literal substring")
        state = draft.model_dump(exclude={"root", "entities", "commitments"})
        state.update(claim_id=claim_id, original_claim=original, root_id=ROOT, situation_id="s0",
                     entities=entities,
                     commitments=[{"id": f"c{i}", "text": c.text, "source_span": c.source_span}
                                  for i, c in enumerate(draft.commitments, 1)])
        self.entities = entities
        self.insert_node(root, 0, None)
        return state

    def validate_node(self, draft, entities=None):
        entities = self.entities if entities is None else entities
        groups = [*draft.participants.values(), draft.object_refs]
        if any(len(set(group)) != len(group) for group in groups):
            raise ValueError("duplicated role/object binding")
        if any(not refs for refs in draft.participants.values()):
            raise ValueError("empty participant binding")
        if any(ref not in entities for group in groups for ref in group):
            raise ValueError("unknown entity binding")
        participants = {ref for refs in draft.participants.values() for ref in refs}
        roles = draft.atomic_roles
        assigned = [*roles.others, *([roles.x] if roles.x else [])]
        if not set(assigned) <= participants:
            raise ValueError("ATOMIC roles must reference declared participants of this node")
        if len(assigned) != len(set(assigned)):
            raise ValueError("ATOMIC X and Other bindings must be distinct")
        if roles.others and not roles.x:
            raise ValueError("ATOMIC Other requires an explicit X to contrast with")

    def insert_node(self, draft, depth, action_id):
        key = (normalize(draft.text), draft.kind, "s0",
               tuple(sorted((role, tuple(sorted(ids))) for role, ids in draft.participants.items())),
               tuple(sorted(draft.object_refs)), draft.atomic_roles.x, tuple(sorted(draft.atomic_roles.others)))
        if key not in self.node_keys:
            node_id = f"N{len(self.nodes)}"
            self.node_keys[key] = node_id
            self.nodes[node_id] = dict(draft.model_dump(exclude={"relation_subjects"}), id=node_id, situation_id="s0",
                                       depth=depth, created_step=self.trace.step,
                                       epistemic_status="hypothetical" if action_id else "claim_asserted",
                                       source_action_ids=[])
        node = self.nodes[self.node_keys[key]]
        if action_id and action_id not in node["source_action_ids"]:
            node["source_action_ids"].append(action_id)
        return node

    def insert_edge(self, head, tail, relation, action_id, subjects=()):
        bindings = tuple(sorted(set(subjects)))
        key = (head, relation, tail, bindings)
        if key not in self.edge_keys:
            edge_id = f"E{len(self.edges) + 1}"
            self.edge_keys[key] = edge_id
            self.edges[edge_id] = dict(id=edge_id, head=head, tail=tail, relation=relation,
                                       created_step=self.trace.step, source_action_ids=[], relation_subjects=list(bindings))
            self.by_head[head].append(edge_id)
            self.by_tail[tail].append(edge_id)
        edge = self.edges[self.edge_keys[key]]
        if action_id not in edge["source_action_ids"]:
            edge["source_action_ids"].append(action_id)
        return edge

    def node(self, node_id):
        return self.nodes[node_id]

    def outgoing(self, node_id, relation=None):
        return self.links(self.by_head.get(node_id, ()), relation)

    def incoming(self, node_id, relation=None):
        return self.links(self.by_tail.get(node_id, ()), relation)

    def links(self, ids, relation):
        return [self.edges[e] for e in ids if relation is None or self.edges[e]["relation"] == relation]

    def lookup(self, ref):
        return self.nodes.get(ref) or self.edges.get(ref) or self.slots.get(ref)

    def update_depths(self, head, tail):
        queue = deque([(head, tail)])
        while queue:
            source, target = queue.popleft()
            depth = self.nodes[source]["depth"] + 1
            if depth < self.nodes[target]["depth"]:
                self.nodes[target]["depth"] = depth
                queue.extend((target, edge["tail"]) for edge in self.outgoing(target))

    def local_context(self, node_id, include_slots=True):
        current = node_id
        reverse_path = []
        while current != ROOT:
            depth = self.nodes[current]["depth"]
            options = [edge for edge in self.incoming(current)
                       if self.nodes[edge["head"]]["depth"] == depth - 1]
            if not options:
                break
            edge = min(options, key=lambda item: (item["head"], item["relation"], item["id"]))
            reverse_path.append(edge)
            current = edge["head"]
        path = list(reversed(reverse_path))
        ids = list(dict.fromkeys([ROOT, *(edge["head"] for edge in path), node_id]))
        relevant = set().union(*(actors(self.nodes[node]) | set(self.nodes[node]["object_refs"]) for node in ids))
        return {"nodes": [self.nodes[node] for node in ids], "edges": path,
                "slots": [self.slots[s] for s in self.by_node[node_id]] if include_slots else [],
                "entities": [self.entities[ref] for ref in sorted(relevant)]}

    def legal_specs(self, node_id):
        node = self.nodes[node_id]
        if node["kind"] == "entity":
            return []
        legacy_node = SimpleNamespace(kind=node["kind"], atomic_depth=node["depth"], entity_subkind=None,
                                      roles=self.registry_roles(node))
        return [Action(node_id=node_id, operator="fgd"),
                *(Action(node_id=node_id, operator="expand", relation=name)
                  for name, rel in sorted(self.registry.by_name.items())
                  if self.registry.eligible(legacy_node, rel, self.config.search.max_depth)
                  and set(self.registry.target_kinds(name)) - {"entity"})]

    @staticmethod
    def registry_roles(node):
        roles = node["atomic_roles"]
        return {"x": roles["x"] or "unknown", "others": roles["others"]}

    def validate_action(self, spec, visible=None):
        if spec.node_id not in self.nodes or (visible is not None and spec.node_id not in visible):
            raise ValueError("unknown or invisible action anchor")
        if spec.operator == "fgd" and (spec.relation is not None or spec.actor_scope or spec.object_scope):
            raise ValueError("FGD does not accept relation or scope")
        if spec.base_key not in {allowed.base_key for allowed in self.legal_specs(spec.node_id)}:
            raise ValueError("registry does not allow this action")
        known_actors = {ref for node in self.nodes.values() for ref in actors(node)}
        if any(ref not in self.entities or (ref not in known_actors and
               self.entities[ref]["kind"] not in {"person", "animal", "organization", "group"})
               for ref in spec.actor_scope):
            raise ValueError("actor scope requires declared actor IDs")
        if any(ref not in self.entities or self.entities[ref]["kind"] == "person" for ref in spec.object_scope):
            raise ValueError("object scope requires existing object IDs")
        return Action(node_id=spec.node_id, operator=spec.operator, relation=spec.relation,
                      actor_scope=spec.key[-2], object_scope=spec.key[-1])

    def add_result(self, execution, raw, status, call_ids):
        spec, action_id = execution.spec, execution.id
        result = {"action_id": action_id, "result_id": action_id, "status": status, "node_ids": [],
                  "edge_ids": [], "slot_ids": [], "model_call_ids": call_ids, "error": None}
        if status not in {"ok", "empty"}:
            result["error"] = f"{spec.operator} returned {status}"
            return result
        invalid = False
        anchor = self.node(spec.node_id)
        limit = (self.config.search.max_expansion_candidates if spec.operator == "expand"
                 else self.config.search.max_slots_per_fgd)
        if len(raw) > limit:
            self.trace.event("input_truncated", stage=spec.operator, action_id=action_id, dropped=len(raw) - limit)
        for item in raw[:limit]:
            try:
                if spec.operator == "fgd":
                    self.add_slot(item, spec, action_id, result)
                else:
                    self.admit(item, anchor, spec, action_id, result)
            except ValueError as exc:
                invalid = True
                self.trace.reject(spec.operator, exc, action_id=action_id)
        for key in ("slot_ids", "node_ids", "edge_ids"):
            result[key] = list(dict.fromkeys(result[key]))
        if not result_refs(result):
            result["status"] = "invalid" if invalid else "empty"
            if invalid:
                result["error"] = "all semantic candidates failed admission"
        return result

    def admit(self, item, anchor, spec, action_id, result):
        self.validate_node(item)
        if item.kind == "entity" or item.kind not in self.registry.target_kinds(spec.relation):
            raise ValueError("unsupported candidate kind for relation")
        if normalize(item.text) == normalize(anchor["text"]):
            raise ValueError("self-copy candidate")
        if not satisfies(spec, item.model_dump()):
            raise ValueError("explicit scope binding is absent")
        head_roles = self.registry_roles(anchor)
        requires = self.registry.by_name[spec.relation]["requires"]
        subjects = set(item.relation_subjects)
        if len(subjects) != len(item.relation_subjects):
            raise ValueError("duplicate relation subject")
        if "other" in requires:
            if not subjects or not subjects <= set(head_roles["others"]):
                raise ValueError("relation subject must be a Head Other")
        elif "x" in requires:
            if head_roles["x"] == "unknown" or subjects != {head_roles["x"]}:
                raise ValueError("relation subject must be Head X")
        elif subjects:
            raise ValueError("relation has no distinguished subject")
        if spec.relation != "xNeed" and not subjects <= actors(item.model_dump()):
            raise ValueError("affected or experiencing relation subject must participate in Tail")
        node = self.insert_node(item, anchor["depth"] + 1, action_id)
        edge = self.insert_edge(anchor["id"], node["id"], spec.relation, action_id, subjects)
        self.update_depths(anchor["id"], node["id"])
        result["node_ids"].append(node["id"])
        result["edge_ids"].append(edge["id"])

    def add_slot(self, item, spec, action_id, result):
        item = dict(item, meaning=item["meaning"][:self.config.output.max_field_chars])
        SlotDraft.model_validate({key: item[key] for key in ("bound_refs", "meaning")})
        if not set(item["bound_refs"]) <= self.entities.keys():
            raise ValueError("unknown slot binding")
        key = (spec.node_id, item["frame_id"], item["fe_name"], normalize(item["meaning"]),
               tuple(sorted(set(item["bound_refs"]))), item["source"])
        if key not in self.slot_keys:
            slot_id = f"S{len(self.slots) + 1}"
            self.slot_keys[key] = slot_id
            self.slots[slot_id] = dict(item, id=slot_id, node_id=spec.node_id, source_action_id=action_id)
            self.by_node[spec.node_id].append(slot_id)
        result["slot_ids"].append(self.slot_keys[key])

    def export(self):
        return {"schema_version": "0.3", "root_id": ROOT if self.nodes else None,
                "entities": list(self.entities.values()), "nodes": list(self.nodes.values()),
                "edges": list(self.edges.values()), "slots": list(self.slots.values())}


def result_refs(result):
    return [*result["node_ids"], *result["edge_ids"], *result["slot_ids"]]


class SemanticOperators:
    def __init__(self, graph, local=None):
        self.graph, self.local = graph, local

    def available(self, spec):
        return spec.operator == "expand" or self.local is not None or self.graph.config.fgd.fallback_enabled

    def affordable(self, spec, call, ledger, reserve):
        if spec.operator == "fgd" and self.local is not None:
            return ledger.can(**reserve)
        return self.available(spec) and ledger.can(call, **reserve)

    def prepare(self, spec, claim):
        graph = self.graph
        context = graph.local_context(spec.node_id, include_slots=False)
        # Model requests contain stable structure only. New provenance for an existing node
        # does not invalidate an otherwise identical generator input.
        for name in ("nodes", "edges"):
            context[name] = [{k: v for k, v in item.items()
                              if k not in {"source_action_ids", "created_step", "depth"}}
                             for item in context[name]]
        data = {"anchor_id": spec.node_id, "context": context, "claim": claim["original_claim"]}
        if spec.operator == "expand":
            data.update(action=spec.model_dump(mode="json"), relation=graph.registry.by_name[spec.relation],
                        max_candidates=graph.config.search.max_expansion_candidates)
            return pack(graph.config, "expansion", Expansion, data)
        data["max_slots"] = graph.config.search.max_slots_per_fgd
        return pack(graph.config, "fgd_fallback", Fallback, data)

    def execute(self, spec, call, ledger, reserve):
        if spec.operator == "expand":
            draft, ids, status = ledger.ask(call, Expansion, **reserve)
            return draft.candidates if draft else [], ids, status
        if self.local:
            started = perf_counter()
            try:
                slots = self.local(self.graph.node(spec.node_id), self.graph.entities)
                if slots:
                    return slots, [], "ok"
                self.graph.trace.event("fgd_fallback_needed", node_id=spec.node_id, reason="no usable local FE")
            except (OSError, LookupError, ValueError, RuntimeError, TypeError, AttributeError, IndexError) as exc:
                self.graph.trace.reject("fgd_local", exc, node_id=spec.node_id)
            finally:
                self.graph.trace.event("local_inference", node_id=spec.node_id,
                                       elapsed_seconds=perf_counter() - started)
        if not self.graph.config.fgd.fallback_enabled:
            return [], [], "empty"
        if not ledger.can(call, **reserve):
            self.graph.trace.event("fgd_fallback_skipped", node_id=spec.node_id, reason="budget_exhausted")
            return [], [], "budget_exhausted"
        draft, ids, status = ledger.ask(call, Fallback, **reserve)
        slots = [dict(item.model_dump(), frame_id=None, fe_name=None, source="llm_fallback")
                 for item in draft.slots] if draft else []
        return slots, ids, status


def load_registry(path=None):
    return Registry(path or Path(__file__).resolve().parents[3] / "config" / "atomic_registry_v1_1.json")
