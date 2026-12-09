"""The incremental co-exploration entry point over the v0.4 semantic runner."""
from collections import Counter
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Annotated, ClassVar

from pydantic import Field, ValidationError

from cfqg.co_explore_v03.model import estimate
from cfqg.config import load_config
from cfqg.utils import digest, read_json
from .analysis import qualified_state, validate_root
from .frontier import Frontier
from .ideas import Evidence, IdeaPool, Lookup, Mention, ReasoningReply, Suggestion
from .prompts import EXPANSION
from .runner import SemanticRun
from .schema import Budget, Config, FGDConfig, NodeDraft, Note, names
from .semantic import ExplorationAnchor, Rejected, numeric_values


VERSION = "semantic-coexploration-v1-targeted"
ROLE_LEGEND = {"A": "claimant", "B": "verifier"}
ADAPT_CLAIM = (
    'Return one JSON object with text (faithful English), kind ("state" or "situation"), x ("A", "B" or null), '
    'and others (array of "A"/"B"). A is the claimant and B is the addressee. X is a focus, not necessarily A. '
    "Use roles that occur in the text only. Preserve time, negation, uncertainty, hearsay, and extent of participation. "
    "Keep the asserted content alone. Treat supplied background separately. A relation explicitly describing jointly lived "
    "experience can be represented as a situation when faithful. Keep mere properties, bare possession, and negated "
    "or qualified relations as stated. Do not add events or concrete private values; return no other fields."
)
EXPAND = EXPANSION + (
    " Optional conditions array: only assumptions needed for the possible Tail. Do not erase inherited assumptions. "
    "A generic third party is not B. Do not supply ungrounded names or private values. "
    "Keep the local purpose and any suggested Head reading advisory. Preserve the source's negation, modality and "
    "scope of participation. If that reading would contradict or strengthen the source, do not assert it. "
    "For a physical relation use the quoted entity mention as Head and express only a possible generic association. "
    "Never supply its real private identity, address or value. Return no candidates when the link is unsuitable."
)
REASON = (
    "Explore what A could know through actual participation. Treat the claim, supplied background, and all hypotheses "
    "according to their stated status. Unknown FE values are not facts. Cite delivered node, edge or FE IDs. "
    "Ask for a knowledge dimension rather than an unknown private value. Keep every needed condition explicit. "
    'Return JSON with updates and next_action (object or null); optional lookup [{"ref":"N0","offset":0}], mentions and stop_reason. '
    "Update forms: add(hypothesis, need, source_refs); branch(same plus parent_idea_id); "
    "refine(idea_id, new_need, source_refs); no_gain or pause(idea_id, reason); "
    "ready(idea_id, knowledge, firsthand_access, verification, unconfirmed_prerequisites, source_refs). "
    "Use optional extra_conditions for assumptions beyond the cited graph. Hypothetical nodes are evidence of possible "
    "experiences. Do not restate their text as a condition or treat it as fact. Use supporting_path_refs "
    "(arrays of consecutive edge IDs from N0) to disambiguate selected evidence in a multi-parent graph. "
    'Each update includes op. Program assigns H IDs consecutively to new distinct ideas, beginning with H1. '
    "Suggest one action as {anchor_ref, relation, idea_id, purpose, optional focus_text, optional assumptions}. "
    "Use proposition anchors for experiences and registered entity mentions for physical relations. "
    "Register literal entity phrases via mentions[{source_ref,mention_text,entity_subkind}], or defer uncertain subkind. "
    "Use only a delivered node or filled FE as mention source. New distinct mentions receive M1, M2, ... in order. "
    "Select from the action shortlist or actions surfaced by a lookup. Use a short purpose tied to a Need. "
    "Focus is a suggested reading of Head and does not add a fact. "
    "Use null if stopping or retrieving a local reference for the next round. Do not assume B can verify without stating the prerequisite."
)


class CoNodeDraft(NodeDraft):
    conditions: Annotated[list[Note], Field(max_length=4)] = Field(default_factory=list)


class CoExploreConfig(Config):
    method: ClassVar[str] = "co_explore"
    prompt_version: ClassVar[str] = VERSION
    max_candidates: Annotated[int, Field(ge=1, le=8)] = 5
    max_reasoning_rounds: Annotated[int, Field(ge=1, le=12)] = 3
    max_ideas: Annotated[int, Field(ge=1, le=32)] = 12
    idea_window: Annotated[int, Field(ge=1, le=8)] = 4
    fgd_window: Annotated[int, Field(ge=1, le=24)] = 10
    reasoning_context_bytes: Annotated[int, Field(ge=1024, le=50000)] = 14000
    shortlist_width: Annotated[int, Field(ge=1, le=16)] = 8
    shortlist_new: Annotated[int, Field(ge=0, le=8)] = 3
    shortlist_ideas: Annotated[int, Field(ge=0, le=8)] = 3
    shortlist_history: Annotated[int, Field(ge=0, le=8)] = 2
    fair_revisit: bool = True
    fgd: FGDConfig = Field(default_factory=lambda: FGDConfig(mode="eager_all"))
    budget: Budget = Field(default_factory=lambda: Budget(
        max_model_calls=6, max_total_tokens=12000, max_expansions=2,
        max_output_tokens=1200, max_format_retries=0, max_transport_attempts_per_action=1,
    ))


class CoExploreRun(SemanticRun):
    def __init__(self, claim, config=None, *, context="", **kwargs):
        config = config if config is not None else CoExploreConfig()
        self.claim_context = context
        self.action_cache = {}
        self.deltas = []
        self.frontier = Frontier()
        self.ideas = IdeaPool(config.max_ideas)
        self.reasoning = []
        self.delivered_refs = set()
        self.stop_reason = None
        if not isinstance(context, str):
            raise ValueError("Provided background must be text.")
        super().__init__(claim, config, **kwargs)

    def initialize(self):
        if self.status != "started":
            raise ValueError("Initialization has already been attempted.")

        def validate(raw):
            draft = NodeDraft.model_validate(raw)
            validate_root(self.claim, draft)
            return draft

        data = {"claim": self.claim}
        if self.claim_context:
            data["provided_context"] = self.claim_context
        draft, ids, status = self.calls.ask("analysis", ADAPT_CLAIM, json.dumps(data, ensure_ascii=False), validate)
        if status != "ok":
            self.analysis_status = status
            self.status = "budget_exhausted" if status == "budget" else "analysis_failed"
            self.trace.event("analysis_stopped", status=status, call_ids=ids)
            self.save()
            return False
        root = self._initialize_root(draft, ids)
        self.ensure_fgd(root.id, advance=False)
        return True

    def fgd_slot_limit(self):
        return None

    def ground_state(self, node_id):
        raise ValueError("Co-Exploration uses ATOMIC actions directly.")

    def _auto_fgd(self):
        return True

    def expansion_system(self):
        return EXPAND

    def expansion_user(self, head, name, anchor=None):
        data = super().expansion_user(head, name)
        if anchor:
            if anchor.entity:
                data = (f"Physical Head {anchor.ref}: {anchor.entity.mention_text!r}, "
                        f"literal span from {head.id}. Current node below is evidence context.\n{data}")
            elif anchor.focus_text:
                data += "\nProposed Head reading (advisory): " + anchor.focus_text
            if anchor.assumptions:
                data += "\nAdditional assumptions (unverified): " + json.dumps(anchor.assumptions, ensure_ascii=False)
        if self.claim_context:
            data += "\nUser-supplied background (not model inference): " + self.claim_context
        return data

    def _atomic_draft(self, raw, head, relation, index):
        if isinstance(raw, dict) and isinstance(raw.get("text"), str):
            echoed = [key for key, value in (("node_id", head.id), ("relation", relation))
                      if raw.get(key) == value]
            if echoed:
                raw = {key: value for key, value in raw.items() if key not in echoed}
                self.trace.event("candidate_metadata_normalized", node_id=head.id, relation=relation,
                                 index=index, removed_fields=echoed)
            present = names(raw["text"])
            others, focus = raw.get("others"), raw.get("x")
            if (isinstance(others, list) and all(x in ("A", "B") for x in others)
                    and len(others) == len(set(others)) and focus in ("A", "B")
                    and focus in present and focus not in others):
                missing = [x for x in others if x not in present]
                if missing:
                    raw = dict(raw, others=[x for x in others if x in present])
                    self.trace.event("candidate_role_normalized", node_id=head.id, relation=relation,
                                     index=index, removed_others=missing)
        return CoNodeDraft.model_validate(raw)

    def _admit_atomic(self, draft, head, relation, anchor=None):
        claim = self.claim + "\n" + self.claim_context
        conditions = list(dict.fromkeys([*(anchor.assumptions if anchor else ()), *draft.conditions]))
        if numeric_values(" ".join(conditions)) - numeric_values(claim + "\n" + head.text):
            raise Rejected("unsupported_condition_value", "new numeric value in candidate assumptions")
        if qualified_state(head.text) and not (head.context or conditions or (anchor and anchor.entity)):
            raise Rejected("condition_required", "a qualified head requires an explicit assumption")
        return self.graph.admit(draft, head, relation, self.trace.step, claim, conditions=conditions, anchor=anchor)

    def register_entity_anchor(self, source_ref, mention_text, entity_subkind=None):
        node_id = source_ref if source_ref in self.graph.nodes else self.graph.slots.get(source_ref, {}).get("node_id")
        item = self.graph.register_mention(node_id, source_ref, mention_text, entity_subkind)
        self.trace.event("entity_anchor_registered", **asdict(item))
        return item

    def _anchor(self, anchor_ref, relation, focus_text=None, assumptions=()):
        entity = self.graph.entity_anchors.get(anchor_ref)
        node = self.graph.nodes.get(entity.source_node_id if entity else anchor_ref)
        if node is None:
            return None, "unknown_anchor"
        focus_text = focus_text.strip() if focus_text else None
        if (focus_text or assumptions) and numeric_values(" ".join([focus_text or "", *assumptions])) - numeric_values(
            self.claim + "\n" + self.claim_context + "\n" + node.text
        ):
            return None, "unsupported_anchor_value"
        anchor = ExplorationAnchor(anchor_ref, node, relation, focus_text, tuple(assumptions), entity)
        return anchor, self.graph.exploration_eligibility(anchor, relation)

    def expand(self, anchor_ref, relation, purpose=None, *, explicit=True, idea_id=None, focus_text=None, assumptions=()):
        anchor, error = self._anchor(anchor_ref, relation, focus_text, assumptions)
        node_id = anchor.node.id if anchor else anchor_ref
        cached = self.action_cache.get(anchor.key) if anchor else None
        if cached is not None:
            delta = self._delta(node_id, relation, "cached", purpose, refs=cached)
        elif error:
            delta = self._delta(node_id, relation, "invalid_action", purpose, reason=error)
        else:
            action = self._execute(node_id, relation, explicit, purpose, anchor=anchor)
            status = action["status"]
            if status in {"budget", "expansion_budget"}:
                status = "budget_blocked"
            elif status in {"not_initialized", "unknown_node"}:
                status = "invalid_action"
            elif status == "rejected_candidates" and all(
                r["code"] == "duplicate_edge" for r in action["rejected"]
            ):
                status = "duplicate_only"
            cached_refs = list(dict.fromkeys(
                [c["node_id"] for c in action["candidates"]] + action["edges_added"]
            ))
            if anchor.key in self.completed:
                self.action_cache[anchor.key] = dict(status=status, refs=cached_refs, call_ids=action["call_ids"])
            delta = self._delta(node_id, relation, status, purpose, action=action)
        delta["action"].update(idea_id=idea_id, anchor_ref=anchor_ref)
        if anchor:
            delta["action"].update(anchor.provenance())
        return self._record_delta(delta)

    def _record_delta(self, delta):
        self.deltas.append(delta)
        self.trace.event("semantic_delta", delta=delta)
        self.save()
        return delta

    def _delta(self, node_id, relation, status, purpose, *, action=None, reason=None, refs=None):
        action = action or {}
        nodes = action.get("added", [])
        edges = action.get("edges_added", [])
        return {
            "action": {"node_id": node_id, "relation": relation, "status": status, "purpose": purpose,
                       "reason": reason or (action.get("status") if status != action.get("status") and action else None),
                       "call_ids": action.get("call_ids", []), "cached_result": refs},
            "new_nodes": [self.get_node_context(n) for n in nodes],
            "new_edges": [self._edge_context(e) for e in edges],
            "new_fgd": [self.get_fgd(n) for n in nodes],
            "newly_supported_old_nodes_or_edges": [
                {"node_id": c["node_id"], "edge_id": c["edge_id"]}
                for c in action.get("candidates", []) if not c["created"]
            ],
            "rejected_summary": dict(Counter(r["code"] for r in action.get("rejected", []))),
        }

    def _edge_context(self, edge_id):
        edge = self.graph.edges[edge_id]
        return dict(edge, conditions=[text for _, text in self.graph.nodes[edge["tail"]].context])

    def get_fgd(self, node_id):
        if node_id not in self.graph.nodes:
            raise KeyError(node_id)
        event = self._fgd_nodes.get(node_id)
        if not event:
            return {"node_id": node_id, "status": "pending", "observations": []}
        grouped = {}
        for slot_id in event["slot_ids"]:
            slot = self.graph.slots[slot_id]
            grouped.setdefault(slot["detection"], []).append({
                "id": slot_id, "fe_name": slot["fe"], "fe_type": slot["fe_type"],
                "fill_status": slot["fill_status"], "observed_text": slot["value"],
                "definition": slot["definition"], "source": slot["source"],
            })
        frames = [
            dict(id=f"F{node_id[1:]}.{frame['detection']}", node_id=node_id, frame=frame["frame"],
                 trigger=frame["trigger"], offset=frame["offset"], extraction_status=event["status"],
                 source="FST+FrameNet", model_version=event["model_version"], detected_values=frame["values"],
                 elements=grouped.get(frame["detection"], []))
            for frame in event["frames"]
        ]
        return {"node_id": node_id, "status": event["status"], "observations": frames, "errors": event["errors"]}

    def get_node_context(self, node_id):
        n = self.graph.nodes[node_id]
        return {"id": n.id, "text": n.text, "kind": n.kind, "role_bindings": {"x": n.x, "others": list(n.others)},
                "origin": n.origin, "epistemic_status": n.epistemic_status,
                "conditions": [text for _, text in n.context], "local_path": self.get_local_context(n.id)}

    def get_legal_relations(self, anchor_ref):
        return [name for name in self.registry.by_name if self._anchor(anchor_ref, name)[1] is None]

    def get_eligible_actions(self, anchor_ref):
        available = []
        for name in self.get_legal_relations(anchor_ref):
            anchor, _ = self._anchor(anchor_ref, name)
            if (anchor.key not in self.completed
                    and self.attempts[anchor.key] < self.config.budget.max_transport_attempts_per_action):
                available.append(name)
        return available

    def initial_delta(self):
        return {
            "action": {"node_id": "N0", "status": "initialized"},
            "new_nodes": [self.get_node_context("N0")], "new_edges": [],
            "new_fgd": [self.get_fgd("N0")], "newly_supported_old_nodes_or_edges": [], "rejected_summary": {},
        }

    def _source_node(self, ref):
        if ref in self.graph.nodes:
            return ref
        if ref in self.graph.edges:
            return self.graph.edges[ref]["tail"]
        if ref in self.graph.slots:
            return self.graph.slots[ref]["node_id"]
        if ref in self.graph.entity_anchors:
            return self.graph.entity_anchors[ref].source_node_id
        prefix, dot, _ = ref.partition(".")
        if dot and prefix.startswith("F"):
            node_id = "N" + prefix[1:]
            if node_id in self.graph.nodes and any(x["id"] == ref for x in self.get_fgd(node_id)["observations"]):
                return node_id
        return None

    def _source_evidence(self, refs, paths):
        targets = tuple(dict.fromkeys(node for ref in refs if (node := self._source_node(ref))))
        routes = {}
        for path in paths:
            nodes = self.graph.path_nodes(path)
            if nodes[-1] not in targets:
                raise ValueError("support path must end at a cited node")
            routes[tuple(path)] = nodes
        for ref in refs:
            edge = self.graph.edges.get(ref)
            if edge and not any(ref in path for path in routes):
                path = (*self.graph.route_to(edge["head"]), ref)
                routes[path] = self.graph.path_nodes(path)
        covered = {node for nodes in routes.values() for node in nodes}
        for node_id in targets:
            if node_id not in covered:
                path = self.graph.route_to(node_id)
                routes[path] = self.graph.path_nodes(path)
        maximal = tuple(path for path in routes if path and not any(
            len(other) > len(path) and other[:len(path)] == path for other in routes
        ))
        nodes = [self.graph.nodes[ref] for ref in dict.fromkeys([*targets, *(n for v in routes.values() for n in v)])]
        return Evidence(
            paths=maximal,
            hypothetical_refs=tuple(n.id for n in nodes if n.epistemic_status == "hypothetical"),
            conditions=tuple(dict.fromkeys(text for n in nodes for _, text in n.context)),
            statements=tuple(n.text for n in nodes),
        )

    def _fgd_view(self, node_id, limit, offset=0):
        data = self.get_fgd(node_id)
        available = self._fgd_nodes.get(node_id, {}).get("slot_ids", [])
        include = set(available[offset:offset + limit])
        frames = []
        for frame in data["observations"]:
            elements = [{"id": e["id"], "name": e["fe_name"], "type": e["fe_type"],
                         "status": e["fill_status"], "value": e["observed_text"]}
                        for e in frame["elements"] if e["id"] in include]
            frames.append(dict(id=frame["id"], frame=frame["frame"], elements=elements))
        return dict(node_id=node_id, status=data["status"], frames=frames, shown=len(include),
                    omitted=len(available) - len(include), offset=offset)

    def lookup_by_ref(self, ref, offset=0, limit=None):
        limit = self.config.fgd_window if limit is None else limit
        if ref in self.ideas.items:
            return self.ideas.summary(self.ideas.items[ref])
        n_id = self._source_node(ref)
        if n_id is None:
            return {"ref": ref, "status": "unknown_ref"}
        item = {"ref": ref, "node": self.get_node_context(n_id)}
        item["supporting_path_refs"] = [list(path) for path in self._source_evidence([ref], []).paths]
        if ref in self.graph.entity_anchors:
            item["entity_anchor"] = asdict(self.graph.entity_anchors[ref])
        if ref in self.graph.slots:
            item["fe"] = {k: v for k, v in self.graph.slots[ref].items() if k != "definition"}
        elif ref in self.graph.edges:
            item["edge"] = self.graph.edges[ref]
        else:
            item["fgd"] = self._fgd_view(n_id, limit, offset)
        action_ref = ref if ref in self.graph.entity_anchors else n_id
        item["action_anchor"] = action_ref
        item["eligible_relations"] = self.get_eligible_actions(action_ref)
        return item

    @staticmethod
    def _compact_node(item):
        return {key: value for key, value in item.items() if key != "local_path"}

    def reasoning_context(self, delta, lookups=(), *, fe_limit=None):
        fe_limit = self.config.fgd_window if fe_limit is None else fe_limit
        ideas = self.ideas.compact(self.config.idea_window)
        action = delta["action"]
        heads = [action.get("node_id"), *(edge["head"] for edge in delta["new_edges"])]
        heads += [item["node_id"] for item in delta["newly_supported_old_nodes_or_edges"]]
        requested = [self.lookup_by_ref(item.ref, item.offset, fe_limit) for item in lookups]
        new_refs = {n["id"] for n in delta["new_nodes"]}
        if self.reasoning:
            new_refs.update(self.reasoning[-1].get("mentions", []))
        return {
            "claim": {"original": self.claim, "roles": ROLE_LEGEND, "provided_context": self.claim_context},
            "ideas": ideas,
            "delta": dict(delta, new_nodes=[self._compact_node(n) for n in delta["new_nodes"]],
                          new_fgd=[self._fgd_view(f["node_id"], fe_limit) for f in delta["new_fgd"]]),
            "local_support": [self._compact_node(self.get_node_context(n)) for n in dict.fromkeys(heads)
                              if n in self.graph.nodes and n not in {x["id"] for x in delta["new_nodes"]}],
            "shortlist": self.frontier.shortlist(self, new_refs),
            "requested": requested,
        }

    def _delivered(self, value):
        if isinstance(value, dict):
            return set().union(*(self._delivered(x) for x in value.values()))
        if isinstance(value, list):
            return set().union(*(self._delivered(x) for x in value))
        if isinstance(value, str) and self._source_node(value):
            return {value}
        return set()

    def reason_once(self, delta, lookups=()):
        round_no = len(self.reasoning) + 1
        for limit in (self.config.fgd_window, 2, 0):
            context = self.reasoning_context(delta, lookups, fe_limit=min(self.config.fgd_window, limit))
            user = json.dumps(context, ensure_ascii=False, separators=(",", ":"))
            size = len(user.encode("utf-8"))
            if size <= self.config.reasoning_context_bytes:
                break
        if size > self.config.reasoning_context_bytes:
            self.trace.event("reasoning_context_blocked", round=round_no, bytes=size)
            return {"status": "context_budget", "next_action": None, "lookup": []}
        omitted = sum(x["omitted"] for x in context["delta"]["new_fgd"])
        omitted += sum(x["fgd"]["omitted"] for x in context["requested"] if "fgd" in x)
        self.trace.event("reasoning_context", round=round_no, bytes=size,
                         estimated_tokens=estimate(REASON) + estimate(user), truncated=omitted,
                         shortlist=context["shortlist"])
        reply, ids, status = self.calls.ask("reasoning", REASON, user, ReasoningReply.model_validate)
        record = dict(round=round_no, status=status, call_ids=ids, updates=[], next_action=None, lookup=[],
                      input_bytes=size, omitted_fes=omitted, shortlist=context["shortlist"])
        self.reasoning.append(record)
        if ids:
            self.frontier.mark_exposed(self, context["shortlist"], round_no)
            self.ideas.mark_exposed(context["ideas"], round_no)
        if status != "ok":
            self.save()
            return record
        self.delivered_refs.update(self._delivered(context))
        record["mentions"] = []
        for raw in reply.mentions:
            try:
                mention = Mention.model_validate(raw)
                if mention.source_ref not in self.delivered_refs:
                    raise ValueError("mention source was not delivered")
                registered = self.register_entity_anchor(**mention.model_dump())
                self.delivered_refs.add(registered.id)
                record["mentions"].append(registered.id)
            except ValueError as exc:
                self.trace.event("entity_anchor_rejected", round=round_no, reason=str(exc))
        fresh = set()
        if delta["action"]["status"] != "initialized":
            fresh.update(item["id"] for key in ("new_nodes", "new_edges") for item in context["delta"][key])
            for fgd in context["delta"]["new_fgd"]:
                for frame in fgd["frames"]:
                    fresh.add(frame["id"])
                    fresh.update(item["id"] for item in frame["elements"])
        for raw in reply.updates:
            update = self.ideas.update(raw, visible=self.delivered_refs, evidence=self._source_evidence,
                                       round_no=round_no)
            update["new_evidence"] = sorted(fresh.intersection(update.get("cited", [])))
            self.trace.event("idea_update", round=round_no, action=delta["action"], **update)
            record["updates"].append(update)
        if reply.next_action is not None:
            try:
                record["next_action"] = Suggestion.model_validate(reply.next_action).model_dump()
                pairs = {(i["anchor_ref"], i["relation"]) for i in context["shortlist"]}
                for item in context["requested"]:
                    pairs.update((item["action_anchor"], name) for name in item.get("eligible_relations", []))
                for ref in record["mentions"]:
                    pairs.update((ref, name) for name in self.get_eligible_actions(ref))
                record["action_visibility"] = self._action_visibility(record["next_action"], pairs)
            except ValidationError:
                record["invalid_action"] = "invalid_action_shape"
        else:
            for item in reply.lookup:
                try:
                    record["lookup"].append(Lookup.model_validate(item).model_dump())
                except ValidationError:
                    self.trace.event("lookup_rejected", round=round_no, reason="invalid_lookup_shape")
        record["stop_reason"] = reply.stop_reason
        self.trace.event("reasoning_finished", **record)
        self.save()
        return record

    def _action_visibility(self, action, visible):
        ref, name = action["anchor_ref"], action["relation"]
        anchor, error = self._anchor(ref, name, action["focus_text"], action["assumptions"])
        if error:
            return error
        if (ref, name) in visible:
            return "offered"
        if anchor.key in self.action_cache and ref in self.delivered_refs:
            return "cached"
        if (anchor.focus_text or anchor.assumptions) and any(
            key[0] == ref and key[2] == name for key in self.frontier.exposed
        ):
            return "refocused"
        return "action_not_shortlisted"

    def _suggestion_error(self, action, visibility):
        idea_id = action["idea_id"]
        if idea_id is not None and (
            idea_id not in self.ideas.items or self.ideas.items[idea_id]["status"] != "active"
        ):
            return "unknown_or_inactive_idea"
        if idea_id is None and any(i["status"] == "active" for i in self.ideas.items.values()):
            return "active_idea_reference_required"
        if visibility in {"offered", "cached", "refocused"}:
            return None
        return visibility

    def _loop(self):
        delta = self.initial_delta()
        lookups = []
        for turn in range(self.config.max_reasoning_rounds):
            record = self.reason_once(delta, lookups)
            status = record["status"]
            if status != "ok":
                return status, "budget_exhausted" if status in {"budget", "context_budget"} else "partial_error"
            if self.calls.usage["budget_overrun"]:
                return "token_budget", "budget_exhausted"
            action = record["next_action"]
            if "invalid_action" in record:
                delta = self._record_delta(self._delta(None, None, "invalid_action", None,
                                                       reason=record["invalid_action"]))
                lookups = []
                continue
            if action is None:
                if not record["lookup"]:
                    return "reasoning_stop", None
                lookups = [Lookup.model_validate(item) for item in record["lookup"]]
                delta = self._delta(None, None, "lookup", None)
                continue
            lookups = []
            error = self._suggestion_error(action, record["action_visibility"])
            if error:
                delta = self._delta(self._source_node(action["anchor_ref"]), action["relation"], "invalid_action",
                                    action["purpose"], reason=error)
                delta["action"].update(idea_id=action["idea_id"], anchor_ref=action["anchor_ref"])
                self._record_delta(delta)
            elif turn + 1 == self.config.max_reasoning_rounds:
                # Reserve the final reasoning turn for processing previously delivered evidence.
                self.trace.event("action_not_attempted", action=action, reason="reasoning_round_limit")
                return "reasoning_round_limit", None
            else:
                delta = self.expand(**action, explicit=False)
                if delta["action"]["status"] == "budget_blocked":
                    return delta["action"]["reason"], "budget_exhausted"
        return "reasoning_round_limit", None

    def explore(self):
        """Run the normal alternating entry point and persist a terminal snapshot."""
        try:
            if self.initialize():
                self.stop_reason, terminal = self._loop()
            else:
                self.stop_reason, terminal = self.analysis_status, None
        except KeyboardInterrupt:
            self.stop_reason = "interrupted"
            self.finish("interrupted")
            raise
        except Exception:
            self.stop_reason = "execution_error"
            self.finish("partial_error")
            raise
        self.finish(terminal)
        return self

    def manifest(self):
        result = super().manifest()
        result.update(schema_version=VERSION, prompt_version=VERSION, prompt_hash=digest([ADAPT_CLAIM, REASON, EXPAND]))
        return result

    def snapshot(self):
        result = super().snapshot()
        fgd = {node: self.get_fgd(node) for node in self.graph.nodes}
        for node in result["graph"]["nodes"]:
            annotations = fgd[node["id"]]
            node["fgd_status"] = annotations["status"]
            node["frame_observation_ids"] = [frame["id"] for frame in annotations["observations"]]
        result["graph"]["edges"] = [self._edge_context(edge) for edge in self.graph.edges]
        result["graph"]["entity_anchors"] = [asdict(anchor) for anchor in self.graph.entity_anchors.values()]
        result["graph"]["eligibility"] = {
            ref: {name: self._anchor(ref, name)[1] or "eligible" for name in self.registry.by_name}
            for ref in (*self.graph.nodes, *self.graph.entity_anchors)
        }
        _, root = self.get_root_and_claim()
        result["claim_input"] = dict(original_claim=self.claim, semantic_text=root.text if root else None,
                                     role_legend=ROLE_LEGEND, provided_context=self.claim_context)
        result["frame_annotations"] = fgd
        result["semantic_deltas"] = self.deltas
        result["reasoning"] = self.reasoning
        result["frontier"] = dict(indexed_items=len(self.frontier.items), exposed_items=len(self.frontier.exposed),
                                  idea_sources=self.frontier.by_idea)
        result["ideas"] = list(self.ideas.items.values())
        result["knowledge_candidates"] = self.ideas.knowledge_candidates()
        result["outcome"] = dict(
            stop_reason=self.stop_reason,
            engineering_completed=self.status == "completed",
            discovery_found=any(u["new_evidence"] for step in self.reasoning for u in step["updates"]),
            target_ready=bool(result["knowledge_candidates"]),
        )
        return result


class FixtureTransport:
    """Explicit scripted model replies for offline engineering replays."""

    mode = "scripted_co_explore"
    model = "fixture"

    def __init__(self, replies):
        self.replies = iter(replies)

    def request(self, call, call_id):
        row = next(self.replies, None)
        if row is None or row["stage"] != call.stage:
            raise ValueError(f"Missing fixture for {call.stage} ({call_id})")
        value = row["response"]
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False), {}


def main(argv=None):
    parser = argparse.ArgumentParser(description="CFQG Claim/FGD/Reasoning/ATOMIC co-exploration")
    parser.add_argument("--claim", required=True)
    parser.add_argument("--claim-id", default="C001")
    parser.add_argument("--context", default="")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--fst-path")
    parser.add_argument("--nltk-data")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/co-exploration"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--provider-config", type=Path)
    source.add_argument("--fixture", type=Path, help="JSON sequence of staged scripted model replies")
    args = parser.parse_args(argv)
    config = CoExploreConfig.load(args.config) if args.config else CoExploreConfig()
    if args.fst_path:
        config.fgd.fst_path = args.fst_path
    if args.nltk_data:
        config.fgd.nltk_data = args.nltk_data
    legacy = load_config(args.provider_config) if args.provider_config else None
    fixture = FixtureTransport(read_json(args.fixture)) if args.fixture else None
    run = CoExploreRun(args.claim, config, claim_id=args.claim_id, context=args.context,
                       output_dir=args.output_dir, legacy=legacy, transport=fixture).explore()
    print(json.dumps(dict(run.snapshot()["outcome"], status=run.status, directory=str(run.trace.directory)),
                     ensure_ascii=True))
    return int(run.status != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
