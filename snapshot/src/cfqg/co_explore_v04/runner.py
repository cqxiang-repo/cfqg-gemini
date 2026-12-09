"""One claim, bounded semantic actions and policy-controlled local FE attachment."""
from collections import Counter
from random import Random
from time import perf_counter

from pydantic import ValidationError

from cfqg.co_explore_v03.semantic import load_registry
from cfqg.co_explore_v03.trace import Trace, revision
from cfqg.utils import digest, utc_now
from .analysis import validate_root
from .fgd import configure
from .model import Calls, provider_transport
from .prompts import ANALYSIS, EXPANSION, GROUNDING, VERSION
from .schema import ClaimDraft, Config, EpisodeDraft, Expansion, NodeDraft
from .semantic import EPISODE, Graph, NODE_KINDS, Rejected


class SemanticRun:
    def __init__(self, claim, config, *, claim_id="C001", output_dir="runs", registry=None, local=None,
                 legacy=None, transport=None):
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("Claim must be nonempty text.")
        self.claim, self.claim_id, self.config = claim, claim_id, config
        self.trace = Trace(config, claim_id, output_dir)
        self.registry = registry or load_registry()
        self.graph = Graph(self.registry, config.max_depth)
        self.local = local if local is not None and config.fgd.mode != "off" else configure(config.fgd)
        self.actions, self.fgd_events = [], []
        self.completed, self.attempts, self.outcomes = set(), Counter(), {}
        self._fgd_nodes = {}
        self._invalid_actions = False
        self.status, self.analysis_status = "started", "pending"
        self.finished_at = None
        self.config_hash = digest(config.model_dump(mode="json"))
        if transport is None and legacy is None:
            raise ValueError("Supply provider config or an explicit mock transport.")
        self.mode = "real" if transport is None else getattr(transport, "mode", "mock")
        self.transport = transport if transport is not None else provider_transport(legacy, config, self.trace)
        self.calls = Calls(config.budget, self.trace, self.transport, self.mode)
        self.revision = revision()
        self.trace.event("run_started", mode=self.mode, config_hash=self.config_hash, fgd=self.local.describe())
        self.save()

    def initialize(self):
        if self.status != "started":
            raise ValueError("Initialization has already been attempted.")

        def validate(raw):
            if isinstance(raw, dict) and set(raw) == {"unsupported"} and isinstance(raw["unsupported"], str):
                return raw["unsupported"][:400] or "unsupported claim"
            normalized, misplaced = ClaimDraft.normalize_root(raw)
            if misplaced:
                self.trace.event("analysis_normalization_warning", call_id=self.calls.current_ids[-1],
                                 removed_root_fields=misplaced, reason="episode_fields_at_root")
            draft = ClaimDraft.model_validate(normalized)
            validate_root(self.claim, draft)
            return draft

        draft, ids, status = self.calls.ask("analysis", ANALYSIS, self.claim, validate)
        if status != "ok" or isinstance(draft, str):
            self.analysis_status = "unsupported_claim" if isinstance(draft, str) else status
            self.status = "budget_exhausted" if status == "budget" else "analysis_failed"
            self.trace.event("analysis_stopped", status=self.analysis_status, call_ids=ids, reason=draft)
            self.save()
            return False
        root = self._initialize_root(draft, ids)
        if draft.episodes is not None and (root.kind == "state" or draft.episodes != []):
            if root.kind != "state" or not isinstance(draft.episodes, list):
                self.trace.event("inline_episodes_ignored", node_id=root.id, reason="invalid inline episodes envelope")
            else:
                result = self._result(root.id, EPISODE, source="inline_analysis")
                result["call_ids"] = ids
                status = self._admit(draft.episodes, root, EPISODE, result)
                # Inline analysis with no admitted episode leaves one explicit grounding available.
                if result["edges_added"]:
                    self._complete((root.id, EPISODE))
                self.record_action(result, status)
        self.save()
        return True

    def _initialize_root(self, draft, call_ids):
        root = self.graph.add_root(draft)
        self.status, self.analysis_status = "ready", "ok"
        self.trace.event("claim_initialized", node_id=root.id, call_ids=call_ids)
        if self.config.fgd.mode in {"root_only", "eager_all"}:
            self.ensure_fgd(root.id, advance=False)
        return root

    def fgd_slot_limit(self):
        return self.config.fgd.max_slots_per_node

    def ensure_fgd(self, node_id, *, advance=True):
        if node_id in self._fgd_nodes:
            return self._fgd_nodes[node_id]
        node = self.graph.nodes[node_id]
        if advance:
            self.trace.step += 1
        started = perf_counter()
        self.trace.event("local_fgd_started", node_id=node_id, mode=self.local.mode)
        try:
            result = self.local.extract(node.text, self.fgd_slot_limit())
        except KeyboardInterrupt:
            event = dict(node_id=node_id, status="fgd_interrupted", frames=[], slot_ids=[], cached=False,
                         model_version=self.local.version, errors=[], truncated_count=0, seconds=perf_counter() - started)
            self._fgd_event(event)
            raise
        slot_ids = [self.graph.add_slot(node_id, slot, self.trace.step) for slot in result["slots"]]
        event = dict({key: value for key, value in result.items() if key != "slots"}, node_id=node_id,
                     slot_ids=[slot for slot in slot_ids if slot], model_version=self.local.version)
        self._fgd_nodes[node_id] = event
        self._fgd_event(event)
        self.save()
        return event

    def _fgd_event(self, event):
        self.fgd_events.append(event)
        self.trace.event("local_fgd", **event)

    def get_root_and_claim(self):
        return self.claim, self.graph.nodes.get("N0")

    def get_new_semantic_items(self, since_step):
        return self.graph.new_items(since_step)

    def get_legal_relations(self, node_id):
        return self.graph.legal_relations(node_id)

    def get_local_context(self, node_id):
        return self.graph.local_context(node_id)

    def _context_input(self, node):
        context = self.get_local_context(node.id)
        return "\n".join(filter(None, (
            f"Original claim: {self.claim}", f"Current node {node.id} ({node.kind}, {node.epistemic_status}): {node.text}",
            "Recent path and active assumptions:\n" + context if context else "",
        )))

    def expansion_user(self, head, name):
        relation = self.registry.by_name[name]
        subject = self.graph.subject(head, name)
        kinds = sorted(NODE_KINDS.intersection(self.registry.target_kinds(name)))
        return "\n".join(filter(None, (
            self._context_input(head), f"Relation: {name} (Head → Tail)",
            f"Definition: {relation['atomic_meaning_zh']}", f"Guard: {relation['expansion_guard']}",
            f"Relation subject from Head: {subject}" if subject else "",
            f"Generate up to {self.config.max_candidates} candidates with Tail kind: {', '.join(kinds)}.",
        )))

    @staticmethod
    def _result(node_id, relation, **metadata):
        return dict(node_id=node_id, relation=relation, added=[], edges_added=[], candidates=[], rejected=[],
                    call_ids=[], **metadata)

    def expand(self, node_id, relation, *, explicit=True):
        return self._execute(node_id, relation, explicit)

    def ground_state(self, node_id):
        return self._execute(node_id, EPISODE, True)

    def _execute(self, node_id, relation, explicit, purpose=None, *, anchor=None):
        key = anchor.key if anchor else (node_id, relation)
        result = self._result(node_id, relation, **(anchor.provenance() if anchor else {}))
        head = self.graph.nodes.get(node_id)
        invalid = None
        if self.status != "ready":
            invalid = "not_initialized"
        elif head is None:
            invalid = "unknown_node"
        elif relation == EPISODE:
            if head.kind != "state":
                invalid = "head_kind"
        else:
            invalid = (self.graph.exploration_eligibility(anchor, relation) if anchor
                       else self.graph.eligibility(head, relation))
        if invalid:
            self._invalid_actions |= explicit
            return self.record_action(result, invalid)
        if key in self.completed:
            return self.record_action(result, "already_completed")
        limit = self.config.budget.max_transport_attempts_per_action
        if self.attempts[key] >= limit:
            return self.record_action(result, "attempts_exhausted")
        atomic_attempts = self.atomic_action_count(self.attempts)
        if relation != EPISODE and key not in self.attempts and atomic_attempts >= self.config.budget.max_expansions:
            self.outcomes[key] = "budget"
            return self.record_action(result, "expansion_budget")

        if relation == EPISODE:
            stage, system, user = "grounding", GROUNDING, self._context_input(head)
        else:
            stage, system = "expansion", self.expansion_system()
            user = self.expansion_user(head, relation, anchor) if anchor else self.expansion_user(head, relation)
            if purpose:
                user += "\nLocal exploration purpose (not evidence): " + purpose
        retry_of = next((row["call_ids"][0] for row in self.actions if
                         row.get("action_key", (row["node_id"], row["relation"])) == key and row["call_ids"]
                         and row.get("source") != "inline_analysis"), None)
        while self.attempts[key] < limit:
            result = self._result(node_id, relation, attempt=self.attempts[key] + 1)
            if anchor:
                result.update(action_key=key, **anchor.provenance())
            self.trace.step += 1
            self.trace.event("action_started", node_id=node_id, relation=relation, attempt=result["attempt"])
            try:
                envelope, ids, status = self.calls.ask(stage, system, user, Expansion.model_validate, retry_of=retry_of)
            except KeyboardInterrupt:
                result["call_ids"] = list(self.calls.current_ids)
                self.attempts[key] += bool(result["call_ids"])
                self.record_action(result, "interrupted")
                raise
            result["call_ids"] = ids
            if ids:
                self.attempts[key] += 1
                retry_of = retry_of or ids[0]
            if status == "ok":
                status = self._admit(envelope.candidates, head, relation, result, anchor=anchor)
                if status != "format_invalid_candidates":
                    self._complete(key)
                else:
                    self.outcomes[key] = status
                return self.record_action(result, status)
            self.outcomes[key] = status
            self.record_action(result, status)
            if status != "transport_error" or self.attempts[key] >= limit:
                return result
        return result

    def _complete(self, key):
        self.completed.add(key)
        self.outcomes.pop(key, None)

    @staticmethod
    def atomic_action_count(keys):
        return sum(len(key) != 2 or key[1] != EPISODE for key in keys)

    def expansion_system(self):
        return EXPANSION

    def _atomic_draft(self, raw, head, relation, index):
        return NodeDraft.model_validate(raw)

    def _admit_atomic(self, draft, head, relation, anchor=None):
        return self.graph.admit(draft, head, relation, self.trace.step, self.claim)

    def _auto_fgd(self):
        return self.config.fgd.mode == "eager_all"

    def _admit(self, candidates, head, relation, result, *, anchor=None):
        episode = relation == EPISODE
        cap = 2 if episode else self.config.max_candidates
        parsed = 0
        for index, raw in enumerate(candidates):
            if index >= cap:
                result["rejected"].append(dict(index=index, code="candidate_limit", reason="candidate_limit"))
                continue
            try:
                draft = (EpisodeDraft.model_validate(raw) if episode
                         else self._atomic_draft(raw, head, relation, index))
                parsed += 1
                entry = (self.graph.ground(draft, head, self.trace.step, self.claim) if episode
                         else self._admit_atomic(draft, head, relation, anchor))
            except (ValidationError, Rejected) as exc:
                code = exc.code if isinstance(exc, Rejected) else "candidate_schema"
                reason = str(exc) if isinstance(exc, Rejected) else " | ".join(
                    error["msg"] for error in exc.errors(include_input=False, include_url=False))
                result["rejected"].append(dict(index=index, code=code, reason=reason))
                self.trace.event("candidate_rejected", node_id=head.id, relation=relation, index=index,
                                 disposition=code, reason=reason)
                continue
            result["edges_added"].append(entry["edge_id"])
            result["candidates"].append(dict(index=index, **entry))
            self.trace.event(entry["status"], relation=relation, head=head.id, **entry)
            if entry["created"]:
                result["added"].append(entry["node_id"])
                if self._auto_fgd():
                    try:
                        self.ensure_fgd(entry["node_id"], advance=False)
                    except KeyboardInterrupt:
                        self.record_action(result, "interrupted")
                        raise
        if candidates and not parsed:
            return "format_invalid_candidates"
        return "ok" if result["edges_added"] else ("rejected_candidates" if candidates else "empty")

    def record_action(self, result, status):
        result.update(status=status, step=self.trace.step)
        self.actions.append(result)
        self.trace.event("action_finished", **result)
        self.save()
        return result

    def smoke(self, count):
        if not 0 <= count <= 3:
            raise ValueError("Open smoke supports at most three actions.")
        random = Random(self.config.seed)
        for _ in range(count):
            available = [(node_id, name) for node_id in self.graph.nodes for name in self.get_legal_relations(node_id)
                         if (node_id, name) not in self.completed and (node_id, name) not in self.attempts]
            if not available:
                break
            if self.expand(*random.choice(available), explicit=False)["status"] in {"budget", "expansion_budget"}:
                break

    def manifest(self):
        return dict(schema_version="0.4-phase1-repair", run_id=self.trace.run_id, code_revision=self.revision,
                    started_at=self.trace.started_at, finished_at=self.finished_at, mode=self.mode,
                    config_hash=self.config_hash, registry_hash=self.registry.hash, prompt_version=VERSION,
                    prompt_hash=digest([ANALYSIS, EXPANSION, GROUNDING]), seed=self.config.seed,
                    model=getattr(self.transport, "model", None), provider=getattr(self.transport, "contract", None),
                    fgd=dict(self.local.describe(), policy=self.config.fgd.mode))

    def snapshot(self):
        graph = self.graph.export()
        graph["eligibility"] = {node.id: {r: self.graph.eligibility(node, r) or "eligible"
                                         for r in sorted(self.registry.by_name)} for node in self.graph.nodes.values()}
        return dict(manifest=self.manifest(), claim_id=self.claim_id, claim=self.claim, status=self.status,
                    analysis_status=self.analysis_status, graph=graph, actions=self.actions, fgd=self.fgd_events,
                    usage=dict(self.calls.usage, expansions=self.atomic_action_count(self.completed),
                               attempted_expansions=self.atomic_action_count(self.attempts),
                               local_fgd_seconds=sum(item["seconds"] for item in self.fgd_events)))

    def save(self):
        self.trace.snapshot("semantic_run.json", self.snapshot())

    def finish(self, status=None):
        if status:
            self.status = status
        elif self.status == "ready":
            if self.calls.usage["budget_overrun"] or "budget" in self.outcomes.values():
                self.status = "budget_exhausted"
            elif self.outcomes:
                self.status = "partial_error"
            else:
                self.status = "completed_with_invalid_actions" if self._invalid_actions else "completed"
        self.finished_at = utc_now()
        self.trace.event("run_finished", status=self.status, usage=self.snapshot()["usage"])
        self.save()


def run(claim, config=None, *, actions=(), open_steps=0, **kwargs):
    session = SemanticRun(claim, config if config is not None else Config(), **kwargs)
    try:
        if session.initialize():
            for node_id, relation in actions:
                if node_id in {"@episode", "@view"}:
                    node_id = next((node.id for node in session.graph.nodes.values()
                                    if node.origin == EPISODE), node_id)
                if relation == EPISODE:
                    session.ground_state(node_id)
                else:
                    session.expand(node_id, relation)
            session.smoke(open_steps)
    except KeyboardInterrupt:
        if session.status == "started":
            session.analysis_status = "interrupted"
        session.finish("interrupted")
        raise
    except Exception:
        session.finish("partial_error")
        raise
    session.finish()
    return session
