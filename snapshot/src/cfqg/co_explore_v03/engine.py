"""Claim-only runs, shared comparison policies, and the co-exploration loop."""
import json
import os
from collections import Counter, deque
from dataclasses import replace
from time import perf_counter

from cfqg.config import load_config as load_legacy_config, resolve_path
from cfqg.utils import digest, utc_now
from .fgd import configured_fgd
from .generation import generate
from .model import Ledger, ProviderTransport, pack
from .prompts import PROMPTS, VERSION
from .reasoning import FragmentContext, ReasoningStore
from .schema import AgentResult, ClaimDraft, Config, DirectResult, ReasoningResult, RunResult
from .search import ActionPool, choose_new_action
from .semantic import ROOT, SemanticOperators, SemanticStore, load_registry, result_refs
from .trace import Trace, revision


class Engine:
    def __init__(self, claim, claim_id, cfg, trace, registry, transport, fgd):
        self.original, self.claim_id = claim, claim_id
        self.cfg, self.trace, self.started = cfg, trace, perf_counter()
        self.ledger = Ledger(cfg, trace, transport)
        self.graph = SemanticStore(registry, cfg, trace)
        self.operators = SemanticOperators(self.graph, fgd)
        self.identity = digest({
            "config": cfg.model_dump(), "registry": registry.hash, "prompts": PROMPTS,
            "provider": getattr(transport, "sampling_hash", getattr(transport, "model", None)),
            "local_fgd": getattr(fgd, "version", None)
        })
        self.pool = ActionPool(self.graph, cfg, trace, self.identity)
        self.claim = self.state = None
        self.challenges = []
        self.generation_status = None
        self.reasoning_failures = Counter()
        self.inspectable_nodes = set()
        self.guided_enabled = (cfg.search.allow_guided_actions if cfg.method == "co_explore_v03"
                               else cfg.method == "strong_search_agent")
        self.feedback_enabled = cfg.search.cache_feedback and cfg.method in {"co_explore_v03", "strong_search_agent"}

    def commit_state(self, *sections):
        states = {}
        if "semantic_graph" in sections:
            states["semantic_graph"] = self.graph.export()
        if "reasoning_paths" in sections:
            states["reasoning_paths"] = self.state.export() if self.state else empty_reasoning()
        if "targets" in sections:
            states["targets"] = list(self.state.targets.values()) if self.state else []
        self.trace.event("state_committed", **states)

    def initialize(self):
        call = pack(self.cfg, "analysis", ClaimDraft, {"claim": self.original})
        reserve = self.ledger.reserve(reasoning=True)
        if not self.ledger.can(call, **reserve):
            return "budget_too_small"
        draft, _, status = self.ledger.ask(call, ClaimDraft, **reserve)
        if not draft:
            return f"analysis_{status}"
        if draft.scope_status == "unsupported":
            self.claim = {"claim_id": self.claim_id, "original_claim": self.original,
                          "scope_status": "unsupported", "verifier_relation": draft.verifier_relation}
            return "unsupported_claim"
        try:
            self.claim = self.graph.initialize(self.original, self.claim_id, draft)
        except ValueError as exc:
            self.trace.reject("analysis", exc)
            return "analysis_invalid"
        self.state = ReasoningStore(self.graph, self.pool, self.cfg, self.trace, self.claim)
        self.trace.event("claim_initialized", claim=self.claim, root=self.graph.node(ROOT))
        self.commit_state("semantic_graph", "reasoning_paths", "targets")
        return None

    def action_opportunity(self, spec, path, current_result):
        search, usage = self.cfg.search, self.ledger.usage
        reserve = self.ledger.reserve(reasoning=True)
        if not self.operators.available(spec) or usage["reasoning_steps"] >= search.max_reasoning_steps:
            return False
        frontier = self.pool.can_schedule(spec, guided_enabled=self.guided_enabled)
        replay = (self.feedback_enabled and usage["replay_steps"] < search.max_replay_steps
                  and self.ledger.can(**reserve))
        fresh = frontier and usage["semantic_ops"] < search.max_semantic_ops
        if not fresh and not replay:
            return False
        call = self.operators.prepare(spec, self.claim)
        if fresh and self.operators.affordable(spec, call, self.ledger, reserve):
            return True
        problem = path or {"lineage_id": "", "missing": ""}
        return replay and self.pool.reused(spec, problem, call, exclude=current_result) is not None

    def reason_input(self, delivery, stage, schema, memory=None, inspect=None, excluded_refs=(), fragment=None):
        graph, cfg = self.graph, self.cfg
        paths = []
        anchors = {ROOT, delivery.anchor}
        if inspect:
            anchors.add(inspect)
        required = set(delivery.refs)
        for key in delivery.requests:
            path = self.state.paths[key[0]]
            conditions = [self.state.conditions[c] for c in path["condition_ids"]]
            paths.append({**{k: path[k] for k in ("id", "version", "semantic_refs", "commitment_refs",
                         "claimant_access_if_true", "claimant_access_without_experience", "verifier_confirmation", "missing", "expected_result",
                         "construction_hint", "redirect_count")}, "conditions": conditions,
                          "pending_action": path["pending_action"].model_dump(mode="json")})
            anchors.add(path["pending_action"].node_id)
            required.update(path["semantic_refs"])
            required.update(ref for cond in conditions for ref in cond["source_refs"] if graph.lookup(ref))
        required.update(anchors)
        for ref in tuple(required):
            if ref in graph.edges:
                required.update(graph.edges[ref][key] for key in ("head", "tail"))
            if ref in graph.slots:
                required.add(graph.slots[ref]["node_id"])

        def structure(ref):
            return {k: v for k, v in graph.lookup(ref).items()
                    if k not in {"created_step", "source_action_ids", "source_action_id", "situation_id", "depth"}
                    and (v or v == 0)}

        def action_catalog(refs):
            if stage not in {"reasoning", "agent"}:
                return {}, {}
            actions = {ref: [spec.relation or "fgd" for spec in graph.legal_specs(ref)
                             if self.action_opportunity(spec, None, delivery.result_id)]
                       for ref in sorted(refs & graph.nodes.keys())}
            definitions = {name: (graph.registry.by_name[name]["atomic_meaning_zh"]
                                  if name != "fgd" else "Head → Tail: decompose Head into semantic slots.")
                           for name in sorted({name for names in actions.values() for name in names})}
            return actions, definitions

        path_proposals = cfg.method == "co_explore_v03"
        data = {"claim": self.claim, "delivery": delivery.export(), "paths": paths,
                "structures": [structure(ref) for ref in sorted(required) if graph.lookup(ref)],
                "limits": {"new_paths": cfg.search.max_new_paths_per_step if path_proposals else 0,
                           "children_per_parent": cfg.search.max_children_per_parent,
                           "new_targets": cfg.search.max_new_targets_per_step,
                           "path_proposals": path_proposals,
                           "guided_actions": self.guided_enabled, "cache_feedback": self.feedback_enabled},
                "existing_targets": []}
        data["legal_actions"], data["relation_definitions"] = action_catalog(required)
        if delivery.result_id:
            data["result_status"] = self.pool.results[delivery.result_id]["status"]
        if stage == "agent":
            data["memory"] = memory
            data["inspectable_nodes"] = sorted(graph.nodes)
        cap = cfg.budget.reasoning_max_input
        call = pack(cfg, stage, schema, data)
        if call.input_tokens > cap:
            # Keep claim evidence, every Condition, and full text for the actual delta.
            data["claim"] = {k: v for k, v in self.claim.items()
                             if k not in {"unresolved_interpretations", "disclosed_information"}}
            for row in data["structures"]:
                if row["id"] not in delivery.refs:
                    for field in ("text", "meaning"):
                        if field in row and len(row[field]) > 80:
                            row[field] = row[field][:79] + "…"
            if stage == "agent":
                data["inspectable_nodes"] = [ref for ref in data["inspectable_nodes"] if ref in required]
            call = pack(cfg, stage, schema, data)

        def add(field, values):
            nonlocal call
            for index, value in enumerate(values):
                data[field].append(value)
                candidate = pack(cfg, stage, schema, data)
                if candidate.input_tokens > cap:
                    data[field].pop()
                    self.trace.event("input_truncated", stage=stage, field=field, dropped=len(values) - index)
                    break
                call = candidate

        if call.input_tokens <= cap and fragment is not None:
            call = self.pack_fragment_context(call, data, delivery, stage, schema, fragment, structure, cap)

        if call.input_tokens <= cap:
            summaries = [{"id": item["id"], "proposition": item["proposition_schema"], "scope": item["verification_scope"]}
                         for item in self.state.targets.values()]
            add("existing_targets", summaries[::-1])

            optional = set()
            for ref in sorted(anchors):
                local = graph.local_context(ref, include_slots=ref == inspect)
                optional.update(item["id"] for name in ("nodes", "edges", "slots") for item in local[name])
            add("structures", [structure(ref) for ref in sorted(optional - required - set(excluded_refs))])
            seen = {row["id"] for row in data["structures"]}
            if seen - required:
                expanded = dict(data)
                expanded["legal_actions"], expanded["relation_definitions"] = action_catalog(seen)
                candidate = pack(cfg, stage, schema, expanded)
                if candidate.input_tokens <= cap:
                    call = candidate
        visible = {row["id"] for row in data["structures"]}
        return call, visible

    def pack_fragment_context(self, call, data, delivery, stage, schema, fragment, structure, cap):
        context = {"observations": [], "pending_decisions": []}
        carried = set()
        present = {row["id"] for row in data["structures"]}
        previous = set(fragment.seen) - set(delivery.refs)

        def include(refs, field=None, note=None, *, required=False):
            nonlocal call
            earlier = set(refs) & previous
            unseen = sorted(earlier - carried)
            extra = []
            for ref in unseen:
                if ref not in present:
                    row = structure(ref)
                    for name in ("text", "meaning"):
                        if name in row and len(row[name]) > 90:
                            row[name] = row[name][:89] + "…"
                    extra.append(row)
            if field:
                context[field].append(note)
            data["structures"].extend(extra)
            data["delivery"]["carried_refs"] = sorted(carried | earlier)
            data["fragment_context"] = context
            candidate = pack(self.cfg, stage, schema, data)
            if candidate.input_tokens <= cap:
                call = candidate
                carried.update(earlier)
                present.update(row["id"] for row in extra)
                return True
            if required:
                call = candidate
                return False
            if extra:
                del data["structures"][-len(extra):]
            if field:
                context[field].pop()

        def summary(item):
            fields = ("path_id", "path_version", "op", "matched_refs", "explanation", "retry_action")
            return {key: item[key] for key in fields if item[key] is not None}

        pending = []
        for key in delivery.requests:
            notes = fragment.pending.get(key, ())
            if not notes:
                continue
            focus = next((item for item in reversed(notes) if item["matched_refs"]), notes[-1])
            pending.extend(item for item in notes if item is not focus)
            if not include(focus["matched_refs"], "pending_decisions", summary(focus), required=True):
                return call
        if fragment.observations:
            focus = next((item for item in fragment.observations if set(item["refs"]) & carried),
                         fragment.observations[0])
            if not include(focus["refs"], "observations", focus, required=True):
                return call
            for item in fragment.observations:
                if item is not focus:
                    include(item["refs"], "observations", item)
        for item in pending:
            include(item["matched_refs"], "pending_decisions", summary(item))
        for ref in fragment.seen:
            if ref in previous - carried:
                include([ref])
        data["delivery"]["carried_refs"] = sorted(carried)
        if not carried and not any(context.values()):
            data.pop("fragment_context", None)
        return call

    def split_delivery(self, delivery):
        delivery = replace(delivery, logical_id=delivery.logical_id or delivery.id)
        if len(delivery.requests) > 1:
            cut = (len(delivery.requests) + 1) // 2
            return (replace(delivery, requests=delivery.requests[:cut]),
                    self.pool.new_delivery(delivery.result_id, delivery.refs, delivery.requests[cut:],
                                           delivery.reuse_type, False, delivery.anchor,
                                           final_fragment=delivery.final_fragment, deferred=True,
                                           logical_id=delivery.logical_id))
        if len(delivery.refs) > 1:
            refs = set(delivery.refs)
            groups = {}
            for ref in delivery.refs:
                tail = self.graph.edges.get(ref, {}).get("tail")
                key = tail if tail in refs else ref
                groups.setdefault(key, []).append(ref)
            if len(groups) > 1:
                parts = list(groups.values())
                cut = (len(parts) + 1) // 2
                first = tuple(ref for group in parts[:cut] for ref in group)
                rest = tuple(ref for group in parts[cut:] for ref in group)
            else:
                cut = (len(delivery.refs) + 1) // 2
                first, rest = delivery.refs[:cut], delivery.refs[cut:]
            return (replace(delivery, refs=first, final_fragment=False),
                    self.pool.new_delivery(delivery.result_id, rest, delivery.requests,
                                           delivery.reuse_type, delivery.discover, delivery.anchor,
                                           final_fragment=delivery.final_fragment, deferred=True,
                                           logical_id=delivery.logical_id))
        return ()

    def process_reasoning(self, delivery, stage="reasoning", schema=ReasoningResult, memory=None, inspect=None):
        pending = deque([delivery])
        original_refs = set(delivery.refs)
        draft, visible, processed, fragment = None, set(), 0, None
        while pending:
            packet = pending.popleft()
            live = self.pool.eligible_requests(packet, self.state.paths)
            if packet.requests and not live and not packet.discover:
                if fragment:
                    fragment.skipped.update(packet.refs)
                    self.pool.record_progress(fragment.record(packet, pending))
                continue
            packet = replace(packet, requests=live)
            if processed and (not self.remaining() or
                              self.ledger.usage["replay_steps"] >= self.cfg.search.max_replay_steps):
                self.reasoning_failure(stage, "budget_exhausted", packet)
                self.trace.event("delivery_unavailable", **packet.export(), reason="budget_exhausted")
                fragment.fail(packet, "budget_exhausted")
                if stage == "reasoning" and packet.final_fragment:
                    self.state.apply(None, packet, set(), self.action_opportunity,
                                     failure="budget_exhausted", fragment=fragment)
                self.pool.record_progress(fragment.record(packet, pending))
                if stage == "agent":
                    draft = None
                continue
            call, visible = self.reason_input(packet, stage, schema, memory, inspect,
                                              original_refs - set(packet.refs), fragment)
            over_cap = call.input_tokens > self.cfg.budget.reasoning_max_input
            split = self.split_delivery(packet) if over_cap else ()
            if split:
                if fragment is None:
                    fragment = FragmentContext(packet)
                pending.extendleft(reversed(split))
                self.trace.event("delivery_split", **packet.export(), parts=[part.export() for part in split])
                continue

            if fragment and not over_cap:
                packed = json.loads(call.user)["delivery"]
                packet = replace(packet, carried_refs=tuple(packed["carried_refs"]))
            self.trace.step += 1
            self.ledger.usage["reasoning_steps"] += 1
            if processed:
                self.ledger.usage["replay_steps"] += 1
            processed += 1
            draft, ids, status = None, [], "input_budget"
            if not over_cap:
                self.trace.event("reasoning_started", **packet.export(), stage=stage,
                                 estimated_input=call.input_tokens)
                draft, ids, status = self.ledger.ask(call, schema, **self.ledger.reserve())
            problems = {key: self.pool.problem(self.state.paths[key[0]], packet.result_id)
                        for key in packet.requests}
            failure = None
            if not draft:
                failure = self.reasoning_failure(stage, status, packet)
                if fragment:
                    fragment.fail(packet, failure)
                if status == "input_budget":
                    self.trace.event("reasoning_input_budget", delivery_id=packet.id, estimated_input=call.input_tokens,
                                     input_limit=self.cfg.budget.reasoning_max_input)
                if not ids:
                    self.trace.event("delivery_unavailable", **packet.export(), reason=failure)
            elif fragment:
                fragment.observe(packet, draft, visible, self.trace)
            accepted = []
            if stage == "agent" and ids:
                self.inspectable_nodes = set(json.loads(call.user)["inspectable_nodes"])
            if stage == "reasoning":
                rejected = self.trace.rejected_count
                accepted = self.state.apply(draft, packet, visible, self.action_opportunity,
                                            path_proposals=self.cfg.method == "co_explore_v03",
                                            failure=failure, fragment=fragment)
                if draft and self.trace.rejected_count > rejected:
                    self.reasoning_failures["reasoning_invalid"] += 1
            elif draft:
                self.state.proposal_count += len(draft.targets)
                rejected = self.trace.rejected_count
                for target in draft.targets[:self.cfg.search.max_new_targets_per_step]:
                    self.state.add_discovered_target(target, visible, packet)
                if self.trace.rejected_count > rejected:
                    self.reasoning_failures["reasoning_invalid"] += 1
                if stage == "agent":
                    memory = draft.memory
                    if not packet.final_fragment:
                        draft = None
            positive = {(item["path_id"], item["version"]) for item in accepted
                        if item["op"] in {"bind", "complete"}}
            incomplete = {key for key in problems if fragment and fragment.failure_for(key)} - positive
            if any(item["op"] == "defer" for item in accepted):
                self.reasoning_failures["incomplete_reasoning"] += 1
            if ids:
                self.pool.consumed_delivery(packet, problems if draft else {}, incomplete)
            if fragment:
                if draft:
                    for key in packet.requests:
                        if key not in incomplete and not self.pool.active(key):
                            fragment.pending.pop(key, None)
                self.pool.record_progress(fragment.record(packet, pending))
            self.commit_state("reasoning_paths", "targets")
        return draft, visible

    def reasoning_failure(self, stage, status, delivery):
        reason = {"invalid": "reasoning_invalid", "error": "reasoning_error",
                  "budget": "budget_exhausted"}.get(status, status)
        self.reasoning_failures[reason] += 1
        self.trace.reject(stage, reason, delivery=delivery.id)
        return reason

    def result_delivery(self, result, requests, *, discover=True, reuse_type="new"):
        result_id = result["result_id"]
        ex = self.pool.executions[result_id]
        cap = self.cfg.search.max_paths_per_delivery
        for offset in range(cap, len(requests), cap):
            self.pool.queue.append(self.pool.new_delivery(result_id, result_refs(result),
                requests[offset:offset+cap], "exact", False, ex.spec.node_id, deferred=True))
        return self.pool.new_delivery(result_id, result_refs(result), requests[:cap],
                                      reuse_type, discover and result["status"] == "ok", ex.spec.node_id)

    def replay(self):
        pool, state = self.pool, self.state
        while pool.queue:
            batch = pool.queue.popleft()
            if not batch.deferred and not self.feedback_enabled:
                continue
            active = pool.eligible_requests(batch, state.paths)
            if active:
                return replace(batch, requests=active)
        matches = {}
        for key, spec in sorted(pool.requests.items()):
            path = state.paths[key[0]]
            call = self.operators.prepare(spec, self.claim)
            reused = pool.reused(spec, path, call)
            if reused:
                matches.setdefault((*reused, spec.node_id), []).append(key)
            elif not pool.can_schedule(spec, guided_enabled=self.guided_enabled):
                reason = ("no_legal_action" if pool.can_execute(spec) else "action_attempts_exhausted")
                state.close(path, "suspended", reason)
        if matches:
            (result_id, refs, kind, anchor), keys = next(iter(matches.items()))
            return pool.new_delivery(result_id, refs, keys[:self.cfg.search.max_paths_per_delivery],
                                     kind, False, anchor)
        return None

    def remaining(self):
        usage, search = self.ledger.usage, self.cfg.search
        return usage["reasoning_steps"] < search.max_reasoning_steps and self.ledger.can()

    def execute(self, spec, mode, call, counts):
        ex = self.pool.begin(spec, mode, call, counts)
        self.ledger.usage["semantic_ops"] += 1
        requests = self.pool.matching(spec)
        raw, ids, status = self.operators.execute(spec, call, self.ledger, self.ledger.reserve(reasoning=True))
        result = self.graph.add_result(ex, raw, status, ids)
        self.pool.commit(ex, result)
        self.trace.event("semantic_committed", result=result,
                         structure=[self.graph.lookup(ref) for ref in result_refs(result)])
        self.commit_state("semantic_graph")
        return self.result_delivery(result, requests)

    def co_explore(self):
        self.process_reasoning(self.pool.new_delivery(refs=[ROOT]))
        c = self.cfg.search
        while self.remaining():
            if self.ledger.usage["replay_steps"] < c.max_replay_steps:
                replay = self.replay()
                if replay and self.ledger.can(**self.ledger.reserve(reasoning=True)):
                    self.ledger.usage["replay_steps"] += 1
                    self.process_reasoning(replay)
                    continue
                if replay:
                    self.trace.event("replay_unserviceable", **replay.export(), reason="budget_exhausted")
                    for key in replay.requests:
                        self.state.close(self.state.paths[key[0]], "suspended", "replay_budget_exhausted")
            elif self.pool.queue:
                while self.pool.queue:
                    delivery = self.pool.queue.popleft()
                    self.trace.event("replay_unserviceable", **delivery.export(), reason="replay_limit")
                    for key in delivery.requests:
                        if self.pool.active(key):
                            self.state.close(self.state.paths[key[0]], "suspended", "replay_limit")
            if self.ledger.usage["semantic_ops"] >= c.max_semantic_ops:
                return "semantic_budget_exhausted"
            guided, opened = self.executable_frontiers()
            if not guided and not opened:
                self.record_frontier([], [], [0, 0])
                return "no_legal_action"
            choice, call, counts = self.select(guided, opened, c.epsilon)
            self.record_frontier(guided, opened, counts)
            if choice is None:
                return "budget_exhausted"
            spec, mode = choice
            self.process_reasoning(self.execute(spec, mode, call, counts))
        return "budget_exhausted"

    def record_frontier(self, guided, opened, counts):
        if counts[0]:
            reason = None
        elif not self.guided_enabled:
            reason = "guided_disabled"
        elif not self.pool.requests:
            reason = "no_active_requests"
        elif not guided:
            reason = "active_requests_have_no_eligible_operator_or_attempt"
        else:
            reason = "guided_actions_do_not_fit_budget"
        blocked = []
        if not counts[0]:
            for key, spec in sorted(self.pool.requests.items()):
                cause = ("guided_disabled" if not self.guided_enabled else
                         "operator_unavailable" if not self.operators.available(spec) else
                         "base_attempts_exhausted" if not self.pool.can_execute(spec) else
                         "action_does_not_fit_budget")
                blocked.append({"path_id": key[0], "path_version": key[1],
                                "action": spec.model_dump(mode="json"), "reason": cause})
        self.trace.event("frontier_evaluated", eligible=[len(guided), len(opened)], affordable=counts,
                         active_requests=len(self.pool.requests), no_guided_reason=reason,
                         blocked_requests=blocked)

    def executable_frontiers(self, *, guided_enabled=None):
        guided, opened = self.pool.frontiers(guided_enabled=guided_enabled)
        return list(filter(self.operators.available, guided)), list(filter(self.operators.available, opened))

    def select(self, guided, opened, epsilon):
        reserve = self.ledger.reserve(reasoning=True)
        calls = {spec.key: self.operators.prepare(spec, self.claim) for spec in [*guided, *opened]}
        affordable = {spec.key for spec in [*guided, *opened]
                      if self.operators.affordable(spec, calls[spec.key], self.ledger, reserve)}
        filtered_guided = [spec for spec in guided if spec.key in affordable]
        filtered_open = [spec for spec in opened if spec.key in affordable]
        choice = choose_new_action(filtered_guided, filtered_open, epsilon, self.pool.rng)
        return choice, calls[choice[0].key] if choice else None, [len(filtered_guided), len(filtered_open)]

    def direct(self, stage):
        while self.remaining():
            delivery = self.pool.new_delivery(refs=[ROOT])
            draft, _ = self.process_reasoning(delivery, stage, DirectResult)
            if stage == "direct" or not draft or not draft.targets:
                return "direct_complete"
        return "budget_exhausted"

    def open_semantic_baseline(self):
        self.process_reasoning(self.pool.new_delivery(refs=[ROOT]))
        return self.semantic_baseline()

    def semantic_baseline(self):
        while self.remaining() and self.ledger.usage["semantic_ops"] < self.cfg.search.max_semantic_ops:
            _, opened = self.executable_frontiers(guided_enabled=False)
            if not opened:
                return "no_legal_action"
            choice, call, counts = self.select([], opened, 1)
            if not choice:
                return "budget_exhausted"
            self.process_reasoning(self.execute(choice[0], "open", call, counts),
                                   "semantic_search", DirectResult)
        return "budget_exhausted"

    def agent(self):
        delivery = self.pool.new_delivery(refs=[ROOT])
        memory, inspect = None, None
        seen, inspected = set(), set()
        while self.remaining():
            draft, visible = self.process_reasoning(delivery, "agent", AgentResult, memory, inspect)
            if not draft:
                return "agent_no_decision"
            memory, inspect = draft.memory, draft.inspect_node
            try:
                if draft.action and inspect:
                    raise ValueError("agent requested both an action and an inspection")
                if inspect:
                    if inspect not in self.inspectable_nodes or inspect in inspected:
                        raise ValueError("unknown or already inspected node")
                    inspected.add(inspect)
                    delivery = self.pool.new_delivery(refs=[inspect], anchor=inspect)
                    self.trace.event("graph_inspected", node_id=inspect)
                    continue
                if not draft.action:
                    return "agent_finished"
                spec = self.graph.validate_action(draft.action, visible)
            except ValueError as exc:
                self.trace.reject("agent", exc)
                delivery = self.pool.new_delivery(refs=[ROOT])
                inspect = None
                continue
            if not self.remaining():
                break
            call = self.operators.prepare(spec, self.claim)
            path = {"lineage_id": "agent", "missing": repr(spec.key)}
            reused = self.pool.reused(spec, path, call)
            if reused and (spec.key, reused[0]) not in seen and (
                    self.ledger.usage["replay_steps"] < self.cfg.search.max_replay_steps
                    and self.ledger.can(**self.ledger.reserve(reasoning=True))):
                result_id, refs, kind = reused
                seen.add((spec.key, result_id))
                self.pool.consumed.add(self.pool.problem(path, result_id))
                self.ledger.usage["replay_steps"] += 1
                delivery = self.pool.new_delivery(result_id, refs, (), kind, False, spec.node_id)
                continue
            if (self.ledger.usage["semantic_ops"] >= self.cfg.search.max_semantic_ops
                    or not self.operators.affordable(spec, call, self.ledger, self.ledger.reserve(reasoning=True))):
                return "budget_exhausted"
            if not self.pool.can_execute(spec):
                self.trace.reject("agent", "action exhausted", spec=spec.model_dump(mode="json"))
                delivery = self.pool.new_delivery(refs=[spec.node_id], anchor=spec.node_id, discover=False)
                continue
            delivery = self.execute(spec, "guided", call, [1, 0])
            seen.add((spec.key, delivery.result_id))
            self.pool.consumed.add(self.pool.problem(path, delivery.result_id))
        return "budget_exhausted"

    def run(self):
        issue = self.initialize()
        if issue:
            status = issue if issue in {"unsupported_claim", "budget_too_small"} else "error"
            return self.finish(status, issue)

        methods = {"co_explore_v03": self.co_explore, "semantic_search": self.semantic_baseline,
                   "open_semantic_search": self.open_semantic_baseline,
                   "strong_search_agent": self.agent, "direct_llm": lambda: self.direct("direct"),
                   "reasoning_direct": lambda: self.direct("reasoning_direct")}
        stop = methods[self.cfg.method]()
        for path_id in sorted(self.state.open_paths):
            self.state.close(self.state.paths[path_id], "suspended", stop)
        if not self.state.targets:
            return self.finish("no_targets", stop)
        self.challenges, self.generation_status = generate(self.cfg, self.trace, self.ledger, self.state)
        return self.finish("ok" if self.challenges else "no_challenges", stop)

    def failure_reason(self, status, stop):
        if status == "no_targets":
            for reason in ("input_budget", "reasoning_invalid", "reasoning_error", "budget_exhausted", "incomplete_reasoning"):
                if self.reasoning_failures[reason]:
                    return reason
            return "no_targets"
        if status == "no_challenges":
            if self.generation_status in {"generation_budget", "generation_budget_exhausted"}:
                return "budget_exhausted"
            return self.generation_status
        if status == "budget_too_small":
            return "budget_exhausted"
        if status == "error":
            return "budget_exhausted" if stop == "analysis_budget" else stop
        return None

    def finish(self, status, stop):
        trace = self.trace
        targets = list(self.state.targets.values()) if self.state else []
        usage = self.ledger.usage
        failure = self.failure_reason(status, stop)
        self.commit_state("semantic_graph", "reasoning_paths", "targets")
        trace.event("run_stopped", status=status, stop_reason=stop, usage=usage,
                    generation_status=self.generation_status, failure_reason=failure)
        metrics = {"status": status, "stop_reason": stop, "usage": usage,
                   "failure_reason": failure, "reasoning_failures": dict(self.reasoning_failures),
                   "generation_status": self.generation_status,
                   "target_pool": self.state.target_stats() if self.state else {"proposed": 0, "unique": 0, "merged": 0, "rejected_or_capped": 0},
                   "elapsed_seconds": perf_counter() - self.started,
                   "node_count": len(self.graph.nodes), "edge_count": len(self.graph.edges),
                   "slot_count": len(self.graph.slots), "path_count": len(self.state.paths) if self.state else 0,
                   "target_count": len(targets), "challenge_count": len(self.challenges),
                   "action_modes": dict(self.pool.mode_counts), "rejected_count": trace.rejected_count}
        data = {"config.json": self.cfg.model_dump(), "claim.json": self.claim or {
                    "claim_id": self.claim_id, "original_claim": self.original},
                "semantic_graph.json": self.graph.export(),
                "reasoning_paths.json": self.state.export() if self.state else empty_reasoning(),
                "actions.json": self.pool.export(), "targets.json": targets,
                "challenges.json": self.challenges, "metrics.json": metrics}
        if not self.cfg.output.save_snapshots:
            data = {name: value for name, value in data.items() if name in {"metrics.json", "challenges.json"}}
        for name, value in data.items():
            trace.snapshot(name, value)
        files = sorted(p.name for p in trace.directory.iterdir()) if trace.directory else []
        trace.snapshot("manifest.json", {"schema_version": "0.3.5", "run_id": trace.run_id,
                       "method": self.cfg.method, "claim_id": self.claim_id, "seed": self.cfg.seed,
                       "model": getattr(self.ledger.transport, "model", self.cfg.model),
                       "provider": getattr(self.ledger.transport, "contract", {}),
                       "code_revision": revision() if trace.directory else None, "prompt_version": VERSION,
                       "prompt_hash": digest(PROMPTS), "config_hash": self.identity,
                       "registry_hash": self.graph.registry.hash, "started_at": trace.started_at,
                       "fgd": {"local_enabled": self.operators.local is not None,
                               "local_version": getattr(self.operators.local, "version", None),
                               "fallback_enabled": self.cfg.fgd.fallback_enabled},
                       "search_policy": {"guided_actions": self.guided_enabled,
                                         "cache_feedback": self.feedback_enabled},
                       "finished_at": utc_now(), "files": [*files, "manifest.json"], "status": status})
        return RunResult(run_id=trace.run_id, status=status, stop_reason=stop, failure_reason=failure,
                         challenges=self.challenges,
                         targets=targets, usage=usage, output_dir=str(trace.directory) if trace.directory else None)


def empty_reasoning():
    return {"paths": [], "conditions": [], "children": {}, "node_to_paths": {}, "open_paths": []}


def run(claim: str, config: Config, *, claim_id="C001", output_dir="runs",
        transport=None, registry=None, local_fgd=None, legacy_config=None) -> RunResult:
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("claim must be a non-empty string")
    trace = Trace(config, claim_id, output_dir)
    if transport is None:
        legacy = legacy_config or load_legacy_config(os.environ.get("CFQG_PROVIDER_CONFIG", "config.json"))
        transport = ProviderTransport(legacy, config, trace)
        if registry is None:
            registry = load_registry(resolve_path(legacy, legacy["registry_path"]))
    if local_fgd is None and (config.fgd.fst_path or config.fgd.nltk_data):
        local_fgd = configured_fgd(config.fgd)
    engine = Engine(claim, claim_id, config, trace, registry or load_registry(), transport, local_fgd)
    try:
        return engine.run()
    except (KeyboardInterrupt, OSError) as exc:
        trace.reject("run", type(exc).__name__)
        if engine.state:
            for path_id in sorted(engine.state.open_paths):
                engine.state.close(engine.state.paths[path_id], "suspended", "error")
        return engine.finish("error", "interrupted" if isinstance(exc, KeyboardInterrupt) else "io_error")
