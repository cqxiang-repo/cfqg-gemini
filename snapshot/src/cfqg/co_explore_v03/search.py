"""Request identity, result reuse, and seeded two-frontier scheduling."""
import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from random import Random

from cfqg.utils import digest, normalize
from .schema import Action
from .semantic import result_refs, satisfies


@dataclass(frozen=True)
class Execution:
    id: str
    spec: Action
    attempt: int
    mode: str
    input_hash: str
    config_hash: str
    context: str


@dataclass(frozen=True)
class Delivery:
    id: str
    action_id: str | None
    result_id: str | None
    refs: tuple
    requests: tuple
    reuse_type: str
    discover: bool
    anchor: str = "N0"
    final_fragment: bool = True
    deferred: bool = False
    logical_id: str | None = None
    carried_refs: tuple = ()

    @property
    def evidence_refs(self):
        return set(self.refs) | set(self.carried_refs)

    def export(self):
        return {"delivery_id": self.id, "action_id": self.action_id, "result_id": self.result_id,
                "delivered_refs": list(self.refs), "request_keys": [list(key) for key in self.requests],
                "reuse_type": self.reuse_type, "discover": self.discover, "anchor": self.anchor,
                "final_fragment": self.final_fragment, "deferred": self.deferred,
                "logical_delivery_id": self.logical_id or self.id, "carried_refs": list(self.carried_refs)}


def choose_new_action(guided, opened, epsilon, rng):
    guided = sorted(guided, key=lambda spec: spec.key)
    opened = sorted(opened, key=lambda spec: spec.key)
    if not guided and not opened:
        return None
    if opened and (not guided or rng.random() < epsilon):
        groups = defaultdict(list)
        for spec in opened:
            groups[spec.node_id].append(spec)
        return rng.choice(groups[rng.choice(sorted(groups))]), "open"
    return rng.choice(guided), "guided"


def problem_signature(missing, expected_result, condition_keys, action=None,
                      claimant_access_if_true="", claimant_access_without_experience="", verifier_confirmation=None):
    scopes = action.key[-2:] if action is not None else ((), ())
    return digest([normalize(missing), normalize(expected_result), sorted(set(condition_keys)),
                   scopes, normalize(claimant_access_if_true), normalize(claimant_access_without_experience), normalize(verifier_confirmation or '')])


class ActionPool:
    def __init__(self, graph, cfg, trace, identity):
        self.graph, self.cfg, self.trace, self.identity = graph, cfg, trace, identity
        self.rng = Random(cfg.seed)
        self.attempts, self.mode_counts = Counter(), Counter()
        self.requests, self.history, self.executions, self.results, self.cache = {}, [], {}, {}, {}
        self.delivered, self.consumed = set(), set()
        self.deliveries, self.delivery_progress, self.queue = [], [], deque()
        self.delivery_count = 0

    def request(self, path):
        spec = path["pending_action"]
        key = (path["id"], path["version"])
        self.requests[key] = spec
        record = {"path_id": key[0], "path_version": key[1], "action": spec.model_dump(mode="json")}
        self.history.append(record)
        self.trace.event("action_proposed", **record)

    def remove(self, path):
        self.requests.pop((path["id"], path["version"]), None)

    def can_execute(self, spec):
        cap = self.cfg.search.max_fgd_per_node if spec.operator == "fgd" else self.cfg.search.max_base_attempts
        return self.attempts[spec.base_key] < cap

    def can_schedule(self, spec, *, guided_enabled):
        return (self.can_execute(spec) and (guided_enabled or
                (not spec.actor_scope and not spec.object_scope and not self.has_unscoped_result(spec))))

    def active(self, key):
        return key in self.requests

    def matching(self, spec):
        return sorted(key for key, wanted in self.requests.items() if spec.key == wanted.key)

    def frontiers(self, *, guided_enabled=None):
        enabled = self.cfg.search.allow_guided_actions if guided_enabled is None else guided_enabled
        guided = {spec.key: spec for spec in self.requests.values() if enabled and self.can_execute(spec)}
        opened = [spec for node_id in sorted(self.graph.nodes) for spec in self.graph.legal_specs(node_id)
                  if self.can_schedule(spec, guided_enabled=False) and spec.key not in guided]
        return list(guided.values()), opened

    def has_unscoped_result(self, spec):
        return any(ex.spec.key == spec.key and self.results.get(ex.id, {}).get("status") == "ok"
                   for ex in self.executions.values())

    def begin(self, spec, mode, call, frontier_counts):
        self.attempts[spec.base_key] += 1
        self.mode_counts[mode] += 1
        action_id = f"A{len(self.executions) + 1}"
        execution = Execution(action_id, spec, self.attempts[spec.base_key], mode,
                              self.input_hash(call), self.identity, call.user)
        self.executions[action_id] = execution
        self.trace.event("action_selected", **self.export_execution(execution),
                         requested_by=self.matching(spec), frontier_sizes=frontier_counts)
        return execution

    @staticmethod
    def input_hash(call):
        return digest([call.system, call.user, call.max_output])

    def commit(self, ex, result):
        self.results[ex.id] = result
        key = (*ex.spec.key, ex.attempt, ex.input_hash, ex.config_hash)
        self.cache[key] = ex.id

    @staticmethod
    def problem(path, result_id):
        signature = path.get("problem_signature")
        if signature is None:
            signature = problem_signature(path["missing"], path.get("expected_result", ""),
                                          path.get("condition_ids", ()), path.get("pending_action"),
                                          path.get("claimant_access_if_true", ""), path.get("claimant_access_without_experience", ""),
                                          path.get("verifier_confirmation"))
        return (path["lineage_id"], signature, result_id)

    def eligible_requests(self, delivery, paths):
        return tuple(key for key in delivery.requests
                     if self.active(key) and paths[key[0]]["version"] == key[1]
                     and (delivery.result_id, *key) not in self.delivered
                     and self.problem(paths[key[0]], delivery.result_id) not in self.consumed)

    def reused(self, spec, path, call, exclude=None):
        """Exact replay has priority, followed by annotated subsets across scopes."""
        if not self.cfg.search.cache_feedback:
            return None
        compatible = None
        for action_id in reversed(self.cache.values()):
            ex, result = self.executions[action_id], self.results[action_id]
            if action_id == exclude or ex.config_hash != self.identity or ex.spec.base_key != spec.base_key:
                continue
            if self.problem(path, action_id) in self.consumed or result["status"] != "ok":
                continue
            if ex.spec.key == spec.key:
                if ex.input_hash == self.input_hash(call):
                    return action_id, tuple(result_refs(result)), "exact"
                continue
            if compatible is None:
                nodes = [ref for ref in result["node_ids"] if satisfies(spec, self.graph.node(ref))]
                edges = [ref for ref in result["edge_ids"] if self.graph.edges[ref]["tail"] in nodes]
                if nodes:
                    compatible = action_id, tuple(nodes + edges), "compatible_subset"
        return compatible

    def new_delivery(self, result_id=None, refs=(), requests=(), reuse_type="root",
                     discover=True, anchor="N0", final_fragment=True, deferred=False, logical_id=None):
        self.delivery_count += 1
        return Delivery(f"D{self.delivery_count}", result_id, result_id, tuple(refs),
                        tuple(requests), reuse_type, discover, anchor, final_fragment, deferred, logical_id)

    def consumed_delivery(self, delivery, problems, incomplete=()):
        for key, problem in problems.items():
            if key not in incomplete and (delivery.final_fragment or not self.active(key)):
                self.delivered.add((delivery.result_id, *key))
                self.consumed.add(problem)
        self.deliveries.append(delivery.export())
        self.trace.event("result_delivered", **delivery.export())

    def record_progress(self, record):
        self.delivery_progress.append(record)
        self.trace.event("delivery_progress", **record)

    @staticmethod
    def export_execution(ex):
        return {"action_id": ex.id, "spec": ex.spec.model_dump(mode="json"), "attempt": ex.attempt,
                "mode": ex.mode, "input_hash": ex.input_hash, "config_hash": ex.config_hash,
                "context_snapshot": json.loads(ex.context)}

    def export(self):
        return {"active_requests": [list(key) for key in sorted(self.requests)],
                "requests": self.history, "executions": [self.export_execution(e) for e in self.executions.values()],
                "results": list(self.results.values()), "deliveries": self.deliveries,
                "delivery_progress": self.delivery_progress,
                "base_attempts": [{"base_key": k, "attempts": v} for k, v in sorted(self.attempts.items())],
                "cache": [{"execution_key": k, "result_id": v} for k, v in self.cache.items()]}
