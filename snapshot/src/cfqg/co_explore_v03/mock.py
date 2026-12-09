"""Deterministic software fixture, independent of provider and corpus assets."""
import json

from .trace import dumps


class ScriptedTransport:
    model = "scripted-mock"

    def __init__(self, responses=None):
        self.responses = {stage: iter(items) for stage, items in (responses or {}).items()}
        self.calls = []

    def request(self, call, call_id):
        data = json.loads(call.user)
        self.calls.append((call.stage, data))
        if call.stage in self.responses:
            try:
                draft = next(self.responses[call.stage])
            except StopIteration as exc:
                raise AssertionError(f"Unexpected fixture call {call.stage}") from exc
            if isinstance(draft, Exception):
                raise draft
        else:
            draft = self.default(call.stage, data)
        response = draft if isinstance(draft, str) else dumps(draft)
        return response, {"prompt_tokens": call.input_tokens, "completion_tokens": max(1, len(response) // 4)}

    def default(self, stage, data):
        if stage == "analysis":
            claim = data["claim"]
            return {"root": {"text": claim[:300], "kind": "situation", "participants": {"claimant": ["A"]},
                             "atomic_roles": {"x": "A", "others": []}, "object_refs": []},
                    "entities": [{"id": "A", "label": "声明者", "kind": "person"},
                                 {"id": "B", "label": "核验者", "kind": "person"}],
                    "commitments": [{"id": "draft1", "text": claim[:300], "source_span": claim[:300]}],
                    "disclosed_information": [], "unresolved_interpretations": [],
                    "verifier_relation": "未说明", "scope_status": "supported"}
        if stage == "expansion":
            return {"candidates": []}
        if stage == "fgd_fallback":
            return {"slots": []}
        if stage == "generation":
            chinese = any("\u3400" <= char <= "\u9fff" for char in data["claim"])
            return {"challenges": [{
                "target_id": target["id"], "support_id": target["supports"][0]["id"],
                "false_premise": "当时最常用的是【CF_VALUE】。" if chinese else "The common one was 【CF_VALUE】.",
                "utterance": "还记得当时最常用的【CF_VALUE】吗？" if chinese else "Remember the common one, 【CF_VALUE】?",
                "placeholder_description": "由 B 填写一个确认错误的实例" if chinese else "a value B confirms is false",
                "usage_conditions": [], "expected_response": "A 可能纠正或表示不确定。" if chinese else "A may correct it."
            } for target in data["targets"][:data["max_challenges"]]], "rejected": []}
        target = self.target()
        if stage == "reasoning":
            return {"continuations": [], "new_paths": [],
                    "direct_targets": [target] if data["delivery"]["reuse_type"] == "root" else []}
        if stage == "agent":
            return {"memory": "Fixture completed.", "targets": [target], "action": None, "inspect_node": None}
        return {"targets": [] if data["existing_targets"] else [target]}

    @staticmethod
    def target(ref="N0"):
        return {"proposition_schema": "实际经历中具有代表性的具体实例", "semantic_refs": [ref],
                "commitment_refs": ["c1"], "claimant_access_if_true": "A 实际参与时可能接触当时使用的实例",
                "claimant_access_without_experience": "A 未参与时可能从转述得知",
                "verifier_confirmation": "B 可用事件记录确认实例不适用", "added_conditions": [
                    {"kind": "verifier_access", "text": "B 能确认实例适用范围", "source_refs": ["c1"]}],
                "construction_mode": "private_template", "counterfactual_strategy": "替换为 B 确认错误的实例"}
