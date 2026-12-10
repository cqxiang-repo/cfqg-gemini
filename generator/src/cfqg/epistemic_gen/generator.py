import json
from collections import Counter
from typing import Literal

from pydantic import ValidationError, create_model

from . import prompts
from .llm import LLMClient, LLMError
from .schema import (
    TYPE1, CandidateLogicDraft, ChallengeCard, DiagnosticFeedbackPacket, Draft,
    GenerationResult, GeneratorConfig, PackagedUtteranceDraft, Stage1ADraft, batch_schema, decomposition_schema, packaging_schema,
)
from .selector import (
    PRESCRIPTIONS, RankedLogic, align_scenarios, allowed_mechanisms, expression_errors,
    flatten_anchors, language_script, normalized, screen_logic, select_portfolio,
)


def validation_details(error: ValidationError) -> list[dict]:
    return [
        {"path": list(item["loc"]), "type": item["type"]}
        for item in error.errors(include_input=False, include_context=False, include_url=False)
    ]


class Run:
    def __init__(self, client: LLMClient, config: GeneratorConfig, claim: str, context: str):
        self.client, self.config = client, config
        self.source = {"claim": claim, "context": context}
        self.calls: list[dict] = []
        self.rejections: list[dict] = []
        self.counts: Counter[str] = Counter()
        self.feedback: list[dict] = []
        self.draft: Stage1ADraft | None = None
        self.scenarios: list[str] = []

    @property
    def remaining(self) -> int:
        return self.config.max_total_llm_calls - len(self.calls)

    def reject(self, stage: str, code: str, item=None, **details) -> None:
        self.counts[code] += 1
        self.rejections.append({"stage": stage, "code": code, "item": item, **details})

    def call(self, stage: str, system: str, payload: dict, schema: dict, temperature: float) -> dict | None:
        if self.remaining == 0:
            raise RuntimeError("CFQG attempted to exceed its LLM call budget")
        record = {"stage": stage, "total_tokens": None}
        self.calls.append(record)
        try:
            response = self.client.complete(
                stage=stage, system=system, payload={**self.source, **payload},
                schema=schema, temperature=temperature,
            )
            record["total_tokens"] = response.total_tokens
            data = json.loads(response.content)
            if isinstance(data, dict):
                return data
            self.reject(stage, "ERR_INVALID_RESPONSE", detail="Expected a JSON object")
        except LLMError as error:
            record["total_tokens"] = error.total_tokens
            self.reject(stage, "ERR_LLM_CALL", detail=str(error))
        except OSError as error:
            self.reject(stage, "ERR_LLM_CALL", detail=type(error).__name__)
        except (TypeError, UnicodeError, json.JSONDecodeError):
            self.reject(stage, "ERR_INVALID_RESPONSE", detail="Expected a valid JSON object")
        return None

    def validate(self, stage: str, model: type[Draft], data, **details) -> Draft | None:
        try:
            return model.model_validate(data)
        except ValidationError as error:
            self.reject(stage, "ERR_INVALID_DRAFT", data, errors=validation_details(error), **details)
            return None

    def batch(self, stage: str, system: str, payload: dict, field: str,
              schema: dict, limit: int, temperature: float) -> list:
        response = self.call(
            stage, system, payload, schema,
            temperature,
        )
        if response is None:
            return []
        if set(response) != {field} or not isinstance(response[field], list):
            self.reject(stage, "ERR_INVALID_ENVELOPE", response, expected_field=field)
            return []
        items = response[field]
        if len(items) > limit:
            self.reject(stage, "ERR_BATCH_LIMIT", limit=limit, returned=len(items))
        return items[:limit]

    def propose(self, anchors, instance_access: bool) -> list[RankedLogic]:
        mechanisms = allowed_mechanisms(instance_access)
        wire_item = create_model(
            "RoutedCandidate", __base__=CandidateLogicDraft, mechanism=(Literal[mechanisms], ...),
        )
        proposal_schema = batch_schema("LogicProposalBatch", "proposals", wire_item, self.config.proposal_pool_size)
        system = prompts.PROPOSE + "\n" + "\n".join(
            f"{mechanism}: {prompts.MECHANISM_GUIDES[mechanism]}" for mechanism in mechanisms
        )
        anchor_map = {anchor.anchor_id: anchor for anchor in anchors}
        valid: list[RankedLogic] = []
        known_premises: set[str] = set()
        packet = None

        for round_index in range(self.config.max_logic_replenish_rounds + 1):
            stage = "propose" if packet is None else "replenish"
            locked = set(packet.locked_anchor_ids) if packet else set()
            payload = {
                "latent_scenarios": self.scenarios,
                "anchors": [anchor.model_dump() for anchor in anchors if anchor.anchor_id not in locked],
                "allowed_mechanisms": mechanisms,
                "proposal_limit": self.config.proposal_pool_size,
            }
            if packet:
                payload["feedback"] = packet.model_dump()

            before = self.counts.copy()
            items = self.batch(
                stage, system, payload, "proposals", proposal_schema, self.config.proposal_pool_size,
                self.config.temperature_propose,
            )
            passed = []
            for index, raw in enumerate(items, start=1):
                item = self.validate(stage, CandidateLogicDraft, raw)
                if item is None:
                    continue
                if item.anchor_id in locked:
                    self.reject(stage, "ERR_LOCKED_ANCHOR", raw)
                    continue
                screened = screen_logic(
                    item, anchor_map, instance_access, len(self.scenarios), f"P{round_index + 1}_{index}",
                )
                if isinstance(screened, str):
                    self.reject(stage, screened, raw)
                else:
                    passed.append(screened)

            for row in sorted(passed, key=lambda item: item.rank_key):
                premise = normalized(row.logic.false_premise)
                if not premise or premise in known_premises:
                    self.reject(stage, "ERR_DUPLICATE_PREMISE", row.logic.model_dump())
                else:
                    known_premises.add(premise)
                    valid.append(row)

            covered = {row.anchor.anchor_id for row in valid}
            if (len(valid) >= self.config.target_k or self.remaining <= 1
                    or len(covered) == len(anchors) or round_index == self.config.max_logic_replenish_rounds):
                break
            dead = (self.counts - before).most_common(1)
            cause = dead[0][0] if dead else ""
            packet = DiagnosticFeedbackPacket(
                locked_anchor_ids=[key for key in anchor_map if key in covered],
                uncovered_anchors_and_mechanisms={
                    key: list(mechanisms) for key in anchor_map if key not in covered
                },
                failure_prescription=PRESCRIPTIONS.get(cause, "仅针对未覆盖锚点补齐并完整填写审计。"),
            )
            self.feedback.append(packet.model_dump())
        return valid

    def package(self, selected: list[RankedLogic], instance_access: bool) -> dict[str, PackagedUtteranceDraft]:
        accepted: dict[str, PackagedUtteranceDraft] = {}
        pending = {row.candidate_id: row for row in selected}
        previous_errors: dict[str, list[str]] = {}
        threshold = min(self.config.target_k, len(selected))

        for attempt in range(self.config.max_expression_repairs + 1):
            if not pending or self.remaining == 0 or len(accepted) >= threshold:
                break
            stage = "package" if attempt == 0 else "repair"
            candidates = [
                {"candidate_id": key, "anchor": row.anchor.model_dump(), "logic": row.logic.model_dump(),
                 **({"errors": previous_errors[key]} if attempt else {})}
                for key, row in pending.items()
            ]
            items = self.batch(
                stage, prompts.PACKAGE if attempt == 0 else prompts.REPAIR,
                {"b_has_instance_access": instance_access, "latent_scenarios": self.scenarios, "candidates": candidates},
                "utterances", packaging_schema(
                    {key: row.logic.mechanism for key, row in pending.items()}, instance_access,
                ), len(pending), self.config.temperature_package,
            )
            errors: dict[str, list[str]] = {}
            for raw in items:
                key = raw.get("candidate_id") if isinstance(raw, dict) else None
                if not isinstance(key, str) or key not in pending:
                    self.reject(stage, "ERR_UNKNOWN_CANDIDATE", raw)
                    continue
                if key in accepted:
                    self.reject(stage, "ERR_DUPLICATE_EXPRESSION", raw)
                    continue
                item = self.validate(stage, PackagedUtteranceDraft, raw, candidate_id=key)
                if item is None:
                    errors[key] = ["ERR_INVALID_DRAFT"]
                    continue
                row = pending[key]
                reasons = expression_errors(item, row, self.source["claim"], instance_access)
                if item.anchor_id != row.anchor.anchor_id:
                    reasons.insert(0, "ERR_ANCHOR_MISMATCH")
                if reasons:
                    errors[key] = reasons
                    for reason in reasons:
                        self.reject(stage, reason, raw)
                else:
                    accepted[key] = item

            pending = {key: row for key, row in pending.items() if key not in accepted}
            for key in pending:
                if key not in errors:
                    self.reject(stage, "ERR_MISSING_EXPRESSION", candidate_id=key)
                    errors[key] = ["ERR_MISSING_EXPRESSION"]
            previous_errors = errors
        return accepted

    def result(self, cards: list[ChallengeCard] | None = None) -> GenerationResult:
        scope = self.draft.scope_check if self.draft else "in_scope"
        out_of_scope = scope != "in_scope"
        return GenerationResult(
            claim=self.source["claim"], provided_context=self.source["context"],
            status="out_of_scope" if out_of_scope else "ok" if cards else "no_valid_candidate",
            out_of_scope_reason=scope, latent_scenarios=self.scenarios, cards=cards or [],
            b_has_instance_access=None if out_of_scope or not self.draft else self.draft.b_has_instance_access,
            llm_calls_used=len(self.calls), total_tokens_used=sum(c["total_tokens"] or 0 for c in self.calls),
            diagnostics={"calls": self.calls, "dead_reason_counts": dict(self.counts),
                         "rejections": self.rejections, "logic_feedback": self.feedback,
                         "scope_explanation": self.draft.scope_explanation if self.draft else None,
                         "b_access_reason": self.draft.b_access_reason if self.draft and not out_of_scope else None},
        )


def make_card(index: int, row: RankedLogic, item: PackagedUtteranceDraft,
              scenario_count: int, claim: str) -> ChallengeCard:
    anchor, logic = row.anchor, row.logic
    dimension = anchor.index_dimension
    phase = f"L1:{anchor.scene_name}:{dimension}" if anchor.scene_name else f"L0:{dimension}"
    grounding = logic.verifier_grounding_note
    if logic.mechanism == TYPE1:
        replacement = (
            f"若默认值「{item.replaceable_span}」碰巧为真，请替换为你确知不符的同类别设定。"
            if language_script(claim) == "CJK" else
            f"If the default “{item.replaceable_span}” happens to be true, replace it with a value "
            "of the same kind that your own knowledge or records rule out."
        )
        grounding = f"{grounding}\n{replacement}"
    elif normalized(logic.assumed_baseline) not in normalized(grounding):
        baseline = (
            f"判别基准为「{logic.assumed_baseline}」。" if language_script(claim) == "CJK"
            else f"Verification baseline: {logic.assumed_baseline}"
        )
        grounding = f"{grounding}\n{baseline}"
    return ChallengeCard(
        card_id=f"C{index}", anchor_id=anchor.anchor_id, anchor_layer=anchor.anchor_layer,
        phase_or_holistic_dim=phase, index_dimension=dimension, mechanism=logic.mechanism,
        utterance=item.utterance, pragmatic_quadrant=item.pragmatic_quadrant,
        false_premise=logic.false_premise, replaceable_span=item.replaceable_span,
        verifier_grounding=grounding, pareto_tier=row.tier,
        expected_true_refutation=item.expected_true_refutation, expected_liar_behavior=item.expected_liar_behavior,
        scenario_coverage=f"{row.strong + row.partial}/{scenario_count} non-blind ({row.strong} strong, {row.partial} partial)",
    )


class EpistemicGenerator:
    def __init__(self, client: LLMClient, config: GeneratorConfig | None = None):
        self.client = client
        self.config = config if config is not None else GeneratorConfig()

    def generate(self, claim: str, context: str = "") -> GenerationResult:
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("claim must be a non-empty string")
        if not isinstance(context, str):
            raise ValueError("context must be a string")
        run = Run(self.client, self.config, claim, context)
        data = run.call(
            "decompose", prompts.DECOMPOSE, {}, decomposition_schema(),
            self.config.temperature_decompose,
        )
        if data is None:
            return run.result()
        run.draft = run.validate("decompose", Stage1ADraft, data)
        if run.draft is None or run.draft.scope_check != "in_scope":
            return run.result()
        run.scenarios = align_scenarios(run.draft)
        if not run.scenarios:
            run.reject("decompose", "ERR_SCENARIO_COUNT", run.draft.latent_scenarios)
            return run.result()
        anchors = flatten_anchors(run.draft)
        if not anchors:
            run.reject("decompose", "ERR_NO_ANCHORS")
            return run.result()

        instance_access = run.draft.b_has_instance_access
        valid = run.propose(anchors, instance_access)
        selected = select_portfolio(valid, self.config.packaging_pool_size)
        accepted = run.package(selected, instance_access)
        finalists = select_portfolio(
            [row for row in selected if row.candidate_id in accepted], self.config.target_k,
        )
        return run.result([
            make_card(index, row, accepted[row.candidate_id], len(run.scenarios), claim)
            for index, row in enumerate(finalists, start=1)
        ])
