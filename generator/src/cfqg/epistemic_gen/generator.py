import json
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from time import perf_counter

from pydantic import ValidationError

from . import prompts
from .llm import LLMClient, LLMError, LLMResponse, token_count
from .schema import (
    TYPE1, AnchorItem, CandidateLogicDraft, ChallengeCard, ClaimAspect, DiagnosticFeedbackPacket, Draft,
    GenerationResult, GeneratorConfig, PackagedUtteranceDraft, Stage1ADraft,
    decomposition_schema, logic_proposal_schema, packaging_schema,
)
from .selector import (
    PREMISE_DIALOGUE, PRESCRIPTIONS, REPAIR_GUIDES, RankedLogic, align_scenarios, allowed_mechanisms,
    contradicts_claim, duplicate_premise, expression_errors, expression_signals, flatten_anchors,
    language_script, locked_claim_gaps, normalized, premise_signature, screen_logic, select_portfolio,
)


EXECUTION_ERRORS = frozenset({
    "ERR_LLM_CALL", "ERR_INVALID_RESPONSE", "ERR_INVALID_ENVELOPE", "ERR_INVALID_DRAFT",
    "ERR_BATCH_LIMIT", "ERR_SCOPE_STRUCTURE", "ERR_DUPLICATE_GAP", "ERR_SCENARIO_COUNT", "ERR_LOCKED_GAP",
    "ERR_EMPTY_SCENARIO", "ERR_DUPLICATE_SCENARIO", "ERR_MALFORMED_SCENARIO", "ERR_NO_ANCHORS",
    "ERR_AUDIT_INCONSISTENT", "ERR_UNKNOWN_CANDIDATE",
})


def reject_nonfinite_json(value: str):
    raise ValueError(f"Non-JSON numeric literal: {value}")


def validation_details(error: ValidationError) -> list[dict]:
    return [
        {"path": list(item["loc"]), "type": item["type"]}
        for item in error.errors(include_input=False, include_context=False, include_url=False)
    ]


class Run:
    def __init__(self, client: LLMClient, config: GeneratorConfig, claim: str, context: str):
        self.started = perf_counter()
        self.client, self.config = client, config
        self.source = {"claim": claim, "context": context}
        self.calls: list[dict] = []
        self.rejections: list[dict] = []
        self.counts: Counter[str] = Counter()
        self.feedback: list[dict] = []
        self.draft: Stage1ADraft | None = None
        self.scenarios: list[str] = []
        self.execution_errors: list[dict] = []
        self.expression_signal_counts: Counter[str] = Counter()
        self.trace = {
            "run_config": config.model_dump(),
            "prompt_version": prompts.VERSION,
            "decomposition_attempts": [],
            "stage1_draft": None,
            "unresolved_gaps": [],
            "latent_scenarios": [],
            "flattened_anchors": [],
            "proposal_rounds": [],
            "valid_ranked_logics": [],
            "preselected_candidate_ids": [],
            "packaging_results": None,
            "repair_results": None,
            "final_selected_candidate_ids": [],
            "call_usage": self.calls,
        } if config.save_full_trace else None

    @property
    def remaining(self) -> int:
        return self.config.max_total_llm_calls - len(self.calls)

    def reject(self, stage: str, code: str, item=None, **details) -> None:
        self.counts[code] += 1
        record = {"stage": stage, "code": code, **details}
        if code in EXECUTION_ERRORS:
            self.execution_errors.append(record)
        self.rejections.append({**record, "item": item if self.trace is not None else None})

    def call(self, stage: str, system: str, payload: dict, schema: dict, temperature: float) -> dict | None:
        if self.remaining == 0:
            raise RuntimeError("CFQG attempted to exceed its LLM call budget")
        record = {
            "stage": stage, "model": None, "temperature": temperature, "total_tokens": None,
            "input_tokens": None, "output_tokens": None, "reasoning_tokens": None,
            "response_status": "error", "system_prompt_sha256": sha256(system.encode("utf-8")).hexdigest(),
        }
        self.calls.append(record)
        started = perf_counter()
        try:
            model_for_stage = getattr(self.client, "model_for_stage", None)
            model = model_for_stage(stage) if callable(model_for_stage) else None
            record["model"] = model if isinstance(model, str) else None
            response = self.client.complete(
                stage=stage, system=system, payload={**self.source, **payload},
                schema=schema, temperature=temperature,
            )
        except LLMError as error:
            usage = asdict(error.usage)
            record.update({key: value for key, value in usage.items() if value is not None})
            record["total_tokens"] = token_count(error.total_tokens)
            self.reject(stage, "ERR_LLM_CALL", detail=error.reason or type(error).__name__)
            return None
        except Exception as error:
            self.reject(stage, "ERR_LLM_CALL", detail=type(error).__name__)
            return None
        finally:
            record["latency_seconds"] = round(perf_counter() - started, 6)

        if isinstance(response, LLMResponse):
            usage = asdict(response.usage)
            record.update({key: value for key, value in usage.items() if value is not None})
            record["total_tokens"] = token_count(response.total_tokens)
            try:
                data = json.loads(response.content, parse_constant=reject_nonfinite_json)
            except (TypeError, ValueError, RecursionError):
                data = None
            if isinstance(data, dict):
                record["response_status"] = "json_object"
                return data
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
        return items

    def decompose(self) -> list[AnchorItem] | None:
        locked_gaps = locked_claim_gaps(self.source["claim"])
        schema = decomposition_schema(locked_gaps)
        error_start = len(self.execution_errors)
        for temperature in (self.config.temperature_decompose, 0.0):
            rejected_start = len(self.rejections)
            anchors = self.decompose_once(locked_gaps, schema, temperature)
            if self.trace is not None:
                self.trace["decomposition_attempts"].append({
                    "call_index": len(self.calls), "temperature": temperature, "accepted": anchors is not None,
                    "raw_draft": self.trace["stage1_draft"], "rejections": self.rejections[rejected_start:],
                })
            if anchors is not None:
                for error in self.execution_errors[error_start:]:
                    error["recovered"] = True
                return anchors
            if self.remaining < 3:
                break
        return None

    def decompose_once(self, locked_gaps: frozenset[str], schema: dict, temperature: float) -> list[AnchorItem] | None:
        data = self.call(
            "decompose", prompts.DECOMPOSE, {"locked_unresolved_gaps": sorted(locked_gaps)}, schema, temperature,
        )
        if self.trace is not None:
            self.trace.update(stage1_draft=data, unresolved_gaps=[], latent_scenarios=[])
        self.draft = self.validate("decompose", Stage1ADraft, data) if data is not None else None
        if self.draft is None:
            return None
        if self.trace is not None:
            self.trace["unresolved_gaps"] = self.draft.unresolved_gaps
            self.trace["latent_scenarios"] = self.draft.latent_scenarios
        if locked_gaps.intersection(self.draft.unresolved_gaps):
            self.reject("decompose", "ERR_LOCKED_GAP", unresolved_gaps=self.draft.unresolved_gaps)
            return None
        scenarios = align_scenarios(self.draft)
        if isinstance(scenarios, str):
            self.reject("decompose", scenarios, self.draft.latent_scenarios,
                        unresolved_gaps=self.draft.unresolved_gaps, scenario_count=len(self.draft.latent_scenarios))
            return None
        if self.draft.scope_check != "in_scope":
            return []

        anchors = flatten_anchors(self.draft, self.source["claim"], self.source["context"])
        if not anchors:
            self.reject("decompose", "ERR_NO_ANCHORS")
            return None
        self.scenarios = scenarios
        if self.trace is not None:
            self.trace["flattened_anchors"] = [anchor.model_dump() for anchor in anchors]
        return anchors

    def propose(self, anchors: list[AnchorItem], instance_access: bool, claim_aspect: ClaimAspect) -> list[RankedLogic]:
        mechanisms = allowed_mechanisms(instance_access)
        proposal_schema = logic_proposal_schema(
            mechanisms, len(self.scenarios), self.config.proposal_pool_size,
            instance_access=instance_access, claim_aspect=claim_aspect,
        )
        system = prompts.PROPOSE + "\n" + "\n".join(
            f"{mechanism}: {prompts.MECHANISM_GUIDES[mechanism]}" for mechanism in mechanisms
        )
        anchor_map = {anchor.anchor_id: anchor for anchor in anchors}
        valid: list[RankedLogic] = []
        known_premises: list[tuple[str, set[str]]] = []
        available = {key: list(mechanisms) for key in anchor_map}
        allow_new_mechanisms = len(anchors) < self.config.target_k
        packet = None

        for round_index in range(self.config.max_logic_replenish_rounds + 1):
            stage = "propose" if packet is None else "replenish"
            payload = {
                "latent_scenarios": self.scenarios,
                "b_has_instance_access": instance_access,
                "claim_aspect": claim_aspect,
                "anchors": [
                    {**anchor_map[key].model_dump(), "allowed_mechanisms": allowed}
                    for key, allowed in available.items()
                ],
                "allowed_mechanisms": mechanisms,
                "proposal_limit": self.config.proposal_pool_size,
                "proposal_target": min(self.config.proposal_pool_size, max(5, len(available))),
            }
            if packet:
                payload["feedback"] = packet.model_dump()

            before = self.counts.copy()
            rejected_start, accepted_start = len(self.rejections), len(valid)
            items = self.batch(
                stage, system, payload, "proposals", proposal_schema, self.config.proposal_pool_size,
                self.config.temperature_propose,
            )
            passed = []
            blind_anchors = set()
            for index, raw in enumerate(items[:self.config.proposal_pool_size], start=1):
                candidate_id = f"P{round_index + 1}_{index}"
                item = self.validate(stage, CandidateLogicDraft, raw, candidate_id=candidate_id)
                if item is None:
                    continue
                if item.anchor_id in anchor_map and item.mechanism in mechanisms:
                    if item.mechanism not in available.get(item.anchor_id, ()):
                        self.reject(stage, "ERR_LOCKED_ANCHOR", raw, candidate_id=candidate_id)
                        continue
                if PREMISE_DIALOGUE.match(item.false_premise):
                    self.reject(stage, "ERR_PREMISE_DIALOGUE", raw, candidate_id=candidate_id)
                    continue
                if contradicts_claim(self.source["claim"], item.false_premise):
                    self.reject(stage, "ERR_CONTRADICTS_CLAIM", raw, candidate_id=candidate_id)
                    continue
                screened = screen_logic(
                    item, anchor_map, instance_access, len(self.scenarios), candidate_id, claim_aspect,
                )
                if isinstance(screened, str):
                    if screened == "ERR_SCENARIO_BLINDNESS":
                        blind_anchors.add(item.anchor_id)
                    self.reject(stage, screened, raw, candidate_id=candidate_id)
                else:
                    passed.append(screened)

            for row in sorted(passed, key=lambda item: item.rank_key):
                premise = premise_signature(row.logic.false_premise)
                if not premise[0] or any(duplicate_premise(premise, known) for known in known_premises):
                    self.reject(stage, "ERR_DUPLICATE_PREMISE", row.logic.model_dump(), candidate_id=row.candidate_id)
                else:
                    known_premises.append(premise)
                    valid.append(row)

            if self.trace is not None:
                self.trace["proposal_rounds"].append({
                    "stage": stage, "raw_proposals": items,
                    "accepted_proposals": [
                        {"candidate_id": row.candidate_id, "logic": row.logic.model_dump()}
                        for row in valid[accepted_start:]
                    ],
                    "rejected_proposals": self.rejections[rejected_start:], "feedback_packet": None,
                })

            if (len(valid) >= self.config.target_k or self.remaining <= 1
                    or round_index == self.config.max_logic_replenish_rounds):
                break
            covered: dict[str, set[str]] = {}
            for row in valid:
                covered.setdefault(row.anchor.anchor_id, set()).add(row.logic.mechanism)
            available = {key: list(mechanisms) for key in anchor_map if key not in covered}
            if allow_new_mechanisms:
                for key, used in covered.items():
                    remaining_mechanisms = [mechanism for mechanism in mechanisms if mechanism != TYPE1 or TYPE1 not in used]
                    if remaining_mechanisms:
                        available[key] = remaining_mechanisms
            if not available:
                break
            priority = sorted(available, key=lambda key: (
                key in blind_anchors, anchor_map[key].anchor_layer == "L0_holistic",
            ))
            available = {key: available[key] for key in priority}
            dead = (self.counts - before).most_common(1)
            cause = dead[0][0] if dead else ""
            packet = DiagnosticFeedbackPacket(
                locked_anchor_ids=[key for key in anchor_map if key not in available],
                uncovered_anchors_and_mechanisms=available,
                accepted_false_premises=[row.logic.false_premise for row in valid],
                failure_prescription=PRESCRIPTIONS.get(cause, "优先覆盖新锚点，再尝试尚未使用的机制，并完整填写审计。"),
            )
            self.feedback.append(packet.model_dump())
            if self.trace is not None:
                self.trace["proposal_rounds"][-1]["feedback_packet"] = self.feedback[-1]
        if self.trace is not None:
            self.trace["valid_ranked_logics"] = [
                {
                    "candidate_id": row.candidate_id, "anchor_id": row.anchor.anchor_id,
                    "scenario_audits": [audit.model_dump() for audit in row.logic.scenario_audits],
                    "encoding_interaction": row.logic.encoding_interaction,
                    "precision_required": row.logic.precision_required, "pareto_tier": row.tier,
                    "n_strong": row.strong, "n_partial": row.partial,
                    "n_blind": len(self.scenarios) - row.strong - row.partial, "rank_key": list(row.rank_key),
                }
                for row in sorted(valid, key=lambda item: item.rank_key)
            ]
        return valid

    def package(self, selected: list[RankedLogic], instance_access: bool,
                claim_aspect: ClaimAspect) -> dict[str, PackagedUtteranceDraft]:
        accepted: dict[str, PackagedUtteranceDraft] = {}
        pending = {row.candidate_id: row for row in selected}
        quality_order = sorted(selected, key=lambda row: row.rank_key)
        previous: dict[str, dict] = {}
        previous_errors: dict[str, list[str]] = {}
        threshold = min(self.config.target_k, len(selected))
        if self.trace is not None:
            self.trace["preselected_candidate_ids"] = list(pending)

        for attempt in range(self.config.max_expression_repairs + 1):
            if not pending or self.remaining == 0 or len(accepted) >= threshold:
                break
            stage = "package" if attempt == 0 else "repair"
            candidates = [
                {
                    "candidate_id": key,
                    "anchor": row.anchor.model_dump(),
                    "logic": {
                        "anchor_id": row.logic.anchor_id,
                        "mechanism": row.logic.mechanism,
                        "false_premise": row.logic.false_premise,
                        "b_source_framing": row.logic.b_source_framing,
                    },
                    **({
                        "previous_utterance": previous.get(key, {}).get("utterance"),
                        "previous_pragmatic_quadrant": previous.get(key, {}).get("pragmatic_quadrant"),
                        "previous_replaceable_span": previous.get(key, {}).get("replaceable_span"),
                        "errors": previous_errors[key],
                        "repair_instructions": [
                            REPAIR_GUIDES[code] for code in previous_errors[key] if code in REPAIR_GUIDES
                        ],
                    } if attempt else {}),
                }
                for key, row in pending.items()
            ]
            rejected_start = len(self.rejections)
            items = self.batch(
                stage, prompts.package_prompt(instance_access, claim_aspect, repair=attempt > 0),
                {"b_has_instance_access": instance_access, "claim_aspect": claim_aspect, "candidates": candidates},
                "utterances", packaging_schema(
                    {key: row.logic.mechanism for key, row in pending.items()}, instance_access,
                ), len(pending), self.config.temperature_package,
            )
            drafts = accepted.copy()
            errors: dict[str, list[str]] = {}
            signals_by_id = {}
            prior_drafts, previous = previous, {}
            for raw in items[:len(pending)]:
                key = raw.get("candidate_id") if isinstance(raw, dict) else None
                if not isinstance(key, str) or key not in pending:
                    self.reject(stage, "ERR_UNKNOWN_CANDIDATE", raw)
                    continue
                if key in drafts:
                    self.reject(stage, "ERR_DUPLICATE_EXPRESSION", raw, candidate_id=key)
                    continue
                previous[key] = {
                    field: raw[field] for field in ("utterance", "pragmatic_quadrant", "replaceable_span")
                    if isinstance(raw.get(field), str)
                }
                item = self.validate(stage, PackagedUtteranceDraft, raw, candidate_id=key)
                if item is None:
                    errors[key] = ["ERR_INVALID_DRAFT"]
                    continue
                row = pending[key]
                signals = expression_signals(item.utterance)
                if signals:
                    signals_by_id[key] = signals
                    self.expression_signal_counts.update(signals)
                prior_utterance = prior_drafts.get(key, {}).get("utterance")
                if attempt and prior_utterance is not None and normalized(item.utterance) == normalized(prior_utterance):
                    reasons = previous_errors[key]
                else:
                    reasons = expression_errors(item, row, self.source["claim"], instance_access)
                if reasons:
                    errors[key] = reasons
                    for reason in reasons:
                        self.reject(stage, reason, raw, candidate_id=key)
                else:
                    drafts[key] = item

            accepted = {}
            utterance_owners: dict[str, str] = {}
            for row in quality_order:
                key = row.candidate_id
                item = drafts.get(key)
                if item is None:
                    continue
                utterance = normalized(item.utterance)
                if utterance in utterance_owners:
                    self.reject(stage, "ERR_DUPLICATE_UTTERANCE", item.model_dump(),
                                candidate_id=key, kept_candidate_id=utterance_owners[utterance])
                    errors[key] = ["ERR_DUPLICATE_UTTERANCE"]
                else:
                    utterance_owners[utterance] = key
                    accepted[key] = item

            pending = {key: row for key, row in pending.items() if key not in accepted}
            for key in pending:
                if key not in errors:
                    self.reject(stage, "ERR_MISSING_EXPRESSION", candidate_id=key)
                    errors[key] = ["ERR_MISSING_EXPRESSION"]
            previous_errors = errors

            if self.trace is not None:
                self.trace["repair_results" if attempt else "packaging_results"] = {
                    "requested_candidate_ids": [candidate["candidate_id"] for candidate in candidates],
                    "repair_inputs": candidates if attempt else None, "raw_utterances": items,
                    "accepted_utterances": [item.model_dump() for item in accepted.values()],
                    "rejected_utterances": self.rejections[rejected_start:], "diagnostic_signals": signals_by_id,
                }
        return accepted

    def result(self, cards: list[ChallengeCard] | None = None) -> GenerationResult:
        scope = self.draft.scope_check if self.draft else "in_scope"
        failed_stage = None
        if not cards:
            failed_stage = next((
                error["stage"] for error in reversed(self.execution_errors) if not error.get("recovered")
            ), None)
        if cards:
            status = "ok"
        elif failed_stage:
            status = "generation_error"
        else:
            status = "out_of_scope" if scope != "in_scope" else "no_valid_candidate"

        known_total = sum(call["total_tokens"] for call in self.calls if call["total_tokens"] is not None)
        missing_usage = sum(call["total_tokens"] is None for call in self.calls)
        return GenerationResult(
            claim=self.source["claim"], provided_context=self.source["context"], status=status,
            failed_stage=failed_stage, out_of_scope_reason=scope, latent_scenarios=self.scenarios, cards=cards or [],
            b_has_instance_access=None if scope != "in_scope" or not self.draft else self.draft.b_has_instance_access,
            llm_calls_used=len(self.calls), total_tokens_used=None if missing_usage else known_total,
            known_total_tokens=known_total, usage_complete=missing_usage == 0, missing_usage_calls=missing_usage,
            generation_latency_seconds=round(perf_counter() - self.started, 6),
            diagnostics={
                "calls": self.calls, "dead_reason_counts": dict(self.counts), "rejections": self.rejections,
                "execution_errors": self.execution_errors, "logic_feedback": self.feedback,
                "expression_signal_counts": dict(self.expression_signal_counts),
                "scope_explanation": self.draft.scope_explanation if self.draft else None,
                "b_access_reason": self.draft.b_access_reason if self.draft and scope == "in_scope" else None,
            },
            trace=self.trace,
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
        anchors = run.decompose()
        if not anchors:
            return run.result()

        instance_access = run.draft.b_has_instance_access
        claim_aspect = run.draft.claim_aspect
        valid = run.propose(anchors, instance_access, claim_aspect)
        selected = select_portfolio(valid, self.config.packaging_pool_size)
        accepted = run.package(selected, instance_access, claim_aspect)
        finalists = select_portfolio(
            [row for row in selected if row.candidate_id in accepted], self.config.target_k,
        )
        if run.trace is not None:
            run.trace["final_selected_candidate_ids"] = [row.candidate_id for row in finalists]
        return run.result([
            make_card(index, row, accepted[row.candidate_id], len(run.scenarios), claim)
            for index, row in enumerate(finalists, start=1)
        ])
