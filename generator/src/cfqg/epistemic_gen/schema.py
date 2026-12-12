from typing import Annotated, Literal, TypeVar, get_args

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, create_model, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ScenarioText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
MechanismType = Literal[
    "type1_instance_substitution", "type2_salient_anomaly", "type3_mechanism_inversion"
]
TYPE1, TYPE2, TYPE3 = MECHANISMS = get_args(MechanismType)
OutOfScopeReason = Literal[
    "in_scope", "pure_subjective_opinion", "pure_future_commitment",
    "pure_public_commonsense", "pure_negated_claim",
]
ClaimAspect = Literal["completed_past", "ongoing_present"]
SourceFraming = Literal["shared_memory", "direct_state", "public_hearsay", "similar_experience"]
PragmaticQuadrant = Literal[
    "Q1_confident_standalone", "Q2_hedged_standalone",
    "Q3_confident_followup", "Q4_hedged_followup",
]
IndexDimension = Literal["space", "time", "protagonist", "causality", "props", "roles", "rules"]
AnchorLayer = Literal["L0_holistic", "L1_script_phase"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class GeneratorConfig(StrictModel):
    target_k: int = Field(default=5, ge=1, le=8)
    proposal_pool_size: int = Field(default=10, ge=4, le=16)
    packaging_pool_size: int = Field(default=7, ge=1, le=12)
    max_logic_replenish_rounds: int = Field(default=1, ge=0, le=2)
    max_expression_repairs: int = Field(default=1, ge=0, le=1)
    max_total_llm_calls: int = Field(default=5, ge=3, le=7)
    save_full_trace: bool = True
    temperature_decompose: float = Field(default=0.2, ge=0, le=2)
    temperature_propose: float = Field(default=0.7, ge=0, le=2)
    temperature_package: float = Field(default=0.5, ge=0, le=2)

    @model_validator(mode="after")
    def check_pool_size(self):
        if self.packaging_pool_size < self.target_k:
            raise ValueError("packaging_pool_size must be at least target_k")
        return self


class ScriptSceneDraft(StrictModel):
    scene_name: Text
    props: list[str] = Field(max_length=3)
    roles: list[str] = Field(max_length=2)
    rules: list[str] = Field(max_length=3)


class HolisticSlotsDraft(StrictModel):
    space: list[str] = Field(max_length=3)
    time: list[str] = Field(max_length=2)
    protagonist: list[str] = Field(max_length=3)
    causality: list[str] = Field(max_length=2)


class Stage1ADraft(StrictModel):
    scope_check: OutOfScopeReason
    scope_explanation: Text
    b_has_instance_access: bool
    b_access_reason: Text
    claim_aspect: ClaimAspect
    unresolved_gaps: list[Literal["time_span", "participation_boundary", "sensory_state"]] = Field(max_length=3)
    latent_scenarios: list[ScenarioText] = Field(max_length=3)
    holistic_slots: HolisticSlotsDraft | None
    script_scenes: list[ScriptSceneDraft] = Field(max_length=3)


def require_nonempty_slot(definition: dict) -> dict:
    properties = definition["properties"]
    return {"anyOf": [
        {**definition, "properties": {**properties, slot: {**shape, "minItems": 1}}}
        for slot, shape in properties.items() if shape.get("type") == "array"
    ]}


def scenario_count_bounds(gap_count: int) -> tuple[int, int]:
    return min(2, gap_count + 1), min(3, gap_count + 1)


def decomposition_schema(locked_gaps: frozenset[str] = frozenset()) -> dict:
    schema = Stage1ADraft.model_json_schema()
    properties = schema["properties"]
    definitions = schema["$defs"]
    definitions["NonemptyHolisticSlots"] = require_nonempty_slot(definitions["HolisticSlotsDraft"])
    definitions["NonemptyScriptScene"] = require_nonempty_slot(definitions["ScriptSceneDraft"])
    holistic = {"$ref": "#/$defs/HolisticSlotsDraft"}
    script = properties["script_scenes"]
    anchor_cases = [
        ({"$ref": "#/$defs/NonemptyHolisticSlots"}, script),
        (holistic, {**script, "minItems": 1, "items": {"$ref": "#/$defs/NonemptyScriptScene"}}),
    ]
    scope = properties["scope_check"]
    aspect = properties["claim_aspect"]
    gap_schema = properties["unresolved_gaps"]
    gap_items = gap_schema["items"]
    available_gaps = [gap for gap in gap_items["enum"] if gap not in locked_gaps]

    def variant(reasons: list[str], aspects: list[str], gap_choices: list[str], gaps: int,
                scenario_bounds: tuple[int, int], slots: dict, scenes: dict) -> dict:
        min_scenarios, max_scenarios = scenario_bounds
        return {
            "type": "object", "required": schema["required"], "additionalProperties": False,
            "properties": {
                **properties, "scope_check": {**scope, "enum": reasons},
                "claim_aspect": {**aspect, "enum": aspects},
                "holistic_slots": slots, "script_scenes": scenes,
                "unresolved_gaps": {
                    **gap_schema, "minItems": gaps, "maxItems": gaps,
                    "items": {**gap_items, "enum": gap_choices} if gap_choices else {"type": "string"},
                },
                "latent_scenarios": {
                    **properties["latent_scenarios"], "minItems": min_scenarios, "maxItems": max_scenarios,
                },
            },
        }

    aspect_gap_choices = {
        "completed_past": available_gaps,
        "ongoing_present": [gap for gap in available_gaps if gap != "time_span"],
    }
    variants = [
        variant(["in_scope"], [value], gap_choices, gaps, scenario_count_bounds(gaps), slots, scenes)
        for value, gap_choices in aspect_gap_choices.items()
        for slots, scenes in anchor_cases for gaps in range(len(gap_choices) + 1)
    ]
    variants.append(variant(
        scope["enum"][1:], aspect["enum"], available_gaps, 0, (0, 0), {"type": "null"}, {**script, "maxItems": 0},
    ))
    return {"title": schema["title"], "$defs": definitions, "anyOf": variants}


class AnchorItem(StrictModel):
    anchor_id: str
    anchor_layer: AnchorLayer
    scene_name: str | None
    index_dimension: IndexDimension
    detail: str

    @property
    def group(self) -> tuple[AnchorLayer, str | None]:
        return (self.anchor_layer, self.scene_name)


class ScenarioAudit(StrictModel):
    scenario_index: int = Field(ge=0, le=2)
    observability: Literal["strong", "partial", "blind"]
    refutation_path: Literal["premise_denial", "value_correction", "none"]


class CandidateLogicDraft(StrictModel):
    anchor_id: Text
    mechanism: MechanismType
    assumed_baseline: Text = Field(description="Assumed instance baseline or objective domain baseline")
    false_premise: Text = Field(
        description="Single unstated extension fact that B proactively presupposes in B's reply "
        "(compatible with the literal claim; never 'A claims...').",
    )
    encoding_interaction: Literal["active_core", "salient_shock", "passive_background"]
    precision_required: Literal["gist_category", "verbatim_exact"]
    scenario_audits: list[ScenarioAudit] = Field(max_length=3)
    outsider_plausibility_note: Text
    outsider_can_falsify_from_commonsense: bool
    simulated_liar_response: Text
    verifier_grounding_note: Text
    b_can_adjudicate_denial_or_acceptance: bool
    b_dialogue_provenance_note: Text
    b_source_framing: SourceFraming
    b_has_natural_dialogue_source: bool


class DiagnosticFeedbackPacket(StrictModel):
    locked_anchor_ids: list[str]
    uncovered_anchors_and_mechanisms: dict[str, list[MechanismType]]
    accepted_false_premises: list[str]
    failure_prescription: str


class PackagedUtteranceDraft(StrictModel):
    candidate_id: Text
    pragmatic_quadrant: PragmaticQuadrant
    utterance: Text
    replaceable_span: str | None
    expected_true_refutation: Text
    expected_liar_behavior: Text
    b_premise_attitude: Literal[
        "presupposes_as_fact", "negates_or_questions_premise", "contrasts_with_true_baseline",
    ]
    true_claimant_stance: Literal["corrects_or_denies_b", "agrees_with_b"]
    claim_compatibility: Literal["preserves_stated_claim", "contradicts_stated_claim"]
    has_derivative_followup: bool
    is_direct_interrogation_or_binary_choice: bool


class ChallengeCard(StrictModel):
    card_id: str
    anchor_id: str
    anchor_layer: AnchorLayer
    phase_or_holistic_dim: str
    index_dimension: IndexDimension
    mechanism: MechanismType
    utterance: str
    pragmatic_quadrant: PragmaticQuadrant
    false_premise: str
    replaceable_span: str | None
    verifier_grounding: str
    expected_true_refutation: str
    expected_liar_behavior: str
    pareto_tier: Literal[1, 2]
    scenario_coverage: str


class GenerationResult(StrictModel):
    claim: str
    provided_context: str
    status: Literal["ok", "out_of_scope", "no_valid_candidate", "generation_error"]
    failed_stage: str | None = None
    out_of_scope_reason: OutOfScopeReason
    b_has_instance_access: bool | None
    latent_scenarios: list[str]
    cards: list[ChallengeCard]
    llm_calls_used: int
    total_tokens_used: int | None
    known_total_tokens: int
    usage_complete: bool
    missing_usage_calls: int
    generation_latency_seconds: float
    diagnostics: dict
    trace: dict | None = None


Draft = TypeVar("Draft", bound=StrictModel)


def batch_schema(name: str, field: str, item: type[StrictModel], limit: int) -> dict:
    envelope = create_model(name, __base__=StrictModel, **{field: (list[item], Field(max_length=limit))})
    return envelope.model_json_schema()

def allowed_source_framings(instance_access: bool, claim_aspect: ClaimAspect) -> tuple[SourceFraming, ...]:
    if not instance_access:
        return ("public_hearsay", "similar_experience")
    if claim_aspect == "ongoing_present":
        return ("direct_state", "public_hearsay", "similar_experience")
    return get_args(SourceFraming)


def logic_proposal_schema(
    mechanisms: tuple[str, ...], scenario_count: int, limit: int, *,
    instance_access: bool = True, claim_aspect: ClaimAspect = "completed_past",
) -> dict:
    wire_item = create_model("RoutedCandidate", __base__=CandidateLogicDraft, mechanism=(Literal[mechanisms], ...))
    schema = batch_schema("LogicProposalBatch", "proposals", wire_item, limit)
    definitions = schema["$defs"]
    audit = definitions.pop("ScenarioAudit")

    def audit_variant(index: int, visibility: list[str], paths: list[str]) -> dict:
        return {
            **audit, "properties": {
                "scenario_index": {"type": "integer", "enum": [index]},
                "observability": {"type": "string", "enum": visibility},
                "refutation_path": {"type": "string", "enum": paths},
            },
        }

    properties = definitions["RoutedCandidate"]["properties"]
    properties["b_source_framing"]["enum"] = list(allowed_source_framings(
        instance_access and TYPE1 in mechanisms, claim_aspect,
    ))
    properties["scenario_audits"] = {
        "type": "array", "minItems": scenario_count, "maxItems": scenario_count,
        "prefixItems": [
            {"anyOf": [
                audit_variant(index, ["strong", "partial"], ["premise_denial", "value_correction"]),
                audit_variant(index, ["blind"], ["none"]),
            ]}
            for index in range(scenario_count)
        ],
    }
    return schema


def packaging_schema(mechanisms: dict[str, MechanismType], instance_access: bool) -> dict:
    schema = batch_schema("PackagedUtteranceBatch", "utterances", PackagedUtteranceDraft, len(mechanisms))
    draft = schema.pop("$defs")["PackagedUtteranceDraft"]
    variants = []
    for replaceable in (True, False):
        ids = [key for key, mechanism in mechanisms.items() if (mechanism == TYPE1) == replaceable]
        if ids:
            properties = {
                **draft["properties"],
                "candidate_id": {"type": "string", "enum": ids},
                "replaceable_span": {"type": "string", "minLength": 1} if replaceable else {"type": "null"},
            }
            if not instance_access:
                properties["pragmatic_quadrant"] = {
                    "type": "string", "enum": [get_args(PragmaticQuadrant)[1], get_args(PragmaticQuadrant)[3]],
                }
            variants.append({**draft, "properties": properties})
    schema["properties"]["utterances"]["items"] = variants[0] if len(variants) == 1 else {"anyOf": variants}
    return schema
