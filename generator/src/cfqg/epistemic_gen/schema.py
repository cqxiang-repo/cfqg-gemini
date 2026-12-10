from typing import Annotated, Literal, TypeVar, get_args

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, create_model, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
MechanismType = Literal[
    "type1_instance_substitution", "type2_salient_anomaly", "type3_mechanism_inversion"
]
TYPE1, TYPE2, TYPE3 = MECHANISMS = get_args(MechanismType)
OutOfScopeReason = Literal[
    "in_scope", "pure_subjective_opinion", "pure_future_commitment",
    "pure_public_commonsense", "pure_negated_claim",
]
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
    unresolved_gaps: list[Literal["time_span", "participation_boundary", "sensory_state"]] = Field(max_length=3)
    latent_scenarios: list[Text] = Field(max_length=3)
    holistic_slots: HolisticSlotsDraft | None
    script_scenes: list[ScriptSceneDraft] = Field(max_length=3)


def decomposition_schema() -> dict:
    schema = Stage1ADraft.model_json_schema()
    properties = schema["properties"]
    scope = properties["scope_check"]
    variants = []
    cases = [
        (["in_scope"], gaps, min(3, gaps + 1)) for gaps in range(4)
    ] + [(scope["enum"][1:], 0, 0)]
    for reasons, gaps, scenarios in cases:
        in_scope = reasons == ["in_scope"]
        variants.append({
            "type": "object",
            "required": schema["required"],
            "additionalProperties": False,
            "properties": {
                **properties,
                "scope_check": {**scope, "enum": reasons},
                "holistic_slots": {"$ref": "#/$defs/HolisticSlotsDraft"} if in_scope else {"type": "null"},
                "script_scenes": properties["script_scenes"] if in_scope else {**properties["script_scenes"], "maxItems": 0},
                "unresolved_gaps": {**properties["unresolved_gaps"], "minItems": gaps, "maxItems": gaps},
                "latent_scenarios": {**properties["latent_scenarios"], "minItems": scenarios, "maxItems": scenarios},
            },
        })
    return {"title": schema["title"], "$defs": schema["$defs"], "anyOf": variants}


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
    assumed_baseline: Text
    false_premise: Text
    encoding_interaction: Literal["active_core", "salient_shock", "passive_background"]
    precision_required: Literal["gist_category", "verbatim_exact"]
    scenario_audits: list[ScenarioAudit] = Field(max_length=3)
    outsider_can_falsify_from_commonsense: bool
    outsider_plausibility_note: Text
    simulated_liar_denial: Text
    b_can_adjudicate_denial_or_acceptance: bool
    verifier_grounding_note: Text


class DiagnosticFeedbackPacket(StrictModel):
    locked_anchor_ids: list[str]
    uncovered_anchors_and_mechanisms: dict[str, list[MechanismType]]
    failure_prescription: str


class PackagedUtteranceDraft(StrictModel):
    candidate_id: Text
    anchor_id: Text
    pragmatic_quadrant: PragmaticQuadrant
    utterance: Text
    replaceable_span: str | None
    expected_true_refutation: Text
    expected_liar_behavior: Text
    is_direct_interrogation_or_binary_choice: bool
    is_natural_immediate_reply_to_claim: bool
    single_false_point_only: bool
    matches_claim_language: bool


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
    status: Literal["ok", "out_of_scope", "no_valid_candidate"]
    out_of_scope_reason: OutOfScopeReason
    b_has_instance_access: bool | None
    latent_scenarios: list[str]
    cards: list[ChallengeCard]
    llm_calls_used: int
    total_tokens_used: int
    diagnostics: dict


Draft = TypeVar("Draft", bound=StrictModel)


def batch_schema(name: str, field: str, item: type[StrictModel], limit: int) -> dict:
    envelope = create_model(name, __base__=StrictModel, **{field: (list[item], Field(max_length=limit))})
    return envelope.model_json_schema()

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
