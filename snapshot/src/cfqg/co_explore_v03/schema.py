"""Strict model drafts and public run configuration."""
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
ID = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,39}$")]
Refs = Annotated[list[ID], Field(max_length=32)]
Kind = Literal["situation", "state", "entity"]
Mode = Literal["private_template", "domain_generated"]


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Entity(Strict):
    id: ID
    label: Text
    kind: Text


class Commitment(Strict):
    id: ID
    text: Text
    source_span: Text


class AtomicRoles(Strict):
    x: ID | None
    others: Refs


class NodeDraft(Strict):
    text: Text
    kind: Kind
    participants: Annotated[dict[ID, Refs], Field(max_length=12)]
    object_refs: Refs
    atomic_roles: AtomicRoles


class ClaimDraft(Strict):
    root: NodeDraft
    entities: Annotated[list[Entity], Field(max_length=24)]
    commitments: Annotated[list[Commitment], Field(max_length=12)]
    disclosed_information: Annotated[list[Text], Field(max_length=12)]
    unresolved_interpretations: Annotated[list[Text], Field(max_length=12)]
    verifier_relation: Text
    scope_status: Literal["supported", "unsupported"]


class Action(Strict):
    model_config = ConfigDict(frozen=True)
    node_id: ID
    operator: Literal["expand", "fgd"]
    relation: ID | None = None
    actor_scope: tuple[ID, ...] = Field(default=(), max_length=12)
    object_scope: tuple[ID, ...] = Field(default=(), max_length=12)

    @property
    def base_key(self):
        return (self.node_id, self.operator, self.relation or "")

    @property
    def key(self):
        return (*self.base_key, tuple(sorted(set(self.actor_scope))),
                tuple(sorted(set(self.object_scope))))


class ExpansionCandidate(NodeDraft):
    relation_subjects: Refs


class Expansion(Strict):
    candidates: Annotated[list[ExpansionCandidate], Field(max_length=30)]


class SlotDraft(Strict):
    meaning: Text
    bound_refs: Refs


class Fallback(Strict):
    slots: Annotated[list[SlotDraft], Field(max_length=64)]


class ConditionDraft(Strict):
    text: Text
    source_refs: Refs
    kind: Literal["experience", "verifier_access", "applicability"]


Conditions = Annotated[list[ConditionDraft], Field(max_length=12)]


class Grounded(Strict):
    semantic_refs: Refs
    commitment_refs: Refs
    claimant_access_if_true: Text
    claimant_access_without_experience: Text
    added_conditions: Conditions


class Child(Grounded):
    verifier_confirmation: Text | None = None
    missing_kind: Literal["semantic_structure", "world_fact"]
    local_id: ID
    construction_hint: Literal["private_template", "domain_generated", "undetermined"]
    missing: Text
    expected_result: Text
    action: Action
    independent_basis: bool = False
    independent_basis_reason: Text | None = None


class SearchSupport(Strict):
    refs: Refs
    explanation: Text


class VerificationScope(Strict):
    actor_ids: Refs
    object_ids: Refs


class TargetDraft(Grounded):
    verifier_confirmation: Text
    verification_scope: VerificationScope | None = None
    proposition_schema: Text
    construction_mode: Mode
    counterfactual_strategy: Text
    search_support: SearchSupport | None = None


class Decision(Strict):
    path_id: ID
    path_version: int = Field(ge=1)
    op: Literal["bind", "complete", "revise", "suspend", "no_match", "defer"]
    matched_refs: Refs
    explanation: Text
    search_support: SearchSupport | None = None
    added_conditions: Conditions
    children: Annotated[list[Child], Field(max_length=16)]
    targets: Annotated[list[TargetDraft], Field(max_length=20)]
    retry_action: Action | None = None


class FragmentObservation(Strict):
    refs: Annotated[list[ID], Field(min_length=1, max_length=4)]
    explanation: Text


class FragmentResult(Strict):
    observations: Annotated[list[FragmentObservation], Field(max_length=4)] = Field(default_factory=list)


class ReasoningResult(FragmentResult):
    continuations: Annotated[list[Decision], Field(max_length=30)]
    new_paths: Annotated[list[Child], Field(max_length=24)]
    direct_targets: Annotated[list[TargetDraft], Field(max_length=40)]


class DirectResult(FragmentResult):
    targets: Annotated[list[TargetDraft], Field(max_length=40)]


class AgentResult(DirectResult):
    memory: Text
    action: Action | None = None
    inspect_node: ID | None = None


class ChallengeDraft(Strict):
    target_id: ID
    support_id: ID
    false_premise: Text
    utterance: Text
    placeholder_description: Text | None = None
    usage_conditions: Annotated[list[Text], Field(max_length=12)] = Field(default_factory=list)
    expected_response: Text
    model_reference_fact: Text | None = None
    rule_scope: Text | None = None


class Rejection(Strict):
    target_id: ID
    reason: str = ""
    reason_code: Literal["unconstructible", "redundant", "other"] = "other"


class Generation(Strict):
    # Individual items are validated against ChallengeDraft or Rejection after transport.
    challenges: Annotated[list[Any], Field(max_length=40)]
    rejected: Annotated[list[Any], Field(max_length=80)]


Positive = Annotated[int, Field(gt=0)]
Count = Annotated[int, Field(ge=0)]
FAIR_METHODS = ("co_explore_v03", "direct_llm", "reasoning_direct", "open_semantic_search", "strong_search_agent")
METHODS = (*FAIR_METHODS, "semantic_search")
Method = Literal["co_explore_v03", "direct_llm", "reasoning_direct", "open_semantic_search",
                 "strong_search_agent", "semantic_search"]


class Search(Strict):
    max_semantic_ops: Count = 12
    max_expansion_candidates: Annotated[int, Field(ge=1, le=3)] = 3
    max_depth: Count = 3
    max_base_attempts: Positive = 2
    max_fgd_per_node: Positive = 1
    max_reasoning_steps: Positive = 16
    max_replay_steps: Count = 3
    max_new_paths_per_step: Annotated[int, Field(ge=1, le=3)] = 3
    max_children_per_parent: Annotated[int, Field(ge=1, le=2)] = 2
    max_paths_per_delivery: Annotated[int, Field(ge=1, le=6)] = 6
    max_redirects_per_lineage: Count = 1
    max_new_targets_per_step: Annotated[int, Field(ge=1, le=5)] = 5
    max_slots_per_fgd: Annotated[int, Field(ge=1, le=64)] = 16
    allow_guided_actions: bool = True
    cache_feedback: bool = True
    epsilon: float = Field(default=0.2, ge=0, le=1)
    continuation_bias: Literal[0.0] = 0.0
    recursive_entity_expansion: Literal[False] = False


class Budget(Strict):
    max_total_tokens: Positive = 65000
    max_model_calls: Positive = 40
    max_format_retries: Count = 1
    max_transport_retries: Count = 1
    analysis_max_output: Positive = 1500
    expansion_max_output: Positive = 1500
    fgd_fallback_max_output: Positive = 1500
    reasoning_max_output: Positive = 2500
    generation_max_output: Positive = 3000
    reasoning_max_input: Positive = 4500
    generation_max_input: Positive = 10000


class Output(Strict):
    max_challenges: Annotated[int, Field(ge=1, le=40)] = 5
    max_field_chars: Annotated[int, Field(ge=40, le=300)] = 300
    language: Literal["match_claim"] = "match_claim"
    save_raw_model_io: bool = True
    save_snapshots: bool = True
    save_trace: bool = True


class LocalFGD(Strict):
    fst_path: str | None = None
    nltk_data: str | None = None
    device: str = "cpu"
    fallback_enabled: bool = True


class Config(Strict):
    method: Method = "co_explore_v03"
    seed: int = 42
    search: Search = Field(default_factory=Search)
    budget: Budget = Field(default_factory=Budget)
    output: Output = Field(default_factory=Output)
    fgd: LocalFGD = Field(default_factory=LocalFGD)
    model: str | None = None
    temperature: float = Field(default=0.0, ge=0, le=2)
    external_retrieval: Literal[False] = False
    visualization: Literal[False] = False

    @classmethod
    def load(cls, path):
        path = Path(path).resolve()
        cfg = cls.model_validate_json(path.read_text(encoding="utf-8-sig"))
        for key in ("fst_path", "nltk_data"):
            value = getattr(cfg.fgd, key)
            if value:
                setattr(cfg.fgd, key, str((path.parent / value).resolve()))
        return cfg


class RunResult(Strict):
    run_id: str
    status: str
    stop_reason: str
    failure_reason: str | None = None
    challenges: list[dict]
    targets: list[dict]
    usage: dict
    output_dir: str | None
