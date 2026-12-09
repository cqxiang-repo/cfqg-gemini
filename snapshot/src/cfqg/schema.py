from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Node:
    id: str
    text: str
    kind: str
    predicate: str | None = None
    roles: dict = field(default_factory=lambda: {"x": "none", "others": []})
    entity_subkind: str = "unknown"
    atomic_depth: int = 0
    created_at_step: int = 0
    creation_ref: str | None = None
    decomposition_status: str = "pending"


@dataclass
class Edge:
    source_id: str
    target_id: str
    relation: str
    edge_type: str
    created_at_step: int


@dataclass
class CoreFE:
    role: str
    status: str
    value: str | None
    meaning: str


@dataclass
class Slot:
    id: str
    source_node_id: str
    role: str
    meaning: str
    status: str
    value_hint: str | None = None
    created_at_step: int = 0


@dataclass
class Candidate:
    id: str
    candidate_kind: str
    text: str
    source_node_id: str
    discovery_path: list
    discovered_at_step: int
    slot_id: str | None = None


@dataclass
class FeasibilityResult:
    candidate_id: str
    checkable_aspect: str
    relevance: bool
    accessibility: bool
    false_premise: bool
    reason: str
    valid: bool


@dataclass
class ChallengeFamily:
    id: str
    experience: str
    tested_relation: str
    variable: str
    false_premise_pattern: str
    members: list[str]


@dataclass
class Challenge:
    claim_id: str
    family_id: str
    candidate_id: str
    variant_index: int
    false_premise: str
    question: str
    generation_status: str
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    call_id: str | None = None


def plain(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return plain(asdict(value))
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [plain(v) for v in value]
    return value
