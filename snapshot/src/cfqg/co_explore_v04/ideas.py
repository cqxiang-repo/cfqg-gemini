"""Small validated knowledge-direction ledger for the co-exploration mode."""
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import AliasChoices, Field, TypeAdapter, ValidationError

from .schema import Note, Strict, Text
from .semantic import text_key


Refs = Annotated[list[Note], Field(max_length=8)]
Conditions = Annotated[list[Note], Field(max_length=6)]
Paths = Annotated[list[Annotated[list[Note], Field(min_length=1, max_length=16)]], Field(max_length=4)]

@dataclass(frozen=True)
class Evidence:
    paths: tuple[tuple[str, ...], ...] = ()
    hypothetical_refs: tuple[str, ...] = ()
    conditions: tuple[str, ...] = ()
    statements: tuple[str, ...] = ()


class SupportFields(Strict):
    supporting_path_refs: Paths = Field(default_factory=list)
    extra_conditions: Conditions = Field(default_factory=list, validation_alias=AliasChoices("extra_conditions", "conditions"))


class NewIdea(SupportFields):
    op: Literal["add", "branch"]
    parent_idea_id: str | None = None
    hypothesis: Text
    need: Text
    source_refs: Annotated[list[Note], Field(min_length=1, max_length=8)]


class Refine(SupportFields):
    op: Literal["refine"]
    idea_id: str
    new_need: Text
    source_refs: Refs = Field(default_factory=list)


class Ready(SupportFields):
    op: Literal["ready"]
    idea_id: str
    knowledge: Text
    firsthand_access: Text
    verification: Text
    unconfirmed_prerequisites: Conditions
    source_refs: Refs = Field(default_factory=list)


class Disposition(Strict):
    op: Literal["no_gain", "pause"]
    idea_id: str
    reason: Note


UPDATE = TypeAdapter(Annotated[NewIdea | Refine | Ready | Disposition, Field(discriminator="op")])


class Suggestion(Strict):
    anchor_ref: Note = Field(validation_alias=AliasChoices("anchor_ref", "node_id"))
    relation: Note
    idea_id: Note | None = None
    purpose: Note
    focus_text: Note | None = None
    assumptions: Conditions = Field(default_factory=list)


class Mention(Strict):
    source_ref: Note
    mention_text: Note
    entity_subkind: Note | None = None


class Lookup(Strict):
    ref: Note
    offset: Annotated[int, Field(ge=0)] = 0


class ReasoningReply(Strict):
    updates: Annotated[list[Any], Field(max_length=8)] = Field(default_factory=list)
    mentions: Annotated[list[Any], Field(max_length=4)] = Field(default_factory=list)
    next_action: Any = None
    lookup: Annotated[list[Any], Field(max_length=2)] = Field(default_factory=list)
    stop_reason: Note | None = None


def union(left, right):
    return list(dict.fromkeys([*left, *right]))


def condition_key(text):
    key = text_key(text).casefold()
    if key.startswith("only if "):
        return key[8:]
    if key.startswith("if "):
        return key[3:]
    return key


def support_fields(item, draft, resolve):
    refs = union(item.get("source_refs", []), draft.source_refs)
    paths = union((tuple(path) for path in item.get("supporting_path_refs", [])),
                  (tuple(path) for path in draft.supporting_path_refs))
    evidence = resolve(refs, paths)
    existing = {condition_key(text) for text in evidence.statements}
    extra = {}
    for text in (*item.get("extra_conditions", []), *draft.extra_conditions, *evidence.conditions):
        key = condition_key(text)
        if key not in existing:
            extra.setdefault(key, text)
    return dict(source_refs=refs, supporting_path_refs=[list(path) for path in evidence.paths],
                hypothetical_refs=list(evidence.hypothetical_refs), extra_conditions=list(extra.values()))


class IdeaPool:
    def __init__(self, limit):
        self.limit = limit
        self.items = {}
        self.sequence = 0
        self.exposed = {}

    def _id(self):
        self.sequence += 1
        return f"H{self.sequence}"

    def compact(self, limit):
        # Most recently touched live ideas first, plus one ready reminder.
        active = sorted((x for x in self.items.values() if x["status"] == "active"),
                        key=lambda x: x["updated"], reverse=True)
        ready = sorted((x for x in self.items.values() if x["status"] == "ready"),
                       key=lambda x: x["updated"], reverse=True)[:1]
        if len(active) > limit:
            recent = active[:limit - 1]
            rotating = min(active[limit - 1:], key=lambda x: self.exposed.get(x["id"], 0))
            active = [*recent, rotating]
        return [self.summary(x) for x in [*active, *ready]]

    def mark_exposed(self, ideas, round_no):
        for item in ideas:
            self.exposed[item["id"]] = round_no

    @staticmethod
    def summary(item):
        return {key: deepcopy(item[key]) for key in
                ("id", "hypothesis", "need", "status", "source_refs", "supporting_path_refs",
                 "extra_conditions", "hypothetical_refs")}

    def update(self, raw, *, visible, evidence, round_no):
        try:
            draft = UPDATE.validate_python(raw)
            refs = union(getattr(draft, "source_refs", []),
                         (ref for path in getattr(draft, "supporting_path_refs", []) for ref in path))
            if any(ref not in visible for ref in refs):
                raise ValueError("source reference was not delivered or does not exist")
            if isinstance(draft, NewIdea):
                return self._new(draft, evidence, round_no, refs)
            item = self.items.get(draft.idea_id)
            if item is None:
                raise ValueError("unknown idea")
            if draft.op == "no_gain":
                return dict(op=draft.op, idea_id=item["id"], status="logged", reason=draft.reason)
            if draft.op == "pause":
                if item["status"] == "ready":
                    raise ValueError("cannot pause a completed knowledge candidate")
                item.update(status="paused", updated=round_no)
                return dict(op=draft.op, idea_id=item["id"], status="applied", reason=draft.reason)
            if item["status"] == "ready":
                raise ValueError("ready knowledge candidate is already recorded")
            item.update(**support_fields(item, draft, evidence), updated=round_no)
            if draft.op == "refine":
                item.update(need=draft.new_need, status="active")
            else:
                item.update(status="ready", candidate={
                    "knowledge": draft.knowledge, "firsthand_access": draft.firsthand_access,
                    "verification": draft.verification, "unconfirmed_prerequisites": draft.unconfirmed_prerequisites,
                })
            return self._receipt(draft.op, item, "applied", refs)
        except (ValidationError, ValueError) as exc:
            reason = str(exc)
            if isinstance(exc, ValidationError):
                reason = " | ".join(".".join(map(str, e["loc"])) + ": " + e["msg"]
                                    for e in exc.errors(include_input=False, include_url=False))
            return dict(status="rejected", reason=reason)

    @staticmethod
    def _receipt(op, item, status, cited):
        return dict(op=op, idea_id=item["id"], status=status, cited=cited, **{
            key: deepcopy(item[key]) for key in ("supporting_path_refs", "hypothetical_refs", "extra_conditions")
        })

    def _new(self, draft, evidence, round_no, cited):
        parent = self.items.get(draft.parent_idea_id)
        if (draft.op == "branch" and parent is None) or (draft.op == "add" and draft.parent_idea_id is not None):
            raise ValueError("branch requires an existing parent; add has no parent")
        support = support_fields(parent or {}, draft, evidence)
        key = text_key(draft.hypothesis), frozenset(map(condition_key, support["extra_conditions"]))
        for item in self.items.values():
            other = text_key(item["hypothesis"]), frozenset(map(condition_key, item["extra_conditions"]))
            if other == key:
                item.update(source_refs=union(item["source_refs"], support["source_refs"]),
                            supporting_path_refs=[list(path) for path in union(
                                map(tuple, item["supporting_path_refs"]), map(tuple, support["supporting_path_refs"]))],
                            hypothetical_refs=union(item["hypothetical_refs"], support["hypothetical_refs"]),
                            updated=round_no)
                if parent and parent["id"] != item["id"]:
                    item["parents"] = union(item["parents"], [parent["id"]])
                return self._receipt(draft.op, item, "merged", cited)
        if len(self.items) >= self.limit:
            raise ValueError("idea pool limit reached")
        idea_id = self._id()
        item = dict(id=idea_id, hypothesis=draft.hypothesis, need=draft.need, status="active",
                    parents=[parent["id"]] if parent else [], updated=round_no, **support)
        self.items[idea_id] = item
        return self._receipt(draft.op, item, "applied", cited)

    def knowledge_candidates(self):
        keys = ("extra_conditions", "source_refs", "supporting_path_refs", "hypothetical_refs")
        return [dict(idea_id=x["id"], **x["candidate"], **{key: x[key] for key in keys})
                for x in self.items.values() if x["status"] == "ready"]
