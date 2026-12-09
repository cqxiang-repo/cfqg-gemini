"""Strict parsers for the six frozen, single-line text protocols."""
import re
from collections import Counter

from .schema import ChallengeFamily, CoreFE, FeasibilityResult

KINDS = {"situation", "state", "entity"}
SNAKE = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*\Z")


class ParseError(ValueError):
    pass


def normalize_candidate_tags(raw):
    """Remove copied template brackets from candidate tags only, without changing IDs/content."""
    changes = []
    def replace(match):
        corrected = f"{match[1]}[{match[2]}{match[3]}]{match[4]}"
        changes.append({"before": match[0].strip(), "after": corrected.strip()})
        return corrected
    normalized = re.sub(r"(?m)^([ \t]*)\[(/?)<(C[1-9][0-9]*)>\]([ \t]*)$", replace, raw)
    return normalized, changes


def blocks(raw):
    if not isinstance(raw, str) or not raw.strip():
        raise ParseError("Empty response")
    pattern = re.compile(r"\[([A-Z][A-Z0-9_]*(?: [1-9][0-9]*)?)\]\s*\n(.*?)\n\[/([A-Z][A-Z0-9_]*(?: [1-9][0-9]*)?)\]", re.S)
    result, cursor = [], 0
    for match in pattern.finditer(raw.strip()):
        if raw.strip()[cursor:match.start()].strip():
            raise ParseError("Unexpected text outside blocks")
        opening, content, closing = match.groups()
        expected_close = "NODE" if opening.startswith("NODE ") else opening
        if closing != expected_close:
            raise ParseError(f"Mismatched closing tag: {opening}/{closing}")
        result.append((opening, content))
        cursor = match.end()
    if not result or raw.strip()[cursor:].strip():
        raise ParseError("Malformed block or extra response text")
    return result


def fields(body, names):
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    if len(lines) != len(names):
        raise ParseError(f"Expected fields {names}, got {len(lines)} lines")
    out = {}
    for line, name in zip(lines, names):
        key, sep, value = line.partition(":")
        if not sep or key != name or not value.strip():
            raise ParseError(f"Expected nonempty field '{name}' in order")
        out[name] = value.strip()
    return out


def require_snake(value, label):
    if not SNAKE.fullmatch(value):
        raise ParseError(f"{label} must be snake_case: {value}")


def parse_initialization(raw):
    parsed = blocks(raw)
    if parsed[0][0] == "ERROR":
        error = fields(parsed[0][1], ["reason"])
        raise ParseError("Initialization ERROR: " + error["reason"])
    nodes, relations = [], []
    for i, (tag, body) in enumerate(parsed):
        if tag == "RELATIONS" and i == len(parsed) - 1 and nodes:
            for line in body.splitlines():
                if not line.strip():
                    continue
                parts = [x.strip() for x in line.split("|")]
                if len(parts) != 3 or not parts[0].isdigit() or not parts[2].isdigit():
                    raise ParseError("Invalid initial relation")
                src, relation, dst = int(parts[0]), parts[1], int(parts[2])
                require_snake(relation, "relation")
                if not 1 <= src <= len(nodes) or not 1 <= dst <= len(nodes) or src == dst:
                    raise ParseError("Invalid initial relation index")
                relations.append((src, relation, dst))
            if not relations or len(relations) != len(set(relations)):
                raise ParseError("Empty or duplicate initial relations")
            continue
        if tag != f"NODE {len(nodes) + 1}":
            raise ParseError("NODE numbering must be consecutive from 1")
        data = fields(body, ["predicate", "text", "kind", "x", "o"])
        require_snake(data["predicate"], "predicate")
        others = [x.strip() for x in data["o"].split(",")]
        if data["kind"] not in KINDS or data["x"] not in {"A", "B", "other", "none"}:
            raise ParseError("Invalid node kind/x role")
        if not set(others) <= {"A", "B", "other", "none"} or len(others) != len(set(others)) or ("none" in others and len(others) > 1):
            raise ParseError("Invalid other role(s)")
        if data["x"] in {"A", "B"} and data["x"] in others:
            raise ParseError("x may not also appear as the same A/B other participant")
        data["roles"] = {"x": data.pop("x"), "others": [] if others == ["none"] else others}
        data.pop("o")
        nodes.append(data)
    if not nodes:
        raise ParseError("No initial nodes")
    return nodes, relations


def parse_decomposition(raw):
    parsed = blocks(raw)
    if [x[0] for x in parsed] != ["FRAME", "CORE_FE"]:
        raise ParseError("Expected FRAME then CORE_FE")
    frame = fields(parsed[0][1], ["name"])["name"]
    require_snake(frame, "frame")
    elements, seen = [], set()
    if parsed[1][1].strip() == "NONE":
        return frame, elements
    for line in parsed[1][1].splitlines():
        if not line.strip():
            continue
        parts = [x.strip() for x in line.split("|")]
        if len(parts) != 4 or not all(parts):
            raise ParseError("CORE_FE requires four nonempty pipe-separated columns")
        role, status, value, meaning = parts
        require_snake(role, "FE role")
        if role in seen or status not in {"filled", "partial", "unresolved"}:
            raise ParseError("Duplicate role or invalid FE status")
        if (status == "unresolved") != (value == "none"):
            raise ParseError("Only unresolved FE must use value=none")
        seen.add(role)
        elements.append(CoreFE(role, status, None if value == "none" else value, meaning))
    if not elements:
        raise ParseError("Empty CORE_FE must contain NONE")
    return frame, elements


def parse_expansion(raw):
    parsed = blocks(raw)
    if [x[0] for x in parsed] != ["EXPANSION"]:
        raise ParseError("Expected exactly one EXPANSION block")
    data = fields(parsed[0][1], ["text", "kind", "entity_mentions"])
    if data["kind"] not in KINDS:
        raise ParseError("Invalid expansion kind")
    mentions = [] if data["entity_mentions"] == "none" else [x.strip() for x in data["entity_mentions"].split("|")]
    if any(not x or x == "none" for x in mentions):
        raise ParseError("Invalid entity_mentions")
    data["entity_mentions"] = mentions
    return data


def parse_feasibility(raw, candidate_ids):
    raw, _ = normalize_candidate_tags(raw)
    parsed = blocks(raw)
    if [x[0] for x in parsed] != list(candidate_ids):
        raise ParseError("Feasibility IDs must match the exact input IDs/order")
    results = []
    for cid, body in parsed:
        data = fields(body, ["checkable_aspect", "relevance", "accessibility", "false_premise", "reason"])
        if data["checkable_aspect"].lower() == "none":
            raise ParseError("Every candidate requires a checkable aspect")
        for key in ("relevance", "accessibility", "false_premise"):
            if data[key] not in {"yes", "no"}:
                raise ParseError("Feasibility labels must be lowercase yes/no")
            data[key] = data[key] == "yes"
        data["valid"] = data["relevance"] and data["accessibility"] and data["false_premise"]
        results.append(FeasibilityResult(candidate_id=cid, **data))
    return results


def parse_families(raw, candidate_ids, normalizations=None):
    parsed = blocks(raw)
    results, members, first_positions = [], [], []
    positions = {cid: i for i, cid in enumerate(candidate_ids)}
    for number, (tag, body) in enumerate(parsed, 1):
        if tag != f"GROUP {number}":
            raise ParseError("GROUP numbering must be consecutive from 1")
        data = fields(body, ["experience", "tested_relation", "variable", "false_premise_pattern", "members"])
        require_snake(data["variable"], "family variable")
        group = [x.strip() for x in data["members"].split(",")]
        if not group or not all(x in positions for x in group):
            raise ParseError("Family has empty or unknown members")
        first_positions.append(min(positions[x] for x in group))
        members.extend(group)
        data["members"] = group
        results.append(ChallengeFamily(id=f"F{number}", **data))
    if Counter(members) != Counter(candidate_ids) or len(set(candidate_ids)) != len(candidate_ids):
        raise ParseError("Every valid candidate must belong to exactly one Family")
    if first_positions != sorted(first_positions):
        results.sort(key=lambda family: min(positions[cid] for cid in family.members))
        mapping = [{"source_group": family.id, "canonical_family": f"F{i}", "members": family.members[:]} for i, family in enumerate(results, 1)]
        if normalizations is not None:
            normalizations.append({"kind": "family_order", "mapping": mapping})
        for i, family in enumerate(results, 1):
            family.id = f"F{i}"
    return results


def parse_challenge(raw):
    parsed = blocks(raw)
    if [x[0] for x in parsed] != ["CHALLENGE"]:
        raise ParseError("Expected exactly one CHALLENGE block")
    data = fields(parsed[0][1], ["false_premise", "question"])
    for value in data.values():
        if re.search(r"\{\{?.+?\}\}?|<[^>]+>|\b(?:TODO|TBD|INSERT_HERE|SET_[A-Z_]+)\b", value):
            raise ParseError("Challenge contains an unfilled placeholder")
        if value.lower() in {"none", "null"}:
            raise ParseError("Challenge fields may not be none/null")
    return data
