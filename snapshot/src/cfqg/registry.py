from .utils import digest, read_json

EXPECTED = {"isAfter", "HasSubEvent", "isBefore", "HinderedBy", "Causes", "xReason", "isFilledBy", "xNeed", "xAttr", "xEffect", "xReact", "xWant", "xIntent", "oEffect", "oReact", "oWant", "ObjectUse", "AtLocation", "MadeUpOf", "HasProperty", "CapableOf", "Desires", "NotDesires"}


class Registry:
    def __init__(self, path):
        self.data = read_json(path)
        relations = self.data["relations"]
        self.by_name = {r["name"]: r for r in relations}
        if len(relations) != 23 or set(self.by_name) != EXPECTED:
            raise ValueError("Registry must contain the exact frozen 23 ATOMIC relations")
        if sum(r["output_mode"] == "proposition" for r in relations) != 22 or self.by_name["isFilledBy"]["output_mode"] == "proposition":
            raise ValueError("Registry must have exactly 22 proposition relations; isFilledBy is filler-only")
        self.hash = digest(self.data)
        self.warnings = [f"allowed_target_kinds_missing:{r['name']}:using_basic_kind_enum_only" for r in relations if "allowed_target_kinds" not in r]

    def eligible(self, node, relation, max_depth):
        if node.atomic_depth >= max_depth or relation["output_mode"] != "proposition" or node.kind not in relation["input_kinds"]:
            return False
        for role in relation["requires"]:
            if role == "x" and node.roles.get("x", "none") in {"none", "unknown", ""}:
                return False
            if role == "other" and not node.roles.get("others"):
                return False
            if role == "explicit_blank":
                return False  # filler-only in this registry
            if role not in {"x", "other", "explicit_blank"}:
                return False
        subkinds = relation.get("entity_subkinds")
        return not subkinds or node.entity_subkind in subkinds

    def legal_actions(self, graph, attempted, max_depth):
        return sorted((node.id, rel["name"]) for node in graph.nodes.values() for rel in self.by_name.values()
                      if (node.id, rel["name"]) not in attempted and self.eligible(node, rel, max_depth))

    def target_kinds(self, relation):
        return self.by_name[relation].get("allowed_target_kinds", ["situation", "state", "entity"])
