"""Incremental action index and bounded, deterministic shortlist."""
from collections import Counter, defaultdict
import re


def terms(text):
    return set(re.findall(r"[A-Za-z]{3,}|[\u3400-\u9fff]", text.casefold()))


class Frontier:
    def __init__(self):
        self.items = {}
        self.by_anchor = {}
        self.signatures = {}
        self.neighbors = defaultdict(dict)
        self.edge_count = 0
        self.exposed = {}
        self.by_idea = {}
        self.idea_needs = {}

    def sync(self, run):
        graph = run.graph
        for ref in (*graph.nodes, *graph.entity_anchors):
            entity = graph.entity_anchors.get(ref)
            node = graph.nodes[entity.source_node_id if entity else ref]
            signature = node.depth, node.x, node.others, entity
            if signature == self.signatures.get(ref):
                continue
            self.signatures[ref] = signature
            for key in self.by_anchor.get(ref, ()):
                self.items.pop(key, None)
            live = []
            for name in run.get_legal_relations(ref):
                key = run._anchor(ref, name)[0].key
                relation = run.registry.by_name[name]
                self.items[key] = {
                    "anchor_ref": ref, "source_node": node.id, "node_kind": node.kind,
                    "anchor_brief": (entity.mention_text if entity else node.text)[:180],
                    "anchor_origin": "entity_mention" if entity else node.origin,
                    "anchor_epistemic_status": node.epistemic_status,
                    "relation": name, "relation_group": relation["category"],
                    "source_refs": [node.id] if not entity else list(dict.fromkeys([node.id, entity.source_ref])),
                }
                live.append(key)
            self.by_anchor[ref] = live
        if self.edge_count != len(graph.edges):
            for number in range(self.edge_count + 1, len(graph.edges) + 1):
                edge = graph.edges[f"E{number}"]
                self.neighbors[edge["head"]][edge["tail"]] = None
                self.neighbors[edge["tail"]][edge["head"]] = None
            self.edge_count = len(graph.edges)
        self.by_idea = {
            idea["id"]: tuple(dict.fromkeys(node for ref in idea["source_refs"] if (node := run._source_node(ref))))
            for idea in run.ideas.items.values() if idea["status"] == "active"
        }
        self.idea_needs = {idea_id: terms(run.ideas.items[idea_id]["need"]) for idea_id in self.by_idea}

    def shortlist(self, run, new_refs):
        self.sync(run)
        c = run.config
        linked = defaultdict(dict)
        for idea, refs in self.by_idea.items():
            for node in refs:
                linked[node][idea] = 2
                # Keep locality bounded when a source has many outgoing edges.
                for neighbor in list(self.neighbors[node])[:4]:
                    linked[neighbor].setdefault(idea, 1)
        needs = set().union(*self.idea_needs.values())
        keys = [key for key in self.items if key not in run.completed
                and run.attempts[key] < c.budget.max_transport_attempts_per_action]
        new, active, history = [], [], []
        relevance, age = {}, {}
        for key in keys:
            item = self.items[key]
            ref, node = item["anchor_ref"], item["source_node"]
            group = new if ref in new_refs or node in new_refs else active if node in linked else history
            group.append(key)
            relevance[key] = (
                max(linked.get(node, {}).values(), default=0),
                len(terms(item["anchor_brief"]) & needs),
            )
            age[key] = self.exposed.get(key, 0)

        result, chosen = [], set()
        anchors, relations = Counter(), Counter()

        def take(group, count, reason, *, fair=False):
            for _ in range(count):
                available = [key for key in group if key not in chosen]
                if not available or len(result) >= c.shortlist_width:
                    return

                def rank(key):
                    ref, _, relation, _ = key
                    relevance_key = tuple(-x for x in relevance[key])
                    diversity = anchors[ref], relations[relation]
                    if fair:
                        return age[key], *diversity, *relevance_key
                    return *diversity, *relevance_key, age[key]

                key = min(available, key=rank)
                item = self.items[key]
                ref, _, relation, _ = key
                result.append(dict(item, selection_reason=reason, last_exposed_round=self.exposed.get(key),
                                   related_idea_ids=list(linked.get(item["source_node"], {})),
                                   tried=bool(run.attempts[key]), cached=False))
                chosen.add(key)
                anchors[ref] += 1
                relations[relation] += 1

        reserved = min(len(history), c.shortlist_history, c.shortlist_width)
        take(new, min(c.shortlist_new, c.shortlist_width - reserved), "new_delta")
        take(active, min(c.shortlist_ideas, c.shortlist_width - reserved - len(result)), "active_idea")
        if reserved:
            take(history, 1, "historical_relevance")
            take(history, reserved - 1, "historical_rotation", fair=c.fair_revisit)
        take(keys, c.shortlist_width - len(result), "remaining", fair=c.fair_revisit)
        return result

    def mark_exposed(self, run, shortlist, round_no):
        for item in shortlist:
            anchor, _ = run._anchor(item["anchor_ref"], item["relation"])
            self.exposed[anchor.key] = round_no
