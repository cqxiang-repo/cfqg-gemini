from .entities import infer_subkind
from .parsers import parse_initialization


def initialize_claim(claim, graph, llm, prompts, trace):
    system, user = prompts.render("initialization", original_claim=claim)
    response = llm.call("initialization", system, user)
    nodes, relations = parse_initialization(response.text)
    for data in nodes:
        if data["kind"] == "entity":
            data.update(entity_subkind=infer_subkind(data["text"]), decomposition_status="not_applicable")
        node = graph.add_node(**data, creation_ref=f"initialization:{response.call_id}")
        graph.initial_roots.append(node.id)
    for source, relation, target in relations:
        graph.add_edge(f"N{source}", f"N{target}", relation, "initial_structural", 0)
    trace.event("initialization_parsed", call_id=response.call_id, initial_roots=graph.initial_roots, nodes=nodes, relations=relations)
