"""Offline targeted revision replay. Model turns are fixtures; local FGD is optional."""
import argparse
from pathlib import Path
from socket import socket
from types import SimpleNamespace
from unittest.mock import patch

from cfqg.co_explore_v04.coexplore import CoExploreConfig, CoExploreRun, FixtureTransport
from cfqg.co_explore_v04.fgd import LocalFGD, configure
from cfqg.co_explore_v04.schema import Budget, FGDConfig, NodeDraft
from cfqg.utils import read_json, write_json


def load_root(session, text):
    draft = NodeDraft(text=text, kind="situation", x="A", others=[])
    session._initialize_root(draft, [])


def isolated(claim, out):
    return CoExploreRun(claim, output_dir=out, claim_id="frontier-probe", transport=FixtureTransport([]))


def add(session, head, text):
    return session.graph.admit(NodeDraft(text=text, kind="situation", x="A", others=[]),
                               session.graph.nodes[head], "HasSubEvent", 1, session.claim)["node_id"]


def frontier_probe(out):
    s = isolated("A repaired an archive cabinet.", out)
    load_root(s, s.claim)
    small = s.reasoning_context(s.initial_delta())
    for i in range(119):
        label = chr(97 + i // 26) + chr(97 + i % 26)
        text = "A checked the archival hinge." if i == 104 else f"A handled an unrelated object {label}."
        add(s, "N0", text)
    older = s.ideas.update({"op":"add", "hypothesis":"A may know the archival hinge.",
                            "need":"Explore the earlier archival hinge action.", "source_refs":["N105"]},
                           visible={"N105"}, evidence=s._source_evidence, round_no=1)
    assert older["status"] == "applied"
    delta = s.initial_delta()
    ctx = s.reasoning_context(delta)
    choice = next(x for x in ctx["shortlist"] if x["anchor_ref"] == "N105")
    assert choice["selection_reason"] == "active_idea"
    s.transport = s.calls.transport = FixtureTransport([
        {"stage":"reasoning", "response":{"updates":[], "next_action":{
            "anchor_ref":"N105", "relation":choice["relation"], "idea_id":"H1", "purpose":"Revisit the archival hinge."}}},
        {"stage":"expansion", "response":{"candidates":[]}},
    ])
    chosen = s.reason_once(delta)
    assert chosen["action_visibility"] == "offered"
    assert s.expand(**chosen["next_action"])["action"]["status"] == "empty"
    rotations = []
    for i in range(2, 10):
        slate = s.reasoning_context(delta)["shortlist"]
        s.frontier.mark_exposed(s, slate, i)
        rotations.append(dict(round=i, shortlist=slate))
    assert any(x["anchor_ref"] == "N2" and x["selection_reason"] == "historical_rotation"
               for turn in rotations for x in turn["shortlist"])
    s.finish()
    write_json(out / "frontier_probe.json", dict(graph_nodes=len(s.graph.nodes),
        small_shortlist=len(small["shortlist"]), offered_shortlist=chosen["shortlist"],
        chosen=chosen["next_action"], actual_input_bytes=chosen["input_bytes"], rotations=rotations))


def path_probe(out):
    s = isolated("A bought a used car.", None)
    load_root(s, s.claim)
    left = add(s,"N0","A inspected the vehicle.")
    right = add(s,"N0","A read the inspection paperwork.")
    end = "A compared the reported tire wear."
    assert add(s,left,end) == add(s,right,end) == "N3"
    for number, route in enumerate((["E1","E3"],["E2","E4"]), 1):
        assert s.ideas.update({"op":"add","hypothesis":f"Knowledge channel {number}.","need":"Find independent evidence.",
            "source_refs":["N3"],"supporting_path_refs":[route],
            "extra_conditions":["If A compared the reported tire wear.","B has independent notes."]},
            visible={"N3","E1","E2","E3","E4"}, evidence=s._source_evidence, round_no=number)["status"]=="applied"
    write_json(out/"path_probe.json",dict(graph=s.snapshot()["graph"],ideas=list(s.ideas.items.values())))


def broken_parser(text):
    raise RuntimeError("scripted local parser error")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fst-path")
    p.add_argument("--nltk-data")
    p.add_argument("--fgd-checks", action="store_true")
    p.add_argument("--fixture-total-tokens", type=int, help="Explicit token ceiling for fixture replay only")
    args = p.parse_args()
    if bool(args.fst_path) != bool(args.nltk_data):
        p.error("Pass both local asset paths, or neither.")
    config = CoExploreConfig(fgd=FGDConfig(mode="eager_all",fst_path=args.fst_path,nltk_data=args.nltk_data))
    if args.fixture_total_tokens is not None:
        budget_options = config.budget.model_dump()
        budget_options["max_total_tokens"] = args.fixture_total_tokens
        config = config.model_copy(update={"budget": Budget(**budget_options)})
    cases = read_json(Path(__file__).with_name("cases.json"))
    with patch.object(socket,"connect",side_effect=AssertionError("offline")), \
            patch.object(socket,"connect_ex",side_effect=AssertionError("offline")):
        local = configure(config.fgd)
        for case in cases:
            run = CoExploreRun(case["claim"], config, claim_id=case["id"], output_dir=args.out,
                               local=local, transport=FixtureTransport(case["replies"])).explore()
            if args.fst_path:
                assert local.mode == "real_local", local.reason
            print(case["id"],run.status,[d["action"]["status"] for d in run.deltas],
                  [(x["node_id"],x["status"],len(x["slot_ids"])) for x in run.fgd_events],flush=True)
            assert run.status=="completed" and len(case["replies"])==run.calls.usage["model_calls"]
            assert all(d["action"]["status"] == "ok" for d in run.deltas)
        if args.fgd_checks:
            for mode, fgd in [
                ("empty",LocalFGD(lambda text: [],lambda frame:{},version="empty")),
                ("unavailable",LocalFGD(mode="unavailable",reason="no configured assets")),
                ("parser-error",LocalFGD(broken_parser,lambda frame:{},version="error")),
                ("fixture-success",LocalFGD(lambda text:[SimpleNamespace(name="Fixture",trigger="A",offset=0,
                    values=(("Participant","A"),))],lambda name:{"Participant":("Core","A scripted FE")},version="fixture")),
            ]:
                case=cases[0]
                run=CoExploreRun(case["claim"],config,claim_id="fgd-"+mode,output_dir=args.out,local=fgd,
                                 transport=FixtureTransport(case["replies"])).explore()
                expected = {
                    "empty": "fgd_empty",
                    "unavailable": "fgd_unavailable",
                    "parser-error": "fgd_error",
                    "fixture-success": "fgd_ok",
                }[mode]
                assert run.status == "completed" and len(run.deltas) == 2
                assert len(run.fgd_events) == 3 and all(event["status"] == expected for event in run.fgd_events)
                if expected != "fgd_ok":
                    assert all(not event["slot_ids"] for event in run.fgd_events)
        frontier_probe(args.out)
        path_probe(args.out)


if __name__=="__main__":
    main()
