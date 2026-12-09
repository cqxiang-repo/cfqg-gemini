"""Deterministic checks for the independent co-exploration mode."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from cfqg.co_explore_v04.coexplore import CoExploreConfig, CoExploreRun
from cfqg.co_explore_v04.fgd import LocalFGD
from cfqg.co_explore_v04.ideas import Evidence, Lookup
from cfqg.co_explore_v04.schema import NodeDraft
from test_co_explore_v04_phase1 import Scripted, node


def frame_parser(text):
    return [SimpleNamespace(name="Fixture", trigger=text.split()[0], offset=0, values=(("Actor", "A"),))]


def fixture_fgd():
    schema = {"Actor": ("Core", "An actor"), **{
        f"Peripheral{i}": ("Peripheral", f"Definition {i}") for i in range(16)
    }}
    return LocalFGD(frame_parser, lambda name: schema, version="fixture-only")


def semantic_session(claim, *answers, **kwargs):
    return CoExploreRun(claim, output_dir=None, transport=Scripted(*answers), **kwargs)


class CoExplorationTests(unittest.TestCase):
    def test_fgd_failures_still_deliver_root_and_expansion_to_reasoning(self):
        def broken_parser(text):
            raise RuntimeError("fixture FST failure")

        cases = [
            ("fgd_ok", fixture_fgd()),
            ("fgd_empty", LocalFGD(lambda text: [], lambda frame: {}, version="empty")),
            ("fgd_unavailable", LocalFGD(mode="unavailable", reason="no assets")),
            ("fgd_error", LocalFGD(broken_parser, lambda frame: {}, version="broken")),
        ]
        for expected, local in cases:
            with self.subTest(status=expected):
                root = "A ran a workshop."
                run = semantic_session(root, node(root),
                    {"updates": [], "next_action": {"node_id": "N0", "relation": "HasSubEvent", "purpose": "Find a step."}},
                    {"candidates": [node("A handed out workshop materials.")]},
                    {"updates": [], "next_action": None}, local=local).explore()
                stages = [c.stage for c in run.transport.calls]
                self.assertEqual(stages, ["analysis", "reasoning", "expansion", "reasoning"])
                for call in (run.transport.calls[1], run.transport.calls[3]):
                    annotation, = json.loads(call.user)["delta"]["new_fgd"]
                    self.assertEqual(annotation["status"], expected)
                    if expected != "fgd_ok":
                        self.assertFalse(annotation["frames"])
                self.assertEqual(run.stop_reason, "reasoning_stop")

    def test_fgd_keyboard_interrupt_is_not_a_semantic_failure(self):
        parser = Mock(side_effect=KeyboardInterrupt)
        local = LocalFGD(parser, Mock(), version="interrupted")
        run = semantic_session("A ran a workshop.", node("A ran a workshop."), local=local)
        with self.assertRaises(KeyboardInterrupt):
            run.explore()
        self.assertEqual(run.fgd_events[-1]["status"], "fgd_interrupted")
        self.assertEqual(run.status, "interrupted")
        self.assertEqual(len(run.transport.calls), 1)

    def test_local_framenet_lookup_accepts_corpus_hyphens_but_not_paths(self):
        # The shared backend lives at repository root, outside the installed src package.
        repo = Path(__file__).resolve().parents[1]
        with patch.object(sys, "path", [str(repo), *sys.path]):
            from CFQG_FUNDAMENTAL_ALGORITHM.frame_backend import FrameNetLookup

        reader = Mock()
        reader.frame_by_name.return_value = SimpleNamespace(
            FE={"First_member": SimpleNamespace(coreType="Core", definition="One member of the association.")}
        )
        lookup = FrameNetLookup(reader)
        self.assertEqual(lookup("Co-association"), {"First_member": ("Core", "One member of the association.")})
        with self.assertRaises(LookupError):
            lookup("../Co-association")
        reader.frame_by_name.assert_called_once_with("Co-association")

    def test_candidate_limit_is_five_and_applies_to_the_sent_action_and_admission(self):
        root = "A ran a workshop."
        answers = [node(text) for text in (
            "A organized the table.", "A prepared a handout.", "A set aside supplies.",
            "A gave a short demonstration.", "A received questions.", "A stored the tools afterward.",
        )]
        s = semantic_session(root, node(root), {"candidates": answers})
        self.assertTrue(s.initialize())
        delta = s.expand("N0", "HasSubEvent")
        self.assertEqual(len(delta["new_nodes"]), 5)
        self.assertEqual(delta["rejected_summary"], {"candidate_limit": 1})
        self.assertIn("Generate up to 5 candidates", s.transport.calls[-1].user)

    def test_exact_idea_duplicates_merge_and_keep_new_references(self):
        root = "A helped organize a workshop."
        hypothesis = "A might know how the materials were prepared."
        reply = {"updates": [
            {"op": "add", "hypothesis": hypothesis, "need": "Find access.", "source_refs": ["N0"]},
            {"op": "add", "hypothesis": hypothesis, "need": "Find access.", "source_refs": ["S1"]},
        ]}
        s = semantic_session(root, node(root), reply, local=fixture_fgd())
        self.assertTrue(s.initialize())
        result = s.reason_once(s.initial_delta())
        self.assertEqual([x["status"] for x in result["updates"]], ["applied", "merged"])
        self.assertEqual(s.ideas.items["H1"]["source_refs"], ["N0", "S1"])

    def test_main_loop_alternates_and_can_choose_an_old_node_after_new_evidence(self):
        claim = "A organized an event."
        first = {"updates": [{"op": "add", "hypothesis": "A may know the equipment they handled.",
                              "need": "See possible access routes.", "source_refs": ["S1"]}],
                 "next_action": {"node_id": "N0", "relation": "HasSubEvent", "idea_id": "H1", "purpose": "Find participation"}}
        second = {"updates": [{"op": "branch", "parent_idea_id": "H1", "hypothesis": "A may know the supplies used.",
                               "need": "Look for preparations.", "source_refs": ["N1"]}],
                  "next_action": {"node_id": "N0", "relation": "xEffect", "idea_id": "H2", "purpose": "Look for an effect on the organizer"}}
        final = {"updates": [{"op": "ready", "idea_id": "H2", "knowledge": "Types of supplies collected.",
                              "firsthand_access": "A may have handled them during setup.",
                              "verification": "Compare answers against a preparation checklist.",
                              "unconfirmed_prerequisites": ["A participated in setup.", "B has independent access to the checklist."],
                              "source_refs": ["N2"]}], "next_action": None}
        s = semantic_session(claim, node(claim), first, {"candidates": [node("A set up chairs.")]},
                             second, {"candidates": [node("A gained experience coordinating volunteers.", "state")]},
                             final, local=fixture_fgd())
        s.explore()
        self.assertEqual([c.stage for c in s.transport.calls],
                         ["analysis", "reasoning", "expansion", "reasoning", "expansion", "reasoning"])
        self.assertEqual([d["action"]["node_id"] for d in s.deltas], ["N0", "N0"])
        self.assertEqual([d["action"]["idea_id"] for d in s.deltas], ["H1", "H2"])
        self.assertEqual([x["node_id"] for x in s.fgd_events], ["N0", "N1", "N2"])
        second_user = json.loads(s.transport.calls[3].user)
        self.assertEqual(second_user["delta"]["new_fgd"][0]["node_id"], "N1")
        self.assertEqual(second_user["ideas"][0]["id"], "H1")
        self.assertEqual(s.snapshot()["outcome"],
                         dict(stop_reason="reasoning_stop", engineering_completed=True,
                              discovery_found=True, target_ready=True))
        ready, = s.ideas.knowledge_candidates()
        self.assertEqual(ready["source_refs"], ["S1", "N1", "N2"])
        self.assertEqual(ready["extra_conditions"], [])
        self.assertEqual(set(ready["hypothetical_refs"]), {"N1", "N2"})
        self.assertIn("B has independent access to the checklist.", ready["unconfirmed_prerequisites"])

    def test_invalid_action_is_feedback_and_does_not_trigger_a_model_expansion(self):
        claim = "A owns a workshop."
        s = semantic_session(claim, node(claim, "state"), {
            "updates": [], "next_action": {"node_id": "N0", "relation": "AtLocation", "purpose": "Explore"}},
            {"updates": [], "next_action": None})
        s.explore()
        self.assertEqual(s.deltas[0]["action"]["status"], "invalid_action")
        self.assertEqual(len(s.graph.nodes), 1)
        self.assertEqual([c.stage for c in s.transport.calls], ["analysis", "reasoning", "reasoning"])
        self.assertEqual(json.loads(s.transport.calls[-1].user)["delta"]["action"]["reason"], "entity_anchor_required")
        self.assertFalse(s.snapshot()["outcome"]["discovery_found"])

    def test_frontier_can_surface_and_execute_an_old_node_on_a_120_node_graph(self):
        root = "A repaired shared equipment."
        reply = {"updates": []}
        s = semantic_session(root, node(root), reply, {"candidates": []}, local=fixture_fgd())
        self.assertTrue(s.initialize())
        delta = s.initial_delta()
        small = s.reasoning_context(delta)
        for i in range(119):
            label = chr(97 + i // 26) + chr(97 + i % 26)
            draft = NodeDraft.model_validate(node("A performed fixture operation " + label + "."))
            s.graph.admit(draft, s.graph.nodes["N0"], "HasSubEvent", 1, root)
        self.assertEqual(len(s.graph.nodes), 120)
        s.ideas.update({"op": "add", "hypothesis": "A may know the equipment's condition.",
                        "need": "Find the exact fixture operation ea.",
                        "source_refs": ["N105"]}, visible={"N105"}, evidence=lambda refs, paths: Evidence(), round_no=1)
        available = s.reasoning_context(delta)["shortlist"]
        self.assertLessEqual(len(available), 8)
        self.assertLess(len(json.dumps(s.reasoning_context(delta))), 6500)
        self.assertEqual(len(available), len(small["shortlist"]))
        relevant = next(item for item in available if item["anchor_ref"] == "N105")
        self.assertEqual(relevant["selection_reason"], "active_idea")
        note = s.reasoning_context(delta, [Lookup(ref="N105")])
        self.assertEqual(note["requested"][0]["node"]["id"], "N105")
        self.assertIn("Causes", note["requested"][0]["eligible_relations"])
        reply["next_action"] = {"anchor_ref": "N105", "relation": relevant["relation"], "idea_id": "H1",
                                "purpose": "Follow the older evidence."}
        record = s.reason_once(delta)
        self.assertEqual(record["next_action"]["anchor_ref"], "N105")
        self.assertEqual(record["action_visibility"], "offered")
        self.assertEqual(s.expand(**record["next_action"])["action"]["status"], "empty")
        self.assertGreater(record["omitted_fes"], 0)
        self.assertNotIn("fixture operation eo.", s.transport.calls[-2].user)

    def test_historical_action_and_early_active_idea_can_rotate_into_view(self):
        root = "A worked on a project."
        s = semantic_session(root, node(root), config=CoExploreConfig(idea_window=2))
        self.assertTrue(s.initialize())
        for tag in ("archival task", "unrelated older operation", "recent task"):
            draft = NodeDraft.model_validate(node("A performed an " + tag + "."))
            s.graph.admit(draft, s.graph.nodes["N0"], "Causes", 1, root)
        for number in range(1, 5):
            s.ideas.update({"op": "add", "hypothesis": f"Idea {number} hypothesis.",
                            "need": "Inspect the latest task.", "source_refs": ["N3"]},
                           visible={"N3"}, evidence=lambda refs, paths: Evidence(), round_no=number)
        visited = set()
        visible_ideas = set()
        for turn in range(1, 10):
            ctx = s.reasoning_context(s.initial_delta())
            visible_ideas.update(i["id"] for i in ctx["ideas"])
            if turn > 1:
                visited.update(i["anchor_ref"] for i in ctx["shortlist"] if i["selection_reason"] == "historical_rotation")
            s.frontier.mark_exposed(s, ctx["shortlist"], turn)
            s.ideas.mark_exposed(ctx["ideas"], turn)
        self.assertIn("N2", visited)
        self.assertIn("H1", visible_ideas)

    def test_reasoning_uses_only_delivered_refs_and_carries_hypothetical_conditions(self):
        root = "A organized an event."
        proposal = node("A checked the venue equipment.")
        first = {"updates": [
            {"op": "add", "hypothesis": "A might know the equipment layout.", "need": "Look for access.",
             "source_refs": ["S17"]},
            {"op": "add", "hypothesis": "A might know the equipment layout.", "need": "Look for access.",
             "source_refs": ["N0"]},
        ]}
        later = {"updates": [
            {"op": "branch", "parent_idea_id": "H1", "hypothesis": "A could know what they inspected.",
             "need": "Find how the inspection could be verified.", "source_refs": ["N1"]},
            {"op": "no_gain", "idea_id": "H1", "reason": "No new layout information."},
        ]}
        s = semantic_session(root, node(root), first, {"candidates": [proposal]}, later, local=fixture_fgd())
        self.assertTrue(s.initialize())
        self.assertEqual([x["status"] for x in s.reason_once(s.initial_delta())["updates"]], ["rejected", "applied"])
        delta = s.expand("N0", "HasSubEvent")
        turn = s.reason_once(delta)
        self.assertEqual(turn["updates"][0]["new_evidence"], ["N1"])
        self.assertEqual(s.ideas.items["H2"]["extra_conditions"], [])
        self.assertEqual(s.ideas.items["H2"]["hypothetical_refs"], ["N1"])
        self.assertEqual(s.ideas.items["H2"]["supporting_path_refs"], [["E1"]])
        self.assertEqual(turn["updates"][1]["status"], "logged")
        self.assertIn("N1", s.graph.nodes)

    def test_claim_adapter_and_full_root_fgd(self):
        claim = "我去年去看了比赛。"
        draft = node("A went to watch a match last year.")
        s = semantic_session(claim, draft, local=fixture_fgd(), context="User-provided: B is the recipient.")
        self.assertTrue(s.initialize())
        self.assertEqual(len(s.graph.nodes), 1)
        self.assertEqual(len(s.graph.slots), 17)
        self.assertEqual(json.loads(s.transport.calls[0].user),
                         {"claim": claim, "provided_context": s.claim_context})
        self.assertEqual(s.get_node_context("N0")["text"], draft["text"])
        observation, = s.get_fgd("N0")["observations"]
        self.assertEqual(observation["elements"][0]["observed_text"], "A")
        self.assertEqual(observation["elements"][-1]["fill_status"], "unfilled")
        self.assertEqual(s.snapshot()["graph"]["nodes"][0]["frame_observation_ids"], [observation["id"]])
        self.assertTrue(s.local.extract(draft["text"], None)["cached"])

    def test_root_state_and_unavailable_fgd_remain_available(self):
        s = semantic_session("我不是你的同事。", node("A was not B's colleague.", "state", others=["B"]))
        self.assertTrue(s.initialize())
        self.assertEqual(s.get_fgd("N0")["status"], "fgd_unavailable")
        self.assertIn("HasSubEvent", s.get_eligible_actions("N0"))
        self.assertEqual(s.graph.eligibility(s.graph.nodes["N0"], "HasSubEvent"), "head_kind")
        self.assertEqual(set(s.graph.nodes), {"N0"})
        self.assertEqual(len(s.transport.calls), 1)

    def test_expansion_normalizes_redundant_other_and_retains_independent_candidates(self):
        root = node("A bought a used car.")
        answers = [
            dict(node("A negotiated with the seller.", others=["B"]), relation="HasSubEvent"),
            node("A inspected the car."),
            node("A paid 1234 dollars."),
        ]
        s = semantic_session("我买过一辆二手车。", root, {"candidates": answers}, local=fixture_fgd())
        self.assertTrue(s.initialize())
        delta = s.expand("N0", "HasSubEvent", "Explore possible first-hand steps")
        self.assertEqual(delta["action"]["status"], "ok")
        self.assertEqual([n["text"] for n in delta["new_nodes"]],
                         ["A negotiated with the seller.", "A inspected the car."])
        self.assertEqual(s.graph.nodes["N1"].others, ())
        self.assertEqual(delta["rejected_summary"], {"unsupported_value": 1})
        self.assertEqual(len(delta["new_fgd"]), 2)
        self.assertTrue(all(x["status"] == "fgd_ok" for x in delta["new_fgd"]))
        self.assertIn("Explore possible first-hand steps", s.transport.calls[-1].user)
        hit = s.expand("N0", "HasSubEvent", "A different Idea")
        self.assertEqual(hit["action"]["status"], "cached")
        self.assertEqual(hit["new_nodes"], [])
        self.assertEqual(hit["action"]["cached_result"]["refs"], ["N1", "N2", "E1", "E2"])
        self.assertEqual(len(s.transport.calls), 2)

    def test_empty_action_is_completed_and_cached(self):
        s = semantic_session("A donated equipment.", node("A donated equipment."), {"candidates": []})
        self.assertTrue(s.initialize())
        self.assertEqual(s.expand("N0", "HasSubEvent")["action"]["status"], "empty")
        self.assertEqual(s.expand("N0", "HasSubEvent")["action"]["status"], "cached")
        self.assertEqual(len(s.transport.calls), 2)

    def test_multiple_parents_reuse_node_without_repeating_fgd(self):
        sample = node("A used a wrench.")
        s = semantic_session("A fixed a shared cabinet.", node("A fixed a shared cabinet."),
                             {"candidates": [node("A tightened the handle."), node("A adjusted a hinge.")]},
                             {"candidates": [sample]}, {"candidates": [sample]}, local=fixture_fgd(),
                             config=CoExploreConfig(budget={"max_expansions": 3, "max_total_tokens": 16000}))
        self.assertTrue(s.initialize())
        s.expand("N0", "HasSubEvent")
        s.expand("N1", "HasSubEvent")
        delta = s.expand("N2", "HasSubEvent")
        self.assertFalse(delta["new_nodes"])
        self.assertFalse(delta["new_fgd"])
        self.assertEqual(delta["newly_supported_old_nodes_or_edges"], [{"node_id": "N3", "edge_id": "E4"}])
        self.assertEqual(len(s.fgd_events), 4)

    def test_qualified_state_needs_conditions_and_physical_requires_an_entity(self):
        root = node("A may have been B's neighbor.", "state", others=["B"])
        proposal = node("A used facilities near B's home.", others=["B"])
        s = semantic_session("我可能是你以前的邻居。", root, {"candidates": [
            proposal, dict(proposal, conditions=["If A actually lived in that neighborhood."]),
        ]})
        self.assertTrue(s.initialize())
        invalid = s.expand("N0", "ObjectUse")
        self.assertEqual(invalid["action"]["reason"], "entity_anchor_required")
        self.assertEqual(len(s.transport.calls), 1)
        delta = s.expand("N0", "Causes")
        self.assertEqual(delta["rejected_summary"], {"condition_required": 1})
        tail, = delta["new_nodes"]
        self.assertEqual(tail["conditions"], ["If A actually lived in that neighborhood."])
        self.assertEqual(tail["epistemic_status"], "hypothetical")

    def test_state_school_experience_and_literal_school_entity_are_distinct_anchors(self):
        root = "A and B were elementary school classmates."
        s = semantic_session("我是你的小学同学。", node(root, "state", others=["B"]),
                             {"candidates": [node("A and B attended a lesson together.", others=["B"])]},
                             {"candidates": [dict(text="An elementary school can be in a residential area.",
                                                  kind="state", x=None, others=[])]})
        self.assertTrue(s.initialize())
        school = s.register_entity_anchor("N0", "elementary school")
        self.assertEqual((school.mention_text, root[slice(*school.span)]), ("elementary school", "elementary school"))
        self.assertEqual(s.expand(school.id, "HasSubEvent")["action"]["reason"], "proposition_anchor_required")
        experience = s.expand("N0", "HasSubEvent", focus_text="Shared attendance in elementary school")
        physical = s.expand(school.id, "AtLocation")
        self.assertEqual(s.graph.nodes["N0"].kind, "state")
        self.assertEqual(experience["new_nodes"][0]["epistemic_status"], "hypothetical")
        self.assertEqual(physical["new_edges"][0]["anchor_ref"], school.id)
        self.assertEqual(physical["new_edges"][0]["head"], "N0")
        self.assertIn("Physical Head", s.transport.calls[-1].user)
        self.assertEqual(len(s.transport.calls), 3)

    def test_object_use_requires_an_explicit_object_mention_even_on_a_hypothetical_node(self):
        root = "A has access to a library."
        s = semantic_session(root, node(root, "state"),
            {"candidates": [node("A used a library card at a counter.")]},
            {"candidates": [dict(text="A library card can identify a borrower.", kind="state", x=None, others=[])]})
        self.assertTrue(s.initialize())
        with self.assertRaisesRegex(ValueError, "absent"):
            s.register_entity_anchor("N0", "library card", "artifact")
        s.expand("N0", "HasSubEvent")
        card = s.register_entity_anchor("N1", "library card")
        self.assertEqual(card.epistemic_status, "hypothetical")
        self.assertEqual(s.expand(card.id, "ObjectUse")["action"]["reason"], "entity_subkind_required")
        self.assertEqual(s.register_entity_anchor("N1", "library card", "artifact").id, card.id)
        self.assertEqual(s.expand(card.id, "ObjectUse")["action"]["status"], "ok")

    def test_action_cache_keeps_focus_and_assumptions_separate(self):
        root = "A shared a room with B."
        s = semantic_session(root, node(root, "state", others=["B"]), *({"candidates": []},)*3,
                             config=CoExploreConfig(budget={"max_expansions": 3, "max_total_tokens": 12000}))
        self.assertTrue(s.initialize())
        for text, assumptions in (("Shared work", []), ("Shared work", ["They were on the same shift."]),
                                  ("Shared cleanup", [])):
            self.assertEqual(s.expand("N0", "HasSubEvent", focus_text=text, assumptions=assumptions)["action"]["status"], "empty")
        hit = s.expand("N0", "HasSubEvent", focus_text=" Shared  work. ")
        self.assertEqual(hit["action"]["status"], "cached")
        self.assertEqual(len(s.transport.calls), 4)

    def test_multiparent_idea_records_selected_path_and_only_extra_conditions(self):
        root = "A bought a used car."
        s = semantic_session(root, node(root))
        self.assertTrue(s.initialize())

        def add(head, text):
            return s.graph.admit(NodeDraft.model_validate(node(text)), s.graph.nodes[head], "HasSubEvent", 1, root)

        add("N0", "A inspected the car.")
        add("N0", "A reviewed the seller's inspection paperwork.")
        tail = "A compared the reported tire wear."
        first = add("N1", tail)
        alternate = add("N2", tail)
        self.assertEqual(first["node_id"], alternate["node_id"])
        visible = {"N3", "E1", "E2", "E3", "E4"}
        for number, prefix in enumerate((["E1", "E3"], ["E2", "E4"]), 1):
            status = s.ideas.update(
                {"op": "add", "hypothesis": f"Path {number} evidence about tires.",
                 "need": "Identify what could be independently checked.", "source_refs": ["N3"],
                 "supporting_path_refs": [prefix],
                 "extra_conditions": ["If A compared the reported tire wear.", "B has an independent record."]},
                visible=visible, evidence=s._source_evidence, round_no=number,
            )
            self.assertEqual(status["status"], "applied")
            self.assertEqual(status["supporting_path_refs"], [prefix])
            self.assertEqual(status["extra_conditions"], ["B has an independent record."])
            self.assertEqual(set(status["hypothetical_refs"]), {f"N{number}", "N3"})
        self.assertEqual(s.graph.nodes["N3"].epistemic_status, "hypothetical")
        invalid = s.ideas.update(
            {"op": "refine", "idea_id": "H1", "new_need": "Mix two unrelated steps.",
             "supporting_path_refs": [["E1", "E4"]]}, visible=visible, evidence=s._source_evidence, round_no=3,
        )
        self.assertEqual(invalid["status"], "rejected")
        self.assertEqual(s.ideas.items["H1"]["supporting_path_refs"], [["E1", "E3"]])

    def test_no_gain_is_scoped_and_another_idea_can_reuse_or_refocus(self):
        root = "A ran a workshop."
        s = semantic_session(root, node(root), {"candidates": []}, {"candidates": []})
        self.assertTrue(s.initialize())
        for i in (1, 2):
            s.ideas.update({"op": "add", "hypothesis": f"Case {i}.", "need": "Find direct experience.",
                            "source_refs": ["N0"]}, visible={"N0"}, evidence=s._source_evidence, round_no=1)
        s.expand("N0", "HasSubEvent", idea_id="H1")
        result = s.ideas.update({"op": "no_gain", "idea_id": "H1", "reason": "No examples."},
                                visible={"N0"}, evidence=s._source_evidence, round_no=2)
        self.assertEqual(result["status"], "logged")
        self.assertEqual(s.expand("N0", "HasSubEvent", idea_id="H2")["action"]["status"], "cached")
        self.assertEqual(s.expand("N0", "HasSubEvent", idea_id="H2", focus_text="Handling equipment")["action"]["status"], "empty")
        self.assertEqual(len(s.transport.calls), 3)
