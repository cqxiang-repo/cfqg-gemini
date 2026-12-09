"""Deterministic semantic-layer tests without a remote model or FST assets."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pydantic import ValidationError

from cfqg.co_explore_v04 import Config, SemanticRun, run
from cfqg.co_explore_v04.fgd import LocalFGD
from cfqg.co_explore_v04.mock import MockTransport
from cfqg.co_explore_v04.model import provider_transport
from cfqg.co_explore_v04.schema import Budget, FGDConfig
from cfqg.llm_client import LLMError


REPO = Path(__file__).resolve().parents[1]
EVIDENCE = REPO / "experiments"
REPLAY = EVIDENCE / "v035_second_paired" / "records"
DEMO = EVIDENCE / "v04_phase1"


def node(text, kind="situation", x="A", others=None):
    return dict(text=text, kind=kind, x=x, others=others or [])


def room():
    return node("A and B organized a workshop.", others=["B"])


def frame(name, offset=0):
    return SimpleNamespace(name=name, trigger="led", offset=offset, values=())


class Scripted:
    model = "scripted-test"

    def __init__(self, *responses, usage=None):
        self.responses = iter(responses)
        self.calls = []
        self.usage = usage or {}

    def request(self, call, call_id):
        self.calls.append(call)
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return response if isinstance(response, str) else json.dumps(response), self.usage


class Phase1(unittest.TestCase):
    def execute(self, claim, *responses, config=None, **kw):
        return run(claim, config, output_dir=None, transport=Scripted(*responses), **kw)

    def new_session(self, draft, *responses, config=None, local=None):
        s = SemanticRun(draft["text"], config or Config(), transport=Scripted(draft, *responses),
                        output_dir=None, local=local)
        self.assertTrue(s.initialize())
        return s

    def test_two_demo_roots_are_replays_of_archived_claims(self):
        school, purchase = [json.loads(row) for row in (DEMO / "claims.jsonl").read_text(encoding="utf-8").splitlines()]
        for row, kind in [(school, "state"), (purchase, "situation")]:
            s = run(row["claim"], transport=MockTransport.from_archive(REPLAY), output_dir=None)
            original, root = s.get_root_and_claim()
            self.assertEqual(original, row["claim"])
            self.assertEqual(root.kind, kind)
            self.assertNotIn("claims", root.text)
            self.assertFalse(any(c.isdigit() for c in root.text))
            self.assertEqual(root.x, "A")
            self.assertEqual(len(s.graph.nodes), 1)
            self.assertEqual(s.status, "completed")

    def test_hearsay_and_subject_swap(self):
        claim = "我听说你买了车。"
        s = self.execute(claim, node("A bought a car with B."), node("A heard that B bought a car.", others=["B"]))
        self.assertEqual(s.graph.nodes["N0"].text, "A heard that B bought a car.")
        self.assertEqual(s.calls.usage["retry_calls"], 1)
        self.assertIn("hearsay", s.transport.calls[1].system)
        bad = self.execute(claim, node("B heard that A bought a car.", x="B", others=["A"]),
                           config=Config(budget=Budget(max_format_retries=0)))
        self.assertEqual(bad.status, "analysis_failed")
        self.assertFalse(bad.graph.nodes)

    def test_strengthened_or_wrapped_root_rejected(self):
        for claim, content in [("A helped edit a paper.", "A edited the entire paper independently."),
                               ("I organized a workshop.", "A claims that A organized a workshop.")]:
            with self.subTest(claim=claim):
                s = self.execute(claim, node(content), config=Config(budget=Budget(max_format_retries=0)))
                self.assertEqual(s.status, "analysis_failed")

    def test_invalid_episode_drops_only_episode(self):
        for base, episode in [
            (node("A owns a used car.", "state"), {"text": "A bought a car."}),
            (node("A knows B.", "state", others=["B"]), {"text": "A and B went to school together."}),
            (node("A helped edit a paper."), {"text": "A edited the entire paper independently."}),
            (node("A and B lived nearby.", "state", others=["B"]), "invalid candidate"),
        ]:
            with self.subTest(episode=episode):
                s = self.new_session(dict(base, episodes=[episode]))
                self.assertEqual(len(s.graph.nodes), 1)
                self.assertEqual(s.graph.nodes["N0"].text, base["text"])

    def test_state_episode_depth_and_multi_hop_relation_uses_current_node(self):
        basis = "Residences at the site are direct context for the asserted relationship."
        s = self.new_session(
            dict(node("A and B occupied adjacent apartments.", "state", others=["B"]),
                 episodes=[dict(text="A and B lived in neighboring homes.", x="A", others=["B"],
                                grounding="claim_conditioned", basis=basis)]),
            {"candidates": [node("A brought belongings into the building.")]},
            {"candidates": [node("A carried a box through the entrance.")]},
        )
        self.assertEqual(s.get_legal_relations("N0"), ["Causes"])
        self.assertEqual(s.expand("N0", "HasSubEvent")["status"], "head_kind")
        episode = next(n for n in s.graph.nodes.values() if n.origin == "contextual_episode")
        self.assertEqual((episode.depth, episode.epistemic_status, episode.x, episode.others),
                         (0, "claim_conditioned", "A", ("B",)))
        self.assertEqual(s.graph.edges["E1"]["relation"], "contextual_episode")
        self.assertIn("HasSubEvent", s.get_legal_relations(episode.id))
        first = s.expand(episode.id, "HasSubEvent")["added"][0]
        self.assertIn("HasSubEvent", s.get_legal_relations(first))
        second = s.expand(first, "HasSubEvent")["added"][0]
        self.assertEqual(s.graph.nodes[second].depth, 2)
        self.assertEqual(s.expand(second, "HasSubEvent")["status"], "max_depth")
        self.assertEqual(s.get_legal_relations(second), [])
        self.assertIn("contextual_episode", s.get_local_context(first))
        self.assertIn("Recent path", s.transport.calls[-1].user)
        self.assertNotIn("Frame", s.transport.calls[-1].user)
        self.assertEqual(len(s.get_new_semantic_items(1)["nodes"]), 1)

    def test_state_causes_cannot_pass_as_containment(self):
        s = self.new_session(node("A and B were teammates.", "state", others=["B"]), {"candidates": [
            node("As part of their team experience, A practiced a routine."),
            node("A enjoyed a stronger sense of belonging.", "state"),
        ]})
        action = s.expand("N0", "Causes")
        self.assertEqual(len(action["added"]), 1)
        self.assertIn("constituent", action["rejected"][0]["reason"])

    def test_registry_excludes_entity_relations_filler_and_ineligible_roles(self):
        s = self.new_session(node("A argued with a supplier."))
        self.assertEqual(len(s.registry.by_name), 23)
        self.assertEqual(s.expand("N0", "isFilledBy")["status"], "filler_only")
        self.assertEqual(s.expand("N0", "ObjectUse")["status"], "head_kind")
        self.assertEqual(s.expand("N0", "oEffect")["status"], "head_roles_or_scope")
        self.assertEqual(s.expand("N0", "MadeUpRelation")["status"], "unknown_relation")
        self.assertEqual(s.expand("N999", "Causes")["status"], "unknown_node")
        self.assertEqual(s.calls.usage["model_calls"], 1)

    def test_independent_candidate_rejection_and_public_roles(self):
        root = room()
        s = self.new_session(root, {"candidates": [root, dict(node("A booked furniture."), kind="entity"),
                                                 node("A reviewed a contract with a supplier.")]})
        result = s.expand("N0", "HasSubEvent")
        self.assertEqual([r["index"] for r in result["rejected"]], [0, 1])
        self.assertEqual(result["added"], ["N1"])
        n = s.graph.nodes["N1"]
        self.assertEqual((n.depth, n.origin, n.epistemic_status), (1, "expansion", "hypothetical"))
        self.assertEqual(s.graph.edges["E1"]["relation"], "HasSubEvent")
        self.assertEqual(s.calls.usage["retry_calls"], 0)

    def test_empty_duplicate_and_mismatched_other_are_individual_rejections(self):
        valid = node("B wanted a written agenda.", x="B")
        s = self.new_session(room(), {"candidates": [node("A wanted a written agenda."), valid, valid]},
                             {"candidates": [node(" "), node("A revised the plan.", others=["B"]),
                                             node("A presented a handout.")]})
        result = s.expand("N0", "oWant")
        self.assertEqual([e["reason"] for e in result["rejected"]], [
            "relation subject is missing from Tail", "edge already exists in this context"])
        self.assertEqual(s.graph.edges["E1"]["subject"], "B")
        out = s.expand("N0", "HasSubEvent")
        self.assertEqual(len(out["rejected"]), 2)
        self.assertEqual(len(out["added"]), 1)

    def test_tail_kind_uses_registry_constraints(self):
        s = self.new_session(room(), {"candidates": [node("A felt unprepared.", "state"),
                                                    node("A drafted a list of supplies.")]})
        s.registry.by_name["HasSubEvent"]["allowed_target_kinds"] = ["situation"]
        self.assertEqual(s.expand("N0", "HasSubEvent")["rejected"][0]["reason"], "unsupported tail kind for relation")

    def test_prerequisite_allows_independent_actor_and_temporal_inverse_is_rejected(self):
        s = self.new_session(room(), {"candidates": [node("B unlocked the room.", x="B")]},
                            {"candidates": [node("Afterward A booked the room."), node("A drafted an agenda.")]})
        self.assertEqual(s.expand("N0", "xNeed")["status"], "ok")
        self.assertEqual(s.graph.edges["E1"]["subject"], "A")
        out = s.expand("N0", "isAfter")
        self.assertEqual(len(out["added"]), 1)
        self.assertIn("reverses", out["rejected"][0]["reason"])

    def test_duplicate_json_field_does_not_discard_valid_neighbor(self):
        raw = '{"candidates":[{"text":"A rented a room.","text":"A rented a desk."},' + json.dumps(node("A hired support.")) + ']}'
        s = self.new_session(room(), raw)
        out = s.expand("N0", "HasSubEvent")
        self.assertEqual(len(out["added"]), 1)
        self.assertEqual([r["index"] for r in out["rejected"]], [0])

    def test_novel_numeric_private_anchors_do_not_block_plausible_neighbors(self):
        s = self.new_session(room(), {"candidates": [node("A paid a deposit of 12,000 yuan."),
                                                    node("A paid a deposit to reserve the room.")]})
        result = s.expand("N0", "HasSubEvent")
        self.assertEqual(len(result["added"]), 1)
        self.assertIn("numeric value", result["rejected"][0]["reason"])

    def test_repeat_not_charged_and_failed_actions_retry(self):
        s = self.new_session(room(), {"candidates": []}, LLMError("provider timeout"), {"candidates": []})
        self.assertEqual(s.expand("N0", "Causes")["status"], "empty")
        self.assertEqual(s.expand("N0", "Causes")["status"], "already_completed")
        self.assertEqual(s.expand("N0", "HasSubEvent")["status"], "empty")
        self.assertEqual(s.expand("N0", "HasSubEvent")["status"], "already_completed")
        self.assertEqual(s.calls.usage["model_calls"], 4)
        self.assertEqual(s.calls.usage["retry_calls"], 1)

    def test_budget_refusal_and_provider_overrun(self):
        small = self.execute("A worked.", config=Config(budget=Budget(max_total_tokens=8)))
        self.assertEqual(small.status, "budget_exhausted")
        self.assertEqual(small.calls.usage["model_calls"], 0)
        high = Scripted(room(), usage={"input_tokens": 5000, "output_tokens": 5000, "total_tokens": 10000})
        s = run("A and B worked.", output_dir=None, transport=high, actions=[("N0", "HasSubEvent")])
        self.assertTrue(s.calls.usage["budget_overrun"])
        self.assertEqual(s.actions[0]["status"], "budget")
        self.assertEqual(s.calls.usage["total_tokens"], 10000)

    def test_interruption_persists_request_action_and_final_snapshot(self):
        with TemporaryDirectory() as output:
            with self.assertRaises(KeyboardInterrupt):
                run("I organized a workshop.", output_dir=output, transport=Scripted(room(), KeyboardInterrupt()),
                    actions=[("N0", "HasSubEvent")])
            path = next(Path(output).rglob("semantic_run.json"))
            snap = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(snap["status"], "interrupted")
            self.assertEqual(snap["actions"][0]["status"], "interrupted")
            calls = [json.loads(x) for x in path.with_name("llm_calls.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(calls[-1]["status"], "interrupted")
            self.assertEqual(calls[-1]["call_id"], snap["actions"][0]["call_ids"][0])
            self.assertEqual(len(snap["graph"]["nodes"]), 1)

    def test_unsupported_input_is_audited_without_retry(self):
        s = self.execute("Various unrelated contents.", {"unsupported": "Multiple independent claims."})
        self.assertEqual((s.status, s.analysis_status), ("analysis_failed", "unsupported_claim"))
        self.assertEqual(s.calls.usage["model_calls"], 1)

    def test_fgd_multiframe_round_robin_and_cached_slots(self):
        parser = Mock(return_value=[frame("Organizing"), frame("Event"), frame("Organizing", 5)])
        lookup = Mock(side_effect=lambda name: {"Agent": ("Core", name), "Venue": ("Core", "location"),
                                               "Manner": ("Peripheral", "how")})
        local = LocalFGD(parser, lookup, version="fake-1")
        config = Config(fgd=FGDConfig(max_slots_per_node=3))
        s = self.new_session(room(), config=config, local=local)
        self.assertEqual(s.ensure_fgd("N0"), s.fgd_events[0])
        self.assertEqual(parser.call_count, 1)
        self.assertEqual(lookup.call_count, 2)
        self.assertEqual([(x["frame"], x["fe"]) for x in s.graph.slots.values()],
                         [("Organizing", "Agent"), ("Event", "Agent"), ("Organizing", "Agent")])
        self.assertEqual([x["detection"] for x in s.graph.slots.values()], [1, 2, 3])
        self.assertEqual(s.fgd_events[0]["frames"][2]["offset"], 5)
        self.assertEqual(len(s.fgd_events), 1)
        self.assertEqual(s.calls.usage["model_calls"], 1)
        self.assertEqual({x["model_version"] for x in s.graph.slots.values()}, {"fake-1"})

    def test_fgd_empty_error_and_partial_are_distinct(self):
        blank = LocalFGD(Mock(return_value=[]), Mock(), version="fake")
        broken = LocalFGD(Mock(side_effect=RuntimeError("parse failed")), Mock(), version="fake")
        partial = LocalFGD(Mock(return_value=[frame("Missing"), frame("Valid")]),
                           Mock(side_effect=[LookupError("unknown frame"), {"Owner": ("Core", "Definition")}]))
        self.assertEqual(blank.extract("A worked.", 3)["status"], "fgd_empty")
        self.assertEqual(broken.extract("A worked.", 3)["status"], "fgd_error")
        self.assertEqual(partial.extract("A worked.", 3)["status"], "fgd_partial")
        self.assertEqual(partial.extract("A 工作。", 3)["status"], "fgd_unsupported_language")

    def test_missing_assets_and_disabled_mode_do_not_block_expansion(self):
        with TemporaryDirectory() as missing:
            config = Config(fgd=FGDConfig(fst_path=missing, nltk_data=missing))
            s = self.new_session(room(), {"candidates": [node("A composed instructions.")]}, config=config)
            self.assertEqual(s.expand("N0", "HasSubEvent")["status"], "ok")
            self.assertEqual({ev["status"] for ev in s.fgd_events}, {"fgd_unavailable"})
            self.assertFalse(s.local.describe()["remote_fallback"])
            self.assertEqual(s.calls.usage["model_calls"], 2)
        off = self.new_session(room(), config=Config(fgd=FGDConfig(enabled=False)))
        self.assertEqual(off.ensure_fgd("N0")["status"], "fgd_disabled")
        with self.assertRaises(ValidationError):
            FGDConfig(remote_fallback=True)

    def test_cli_offline_saves_only_claim_analysis_and_semantic_expansion(self):
        with TemporaryDirectory() as output:
            result = subprocess.run([sys.executable, "-m", "cfqg.co_explore_v04", "--claims", str(DEMO / "claims.jsonl"),
                "--mock", "--mock-replay", str(REPLAY), "--open-steps", "1", "--output-dir", output],
                cwd=REPO, capture_output=True, encoding="utf-8", errors="replace", timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(list(Path(output).rglob("semantic_run.json"))), 2)
            for path in Path(output).rglob("llm_calls.jsonl"):
                calls = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual([row["stage"] for row in calls], ["analysis", "expansion"])
                self.assertEqual(calls[0]["user"], json.loads(path.with_name("semantic_run.json").read_text(encoding="utf-8"))["claim"])
                self.assertIn("Current node", calls[1]["user"])
                self.assertNotIn("commitments", calls[1]["user"])

    def test_seeded_open_smoke_repeats_same_actions(self):
        runs = [run(room()["text"], output_dir=None, transport=MockTransport(), open_steps=2) for _ in range(2)]
        self.assertEqual([r.actions for r in runs[:1]], [r.actions for r in runs[1:]])

    def test_provider_rejects_overrides_before_request(self):
        legacy = {"api": {"extra_body": {"messages": []}}}
        with self.assertRaisesRegex(ValueError, "override"):
            provider_transport(legacy, Config(), Mock())
