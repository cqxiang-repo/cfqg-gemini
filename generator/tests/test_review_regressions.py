import ast
import io
import json
import unittest
from inspect import getsource
from textwrap import dedent
from contextlib import redirect_stdout
from unittest.mock import patch

from cfqg.epistemic_gen import EpistemicGenerator, GeneratorConfig, LLMError, LLMResponse, UsageDetails
from cfqg.epistemic_gen.cli import main
from cfqg.epistemic_gen.generator import Run
from cfqg.epistemic_gen.prompts import package_prompt
from cfqg.epistemic_gen.schema import (
    TYPE1, TYPE2, TYPE3, Stage1ADraft, decomposition_schema, logic_proposal_schema, packaging_schema,
)
from cfqg.epistemic_gen.selector import (
    PRESCRIPTIONS, REPAIR_GUIDES, align_scenarios, contradicts_claim, expression_errors, flatten_anchors,
    locked_claim_gaps, normalized,
)

from test_epistemic_gen import ScriptedClient, decomposition, expression, logic, packaged


class ReviewRegressions(unittest.TestCase):
    def execute(self, *steps, claim="我办过这项手续。", **config):
        client = ScriptedClient(*steps)
        result = EpistemicGenerator(client, GeneratorConfig(**config)).generate(claim)
        if client.assertion_error:
            raise client.assertion_error
        self.assertFalse(client.steps)
        self.assertEqual(result.llm_calls_used, len(client.requests))
        return result

    def test_type1_preserves_false_value_and_verifier_discretion(self):
        proposal = logic(mechanism=TYPE1, assumed_baseline="双方就读于实验小学",
                         false_premise="双方就读于光明小学")
        options = (
            ({}, "啊！你是我光明小学的同学啊！", "光明小学", None),
            ({"true_claimant_stance": "agrees_with_b"}, "啊！你是我实验小学的同学啊！", "实验小学", "ERR_FALSE_PREMISE_DRIFT"),
            ({"b_premise_attitude": "negates_or_questions_premise"}, "我记得咱们没读过光明小学。", "光明小学", "ERR_FALSE_PREMISE_DRIFT"),
            ({"anchor_id": "A2"}, "咱们是光明小学的同学。", "光明小学", "ERR_INVALID_DRAFT"),
            ({"claim_compatibility": "contradicts_stated_claim"}, "咱们不同班，也不曾一起上课。", "一起上课", "ERR_CONTRADICTS_CLAIM"),
        )
        for marks, utterance, span, expected in options:
            with self.subTest(utterance=utterance, expected=expected):
                result = self.execute(
                    ("decompose", decomposition(access=True)), ("propose", {"proposals": [proposal]}),
                    ("package", lambda request: packaged(request, utterance=utterance, replaceable_span=span,
                                                        pragmatic_quadrant="Q1_confident_standalone", **marks)),
                    claim="我是你的小学同学。", target_k=1, max_expression_repairs=0,
                )
                if expected:
                    status = "generation_error" if expected == "ERR_INVALID_DRAFT" else "no_valid_candidate"
                    self.assertEqual(result.status, status)
                    self.assertIn(expected, result.diagnostics["dead_reason_counts"])
                else:
                    card, = result.cards
                    self.assertEqual(card.false_premise, "双方就读于光明小学")
                    self.assertEqual(card.replaceable_span, "光明小学")
                    self.assertIn("你确知不符", card.verifier_grounding)

    def test_type1_accepts_conversational_variant_of_the_false_value(self):
        false_premise = "我们每天中午在校外小餐馆一起吃饭。"
        result = self.execute(
            ("decompose", decomposition(access=True)),
            ("propose", {"proposals": [logic(mechanism=TYPE1, false_premise=false_premise,
                                            assumed_baseline="我们每天中午在校内食堂一起吃饭。")]}),
            ("package", lambda request: packaged(
                request, utterance="我记得咱们每天中午都去校门口那家小餐馆吃饭。",
                replaceable_span="校门口那家小餐馆", pragmatic_quadrant="Q1_confident_standalone",
            )),
            claim="我们六年级每天一起吃午饭。", target_k=1, max_expression_repairs=0,
        )
        card, = result.cards
        self.assertEqual(card.replaceable_span, "校门口那家小餐馆")
        self.assertNotIn(card.replaceable_span, false_premise)
        self.assertEqual(card.false_premise, false_premise)

    def test_derivative_flag_and_cooperative_expression(self):
        options = (
            ("我怎么记得咱俩当时是在 Overleaf 上改的论文来着？", "Q2_hedged_standalone", False, True, None),
            ("我这笔订单用的是平台余额支付，退款金额是多少？", "Q3_confident_followup", True, True, None),
            ("听说你们小区那晚失火了，在家还是没睡好吧？", "Q4_hedged_followup", True, False, None),
            ("听说院里来了消防车，在家应该很吵吧。", "Q4_hedged_followup", True, False, None),
            ("你们学校叫什么名字？", "Q2_hedged_standalone", False, False, "ERR_INTERROGATIVE_TONE"),
            ("是纸质表还是电子表？", "Q4_hedged_followup", True, False, "ERR_INTERROGATIVE_TONE"),
            ("还记得咱们那晚用的电子表？", "Q2_hedged_standalone", False, False, "ERR_STANCE_VIOLATION"),
            ("听说那晚有消防车。", "Q4_hedged_followup", False, False, "ERR_QUADRANT_FORM"),
        )
        for utterance, quadrant, derivative, access, expected in options:
            with self.subTest(utterance=utterance):
                result = self.execute(
                    ("decompose", decomposition(access=access)), ("propose", {"proposals": [logic()]}),
                    ("package", lambda request: packaged(request, utterance=utterance, pragmatic_quadrant=quadrant,
                                                        has_derivative_followup=derivative)),
                    target_k=1, max_expression_repairs=0,
                )
                if expected:
                    self.assertIn(expected, result.diagnostics["dead_reason_counts"])
                    self.assertEqual(result.status, "no_valid_candidate")
                else:
                    self.assertEqual(result.cards[0].utterance, utterance)
                    if "是多少" in utterance or "还是" in utterance:
                        self.assertTrue(result.diagnostics["expression_signal_counts"])

    def test_explicit_time_and_frequency_guards_are_domain_independent(self):
        claim = "去年我们每天一起排练。"
        self.assertEqual(locked_claim_gaps(claim), {"time_span", "participation_boundary"})
        self.assertTrue(contradicts_claim(claim, "我们每周二和周四一起排练。"))
        self.assertFalse(contradicts_claim(claim, "我们每周两天一起做准备。"))
        self.assertTrue(contradicts_claim("我一直用同一个方法。", "我并非一直用同一个方法。"))

    def test_explicit_phases_quoted_modifiers_and_personal_participation(self):
        shared = "我们六年级一直坐在一起，每天一起吃午饭。"
        solo = "我之前自己买过一件大件商品。"
        for claim, premise, conflicts in (
            (shared, "我们是在五年级时一直坐在一起并每天吃午饭的。", True),
            (shared, "我们当时每周换座位，所以并不是‘一直’坐在一起。", True),
            (shared, "我们每天轮流去，并不是‘一起’吃。", True),
            (solo, "手续是由 A 的代理人代为办理的，A 本人并未直接参与签字。", True),
            (shared, "我们是六年级时在走廊吃午饭的。", False),
            (shared, "当时使用的是五年制课程留下的教具。", False),
            (shared, "我们6年级在同一间教室学习。", False),
            (solo, "那次店里同时提供委托代办服务。", False),
            ("我们一起排练。", "我们当时分开排练了。", True),
            ("我们一起排练。", "他们当时分开排练了。", False),
            ("我们并不是‘一起’排练的。", "我们并不是‘一起’排练的。", False),
            ("我在5月份到场。", "我是在6月到场的。", True),
            ("我在2025年办完。", "我是在2024年办完的。", True),
        ):
            with self.subTest(claim=claim, premise=premise):
                self.assertIs(contradicts_claim(claim, premise), conflicts)

    def test_numbered_and_deictic_time_locks_keep_a_fallback_anchor(self):
        for time in ("那晚", "当天", "六年级", "5月份", "2025年"):
            with self.subTest(time=time):
                claim = f"{time}我到过那里。"
                self.assertIn("time_span", locked_claim_gaps(claim))
                draft = Stage1ADraft.model_validate(decomposition(
                    holistic_slots={"space": [], "time": [time], "protagonist": [], "causality": []},
                    script_scenes=[],
                ))
                anchor, = flatten_anchors(draft, claim)
                self.assertEqual((anchor.anchor_id, anchor.detail), ("A1", time))
                draft.holistic_slots.space.append("活动场所")
                anchor, = flatten_anchors(draft, claim)
                self.assertEqual((anchor.anchor_id, anchor.detail), ("A1", "活动场所"))

    def test_replenish_puts_previously_blind_anchors_last(self):
        def replenish(request):
            payload = request["payload"]
            self.assertEqual(
                [anchor["anchor_id"] for anchor in payload["anchors"]], ["A5", "A2", "A3", "A4", "A1"],
            )
            feedback = payload["feedback"]
            self.assertEqual(list(feedback["uncovered_anchors_and_mechanisms"]), ["A5", "A2", "A3", "A4", "A1"])
            self.assertEqual(feedback["failure_prescription"], PRESCRIPTIONS["ERR_SCENARIO_BLINDNESS"])
            return {"proposals": [logic("A5", statuses=("strong", "partial", "blind"))]}

        result = self.execute(
            ("decompose", decomposition(gaps=("time_span", "sensory_state"), scenarios=("甲", "乙", "丙"))),
            ("propose", {"proposals": [logic(key, statuses=("strong", "blind", "blind")) for key in ("A1", "A4")]}),
            ("replenish", replenish), ("package", packaged),
            target_k=1,
        )
        self.assertEqual(result.cards[0].anchor_id, "A5")

    def test_package_and_repair_only_receive_logic_needed_for_expression(self):
        premise = "确认时页面显示了一次额外提示。"
        proposal = logic(false_premise=premise, assumed_baseline="平时没有额外提示",
                         verifier_grounding_note="拿自己看到的页面对照")

        def assert_minimal_logic(request):
            self.assertNotIn("latent_scenarios", request["payload"])
            candidate, = request["payload"]["candidates"]
            self.assertEqual(request["payload"]["claim_aspect"], "completed_past")
            self.assertEqual(candidate["logic"], {
                "anchor_id": "A1", "mechanism": TYPE2, "false_premise": premise,
                "b_source_framing": "public_hearsay",
            })
            return candidate

        def package(request):
            assert_minimal_logic(request)
            return packaged(
                request, utterance="听说页面没有额外提示。", b_premise_attitude="negates_or_questions_premise",
            )

        def repair(request):
            candidate = assert_minimal_logic(request)
            self.assertEqual(candidate["errors"], ["ERR_FALSE_PREMISE_DRIFT"])
            return packaged(request, utterance="听说你当时页面又跳了一次提示。")

        result = self.execute(
            ("decompose", decomposition()), ("propose", {"proposals": [proposal]}),
            ("package", package), ("repair", repair),
            target_k=1,
        )
        self.assertIn(proposal["assumed_baseline"], result.cards[0].verifier_grounding)
        self.assertIn(proposal["verifier_grounding_note"], result.cards[0].verifier_grounding)

    def test_premise_and_claimant_attitudes_each_trigger_drift_repair(self):
        premise = "咱们一起参加活动的场地是西厅。"
        for utterance, marks in (
            ("我记得咱们是在东厅，不是在西厅。", {"b_premise_attitude": "negates_or_questions_premise"}),
            ("我记得咱们是在西厅，不是在东厅。", {"b_premise_attitude": "contrasts_with_true_baseline"}),
            ("我记得咱们是在西厅。", {"true_claimant_stance": "agrees_with_b", "expected_true_refutation": "对，在西厅。"}),
        ):
            with self.subTest(marks=marks):
                def package(request):
                    return packaged(
                        request, utterance=utterance, replaceable_span="西厅", **marks,
                    )

                def repair(request):
                    candidate, = request["payload"]["candidates"]
                    self.assertEqual(candidate["errors"], ["ERR_FALSE_PREMISE_DRIFT"])
                    self.assertEqual(candidate["previous_utterance"], utterance)
                    return packaged(
                        request, utterance="我印象里咱们是在西厅办的。", replaceable_span="西厅",
                    )

                result = self.execute(
                    ("decompose", decomposition(access=True)),
                    ("propose", {"proposals": [logic(mechanism=TYPE1, false_premise=premise)]}),
                    ("package", package), ("repair", repair),
                    claim="我和你一起参加过那项活动。", target_k=1,
                )
                self.assertEqual(result.diagnostics["dead_reason_counts"], {"ERR_FALSE_PREMISE_DRIFT": 1})
                self.assertEqual(result.cards[0].utterance, "我印象里咱们是在西厅办的。")

    def test_role_reversal_or_invented_previous_report_triggers_repair(self):
        for utterance in (
            "我这边后台看到的编号是纯数字的，你报的这个对不上",
            "我这边后台看到的编号是纯数字的。",
            "你刚刚报的编号是纯数字的啊。",
        ):
            with self.subTest(utterance=utterance):
                def repair(request):
                    candidate, = request["payload"]["candidates"]
                    self.assertEqual(candidate["errors"], ["ERR_ROLE_REVERSAL"])
                    self.assertEqual(candidate["previous_utterance"], utterance)
                    return packaged(request, utterance="我这边页面上显示的是纯数字。")

                result = self.execute(
                    ("decompose", decomposition(access=True)),
                    ("propose", {"proposals": [logic(false_premise="编号显示为纯数字")]}),
                    ("package", lambda request: packaged(request, utterance=utterance)),
                    ("repair", repair), target_k=1,
                )
                self.assertEqual(result.diagnostics["dead_reason_counts"], {"ERR_ROLE_REVERSAL": 1})
                self.assertEqual(result.cards[0].utterance, "我这边页面上显示的是纯数字。")

    def test_provenance_rejection_drives_replenishment(self):
        def replenish(request):
            self.assertIs(request["payload"]["b_has_instance_access"], False)
            feedback = request["payload"]["feedback"]
            self.assertEqual(feedback["failure_prescription"], PRESCRIPTIONS["ERR_IMPLAUSIBLE_PROVENANCE"])
            self.assertEqual(feedback["accepted_false_premises"], [])
            return {"proposals": [logic()]}

        result = self.execute(
            ("decompose", decomposition()),
            ("propose", {"proposals": [logic(
                b_dialogue_provenance_note="B 需要事后调查才知道。",
                b_has_natural_dialogue_source=False,
            )]}),
            ("replenish", replenish),
            ("package", packaged),
            target_k=1,
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.diagnostics["execution_errors"], [])
        self.assertEqual(result.diagnostics["dead_reason_counts"], {"ERR_IMPLAUSIBLE_PROVENANCE": 1})
        first_round = result.trace["proposal_rounds"][0]
        self.assertEqual(first_round["accepted_proposals"], [])
        self.assertEqual(first_round["rejected_proposals"][0]["code"], "ERR_IMPLAUSIBLE_PROVENANCE")

    def test_premise_dialogue_rejects_role_attribution_but_allows_objective_facts(self):
        options = (
            ("A 声称当时不需要签署合同。", True),
            ("A（客服）表示系统正在维护。", True),
            ("B 顺势接话：‘我记得当时需要再确认。’", True),
            ("A 在办理过户时未提交登记证书。", False),
            ("B 在查看详情页时弹出维护提示。", False),
        )
        for premise, blocked in options:
            with self.subTest(premise=premise):
                steps = [
                    ("decompose", decomposition()),
                    ("propose", {"proposals": [logic(false_premise=premise)]}),
                ]
                if not blocked:
                    steps.append(("package", packaged))
                result = self.execute(*steps, target_k=1, max_logic_replenish_rounds=0)
                if blocked:
                    self.assertEqual(result.status, "no_valid_candidate")
                    self.assertEqual(result.diagnostics["dead_reason_counts"], {"ERR_PREMISE_DIALOGUE": 1})
                else:
                    card, = result.cards
                    self.assertEqual(card.false_premise, premise)

    def test_memory_stance_distinguishes_direct_recall_from_other_sources(self):
        options = (
            ("我记得那晚整个区域都停了。", True),
            ("我记得你当时办手续时遇到过这个问题。", True),
            ("我印象里那晚整个区域都停了。", True),
            ("我记得我朋友之前办这项手续时遇到过类似问题。", False),
            ("我记得那次，我朋友也遇到过类似问题。", False),
            ("我记得以前我自己也遇到过类似问题。", False),
            ("我记得看新闻说那晚有过这种变化。", False),
            ("听说那晚有过这种变化。", False),
        )
        for utterance, blocked in options:
            with self.subTest(utterance=utterance):
                result = self.execute(
                    ("decompose", decomposition(access=False)),
                    ("propose", {"proposals": [logic()]}),
                    ("package", lambda request: packaged(request, utterance=utterance)),
                    target_k=1, max_expression_repairs=0,
                )
                if blocked:
                    self.assertEqual(result.status, "no_valid_candidate")
                    self.assertEqual(result.diagnostics["dead_reason_counts"], {"ERR_STANCE_VIOLATION": 1})
                else:
                    self.assertEqual(result.status, "ok")
                    self.assertEqual(result.cards[0].utterance, utterance)

    def test_packaging_contract_requires_semantic_flags_in_all_variants(self):
        schema = packaging_schema({"P1": TYPE1, "P2": TYPE2}, instance_access=True)
        for variant in schema["properties"]["utterances"]["items"]["anyOf"]:
            properties = list(variant["properties"])
            self.assertEqual(properties, [
                "candidate_id", "pragmatic_quadrant", "utterance", "replaceable_span",
                "expected_true_refutation", "expected_liar_behavior", "b_premise_attitude",
                "true_claimant_stance", "claim_compatibility", "has_derivative_followup",
                "is_direct_interrogation_or_binary_choice",
            ])
            first_boolean = next(name for name in properties if variant["properties"][name].get("type") == "boolean")
            for name, choices in (
                ("b_premise_attitude", [
                    "presupposes_as_fact", "negates_or_questions_premise", "contrasts_with_true_baseline",
                ]),
                ("true_claimant_stance", ["corrects_or_denies_b", "agrees_with_b"]),
                ("claim_compatibility", ["preserves_stated_claim", "contradicts_stated_claim"]),
            ):
                self.assertIn(name, variant["required"])
                self.assertEqual(variant["properties"][name]["enum"], choices)
                self.assertLess(properties.index("expected_liar_behavior"), properties.index(name))
                self.assertLess(properties.index(name), properties.index(first_boolean))
            for explanation in ("expected_true_refutation", "expected_liar_behavior"):
                self.assertLess(properties.index(explanation), properties.index(first_boolean))
            for name in ("has_derivative_followup", "is_direct_interrogation_or_binary_choice"):
                self.assertIn(name, variant["required"])
                self.assertEqual(variant["properties"][name]["type"], "boolean")

    def test_wire_schema_protects_anchor_presence_and_audit_coverage(self):
        decompose = decomposition_schema()
        variants = decompose["anyOf"][:-1]
        self.assertEqual(len(variants), 14)
        for variant in variants:
            properties = variant["properties"]
            fields = list(properties)
            self.assertIn("claim_aspect", variant["required"])
            self.assertEqual(fields.index("claim_aspect"), fields.index("b_access_reason") + 1)
            self.assertEqual(fields.index("unresolved_gaps"), fields.index("claim_aspect") + 1)
            self.assertEqual(properties["latent_scenarios"]["items"]["maxLength"], 200)
            if properties["holistic_slots"]["$ref"].endswith("/NonemptyHolisticSlots"):
                self.assertNotIn("minItems", properties["script_scenes"])
            else:
                self.assertEqual(properties["script_scenes"]["minItems"], 1)
                self.assertTrue(properties["script_scenes"]["items"]["$ref"].endswith("/NonemptyScriptScene"))
        for count in (1, 2, 3):
            propose = logic_proposal_schema((TYPE2, TYPE3), count, limit=10)
            routed = propose["$defs"]["RoutedCandidate"]
            properties = routed["properties"]
            self.assertEqual(properties["mechanism"]["enum"], [TYPE2, TYPE3])
            for name, value_type in (
                ("b_dialogue_provenance_note", "string"),
                ("b_has_natural_dialogue_source", "boolean"),
            ):
                self.assertIn(name, routed["required"])
                self.assertEqual(properties[name]["type"], value_type)
            names = list(properties)
            for explanation, verdict in (
                ("outsider_plausibility_note", "outsider_can_falsify_from_commonsense"),
                ("simulated_liar_response", "b_can_adjudicate_denial_or_acceptance"),
                ("verifier_grounding_note", "b_can_adjudicate_denial_or_acceptance"),
                ("b_dialogue_provenance_note", "b_source_framing"),
                ("b_source_framing", "b_has_natural_dialogue_source"),
            ):
                self.assertLess(names.index(explanation), names.index(verdict))
            audits = properties["scenario_audits"]
            self.assertEqual((audits["minItems"], audits["maxItems"]), (count, count))
            for index, item in enumerate(audits["prefixItems"]):
                observable, blind = [variant["properties"] for variant in item["anyOf"]]
                self.assertEqual(observable["scenario_index"]["enum"], [index])
                self.assertEqual(blind["scenario_index"]["enum"], [index])
                self.assertEqual(blind["observability"]["enum"], ["blind"])
                self.assertEqual(blind["refutation_path"]["enum"], ["none"])
                self.assertEqual(observable["refutation_path"]["enum"], ["premise_denial", "value_correction"])

    def test_package_prompts_are_physically_routed(self):
        for repair in (False, True):
            no_access = package_prompt(instance_access=False, claim_aspect="completed_past", repair=repair)
            for banned in ("我记得", "我印象里", "我怎么记得", "Q1", "Q3"):
                self.assertNotIn(banned, no_access)
            self.assertIn("我朋友之前办同类事项时", no_access)
            present = package_prompt(instance_access=True, claim_aspect="ongoing_present", repair=repair)
            self.assertNotIn("我印象里咱们", present)
            self.assertNotIn("我朋友之前办同类事项时", present)
            self.assertIn("我看现在页面显示", present)
            past = package_prompt(instance_access=True, claim_aspect="completed_past", repair=repair)
            self.assertIn("我印象里咱们", past)
            self.assertNotIn("我看现在页面显示", past)

    def test_all_candidate_repair_errors_have_guides_and_noop_repairs_fail(self):
        expression_ast = ast.parse(getsource(expression_errors))
        package_ast = ast.parse(dedent(getsource(Run.package)))
        codes = {
            node.args[0].value for node in ast.walk(expression_ast)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "errors"
            and node.func.attr == "append" and isinstance(node.args[0], ast.Constant)
        }
        for node in ast.walk(package_ast):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.List) and any(
                isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == "errors"
                for target in node.targets
            ):
                codes.update(item.value for item in node.value.elts if isinstance(item, ast.Constant))
        self.assertEqual(codes, set(REPAIR_GUIDES))
        self.assertEqual(len(codes), 12)

        previous = "我记得你当时现场很吵。"

        def repair(request):
            candidate, = request["payload"]["candidates"]
            self.assertEqual(candidate["errors"], ["ERR_STANCE_VIOLATION"])
            self.assertEqual(candidate["repair_instructions"], [REPAIR_GUIDES["ERR_STANCE_VIOLATION"]])
            self.assertIn("我朋友之前", candidate["repair_instructions"][0])
            return packaged(request, utterance=previous.rstrip("。") + "！")

        result = self.execute(
            ("decompose", decomposition()), ("propose", {"proposals": [logic()]}),
            ("package", lambda request: packaged(request, utterance=previous)),
            ("repair", repair), target_k=1,
        )
        self.assertEqual(result.status, "no_valid_candidate")
        self.assertEqual(result.diagnostics["dead_reason_counts"], {"ERR_STANCE_VIOLATION": 2})

        def repair_after_changed_label(request):
            candidate, = request["payload"]["candidates"]
            self.assertEqual(candidate["errors"], ["ERR_CONTRADICTS_CLAIM"])
            return packaged(request, utterance="听说当时流程不一样！")

        unchanged = self.execute(
            ("decompose", decomposition()), ("propose", {"proposals": [logic()]}),
            ("package", lambda request: packaged(
                request, utterance="听说当时流程不一样。", claim_compatibility="contradicts_stated_claim",
            )),
            ("repair", repair_after_changed_label), target_k=1,
        )
        self.assertEqual(unchanged.status, "no_valid_candidate")
        self.assertEqual(unchanged.diagnostics["dead_reason_counts"], {"ERR_CONTRADICTS_CLAIM": 2})

    def test_anchor_cleanup_uses_scenarios_and_claim_context(self):
        draft = Stage1ADraft.model_validate(decomposition(
            gaps=("time_span", "sensory_state"),
            scenarios=("在临时广场、共享场所和北门相遇，时间在周一。", "在共享场所相遇。"),
            holistic_slots={
                "space": ["临时广场", "共享场所", "北门"], "time": ["周一"],
                "protagonist": ["平台客服 A", "用户 B", "B 的同桌"], "causality": [],
            },
            script_scenes=[],
        ))
        self.assertEqual(len(align_scenarios(draft)), 2)
        self.assertEqual(
            [anchor.detail for anchor in flatten_anchors(draft, "我在北门见过对方。")],
            ["共享场所", "北门", "B 的同桌"],
        )
        self.assertEqual(
            [anchor.detail for anchor in flatten_anchors(draft, "我见过对方。", "在北门进行。")],
            ["共享场所", "北门", "B 的同桌"],
        )
        draft.holistic_slots.space = ["临时广场"]
        draft.holistic_slots.protagonist = []
        self.assertEqual([anchor.detail for anchor in flatten_anchors(draft)], ["临时广场"])
        self.assertIn("participation_boundary", locked_claim_gaps("我之前自己买过东西。"))

    def test_short_claim_can_replenish_distinct_type2_at_same_anchor(self):
        first = "整层共享设施突然停止服务。"
        second = "连续巨响使当场的人无法交谈。"

        def replenish(request):
            self.assertEqual(request["payload"]["anchors"][0]["allowed_mechanisms"], [TYPE2, TYPE3])
            self.assertEqual(request["payload"]["feedback"]["accepted_false_premises"], [first])
            return {"proposals": [logic(false_premise=first), logic(false_premise=second)]}

        result = self.execute(
            ("decompose", decomposition(
                holistic_slots={"space": ["活动地"], "time": [], "protagonist": [], "causality": []},
                script_scenes=[],
            )),
            ("propose", {"proposals": [logic(false_premise=first)]}),
            ("replenish", replenish), ("package", packaged), target_k=2,
        )
        self.assertEqual({card.false_premise for card in result.cards}, {first, second})
        self.assertEqual({card.anchor_id for card in result.cards}, {"A1"})
        self.assertEqual(result.diagnostics["dead_reason_counts"], {"ERR_DUPLICATE_PREMISE": 1})

    def test_framing_is_restricted_by_access_and_aspect_in_wire_and_runtime(self):
        external = ["public_hearsay", "similar_experience"]
        for access, aspect, mechanisms, expected in (
            (False, "completed_past", (TYPE1, TYPE2), external),
            (True, "completed_past", (TYPE2, TYPE3), external),
            (True, "ongoing_present", (TYPE1, TYPE2, TYPE3), ["direct_state", *external]),
            (True, "completed_past", (TYPE1, TYPE2, TYPE3), ["shared_memory", "direct_state", *external]),
        ):
            schema = logic_proposal_schema(mechanisms, 1, 5, instance_access=access, claim_aspect=aspect)
            routed = schema["$defs"]["RoutedCandidate"]
            self.assertIn("b_source_framing", routed["required"])
            self.assertEqual(routed["properties"]["b_source_framing"]["enum"], expected)

        blocked = self.execute(
            ("decompose", decomposition(access=True, claim_aspect="ongoing_present")),
            ("propose", {"proposals": [
                logic(b_source_framing="shared_memory"),
                logic(assumed_baseline=" Ａ１出现异常。", false_premise="a1出现异常"),
            ]}),
            target_k=1, max_logic_replenish_rounds=0,
        )
        self.assertEqual(blocked.status, "no_valid_candidate")
        self.assertEqual(blocked.diagnostics["dead_reason_counts"], {
            "ERR_IMPLAUSIBLE_PROVENANCE": 1, "ERR_BASELINE_EQUALS_PREMISE": 1,
        })

    def test_dedup_prefers_quality_and_repair_receives_previous_text(self):
        quality_text = "听说当时有 Ａ 类登记。"
        weaker_text = "听说当时有 a 类登记！"

        def duplicates(request):
            better, weaker = request["payload"]["candidates"]
            return {"utterances": [expression(weaker, weaker_text), expression(better, quality_text)]}

        def repair(request):
            pending, = request["payload"]["candidates"]
            self.assertEqual(pending["anchor"]["anchor_id"], "A2")
            self.assertEqual(pending["previous_utterance"], weaker_text)
            self.assertEqual(pending["previous_pragmatic_quadrant"], "Q2_hedged_standalone")
            self.assertIsNone(pending["previous_replaceable_span"])
            self.assertEqual(pending["errors"], ["ERR_DUPLICATE_UTTERANCE"])
            return packaged(request, utterance="听说办理的人临时多登记了一次。")

        steps = (
            ("decompose", decomposition()),
            ("propose", {"proposals": [logic("A2", precision_required="verbatim_exact"), logic()]}),
            ("package", duplicates),
        )
        result = self.execute(*steps, ("repair", repair), target_k=2)
        self.assertEqual([card.utterance for card in result.cards], [quality_text, "听说办理的人临时多登记了一次。"])
        self.assertEqual(result.llm_calls_used, 4)
        self.assertEqual(result.diagnostics["dead_reason_counts"]["ERR_DUPLICATE_UTTERANCE"], 1)
        self.assertEqual(len({normalized(card.utterance) for card in result.cards}), len(result.cards))

        repeated = self.execute(
            *steps, ("repair", lambda request: packaged(request, utterance=weaker_text)), target_k=2,
        )
        self.assertEqual(repeated.status, "ok")
        self.assertEqual([card.utterance for card in repeated.cards], [quality_text])
        self.assertEqual(repeated.diagnostics["dead_reason_counts"]["ERR_DUPLICATE_UTTERANCE"], 2)

    def test_missing_expression_has_empty_previous_fields(self):
        def repair(request):
            pending, = request["payload"]["candidates"]
            for field in ("previous_utterance", "previous_pragmatic_quadrant", "previous_replaceable_span"):
                self.assertIsNone(pending[field])
            self.assertEqual(pending["errors"], ["ERR_MISSING_EXPRESSION"])
            return packaged(request)

        result = self.execute(
            ("decompose", decomposition()), ("propose", {"proposals": [logic()]}),
            ("package", {"utterances": []}), ("repair", repair), target_k=1,
        )
        self.assertEqual(result.status, "ok")

    def test_execution_failures_differ_from_valid_empty_generation(self):
        for response, expected in (
            (LLMError("Authorization: Bearer hidden-credential"), "ERR_LLM_CALL"),
            (TimeoutError("upstream timed out"), "ERR_LLM_CALL"),
            ("{not-json", "ERR_INVALID_RESPONSE"),
            ('{"numeric":NaN}', "ERR_INVALID_RESPONSE"),
            ({"scope_check": "in_scope"}, "ERR_INVALID_DRAFT"),
        ):
            with self.subTest(expected=expected):
                result = self.execute(("decompose", response), max_total_llm_calls=3)
                self.assertEqual(result.status, "generation_error")
                self.assertEqual(result.llm_calls_used, 1)
                self.assertEqual(result.failed_stage, "decompose")
                self.assertEqual(result.diagnostics["execution_errors"][0]["code"], expected)
                self.assertNotIn("hidden-credential", result.model_dump_json())
        empty = self.execute(
            ("decompose", decomposition()), ("propose", {"proposals": []}), max_logic_replenish_rounds=0,
        )
        self.assertEqual(empty.status, "no_valid_candidate")
        self.assertIsNone(empty.failed_stage)
        self.assertEqual(empty.diagnostics["execution_errors"], [])

    def test_decompose_retries_once_and_recovered_error_does_not_set_status(self):
        broken = decomposition(claim_aspect="ongoing_present", scenarios=("script_scenes",))
        corrected = decomposition(claim_aspect="ongoing_present", scenarios=("双方正在确认下一步操作。",))

        def retry(request):
            self.assertEqual(request["temperature"], 0.0)
            branches = [
                row["properties"] for row in request["schema"]["anyOf"]
                if row["properties"]["claim_aspect"]["enum"] == ["ongoing_present"]
            ]
            self.assertTrue(branches)
            for branch in branches:
                self.assertNotIn("time_span", branch["unresolved_gaps"]["items"]["enum"])
            return corrected

        for proposals, expected in (([logic()], "ok"), ([], "no_valid_candidate")):
            with self.subTest(expected=expected):
                steps = [
                    ("decompose", broken), ("decompose", retry), ("propose", {"proposals": proposals}),
                ]
                if proposals:
                    steps.append(("package", packaged))
                result = self.execute(
                    *steps, claim="我来帮你更新设置。", target_k=1, max_total_llm_calls=4, max_logic_replenish_rounds=0,
                )
                self.assertEqual(result.status, expected)
                self.assertIsNone(result.failed_stage)
                first, second = result.trace["decomposition_attempts"]
                self.assertFalse(first["accepted"])
                self.assertTrue(second["accepted"])
                self.assertEqual(first["temperature"], 0.2)
                self.assertEqual(second["temperature"], 0.0)
                self.assertEqual(first["raw_draft"], broken)
                self.assertEqual(first["rejections"][0]["code"], "ERR_MALFORMED_SCENARIO")
                self.assertEqual(result.trace["stage1_draft"], corrected)
                self.assertEqual(result.latent_scenarios, corrected["latent_scenarios"])
                self.assertEqual(result.diagnostics["execution_errors"], [
                    {"stage": "decompose", "code": "ERR_MALFORMED_SCENARIO", "unresolved_gaps": [],
                     "scenario_count": 1, "recovered": True},
                ])

    def test_decompose_gives_up_after_one_retry(self):
        broken = decomposition(scenarios=("script_scenes",))
        result = self.execute(("decompose", broken), ("decompose", broken))
        self.assertEqual(result.status, "generation_error")
        self.assertEqual(result.failed_stage, "decompose")
        self.assertEqual([call["temperature"] for call in result.diagnostics["calls"]], [0.2, 0.0])
        self.assertEqual(result.diagnostics["dead_reason_counts"], {"ERR_MALFORMED_SCENARIO": 2})
        self.assertFalse(any(error.get("recovered") for error in result.diagnostics["execution_errors"]))

    def test_malformed_scenarios_and_audits_are_execution_errors(self):
        for payload, code in (
            (decomposition(gaps=("time_span", "time_span"), scenarios=("甲", "乙", "丙")), "ERR_DUPLICATE_GAP"),
            (decomposition(claim_aspect="ongoing_present", gaps=("time_span",), scenarios=("甲", "乙")), "ERR_LOCKED_GAP"),
            (decomposition(gaps=("time_span",)), "ERR_SCENARIO_COUNT"),
            (decomposition(scenarios=("甲", "乙")), "ERR_SCENARIO_COUNT"),
            (decomposition(gaps=("time_span",), scenarios=("白天。", "白天!")), "ERR_DUPLICATE_SCENARIO"),
            (decomposition(scenarios=("。",)), "ERR_EMPTY_SCENARIO"),
            (decomposition(scenarios=("   ",)), "ERR_INVALID_DRAFT"),
            (decomposition(scenarios=("script_scenes",)), "ERR_MALFORMED_SCENARIO"),
            (decomposition(scenarios=("场景参照 holistic_slots 的结构。",)), "ERR_MALFORMED_SCENARIO"),
            (decomposition(scenarios=("repeated_payload_" * 3,)), "ERR_MALFORMED_SCENARIO"),
            (decomposition(scenarios=("活动" * 101,)), "ERR_INVALID_DRAFT"),
        ):
            with self.subTest(code=code):
                result = self.execute(("decompose", payload), max_total_llm_calls=3)
                self.assertEqual(result.status, "generation_error")
                self.assertIn(code, result.diagnostics["dead_reason_counts"])
        audits = logic(statuses=("strong", "blind"))["scenario_audits"]
        for bad_audits in (audits[:1], [audits[0], audits[0]], [audits[0], {**audits[1], "refutation_path": "value_correction"}]):
            result = self.execute(
                ("decompose", decomposition(gaps=("sensory_state",), scenarios=("甲", "乙"))),
                ("propose", {"proposals": [logic(scenario_audits=bad_audits,
                                               outsider_can_falsify_from_commonsense=True)]}),
                max_logic_replenish_rounds=0,
            )
            self.assertEqual(result.status, "generation_error")
            self.assertEqual(result.failed_stage, "propose")
            self.assertIn("ERR_AUDIT_INCONSISTENT", result.diagnostics["dead_reason_counts"])

    def test_usage_and_trace_describe_success_failure_and_feedback(self):
        reported = UsageDetails(input_tokens=10, output_tokens=6, reasoning_tokens=2, model="fixture-v2")
        steps = (
            ("decompose", LLMResponse(json.dumps(decomposition()), 16, reported)),
            ("propose", {"proposals": [logic(), logic("A2", outsider_can_falsify_from_commonsense=True)]}),
            ("replenish", {"proposals": [logic("A3")]}),
            ("package", LLMError("unavailable", usage=UsageDetails(input_tokens=3))),
            ("repair", packaged),
        )
        result = self.execute(*steps, target_k=2)
        self.assertEqual(result.status, "ok")
        self.assertIsNone(result.failed_stage)
        self.assertEqual(result.llm_calls_used, 5)
        self.assertIsNone(result.total_tokens_used)
        self.assertEqual(result.known_total_tokens, 37)
        self.assertFalse(result.usage_complete)
        self.assertEqual(result.missing_usage_calls, 1)
        trace = result.trace
        self.assertTrue(trace["run_config"]["save_full_trace"])
        self.assertTrue(trace["stage1_draft"])
        self.assertEqual(trace["latent_scenarios"], ["亲历事件"])
        self.assertEqual(len(trace["flattened_anchors"]), 5)
        first = trace["proposal_rounds"][0]
        self.assertEqual(len(first["raw_proposals"]), 2)
        self.assertEqual(len(first["accepted_proposals"]), 1)
        self.assertEqual(first["rejected_proposals"][0]["code"], "ERR_OUTSIDER_TRANSPARENT")
        self.assertTrue(first["feedback_packet"])
        self.assertEqual(trace["valid_ranked_logics"][0]["rank_key"], [1, -1, -1, 1])
        self.assertEqual(trace["valid_ranked_logics"][0]["n_blind"], 0)
        self.assertTrue(trace["packaging_results"]["rejected_utterances"])
        self.assertEqual(len(trace["repair_results"]["accepted_utterances"]), 2)
        self.assertEqual(trace["final_selected_candidate_ids"], trace["preselected_candidate_ids"])
        self.assertEqual(trace["call_usage"][0]["reasoning_tokens"], 2)
        self.assertEqual(trace["call_usage"][0]["model"], "fixture-v2")
        self.assertEqual(trace["call_usage"][3]["input_tokens"], 3)
        self.assertIsNone(trace["call_usage"][3]["total_tokens"])
        self.assertTrue(all(row["latency_seconds"] >= 0 for row in trace["call_usage"]))
        self.assertGreaterEqual(result.generation_latency_seconds, 0)

        without_trace = self.execute(*steps, target_k=2, save_full_trace=False)
        self.assertIsNone(without_trace.trace)
        self.assertEqual(without_trace.known_total_tokens, 37)
        self.assertEqual(without_trace.diagnostics["execution_errors"][0]["stage"], "package")

    def test_zero_usage_is_reported_and_custom_budget_preserves_packaging(self):
        result = self.execute(
            ("decompose", LLMResponse(json.dumps(decomposition()), 0)),
            ("propose", {"proposals": [logic()]}),
            ("replenish", {"proposals": []}),
            ("package", packaged),
            max_total_llm_calls=4, max_logic_replenish_rounds=2,
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.llm_calls_used, 4)
        self.assertTrue(result.usage_complete)
        self.assertEqual(result.total_tokens_used, 21)
        self.assertEqual(result.missing_usage_calls, 0)

    def test_cli_generation_error_is_nonzero_with_json(self):
        output = io.StringIO()
        client = ScriptedClient(("decompose", "{broken"), ("decompose", "{still broken"))
        with patch("cfqg.epistemic_gen.cli.ChatCompletionsClient", return_value=client), redirect_stdout(output):
            code = main(["我办过这项手续。"])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(output.getvalue())["failed_stage"], "decompose")
