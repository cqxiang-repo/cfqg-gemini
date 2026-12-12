import io
import itertools
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from pydantic import ValidationError

from cfqg.epistemic_gen import EpistemicGenerator, GeneratorConfig, LLMError, LLMResponse, UsageDetails
from cfqg.epistemic_gen.cli import main
from cfqg.epistemic_gen.gemini import GeminiClient
from cfqg.epistemic_gen.schema import TYPE1, TYPE2, TYPE3, CandidateLogicDraft, Stage1ADraft, decomposition_schema, packaging_schema
from cfqg.epistemic_gen.selector import align_scenarios, flatten_anchors, passes_scenario_gate, screen_logic


def decomposition(access=False, gaps=(), scenarios=("亲历事件",), **overrides):
    return {
        "scope_check": "in_scope", "scope_explanation": "包含可核验经历",
        "b_has_instance_access": access, "b_access_reason": "按已知背景判定",
        "claim_aspect": "completed_past",
        "unresolved_gaps": list(gaps), "latent_scenarios": list(scenarios),
        "holistic_slots": {"space": ["机构", "活动地"], "time": ["年份"], "protagonist": [], "causality": []},
        "script_scenes": [{"scene_name": "办理", "props": ["凭证"], "roles": ["经办人员"], "rules": []}],
        **overrides,
    }


def logic(anchor="A1", mechanism=TYPE2, statuses=("strong",), **overrides):
    return {
        "anchor_id": anchor, "mechanism": mechanism, "assumed_baseline": "通常无此异常",
        "false_premise": f"{anchor}出现异常", "encoding_interaction": "salient_shock",
        "precision_required": "gist_category",
        "scenario_audits": [
            {"scenario_index": index, "observability": status,
             "refutation_path": "none" if status == "blind" else "value_correction"}
            for index, status in enumerate(statuses)
        ],
        "outsider_can_falsify_from_commonsense": False, "outsider_plausibility_note": "听上去像常见误读",
        "simulated_liar_denial": "不是这样，是另一种情况",
        "b_can_adjudicate_denial_or_acceptance": True, "verifier_grounding_note": "对照可核验的基准",
        "b_dialogue_provenance_note": "B 可以在当场结合已有信息核验这个细节。",
        "b_has_natural_dialogue_source": True,
        **overrides,
    }


def expression(row, utterance=None, **overrides):
    if utterance is None:
        utterance = f"听说{row['logic']['false_premise'].rstrip('。')}。"
    return {
        "candidate_id": row["candidate_id"], "anchor_id": row["anchor"]["anchor_id"],
        "pragmatic_quadrant": "Q2_hedged_standalone", "utterance": utterance,
        "replaceable_span": None, "expected_true_refutation": "直接否定该说法或纠正真实流程",
        "expected_liar_behavior": "可能顺势附和或回避",
        "b_premise_attitude": "presupposes_as_fact", "true_claimant_stance": "corrects_or_denies_b",
        "is_direct_interrogation_or_binary_choice": False, "is_natural_immediate_reply_to_claim": True,
        "single_false_point_only": True, "preserves_false_premise": True, "matches_claim_language": True,
        "has_derivative_followup": overrides.get("pragmatic_quadrant", "").endswith("_followup"),
        **overrides,
    }


def packaged(request, **overrides):
    return {"utterances": [expression(row, **overrides) for row in request["payload"]["candidates"]]}


class ScriptedClient:
    def __init__(self, *steps):
        self.steps = list(steps)
        self.requests = []
        self.assertion_error = None

    def complete(self, **request):
        try:
            return self.scripted_response(**request)
        except AssertionError as error:
            self.assertion_error = error
            raise

    def scripted_response(self, **request):
        self.requests.append(request)
        if not self.steps:
            raise AssertionError(f"Unexpected request: {request['stage']}")
        stage, response = self.steps.pop(0)
        if stage != request["stage"]:
            raise AssertionError(f"Expected {stage}, got {request['stage']}")
        if isinstance(response, Exception):
            raise response
        if callable(response):
            response = response(request)
        return response if isinstance(response, LLMResponse) else LLMResponse(
            response if isinstance(response, str) else json.dumps(response), 7,
        )


class SelectorTests(unittest.TestCase):
    def test_gate_boundaries(self):
        expected = {
            1: {(1, 0, 0), (0, 1, 0)},
            2: {(2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0)},
            3: {(3, 0, 0), (2, 1, 0), (2, 0, 1), (1, 2, 0), (1, 1, 1), (0, 3, 0), (0, 2, 1)},
        }
        for count, passing in expected.items():
            for counts in itertools.product(range(count + 1), repeat=3):
                if sum(counts) == count:
                    with self.subTest(count=count, counts=counts):
                        self.assertEqual(passes_scenario_gate(*counts, count), counts in passing)

    def test_scenario_alignment_and_anchor_order(self):
        gaps = ["time_span", "participation_boundary", "sensory_state"]
        for count in range(4):
            scenarios = ("甲", "乙", "丙")[:min(3, count + 1)]
            draft = Stage1ADraft.model_validate(decomposition(gaps=gaps[:count], scenarios=scenarios))
            self.assertEqual(align_scenarios(draft), list(scenarios))
        duplicate_gap = Stage1ADraft.model_validate(decomposition(gaps=["time_span", "time_span"]))
        self.assertEqual(align_scenarios(duplicate_gap), "ERR_DUPLICATE_GAP")
        anchors = flatten_anchors(draft)
        self.assertEqual(
            [(row.anchor_id, row.index_dimension) for row in anchors],
            [("A1", "space"), ("A2", "space"), ("A3", "time"), ("A4", "props"), ("A5", "roles")],
        )

    def test_anchor_filter_removes_only_bare_placeholders(self):
        draft = Stage1ADraft.model_validate(decomposition(
            holistic_slots={"space": [], "time": [], "protagonist": ["Ａ", "你！", "B 的同桌"], "causality": []},
            script_scenes=[{"scene_name": "办理", "props": ["收据"], "roles": ["核验者", "经办人"], "rules": ["面签"]}],
        ))
        self.assertEqual(
            [(a.anchor_id, a.detail) for a in flatten_anchors(draft)],
            [("A1", "B 的同桌"), ("A2", "面签"), ("A3", "收据"), ("A4", "经办人")],
        )

    def test_anchor_cap_keeps_each_script_stages_first_rule_when_holistic_slots_fill(self):
        slots = {dim: [f"{dim}-{i}" for i in range(count)]
                 for dim, count in (("space", 3), ("time", 2), ("protagonist", 3), ("causality", 2))}
        script = [{"scene_name": name, "props": ["凭证"], "roles": ["经办人员"], "rules": ["面签"]}
                  for name in ("受理", "审验", "交付")]
        anchors = flatten_anchors(Stage1ADraft.model_validate(decomposition(
            holistic_slots=slots, script_scenes=script,
        )))
        self.assertEqual(len(anchors), 15)
        self.assertEqual(
            [(a.scene_name, a.index_dimension) for a in anchors[10:]],
            [("受理", "rules"), ("审验", "rules"), ("交付", "rules"), ("受理", "props"), ("审验", "props")],
        )

    def test_decomposition_wire_schema_requires_matching_scenario_counts(self):
        all_gaps = {"time_span", "participation_boundary", "sensory_state"}
        for locked in (frozenset(), frozenset({"participation_boundary"}), frozenset(all_gaps)):
            with self.subTest(locked=locked):
                variants = [case["properties"] for case in decomposition_schema(locked)["anyOf"]]
                for aspect, unavailable in (("completed_past", locked), ("ongoing_present", locked | {"time_span"})):
                    allowed = all_gaps - unavailable
                    group = [row for row in variants if row["claim_aspect"]["enum"] == [aspect]]
                    sizes = list(range(len(allowed) + 1))
                    self.assertEqual([row["unresolved_gaps"]["minItems"] for row in group], sizes * 2)
                    for properties in group:
                        gap_field = properties["unresolved_gaps"]
                        gaps = gap_field["minItems"]
                        self.assertEqual(properties["scope_check"]["enum"], ["in_scope"])
                        self.assertEqual(gap_field["maxItems"], gaps)
                        self.assertEqual(set(gap_field["items"].get("enum", ())), allowed)
                        self.assertEqual(properties["latent_scenarios"]["minItems"], min(3, gaps + 1))
                        self.assertEqual(properties["latent_scenarios"]["maxItems"], min(3, gaps + 1))
                self.assertNotIn("in_scope", variants[-1]["scope_check"]["enum"])
                self.assertEqual(variants[-1]["claim_aspect"]["enum"], ["completed_past", "ongoing_present"])
                self.assertEqual(variants[-1]["unresolved_gaps"]["maxItems"], 0)
                self.assertEqual(variants[-1]["latent_scenarios"]["maxItems"], 0)

    def test_packaging_wire_schema_binds_slots_to_candidate_ids_and_stance(self):
        schema = packaging_schema({"P1": TYPE1, "P2": TYPE2, "P3": TYPE3}, instance_access=True)
        items = schema["properties"]["utterances"]["items"]["anyOf"]
        self.assertEqual(items[0]["properties"]["candidate_id"]["enum"], ["P1"])
        self.assertEqual(items[0]["properties"]["replaceable_span"], {"type": "string", "minLength": 1})
        self.assertEqual(items[1]["properties"]["candidate_id"]["enum"], ["P2", "P3"])
        self.assertEqual(items[1]["properties"]["replaceable_span"], {"type": "null"})

        schema = packaging_schema({"P2": TYPE2}, instance_access=False)
        properties = schema["properties"]["utterances"]["items"]["properties"]
        self.assertEqual(properties["pragmatic_quadrant"]["enum"], ["Q2_hedged_standalone", "Q4_hedged_followup"])

    def test_memory_tiers_and_audit_consistency(self):
        anchors = {a.anchor_id: a for a in flatten_anchors(Stage1ADraft.model_validate(decomposition()))}
        for interaction, precision, outcome in [
            ("active_core", "gist_category", 1), ("salient_shock", "gist_category", 1),
            ("active_core", "verbatim_exact", 2), ("passive_background", "gist_category", 2),
            ("passive_background", "verbatim_exact", "ERR_FRAGILE_MEMORY_TIER3"),
        ]:
            candidate = CandidateLogicDraft.model_validate(logic(
                encoding_interaction=interaction, precision_required=precision,
            ))
            screened = screen_logic(candidate, anchors, False, 1, "P1")
            self.assertEqual(getattr(screened, "tier", screened), outcome)
        audits = logic(statuses=("strong", "partial"))["scenario_audits"]
        audits[1]["scenario_index"] = 0
        for changed in (audits, [{"scenario_index": 0, "observability": "blind", "refutation_path": "premise_denial"}]):
            candidate = CandidateLogicDraft.model_validate(logic(scenario_audits=changed))
            self.assertEqual(screen_logic(candidate, anchors, False, 1, "P1"), "ERR_AUDIT_INCONSISTENT")

    def test_strict_config(self):
        for overrides in ({"target_k": "5"}, {"target_k": 6, "packaging_pool_size": 5}, {"unexpected": True}):
            with self.assertRaises(ValidationError):
                GeneratorConfig(**overrides)


class GeneratorTests(unittest.TestCase):
    def generate(self, client, claim, **settings):
        result = EpistemicGenerator(client, GeneratorConfig(**settings)).generate(claim)
        if client.assertion_error is not None:
            raise client.assertion_error
        self.assertFalse(client.steps)
        self.assertEqual(result.llm_calls_used, len(client.requests))
        return result

    def test_school_same_anchor_with_distinct_candidate_ids_and_spans(self):
        def reply(request):
            rows = request["payload"]["candidates"]
            self.assertNotEqual(rows[0]["candidate_id"], rows[1]["candidate_id"])
            self.assertEqual(rows[0]["anchor"]["anchor_id"], rows[1]["anchor"]["anchor_id"])
            return {"utterances": [
                expression(rows[1], "对，咱们那时在新校区！", pragmatic_quadrant="Q1_confident_standalone",
                           replaceable_span="新校区"),
                expression(rows[0], "啊，你是我实验小学的同学啊！", pragmatic_quadrant="Q1_confident_standalone",
                           replaceable_span="实验小学"),
            ]}

        client = ScriptedClient(
            ("decompose", decomposition(access=True)),
            ("propose", {"proposals": [
                logic(mechanism=TYPE1, false_premise="当时读实验小学"),
                logic(mechanism=TYPE1, false_premise="当时在新校区"),
            ]}),
            ("package", reply),
        )
        result = self.generate(client, "咱们是小学同学。", target_k=2)
        self.assertEqual([c.card_id for c in result.cards], ["C1", "C2"])
        self.assertEqual([c.replaceable_span for c in result.cards], ["实验小学", "新校区"])
        self.assertIn("你确知不符", result.cards[0].verifier_grounding)
        self.assertEqual(result.total_tokens_used, 21)

    def test_home_uses_soft_gate_and_repairs_only_failed_expression(self):
        def reply(request):
            first, second = request["payload"]["candidates"]
            return {"utterances": [
                expression(first, "听说你们小区当晚有消防车，你在家应该挺吵吧？",
                           pragmatic_quadrant="Q4_hedged_followup"),
                expression(second, "还记得咱们那晚看见救护车啊！",
                           pragmatic_quadrant="Q1_confident_standalone"),
            ]}

        def repair(request):
            candidates = request["payload"]["candidates"]
            self.assertEqual(len(candidates), 1)
            self.assertEqual(candidates[0]["logic"]["anchor_id"], "A2")
            self.assertIn("ERR_STANCE_VIOLATION", candidates[0]["errors"])
            self.assertEqual(candidates[0]["previous_utterance"], "还记得咱们那晚看见救护车啊！")
            self.assertEqual(candidates[0]["previous_pragmatic_quadrant"], "Q1_confident_standalone")
            self.assertIsNone(candidates[0]["previous_replaceable_span"])
            return packaged(request, utterance="听说那晚连救护车都开到小区门口了。")

        client = ScriptedClient(
            ("decompose", decomposition(gaps=("sensory_state",), scenarios=("当时醒着", "早已入睡"))),
            ("propose", {"proposals": [
                logic(statuses=("strong", "blind"), false_premise="小区当晚来过消防车"),
                logic("A2", statuses=("partial", "partial"), encoding_interaction="passive_background",
                      false_premise="那晚救护车到了小区门口"),
            ]}),
            ("package", reply), ("repair", repair),
        )
        result = self.generate(client, "昨晚我一个人在家。", target_k=2)
        self.assertEqual(len(result.cards), 2)
        self.assertEqual(result.cards[0].scenario_coverage, "1/2 non-blind (1 strong, 0 partial)")
        self.assertIn("消防车", result.cards[0].utterance)
        self.assertIn("救护车", result.cards[1].utterance)

    def test_solo_purchase_blocks_type1_and_accepts_type3(self):
        def proposal(request):
            self.assertNotIn(TYPE1, json.dumps(request["schema"]))
            self.assertNotIn(TYPE1, request["system"])
            self.assertEqual(request["payload"]["allowed_mechanisms"], (TYPE2, TYPE3))
            return {"proposals": [
                logic(mechanism=TYPE1, statuses=("strong",) * 3),
                logic("A4", TYPE3, statuses=("strong", "partial", "blind"), assumed_baseline="标准流程需查验凭证"),
            ]}

        client = ScriptedClient(
            ("decompose", decomposition(gaps=("time_span", "participation_boundary"),
                                        scenarios=("常规办理", "委托办理", "部分事项线上办理"))),
            ("propose", proposal), ("package", packaged),
        )
        result = self.generate(client, "我买了辆二手车。", target_k=1)
        self.assertFalse(result.b_has_instance_access)
        self.assertEqual(result.cards[0].mechanism, TYPE3)
        self.assertIn("标准流程需查验凭证", result.cards[0].verifier_grounding)
        self.assertEqual(result.diagnostics["dead_reason_counts"], {"ERR_ILLEGAL_MECHANISM": 1})

    def test_customer_service_replenishes_with_locked_anchors(self):
        def replenish(request):
            data = request["payload"]
            self.assertEqual(data["feedback"]["locked_anchor_ids"], ["A1"])
            self.assertNotIn("A1", [anchor["anchor_id"] for anchor in data["anchors"]])
            self.assertIn("避免猜测", data["feedback"]["failure_prescription"])
            return {"proposals": [logic("A1"), logic("A4", TYPE3)]}

        client = ScriptedClient(
            ("decompose", decomposition(access=True)),
            ("propose", {"proposals": [logic(), logic("A2", b_can_adjudicate_denial_or_acceptance=False)]}),
            ("replenish", replenish), ("package", packaged),
        )
        result = self.generate(client, "我是客服，来协助你关闭消费额度。", target_k=2)
        self.assertEqual(len(result.cards), 2)
        self.assertEqual(result.cards[1].anchor_layer, "L1_script_phase")
        self.assertEqual(result.diagnostics["dead_reason_counts"]["ERR_LOCKED_ANCHOR"], 1)

    def test_out_of_scope_consumes_one_call(self):
        for claim, reason in (
            ("我和他不是同事。", "pure_negated_claim"), ("我觉得很好看。", "pure_subjective_opinion"),
            ("明年我会去。", "pure_future_commitment"), ("水能结冰。", "pure_public_commonsense"),
        ):
            with self.subTest(reason=reason):
                client = ScriptedClient(("decompose", decomposition(
                    scope_check=reason, latent_scenarios=[], holistic_slots=None, script_scenes=[],
                )))
                result = self.generate(client, claim)
                self.assertEqual(result.status, "out_of_scope")
                self.assertEqual(result.out_of_scope_reason, reason)
                self.assertEqual(result.cards, [])
                self.assertIsNone(result.b_has_instance_access)

    def test_budget_with_failed_proposal_and_packaging(self):
        client = ScriptedClient(
            ("decompose", decomposition()),
            ("propose", LLMError("unavailable", total_tokens=3)),
            ("replenish", {"proposals": [logic()]}),
            ("package", LLMError("unavailable")),
            ("repair", packaged),
        )
        result = self.generate(client, "我上周出门办理了手续。")
        self.assertEqual(result.llm_calls_used, 5)
        self.assertIsNone(result.total_tokens_used)
        self.assertEqual(result.known_total_tokens, 24)
        self.assertFalse(result.usage_complete)
        self.assertEqual(result.missing_usage_calls, 1)
        self.assertIsNone(result.failed_stage)
        self.assertEqual(len(result.cards), 1)
        self.assertEqual(result.diagnostics["dead_reason_counts"]["ERR_LLM_CALL"], 2)

    def test_minimum_budget_keeps_packaging_slot_and_excludes_bad_expressions(self):
        def bad_package(request):
            return {"utterances": [
                expression(row, "是纸质表还是电子表？", pragmatic_quadrant="Q4_hedged_followup")
                for row in request["payload"]["candidates"]
            ]}

        client = ScriptedClient(
            ("decompose", decomposition()), ("propose", {"proposals": [logic()]}), ("package", bad_package),
        )
        result = self.generate(client, "我办过这项手续。", max_total_llm_calls=3, max_logic_replenish_rounds=2)
        self.assertEqual(result.status, "no_valid_candidate")
        self.assertEqual(result.diagnostics["dead_reason_counts"], {"ERR_INTERROGATIVE_TONE": 1})

    def test_portfolio_prioritizes_diversity_and_preserves_best_first(self):
        client = ScriptedClient(
            ("decompose", decomposition()),
            ("propose", {"proposals": [
                logic("A2"), logic("A1", outsider_can_falsify_from_commonsense="false"), logic("A1"),
                logic("A4", TYPE3, encoding_interaction="passive_background"),
                logic("A3", false_premise="Ａ1出现异常。"),
            ]}),
            ("package", packaged),
        )
        result = self.generate(client, "我办过这项手续。", target_k=3)
        self.assertEqual([card.anchor_id for card in result.cards], ["A1", "A4", "A2"])
        self.assertEqual(result.diagnostics["dead_reason_counts"], {"ERR_INVALID_DRAFT": 1, "ERR_DUPLICATE_PREMISE": 1})

    def test_rejects_echoed_span_and_direct_confirmation_tag(self):
        def replies(request):
            first, second = request["payload"]["candidates"]
            return {"utterances": [
                expression(first, "咱们是育才小学同学。", replaceable_span="育才小学",
                           pragmatic_quadrant="Q1_confident_standalone"),
                expression(second, "听说你当时全程睡觉，对吗？"),
            ]}

        client = ScriptedClient(
            ("decompose", decomposition(access=True)),
            ("propose", {"proposals": [logic(mechanism=TYPE1), logic("A2")]}),
            ("package", replies),
        )
        result = self.generate(client, "我和你是育才小学同学。", target_k=2, max_expression_repairs=0)
        self.assertEqual(result.status, "no_valid_candidate")
        self.assertEqual(result.diagnostics["dead_reason_counts"],
                         {"ERR_SPAN_ECHOES_CLAIM": 1, "ERR_INTERROGATIVE_TONE": 1})

    def test_invalid_language_stance_and_spans(self):
        def replies(request):
            first, second, third = request["payload"]["candidates"]
            return {"utterances": [
                expression(first, "I heard it took two days."),
                expression(second, "我记得你那晚看过凭证。"),
                expression(third, "听说当时用了收据。", replaceable_span="收据"),
            ]}

        client = ScriptedClient(
            ("decompose", decomposition()),
            ("propose", {"proposals": [logic(), logic("A4"), logic("A3")]}),
            ("package", replies),
        )
        result = self.generate(client, "我办过这项手续。", target_k=3, max_expression_repairs=0)
        self.assertEqual(
            result.diagnostics["dead_reason_counts"],
            {"ERR_LANGUAGE_MISMATCH": 1, "ERR_STANCE_VIOLATION": 1, "ERR_INVALID_SPAN": 1},
        )


class CliTests(unittest.TestCase):
    def test_cli_emits_utf8_json(self):
        client = ScriptedClient(("decompose", decomposition(
            scope_check="pure_negated_claim", latent_scenarios=[], holistic_slots=None, script_scenes=[],
        )))
        output = io.StringIO()
        with patch("cfqg.epistemic_gen.cli.GeminiClient", return_value=client), redirect_stdout(output):
            code = main(["我和他不是同事。", "--provider", "gemini", "--model", "gemini-fixture"])
        self.assertEqual(code, 0)
        self.assertIn("我和他不是同事。", output.getvalue())
        result = json.loads(output.getvalue())
        self.assertEqual(result["status"], "out_of_scope")
        self.assertEqual(result["llm_calls_used"], 1)


class GeminiClientTests(unittest.TestCase):
    def test_structured_request_and_usage(self):
        client = GeminiClient("fixture-key", "models/gemini-fixture")
        client._opener = Mock()
        client._opener.open.return_value = io.BytesIO(json.dumps({
            "candidates": [{"finishReason": "STOP", "content": {"parts": [
                {"thought": True, "text": "internal text"},
                {"text": '{"answer":'}, {"text": 'true}'},
            ]}}],
            "usageMetadata": {"totalTokenCount": 55, "thoughtsTokenCount": 6,
                              "promptTokenCount": 34, "candidatesTokenCount": 15},
            "modelVersion": "gemini-fixture-v2",
        }).encode())
        completion = client.complete(
            stage="propose", system="系统提示", payload={"claim": "用户声明"},
            schema={"type": "object", "properties": {
                "answer": {"type": "string", "const": "a", "minLength": 1, "maxLength": 200},
            }},
            temperature=0.7,
        )
        client._opener.open.assert_called_once()
        request = client._opener.open.call_args.args[0]
        self.assertEqual(request.get_header("X-goog-api-key"), "fixture-key")
        self.assertTrue(request.full_url.endswith("/models/gemini-fixture:generateContent"))
        body = json.loads(request.data)
        self.assertEqual(body["systemInstruction"]["parts"][0]["text"], "系统提示")
        self.assertEqual(json.loads(body["contents"][0]["parts"][0]["text"])["claim"], "用户声明")
        self.assertEqual(body["generationConfig"]["responseJsonSchema"]["properties"]["answer"],
                         {"type": "string", "enum": ["a"]})
        self.assertEqual(completion, LLMResponse('{"answer":true}', 55, UsageDetails(
            input_tokens=34, output_tokens=15, reasoning_tokens=6, model="gemini-fixture-v2",
        )))


if __name__ == "__main__":
    unittest.main()
