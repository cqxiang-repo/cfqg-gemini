import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from cfqg.epistemic_gen.chat_completions import ChatCompletionsClient
from cfqg.epistemic_gen.cli import main
from cfqg.epistemic_gen.llm import LLMResponse, UsageDetails


class ChatCompletionsTests(unittest.TestCase):
    def test_reference_config_and_structured_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base.json"
            base.write_text(json.dumps({
                "api": {
                    "base_url": "https://qwen.example/v1",
                    "api_key": "fixture-file-key", "api_key_env": "FIXTURE_CFQG_API_KEY",
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
                    "timeout_seconds": 45, "token_limit_field": "max_completion_tokens",
                },
                "model": {"decomposition": "decompose-model", "expansion": "propose-model",
                          "generation": "package-model"},
            }), encoding="utf-8")
            config_dir = root / "generator"
            config_dir.mkdir()
            config = config_dir / "llm.config.json"
            config.write_text('{"base_config":"../base.json","max_output_tokens":5000}', encoding="utf-8")

            with patch.dict("os.environ", {"FIXTURE_CFQG_API_KEY": "fixture-env-key"}):
                client = ChatCompletionsClient(config)
                override = ChatCompletionsClient(base, model="selected-model")
            self.assertEqual(override._models["repair"], "selected-model")

        client._opener = Mock()
        client._opener.open.return_value = io.BytesIO(json.dumps({
            "choices": [{"finish_reason": "stop", "message": {"content": '{"ok":true}'}}],
            "usage": {"total_tokens": 35, "prompt_tokens": 18, "completion_tokens": 17,
                      "completion_tokens_details": {"reasoning_tokens": 6}},
        }).encode())
        schema = {"title": "Probe", "type": "object", "properties": {"ok": {"type": "boolean"}}}
        completion = client.complete(
            stage="replenish", system="只输出 JSON。", payload={"claim": "测试"},
            schema=schema, temperature=0.7,
        )

        client._opener.open.assert_called_once()
        request = client._opener.open.call_args.args[0]
        body = json.loads(request.data)
        self.assertEqual(request.get_header("Authorization"), "Bearer fixture-env-key")
        self.assertEqual(request.full_url, "https://qwen.example/v1/chat/completions")
        self.assertEqual(client._opener.open.call_args.kwargs["timeout"], 45)
        self.assertEqual(body["model"], "propose-model")
        self.assertEqual(body["max_completion_tokens"], 5000)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["response_format"], {"type": "json_schema", "json_schema": {
            "name": "Probe", "schema": schema, "strict": True,
        }})
        self.assertEqual(completion, LLMResponse('{"ok":true}', 35, UsageDetails(
            input_tokens=18, output_tokens=17, reasoning_tokens=6, model="propose-model",
        )))

    def test_cli_passes_qwen_config_by_default(self):
        client = Mock()
        client.complete.return_value = LLMResponse(json.dumps({
            "scope_check": "pure_negated_claim", "scope_explanation": "纯否定",
            "b_has_instance_access": False, "b_access_reason": "不适用",
            "claim_aspect": "completed_past", "unresolved_gaps": [],
            "latent_scenarios": [], "holistic_slots": None, "script_scenes": [],
        }), total_tokens=16)
        output = io.StringIO()
        with patch("cfqg.epistemic_gen.cli.ChatCompletionsClient", return_value=client) as factory:
            with redirect_stdout(output):
                code = main(["我和他不是同事。"])
        factory.assert_called_once_with(Path("llm.config.json"), model=None)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())["total_tokens_used"], 16)
