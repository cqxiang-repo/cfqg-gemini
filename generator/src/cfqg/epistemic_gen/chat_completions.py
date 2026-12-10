import json
import os
from math import isfinite
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener

from .llm import LLMError, LLMResponse, NoRedirect, UsageDetails, token_count

LEGACY_STAGES = {
    "decompose": "decomposition",
    "propose": "expansion",
    "replenish": "expansion",
    "package": "generation",
    "repair": "generation",
}


def read_config(path: Path) -> dict:
    try:
        data = json.loads(path.read_bytes())
    except (ValueError, UnicodeError):
        raise ValueError(f"Invalid LLM configuration JSON in {path}") from None
    if not isinstance(data, dict):
        raise ValueError(f"Expected an LLM configuration object in {path}")
    return data


def configured_value(api: dict, field: str) -> str:
    env_name = api.get(f"{field}_env")
    if env_name is not None and not isinstance(env_name, str):
        raise ValueError(f"api.{field}_env must be an environment variable name")
    value = (os.environ.get(env_name) if env_name else None) or api.get(field) or ""
    if not isinstance(value, str):
        raise ValueError(f"api.{field} must be a string")
    return value


class ChatCompletionsClient:
    """Use an existing CFQG Chat Completions configuration for one request per call."""

    def __init__(self, config_path: Path, model: str | None = None):
        local = read_config(config_path)
        if "base_config" in local:
            base_config = local["base_config"]
            if not isinstance(base_config, str) or not base_config.strip():
                raise ValueError("base_config must be a configuration file path")
            base_path = config_path.parent / base_config
            source = read_config(base_path)
        else:
            base_path = config_path
            source = local
        api = source.get("api")
        if not isinstance(api, dict):
            raise ValueError(f"Missing api settings in {base_path}")

        base_url = configured_value(api, "base_url").rstrip("/")
        parsed = urlsplit(base_url)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username is not None or parsed.query or parsed.fragment):
            raise ValueError("api.base_url must be an HTTP(S) URL without credentials, query, or fragment")
        self._endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        api_key = configured_value(api, "api_key").strip()
        if not api_key:
            raise ValueError(f"Set {api.get('api_key_env') or 'api.api_key'} for the LLM configuration in {base_path}")
        self._models = self._load_models(model or local.get("model") or source.get("model"))
        self._timeout = api.get("timeout_seconds", 90)
        self._max_tokens = local.get("max_output_tokens", 8192)
        self._limit_field = api.get("token_limit_field", "max_tokens")
        self._send_temperature = api.get("send_temperature", True)
        if type(self._timeout) not in (int, float) or not isfinite(self._timeout) or self._timeout <= 0:
            raise ValueError("api.timeout_seconds must be finite and positive")
        if type(self._max_tokens) is not int or self._max_tokens < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        if self._limit_field not in ("max_tokens", "max_completion_tokens", "none"):
            raise ValueError("Unsupported api.token_limit_field")

        extra_headers = api.get("extra_headers") or {}
        self._extra_body = api.get("extra_body") or {}
        if not isinstance(extra_headers, dict) or not isinstance(self._extra_body, dict):
            raise ValueError("api.extra_headers and api.extra_body must be JSON objects")
        self._headers = {**extra_headers,
                         "Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
        self._opener = build_opener(NoRedirect())

    @staticmethod
    def _load_models(models) -> dict[str, str]:
        if isinstance(models, str):
            models = dict.fromkeys(LEGACY_STAGES.values(), models)
        if not isinstance(models, dict):
            raise ValueError("Configure the LLM model in the existing CFQG configuration or pass --model")
        resolved = {}
        for stage, legacy in LEGACY_STAGES.items():
            model = models.get(legacy)
            if not isinstance(model, str) or not model.strip() or model.startswith("SET_MODEL"):
                raise ValueError(f"Missing LLM model.{legacy} in the CFQG configuration")
            resolved[stage] = model.strip()
        return resolved

    def model_for_stage(self, stage: str) -> str:
        return self._models[stage]

    def complete(
        self, *, stage: str, system: str, payload: dict, schema: dict, temperature: float,
    ) -> LLMResponse:
        body = {
            **self._extra_body,
            "model": self._models[stage],
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "stream": False,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": schema["title"], "strict": True, "schema": schema,
            }},
        }
        if self._send_temperature:
            body["temperature"] = temperature
        if self._limit_field != "none":
            body[self._limit_field] = self._max_tokens
        request = Request(self._endpoint, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                          headers=self._headers, method="POST")
        try:
            with self._opener.open(request, timeout=self._timeout) as response:
                data = json.load(response)
        except HTTPError as error:
            error.close()
            raise LLMError(f"Chat Completions HTTP {error.code}", reason=f"http_{error.code}") from None
        except (URLError, OSError) as error:
            raise LLMError(f"Chat Completions connection failed ({type(error).__name__})", reason="connection_failed") from None
        except (UnicodeError, json.JSONDecodeError):
            raise LLMError("Chat Completions returned invalid JSON", reason="invalid_http_json") from None

        if not isinstance(data, dict):
            raise LLMError("Chat Completions response was not an object", reason="invalid_response_object")
        usage = data.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        details = usage.get("completion_tokens_details")
        reasoning = token_count(details.get("reasoning_tokens")) if isinstance(details, dict) else None
        if reasoning is None:
            reasoning = token_count(usage.get("reasoning_tokens"))
        model = data.get("model")
        reported = UsageDetails(
            input_tokens=token_count(usage.get("prompt_tokens")),
            output_tokens=token_count(usage.get("completion_tokens")),
            reasoning_tokens=reasoning,
            model=model if isinstance(model, str) and model.strip() else self.model_for_stage(stage),
        )
        tokens = token_count(usage.get("total_tokens"))
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LLMError("Chat Completions returned no choice", tokens, usage=reported, reason="no_choice")
        choice = choices[0]
        reason = choice.get("finish_reason")
        if reason not in (None, "stop"):
            ending = reason if reason in ("length", "content_filter", "tool_calls", "function_call") else "unexpected_finish"
            raise LLMError(f"Chat Completions generation ended with {ending}", tokens, usage=reported, reason=ending)
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            content = "".join(part["text"] for part in content
                              if isinstance(part, dict) and part.get("type") == "text"
                              and isinstance(part.get("text"), str))
        if not isinstance(content, str) or not content.strip():
            raise LLMError("Chat Completions returned no response text", tokens, usage=reported, reason="no_response_text")
        return LLMResponse(content, tokens, reported)
