import json
import re
from math import isfinite
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener

from .llm import LLMError, LLMResponse, NoRedirect


def gemini_schema(value):
    if isinstance(value, list):
        return [gemini_schema(item) for item in value]
    if isinstance(value, dict):
        result = {key: gemini_schema(item) for key, item in value.items() if key != "minLength"}
        if "const" in result:
            result["enum"] = [result.pop("const")]
        return result
    return value


class GeminiClient:
    def __init__(self, api_key: str, model: str, timeout: float = 90):
        if not api_key.strip():
            raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY must be set")
        model = model.strip().removeprefix("models/")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", model):
            raise ValueError("Provide a Gemini model ID via --model or GEMINI_MODEL")
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        self._api_key, self._timeout = api_key.strip(), timeout
        self._endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        self._opener = build_opener(NoRedirect())

    def complete(
        self, *, stage: str, system: str, payload: dict, schema: dict, temperature: float,
    ) -> LLMResponse:
        request_data = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": json.dumps(payload, ensure_ascii=False)}]}],
            "generationConfig": {
                "temperature": temperature, "candidateCount": 1,
                "responseMimeType": "application/json", "responseJsonSchema": gemini_schema(schema),
            },
        }
        request = Request(
            self._endpoint, method="POST", data=json.dumps(request_data, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": self._api_key},
        )
        try:
            with self._opener.open(request, timeout=self._timeout) as response:
                body = json.load(response)
        except HTTPError as error:
            error.close()
            raise LLMError(f"Gemini HTTP {error.code}") from None
        except (URLError, OSError) as error:
            raise LLMError(f"Gemini connection failed ({type(error).__name__})") from None
        except (UnicodeError, json.JSONDecodeError):
            raise LLMError("Gemini returned an invalid JSON response") from None

        if not isinstance(body, dict):
            raise LLMError("Gemini response was not an object")
        usage = body.get("usageMetadata") or {}
        tokens = usage.get("totalTokenCount") if isinstance(usage, dict) else None
        tokens = tokens if type(tokens) is int and tokens >= 0 else None
        candidates = body.get("candidates")
        if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
            raise LLMError("Gemini returned no candidate", tokens)
        candidate = candidates[0]
        if candidate.get("finishReason") not in (None, "STOP"):
            raise LLMError(f"Gemini generation ended with {candidate['finishReason']}", tokens)
        content = candidate.get("content") or {}
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            raise LLMError("Gemini returned no content parts", tokens)
        text = "".join(
            part["text"] for part in parts
            if isinstance(part, dict) and not part.get("thought") and isinstance(part.get("text"), str)
        )
        if not text.strip():
            raise LLMError("Gemini returned no response text", tokens)
        return LLMResponse(text, tokens)
