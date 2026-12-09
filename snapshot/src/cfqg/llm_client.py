import json
import time
from dataclasses import dataclass
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .config import api_settings


class LLMError(RuntimeError):
    def __init__(self, message, call_id=None):
        super().__init__(message)
        self.call_id = call_id


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise LLMError("API redirect refused; configure the final base_url explicitly")


@dataclass
class LLMResponse:
    text: str
    call_id: str


class LLMClient:
    """One call = one HTTP request; no SDK/transport retries hiding budget use."""
    def __init__(self, cfg, trace, mock=False):
        self.cfg, self.trace, self.mock = cfg, trace, mock
        self.api = api_settings(cfg, require_key=not mock)
        self.opener = build_opener(NoRedirect())
        self.console_progress = cfg["logging"].get("console_progress", True)

    def call(self, stage, system, user):
        sampling = {"temperature": self.cfg["llm_sampling"][f"{stage}_temperature"],
                    "max_output_tokens": self.cfg["llm_sampling"]["max_output_tokens"][stage],
                    "send_temperature": self.api["send_temperature"], "token_limit_field": self.api["token_limit_field"]}
        model = self.cfg["model"][stage]
        body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "stream": False}
        if self.api["send_temperature"]:
            body["temperature"] = sampling["temperature"]
        if self.api["token_limit_field"] != "none":
            body[self.api["token_limit_field"]] = sampling["max_output_tokens"]
        body.update(self.api["extra_body"])
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        record = self.trace.begin_call(stage, model, sampling, system, user)
        if self.console_progress:
            print(f"  [{record['call_id']}] {stage}: requesting... (timeout={self.api['timeout_seconds']}s)", flush=True)
        started, response, text, usage, error = time.perf_counter(), None, "", {}, None
        interrupted = False
        try:
            if self.mock:
                from .mock import mock_response
                text = mock_response(stage, user, record["call_id"])
                response = {"mock": True, "choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
            else:
                url = self.api["base_url"].rstrip("/")
                if not url.endswith("/chat/completions"):
                    url += "/chat/completions"
                headers = {"Authorization": "Bearer " + self.api["api_key"], "Content-Type": "application/json", **self.api["extra_headers"]}
                request = Request(url, data=payload, headers=headers, method="POST")
                with self.opener.open(request, timeout=self.api["timeout_seconds"]) as result:
                    raw_body = result.read().decode("utf-8")
                # Preserve the body even when the service returns malformed JSON.
                response = raw_body
                response = json.loads(raw_body)
                usage = response.get("usage") or {}
                choice = response["choices"][0]
                content = choice["message"].get("content")
                if isinstance(content, list):
                    content = "\n".join(p["text"] for p in content if p.get("type") == "text")
                if not isinstance(content, str) or not content.strip():
                    raise LLMError("API returned no text content")
                text = content
                if choice.get("finish_reason") in {"length", "content_filter"}:
                    raise LLMError(f"Incomplete API output: finish_reason={choice['finish_reason']}")
        except KeyboardInterrupt:
            interrupted = True
            error = "Interrupted by user while waiting for API response; provider usage is unknown"
        except HTTPError as exc:
            try:
                response = exc.read().decode("utf-8", errors="replace")
            except OSError:
                response = "<unreadable HTTP error body>"
            error = f"HTTP {exc.code}: {response}"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - started
        self.trace.finish_call(record, response, text, usage, elapsed, error)
        if self.console_progress:
            detail = "failed" if error else "response received"
            reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", "unknown") if isinstance(usage, dict) else "unknown"
            print(f"  [{record['call_id']}] {stage}: {detail}, {elapsed:.2f}s, reasoning_tokens={reasoning}", flush=True)
        if interrupted:
            raise KeyboardInterrupt
        if error:
            raise LLMError(self.trace.scrub(error), record["call_id"])
        return LLMResponse(text, record["call_id"])
