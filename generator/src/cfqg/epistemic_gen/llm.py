from dataclasses import dataclass
from typing import Protocol
from urllib.request import HTTPRedirectHandler


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class LLMResponse:
    content: str
    total_tokens: int | None = None


class LLMError(RuntimeError):
    def __init__(self, message: str, total_tokens: int | None = None):
        super().__init__(message)
        self.total_tokens = total_tokens


class LLMClient(Protocol):
    """One provider request per invocation, with no internal retries."""

    def complete(
        self, *, stage: str, system: str, payload: dict, schema: dict, temperature: float,
    ) -> LLMResponse: ...
