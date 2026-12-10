from dataclasses import dataclass
from typing import Protocol
from urllib.request import HTTPRedirectHandler


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def token_count(value) -> int | None:
    return value if type(value) is int and value >= 0 else None


@dataclass(frozen=True)
class UsageDetails:
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    model: str | None = None


@dataclass(frozen=True)
class LLMResponse:
    content: str
    total_tokens: int | None = None
    usage: UsageDetails = UsageDetails()


class LLMError(RuntimeError):
    def __init__(self, message: str, total_tokens: int | None = None, *,
                 usage: UsageDetails = UsageDetails(), reason: str | None = None):
        super().__init__(message)
        self.total_tokens = total_tokens
        self.usage = usage
        self.reason = reason


class LLMClient(Protocol):
    """One provider request per invocation, with no internal retries."""

    def complete(
        self, *, stage: str, system: str, payload: dict, schema: dict, temperature: float,
    ) -> LLMResponse: ...
