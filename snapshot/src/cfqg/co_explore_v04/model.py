"""Thin phase-specific JSON and accounting around the shared provider transport."""
from copy import deepcopy
from dataclasses import replace
import json
import re
from time import perf_counter

from pydantic import ValidationError

from cfqg.co_explore_v03.model import Call, ProviderTransport, estimate
from cfqg.llm_client import LLMError
from cfqg.utils import digest
from .prompts import VERSION


def provider_transport(legacy, config, trace):
    overrides = {"model", "messages", "temperature", "max_tokens", "max_completion_tokens", "stream"}
    if overrides.intersection(legacy["api"]["extra_body"]):
        raise ValueError("Provider extra_body would override the semantic payload or budget.")
    adapted = deepcopy(legacy)
    adapted["model"]["grounding"] = config.model or adapted["model"]["generation"]
    adapted["llm_sampling"]["grounding_temperature"] = config.temperature
    return ProviderTransport(adapted, config, trace)


def distinct_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        return {"__duplicate_json_key__": True}
    return result


def decode(raw):
    fence = re.fullmatch(r"\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\s*", raw, re.S | re.I)
    return json.loads(fence[1] if fence else raw, object_pairs_hook=distinct_keys)


class Calls:
    def __init__(self, budget, trace, transport, mode):
        self.budget, self.trace, self.transport, self.mode = budget, trace, transport, mode
        self.usage = dict(model_calls=0, input_tokens=0, output_tokens=0, total_tokens=0,
                          elapsed_seconds=0.0, succeeded=0, failed=0, retry_calls=0,
                          estimated_calls=0, budget_overrun=False)
        self.current_ids = []

    def ask(self, stage, system, user, validate, *, retry_of=None):
        call = Call(stage, system, user, estimate(system) + estimate(user), self.budget.max_output_tokens)
        ids = self.current_ids = []
        for attempt in range(self.budget.max_format_retries + 1):
            if (self.usage["model_calls"] >= self.budget.max_model_calls
                    or self.usage["total_tokens"] + call.input_tokens + call.max_output > self.budget.max_total_tokens):
                self.trace.event("model_budget_blocked", stage=stage, retry=bool(attempt or retry_of))
                return None, ids, "budget"
            call_id = f"L{self.usage['model_calls'] + 1:05}"
            ids.append(call_id)
            self.trace.event("model_call_started", call_id=call_id, stage=stage, retry=bool(attempt or retry_of))
            start = perf_counter()
            raw, provider, reason, result = "", {}, None, None
            try:
                raw, provider = self.transport.request(call, call_id)
                result = validate(decode(raw))
                status = "ok"
            except KeyboardInterrupt:
                status, reason = "interrupted", "provider completion unknown"
                self.record(call_id, retry_of or ids[0], call, getattr(self.transport, "output", raw),
                            getattr(self.transport, "usage", provider), start, status, reason)
                raise
            except ValidationError as exc:
                status = "format_invalid"
                reason = "; ".join(
                    ".".join(map(str, error["loc"])) + ": " + error["msg"]
                    for error in exc.errors(include_input=False, include_url=False)[:4]
                )
            except ValueError as exc:
                status, reason = "format_invalid", str(exc)
            except (LLMError, OSError) as exc:
                status, reason = "transport_error", str(exc)
                raw, provider = getattr(exc, "output", ""), getattr(exc, "usage", {})
            self.record(call_id, retry_of or ids[0], call, raw, provider, start, status, reason)
            if status != "format_invalid":
                return result, ids, status
            repair = system + "\nFix the response while retaining valid content: " + reason[:240]
            call = replace(call, system=repair, input_tokens=estimate(repair) + estimate(user))
        return None, ids, "format_invalid"

    def record(self, call_id, initial_id, call, raw, provider, start, status, reason):
        def count(*keys):
            return next((provider[key] for key in keys
                         if type(provider.get(key)) is int and provider[key] >= 0), None)

        inp, out, total = count("prompt_tokens", "input_tokens"), count("completion_tokens", "output_tokens"), count("total_tokens")
        estimated = inp is None or out is None
        inp = inp if inp is not None else call.input_tokens
        out = out if out is not None else (estimate(raw) if raw else call.max_output if status != "ok" else 0)
        total = total if total is not None else inp + out
        elapsed = perf_counter() - start
        for field, value in dict(model_calls=1, input_tokens=inp, output_tokens=out, total_tokens=total,
                                 elapsed_seconds=elapsed, succeeded=int(status == "ok"), failed=int(status != "ok"),
                                 retry_calls=int(call_id != initial_id), estimated_calls=int(estimated)).items():
            self.usage[field] += value
        self.usage["budget_overrun"] = self.usage["total_tokens"] > self.budget.max_total_tokens
        self.trace.append("llm_calls.jsonl", dict(
            call_id=call_id, logical_call_id=initial_id, stage=call.stage, step=self.trace.step, status=status,
            reason=reason, mode=self.mode, retry=call_id != initial_id,
            prompt_version=getattr(self.trace.config, "prompt_version", VERSION),
            prompt_hash=digest(call.system), system=call.system, user=call.user, response=raw,
            input_tokens=inp, output_tokens=out, total_tokens=total, max_output_tokens=call.max_output,
            usage_source="estimate" if estimated else "provider", provider_usage=provider,
            elapsed_seconds=elapsed,
        ))
        self.trace.event("model_call_finished", call_id=call_id, stage=call.stage, status=status, reason=reason,
                         total_tokens=total, budget_overrun=self.usage["budget_overrun"])
