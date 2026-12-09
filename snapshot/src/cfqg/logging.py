import json
from pathlib import Path

from .config import api_settings, config_hash, redact_config
from .schema import plain
from .utils import utc_now, write_json, write_jsonl


class TraceRecorder:
    def __init__(self, directory, claim_record, cfg, seed, registry, prompts, mock=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.cfg, self.seed = cfg, seed
        settings = api_settings(cfg, require_key=not mock)
        def body_secrets(value):
            found = []
            if isinstance(value, dict):
                for key, item in value.items():
                    if any(s in key.lower() for s in ("key", "token", "secret", "password", "authorization")) and isinstance(item, str):
                        found.append(item)
                    else:
                        found.extend(body_secrets(item))
            elif isinstance(value, list):
                for item in value:
                    found.extend(body_secrets(item))
            return found
        self.secrets = [str(v) for v in [settings.get("api_key"), *settings.get("extra_headers", {}).values(), *body_secrets(settings.get("extra_body", {}))] if v]
        self.totals = {"calls": 0, "failed_calls": 0, "calls_by_stage": {}, "input_tokens": 0, "output_tokens": 0,
                       "total_tokens": 0, "usage_missing_calls": 0, "latency_seconds": 0.0, "estimated_cost": None}
        self.manifest = {"run_id": self.directory.name, "claim_id": claim_record["claim_id"], "original_claim": claim_record["claim"],
                         "seed": seed, "started_at": utc_now(), "status": "running", "mock": mock,
                         "config": redact_config(cfg), "config_hash": config_hash(cfg), "registry_hash": registry.hash,
                         "prompt_versions": prompts.versions, "effective_api_base_url": settings["base_url"],
                         "candidate_policy": cfg["candidates"], "registry_warnings": registry.warnings,
                         "source_metadata": {k: v for k, v in claim_record.items() if k not in {"claim", "claim_id"}},
                         "limitations": ["Expansion admission validates structure, not full relation semantics.",
                                         "New role recovery and entity extraction are conservative local rules.",
                                         "Constructed premise falsity is not known in real life.",
                                         "Mock mode verifies software only; it does not evaluate semantic quality."]}
        self.dump("run_manifest.json", self.manifest)
        self.event("run_started", seed=seed, mock=mock)

    def scrub(self, value):
        value = plain(value)
        if isinstance(value, str):
            for secret in self.secrets:
                value = value.replace(secret, "[REDACTED]")
            return value
        if isinstance(value, list):
            return [self.scrub(x) for x in value]
        if isinstance(value, dict):
            return {k: self.scrub(v) for k, v in value.items()}
        return value

    def dump(self, name, value):
        write_json(self.directory / name, self.scrub(value))

    def jsonl(self, name, records):
        write_jsonl(self.directory / name, self.scrub(records))

    def event(self, event_type, **data):
        event = self.scrub({"event_type": event_type, "timestamp": utc_now(), **data})
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")

    def begin_call(self, stage, model, sampling, system, user):
        self.totals["calls"] += 1
        stage_calls = self.totals["calls_by_stage"]
        stage_calls[stage] = stage_calls.get(stage, 0) + 1
        record = {"call_id": f"L{self.totals['calls']:05d}", "stage": stage, "model": model,
                  "sampling": sampling, "started_at": utc_now(), "status": "started"}
        if self.cfg["logging"]["record_full_prompts"]:
            record.update(system_prompt=system, user_prompt=user)
        self.dump(f"calls/{record['call_id']}.json", record)
        self.event("api_call_started", call_id=record["call_id"], stage=stage)
        return record

    def finish_call(self, record, response, raw_text, usage, latency, error=None):
        record.update(finished_at=utc_now(), latency_seconds=latency, status="failed" if error else "success", error=error)
        if self.cfg["logging"]["record_raw_responses"]:
            record.update(raw_response=response, response_text=raw_text)
        if self.cfg["logging"]["record_usage"]:
            record["usage"] = usage
        self.totals["latency_seconds"] += latency
        self.totals["failed_calls"] += int(error is not None)
        if not isinstance(usage, dict) or not any(k in usage for k in ("prompt_tokens", "input_tokens")):
            self.totals["usage_missing_calls"] += 1
        else:
            try:
                input_tokens = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
                output_tokens = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
                total_tokens = int(usage.get("total_tokens", input_tokens + output_tokens) or 0)
                if min(input_tokens, output_tokens, total_tokens) < 0:
                    raise ValueError("negative usage")
            except (ValueError, TypeError, OverflowError):
                self.totals["usage_missing_calls"] += 1
                record["usage_warning"] = "Unrecognized provider usage; original response retained"
            else:
                self.totals["input_tokens"] += input_tokens
                self.totals["output_tokens"] += output_tokens
                self.totals["total_tokens"] += total_tokens
        prices = self.cfg["pricing"]
        if prices["input_per_million"] or prices["output_per_million"]:
            self.totals["estimated_cost"] = (self.totals["input_tokens"] * prices["input_per_million"] + self.totals["output_tokens"] * prices["output_per_million"]) / 1_000_000
        record["cumulative_totals"] = plain(self.totals)
        self.dump(f"calls/{record['call_id']}.json", record)
        self.event("api_call_finished", call_id=record["call_id"], stage=record["stage"], status=record["status"], cumulative_totals=self.totals)

    def checkpoint(self, step, state):
        self.dump(f"checkpoints/step_{step:02d}.json", state)
        self.event("checkpoint_saved", step=step)

    def finish(self, status, **data):
        self.manifest.update(status=status, finished_at=utc_now(), totals=self.totals, **data)
        self.dump("run_manifest.json", self.manifest)
        self.event("run_finished", status=status, totals=self.totals, **data)
