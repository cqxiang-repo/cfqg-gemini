from dataclasses import asdict

from .config import api_settings, resolve_path
from .graph_store import path_text
from .llm_client import LLMError
from .parsers import ParseError, normalize_candidate_tags, parse_feasibility
from .schema import FeasibilityResult
from .utils import digest, read_json, write_json


class FeasibilityError(RuntimeError):
    pass


def evaluate_in_batches(claim, candidates, cfg, llm, prompts, trace):
    results, pending, errors = {}, [], []
    cache_dir = resolve_path(cfg, cfg["feasibility"]["cache_path"])
    use_cache = cfg["feasibility"]["use_cache"]
    keys = {}
    for candidate in candidates:
        key = digest({"claim": claim, "text": candidate.text, "path": candidate.discovery_path,
                      "prompt_version": prompts.versions["feasibility"], "model": cfg["model"]["feasibility"],
                      "temperature": cfg["llm_sampling"]["feasibility_temperature"],
                      "max_output_tokens": cfg["llm_sampling"]["max_output_tokens"]["feasibility"],
                      "send_temperature": cfg["api"]["send_temperature"], "token_limit_field": cfg["api"]["token_limit_field"],
                      "extra_body": cfg["api"]["extra_body"], "endpoint": api_settings(cfg, False)["base_url"], "mock": llm.mock})
        keys[candidate.id] = key
        path = cache_dir / (key + ".json")
        if use_cache and path.exists():
            try:
                cached = read_json(path)
                data = cached["result"]
                data["candidate_id"] = candidate.id
                if not all(type(data[k]) is bool for k in ("relevance", "accessibility", "false_premise", "valid")) or not data["checkable_aspect"] or not data["reason"] or data["valid"] != (data["relevance"] and data["accessibility"] and data["false_premise"]):
                    raise ValueError("invalid cached judgment")
                results[candidate.id] = FeasibilityResult(**data)
                trace.event("feasibility_cache_hit", candidate_id=candidate.id, cache_key=key,
                            original_call=cached.get("source_call"), original_run=cached.get("source_run"), charged_new_call=False)
                continue
            except (ValueError, KeyError, TypeError, OSError) as exc:
                trace.event("feasibility_cache_ignored", candidate_id=candidate.id, error=str(exc))
        pending.append(candidate)
    batch_size = cfg["feasibility"]["batch_size"]
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        ids = [c.id for c in batch]
        blocks = "\n".join(f"[{c.id}]\ncandidate: {c.text}\npath: {path_text(c.discovery_path)}\n[/{c.id}]" for c in batch)
        system, user = prompts.render("feasibility", original_claim=claim, candidate_blocks=blocks)
        response = None
        try:
            response = llm.call("feasibility", system, user)
            _, corrections = normalize_candidate_tags(response.text)
            if corrections:
                trace.event("response_format_normalized", stage="feasibility", call_id=response.call_id,
                            corrections=corrections, raw_response_preserved=True)
            batch_results = parse_feasibility(response.text, ids)
            for evaluation in batch_results:
                results[evaluation.candidate_id] = evaluation
                if use_cache:
                    write_json(cache_dir / (keys[evaluation.candidate_id] + ".json"), trace.scrub({"result": asdict(evaluation), "source_call": response.call_id, "source_run": str(trace.directory)}))
            trace.event("feasibility_batch_completed", candidate_ids=ids, call_id=response.call_id, results=batch_results)
        except (LLMError, ParseError) as exc:
            failure = {"candidate_ids": ids, "error": str(exc), "call_id": response.call_id if response else getattr(exc, "call_id", None)}
            errors.append(failure)
            trace.event("feasibility_batch_failed", **failure)
    ordered = [results[c.id] for c in candidates if c.id in results]
    trace.jsonl("feasibility.jsonl", ordered)
    trace.jsonl("feasibility_errors.jsonl", errors)
    if errors:
        first = errors[0]
        raise FeasibilityError(f"{len(errors)} feasibility batches failed; first error in {first['call_id']} "
                               f"({','.join(first['candidate_ids'])}): {first['error']}. See feasibility_errors.jsonl and calls/. "
                               "Clustering was not run on a partial subset.")
    return ordered
