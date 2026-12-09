"""Finish legacy runs rejected only because valid Family groups arrived out of order."""
import copy
import random
from pathlib import Path

from .allocate import allocate_k
from .config import config_hash, resolve_path
from .generate import generate_tasks
from .llm_client import LLMClient
from .logging import TraceRecorder
from .parsers import parse_families
from .prompts import PromptLibrary
from .registry import Registry
from .replay import nested_tuple
from .report import read_jsonl_if_exists, write_batch_reports
from .schema import Candidate, FeasibilityResult
from .utils import read_json, utc_now, write_json


def recover_family_order(directory, cfg):
    directory = Path(directory)
    original = read_json(directory / "run_manifest.json")
    if original["status"] != "failed" or "GROUP order must follow the earliest member" not in original.get("error", ""):
        raise ValueError("Recovery applies only to the legacy Family ordering error")
    if config_hash(cfg) != original["config_hash"]:
        raise ValueError("Recovery requires the original effective configuration (Key may change)")
    registry = Registry(resolve_path(cfg, cfg["registry_path"]))
    prompts = PromptLibrary(resolve_path(cfg, cfg["prompts_path"]))
    if registry.hash != original["registry_hash"] or prompts.versions != original["prompt_versions"]:
        raise ValueError("Recovery requires the original prompts and registry")
    candidates = [Candidate(**c) for c in read_jsonl_if_exists(directory / "candidates.jsonl")]
    evaluations = [FeasibilityResult(**e) for e in read_jsonl_if_exists(directory / "feasibility.jsonl")]
    ids = [c.id for c in candidates]
    if len(evaluations) != len(ids) or {e.candidate_id for e in evaluations} != set(ids):
        raise ValueError("All original feasibility results must exist before recovery")
    evaluation_index = {e.candidate_id: e for e in evaluations}
    valid_ids = [c.id for c in candidates if evaluation_index[c.id].valid]
    family_calls = [read_json(p) for p in sorted((directory / "calls").glob("*.json"))]
    family_calls = [c for c in family_calls if c["stage"] == "family" and c["status"] == "success"]
    if len(family_calls) != 1:
        raise ValueError("Expected exactly one saved, complete Family response")
    corrections = []
    families = parse_families(family_calls[0]["response_text"], valid_ids, corrections)
    if not corrections:
        raise ValueError("Saved Family response has no ordering error to recover")
    state = read_json(directory / "graph_final.json")
    rng = random.Random()
    rng.setstate(nested_tuple(state["rng_state"]))
    claim = {"claim_id": original["claim_id"], "claim": original["original_claim"]}
    # Keep every old call, event, token charge, and the original failure manifest.
    backup = "recovery/manifest_before_family_order_fix.json"
    if (directory / backup).exists():
        raise ValueError("Recovery was already attempted; inspect the existing recovery record")
    write_json(directory / backup, original)
    trace = TraceRecorder(directory, claim, cfg, original["seed"], registry, prompts, original["mock"])
    trace.manifest = copy.deepcopy(original)
    trace.totals = copy.deepcopy(original["totals"])
    for key in ("error", "failed_stage", "finished_at"):
        trace.manifest.pop(key, None)
    trace.manifest.update(status="running", recovery_started_at=utc_now(),
                          recovery={"kind": "family_order_only", "original_manifest": backup,
                                    "reused_family_call_id": family_calls[0]["call_id"], "new_search_calls": 0})
    trace.dump("run_manifest.json", trace.manifest)
    trace.event("family_order_recovery_started", reused_family_call_id=family_calls[0]["call_id"],
                corrections=corrections, reused_search_and_feasibility=True)
    trace.dump("families.json", families)
    tasks = allocate_k(families, candidates, cfg["generation"]["target_k"], rng)
    trace.dump("allocations.json", tasks)
    try:
        llm = LLMClient(cfg, trace, original["mock"])
        challenges = generate_tasks(claim["claim_id"], claim["claim"], tasks, candidates, evaluations, families, cfg, llm, prompts, trace)
        succeeded = sum(c.generation_status == "success" for c in challenges)
        status = "success" if succeeded == len(tasks) else "partial" if succeeded else "failed"
        trace.finish(status, completed_steps=state["step"], candidate_count=len(candidates),
                     valid_candidate_count=len(valid_ids), family_count=len(families),
                     planned_challenges=len(tasks), successful_challenges=succeeded,
                     failed_challenges=len(tasks) - succeeded,
                     decomposition_failures=sum(n["decomposition_status"] == "failed" for n in state["graph"]["nodes"]))
    except KeyboardInterrupt:
        trace.finish("interrupted", error="Interrupted during Family order recovery")
        raise
    except Exception as exc:
        trace.finish("failed", error=trace.scrub(f"{type(exc).__name__}: {exc}"))
    return trace.manifest


def recover_batch(directory, cfg):
    directory = Path(directory)
    batch = read_json(directory / "batch_manifest.json")
    # Restore CLI sampling/model overrides recorded by the original batch.
    cfg = copy.deepcopy(cfg)
    cfg["dataset"] = batch["config"]["dataset"]
    cfg["model"] = batch["config"]["model"]
    if batch["status"] == "running":
        raise ValueError("Wait for the original batch process to finish before recovery")
    for entry in batch["entries"]:
        current = read_json(directory / entry["attempt_path"] / "run_manifest.json")
        if current["status"] == "failed" and "GROUP order must follow the earliest member" in current.get("error", ""):
            print("Recovering Family order without repeating search: " + current["claim_id"], flush=True)
            current = recover_family_order(directory / entry["attempt_path"], cfg)
        entry["manifest"] = current
    summary = write_batch_reports(directory, batch["entries"], batch["mock"])
    all_entries = batch.get("history", []) + batch["entries"]
    summary["all_attempts_totals"] = {key: sum(e["manifest"].get("totals", {}).get(key, 0) for e in all_entries)
                                      for key in ("calls", "failed_calls", "input_tokens", "output_tokens", "total_tokens", "usage_missing_calls", "latency_seconds")}
    estimates = [e["manifest"].get("totals", {}).get("estimated_cost") for e in all_entries]
    summary["all_attempts_totals"]["estimated_cost"] = sum(x for x in estimates if x is not None) if any(x is not None for x in estimates) else None
    summary["cost_note"] = "All saved original calls and new generation calls are included; recovered search/judgments were not charged twice."
    write_json(directory / "summary.json", summary)
    has_errors = any(e["manifest"]["status"] in {"failed", "partial", "interrupted"} for e in batch["entries"])
    batch.update(status="completed_with_errors" if has_errors else "completed", finished_at=utc_now(), family_order_recovery_applied=True)
    write_json(directory / "batch_manifest.json", batch)
    return summary
