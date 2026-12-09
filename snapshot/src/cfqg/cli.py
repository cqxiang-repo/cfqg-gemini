import argparse
import hashlib
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .config import ConfigError, api_settings, config_hash, load_config, redact_config, resolve_path, validate
from .dataset import load_claims, sample_claims
from .pipeline import run_claim
from .prompts import PromptLibrary
from .registry import Registry
from .report import read_jsonl_if_exists, write_batch_reports
from .utils import digest, read_json, safe_slug, utc_now, write_json, write_jsonl


def parser():
    result = argparse.ArgumentParser(description="CFQG V1: randomly sample claims and generate counterfactual challenges")
    result.add_argument("--config", default="config.json", help="Configuration JSON (paths inside resolve relative to this file)")
    result.add_argument("--input", help="Override input claims file")
    group = result.add_mutually_exclusive_group()
    group.add_argument("--sample-size", "--sample", "-n", type=int, help="Randomly select x claims without replacement")
    group.add_argument("--all", action="store_true", help="Process all claims")
    result.add_argument("--seed", type=int, help="Override dataset sampling seed")
    result.add_argument("--model", help="Use this model ID for all six stages")
    result.add_argument("--output", help="Explicit run directory; must be new/empty unless --resume")
    result.add_argument("--mock", action="store_true", help="No network/API charges; synthetic software-test fixtures only")
    result.add_argument("--check-config", action="store_true", help="Validate configuration, assets, input and credentials without API calls")
    result.add_argument("--resume", action="store_true", help="Continue the exact saved sample, preserving previous attempts")
    result.add_argument("--retry-failed", action="store_true", help="With --resume, start new attempts for failed/partial/interrupted claims")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return execute(args)
    except (ConfigError, ValueError, OSError, KeyError) as exc:
        # Never print raw API configuration or key values here.
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2


def execute(args):
    cfg = load_config(args.config)
    if args.retry_failed and not args.resume:
        raise ConfigError("--retry-failed requires --resume")
    if args.resume and not args.output:
        raise ConfigError("--resume requires --output pointing to the existing batch directory")
    batch_dir = Path(args.output).resolve() if args.output else None
    saved = read_json(batch_dir / "batch_manifest.json") if args.resume else None
    if saved and bool(saved["mock"]) != args.mock:
        raise ConfigError("--mock must match the original batch")
    if args.input:
        cfg["dataset"]["input_path"] = str(Path(args.input).resolve())
    elif saved:
        cfg["dataset"]["input_path"] = saved["config"]["dataset"]["input_path"]
    if args.sample_size is not None:
        cfg["dataset"]["sample_size"] = args.sample_size
    elif saved:
        cfg["dataset"]["sample_size"] = saved["sample_size"] 
    if args.seed is not None:
        cfg["dataset"]["sampling_seed"] = args.seed
    elif saved:
        cfg["dataset"]["sampling_seed"] = saved["sampling_seed"]
    if args.model:
        cfg["model"] = dict.fromkeys(cfg["model"], args.model)
    elif saved:
        # A model override is part of the recorded experiment, so preserve it on resume.
        if cfg["model"] != saved["config"]["model"]:
            original_file_models = saved.get("config_file_models")
            if cfg["model"] == original_file_models:
                cfg["model"] = saved["config"]["model"]
    input_path = resolve_path(cfg, cfg["dataset"]["input_path"])
    records = load_claims(input_path, cfg["dataset"]["claim_field"], cfg["dataset"]["id_field"])
    if args.all:
        cfg["dataset"]["sample_size"] = len(records)
    validate(cfg)
    api = api_settings(cfg, require_key=not args.mock)
    registry = Registry(resolve_path(cfg, cfg["registry_path"]))
    prompts = PromptLibrary(resolve_path(cfg, cfg["prompts_path"]))
    source_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()
    selected = sample_claims(records, cfg["dataset"]["sample_size"], cfg["dataset"]["sampling_seed"])
    if saved:
        if saved["config_hash"] != config_hash(cfg) or saved["source_file_sha256"] != source_hash:
            raise ConfigError("Resume requires the original dataset and configuration; only API key changes are allowed")
        if saved["registry_hash"] != registry.hash or saved["prompt_versions"] != prompts.versions or saved["effective_api_base_url"] != api["base_url"]:
            raise ConfigError("Resume requires the original registry, prompts, and API base URL")
        persisted = read_jsonl_if_exists(batch_dir / "selected_claims.jsonl")
        if persisted != selected:
            raise ConfigError("Saved selected_claims.jsonl does not match the original deterministic sample")
        selected = persisted
    print(f"Dataset: {len(records)} claims; selected: {len(selected)}; sampling seed: {cfg['dataset']['sampling_seed']}", flush=True)
    print("Mode: MOCK (no API requests; synthetic fixtures)" if args.mock else "Mode: REAL API", flush=True)
    if args.check_config:
        print("Configuration, prompts, registry and dataset validated. No API request was sent.", flush=True)
        return 0
    if batch_dir is None:
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
        batch_dir = resolve_path(cfg, cfg["output"]["root"]) / f"{'mock_' if args.mock else ''}run_{stamp}_{uuid.uuid4().hex[:6]}"
    if not saved and batch_dir.exists() and any(batch_dir.iterdir()):
        raise ValueError("Output directory is not empty; use a new directory or --resume")
    batch_dir.mkdir(parents=True, exist_ok=True)
    batch = saved or {"version": "1.0.0", "started_at": utc_now(), "mock": args.mock, "status": "running",
                      "source_file": str(input_path), "source_file_sha256": source_hash,
                      "sample_size": len(selected), "sampling_seed": cfg["dataset"]["sampling_seed"],
                      "selected_claim_ids": [r["claim_id"] for r in selected], "config": redact_config(cfg),
                      "config_file_models": load_config(args.config)["model"], "config_hash": config_hash(cfg),
                      "registry_hash": registry.hash, "prompt_versions": prompts.versions,
                      "effective_api_base_url": api["base_url"], "entries": [], "history": []}
    batch["status"] = "running"
    write_jsonl(batch_dir / "selected_claims.jsonl", selected)
    write_json(batch_dir / "batch_manifest.json", batch)
    print(f"Output: {batch_dir}", flush=True)
    interrupted = False
    try:
        for index, record in enumerate(selected, 1):
            old = next((e for e in batch["entries"] if e["manifest"]["claim_id"] == record["claim_id"]), None)
            if old:
                status = old["manifest"]["status"]
                if status in {"success", "no_feasible_family"} or not args.retry_failed:
                    print(f"[{index}/{len(selected)}] SKIP {record['claim_id']} ({status})", flush=True)
                    continue
            folder = batch_dir / "claims" / f"{index:03d}_{safe_slug(record['claim_id'])}_{digest(record['claim_id'])[:8]}"
            folder.mkdir(parents=True, exist_ok=True)
            attempt = 1
            while (folder / f"attempt_{attempt:03d}").exists():
                attempt += 1
            attempt_dir = folder / f"attempt_{attempt:03d}"
            seed = int(digest([cfg["random_seed"], record["claim_id"]])[:16], 16)
            print(f"[{index}/{len(selected)}] RUN {record['claim_id']} (attempt {attempt})", flush=True)
            try:
                manifest = run_claim(record, cfg, attempt_dir, seed, args.mock)
            except KeyboardInterrupt:
                manifest = read_json(attempt_dir / "run_manifest.json")
                interrupted = True
            entry = {"attempt_path": str(attempt_dir.relative_to(batch_dir)), "manifest": manifest}
            if old:
                batch["entries"].remove(old)
                batch["history"].append(old)
            batch["entries"].append(entry)
            batch["updated_at"] = utc_now()
            write_json(batch_dir / "batch_manifest.json", batch)
            write_batch_reports(batch_dir, batch["entries"], args.mock)
            call_label = "simulated calls" if args.mock else "API calls"
            print(f"  {manifest['status']}: {manifest.get('successful_challenges', 0)} challenges; {manifest.get('totals', {}).get('calls', 0)} {call_label}", flush=True)
            if manifest.get("error"):
                print("  " + manifest["error"], flush=True)
            if interrupted:
                break
    finally:
        summary = write_batch_reports(batch_dir, batch["entries"], args.mock)
        all_entries = batch["history"] + batch["entries"]
        summary["all_attempts_totals"] = {key: sum(e["manifest"].get("totals", {}).get(key, 0) for e in all_entries)
                                          for key in ("calls", "failed_calls", "input_tokens", "output_tokens", "total_tokens", "usage_missing_calls", "latency_seconds")}
        estimates = [e["manifest"].get("totals", {}).get("estimated_cost") for e in all_entries]
        summary["all_attempts_totals"]["estimated_cost"] = sum(x for x in estimates if x is not None) if any(x is not None for x in estimates) else None
        summary["cost_note"] = "latest_attempt_totals excludes earlier failed attempts; all_attempts_totals includes every completed recorded attempt in history. Missing usage is unknown, not zero actual cost."
        write_json(batch_dir / "summary.json", summary)
        has_errors = any(e["manifest"]["status"] in {"failed", "partial", "interrupted"} for e in batch["entries"])
        batch.update(status="interrupted" if interrupted else "completed_with_errors" if has_errors else "completed", finished_at=utc_now())
        write_json(batch_dir / "batch_manifest.json", batch)
    print(f"Results: {batch_dir / 'report.md'}", flush=True)
    return 130 if interrupted else 1 if has_errors else 0
