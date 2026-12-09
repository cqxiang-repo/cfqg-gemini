import json
import random
from pathlib import Path

from .config import config_hash, resolve_path
from .graph_store import GraphStore
from .llm_client import LLMClient
from .logging import TraceRecorder
from .pipeline import postprocess
from .prompts import PromptLibrary
from .registry import Registry
from .utils import read_json, write_json, write_jsonl


def reconstruct(run_directory, step):
    if step < 0:
        raise ValueError("step must be nonnegative")
    found, expected = None, 1
    path = Path(run_directory) / "events.jsonl"
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            event = json.loads(line)
            if event["event_type"] == "initial_state" and step == 0:
                found = event["state"]
            if event["event_type"] == "step_completed":
                if event["step"] != expected:
                    raise ValueError("Nonconsecutive step log")
                expected += 1
                if event["step"] == step:
                    found = event["state_after"]
                    break
    if found is None:
        raise ValueError(f"Prefix {step} does not exist in this actual search trajectory")
    if found["step"] != step or found["expansion_calls"] != step or len(found["attempted_actions"]) != step:
        raise ValueError("Prefix budget/action inconsistency")
    checkpoint = Path(run_directory) / f"checkpoints/step_{step:02d}.json"
    if checkpoint.exists() and read_json(checkpoint) != found:
        raise ValueError("Event reconstruction does not match the saved checkpoint")
    return found


def nested_tuple(value):
    return tuple(nested_tuple(v) for v in value) if isinstance(value, list) else value


def replay_prefix(run_directory, step, cfg, output, run_postprocess=False, mock=False):
    run_directory, output = Path(run_directory), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Replay output is not empty: {output}")
    state = reconstruct(run_directory, step)
    manifest = read_json(run_directory / "run_manifest.json")
    graph = GraphStore.from_snapshot(state["graph"])
    if cfg["candidates"] != manifest["candidate_policy"]:
        raise ValueError("Replay candidate policy must match the original run")
    write_json(output / "state.json", state)
    write_jsonl(output / "candidates.jsonl", graph.candidates(cfg["candidates"]))
    if not run_postprocess:
        return {"step": step, "status": "reconstructed", "output": str(output)}
    if bool(manifest["mock"]) != mock:
        raise ValueError("Mock/real mode must match the source run")
    if config_hash(cfg) != manifest["config_hash"]:
        raise ValueError("Postprocessing configuration differs from source; use the same config for prefix comparison")
    registry = Registry(resolve_path(cfg, cfg["registry_path"]))
    prompts = PromptLibrary(resolve_path(cfg, cfg["prompts_path"]))
    if registry.hash != manifest["registry_hash"] or prompts.versions != manifest["prompt_versions"]:
        raise ValueError("Registry/prompts changed; prefix comparison requires the original assets")
    record = {"claim_id": manifest["claim_id"], "claim": manifest["original_claim"]}
    trace = TraceRecorder(output, record, cfg, manifest["seed"], registry, prompts, mock)
    trace.manifest.update(source_run=str(run_directory), prefix_step=step, historical_search_totals=state["cumulative_totals"])
    rng = random.Random()
    rng.setstate(nested_tuple(state["rng_state"]))
    llm = LLMClient(cfg, trace, mock)
    try:
        result = postprocess(record, graph, cfg, llm, prompts, trace, rng)
        # Keep historical search and newly charged postprocessing separate to prevent double counting.
        trace.finish(**result, cost_note="totals are new postprocessing calls only; historical_search_totals contains original prefix search cost")
    except Exception as exc:
        trace.finish("failed", error=f"{type(exc).__name__}: {exc}")
    return {"step": step, "status": trace.manifest["status"], "output": str(output)}
