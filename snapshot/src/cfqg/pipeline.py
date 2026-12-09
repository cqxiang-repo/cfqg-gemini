import random

from .allocate import allocate_k
from .config import resolve_path
from .families import global_cluster
from .feasibility import evaluate_in_batches
from .generate import generate_tasks
from .graph_store import GraphStore
from .initialize import initialize_claim
from .llm_client import LLMClient
from .logging import TraceRecorder
from .prompts import PromptLibrary
from .registry import Registry
from .search import search_claim


def postprocess(claim_record, graph, cfg, llm, prompts, trace, rng):
    candidates = graph.candidates(cfg["candidates"])
    trace.jsonl("candidates.jsonl", candidates)
    evaluations = evaluate_in_batches(claim_record["claim"], candidates, cfg, llm, prompts, trace)
    families = global_cluster(claim_record["claim"], candidates, evaluations, cfg, llm, prompts, trace)
    tasks = allocate_k(families, candidates, cfg["generation"]["target_k"], rng)
    trace.dump("allocations.json", tasks)
    trace.event("allocation_completed", tasks=tasks, rng_state=rng.getstate())
    challenges = generate_tasks(claim_record["claim_id"], claim_record["claim"], tasks, candidates, evaluations, families, cfg, llm, prompts, trace)
    if not tasks:
        trace.jsonl("challenges.jsonl", [])
    succeeded = sum(c.generation_status == "success" for c in challenges)
    status = "no_feasible_family" if not families else "success" if succeeded == len(tasks) else "partial" if succeeded else "failed"
    return {"status": status, "candidate_count": len(candidates), "valid_candidate_count": sum(e.valid for e in evaluations),
            "family_count": len(families), "planned_challenges": len(tasks), "successful_challenges": succeeded,
            "failed_challenges": len(tasks) - succeeded}


def run_claim(claim_record, cfg, directory, seed, mock=False, client_factory=None):
    registry = Registry(resolve_path(cfg, cfg["registry_path"]))
    prompts = PromptLibrary(resolve_path(cfg, cfg["prompts_path"]))
    trace = TraceRecorder(directory, claim_record, cfg, seed, registry, prompts, mock)
    llm = client_factory(cfg, trace, mock) if client_factory else LLMClient(cfg, trace, mock)
    graph, rng = GraphStore(), random.Random(seed)
    stage = "initialization"
    try:
        initialize_claim(claim_record["claim"], graph, llm, prompts, trace)
        stage = "search"
        state, stop_reason = search_claim(claim_record["claim"], graph, cfg, registry, llm, prompts, trace, rng)
        stage = "postprocessing"
        result = postprocess(claim_record, graph, cfg, llm, prompts, trace, rng)
        result.update(completed_steps=state["step"], search_stop_reason=stop_reason)
        result["decomposition_failures"] = sum(n.decomposition_status == "failed" for n in graph.nodes.values())
        trace.finish(**result)
    except KeyboardInterrupt:
        trace.dump("graph_at_failure.json", graph.snapshot())
        trace.finish("interrupted", failed_stage=stage, error="Interrupted by user; resume preserves this attempt")
        raise
    except Exception as exc:
        error = trace.scrub(f"{type(exc).__name__}: {exc}")
        trace.event("pipeline_failed", stage=stage, error=error)
        trace.dump("graph_at_failure.json", graph.snapshot())
        trace.finish("failed", failed_stage=stage, error=error)
    return trace.manifest
