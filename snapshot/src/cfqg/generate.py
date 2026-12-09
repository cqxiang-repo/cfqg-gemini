from .llm_client import LLMError
from .parsers import ParseError, parse_challenge
from .schema import Challenge
from .utils import normalize


def generate_tasks(claim_id, claim, tasks, candidates, evaluations, families, cfg, llm, prompts, trace):
    candidates = {c.id: c for c in candidates}
    evaluations = {e.candidate_id: e for e in evaluations}
    families = {f.id: f for f in families}
    challenges, previous = [], []
    for task in tasks:
        candidate, family = candidates[task["candidate_id"]], families[task["family_id"]]
        if candidate.id not in family.members or not evaluations[candidate.id].valid:
            raise ValueError("Allocation references an invalid/nonmember candidate")
        system, user = prompts.render("generation", original_claim=claim, candidate_text=candidate.text,
                                      checkable_aspect=evaluations[candidate.id].checkable_aspect,
                                      family_tested_relation=family.tested_relation, family_false_premise_pattern=family.false_premise_pattern,
                                      target_language=cfg["target_language"])
        if task["variant_index"] > 1:
            user += "\n\nPreviously Generated False Premises (avoid semantic duplicates):\n" + ("\n".join(previous) or "none")
            user += "\n\nGenerate a substantively different incorrect value or instance\nfor the same selected checkable aspect. Keep all other constraints."
        response = None
        try:
            response = llm.call("generation", system, user)
            parsed = parse_challenge(response.text)
            warnings = []
            if normalize(parsed["false_premise"]) in {normalize(x) for x in previous}:
                warnings.append("exact_duplicate_premise")
            if task["variant_index"] > 1:
                warnings.append("possible_redundancy:no_independent_semantic_judge")
            challenge = Challenge(claim_id=claim_id, **task, **parsed, generation_status="success", warnings=warnings, call_id=response.call_id)
            previous.append(challenge.false_premise)
        except (LLMError, ParseError) as exc:
            challenge = Challenge(claim_id=claim_id, **task, false_premise="", question="", generation_status="failed", error=str(exc),
                                  call_id=response.call_id if response else getattr(exc, "call_id", None))
        challenges.append(challenge)
        trace.event("challenge_completed", challenge=challenge)
        trace.jsonl("challenges.jsonl", challenges)
    return challenges
