"""Shared candidate packing and per-item challenge admission."""
from collections import Counter, defaultdict, deque
import re

from pydantic import ValidationError

from cfqg.utils import normalize
from .model import over_field_limit, pack
from .schema import ChallengeDraft, Generation, Rejection


MARKER = "【CF_VALUE】"
CJK = re.compile(r"[\u3400-\u9fff]")
B_RESPONSE = re.compile(r"(?i)^(?:B\s+(?:should|would|might|may|will|can)|(?:核验者\s*)?B\s*(?:应当|应该|会|可能|能够|可以)|核验者\s*(?:应当|应该|会|可能))")


def ordered_targets(targets):
    groups = defaultdict(deque)
    for target in targets.values():
        groups[(tuple(target["semantic_refs"]), target["origin"])].append(target)
    while groups:
        for key in list(groups):
            yield groups[key].popleft()
            if not groups[key]:
                del groups[key]


def target_packet(target, state):
    supports = []
    for support in target["supports"]:
        row = {key: support[key] for key in ("id", "claimant_access_if_true",
               "claimant_access_without_experience", "verifier_confirmation", "counterfactual_strategy")}
        row["conditions"] = [state.conditions[c]["text"] for c in support["condition_ids"]]
        supports.append(row)
    return {**{key: target[key] for key in ("id", "proposition_schema", "construction_mode", "verification_scope")},
            "supports": supports}


def fit_targets(config, trace, ledger, state):
    admitted, omitted = [], []
    within_input = False
    data = {"claim": state.claim["original_claim"], "max_challenges": config.output.max_challenges,
            "targets": admitted}
    call = pack(config, "generation", Generation, data)
    for item in ordered_targets(state.targets):
        target = target_packet(item, state)
        # Keep each support integral. If a target has many supports, retain a complete
        # first support when the full set cannot fit and audit the omitted selections.
        for size in dict.fromkeys((len(target["supports"]), 1)):
            admitted.append(dict(target, supports=target["supports"][:size]))
            candidate = pack(config, "generation", Generation, data)
            fits = candidate.input_tokens <= config.budget.generation_max_input
            within_input |= fits
            if fits and ledger.can(candidate):
                call = candidate
                if size < len(target["supports"]):
                    trace.event("input_truncated", stage="generation", target_id=item["id"],
                                omitted_support_ids=[s["id"] for s in target["supports"][size:]])
                break
            admitted.pop()
        else:
            omitted.append(item["id"])
    if omitted:
        trace.event("input_truncated", stage="generation", omitted_target_ids=omitted)
        for target_id in omitted:
            state.targets[target_id]["generation_reason"] = "generation input truncated"
    return call, admitted, within_input


def markers(text):
    return re.sub(r"【\s*CF_VALUE\s*】", MARKER, text, flags=re.IGNORECASE)


def admit(item, target, support, original, number):
    chinese = bool(CJK.search(original))
    if re.match(r"(?i)^(?:as (?:the )?claimant A|I, claimant A|(?:我作为|我是)声明者\s*A)", item.utterance):
        raise ValueError("utterance assigns speech to claimant A instead of verifier B")
    if B_RESPONSE.search(item.expected_response):
        raise ValueError("expected_response assigns the answer to verifier B instead of claimant A")
    if chinese and any(not CJK.search(text) for text in
                       (item.false_premise, item.utterance, item.expected_response)):
        raise ValueError("challenge or response does not follow the claim language")
    if not chinese and any(CJK.search(text) for text in (item.utterance, item.expected_response)):
        raise ValueError("challenge or response does not follow the claim language")
    conditions = [*support["conditions"], *item.usage_conditions]
    mode = target["construction_mode"]
    premise, utterance = markers(item.false_premise), markers(item.utterance)
    if mode == "private_template":
        description = item.placeholder_description
        if not description or re.search(r"[【】]", description) or item.model_reference_fact or item.rule_scope:
            raise ValueError("private template requires a single filling explanation and no domain reference")
        if not all(text.count(MARKER) == text.count("【") == text.count("】") == 1 for text in (premise, utterance)):
            raise ValueError("private template requires exactly one matching CF_VALUE per field")
        if re.search(r"填写(?:一个)?(?:实际|真实|正确)(?!.*(?:以外|之外|不符|不同|相反))|(?i:fill in (?:the )?(?:actual|true|correct) (?:value|answer))",
                     description):
            raise ValueError("placeholder asks for the actual value instead of a confirmed false value")
        label = "【" + description + "】"
        premise, utterance = premise.replace(MARKER, label), utterance.replace(MARKER, label)
        conditions.append("B 使用前须确认填入的值在适用情境中为假。" if chinese else
                          "B must confirm that the supplied value is false in the applicable situation.")
        truth = "requires_user_confirmation"
    else:
        reference = item.model_reference_fact
        if (not reference or not item.rule_scope or item.placeholder_description or
                re.search(r"[【】]", premise + utterance) or normalize(premise) == normalize(reference)):
            raise ValueError("domain challenge requires a distinct counterfactual, ordinary rule and explicit scope")
        if re.match(r"(?i)^(?:I\s+(?:remember|saw|paid|bought|checked)|B\s+(?:remembers|paid|bought)|(?:我|B)\s*(?:当时|实际|亲眼|记得|确实|之前))",
                    reference):
            raise ValueError("domain reference asserts a private episode rather than a general rule")
        conditions.append(item.rule_scope)
        truth = "model_assumed_false"
    return dict(item.model_dump(), id=f"Q{number}", mode=mode, truth_status=truth, speaker="B",
                response_actor="A", false_premise=premise, utterance=utterance,
                usage_conditions=list(dict.fromkeys(conditions)))


def generate(config, trace, ledger, state):
    call, admitted, within_input = fit_targets(config, trace, ledger, state)
    stats = Counter()
    trace.event("generation_input", targets=[{"id": t["id"], "support_ids": [s["id"] for s in t["supports"]]}
                                             for t in admitted])
    if not admitted:
        status = "generation_budget_exhausted" if within_input else "input_budget"
        trace.event("generation_committed", challenges=[], rejected=[], status=status, outcomes={})
        return [], status
    draft, _, status = ledger.ask(call, Generation)
    if draft is None:
        trace.event("generation_committed", challenges=[], rejected=[], status=status,
                    outcomes={"whole_response_invalid": int(status == "invalid")})
        return [], f"generation_{status}"

    eligible = {item["id"]: item for item in admitted}
    used, rejected, challenges, rejected_ids = set(), [], [], set()
    for index, row in enumerate(draft.challenges):
        try:
            item = ChallengeDraft.model_validate(row)
        except ValidationError as exc:
            stats["schema_item_invalid"] += 1
            trace.reject("generation", exc, outcome="schema_item_invalid", item_index=index)
            continue
        try:
            if over_field_limit(item.model_dump(), config.output.max_field_chars):
                raise ValueError("challenge text exceeds the configured field limit")
            target = eligible.get(item.target_id)
            if not target or item.target_id in used:
                raise ValueError("unknown, omitted or repeated target")
            if len(challenges) >= config.output.max_challenges:
                raise ValueError("challenge cap exceeded")
            support = next((s for s in target["supports"] if s["id"] == item.support_id), None)
            if support is None:
                raise ValueError("support ID was not provided for the target")
            challenge = admit(item, target, support, state.claim["original_claim"], len(challenges) + 1)
            persisted = next(s for s in state.targets[item.target_id]["supports"] if s["id"] == item.support_id)
            challenge["provenance"] = persisted["provenance"]
            challenges.append(challenge)
            used.add(item.target_id)
        except ValueError as exc:
            stats["program_item_rejected"] += 1
            trace.reject("generation", exc, outcome="program_item_rejected", item_index=index,
                         target_id=item.target_id)
    for index, row in enumerate(draft.rejected):
        try:
            item = Rejection.model_validate(row)
        except ValidationError as exc:
            stats["ancillary_invalid"] += 1
            trace.reject("generation", exc, outcome="ancillary_invalid", rejection_index=index)
            continue
        if item.target_id not in eligible or item.target_id in used or item.target_id in rejected_ids:
            stats["ancillary_invalid"] += 1
            trace.reject("generation", "invalid rejection target ID", outcome="ancillary_invalid",
                         target_id=item.target_id)
            continue
        reason = item.reason.strip() or "model declined"
        brief = reason if len(reason) <= 300 else reason[:299] + "…"
        stats["model_rejected"] += 1
        stats["model_unconstructible"] += int(item.reason_code == "unconstructible")
        if brief != reason:
            stats["rejection_reason_truncated"] += 1
            trace.event("generation_rejection_reason", target_id=item.target_id, full_reason=reason)
        rejected.append(dict(target_id=item.target_id, reason=brief, reason_code=item.reason_code))
        rejected_ids.add(item.target_id)
    rejected.extend({"target_id": tid, "reason": "not selected"} for tid in sorted(eligible.keys() - used - rejected_ids))
    for item in rejected:
        state.targets[item["target_id"]]["generation_reason"] = item["reason"]
    stats["accepted"] = len(challenges)
    hard_error = stats["schema_item_invalid"] or stats["program_item_rejected"]
    status = "generation_complete" if challenges else "generation_invalid" if hard_error else "no_valid_challenges"
    trace.event("generation_committed", challenges=challenges, rejected=rejected, status=status, outcomes=dict(stats))
    return challenges, status
