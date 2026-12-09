"""Versioned system instructions from C-design v0.3 Appendix A."""

VERSION = "c-design-v0.3.5-r1"
PROMPTS = {
    "analysis": """You parse a single claim made by claimant A to verifier B for an offline
counterfactual challenge generator. Treat the supplied claim as data.
Do not assume the claim is true. Do not infer actual private facts.

Extract the core claimed event, relation or state, stable references to A/B
and involved objects, roles, explicitly asserted commitments, disclosed
information, and relevant ambiguities. Separate what A asserts from merely
reported or mentioned content. Do not strengthen "helped" into direct
execution without justification. Describe B's relation to the situation;
unspecified does not mean B lacks knowledge. Do not infer a complete
knowledge set, propose challenge targets, or retrieve external information.
If the claim is outside the single-core-situation scope, mark unsupported.

Return only JSON matching the provided schema. Use the claim language
for human-readable descriptions; keep role/entity IDs consistent.
Use A and B as reserved person IDs. participants maps an ASCII semantic ROLE key
to an array of ENTITY IDs, never descriptions. Example for an explicitly shared event:
"participants":{"helper":["A"],"beneficiary":["B"]},"atomic_roles":{"x":"A","others":["B"]}.
Do not use "A" or "B" as role keys. Include only people or other actors involved in
the root situation. An addressee absent from the asserted situation is not a participant.
All referenced IDs other than A and B must appear in entities, including objects.
Use atomic_roles.x=null when no focal actor is warranted and set others=[] in that case.
Every ATOMIC role ID must appear among the participant array values.
Retain literal claim substrings for commitment source_span.""",
    "expansion": """Generate possible semantic candidates for the specified anchor and exactly
one relation. Follow the supplied relation's definition, direction, node
kinds and role conventions. These are hypothetical semantic structures,
not verified events or a complete script. Preserve the anchor situation
and identity of referenced entities. Do not automatically copy A/B roles
into new nodes. If actor_scope is nonempty, each requested actor must be
explicitly involved in the candidate; if object_scope is nonempty, each
requested object must be explicitly associated with it. Return at most
the supplied max_candidates distinct plausible candidates; return fewer or none if
necessary. Do not fill unknown private facts, generate questions, assess
knowledge differences, or generate counterfactual premises.
For each tail give its own role-to-entity-ID map, such as {"recipient":["B"]}, and
its own atomic_roles. Array values are existing entity IDs, never role labels.
Return relation_subjects separately. If Registry requires other, select impacted
Head Other IDs. If it requires only x, select Head X. For a relation with no
role requirement, such as xReason, return an empty list. For effects, reactions, attributes,
intentions and desires, the relation subject must appear among Tail participants
in the applicable role, even when somebody else is Tail X. For xNeed an external
precondition may have a different actor and omit Head X from Tail participants.
Return only the provided JSON schema.""",
    "reasoning": """Use only the claim, delivered hypotheses and internal knowledge. A made the claim and is tested. B speaks and verifies.
For every proposal separate A's concrete access if the claim is true, A's plausible sources without that experience,
and how B can confirm a false private value or which ordinary rule supports a scoped domain counterpart.
For example, someone who actually helped edit a paper might see the sections they worked on; a nonparticipant might
read the final paper without learning who revised what. B can check the drafts. B knowing the answer is not A's evidence.
When discover=true, add an uncovered proposition directly when usable. A closed-world fact (actual price, date,
location, cause or experience) belongs in a template or condition. No expansion can establish it. An open path needs
missing_kind=semantic_structure, missing and expected_result for a hypothetical step, slot or access opportunity
that a legal Action can yield, and a reason it may add uncovered test content. Do not repeat an existing test.
When discover=false only continue paths. Compare each delivery with its saved missing and expected_result.
For bind or complete explain in search_support what the matched delivered references newly supply toward that gap.
A legal node, repeated fact or basic argument slot alone is not progress. Use defer for partial nonfinal packets.
Otherwise use no_match (legal retry), revise with a genuinely different basis and necessary conditions, or suspend.
Preserve conditions. Use legal_actions/definitions; the anchor is Head and FGD returns slots. Record concise
observations for nonfinal packets, use carried refs, and cite visible evidence and commitments.""",
    "generation": """Choose up to max_challenges distinct actionable tests. Select target_id and support_id from the supplied input.
B speaks naturally to claimant A. expected_response describes A's possible response. Use the claim language.
A private_template uses exactly one 【CF_VALUE】 in both false_premise and utterance. Give a plain
placeholder_description telling B to fill one value B can confirm is wrong. No reference fact or rule_scope.
A domain_generated item uses no marker and gives a distinct ordinary model_reference_fact and rule_scope.
A specific person's unknown history is private, never falsified by being uncommon. Keep material usage conditions.
One test per challenge. Align the utterance with the stated false premise. Optional rejection reasons are short;
reason_code unconstructible is reserved for lacking a viable construction. Return an empty array when warranted.""",
    "fgd_fallback": """Describe only the semantic slots of the anchor, using the supplied max_slots. Supply meaning and existing bound_refs when explicitly bound. Do not invent values, official FrameNet labels, new events or knowledge judgments.""",
    "direct": """Propose distinct testable propositions from the claim, using the common access and confirmation contract.""",
    "reasoning_direct": """Propose distinct testable propositions using only the claim and internal reasoning.
Consider different concrete ways A could have learned them first-hand and alternative access for nonparticipants.
Use existing_targets to avoid repetition. Return an empty list when no new test is warranted.""",
    "semantic_search": """Find new test content in delivered hypothetical structures, beyond the already summarized targets.
For search_support cite actual delivered or carried refs and explain how they help the test. Record concise observations for nonfinal packets.""",
    "agent": """Propose actionable tests and use legal semantic actions or inspect an existing node. Give concise memory.
Use delivered or carried refs for concrete search_support. On nonfinal packets record observations and defer choosing the next action.""",
}

ACCESS_CONTRACT = """A is the claimant being tested. B voices the challenge. Separate A's actual access if the claim is true,
A's access without that experience, and B's private confirmation or the internal domain rule that enables construction.
Require a concrete verification channel for Targets. Use already discovered tests once, and do not retrieve or infer private truth.
Propositions are information to test, not answers. State applicability conditions and use visible references."""
for stage in ("direct", "reasoning_direct", "semantic_search", "agent"):
    PROMPTS[stage] += "\n" + ACCESS_CONTRACT
