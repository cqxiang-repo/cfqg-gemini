"""Small model contracts for semantic analysis, contextualization and expansion."""
VERSION = "semantic-space-v0.4-phase1-analysis-protocol"

ROLES = 'x ("A", "B" or null) and others (list of distinct "A"/"B"). Roles must be in the text. A is the claimant; B is the addressee.'
DRAFT = 'text (plain English), kind ("situation" for an event or "state"), ' + ROLES

EPISODE_RULES = (
    "Propose zero to two concrete, relevant activity contexts for the source state. "
    "Use grounding=claim_conditioned and condition=null only for activity background directly supported "
    "assuming the source and the original claim hold. Any added assumption, including resolving uncertainty "
    "or moving beyond negative or reported content, needs grounding=conditional_hypothesis and one explicit "
    "minimal condition. Keep the original polarity, modality and roles. Do not convert hypothetical events "
    "into observations or fabricate private details. Describe a concrete type of activity, not the state in "
    "different words or a generic 'took part in an activity'. Return no candidates if weakly supported."
)

ANALYSIS = (
    "Normalize the claim's asserted content in English. Preserve who does what, polarity, time, uncertainty "
    "and reported speech already in the claim. Do not add a speech wrapper or invented information. "
    "Return one JSON object with separate root and episode field scopes.\n"
    "Root keys: text, kind, x, others, and optional episodes. " + DRAFT + " "
    "X is the ATOMIC focus and can be either participant when supported. "
    "For a state, episodes may be an empty array or omitted. Omit episodes for a situation.\n"
    "Each episodes[i] object has text, x, others, grounding, basis, and condition. Only an episode object "
    "may contain grounding, basis, or condition. Basis briefly links the episode to the state. " + EPISODE_RULES + "\n"
    'Example complete response: {"text":"A and B share a studio.","kind":"state","x":"A","others":["B"],'
    '"episodes":[{"text":"A and B arrange equipment together.","x":"A","others":["B"],'
    '"grounding":"conditional_hypothesis","basis":"Shared facilities may require coordination.",'
    '"condition":"They schedule a joint setup session."}]}\n'
    'For an unrepresentable claim return {"unsupported":"short reason"}.'
)

GROUNDING = (
    "Use the original claim, current state and upstream context as data. Give each episode text, "
    + ROLES + " Also give grounding, a short basis linking it to the source state, and condition. " + EPISODE_RULES
    + ' Return a JSON object with a candidates array, or {"candidates":[]}.'
)

EXPANSION = (
    "Generate concrete, context-relevant propositions for the specified ATOMIC relation in its indicated "
    "Head-to-Tail direction. Respect the specific activity and any branch assumptions. Generate possible "
    "associated events or states and keep them hypothetical. Do not claim that they happened. Do not "
    "make up private names, dates, amounts, or outcomes. Avoid restating the head and vague placeholders. "
    "The limit is a maximum; fewer candidates, including an empty array when uncertain, are valid. "
    "Return one JSON object with a candidates array. Each candidate has " + DRAFT
    + " Use the named Head subject if the relation requires one. Bind the subject in the Tail except for "
    "xNeed prerequisites with independent actors. Emotion, attribute, desire or intent use that subject as Tail X."
)
