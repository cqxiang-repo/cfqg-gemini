"""Check explicit grammatical cues without assuming general entailment."""
import re

from .schema import names


SPEECH = re.compile(r"\bA (?:claims?|asserts?|says?|reports?)\b", re.I)
HEARD = re.compile(r"听说|(?:^|\b)(?:heard|hears?|have heard|has heard)\b", re.I)
NEGATION = re.compile(r"\b(?:not|never|no|cannot)\b|n['’]t\b|不是|并非|没有|没曾|从未|不曾|未曾|不再", re.I)
UNCERTAINTY = re.compile(r"\b(?:possibly|perhaps|maybe|may|might|uncertain|probably|could have)\b|可能|也许|或许|大概|不确定", re.I)


def qualified_state(text):
    return any(pattern.search(text) for pattern in (HEARD, NEGATION, UNCERTAINTY))


def validate_root(claim, draft):
    if re.match(r"^(?:我|I\b|my\b)", claim, re.I) and "A" not in names(draft.text):
        raise ValueError("first-person claimant must remain A")
    if re.match(r"^(?:我(?!的)|I\b)", claim, re.I) and re.match(r"^B\b", draft.text):
        raise ValueError("normalize a first-person subject with A as subject")
    if re.match(r"^(?:我(?:曾)?(?:帮|协助)|(?:A|I) (?:helped|assisted|contributed)\b)", claim, re.I) and not re.search(
        r"\b(?:help\w*|assist\w*|contribut\w*)\b", draft.text, re.I
    ):
        raise ValueError("root must preserve the limited assistance in the claim")
    if re.search(r"你|\b(?:you|your)\b", claim, re.I) and "B" not in names(draft.text):
        raise ValueError("addressed participant must remain B")
    if SPEECH.search(draft.text) and not re.match(r"^(?:我(?:说|声称|主张|报告)|I (?:say|said|claim|assert|report)\b)", claim, re.I):
        raise ValueError("root adds an outer speech act")
    if HEARD.search(claim) and not (draft.kind == "situation"
            and re.match(r"^A (?:only |just |previously )?(?:heard|hears|has heard|learned)\b", draft.text, re.I)):
        raise ValueError("root must preserve the claimant's hearsay event")
    if NEGATION.search(claim) and not NEGATION.search(draft.text):
        raise ValueError("root loses explicit claim negation")
    if UNCERTAINTY.search(claim) and not UNCERTAINTY.search(draft.text):
        raise ValueError("root loses explicit claim uncertainty")
