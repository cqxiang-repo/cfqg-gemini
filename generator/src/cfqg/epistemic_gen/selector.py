import re
from dataclasses import dataclass
from itertools import zip_longest
from unicodedata import name, normalize

from .schema import (
    MECHANISMS, TYPE1, AnchorItem, CandidateLogicDraft, ClaimAspect, PackagedUtteranceDraft, Stage1ADraft,
    allowed_source_framings, scenario_count_bounds,
)


def normalized(text: str) -> str:
    return " ".join(normalize("NFKC", text).casefold().split()).rstrip(" 。.!！?？")


# The guards below compare explicit time values and grammatical markers of the same activity.
NUMBERED_TIME = (
    r"(?<![0-9一二三四五六七八九十])([1-9]|1[0-2]|十[一二]?|[一二三四五六七八九])[年学]级",
    r"([初高大][一二三四1-4])",
    r"(?<![0-9])([12][0-9]{3})年",
    r"(?<![0-9])(1[0-2]|[1-9])月份?",
)
TIME_PATTERNS = tuple(re.compile(pattern) for pattern in NUMBERED_TIME)
EXPLICIT_TIME = re.compile(
    r"(?:今[天晚]|昨天|昨晚|前天|去年|前年|今年|那[天晚夜次]|当[天晚夜时]|全程|整[天晚年]|全年|"
    + "|".join(NUMBERED_TIME) + ")"
)
EXPLICIT_PARTICIPATION = re.compile(r"(?:自己|亲自|独自|单独|一个人|一起|一同|共同|每天|每日|天天)")
DAILY = r"(?:每天|每日|天天)"
CONTINUOUS = r"(?:全程|始终|一直)"
TOGETHER = r"(?:一起|一同|共同)"
NEGATION = r"(?:并不是|并非|不是|没有|不再|并未)"
QUOTES = "「」『』“”‘’\"'"
QUOTED_MODIFIER_DENIAL = re.compile(rf"{NEGATION}\s*[{QUOTES}](一直|一起)[{QUOTES}]")
QUOTES_AND_SPACE = rf"\s*[{QUOTES}]*\s*"
CLAUSE_BREAK = re.compile(r"[，,。.;；！!？?]")
CLAUSE_TAIL = rf"{QUOTES_AND_SPACE}(?:都)?{TOGETHER}?(?P<activity>[^，,。.;；！!？?]+)"
JOINT_SUBJECT = r"(?:我和你|你和我|你我|我们|咱们|咱俩|我俩|双方|两人)"
CLAUSE_SUBJECT = re.compile(rf"^\s*(?:(?P<joint>{JOINT_SUBJECT})|(?P<other>[ab](?![a-z])|[我你他她](?:们)?))")
WEEKDAY = r"[一二三四五六日天]"
INFREQUENT = (
    r"每周(?:只|仅|只有)?(?:[一二两三四五六1-6]天|" + WEEKDAY
    + r"(?:[和、及与]周?" + WEEKDAY + r")*)|只有部分日子|并不总是"
)
SELF_ACTION = re.compile(r"自己|独自|一个人|亲自")
PROXY_ACTION = re.compile(r"(?:由|请|委托|授权)[^，,。！？?]{0,12}(?:代办|代为|代签|代替)")
SELF_ABSENCE = re.compile(r"(?:本人|自己|a)?\s*(?:并未|没有|未|没)\s*(?:直接|亲自)?\s*(?:参与|到场|去现场|出面)")
CHINESE_DIGITS = str.maketrans("一二三四五六七八九", "123456789")
SCENARIO_ARTIFACT = re.compile(r"script_scenes|holistic_slots|unresolved_gaps|latent_scenarios|[a-z0-9_]{25,}")
ANCHOR_TIME_VALUE = re.compile(r"(?:" + EXPLICIT_TIME.pattern + "|" + DAILY + "|" + CONTINUOUS + ")")
PREMISE_DIALOGUE = re.compile(
    r"^\s*[「“'\"]?\s*(?:(?:[ab]|声明[者人]|核验[者人])"
    r"(?:\s*[（(][^）)]*[）)])?\s*(?:顺势\s*)?(?:[:：]|声称|表示|称|说道|说(?!话)|提到|提出|问|接话|回应)"
    r"|(?:我记得|还记得|记得|听说))",
    re.IGNORECASE,
)


def locked_claim_gaps(claim: str) -> frozenset[str]:
    locks = set()
    if EXPLICIT_TIME.search(claim):
        locks.add("time_span")
    if EXPLICIT_PARTICIPATION.search(claim):
        locks.add("participation_boundary")
    return frozenset(locks)


def time_values(pattern: re.Pattern, text: str) -> set[str]:
    values = {value.translate(CHINESE_DIGITS) for value in pattern.findall(text)}
    return {"10" if value == "十" else value.replace("十", "1") for value in values}


def clause_subject(text: str, offset: int) -> str | None:
    match = CLAUSE_SUBJECT.match(CLAUSE_BREAK.split(text[:offset])[-1])
    if match:
        return "joint" if match["joint"] else match["other"]
    return None


def marked_activities(text: str, markers: str) -> set[tuple[str, str | None]]:
    activities = set()
    for match in re.finditer(markers + CLAUSE_TAIL, text):
        if match.groupdict().get("negated"):
            continue
        activity = match["activity"].strip(QUOTES + " ").rstrip("的了").rstrip(QUOTES + " ")
        if activity:
            activities.add((activity, clause_subject(text, match.start())))
    return activities


def contradicts_claim(claim: str, text: str) -> bool:
    claim, text = normalized(claim), normalized(text)
    for marker in QUOTED_MODIFIER_DENIAL.findall(text):
        mentions = re.finditer(rf"(?P<negated>{NEGATION}{QUOTES_AND_SPACE})?{marker}", claim)
        if any(not mention["negated"] for mention in mentions):
            return True
    for pattern in TIME_PATTERNS:
        stated = time_values(pattern, claim)
        if len(stated) == 1:
            offered = time_values(pattern, text)
            if offered and stated.isdisjoint(offered):
                return True
    if SELF_ACTION.search(claim) and PROXY_ACTION.search(text) and SELF_ABSENCE.search(text):
        return True

    for modifier, alternative in ((DAILY, INFREQUENT), (CONTINUOUS, ""), (TOGETHER, r"轮流|各自|分开")):
        prefix = NEGATION + QUOTES_AND_SPACE
        stated = marked_activities(claim, rf"(?P<negated>{prefix})?{modifier}")
        negated = prefix + modifier
        opposed = marked_activities(text, rf"(?:{negated}|{alternative})" if alternative else negated)
        if any(
            left == right and (a is None or b is None or a == b)
            for left, a in stated for right, b in opposed
        ):
            return True
    return False


def premise_signature(text: str) -> tuple[str, set[str]]:
    compact = re.sub(r"[\W_]", "", normalized(text))
    return compact, {compact[i:i + 2] for i in range(len(compact) - 1)}


def duplicate_premise(candidate: tuple[str, set[str]], accepted: tuple[str, set[str]]) -> bool:
    text, bigrams = candidate
    prior, prior_bigrams = accepted
    if text == prior:
        return True
    short, long = sorted((text, prior), key=len)
    return (len(short) >= 10 and short in long
            or 100 * len(bigrams & prior_bigrams) > 55 * len(bigrams | prior_bigrams))


def allowed_mechanisms(instance_access: bool) -> tuple[str, ...]:
    return MECHANISMS if instance_access else MECHANISMS[1:]


def align_scenarios(draft: Stage1ADraft) -> list[str] | str:
    if draft.scope_check != "in_scope":
        if draft.unresolved_gaps or draft.latent_scenarios or draft.holistic_slots is not None or draft.script_scenes:
            return "ERR_SCOPE_STRUCTURE"
        return []
    if draft.holistic_slots is None:
        return "ERR_SCOPE_STRUCTURE"
    gaps = set(draft.unresolved_gaps)
    if draft.claim_aspect == "ongoing_present" and "time_span" in gaps:
        return "ERR_LOCKED_GAP"
    if len(gaps) != len(draft.unresolved_gaps):
        return "ERR_DUPLICATE_GAP"
    minimum, maximum = scenario_count_bounds(len(gaps))
    if not minimum <= len(draft.latent_scenarios) <= maximum:
        return "ERR_SCENARIO_COUNT"
    scenarios = [normalized(value) for value in draft.latent_scenarios]
    if not all(scenarios):
        return "ERR_EMPTY_SCENARIO"
    if any(SCENARIO_ARTIFACT.search(scenario) for scenario in scenarios):
        return "ERR_MALFORMED_SCENARIO"
    if len(set(scenarios)) != len(scenarios):
        return "ERR_DUPLICATE_SCENARIO"
    return draft.latent_scenarios


PLACEHOLDER_ANCHORS = frozenset({
    "a", "b", "我", "你", "他", "她", "它", "我们", "你们", "他们", "她们", "它们",
    "本人", "对方", "声明者", "核验者", "声明人", "核验人",
})


SELF_ROLE_ANCHOR = re.compile(r"(?:[\s（(][ab]|^(?:声明|核验)[者人]\s*[ab]?)[）)]?$")


def flatten_anchors(draft: Stage1ADraft, claim: str = "", context: str = "") -> list[AnchorItem]:
    items = []
    source_text = normalized(f"{claim} {context}")
    norm_scenarios = [normalized(scenario) for scenario in draft.latent_scenarios]
    if draft.holistic_slots is not None:
        for dimension, values in draft.holistic_slots:
            items.extend(("L0_holistic", None, dimension, detail) for detail in values)

    scene_items = []
    for scene in draft.script_scenes:
        by_dimension = zip_longest(scene.rules, scene.props, scene.roles)
        scene_items.append([
            ("L1_script_phase", scene.scene_name, dimension, detail)
            for row in by_dimension
            for dimension, detail in zip(("rules", "props", "roles"), row)
            if detail
        ])
    for row in zip_longest(*scene_items):
        items.extend(item for item in row if item is not None)

    seen, anchors = set(), []
    fallback = None
    for layer, scene, dimension, detail in items:
        content = normalized(detail)
        key = (layer, normalized(scene or ""), dimension, content)
        if not content or content in PLACEHOLDER_ANCHORS or SELF_ROLE_ANCHOR.search(content) or key in seen:
            continue
        anchor = AnchorItem(
            anchor_id=f"A{len(anchors) + 1}", anchor_layer=layer, scene_name=scene,
            index_dimension=dimension, detail=detail.strip(),
        )
        fixed_time = (
            dimension in {"time", "causality"} and content in source_text and ANCHOR_TIME_VALUE.fullmatch(content)
        )
        branch_only = False
        if layer == "L0_holistic" and len(norm_scenarios) >= 2 and content not in source_text:
            hits = sum(content in scenario for scenario in norm_scenarios)
            branch_only = 0 < hits < len(norm_scenarios)
        if fixed_time or branch_only:
            if fallback is None:
                fallback = anchor
            continue
        seen.add(key)
        anchors.append(anchor)
        if len(anchors) == 15:
            break
    if not anchors and fallback is not None:
        anchors.append(fallback)
    return anchors


def compute_pareto_tier(item: CandidateLogicDraft) -> int:
    return 1 + (item.encoding_interaction == "passive_background") + (item.precision_required == "verbatim_exact")


def passes_scenario_gate(n_strong: int, n_partial: int, n_blind: int, s_count: int) -> bool:
    if s_count == 1:
        return n_blind == 0
    if s_count == 2:
        return n_blind == 0 or (n_blind == 1 and n_strong == 1)
    return n_strong + n_partial >= 2


@dataclass(frozen=True)
class RankedLogic:
    candidate_id: str
    anchor: AnchorItem
    logic: CandidateLogicDraft
    tier: int
    strong: int
    partial: int

    @property
    def rank_key(self) -> tuple[int, int, int, int]:
        return (self.tier, -(self.strong + self.partial), -self.strong, int(self.anchor.anchor_id[1:]))

    @property
    def diversity_keys(self) -> tuple:
        return (self.anchor.anchor_id, self.anchor.group, self.anchor.index_dimension, self.logic.mechanism)


def screen_logic(item: CandidateLogicDraft, anchors: dict[str, AnchorItem],
                 instance_access: bool, scenario_count: int, candidate_id: str,
                 claim_aspect: ClaimAspect = "completed_past") -> RankedLogic | str:
    if item.anchor_id not in anchors or item.mechanism not in allowed_mechanisms(instance_access):
        return "ERR_ILLEGAL_MECHANISM"
    audits = item.scenario_audits
    if sorted(a.scenario_index for a in audits) != list(range(scenario_count)) or any(
        (a.observability == "blind") != (a.refutation_path == "none") for a in audits
    ):
        return "ERR_AUDIT_INCONSISTENT"
    if normalized(item.assumed_baseline) == normalized(item.false_premise):
        return "ERR_BASELINE_EQUALS_PREMISE"
    if (
        not item.b_has_natural_dialogue_source
        or item.b_source_framing not in allowed_source_framings(instance_access, claim_aspect)
    ):
        return "ERR_IMPLAUSIBLE_PROVENANCE"
    if item.outsider_can_falsify_from_commonsense:
        return "ERR_OUTSIDER_TRANSPARENT"
    if not item.b_can_adjudicate_denial_or_acceptance:
        return "ERR_UNCLOSED_SOLO_GUESS"
    tier = compute_pareto_tier(item)
    if tier == 3:
        return "ERR_FRAGILE_MEMORY_TIER3"
    strong = sum(a.observability == "strong" for a in audits)
    partial = sum(a.observability == "partial" for a in audits)
    if not passes_scenario_gate(strong, partial, scenario_count - strong - partial, scenario_count):
        return "ERR_SCENARIO_BLINDNESS"
    return RankedLogic(candidate_id, anchors[item.anchor_id], item, tier, strong, partial)


def select_portfolio(logics: list[RankedLogic], limit: int) -> list[RankedLogic]:
    remaining = sorted(logics, key=lambda row: row.rank_key)
    used: list[set] = [set() for _ in range(4)]
    selected = []
    while remaining and len(selected) < limit:
        best = min(remaining, key=lambda row: tuple(
            value in seen for value, seen in zip(row.diversity_keys, used)
        ))
        selected.append(best)
        remaining.remove(best)
        for value, seen in zip(best.diversity_keys, used):
            seen.add(value)
    return selected


PRESCRIPTIONS = {
    "ERR_BASELINE_EQUALS_PREMISE": (
        "assumed_baseline 必须填写与 false_premise 不同的真实基准或客观规程，严禁将真基准与假前提写成相同内容。"
    ),
    "ERR_UNCLOSED_SOLO_GUESS": "避免猜测私人实例属性，改用客观规程或可判别的显著异常。",
    "ERR_IMPLAUSIBLE_PROVENANCE": (
        "仅使用 B 以当前对话身份合乎常理可获知或听闻的前提（无访问权时限公共/邻接外溢事件或同类经验类比），"
        "且仅凭当场对话即可核验，不得假设事后实地勘查、调监控或查内部后台。"
    ),
    "ERR_OUTSIDER_TRANSPARENT": (
        "外行并不知道本例真值与深层专业规程；请改用外行听起来合乎生活常理、容易信以为真的"
        "同类别常规实例、公共偶发事件或常见流程误区，并将此类非荒谬前提的 outsider_can_falsify_from_commonsense 标为 false。"
    ),
    "ERR_FRAGILE_MEMORY_TIER3": "改用整体核心锚点或必须主动操作的器物，避免精确琐碎细节。",
    "ERR_SCENARIO_BLINDNESS": (
        "上一批假前提绑定了单一假设情境的特定时间或渠道分支，导致在其余情境下为 blind；"
        "请改用所有情境均必经的通用环节、共享核心锚点或跨渠道通用规程，"
        "且不要在 false_premise 中限定单一情境分支的假设日期或特定渠道。"
    ),
    "ERR_AUDIT_INCONSISTENT": "为每个情境逐一填审计，blind 与 none 必须同时出现。",
    "ERR_ILLEGAL_MECHANISM": "只使用输入中仍可用的锚点及允许机制。",
    "ERR_DUPLICATE_PREMISE": "挑选未提过的事件、实例属性或规程，避免换说法复述已接纳的事实。",
    "ERR_PREMISE_DIALOGUE": (
        "false_premise 只写 B 准备在接话中预设的单一客观延伸事实陈述，"
        "严禁写成‘A 声称/表示……’的角色倒置句，也不带角色台词或引语前缀。"
    ),
    "ERR_CONTRADICTS_CLAIM": "保留声明已明说的时间、频率和状态，只补充未指定的可核验细节。",
}

REPAIR_GUIDES: dict[str, str] = {
    "ERR_INVALID_DRAFT": "按当前 Schema 补齐必填字段，使用规定的字段类型和枚举值。",
    "ERR_MISSING_EXPRESSION": "为该候选 ID 补写一条接话，填齐规定字段。",
    "ERR_STANCE_VIOLATION": (
        "删去“我记得”“我印象里”“我怎么记得”“咱们”等直接记忆措辞。"
        "按 b_source_framing 用“听说……”或“我朋友之前办同类事项时……”引入，再落回 A 那次的情况。"
    ),
    "ERR_ROLE_REVERSAL": "保持 B 的身份，只说 B 能感知的信息，删掉越权的内部信息和无依据的前文归因。",
    "ERR_INTERROGATIVE_TONE": "先自然预设假前提，删掉考校或二选一。需要追问时改问假前提带来的具体影响。",
    "ERR_QUADRANT_FORM": "使追问和象限一致。独立接话标无衍生追问，有下游追问时选择相应象限并标真。",
    "ERR_FALSE_PREMISE_DRIFT": "单独正面表达假前提，删去否定、反诘及真基准对比。把真实声明者的回应写为纠正或否定 B。",
    "ERR_CONTRADICTS_CLAIM": "保留原声明明说的时间、参与、频率和状态，删掉任何反转原声明的结论。",
    "ERR_INVALID_SPAN": "Type I 把台词里实际承载假值的非空字面片段原样填入槽位，其他机制将槽位置空为 null。",
    "ERR_SPAN_ECHOES_CLAIM": "用假前提给定的新值接话，槽位填台词实际说出的新值，避免复述原声明中的值。",
    "ERR_LANGUAGE_MISMATCH": "将话语改为与原声明相同的语言和书写系统。",
    "ERR_DUPLICATE_UTTERANCE": "换一种口语表达，保留本候选的假前提及其极性。",
}


REPORTED_OR_OWN = (
    r"(?:听说|听人说|有人说|读到|看新闻说|看报道说|从.{0,10}得知"
    r"|我(?:的)?(?:朋友|同事|亲友|亲戚|家人|表哥|表姐|兄弟|姐妹|邻居)|我(?:自己|本人|以前|之前|曾经|也))"
)
HEDGING = r"(?:(?:好像|似乎|大概)\s*)?"
MEMORY = r"(?:我(?:还|怎么)?记得|还记得|我印象(?:里|中))[\s，,：:]*" + HEDGING
EVENT_TIME = r"(?:当[时年晚天]|那[晚天次夜年]|那时候|那段时间)"
WITNESSED = re.compile(
    MEMORY + r"(?:你|您|咱[们俩]|我[们俩]|"
    + EVENT_TIME + r"(?![\s，,]*" + HEDGING + REPORTED_OR_OWN + r"))"
    + r"|我" + EVENT_TIME + r"(?:也|就)?(?:在场|跟你|和你|陪你|看到|听见|亲眼)"
    r"|(?:咱们|我们)(?:当年|那[晚天次]|当时|俩)[^，。！？]{0,14}(?:一起|共同|都在|亲眼|经历过|用的)"
    r"|\b(?:i (?:was (?:there|with you|in the room)|saw|witnessed)|(?:i remember|remember when) (?:we|you)|we (?:both|were there))\b",
    re.IGNORECASE,
)
DIRECT = re.compile(
    r"叫什么(?:名字)?|是(?:多少|谁|哪一家|哪里)|你确定.{0,20}(?:吗|么|[？?])"
    r"|(?:对吗|对不对|是不是这样|是吗)[？?]\s*$"
    r"|\b(?:what (?:was|is) the (?:name|number)|how many exactly|is that right)\b", re.IGNORECASE,
)
CHOICE = re.compile(
    r"[^，。；！？?]+还是(?!说|挺|蛮|比较|有点|很|得|算)[^，。；！？?]+[？?]\s*$"
    r"|\b(?:is|was|were|did|do|are)\b[^,!?]+\bor\b[^,!?]+\?\s*$", re.IGNORECASE,
)
EXPLICIT_CHOICE = re.compile(r"^\s*(?:到底|究竟)?(?:是|用)[^，,。！？?]+还是[^，,。！？?]+[？?]\s*$")
DIRECT_QUIZ = re.compile(r"^[^，,。！？?]*叫什么(?:名字)?[？?]\s*$")
CONFIRMATION_TAG = re.compile(r"(?:对吗|对不对|是不是这样|是吗)[？?]\s*$")
SELF_BACKEND = re.compile(r"我(?:这边|这儿|们这边|个人|账户)?的?(?:系统)?后台")
ATTRIBUTED_REPORT = re.compile(r"你(?:刚才|刚刚)?报的")


def expression_signals(utterance: str) -> list[str]:
    return [
        signal for pattern, signal in ((DIRECT, "DIRECT_WORDING"), (CHOICE, "POSSIBLE_CHOICE"))
        if pattern.search(utterance)
    ]


def language_script(text: str) -> str:
    scripts = [name(char, "").split(" ", 1)[0] for char in text if char.isalpha()]
    for script in ("HIRAGANA", "KATAKANA", "HANGUL"):
        if script in scripts:
            return "JAPANESE" if script != "HANGUL" else script
    counts = {script: scripts.count(script) for script in dict.fromkeys(scripts)}
    han = counts.get("CJK", 0)
    if han:
        latin_words = len(re.findall(r"[^\W\d_]+", re.sub(r"[\u3400-\u9fff\U00020000-\U000323af]", " ", text)))
        if han >= latin_words:
            return "CJK"
    return max(counts, key=counts.get, default="")


def expression_errors(item: PackagedUtteranceDraft, logic: RankedLogic,
                      claim: str, instance_access: bool) -> list[str]:
    errors = []
    if not instance_access and (
        item.pragmatic_quadrant.startswith(("Q1_", "Q3_")) or WITNESSED.search(item.utterance)
    ):
        errors.append("ERR_STANCE_VIOLATION")
    if (
        ("后台" not in claim and SELF_BACKEND.search(item.utterance))
        or ("报" not in claim and ATTRIBUTED_REPORT.search(item.utterance))
    ):
        errors.append("ERR_ROLE_REVERSAL")
    if (
        item.is_direct_interrogation_or_binary_choice or EXPLICIT_CHOICE.search(item.utterance)
        or (not item.has_derivative_followup
            and (DIRECT_QUIZ.search(item.utterance) or CONFIRMATION_TAG.search(item.utterance)))
    ):
        errors.append("ERR_INTERROGATIVE_TONE")
    if item.pragmatic_quadrant.endswith("_followup") != item.has_derivative_followup:
        errors.append("ERR_QUADRANT_FORM")
    if (
        item.b_premise_attitude != "presupposes_as_fact"
        or item.true_claimant_stance != "corrects_or_denies_b"
    ):
        errors.append("ERR_FALSE_PREMISE_DRIFT")
    if item.claim_compatibility != "preserves_stated_claim" or contradicts_claim(claim, item.utterance):
        errors.append("ERR_CONTRADICTS_CLAIM")

    span = item.replaceable_span
    if logic.logic.mechanism == TYPE1:
        if not span or not normalized(span) or span not in item.utterance:
            errors.append("ERR_INVALID_SPAN")
        elif normalized(span) in normalized(claim):
            errors.append("ERR_SPAN_ECHOES_CLAIM")
    elif span is not None:
        errors.append("ERR_INVALID_SPAN")
    claim_script = language_script(claim)
    if claim_script and language_script(item.utterance) != claim_script:
        errors.append("ERR_LANGUAGE_MISMATCH")
    return errors
