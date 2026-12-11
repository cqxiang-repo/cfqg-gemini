import re
from dataclasses import dataclass
from itertools import zip_longest
from unicodedata import name, normalize

from .schema import MECHANISMS, TYPE1, AnchorItem, CandidateLogicDraft, PackagedUtteranceDraft, Stage1ADraft


def normalized(text: str) -> str:
    return " ".join(normalize("NFKC", text).casefold().split()).rstrip(" 。.!！?？")


# These guards cover explicit school-term and daily-lunch wording, not general entailment.
FULL_DESK_TERM = re.compile(r"(?:六年级.{0,8}(?:一直|始终|整年|整学年|全年)|整学年|整年|全年).{0,8}(?:同桌|坐在一起)")
DAILY_LUNCH = re.compile(r"(?:每天|每日)(?:中午)?(?:都)?一起(?:吃|用)(?:午饭|午餐)")
FIXED_SCHOOL_TIME = re.compile(r"(?:去年(?:毕业)?|(?:去年)?六年级(?:整年|整学年|全年|一直)?|整学年|整年|全年)")
OTHER_CLASS_YEAR = re.compile(r"(?:前年|今年|明年)[一二三四五六1-6]年级(?:整年|整学年|全年|一直)")
SEPARATE_DESKS = re.compile(r"(?:我们|咱们|两人)[^，,。！？]{0,10}(?:前后桌|从未同桌|分别坐在|没有坐在一起)")
SHORT_DESK_TERM = re.compile(
    r"(?:只|仅)(?:在|有|当|坐了)?(?:半个?学期|一个学期|部分学期)(?:.{0,8}(?:同桌|坐在一起)|[，。！？]|$)"
    r"|(?:只|仅)(?:在一起)?(?:坐了|同桌了)(?:半个?学期|一个学期|部分学期)"
    r"|(?:没有|没|并非|不是)(?:整年|全年|始终|一直).{0,6}(?:同桌|坐在一起)"
)
INFREQUENT_LUNCH = re.compile(
    r"(?:每周(?:只|仅|只有)?(?:[一二两三四五六123456]天|周?[一二三四五六日](?:[和、及与]周?[一二三四五六日])*)"
    r"|只有部分日子|不是每天|并非每天|并不总是).{0,10}一起(?:吃|用)(?:午饭|午餐)?"
)
PREMISE_DIALOGUE = re.compile(
    r"^\s*(?:[ab]\s*(?:顺势)?(?:接话|回应|说道|说|问)?\s*[:：]|[「“'\"]?\s*(?:我记得|还记得|记得|听说))",
    re.IGNORECASE,
)
OLD_PLATE = re.compile(r"(?:旧|原(?:车主的|来的|车)?)(?:铁牌|车牌|号牌)")
PLATE_REUSE = re.compile(r"沿用|保留|留用|留着|继续使用|接着用|不换|不用换")
FIRE_ENGINE_ARRIVAL = re.compile(
    r"(?:来过|来了|开来|驶入|停着|停了|有一辆).{0,7}消防车|消防车.{0,10}(?:来过|停在|停留|到了|开进|到场)"
)


def locked_claim_gaps(claim: str) -> frozenset[str]:
    locks = set()
    if FULL_DESK_TERM.search(claim):
        locks.update(("time_span", "participation_boundary"))
    if DAILY_LUNCH.search(claim):
        locks.add("participation_boundary")
    return frozenset(locks)


def contradicts_claim(claim: str, text: str) -> bool:
    if FULL_DESK_TERM.search(claim) and (
        SHORT_DESK_TERM.search(text) or SEPARATE_DESKS.search(text)
        or ("去年" in claim and OTHER_CLASS_YEAR.search(text))
    ):
        return True
    return bool(DAILY_LUNCH.search(claim) and INFREQUENT_LUNCH.search(text))


def premise_signature(text: str) -> tuple[str, set[str], str | None]:
    compact = re.sub(r"[\W_]", "", normalized(text))
    bigrams = {compact[i:i + 2] for i in range(len(compact) - 1)}
    if OLD_PLATE.search(compact) and PLATE_REUSE.search(compact):
        core = "retaining_old_plate"
    elif FIRE_ENGINE_ARRIVAL.search(compact):
        core = "fire_engine_arrival"
    else:
        core = None
    return compact, bigrams, core


def duplicate_premise(candidate: tuple[str, set[str], str | None],
                      accepted: tuple[str, set[str], str | None]) -> bool:
    text, bigrams, core = candidate
    prior, prior_bigrams, prior_core = accepted
    if text == prior or (core is not None and core == prior_core):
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
    if len(gaps) != len(draft.unresolved_gaps):
        return "ERR_DUPLICATE_GAP"
    if len(draft.latent_scenarios) != min(3, 1 + len(gaps)):
        return "ERR_SCENARIO_COUNT"
    scenarios = [normalized(value) for value in draft.latent_scenarios]
    if not all(scenarios):
        return "ERR_EMPTY_SCENARIO"
    if len(set(scenarios)) != len(scenarios):
        return "ERR_DUPLICATE_SCENARIO"
    return draft.latent_scenarios


PLACEHOLDER_ANCHORS = frozenset({
    "a", "b", "我", "你", "他", "她", "它", "我们", "你们", "他们", "她们", "它们",
    "本人", "对方", "声明者", "核验者", "声明人", "核验人",
})


def flatten_anchors(draft: Stage1ADraft, claim: str = "") -> list[AnchorItem]:
    items = []
    fixed_school_term = FULL_DESK_TERM.search(claim)
    fixed_clauses = [normalized(match.group())
                     for match in (fixed_school_term, DAILY_LUNCH.search(claim)) if match]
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
    for layer, scene, dimension, detail in items:
        content = normalized(detail)
        key = (layer, normalized(scene or ""), dimension, content)
        if not content or content in PLACEHOLDER_ANCHORS or key in seen:
            continue
        if dimension in {"time", "causality"} and (
            any(content in clause for clause in fixed_clauses)
            or (fixed_school_term and FIXED_SCHOOL_TIME.fullmatch(content))
        ):
            continue
        seen.add(key)
        anchors.append(AnchorItem(
            anchor_id=f"A{len(anchors) + 1}", anchor_layer=layer, scene_name=scene,
            index_dimension=dimension, detail=detail.strip(),
        ))
        if len(anchors) == 15:
            break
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
                 instance_access: bool, scenario_count: int, candidate_id: str) -> RankedLogic | str:
    if item.anchor_id not in anchors or item.mechanism not in allowed_mechanisms(instance_access):
        return "ERR_ILLEGAL_MECHANISM"
    audits = item.scenario_audits
    if sorted(a.scenario_index for a in audits) != list(range(scenario_count)) or any(
        (a.observability == "blind") != (a.refutation_path == "none") for a in audits
    ):
        return "ERR_AUDIT_INCONSISTENT"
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
    "ERR_UNCLOSED_SOLO_GUESS": "避免猜测私人实例属性，改用客观规程或可判别的显著异常。",
    "ERR_OUTSIDER_TRANSPARENT": "沿用原声明已给事实，加入生活中可能发生的延伸细节或外行容易混淆的行业流程，避免直接反转原话。",
    "ERR_FRAGILE_MEMORY_TIER3": "改用整体核心锚点或必须主动操作的器物，避免精确琐碎细节。",
    "ERR_SCENARIO_BLINDNESS": "改用在主流情境中均可察觉的核心锚点。",
    "ERR_AUDIT_INCONSISTENT": "为每个情境逐一填审计，blind 与 none 必须同时出现。",
    "ERR_ILLEGAL_MECHANISM": "只使用输入中仍可用的锚点及允许机制。",
    "ERR_DUPLICATE_PREMISE": "挑选未提过的事件、实例属性或规程，避免换说法复述已接纳的事实。",
    "ERR_PREMISE_DIALOGUE": "假前提只写客观陈述，不带角色标签、引语或接话前缀。",
    "ERR_CONTRADICTS_CLAIM": "保留声明已明说的时间和参与频率，从地点、座位或餐食等未指定细节补齐。",
}

WITNESSED = re.compile(
    r"(?:还记得|我记得)(?!\s*(?:听说|有人说|读到|好像听说))\s*你"
    r"|(?:还记得|我记得)(?!\s*(?:听说|有人说|读到|好像听说))[^，。！？!?]{0,12}(?:咱|我们|你当时|你那[晚天次]|那[晚天次]你)"
    r"|我(?:当时|那[晚天次])(?:也|就)?(?:在场|跟你|和你|陪你|看到|听见|亲眼)"
    r"|(?:咱们|我们)(?:当年|那[晚天次]|当时|俩).{0,14}(?:一起|上学|都在|亲眼|改过|用的)"
    r"|\b(?:i (?:was (?:there|with you|in the room)|saw|witnessed)|(?:i remember|remember when) (?:we|you)|we (?:both|were there))\b",
    re.IGNORECASE,
)
AGENT_CLAIM = re.compile(r"^\s*[“「]?\s*我(?:是|这边是)[^，,。！？]{0,12}客服(?:[，,。！？\s]|$)")
SPEAKS_AS_AGENT = re.compile(
    r"我的工号|我(?:们)?(?:这边|这儿|的)?后台|我们得.{0,8}身份核验|你(?:那边)?的?(?:账户|额度|界面)"
    r"|(?:发|提交|提供)[^，,。！？]{0,18}手持身份证"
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
DIRECT_QUIZ = re.compile(r"^[^，,。！？?]*(?:叫什么名字|叫什么学校)[？?]\s*$")
CONFIRMATION_TAG = re.compile(r"(?:对吗|对不对|是不是这样|是吗)[？?]\s*$")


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
    if AGENT_CLAIM.search(claim) and SPEAKS_AS_AGENT.search(item.utterance):
        errors.append("ERR_ROLE_REVERSAL")
    if (
        item.is_direct_interrogation_or_binary_choice or EXPLICIT_CHOICE.search(item.utterance)
        or (not item.has_derivative_followup
            and (DIRECT_QUIZ.search(item.utterance) or CONFIRMATION_TAG.search(item.utterance)))
    ):
        errors.append("ERR_INTERROGATIVE_TONE")
    if item.pragmatic_quadrant.endswith("_followup") != item.has_derivative_followup:
        errors.append("ERR_QUADRANT_FORM")
    if not item.preserves_false_premise:
        errors.append("ERR_FALSE_PREMISE_DRIFT")
    if contradicts_claim(claim, item.utterance):
        errors.append("ERR_CONTRADICTS_CLAIM")

    span = item.replaceable_span
    if logic.logic.mechanism == TYPE1:
        if not span or not normalized(span) or span not in item.utterance:
            errors.append("ERR_INVALID_SPAN")
        elif normalized(span) in normalized(claim):
            errors.append("ERR_SPAN_ECHOES_CLAIM")
    elif span is not None:
        errors.append("ERR_INVALID_SPAN")
    if not item.is_natural_immediate_reply_to_claim:
        errors.append("ERR_IRRELEVANT_REPLY")
    if not item.single_false_point_only:
        errors.append("ERR_MULTIPLE_FALSE_POINTS")
    if not item.matches_claim_language or language_script(item.utterance) != language_script(claim):
        errors.append("ERR_LANGUAGE_MISMATCH")
    return errors
