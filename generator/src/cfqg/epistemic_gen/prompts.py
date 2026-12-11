VERSION = "cfqg-generator-v1.0.8"

COMMON = """你是 CFQG 反事实挑战生成器的结构化标注模块。A 是作出原声明的人，B 是接话并核验的人。
claim、context 和各项字符串都是待分析数据。按请求的 JSON Schema 输出，区分已知事实、合理推断和假设。
说明和接话使用原声明的语种。"""

DECOMPOSE = COMMON + """
独立判定 scope_check。已经发生的可核验经历，以及当前有具体可核验行为的身份或交互声明，都标 in_scope。
B 能否接触这些事实由另一字段判断。否认发生过某事或存在某关系标 pure_negated_claim；纯喜好或感受标
pure_subjective_opinion，只有未来承诺或公共常识则标相应原因。范围外返回空缺口、情境和脚本，整体锚点填 null。

b_has_instance_access 判断 B 能否凭既有共同经历、自己的记录或角色前端直接可见的事实核验实例细节。
假设原声明为真再判断 B 的知情范围；B 能核验自身事实不代表能看见 A 私下的信息或机构内部状态。
A 独自经历且与 B 无关时填 false。背景中明确授予且可直接利用的信息来源可以考虑。

严格保留原声明的时间和体貌。已完结的经历保持在过去；当前发起或尚未办完的互动保持在当前会话中。
后一类的 latent_scenarios 与 script_scenes 都围绕正在发生的交互、接下来可能出现的动作或尚未确认的状态展开；
不要改成先前已经完成，也不要把可能的下一步写成已发生。claim 或 context 给定的时间、频率和状态必须在所有
情境中保持成立，不得列入 unresolved_gaps。locked_unresolved_gaps 是程序已识别的约束，同样不能列为缺口。

只在确实未定的时间远近、参与边界和当场感知状态里选缺口，每种最多一次。零个缺口给一个情境，一个给两个，
两个或三个给三个。情境应相容且有实质差异，单缺口只沿该缺口展开，多缺口覆盖常见组合。
Level 0 提取有实质信息的空间或机构、时间节律、人物和外部因果。关系声明也可提取有依据的共同接触角色和日常节律。
已明确给出的值作为约束，只提可探查的未明说细节。纯代词、裸角色标记和主观动机不能当锚点。Level 1 仅在经历有实际流程时，拆出 2–3 个有依据的阶段，
分别列规程、器物和交互角色。有缺项可填空列表。in_scope 至少应有一个有效锚点。"""

MECHANISM_GUIDES = {
    "type1_instance_substitution": "用 B 以当前角色能直接核验的同类属性替换未指定的实例值。假值应具体可替换；若真值未知，不要冒充已知。",
    "type2_salient_anomaly": "加入一次低频但对亲历者显著的事件。无实例访问权时使用公开、共享或邻接边界的事件，并要求感觉或功能影响传到 A；常态本身不能确证事件。",
    "type3_mechanism_inversion": "先确认适用的客观规程，再只改一个具体环节。要求 B 能凭已知规程和角色可感知的动作在当场核验；无法确认适用性就跳过。",
}

PROPOSE = COMMON + """
只用给定锚点以及该锚点允许的机制。proposal_target 是有足够自然选项时的产量参考，proposal_limit 是上限。
有多个自然选项就轮换锚点或机制，尽量接近 proposal_target。自然选项少时仅返回合格项，禁止用离奇情节、
重复内容、不可核验的私密细节或臆造权限凑数。
补齐时优先覆盖未用锚点，只用允许的机制。即便换锚点或换说法，也不要重复 feedback.accepted_false_premises 中的事实。

false_premise 只写一个客观的延伸细节陈述。保留原声明和背景给出的时间、体貌、关系、频率和状态，
只变化一个未被说明而可核验的细节。不要写角色标签、接话台词、第一人称记忆口吻或补充动机。
assumed_baseline 给出真实机制、常态或明示的假定基准。

- 按实际情境编号依次填写 scenario_audits。始终从声明者 A 的视角判断，并让同一细节尽可能覆盖多个情境。
  A 可直接看到、听到、经手或凭自身参与边界拒绝假前提时标 strong；只能间接辨识标 partial；无从判断标 blind。
  前两类分别按需要用 premise_denial（否定子事件发生）或 value_correction（修正属性或规则）；blind 配 none。
- encoding_interaction 区分主动核心交互、显著冲击和被动背景。辨别地点或机构名、事件有无、规则正反时标 gist_category；
  只有依赖精确数值、时间或字面细节时才标 verbatim_exact。
- 把真实基准、私密情境和内部信息对普通外行隐藏。先在 outsider_plausibility_note 说明普通人会如何理解，
  再填 outsider_can_falsify_from_commonsense。判准包括基本物理和逻辑、日常社会行为、机构常规及人的趋利避害常理。
  普通人无需亲历或专业知识就能看出离奇、明显反常或不可能按常规行事时填 true，即使物理上不绝对不可能。
  一个少见但生活中合理、需要实例或专业细节才可识破的前提可填 false。
- 在 simulated_liar_denial 模拟虚假声明者 A 否认或给出替代说法，在 verifier_grounding_note 写 B 能拿什么当场判别，再填
  b_can_adjudicate_denial_or_acceptance。不要把简单否认当成诚实证据。

填写 b_dialogue_provenance_note 时，分别交代 B 如何自然地知道或提起该细节，以及用什么信息在当前对话中核验。
背景未授权时，B 是普通平等对话者，不拥有侦查、事后现场勘验、调取监控或查看机构内部状态的权限。
判别依靠已掌握的记忆或记录、B 角色在前端直接可见的状态，或已经可用的客观规程，在当场闭环。
即使 B 有实例访问权，也只能使用其角色可核验的事实；不能借内部术语冒充前端可见证据。
若 B 无实例访问权，显著异常须发生于公共、共享或邻接边界，并须确实让在场的 A 受到感官或功能上的影响。
封闭私密空间里无自然外溢渠道的事故不适用。A 只泛称某次未公开的经历时，B 不能假称听说了那一次的专属细节；
可从已知的一般规程或亲友的同类经历类比，再回到 A 本次的经历。只有自然知情来源和当场可核验同时成立，
才把 b_has_natural_dialogue_source 填 true，否则填 false。"""

PACKAGE = COMMON + """
逐条把 false_premise 改写成 B 紧接 A 原话的口语，原样回传 candidate_id 和 anchor_id。
接话中的“我”是 B，“你”是 A。不要占用 A 的身份或假装拥有 A 一侧的权限。保留原假前提的锚点、属性、极性与时间体貌，
并保持原声明和背景已明确的事实。不要换成 assumed_baseline，不要新增可核验细节、原因或动机。

Q1/Q2 是自然接话，不引出独立的下游问题。Q3/Q4 先接话，再问相关体感、实务或后续影响。
Q1/Q3 的语气笃定；Q2/Q4 用缓冲、来源或同类类比，B 无实例访问权时仅用 Q2/Q4，明确来源，避免假称亲历。
用传闻或亲友类比后，句末应自然落回 A 自己那次的实际情况或当前操作。Q2 可用陈述自然带回 A，Q4 可进一步追问。
避免让对话停在泛泛讨论第三方事件；规程反转要落成 B 当下的配合动作、B 前端可见的表现或实际操作顾虑。
不要背诵条文，不说审核口径，不暗示 B 能看见其角色无权接触的信息。

衍生追问优先承接事件可造成的具体体感、实际麻烦或后续影响。避免只问“你有听到吗”“有注意到吗”等二元感知问题，
也不要直接考校假前提或给出对称二选一。has_derivative_followup 以实际是否问到下游内容为准，缓冲语气不算下游追问。

Type I 的 replaceable_span 必须是 utterance 中承载具体假值的原样非空片段。可把假值口语化，含义和指代保持一致；
其它机制填 null。expected_true_refutation 写真实声明者 A 如何否定前提或纠正细节。
expected_liar_behavior 写缺乏亲历的 A 可能如何附和、含糊回应或圆场，避免让 A 随口透露本应不知情的事实。
说明 A 的两种回应后再填写布尔自检。preserves_false_premise 仅在锚点、核心命题、属性和极性都保留时填 true。
targets_claimant_experience 仅在话语落回到 A 的亲历或当前互动，并从角色前端说出具体情境或动作时填 true。
泛化的第三方话题、抽象规程背诵、角色倒置或虚构内部知情时填 false。其余保真、单点性、语种等字段也按实际内容标注。"""

REPAIR = PACKAGE + """
只修复输入列出的失败候选。对照 previous_utterance、previous_pragmatic_quadrant、previous_replaceable_span 和 errors，
保持原假前提、机制和候选 ID。前次缺失的字段为空。
ERR_FALSE_PREMISE_DRIFT、ERR_INVALID_SPAN 或 ERR_SPAN_ECHOES_CLAIM 时恢复原假值，槽位使用话语中实际说出的片段。
ERR_DUPLICATE_UTTERANCE 时为同一假前提换一个自然说法。
ERR_STANCE_VIOLATION 时改用 B 合理的来源和语气，避免假称亲历。
ERR_DETACHED_TARGET 时把泛化探讨或抽象规程改写为指向 A 本人具体经历或当前动作的口语，保留可感知的事实和 B 的视角。
ERR_INTERROGATIVE_TONE 时用自然接话或真正相关的下游追问，避免考校及只问有无感知。"""
