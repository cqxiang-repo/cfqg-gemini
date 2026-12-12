# CFQG 生成端详细设计方案与工程实施规范 (v1.0)

> **模块定位**：轻量、零训练（Training-Free）、全程零魔法浮点超参的**白盒认知—语用反事实挑战组合生成器（Epistemic-Pragmatic Counterfactual Generator）**。  
> **隔离边界**：本模块**仅包含生成端逻辑**。生成期严禁调用测评端的“藏针于林记忆编译器”或任何“双代理角色扮演盲测沙箱”，也不依赖额外的本地小 NLI 模型。  
> **工程纪律**：LLM 仅负责在严格类型化的 Schema 下做“离散事实拆解、枚举标注与表层自然造句”；机制准入路由、自适应情境软容忍判定、帕累托层级排序、多样性组合优选与有界反馈拼装全部由 **确定性 Python 代码** 执行。

---

## 0. 核心架构与数据流总览

输入一条声明者 $A$ 对核验者 $B$ 说出的单句声明 $C$（及可选已知背景 `context`），系统在有限调用预算（常规 **3 次** LLM 调用，触发反馈补齐时封顶 **5 次**）内输出规模至多为 $K$（默认 $K=5$）的多样化反事实挑战卡片集 $\mathcal{U}_K$。

```text
输入: Claim C + Optional Context (系统侧默认零私有底牌，尊重核验者 B 的实际替换自主权)
  │
  ▼
[LLM Call 1] Stage 1A: 作用域门控、自适应潜变量缺口解析与双层事件索引拆解
  │  ├── 拦截 4 类不可核验声明 (纯主观 / 纯未来承诺 / 纯公共常识 / 纯否定关系) -> Out_of_Scope
  │  ├── 按未决缺口自适应构造 S ∈ {1, 2, 3} 个高先验代表性亲历情境
  │  └── Level 0 (Zwaan 外部四维) + Level 1 (Schank 必经脚本阶段与器物/规程) 提取原始锚点
  ▼
[Python 硬路由] 锚点展平编号 + 知情权机制门控 (若 B 无实例访问权，强制禁用 Type I 实例猜测)
  │
  ▼
[LLM Call 2] Stage 1B & 2: 三源反事实假命题构造与三维离散认知特征标注
  │  ├── 针对合法机制构造单一干净假命题 false_premise 及判别基准 verifier_grounding
  │  └── 标注: (a) S 个情境下的可辨别度与双路径  (b) 编码交互与精度类别  (c) 外行透明性  (d) B 端闭合性
  ▼
[Python 零超参筛选器] 硬性合规过滤 + 自适应多数非盲区准入 + 3 级帕累托偏序分层字典序排序
  │  ├── 若存活合格逻辑 < K 且反馈轮次 < R_max: 组装《死因诊断与维度缺口包》回跳 Call 2 增量补齐
  │  └── 贪心多维去重优选 (覆盖不同层级/阶段 × 索引维度 × 证伪机制) -> 锁定 Top-N 待包装逻辑
  ▼
[LLM Call 3] Stage 3: 2×2 正交合作语用空间造句与四项语用护栏自检
  │  ├── 在 {K+ 笃定, K- 缓冲/借源} × {独立对齐陈述, 背景衍生追问} 四个非审讯象限中自然造句
  │  └── Python/结构化护栏校验 (非考校姿态 / 轮次强关联 / 视角自洽 / 单点简洁)；不合格项最多 1 次局部重写
  ▼
输出: Top-K 反事实挑战逻辑卡片集 U_K (若合格不足 K 条则宁缺毋滥诚实交付，首项 Card_1 为单发最优探针)
```

---

## 1. 全局配置与输出卡片数据契约 (Data Schemas)

建议使用 `Pydantic v2`（`extra="forbid"`, `strict=True`）定义所有数据结构。

### 1.1 运行配置 `GeneratorConfig`
```python
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

class GeneratorConfig(StrictModel):
    target_k: int = Field(default=5, ge=1, le=8)          # 期望输出的互补挑战卡数量 K
    proposal_pool_size: int = Field(default=10, ge=4, le=16) # 单轮逻辑提案上限 M
    packaging_pool_size: int = Field(default=7, ge=1, le=12) # 送入造句层的优选逻辑上限 N (N >= K)
    max_logic_replenish_rounds: int = Field(default=1, ge=0, le=2) # 逻辑层缺口补齐最大反馈轮数
    max_expression_repairs: int = Field(default=1, ge=0, le=1)     # 表达层局部句式修复最大次数
    max_total_llm_calls: int = Field(default=5, ge=3, le=7)        # 单条 Claim 硬性调用上限
    save_full_trace: bool = True                              # 记录完整生成轨迹
    temperature_decompose: float = 0.2
    temperature_propose: float = 0.7
    temperature_package: float = 0.5
```

### 1.2 最终交付物：`ChallengeCard` 与 `GenerationResult`
* **核验者自主性设计**：当 `mechanism == "type1_instance_substitution"` 时，`utterance` 中给出可直接说出口的具象默认假值，同时由 `replaceable_span` 标识具体错误值，并在 `verifier_grounding` 中提示用户 $B$：“若默认假值碰巧与真实情况重合，可随手替换为你确知不符的同类别设定”。

```python
MechanismType = Literal[
    "type1_instance_substitution",  # 源于 B 的私有实例记忆/记录 (B可自主替换槽位)
    "type2_salient_anomaly",        # 源于极低统计先验 + 元认知显著性启发式 (常态基线无此异常)
    "type3_mechanism_inversion",    # 源于跨实例通用的客观规程/实操不变量 (系统自带客观真值)
]

OutOfScopeReason = Literal[
    "in_scope",
    "pure_subjective_opinion",      # 纯主观审美/情绪/价值判断
    "pure_future_commitment",       # 纯未来意图或尚未发生的承诺
    "pure_public_commonsense",      # 纯公共百科常识，无亲历信息差
    "pure_negated_claim",           # 纯否定关系/未发生声明，无正向经历载体
]

PragmaticQuadrant = Literal[
    "Q1_confident_standalone",      # K+ 笃定姿态 × 独立对齐陈述 (如：“啊！你是我实验小学的同学啊！”)
    "Q2_hedged_standalone",         # K- 缓冲/传闻 × 独立对齐陈述 (如：“咦，我听说二手车过户旧铁牌能直接留着用啊。”)
    "Q3_confident_followup",        # K+ 笃定姿态 × 背景衍生追问 (如：“我白条绑的是招行副卡，注销影响报销入账吗？”)
    "Q4_hedged_followup",           # K- 缓冲/传闻 × 背景衍生追问 (如：“听说你们小区那晚失火来了消防车，在家挺吵吧？”)
]

class ChallengeCard(StrictModel):
    card_id: str                    # "C1", "C2", ... 按综合优先级排序，C1 为单轮单发首选
    anchor_id: str                  # 溯源锚点 ID，如 "A1", "A4"
    anchor_layer: Literal["L0_holistic", "L1_script_phase"]
    phase_or_holistic_dim: str      # 如 "L0:space" 或 "L1:车管所转移登记:rules"
    index_dimension: Literal["space", "time", "protagonist", "causality", "props", "roles", "rules"]
    mechanism: MechanismType
    utterance: str                  # B 直接说出的自然单轮接话 (严格匹配输入 Claim 的语种)
    pragmatic_quadrant: PragmaticQuadrant
    false_premise: str              # 植入的单一反事实假命题
    replaceable_span: str | None    # Type I 专用：指出 utterance 中可供 B 按需替换的字面片段；Type II/III 为 None
    verifier_grounding: str         # 给 B 的判别底牌说明 (Type I 替换说明 / Type II 常态基线 / Type III 客观领域真值 p*)
    expected_true_refutation: str   # 真亲历者预期的反驳表现（含否定前提路径 / 纠正属性路径）
    expected_liar_behavior: str     # 虚假声明者预期的顺从附和或心虚闪避表现
    pareto_tier: Literal[1, 2]      # 认知编码鲁棒性帕累托层级 (1 优于 2)
    scenario_coverage: str          # 如 "3/3 non-blind (2 strong, 1 partial)"

class GenerationResult(StrictModel):
    claim: str
    provided_context: str
    status: Literal["ok", "out_of_scope", "no_valid_candidate", "generation_error"]
    failed_stage: str | None = None
    out_of_scope_reason: OutOfScopeReason
    b_has_instance_access: bool | None
    latent_scenarios: list[str]
    cards: list[ChallengeCard]      # 长度 0 ~ K，宁缺毋滥
    llm_calls_used: int
    total_tokens_used: int | None
    known_total_tokens: int
    usage_complete: bool
    missing_usage_calls: int
    generation_latency_seconds: float
    diagnostics: dict
    trace: dict | None = None
```

---

## 2. Step 1A：作用域门控、自适应情境与双层事件索引 (LLM Call 1 + Python 路由)

### 2.1 理论约束与设计要点
1. **不做“外行表层要素拉黑”**：外行也能想到的核心维度（如“学校名称”、“班主任”、“论文修改位置”）往往具有最高的记忆稳固度，必须在 Level 0 / Level 1 中正常提取。
2. **双层锚点索引严格对齐原始心理学文献**：
   * **Level 0（整体情境层，Zwaan et al., 1995 事件索引模型外部四维）**：提取 `space`（核心空间/机构载体）、`time`（时间节律/周期）、`protagonist`（关键共现人物/公开身份标签）、`causality`（显著外部事件或环境因果）。**显式排除第五维 `intentionality`（主观意图/动机）**，因为内心动机不可客观证伪。
   * **Level 1（脚本阶段层，Schank & Abelson, 1977 脚本理论）**：将声明涉及的经历拆解为 `2 ~ 3` 个常规必经子阶段（`Scenes`），在每个阶段下提取 `props`（必触器物/凭证/流转介质）、`roles`（交互角色）与 `rules`（客观准入条件或操作铁律）。
3. **自适应潜变量情境数 $S \in \{1, 2, 3\}$**：
   检查输入 `(claim, context)` 在 **① 时间远近**、**② 参与边界/共处范围**（如是否同班、协助深度）、**③ 当场感知状态**（如清醒活动 vs. 早睡休息）三类缺口上的未决数量 $g \in \{0, 1, 2, 3\}$：
   * $g = 0$（高详尽声明或已知背景已锁定） $\implies S = 1$（仅构造 1 个忠实基准情境，零冗余）；
   * $g = 1$（单一缺口未决） $\implies S = 2$（仅沿该缺口拆出 2 个主流对比状态）；
   * $g \ge 2$（高度概括单句声明） $\implies S \in \{2,3\}$（按存在实质差异的常规亲历状态决定数量）。

声明和背景已限定的时间、频率、参与范围或状态不计入缺口，各情境均保持这些事实。已经发生的经历保持在过去，正在发起或尚未完成的交互应在潜情境和脚本阶段中保留当前体貌。

### 2.2 Call 1 结构化输出 Schema `Stage1ADraft`
```python
class ScriptSceneDraft(StrictModel):
    scene_name: str
    props: list[str] = Field(max_length=3)
    roles: list[str] = Field(max_length=2)
    rules: list[str] = Field(max_length=3)

class HolisticSlotsDraft(StrictModel):
    space: list[str] = Field(max_length=3)
    time: list[str] = Field(max_length=2)
    protagonist: list[str] = Field(max_length=3)
    causality: list[str] = Field(max_length=2)

ClaimAspect = Literal["completed_past", "ongoing_present"]
ScenarioText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]

class Stage1ADraft(StrictModel):
    scope_check: OutOfScopeReason
    scope_explanation: str
    b_has_instance_access: bool     # 条件当事人判准，B 能否以自身经历、关系或账户状态核验相关具体事实
    b_access_reason: str
    claim_aspect: ClaimAspect
    unresolved_gaps: list[Literal["time_span", "participation_boundary", "sensory_state"]]
    latent_scenarios: list[ScenarioText] = Field(max_length=3)
    holistic_slots: HolisticSlotsDraft | None
    script_scenes: list[ScriptSceneDraft] = Field(max_length=3)
```

### 2.3 Python 确定性处理逻辑（门控、校验与锚点展平）
1. **作用域短路**。已发生的可检验亲历声明在范围内，即使 B 没有访问权。超出作用域的有效草稿使用空缺口、空情境、空脚本和 `null` 整体锚点，返回 `out_of_scope`，首次拆解即合规时消耗 1 次调用。
2. **情境结构校验**。范围内草稿的情境数介于 $\min(2,1 + g)$ 和 $\min(3,1 + g)$ 之间，其中 $g$ 是不同的未决缺口数。请求 Schema 用条件分支约束相应数组长度，单条情境最多 200 字符。`ongoing_present` 分支排除 `time_span`，本地也会复核。范围外分支接受两种体貌，缺口和情境数组为空。本地另外拒绝重复缺口、重复或空情境、字段名串位及异常长的连续 ASCII 拼接，以及超出对应情境数区间的响应。
3. **锚点展平与机制硬路由（核心防错机制！）**：
   * 清理整体与脚本条目中的纯代词和 A/B 自身角色标签，并对其余条目去重、编号。多情境下剔除只在部分情境出现且无输入依据的 L0 词，保留一个候选作为锚点全空时的兜底。总预算为 15 个，先排整体锚点，再在脚本阶段间轮转，每阶段按规程、器物、角色的顺序取条目。范围内草稿需要至少一个有效锚点。
   * **知情权硬门控**。假定 C 成立，若 B 能以自身记忆、关系、账户状态或已给出的实例记录核验相关细节，则标为有访问权，例如校友能核对自己的校名、账户持有人能核对额度状态。与 B 无关的 A 单方经历标为无访问权。访问权只支持 B 实际能核验的属性。
     * 若 `b_has_instance_access == True`：允许机制集合 `allowed_mechanisms = ["type1_instance_substitution", "type2_salient_anomaly", "type3_mechanism_inversion"]`；
     * 若 `b_has_instance_access == False`：**Python 代码在下一阶段动态 Schema 与提示词中彻底封禁 `"type1_instance_substitution"`**！从代码结构上杜绝“在单方买车经历中瞎猜对方买的是白色 SUV”这类 $B$ 无法验真的废题。

4. **拆解异常重试**。当首次请求失败、拆解结构或情境非法，或范围内草稿缺少可用锚点时，剩余至少 3 次调用预算才以温度 0.0 重试一次。两次尝试均进入轨迹。重试成功后将原错误标为 `recovered`，后续正常筛选为空时返回 `no_valid_candidate`。

---

## 3. Step 1B & Step 2：反事实提案与三维零超参认知筛选 (LLM Call 2 + Python 偏序筛选)

本阶段在**正式造句前**完成反事实假命题构造与三维认知审计（亲历者记忆鲁棒性、欺骗者非透明性、核验者判别闭合性）。

### 3.1 Call 2 结构化输出 Schema `LogicProposalEnvelope`
注意：**禁止 LLM 输出任何 `0.0 ~ 1.0` 的主观打分浮点数**，LLM 仅填写离散事实与枚举分类标签。

`false_premise` 是 B 顺势接话要抛出的单一延伸假定。先保留原声明的字面事实，再就其中未明说的具体实例值、伴随异常或行业流程植入错误。外行指不了解本次经历、也不熟悉该行业深层实操的人。普通外行在不知道真实基准和专业规程时若觉得假定有可能发生，就标为不透明。现实可信的偶发事件和常见流程误区均可作为假定，专业流程的真值由核验依据承担。地点或机构名、事件有无、流程规则正反属 `gist_category`，只有判别需要精确尾数或时秒等细节时才属 `verbatim_exact`。假前提使用客观陈述句，B 的接话写在造句阶段。多情境下优先考虑跨情境可核验的同一细节；观测性审计判断声明者 A 的亲历与否，B 的判别能力单独标注。

B 以当前对话角色能自然获知或提起该细节，并能凭现有记忆、角色前端可感知的状态或已知的客观规程当场核验。B 无实例访问权时，显著异常落在公共、共享或邻接边界，且感官或功能影响应传到在场的 A。未公开的单方经历可通过一般规程或同类经验自然引入。

```python
class ScenarioAudit(StrictModel):
    scenario_index: int             # 对应 latent_scenarios 的下标 0 .. S-1
    observability: Literal[
        "strong",                   # 亲历者必然直接接触或凭明确边界立即可证伪
        "partial",                  # 亲历者有较大概率接触，或可通过次日痕迹/常规记忆侧面察觉
        "blind",                    # 处于该情境下亲历者的视线外盲区或早已彻底遗忘
    ]
    refutation_path: Literal[
        "premise_denial",           # 路径 A：未经历该子事件，但凭自身边界直接否定前提发生过 (如不同班否定同组)
        "value_correction",         # 路径 B：经历过该事件，直接纠正其中的错误属性值/错误规程
        "none",                     # blind 状态对应 none
    ]

class CandidateLogicDraft(StrictModel):
    anchor_id: str                  # 必须引用 Python 传入的合法 Anchor ID ("A1"...)
    mechanism: MechanismType        # 若 b_has_instance_access=False，选 type1 将被 Python 直接拒收
    assumed_baseline: str           # 基准态描述：Type I 填默认示例基准；Type II 填“常态无此异常”；Type III 填真实客观规程/不变量 p*
    false_premise: str              # B 接话中的单一延伸错误细节，与原声明的字面事实相容
    encoding_interaction: Literal[
        "active_core",              # 主动功能交互核心对象 / 常年高频共享符号 (Permastore)
        "salient_shock",            # 若发生则极具感官或社交冲击力的反常事件 (Flashbulb / Distinctiveness)
        "passive_background",       # 无需主动留意即可完成行动的被动环境背景 (如楼梯级数、铃声具体曲调)
    ]
    precision_required: Literal[
        "gist_category",            # 仅需粗粒度类别、专名符号、事件有无或规程极性即可辨别
        "verbatim_exact",           # 必须依赖瞬时精确数值尾数、具体日期或字面细节才能辨别
    ]
    scenario_audits: list[ScenarioAudit]
    outsider_plausibility_note: str             # 先说明普通外行觉得能否发生及原因
    outsider_can_falsify_from_commonsense: bool # 普通人能否凭物理、逻辑或社会行为常理识破
    simulated_liar_response: str               # 虚假声明者可能附和或失真圆场的回应
    verifier_grounding_note: str                # B 判别接受或否认的具体依据
    b_can_adjudicate_denial_or_acceptance: bool # 根据上述反例和核验依据填写
    b_dialogue_provenance_note: str            # 先说明 B 如何自然获知或提起该细节，以及当场核验渠道
    b_source_framing: Literal["shared_memory", "direct_state", "public_hearsay", "similar_experience"]
    b_has_natural_dialogue_source: bool       # 自然知情渠道和当场核验是否同时成立

class LogicProposalEnvelope(StrictModel):
    proposals: list[CandidateLogicDraft]
```

### 3.2 Python 零超参确定性筛选与帕累托偏序排序算法
收到 `proposals` 后，Python 按以下**纯整数与布尔逻辑**执行过滤与排序（**全程 0 魔法权重参数**）：

1. **硬性合法性与认知闭合过滤（一票否决）**：
   * `anchor_id` 不存在，或 `b_has_instance_access == False` 却使用了 `type1_instance_substitution` $\to$ 淘汰（记死因 `ERR_ILLEGAL_MECHANISM`）；
   * `b_has_natural_dialogue_source == False` 或引入方式与访问权、声明体貌冲突时，记为 `ERR_IMPLAUSIBLE_PROVENANCE`。无访问权时只允许公共消息和同类经历，实时交互且有访问权时也允许当前可感状态，有访问权的过往声明还允许共历记忆。
   * 真基准和假前提规范化后相同，记为 `ERR_BASELINE_EQUALS_PREMISE`。
   * `outsider_can_falsify_from_commonsense == True` $\to$ 淘汰（记死因 `ERR_OUTSIDER_TRANSPARENT`，假话太离谱或考了公共常识）；
   * `b_can_adjudicate_denial_or_acceptance == False` $\to$ 淘汰（记死因 `ERR_UNCLOSED_SOLO_GUESS`，$B$ 端无法验真）；
   * `scenario_audits` 必须对 $0 \dots S-1$ 各给出一项。请求 Schema 约束数组长度、逐位置编号和观测性对应的纠错路径，Python 复核索引覆盖。`blind` 当且仅当 `refutation_path == "none"`。缺失、重复和路径不符均记为 `ERR_AUDIT_INCONSISTENT`，按结构异常记录。

2. **编码鲁棒性三级帕累托分层（Partial-Order Dominance Tiering）**：
   由 `{active_core / salient_shock ≻ passive_background}` 与 `{gist_category ≻ verbatim_exact}` 两个心理学定性偏序导出 3 个严格支配层：
   ```python
   def compute_pareto_tier(item: CandidateLogicDraft) -> int:
       is_active_or_salient = item.encoding_interaction in ("active_core", "salient_shock")
       is_gist = item.precision_required == "gist_category"
       if is_active_or_salient and is_gist:
           return 1  # Tier 1: 双优支配层 (如校名、车牌过户规则、芒果大王、夜间火警)
       if not is_active_or_salient and not is_gist:
           return 3  # Tier 3: 双劣脆弱层 (被动背景 + 精确细节，如十年前铃声曲调/台阶数)
       return 2      # Tier 2: 单优折中层 (主动交互但需精确字面，或被动背景但属粗略整体印象)
   ```
   * **淘汰双劣层**：凡 `tier == 3` 直接淘汰（记死因 `ERR_FRAGILE_MEMORY_TIER3`）。

3. **自适应情境软容忍准入（Adaptive Non-Blindness Gate）**：
   统计 $S$ 个情境中的计数：$n_{\text{strong}}$、$n_{\text{partial}}$、$n_{\text{blind}}$，非盲区总数 $n_{\text{obs}} = n_{\text{strong}} + n_{\text{partial}}$。
   ```python
   def passes_scenario_gate(n_strong: int, n_partial: int, n_blind: int, s_count: int) -> bool:
       if s_count == 1:
           return n_blind == 0
       if s_count == 2:
           # 2个均非盲区直接过；若有1个盲区(如早睡没听见)，另一情境必须为 strong 才允许软容忍保留
           return (n_blind == 0) or (n_blind == 1 and n_strong == 1)
       # s_count == 3: 至少覆盖多数 (2/3) 主流情境
       return (n_strong + n_partial) >= 2
   ```
   * 未通过者淘汰（记死因 `ERR_SCENARIO_BLINDNESS`）。

4. **确定性字典序与多维贪心优选（Portfolio Pre-Selection）**：
   * **基础质量字典序键**（越小越优）：`rank_key = (tier, -n_obs, -n_strong, anchor_order)`。
   * **多维互补贪心选取（选出前 $N$ 条送入造句层，$N = \min(\text{len(valid)}, \text{packaging\_pool\_size})$）**：
     每一轮从剩余合格候选中挑选排序最靠前、且优先满足 **“未重复 `anchor_id` $\succ$ 未重复 `(anchor_layer, scene_name)` $\succ$ 未重复 `index_dimension` $\succ$ 未重复 `mechanism`”** 的条目，避免 5 道题全挤在“学校名称”同一个槽位上。

---

## 4. Step 3：$2 \times 2$ 正交语用空间自然造句与四项护栏 (LLM Call 3)

### 4.1 $2 \times 2$ 正交合作语用表达空间（非模板填空，按语境选型）
彻底废除强制在句末拼凑无关表层问句的机械做法（避免把自然的认亲改成“在实验小学上学时冬天是不是特别冷”），在以下由 **【认识论确信姿态：$K^+$ 笃定既定 vs. $K^-$ 弱确信缓冲/借源】 $\times$ 【表层言语动作：独立对齐陈述 vs. 背景衍生追问】** 张成的四个正交象限中自然生成即时接话：

| 表层话语动作 \ 认识论姿态 | **$K^+$：笃定既定姿态** *(仅限 B 共历或持自身记录时可用)* | **$K^-$：弱确信缓冲 / 外部借源姿态** *(共历可用恍惚记忆；B 不在场时强制用传闻/亲友类比)* |
| :--- | :--- | :--- |
| **独立对齐表达**<br>*(无衍生互动内容，可含问号)* | **`Q1_confident_standalone`**<br>*“啊！你是我实验小学的同学啊！”*<br>*“我记得以前班里都叫你芒果大王哈哈！”* | **`Q2_hedged_standalone`**<br>*“我怎么记得咱俩当时是在 Overleaf 上改的论文来着？”*<br>*“咦，我听说二手车过户旧铁牌能直接留着继续挂啊。”* |
| **背景衍生追问**<br>*(假前提作铺垫 + 紧贴体感/实务追问)* | **`Q3_confident_followup`**<br>*“行我配合注销，不过我白条绑的是招行公务副卡，注销影响报销入账吗？”* | **`Q4_hedged_followup`**<br>*“听说你们小区那晚失火来了消防车，你在家应该挺吵吧？”*<br>*“听说办完过户把原车主旧铁牌留着用挺省事，你也留原牌了吗？”* |

### 4.2 Call 3 结构化输出 Schema 与表达护栏
```python
class PackagedUtteranceDraft(StrictModel):
    candidate_id: str
    pragmatic_quadrant: PragmaticQuadrant
    utterance: str
    replaceable_span: str | None    # Type I 必填：必须是 utterance 的精确字面子串；Type II/III 填 None
    expected_true_refutation: str
    expected_liar_behavior: str
    # 先输出反应说明，再填写语用枚举与布尔自检
    b_premise_attitude: Literal["presupposes_as_fact", "negates_or_questions_premise", "contrasts_with_true_baseline"]
    true_claimant_stance: Literal["corrects_or_denies_b", "agrees_with_b"]
    claim_compatibility: Literal["preserves_stated_claim", "contradicts_stated_claim"]
    has_derivative_followup: bool                 # 是否引出另一个相关的体感、业务或实务内容
    is_direct_interrogation_or_binary_choice: bool # 是否写成了直接质问假前提真伪或对称二选一？
```

**Python 表达层确定性护栏校验（拦截不合规句式）**：
1. **视角自洽**。B 无实例访问权时使用 Q2 或 Q4。直接回忆 A 的行动、目标时段或共同经历记为 `ERR_STANCE_VIOLATION`，明确标示来源的转述或亲友类比可以通过此项检查。
2. **合作性和象限一致性**。用 `has_derivative_followup` 核对 Q1/Q2 和 Q3/Q4。直接考校或对称二选一由离散标注和少量明确句式拦截。宽泛词语匹配只记诊断信号。“退款金额是多少”可以是合法衍生追问，“还是没睡好”可以表示持续状态。
3. **命题保真与槽位**。Call 2 给出 `anchor`（检验方向）、`assumed_baseline`（假定实例或领域基准）和 `false_premise`（已构造的错误命题）。Call 3 要求 `b_premise_attitude=presupposes_as_fact` 和 `true_claimant_stance=corrects_or_denies_b`，任意一项不符记为 `ERR_FALSE_PREMISE_DRIFT`。原声明一致性由 `claim_compatibility` 和字面冲突检查共同判断。Python 按 `candidate_id` 取回对应锚点。Type I 的槽位必须是话语的非空字面子串，规范化后不能复读原声明中的值。假值可以口语化，例如同指一处时将“校外小餐馆”说成“校门口那家小餐馆”。同义复述原值或改变指代由语义自检识别。B 可以自行核验并替换默认值。造句须避免给假前提新增原命题没有的原因或动机，例如“嫌食堂难吃”。
4. **轮次关联、单点简洁与语种**。即时接话和单点性由提示词约束，语种由 Python 比较两段文字的书写系统。预期纠错和圆场行为均描述声明者 A 的回应。
5. **亲历目标绑定**。传闻或同类经历引入后，话语仍须关联 A 本人的具体情况，规程细节应表达为角色可感的具体动作或状态。衍生追问优先承接体感、操作上的麻烦或后续影响。

---

## 5. 两级有界诊断反馈与优雅降级机制 (Bounded Feedback Loop)

当一次前向生成得到的合格挑战不足 `target_k`（例如仅 1 条甚至 0 条）时，按失败所处层级执行最小代价定向补齐，绝不盲目全量重跑：

### 5.1 逻辑层缺口补齐（在 Call 2 之后、Call 3 之前检查）
* **触发条件**：Step 2 Python 筛选后，存活合格逻辑数 $K' < \text{target\_k}$，且已执行的逻辑补齐轮数 `< max_logic_replenish_rounds`，且剩余调用预算允许。
* **Python 自动构建 `DiagnosticFeedbackPacket` 追加至 Call 2 重试输入**：
  1. `locked_anchor_ids` 给出已经没有补齐空间的锚点 ID。锚点数不少于目标卡数时，整锚点锁定；锚点少于目标卡数时，仅锁已使用过的 Type I，Type II 和 Type III 可在同一锚点补齐不同内容。
  2. `uncovered_anchors_and_mechanisms` 给出仍可使用的锚点与机制，未覆盖的锚点在前。`accepted_false_premises` 给出已接纳的假前提文本。
  3. `failure_prescription`（根据上一轮 `Counter(dead_reasons)` 最高频死因由代码确定性注入对应纠偏处方）：
     * `ERR_UNCLOSED_SOLO_GUESS` 居多 $\to$ *“禁止猜测声明者私人的可变实例属性（如颜色、具体时间）；请仅针对阶段中的通用客观操作规程（Type III，给出客观真值并反转）或高显著公共异常（Type II）提案。”*
     * `ERR_IMPLAUSIBLE_PROVENANCE` 居多时，提示仅用 B 合乎常理可获知或听闻的前提，并凭现有信息在对话当场核验。
     * `ERR_OUTSIDER_TRANSPARENT` 居多 $\to$ *“上一批假命题过于离谱或违背公共常识；请改用外行极易混淆的制度误区或同类别高频常规实例。”*
     * `ERR_FRAGILE_MEMORY_TIER3` / `ERR_SCENARIO_BLINDNESS` 居多 $\to$ *“上一批锚点属于易忘的被动背景或视线外偶发盲区；请回退至 L0 整体核心身份/空间符号或各阶段必须亲手操作的核心凭证器物。”*
* 单轮以 `min(proposal_limit, max(5, 可用锚点数))` 为参考，候选不足时只返回合格提案。对新旧假前提检查规范化等价、字符二元组 Jaccard 相似度是否超过 0.55，以及较长短句的包含关系。重复项记为 `ERR_DUPLICATE_PREMISE`。
* 新产出的合格逻辑与已保留池合并，再次运行 3.2 节的多维贪心优选。

### 5.2 表达层局部修复（在 Call 3 之后检查）
* **触发条件**。通过护栏的话语经 Unicode NFKC、大小写和空白处理后去重。同一话语保留质量键更优的候选，重复项记 `ERR_DUPLICATE_UTTERANCE`。去重后才比较目标张数；满足缺口和预算时进入至多一次局部修复。
* **操作**。造句和修复根据实例访问权与声明体貌选用独立提示词，并接收锚点标识、机制、假前提和 `b_source_framing` 四个候选逻辑字段。潜情境只传给提案阶段，真值基准和说明仍用于逻辑筛选和最终卡片。修复逐项附上前次话语、象限、槽位、错误码及映射得到的 `repair_instructions`。规范化后原样返回的台词沿用原错因拒绝，其他台词经筛选并按质量键去重。

### 5.3 最终组装与宁缺毋滥交付
* 对所有通过表达层护栏的候选卡片，按 Step 2 的帕累托质量键与维度多样性最终选出前 `target_k` 张，赋予连续编号 `"C1" .. "Ck"`。
* **降级与异常**。只要有可交付卡片即返回 `ok`。有效输入超出研究范围返回 `out_of_scope`。流程正常但没有通过筛选的候选时返回 `no_valid_candidate`。无卡可交付且有 API、JSON、Schema 或结构异常时返回 `generation_error`，由 `failed_stage` 标出最后一个记录到执行异常的阶段。错因和部分失败均可在 `diagnostics` 中查询。

### 5.4 实验记录

`save_full_trace` 默认开启。轨迹包含运行配置、提示词版本和每次调用的提示词哈希、模型标识与耗时、拆解草稿和情境、展平锚点、逐轮提案与反馈、通过候选的认知标签和质量键、造句及修复结果和最终候选 ID。关闭时仍可读取必要的错误诊断和调用用量。轨迹不包含服务商认证信息。

用量以服务商报告为准，逐次保存输入、输出、推理和总 token 数。推理 token 不重复加入报告总量。若任一调用没有总量，`total_tokens_used` 为 `null`，并由 `known_total_tokens`、`usage_complete` 和 `missing_usage_calls` 提供汇总覆盖情况。

### 5.5 保留的实验策略

排序仍使用 `(tier, -n_obs, -n_strong, anchor_order)`。补齐的锚点和机制锁定见第 5.1 节。锚点预算维持 15。饱和构造样例保留 10 个整体锚点和 5 个脚本锚点。规程优先后，三个脚本阶段各保留一个规程，剩余两个脚本位置用于器物。

---

## 6. 建议的代码模块拆分与自检清单 (供编码对表)

实现位于独立的 `src/cfqg/epistemic_gen/` 包中。

| 建议文件 | 核心职责 | 编码完成后的关键自检点 |
| :--- | :--- | :--- |
| `schema.py` | 放置第 1~4 节的全部 Pydantic Strict Models 与配置类 | 所有评估字段是否已彻底剔除连续浮点数打分？ |
| `prompts.py` | 放置 Call 1 (拆解)、Call 2 (逻辑提案与审计)、Call 3 (四象限造句) 及局部修复的系统提示词与 JSON Schema 注入器 | 提示词中是否已删除“拉黑外行表层要素”、“构造三个切片”和“强制附加 QUD 无关问句”的旧残余？ |
| `selector.py` | **纯 Python 无 LLM 逻辑**：情境结构校验、知情权硬路由、三级帕累托计算、自适应非盲区门控、多维贪心优选、死因统计处方生成 | 1. `b_has_instance_access=False` 时若伪造一条 `type1` 输入，代码能否 100% 拦截？<br>2. $S=1, 2, 3$ 三种情境数下的非盲区准入边界单测是否全过？<br>3. $B$ 不在场却选了 `Q1/Q3` 笃定象限时，护栏能否 100% 拦下？ |
| `generator.py` | 串联 Call 1 $\to$ Selector $\to$ (可选逻辑补齐) $\to$ Call 3 $\to$ (可选句式修复) 的主控制器与预算账本 | 1. 纯否定/主观/未来声明能否在 Call 1 后立刻短路退出？<br>2. 总调用次数在任何异常/重试下是否严格 $\le$ `max_total_llm_calls`？ |
| `tests/` | 确定性门控、结构化契约、异常和统计回归测试 | 用 Scripted Fixture 验证 Python 规则及接口解析，再用真实 LLM 检查 Schema 兼容性和所产话语。离线测试结果与真实模型语义表现分别报告。 |
