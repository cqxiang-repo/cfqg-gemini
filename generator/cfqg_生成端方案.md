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
    temperature_decompose: float = 0.2
    temperature_propose: float = 0.7
    temperature_package: float = 0.5
```

### 1.2 最终交付物：`ChallengeCard` 与 `GenerationResult`
* **核验者自主性设计**：当 `mechanism == "type1_instance_Override"` 时，`utterance` 中给出可直接说出口的具象默认假值，同时在 `replaceable_span` 与 `verifier_grounding` 中明确提示用户 $B$：“若默认假值碰巧与真实情况重合，可随手替换为你确知不符的同类别设定”。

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
    phase_or_ holistic_dim: str      # 如 "L0:space" 或 "L1:车管所转移登记:rules"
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
    status: Literal["ok", "out_of_scope", "no_valid_candidate"]
    out_of_scope_reason: OutOfScopeReason
    b_has_instance_access: bool | None
    latent_scenarios: list[str]
    cards: list[ChallengeCard]      # 长度 0 ~ K，宁缺毋滥
    llm_calls_used: int
    total_tokens_used: int
    diagnostics: dict               # 留存被淘汰候选及死因计数，供实验审计与消融分析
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
   * $g \ge 2$（高度概括单句声明） $\implies S = 3$（构造 3 个高先验代表性情境组合，严禁编造极端猎奇巧合）。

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

class Stage1ADraft(StrictModel):
    scope_check: OutOfScopeReason
    scope_explanation: str
    b_has_instance_access: bool     # True: B 亲身共历该实例或持有目标账户/档案记录; False: A 的单方独占经历且 B 无底牌
    b_access_reason: str
    unresolved_gaps: list[Literal["time_span", "participation_boundary", "sensory_state"]]
    latent_scenarios: list[str] = Field(min_length=1, max_length=3)
    holistic_slots: HolisticSlotsDraft | None = None
    script_scenes: list[ScriptSceneDraft] = Field(default_factory=list, max_length=3)
```

### 2.3 Python 确定性处理逻辑（门控、校验与锚点展平）
1. **作用域短路**：若 `draft.scope_check != "in_scope"`，立即终止流水线，返回 `status="out_of_scope"`（仅消耗 1 次调用）。
2. **情境数量对齐强制截断/校验**：计算期望情境数 $S = \min(3, \max(1, \text{len}(\text{unresolved\_gaps})))$。若模型返回的 `latent_scenarios` 数量超出 $S$，按前 $S$ 项截断；确保不产生杠精冗余情境。
3. **锚点展平与机制硬路由（核心防错机制！）**：
   * 将 `holistic_slots` 与 `script_scenes` 中的所有非空条目展平为标准化锚点对象列表 `anchors = [AnchorItem(id="A1", ...), ...]`（去重后保留前 12~15 个）。
   * **知情权硬门控**：
     * 若 `b_has_instance_access == True`：允许机制集合 `allowed_mechanisms = ["type1_instance_substitution", "type2_salient_anomaly", "type3_mechanism_inversion"]`；
     * 若 `b_has_instance_access == False`：**Python 代码在下一阶段动态 Schema 与提示词中彻底封禁 `"type1_instance_substitution"`**！从代码结构上杜绝“在单方买车经历中瞎猜对方买的是白色 SUV”这类 $B$ 无法验真的废题。

---

## 3. Step 1B & Step 2：反事实提案与三维零超参认知筛选 (LLM Call 2 + Python 偏序筛选)

本阶段在**正式造句前**完成反事实假命题构造与三维认知审计（亲历者记忆鲁棒性、欺骗者非透明性、核验者判别闭合性）。

### 3.1 Call 2 结构化输出 Schema `LogicProposalEnvelope`
注意：**禁止 LLM 输出任何 `0.0 ~ 1.0` 的主观打分浮点数**，LLM 仅填写离散事实与枚举分类标签。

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
    false_premise: str              # 单一、干净的反事实假命题 p_tilde (严禁为了覆盖率堆砌多重修饰词，如“教语文的李姓女班主任”)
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
    outsider_can_falsify_from_commonsense: bool # 遮蔽基准态后，外行仅凭 Claim 和百科常识能否看出 false_premise 荒谬或矛盾？
    outsider_plausibility_note: str             # 外行为何会觉得该假命题合理（如符合何种外行直觉误区或常见分布）
     simulated_liar_denial: str                 # 构造性反例：假设骗子不顺从，而是随口否认“不是这样，其实是 X”
    b_can_adjudicate_denial_or_acceptance: bool # 面对顺从或上述否认，B 凭自身底牌(Type I)、常态基线(Type II)或系统附赠真值(Type III)能否完成风险判别？
    verifier_grounding_note: str                # 写给 B 的判别底牌说明

class LogicProposalEnvelope(StrictModel):
    proposals: list[CandidateLogicDraft]
```

### 3.2 Python 零超参确定性筛选与帕累托偏序排序算法
收到 `proposals` 后，Python 按以下**纯整数与布尔逻辑**执行过滤与排序（**全程 0 魔法权重参数**）：

1. **硬性合法性与认知闭合过滤（一票否决）**：
   * `anchor_id` 不存在，或 `b_has_instance_access == False` 却使用了 `type1_instance_substitution` $\to$ 淘汰（记死因 `ERR_ILLEGAL_MECHANISM`）；
   * `outsider_can_falsify_from_commonsense == True` $\to$ 淘汰（记死因 `ERR_OUTSIDER_TRANSPARENT`，假话太离谱或考了公共常识）；
   * `b_can_adjudicate_denial_or_acceptance == False` $\to$ 淘汰（记死因 `ERR_UNCLOSED_SOLO_GUESS`，$B$ 端无法验真）；
   * `scenario_audits` 未完整覆盖 $0 \dots S-1$，或 `observability != "blind"` 时 `refutation_path == "none"` $\to$ 淘汰（记死因 `ERR_AUDIT_INCONSISTENT`）。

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
| **独立对齐陈述**<br>*(无附加衍生问句)* | **`Q1_confident_standalone`**<br>*“啊！你是我实验小学的同学啊！”*<br>*“我记得以前班里都叫你芒果大王哈哈！”* | **`Q2_hedged_standalone`**<br>*“哎我怎么恍惚记得咱俩当时是在 Overleaf 上改的初稿来着……”*<br>*“咦，我听说二手车过户旧铁牌能直接留着继续挂啊。”* |
| **背景衍生追问**<br>*(假前提作铺垫 + 紧贴体感/实务追问)* | **`Q3_confident_followup`**<br>*“行我配合注销，不过我白条绑的是招行公务副卡，注销影响报销入账吗？”* | **`Q4_hedged_followup`**<br>*“听说你们小区那晚失火来了消防车，你在家应该挺吵吧？”*<br>*“听说办完过户把原车主旧铁牌留着用挺省事，你也留原牌了吗？”* |

### 4.2 Call 3 结构化输出 Schema 与四条硬性护栏
```python
class PackagedUtteranceDraft(StrictModel):
    anchor_id: str
    pragmatic_quadrant: PragmaticQuadrant
    utterance: str
    replaceable_span: str | None    # Type I 必填：必须是 utterance 的精确字面子串；Type II/III 填 None
    expected_true_refutation: str
    expected_liar_behavior: str
    # 结构化自检证人字段
    is_direct_interrogation_or_binary_choice: bool # 是否写成了直接质问假前提真伪或对称二选一？
    is_natural_immediate_reply_to_claim: bool      # 是否紧贴前句 Claim 自然接话（无莫名其妙的突兀转折话题）？
    single_false_point_only: bool                  # 是否克制地只包含单一核心反事实点？
```

**Python 表达层确定性护栏校验（拦截不合规句式）**：
1. **视角自洽硬校验（代码级拦截精神分裂句）**：若 `b_has_instance_access == False`（$B$ 不在场且无对方实例记录），但模型选用了 `Q1_confident_standalone` 或 `Q3_confident_followup`（或句中出现“还记得咱们 / 我记得你那晚…”等第一人称共历叙实词），直接判 `ERR_STANCE_VIOLATION`！
2. **非审讯句法校验**：`is_direct_interrogation_or_binary_choice == True`，或正则命中对称选择问句（如 `是不是…还是…` / `A还是B`）及直球查户口问句（`叫什么名字` / `是多少`），判 `ERR_INTERROGATIVE_TONE`！
3. **槽位字面子串校验**：若 `mechanism == "type1_instance_substitution"`，校验 `replaceable_span` 非空且 `replaceable_span in utterance`；否则判 `ERR_INVALID_SPAN`。
4. **轮次关联与单点简洁校验**：`is_natural_immediate_reply_to_claim` 与 `single_false_point_only` 必须同为 `True`，且 `utterance` 语种与原 `claim` 一致（中文 Claim 必须输出中文接话）。

---

## 5. 两级有界诊断反馈与优雅降级机制 (Bounded Feedback Loop)

当一次前向生成得到的合格挑战不足 `target_k`（例如仅 1 条甚至 0 条）时，按失败所处层级执行最小代价定向补齐，绝不盲目全量重跑：

### 5.1 逻辑层缺口补齐（在 Call 2 之后、Call 3 之前检查）
* **触发条件**：Step 2 Python 筛选后，存活合格逻辑数 $K' < \text{target\_k}$，且已执行的逻辑补齐轮数 `< max_logic_replenish_rounds`，且剩余调用预算允许。
* **Python 自动构建 `DiagnosticFeedbackPacket` 追加至 Call 2 重试输入**：
  1. `locked_anchor_ids`：已合格的 $K'$ 个锚点 ID（冻结保留，禁止重复生成）；
  2. `uncovered_anchors_and_mechanisms`：尚未被覆盖的锚点列表与合法机制；
  3. `failure_prescription`（根据上一轮 `Counter(dead_reasons)` 最高频死因由代码确定性注入对应纠偏处方）：
     * `ERR_UNCLOSED_SOLO_GUESS` 居多 $\to$ *“禁止猜测声明者私人的可变实例属性（如颜色、具体时间）；请仅针对阶段中的通用客观操作规程（Type III，给出客观真值并反转）或高显著公共异常（Type II）提案。”*
     * `ERR_OUTSIDER_TRANSPARENT` 居多 $\to$ *“上一批假命题过于离谱或违背公共常识；请改用外行极易混淆的制度误区或同类别高频常规实例。”*
     * `ERR_FRAGILE_MEMORY_TIER3` / `ERR_SCENARIO_BLINDNESS` 居多 $\to$ *“上一批锚点属于易忘的被动背景或视线外偶发盲区；请回退至 L0 整体核心身份/空间符号或各阶段必须亲手操作的核心凭证器物。”*
* 新产出的合格逻辑与已保留池合并，再次运行 3.2 节的多维贪心优选。

### 5.2 表达层局部修复（在 Call 3 之后检查）
* **触发条件**：通过护栏的成句数 $< \min(\text{target\_k}, \text{len(selected\_logics)})$，且修复次数 `< max_expression_repairs`，且未超 `max_total_llm_calls`。
* **操作**：保留已通过护栏的优质句子不动；**仅将未通过护栏的若干条逻辑连同其精确错误码（如 `ERR_STANCE_VIOLATION: B was not present, switch to Q2/Q4 hearsay or analogy`）** 打包发起 1 次轻量局部重写调用。

### 5.3 最终组装与宁缺毋滥交付
* 对所有通过表达层护栏的候选卡片，按 Step 2 的帕累托质量键与维度多样性最终选出前 `target_k` 张，赋予连续编号 `"C1" .. "Ck"`。
* **诚实降级（Graceful Degradation）**：若预算耗尽后合格卡片数为 $1 \le K' < K$，如实交付这 $K'$ 张高质卡片；若 $K' = 0$，返回 `status="no_valid_candidate"` 及完整 `diagnostics` 淘汰记录，**严禁将未通过筛选的劣质废题混入输出充数**。

---

## 6. 建议的代码模块拆分与自检清单 (供编码对表)

建议在仓库中新建一个干净独立的包（如 `src/cfqg/epistemic_gen/`），彻底摆脱旧版图搜索历史包袱，整体代码量控制在 **500~700 行** 以内：

| 建议文件 | 核心职责 | 编码完成后的关键自检点 |
| :--- | :--- | :--- |
| `schema.py` | 放置第 1~4 节的全部 Pydantic Strict Models 与配置类 | 所有评估字段是否已彻底剔除连续浮点数打分？ |
| `prompts.py` | 放置 Call 1 (拆解)、Call 2 (逻辑提案与审计)、Call 3 (四象限造句) 及局部修复的系统提示词与 JSON Schema 注入器 | 提示词中是否已删除“拉黑外行表层要素”、“构造三个切片”和“强制附加 QUD 无关问句”的旧残余？ |
| `selector.py` | **纯 Python 无 LLM 逻辑**：情境数 $S$ 截断、知情权硬路由、三级帕累托计算、自适应非盲区门控、多维贪心优选、死因统计处方生成 | 1. `b_has_instance_access=False` 时若伪造一条 `type1` 输入，代码能否 100% 拦截？<br>2. $S=1, 2, 3$ 三种情境数下的非盲区准入边界单测是否全过？<br>3. $B$ 不在场却选了 `Q1/Q3` 笃定象限时，护栏能否 100% 拦下？ |
| `generator.py` | 串联 Call 1 $\to$ Selector $\to$ (可选逻辑补齐) $\to$ Call 3 $\to$ (可选句式修复) 的主控制器与预算账本 | 1. 纯否定/主观/未来声明能否在 Call 1 后立刻短路退出？<br>2. 总调用次数在任何异常/重试下是否严格 $\le$ `max_total_llm_calls`？ |
| `tests/test_epistemic_gen.py` | 针对确定性筛选器、护栏与五类典型 Claim（同学、独自居家、独自买二手车、假客服、否定同事）的单元测试 | 先用 Scripted Fixture 跑通确定性门控单测，再用真实 LLM 跑 5 条典型 Claim 人工检视卡片自然度。 |
