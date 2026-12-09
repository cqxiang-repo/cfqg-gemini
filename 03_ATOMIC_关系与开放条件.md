# ATOMIC Registry 与本版开放条件

Registry 冻结了 23 种关系及其含义。同一个锚点的可用关系由来源、关系类型和角色决定。协同入口对 `state` 与 `situation` 均允许尝试适用的事件和社会关系，实际是否有候选由具体语义决定。独立 Phase 1 入口仍使用 Registry 原本的 `input_kinds`。

下表的关系方向取自固定源码快照的 Registry。常规协同扩展共可使用 22 种命题输出关系。第 23 种 `isFilledBy` 是填空专用关系，协同图扩展会返回 `filler_only`。各关系还受图深度、候选角色、语义方向、条件和预算的约束。

[冻结 Registry 原始定义](snapshot/config/atomic_registry_v1_1.json) · [协同入口资格检查](snapshot/src/cfqg/co_explore_v04/semantic.py)

## 事件关系

| 关系 | Registry 原始输入类型 | 关系方向与要求 | 协同入口要求 |
| --- | --- | --- | --- |
| `isAfter` | `situation` | 头事件在尾事件之后；尾项是较早发生的事件 | 命题或经历锚点，按对应方向尝试 |
| `HasSubEvent` | `situation` | 尾项描述头事件的可能组成活动 | 命题或经历锚点，按对应方向尝试 |
| `isBefore` | `situation` | 头事件在尾事件之前；尾项是较晚发生的事件 | 命题或经历锚点，按对应方向尝试 |
| `HinderedBy` | `situation` | 尾项是可能阻碍实现头事件或目标的事件/条件 | 命题或经历锚点，按对应方向尝试 |
| `Causes` | `situation` / `state` | 头项可能引起尾项的结果；不限于社会交互 | 命题或经历锚点，按对应方向尝试 |
| `xReason` | `situation` | 尾项为头事件发生的可能解释性原因 | 命题或经历锚点，按对应方向尝试 |
| `isFilledBy` | `situation` | 对包含明确空缺的事件模板提供词语/实体填充 | 填空专用，常规 ATOMIC 扩展关闭 |

## 社会关系

| 关系 | Registry 原始输入类型 | 关系方向与要求 | 协同入口要求 |
| --- | --- | --- | --- |
| `xNeed` | `situation` | X 完成头事件之前可能需要的行动/前提 | 命题锚点绑定 X |
| `xAttr` | `situation` | 依据事件，X 可能被认为具有的人格/人物特征 | 命题锚点绑定 X |
| `xEffect` | `situation` | 情境之后 X 可能受到的行为或状态影响 | 命题锚点绑定 X |
| `xReact` | `situation` | 情境之后 X 可能产生的情绪反应 | 命题锚点绑定 X |
| `xWant` | `situation` | 情境之后 X 可能希望做什么 | 命题锚点绑定 X |
| `xIntent` | `situation` | X 进行某行为或参与情境时可能具有的目的/意图 | 命题锚点绑定 X |
| `oEffect` | `situation` | 情境对 X 之外参与者可能产生的行为或状态影响 | 命题锚点同时绑定 X 和实际的 Other |
| `oReact` | `situation` | 情境中其他参与者可能产生的情绪反应 | 命题锚点同时绑定 X 和实际的 Other |
| `oWant` | `situation` | 情境之后其他参与者可能希望做什么 | 命题锚点同时绑定 X 和实际的 Other |

## 物理与实体关系

| 关系 | Registry 原始输入类型 | 关系方向与要求 | 协同入口要求 |
| --- | --- | --- | --- |
| `ObjectUse` | `entity` | 物品可能具有的常见或非典型可行用途 | 来源可验证的实体指称，子类型为 `object` / `artifact` / `tool` |
| `AtLocation` | `entity` | 实体通常可能出现在什么地点 | 来源可验证的实体指称 |
| `MadeUpOf` | `entity` | 实体可能包含的部分、材料或成分 | 来源可验证的实体指称 |
| `HasProperty` | `entity` | 实体通常可能具备的性质 | 来源可验证的实体指称 |
| `CapableOf` | `entity` | 生命体或可施力自然实体通常具备的能力 | 来源可验证的实体指称，子类型为 `person` / `animal` / `natural_force` |
| `Desires` | `entity` | 有感知主体通常希望得到或实现什么 | 来源可验证的实体指称，子类型为 `person` / `animal` |
| `NotDesires` | `entity` | 有感知主体通常不希望什么 | 来源可验证的实体指称，子类型为 `person` / `animal` |
