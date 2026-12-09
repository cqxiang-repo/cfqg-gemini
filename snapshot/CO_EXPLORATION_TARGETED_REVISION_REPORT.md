# CFQG v0.4 Co-Exploration 四项定向修订

## 范围与版本

分支为 `feat/v04-co-exploration`。修订前本地和远端的 HEAD 均为 `dccf72823773f43c09b72739e8e9a35833de7233`。核心代码终点为 `1965d0c5fc6e70ed09ced617e7ffe0fa1f380e40`，此后的交付提交保存复现脚本、原始记录与本报告。

| 检查点 | 提交 | 结果 |
| --- | --- | --- |
| C0 | `dccf7282` | 核对 Co-Exploration 与独立 Phase 1 入口、冻结 Registry、历史实现和实验目录 |
| C1 | `686d7b5f` | 复现并确认 FGD 空结果及失败的非阻断行为，新增闭环与中断回归 |
| C2 | `ff46267e` | 命题和实体来源锚点、动作适用性与缓存 |
| C3 | `2a033664` | 全图 Frontier 短表、旧动作和旧 Idea 的回访 |
| C4 | `1965d0c5` | 路径溯源、假设状态和额外条件 |
| C5 | 交付提交 | 167 项全量测试、21 项定向测试、脚本轨迹及真实本地 FST 与 FrameNet 验证 |

冻结 Registry 的 23 个关系来自 `config/atomic_registry_v1_1.json`，其 Git blob 在起点和核心代码终点均为 `daf342a68f0472e4d979990d9807efa104ad8cbe`。`src/cfqg/registry.py` 的 blob 均为 `82991b39e1bbfd28c658b890c8d49524f294d1bd`。对历史算法、v0.3 和已有实验的差异检查为空。Co-Exploration 仍通过独立入口运行，Phase 1 仍使用原来的节点类型检查。

| 新增或修改文件 | 职责 |
| --- | --- |
| `src/cfqg/co_explore_v04/coexplore.py` | 在现有 Reasoning 和 Expansion 调用中传递短表、锚点、路径引用和必要假设 |
| `src/cfqg/co_explore_v04/semantic.py` | 验证实体原文跨度或已填 FE，保留实体指称来源、角色约束和边的动作来源 |
| `src/cfqg/co_explore_v04/runner.py` | 将增强动作键接到已有预算、日志、接纳和缓存流程 |
| `src/cfqg/co_explore_v04/frontier.py` | 根据新增锚点及 Idea 关系更新动作索引，生成有界短表和曝光记录 |
| `src/cfqg/co_explore_v04/ideas.py` | 保存 Idea 的选定路径、假设引用和额外条件，回访早期 Idea |
| `config.co_exploration.example.json` | 配置短表宽度、配额和回访，原有调用预算继续适用 |
| `tests/test_coexploration.py` | 四项问题的确定性回归 |
| `experiments/co_exploration/targeted/` | 脚本应答、离线复现入口和原始证据 |
| `CO_EXPLORATION_TARGETED_REVISION_REPORT.md` | 修订与验收结果 |

## 1. 本地 FGD 与预算

现有 `ensure_fgd()` 已能将解析错误转换成状态。此次补齐回归覆盖，FGD 结束后无论是否有 Frame/FE，新节点均能交付给 Reasoning。脚本对同一个小学同学样例从根展开两跳。正常、空、不可用和解析异常下，根及两个新增节点各触发一次 FGD，四种模式均实际完成两次 ATOMIC 后回到 Reasoning，最终停止原因为 `reasoning_stop`。空、不可用与异常模式均产生零个 Slot。独立测试确认 `KeyboardInterrupt` 正常传播。

| FGD 来源 | 三个节点的状态 | 是否到达第二次扩展后的 Reasoning | 停止原因 |
| --- | --- | --- | --- |
| 本地解析器测试夹具 | `fgd_ok` × 3 | 是 | `reasoning_stop` |
| 空结果测试夹具 | `fgd_empty` × 3 | 是 | `reasoning_stop` |
| 无资产测试夹具 | `fgd_unavailable` × 3 | 是 | `reasoning_stop` |
| 解析异常测试夹具 | `fgd_error` × 3 | 是 | `reasoning_stop` |
| 本地 FST 与 FrameNet，12,000 Token 默认预算 | `fgd_ok` × 3 | 预算拦住最后一次脚本应答 | `budget` |
| 本地 FST 与 FrameNet，18,000 Token 离线回放预算 | `fgd_ok` × 3 | 是 | `reasoning_stop` |

默认预算回放调用了 5 次脚本应答，累计估算 8,219 Token，最后一轮的输入估算与输出预留未能同时放入剩余额度。另一次回放显式给离线脚本 18,000 Token，用于验证三轮 Reasoning 的完整交付。该回放实际用了 6 次脚本应答，累计估算 11,584 Token。生产示例仍是 12,000 Token、至多 6 次模型调用和 2 次 ATOMIC 扩展。真实本地 FGD 的三个节点得到 21、46、18 个 Slot，其中包含 FrameNet 槽定义，`filled` 字段才表示有字面证据。日志分别保留默认预算拦截和完整闭环。

## 2. 命题、经历和实体锚点

协同入口按锚点来源、关系方向和角色约束筛选动作。`focus_text` 是请求中的建议读法，边会记录它以及单独的显式假设。精确缓存键由锚点、规范化焦点、关系和显式假设组成，目的和 Idea 变化允许复用同一语义结果。以 `M` 开头的实体指称只能来自节点原文或有字面证据的 `filled` FE，物理关系仍需满足其 Registry 子类型。

| Claim 与根 | 执行的动作 | 脚本候选与语义边界 |
| --- | --- | --- |
| 我是你的小学同学。 `N0` 保留 `state` | `N0 HasSubEvent`，焦点为 “The shared schooling described by the relationship.” | `N1` “A and B attended an elementary school lesson together.” 属于可能的共同经历 |
| 同一 Claim，沿 `N1` 展开第二跳 | `N1 HasSubEvent` | `N2` “A and B worked on a small-group classroom exercise.” 保留额外条件 “They were assigned to the same group.” |
| 同一 Claim，`M1` 指向 `N0` 原文的 “elementary school” | `M1 AtLocation` | “An elementary school can be located in a residential neighborhood.” 给出了学校类别的一种一般位置 |
| 我有一辆车。 `M1` 指向 `N0` 原文的 “a car” | `M1 ObjectUse` | “A car can be used to transport people.” 给出通用用途。图中保留所有权命题与用途假设 |
| 我之前买过一辆二手车。 | `N0 HasSubEvent` | 接纳验车和议价两个假设。议价的原始候选把 B 写进 `others`，校验移除了正文未引用的 B |
| 我可能是你以前的邻居。 | 带假设的 `N0 Causes` | “A became familiar with the shared entrance.” 的附加前提是 A 实际住在 B 附近并使用过共同入口。根保留 “may have been” |
| 我不是你的同事。 | 脚本主动停止 | 图保留否定根，扩展和新边均为零 |
| 我帮你改过论文。 | `N0 HasSubEvent` | “A suggested wording changes for B to review.” 范围与协助修改相符 |

每个证据目录包含 `llm_calls.jsonl`（完整 Prompt 和 Response）、`trace.jsonl`（事件轨迹）及 `semantic_run.json`（节点、边、Delta 和 Idea）。各运行的阶段计数、估算 Token 和 FGD 状态见 [回放汇总](experiments/co_exploration/targeted/evidence/summary.json)。`school-experience` 的原始请求顺序是 Analysis → Reasoning → Expansion → Reasoning → Expansion → Reasoning。`school-entity` 和 `ownership` 留存了同轮验证并选择实体指称的过程。补充单测从假设节点的 “library card” 执行了 `ObjectUse`，并拒绝从没有该短语的根注册它。

## 3. Frontier 与跨轮回访

Frontier 保存可执行锚点和关系，默认每轮交付至多 8 项。新 Delta 与活跃 Idea 分别有至多 3 项配额，历史动作占用其余保留项并兼顾局部相关度与最久未展示。短表记录每项来源、入选理由和上次曝光。只有真正传出的 Reasoning 请求更新曝光时间。

120 节点探针第一次实际发送的 Reasoning 上下文为 3,751 字节，1 节点和 120 节点的短表均为 8 项。第一次短表内容如下。

| 来源 | 实际显示 |
| --- | --- |
| `new_delta` | `N0/isAfter`、`N0/HasSubEvent`、`N0/isBefore` |
| `active_idea` | `N105/HinderedBy`、`N105/Causes`、`N105/xReason` |
| `historical_relevance` | `N1/xNeed` |
| `historical_rotation` | `N2/xAttr` |

旧节点 `N105` 由早期 `H1` 引用进入短表。脚本从真正发出的短表选择了 `N105/HinderedBy`，执行结果为 `empty`。未与 H1 关联的 `N2` 随轮转继续以尚未尝试的关系进入短表。后续轮转序列是程序探针记录，第一次选择及扩展另有实际脚本调用记录。回归也覆盖空结果复用，以及 H1 标记 `no_gain` 后 H2 使用原缓存或换焦点执行。

## 4. 条件与多父路径

购车探针从同一根沿 `E1 → E3`（验车）和 `E2 → E4`（查阅验车文件）进入同一个 `N3` “A compared the reported tire wear.”。两个 Idea 分别保存选定的边序列。H1 的假设节点为 `N1,N3`，H2 为 `N2,N3`。与 N3 正文重复的 “If A compared the reported tire wear.” 被去重，额外限定 “B has independent notes.” 仍在二者的 `extra_conditions` 中。拼接无效的边序列会被拒绝。图快照和 Idea 原始记录见 [多父路径探针](experiments/co_exploration/targeted/evidence/path_probe.json)。

小学同学的 Ready 样例把 `N1`、`N2` 保存在 `hypothetical_refs`，引用 `E1 → E2`，保留分到同组的前提。它把 B 能否独立回忆列为未确认前提，并提出可以先问 A 再与 B 的独立回忆核对。

## 5. 测试与复现

运行目录是仓库根目录。全量测试通过 **167/167**，定向测试通过 **21/21**（包含在全量中）。离线回放只走 `FixtureTransport`，脚本检查禁止 socket 建连。真实资产验证使用本地 CPU 上的 `frame-semantic-transformer 1.0.0`、`fst-base` 与 NLTK FrameNet 1.7。所有模型文本应答为脚本夹具，**远程 LLM 请求数为 0**，证据中的 Token 是预算估算。Transformers 提示本地 FST 的 `top_p` 生成参数可能被忽略，实际 Frame/FE 解析继续完成。

```powershell
python scripts/run_tests.py
python -m unittest discover -s tests -p test_coexploration.py -q

$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = "$((Get-Location).Path)/src"
python experiments/co_exploration/targeted/diagnose.py --out runs/co-targeted-offline --fgd-checks

$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$cfqgFgdAssets = '../CFQG_1201/CFQG_FUNDAMENTAL_ALGORITHM/learned_search/models'
python experiments/co_exploration/targeted/diagnose.py --fst-path "$cfqgFgdAssets/fst-base" --nltk-data "$cfqgFgdAssets/nltk_data" --out runs/co-targeted-local --fgd-checks --fixture-total-tokens 18000
```

真实资产回放使用安装了 FST 和 FrameNet 依赖的 Python。对受预算阻断的记录可用同样的命令省略 `--fixture-total-tokens 18000` 复现。回放脚本要求闭环完整，默认预算触发阻断后会以失败退出并保留已保存的快照与日志。

## 6. 仍需人工复核的边界

- “小学同学”到“同上一堂课”是可探索经历，实际成立取决于两人所在班级与时间。小组课堂活动的具体性较高，也更依赖附加前提。程序验证来源、角色、方向约束和假设状态，开放文本的涵盖关系仍需人工审读。
- 实体常识可提示探索方向，其私人区分力有限。学校位置和车辆用途的脚本样例最终停在 `no_gain`。实体子类型由提议与确定性约束共同限定，原文字面匹配只能证明提及。
- Frontier 的词项重合、Idea 来源与邻接启发式已验证可见性和去重。真实模型选取旧节点是否优于 Random 或 Recency，仍需对照数据。默认预算下 FE 较多的请求也可能提前停止。
- 条件去重处理确定性的重述与模板。意译、语义蕴含以及额外条件的现实可确认性仍需审读。
