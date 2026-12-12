# CFQG 生成端

本项目将声明和可选背景转换为反事实挑战卡，输出按优先级排列的 JSON。每张卡包含自然接话、假命题、核验依据和预期回应。先读 [生成端方案](cfqg_生成端方案.md) 可了解数据结构和筛选依据。

## 安装与运行

需要 Python 3.10+。在本目录配置环境变量 `CFQG_BASE_URL` 和 `CFQG_API_KEY`，它们分别提供 Qwen 的 Chat Completions 服务地址和密钥。服务地址通常以 `/v1` 结尾。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
Copy-Item -LiteralPath llm.config.example.json -Destination llm.config.json
.\.venv\Scripts\cfqg-generate.exe "我和你是小学同学。" --context "核验者保留了小学班级名册。"
```

默认使用 Qwen。[模型配置示例](llm.config.example.json) 已填入模型 ID `Qwen3.8-27B-1`，可通过 `--model` 覆盖。可用 `--llm-config` 直接指定示例文件、其它配置文件或已有 CFQG 的配置。如果用本地 `llm.config.json` 的 `base_config` 引用已有配置，路径相对于该文件解析。Qwen 网关通过 Chat Completions 的 JSON Schema 响应格式接收各阶段的约束。

`--config` 接受配置生成参数的 UTF-8 JSON，例如 `{"target_k":3,"max_total_llm_calls":4}`。默认期望 5 张卡，完整走完三个阶段需要 3 次模型调用，默认总预算为 5 次。拆解异常时，若还剩至少 3 次预算，系统以温度 0.0 重试一次。拆解重试、逻辑补齐和表达修复共用总预算。在 PowerShell 中可用 `> result.json` 保存输出。

如需使用 Gemini，传入 `--provider gemini --model <模型ID>`，并配置 `GEMINI_API_KEY` 或 `GOOGLE_API_KEY`。模型 ID 也可通过 `GEMINI_MODEL` 指定。

## 结果与实验记录

| 状态 | 含义 |
| --- | --- |
| `ok` | 至少交付一张通过护栏且去重后的卡片。部分调用失败时仍可返回卡片，异常记录在 `diagnostics.execution_errors`。 |
| `out_of_scope` | 第一阶段判定输入不在研究范围内。 |
| `no_valid_candidate` | 流程正常结束，认知筛选或表达护栏后没有可交付卡片。 |
| `generation_error` | 有接口、响应或结构化数据异常，最终没有可交付卡片。`failed_stage` 指向最后一个记录到执行异常的阶段，CLI 返回退出码 1。 |

提案沿用原声明明说的事实，由 B 在接话中加入一个额外实例值、伴随异常或流程细节。假前提字段只写客观陈述，台词留到造句阶段。单轮目标由可用锚点数和提案预算计算。锚点稀少时，补齐可重用同一锚点的未用机制，并携带已接纳的假前提。跨锚点重复通过规范化文本、包含关系和字符二元组相似度筛除。可核验的单方亲历仍在作用域内，由 B 的实例访问权决定允许的机制。提案须先说明 B 的自然知情渠道及当场核验依据，再填写布尔自检。两项条件有一项不成立时，Python 以 `ERR_IMPLAUSIBLE_PROVENANCE` 淘汰提案，补齐轮可收到对应纠偏提示。外行透明性按普通人只听到声明和假前提时能否识破判断。现实可信的偶发事件和常见规程误区可通过此项筛选。

造句和修复阶段接收假前提、锚点标识、机制与知情引入方式 `b_source_framing`。提案 Schema 按 B 的实例访问权和声明体貌限制引入方式，Python 为造句和修复选用对应的独立视角提示词。潜情境用于提案和审计，判别基准和核验依据用于最终卡片。造句阶段自检假前提极性、保真和衍生追问，并避免附加未经给出的原因或动机。使用传闻或类比引入时，话语应回到 A 本人的经历或当前操作。Python 检查锚点、Type I 字面槽位、语用姿态、角色越界和象限一致性。B 无实例访问权时，拦截直接记忆断言，允许明确来源的传闻或同类经历类比。按原有质量键去重后判断是否需要局部修复。Type I 允许在保持同一错误值的前提下口语化，槽位仍指向最终成句中的字面片段。造句模型通过 11 个字段回传表达及自检，使用 `candidate_id` 对齐锚点。极性判断检查 `b_premise_attitude` 与 `true_claimant_stance`，原声明一致性检查 `claim_compatibility`。修复请求按失败原因携带 `repair_instructions`，规范化后未改写的台词沿用原错因拒绝。实际语义质量可通过运行轨迹复核。

完整轨迹默认启用。配置 `"save_full_trace": false` 可关闭 `trace`，同时保留错误诊断、反馈记录和调用用量。轨迹保存每次拆解草稿及判定、情境、展平锚点、提案原文与筛选结果、排序键、造句与修复前后的候选，以及最终入选 ID。重试恢复的拆解错误保留在诊断中并标记 `recovered: true`。配置、提示词版本、每次调用的系统提示词哈希和可用模型标识支持复核。接口认证信息不写入轨迹。

`total_tokens_used` 仅在所有调用均报告总量时给出。存在缺失时，它为 `null`，可通过 `known_total_tokens`、`usage_complete` 和 `missing_usage_calls` 读取覆盖情况。每次调用记录可用的输入、输出、推理、总 token 数和耗时，已计入服务商总量的推理 token 不另加。整条耗时见 `generation_latency_seconds`。可结合 `cards`、`llm_calls_used` 和 `diagnostics.calls` 离线计算每张有效卡的 token 数、平均调用次数、延迟和反馈触发比例。计算货币成本还需要对应模型的计价口径。

## 在 Python 中调用

```python
from pathlib import Path

from cfqg.epistemic_gen import EpistemicGenerator, GeneratorConfig
from cfqg.epistemic_gen.chat_completions import ChatCompletionsClient

client = ChatCompletionsClient(Path("llm.config.json"))
generator = EpistemicGenerator(client, GeneratorConfig(target_k=3))
result = generator.generate("我上周自己去买了一辆二手车。")
print(result.model_dump_json(indent=2))
```

可实现 `LLMClient.complete()` 接口以接入其它模型或固定响应。一次调用对应一次模型请求，失败时使用 `LLMError` 报告。

## 离线验证

```powershell
python -m pip install -e .
python -m unittest discover -s tests -v
```

情境数量按不同缺口计数，0 个缺口用 1 个情境，1 个缺口用 2 个情境，2 个及以上缺口用 2 或 3 个情境。情境保留原声明和背景中已知的时间、频率与状态。拆解使用 `claim_aspect` 区分已完成的过往经历 `completed_past` 和正在发起或尚未完成的交互 `ongoing_present`。后者在 Schema 和本地校验中锁定 `time_span`。代码根据原声明中明确的时间或参与标记在 Schema 中锁定相应缺口，并在提案和造句阶段检查同一活动的频率及持续性反转。锚点过滤双方自身标签，剔除原声明和背景都未支持的单情境 L0 分支词。锚点稀少时，同一锚点可继续提出不同 Type II 或 Type III 候选，并按内容去重。脚本阶段轮转时各阶段优先放入规程。单条情境最多 200 字符。重复缺口、重复或空情境、字段名串位、异常长的连续 ASCII 拼接、数量不符及审计索引或路径不一致会记录为结构异常。多个候选可引用同一锚点，造句和修复用独立的 `candidate_id` 对应原始候选。语种护栏直接比较原声明与台词的 Unicode 书写系统。离线测试覆盖确定性规则与结构化输出契约，真实 API 跑测用于检查服务端兼容性和样例语义。
