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

`--config` 接受配置生成参数的 UTF-8 JSON，例如 `{"target_k":3,"max_total_llm_calls":4}`。默认期望 5 张卡，完整走完三个阶段需要 3 次模型调用，含补齐与修复时最多 5 次。在 PowerShell 中可用 `> result.json` 保存输出。

如需使用 Gemini，传入 `--provider gemini --model <模型ID>`，并配置 `GEMINI_API_KEY` 或 `GOOGLE_API_KEY`。模型 ID 也可通过 `GEMINI_MODEL` 指定。

结果状态为 `ok`、`out_of_scope` 或 `no_valid_candidate`。达到预算后返回已通过筛选的卡片。诊断记录每次调用用量、候选淘汰原因和反馈内容。总 token 数按服务端报告汇总，单次用量缺失时对应项为 `null`。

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
$env:PYTHONPATH = "$PWD/src"
python -m unittest discover -s tests -v
```

情境数量采用方案第 2.1 节的映射，0、1、至少 2 个缺口分别对应 1、2、3 个情境。多个候选可引用同一锚点，造句和修复用独立的 `candidate_id` 对应原始候选。语种护栏由模型语种自检与代码的 Unicode 书写系统检查共同构成。
