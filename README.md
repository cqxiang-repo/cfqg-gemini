# CFQG v0.4 双空间协同探索审阅包

这份材料固定在 `feat/v04-co-exploration` 的 `6038038678765fa6acb5db09592ff2e55bbaba21`，整理日期为 2026-12-09。当前研究目标是从一条 A 对 B 作出的 Claim 中，找出值得进一步检验的亲历知识方向。现有实现输出 Knowledge Candidates。

## 给 Gemini 的阅读顺序

1. [当前方案](01_当前方案.md) 汇总实际流程、数据接口、停止条件和验证结果。
2. [审阅任务](02_Gemini_审阅任务.md) 给出六项复核问题、建议证据和审阅输出格式。
3. [ATOMIC 关系清单](03_ATOMIC_关系与开放条件.md) 列出 23 个 Registry 条目以及协同入口的开放条件。
4. [本轮修订报告](snapshot/CO_EXPLORATION_TARGETED_REVISION_REPORT.md) 记录四项修改、测试结果和现有局限。
5. [证据汇总](snapshot/experiments/co_exploration/targeted/evidence/summary.json) 按案例索引原始请求、脚本应答、搜索轨迹和语义图。

`snapshot/` 保存固定提交的源码、示例配置、定向测试与原始回放日志。`design_reference/` 保存初版实施规范和四项修订原案，供追溯设计意图。 [初版实施规范](design_reference/01_双空间实施规范_v1.md) · [四项修订原案](design_reference/02_四项定向修订原案.md)

文本应答来自固定脚本。七组完整回放的 Frame 与 FE 来自实际运行的本地 FST 和 FrameNet。审阅包内是可分享的定向验证材料，复制自固定提交，使用空白示例配置。根目录的离线复现方法见[当前方案](01_当前方案.md#离线复现)。

[GitHub 固定提交](https://github.com/cqxiang-repo/CFQG/tree/6038038678765fa6acb5db09592ff2e55bbaba21)

## 反事实挑战生成端

[生成端实现与运行说明](generator/README.md) 包含独立的 Python 包、模型配置示例和离线测试。
