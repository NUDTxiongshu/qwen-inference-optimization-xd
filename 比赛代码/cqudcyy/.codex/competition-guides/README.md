# 竞赛优化 Agent 指南

本目录用于指导后续 agent 在本地优化 vLLM 框架时遵守竞赛规则。这里的文档不是 vLLM 官方文档，也不是最终提交材料；它们是面向参赛开发与代码 agent 的工作手册。

## 新 Agent 启动 Checklist

1. 读 [`rules-and-scoring.md`](rules-and-scoring.md)，确认锁定项和禁止项。
2. 读 [`experiments/INDEX.md`](experiments/INDEX.md) 顶部“当前快速决策”，确认方向是否已被拒绝。
3. 读 [`optimization-playbook.md`](optimization-playbook.md) 的“后期阶段方向选择”，判断是否仍值得启动实验。
4. 按 [`workflow-orchestration.md`](workflow-orchestration.md) 写清准入假设、风险等级、写作用域、是否需要 worktree 和验证线程。
5. 涉及代码或配置改动时，按 [`build-and-test-runbook.md`](build-and-test-runbook.md) 构建、安装、启动服务。
6. 按 [`validation-checklist.md`](validation-checklist.md) 选择 smoke、低风险、高风险或阶段候选验证等级。
7. 实验结束后按 [`experiment-log.md`](experiment-log.md) 写 EXP 记录，并更新 [`experiments/INDEX.md`](experiments/INDEX.md) 的方向状态、不要重复项或下一步入口。

## 使用原则

本目录按职责分层组织。竞赛目标、锁定项、禁令和官方问答补充统一收敛到 [`rules-and-scoring.md`](rules-and-scoring.md)；线程、worktree、子 agent 和验证职责统一收敛到 [`workflow-orchestration.md`](workflow-orchestration.md)；构建、启动、测试命令统一收敛到 [`build-and-test-runbook.md`](build-and-test-runbook.md)；验证口径和记录模板统一收敛到 [`validation-checklist.md`](validation-checklist.md)。

后续 agent 不应在专项文档中重新解释通用规则。遇到冲突时，以官方材料和规则页为准。

当前实验已进入后期收敛阶段。新 agent 不应重新枚举低成本 runtime 开关、简单 kernel 参数或 TunableOp 单行扩展；先读 [`experiments/INDEX.md`](experiments/INDEX.md) 顶部的“当前快速决策”，再按 [`workflow-orchestration.md`](workflow-orchestration.md) 的后期实验准入门槛判断是否值得启动新实验。

证据解释按服务级 benchmark、重复 A/B、服务级 profile、standalone microbench 的顺序递减。`all 1`、curl 和单个 isolated kernel timing 只能作为 smoke 或准入证据，不能单独作为保留候选结论。

## 文档路由

| 需要做什么 | 先读 | 不必先读 |
| --- | --- | --- |
| 判断能不能做某类优化 | [`rules-and-scoring.md`](rules-and-scoring.md), [`experiments/INDEX.md`](experiments/INDEX.md) | profiling 专项手册 |
| 选择下一条优化方向 | [`experiments/INDEX.md`](experiments/INDEX.md), [`optimization-playbook.md`](optimization-playbook.md) | 构建和长测细节 |
| 拆分线程、worktree 或子 agent | [`workflow-orchestration.md`](workflow-orchestration.md) | DCU/MMAC 细节 |
| 改源码后构建、启动、测试 | [`build-and-test-runbook.md`](build-and-test-runbook.md), [`validation-checklist.md`](validation-checklist.md) | hipprof/MMAC 细节 |
| 采集 trace、PMC 或 kernel timeline | [`hipprof-profiling-guide.md`](hipprof-profiling-guide.md) | 提交材料清单 |
| 排查 DCU/DTK 环境、驱动或硬件事实 | [`dcu-dtk-optimization-guide.md`](dcu-dtk-optimization-guide.md) | 实验模板 |
| 设计 BF16/MMAC custom kernel | [`mmac-kernel-optimization-guide.md`](mmac-kernel-optimization-guide.md) | 常规 runtime 开关记录 |
| 写实验记录或更新方向结论 | [`experiment-log.md`](experiment-log.md), [`experiments/INDEX.md`](experiments/INDEX.md) | 构建手册正文，除非本轮实际构建 |
