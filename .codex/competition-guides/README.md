# 竞赛优化 Agent 指南

本目录用于指导后续 agent 在本地优化 vLLM 框架时遵守竞赛规则。这里的文档不是 vLLM 官方文档，也不是最终提交材料；它们是面向参赛开发与代码 agent 的工作手册。

## 阅读顺序

1. 先读 [`rules-and-scoring.md`](rules-and-scoring.md)，确认竞赛目标、评分方式、SLA、精度约束和禁止事项。
2. 再读 [`optimization-playbook.md`](optimization-playbook.md)，选择合规且高收益的优化方向。
3. 需要拆分线程、worktree、子 agent 或验证职责时，读 [`workflow-orchestration.md`](workflow-orchestration.md)。
4. 需要编译、安装、启动服务或运行测试时，读 [`build-and-test-runbook.md`](build-and-test-runbook.md)。
5. 需要结合 DCU/DTK 硬件特性、健康检查或库路径做判断时，读 [`dcu-dtk-optimization-guide.md`](dcu-dtk-optimization-guide.md)。
6. 需要定位 DCU kernel、timeline 或 PMC 性能瓶颈时，读 [`hipprof-profiling-guide.md`](hipprof-profiling-guide.md)。
7. hipprof 确认 BF16 矩阵计算热点后，再读 [`mmac-kernel-optimization-guide.md`](mmac-kernel-optimization-guide.md)。
8. 每次改动前后读 [`validation-checklist.md`](validation-checklist.md)，确认没有触碰规则红线，并记录测试与性能结果。

## 使用原则

本目录按职责分层组织。竞赛目标、锁定项、禁令和官方问答补充统一收敛到 [`rules-and-scoring.md`](rules-and-scoring.md)；线程、worktree、子 agent 和验证职责统一收敛到 [`workflow-orchestration.md`](workflow-orchestration.md)；构建、启动、测试命令统一收敛到 [`build-and-test-runbook.md`](build-and-test-runbook.md)；验证口径和记录模板统一收敛到 [`validation-checklist.md`](validation-checklist.md)。

后续 agent 不应在专项文档中重新解释通用规则。遇到冲突时，以官方材料和规则页为准。

## 文档用途

- `rules-and-scoring.md`：竞赛规则摘要和官方问答补充后的合规边界，适合改动前快速确认。
- `optimization-playbook.md`：优化路线建议，适合拆解开发任务。
- `workflow-orchestration.md`：主协调线程、worktree 实验线程、子 agent、验证线程和后续 skill 的编排手册。
- `build-and-test-runbook.md`：编译安装、服务启动、分层测试和长任务运行规范。
- `dcu-dtk-optimization-guide.md`：DCU/DTK 硬件参数、健康检查、kernel 编写和库路径补充手册。
- `hipprof-profiling-guide.md`：DCU kernel、timeline 和 PMC 性能瓶颈定位手册。
- `mmac-kernel-optimization-guide.md`：BOWEN DCU MMAC/TensorCore custom kernel 优化判断与实现约束。
- `validation-checklist.md`：验证与提交前检查，适合每轮实验后记录结果。
- `experiment-log.md`：实验记录指南和模板入口。
- `experiments/`：单次实验记录目录，一个实验一个文件，适合保存线程、worktree、测试命令和结果结论。
