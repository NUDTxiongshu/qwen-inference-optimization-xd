# 优化工作流编排手册

本文定义 vLLM 竞赛优化时如何编排主协调线程、worktree 实验线程、子 agent、验证线程和后续 skill。它是流程手册，不替代 [`rules-and-scoring.md`](rules-and-scoring.md)、[`build-and-test-runbook.md`](build-and-test-runbook.md) 或 [`validation-checklist.md`](validation-checklist.md)。

## 何时读

读本文的情况：

- 准备启动新实验，需要写清准入假设、风险等级、写作用域和是否已有拒绝结论。
- 需要决定主协调线程、worktree 实验线程、子 agent 和验证线程如何分工。
- 需要判断高风险改动是否必须进入独立 worktree，或为什么当前线程可以例外承载。

不必先读本文的情况：

- 只是运行构建、安装、服务或 benchmark；直接读 [`build-and-test-runbook.md`](build-and-test-runbook.md)。
- 只是判断 benchmark 是否足以保留候选；直接读 [`validation-checklist.md`](validation-checklist.md)。

## 角色与职责

### 主协调线程

当前主线程是决策中枢，只负责：

- 拆分优化任务和确认合规边界。
- 创建或指派 worktree 实验线程。
- 审查实验线程 diff、日志和测试结果。
- 决定是否合并、回滚或继续实验。
- 维护 [`experiment-log.md`](experiment-log.md) 中的记录规则，并将单次实验结论写入 [`experiments/`](experiments/)。

主协调线程不直接跑长测，不并发启动多个服务实例，不在没有证据时推动高风险 kernel/MMAC 改动。

### worktree 实验线程

每个可并行优化方向使用一个独立 Codex worktree 线程。推荐方向名：

- `decode-python-overhead`
- `kv-pagedattention`
- `hipblaslt-cache`
- `hipprof-baseline`
- `mmac-bf16-kernel`

创建规则：

- 线程命名格式为 `vllm-cscc/<方向>/<日期或序号>`，例如 `vllm-cscc/kv-cache/exp01`。
- 文档和 agent 规则提交后，创建 worktree 时默认从当前已提交基线或目标分支启动。
- 只有当实验必须携带尚未提交的本地改动时，才显式选择从 `working-tree` 启动，并在实验记录中说明原因。
- 每个实验线程必须有明确写作用域，不允许多个线程同时修改同一模块。
- 实验线程完成后输出改动文件、优化假设、合规判断、测试建议和是否建议合并。

### 子 agent

子 agent 只用于单个线程内部的短生命周期任务：

- `explorer`：只读探索，定位代码路径、热点候选、风险点和是否需要 hipprof。
- `worker`：限定文件范围的小 patch，不得跨模块扩散。

子 agent 规则：

- 不把阻塞主线的关键任务交给子 agent。
- 不让两个 worker 修改同一文件或同一职责边界。
- worker 必须知道代码库中可能存在其他并行改动，不得 revert 他人改动。
- 高风险 kernel/MMAC 改动只有在主协调线程给出明确文件范围和验证要求后才可交给 worker。

### 验证线程

构建、安装、启动服务、吞吐测试和精度测试只能由一个验证线程串行执行。单卡资源不允许并发测试。

验证线程负责：

- 按 [`build-and-test-runbook.md`](build-and-test-runbook.md) 构建、安装、启动服务和运行测试。
- 记录日志路径、命令、开始时间、服务状态和 DCU 状态。
- 按 [`validation-checklist.md`](validation-checklist.md) 汇总吞吐、TTFT P99、TPOT P99、完成率、显存和精度。
- 将结果回填到 [`experiments/`](experiments/) 下对应实验文件。

验证线程不得在测试中重新安装 wheel，不得并发跑多个吞吐或精度测试，不得删除当前测试日志。

## 标准流程

### 1. 任务准入

主协调线程先读：

1. `AGENTS.md`
2. [`rules-and-scoring.md`](rules-and-scoring.md)
3. [`optimization-playbook.md`](optimization-playbook.md)
4. [`experiments/INDEX.md`](experiments/INDEX.md)
5. [`validation-checklist.md`](validation-checklist.md)

任务准入必须明确：

- 优化假设。
- 风险等级：低风险、高风险、profiling-only。
- 涉及代码路径或预期写作用域。
- 预期影响指标：吞吐、TTFT P99、TPOT P99、显存、完成率或精度。
- 禁止项检查结论。
- 既有实验索引结论：是否已有相同方向、是否已拒绝、是否需要新证据才能重试。
- 是否需要 hipprof 证据。

后期实验还必须通过更严格的收益准入。当前实验台账已经排除了大量低成本开关、TunableOp 单行扩展、简单 launch 参数和 runtime env 方向；新实验不得只凭直觉或单个 microbench 启动。准入说明必须补充：

- 当前热点占比或调用频次证据，最好来自最近一次服务级 profile、HIPOPS timeline、rocBLAS trace 或 compile artifact attribution。
- 理论收益上限估算，例如 `热点占比 * 预期 kernel 加速幅度`，并说明该上限是否足以超过 benchmark 噪声。
- 为什么既有 `INDEX.md` 的已拒绝结论不适用，是新 profile 证据、不同实现路径、不同验证目标，还是不同输入长度档位。
- 预计影响的主指标：TTFT P99、TPOT P99、Output Tokens/s、完成率、峰值显存或精度。
- 最低服务级保留门槛。低风险配置至少要在 `all 10` 中超过噪声并不损害 SLA；高风险 kernel/低精度/显存改动必须有分档吞吐和精度验证计划。

证据优先级按以下顺序解释：

1. 竞赛脚本服务级 benchmark 和 accuracy A/B。
2. 同环境、同 wheel、同启动参数的重复 A/B。
3. 服务级 profile 或 trace attribution。
4. standalone microbench、isolated kernel timing、单轮 `all 1` smoke。

只有第 4 类证据时，默认只能进入只读探索或 feasibility probe，不能声明收益，也不能合并 runtime 候选。

没有 profiling 或代码证据时，不启动高风险 kernel、MMAC、低精度或 scheduler-adjacent 改动。
若 [`experiments/INDEX.md`](experiments/INDEX.md) 已将某方向标为 `已拒绝`，不得重复实现同一路线；只有在有新的 profile 证据、不同实现路径或不同验证目标时，才能作为新实验重开。

### 2. 探索阶段

探索阶段可以由主线程或 `explorer` 子 agent 完成，只读不改文件。

输出必须包含：

- 热点路径或候选调用链。
- 候选文件和函数范围。
- 风险点和锁定项影响。
- 是否需要 hipprof、PMC 或 dccobjdump。
- 下一步建议：停止、继续 profiling、创建 worktree 实现或先做环境健康检查。

当前环境没有 `rg`，搜索统一使用 `find`、`grep`、`sed`、`awk` 或针对性 Python/package 命令。

### 3. 实现阶段

实现阶段只在独立 worktree 实验线程或明确授权的 worker 中进行。

要求：

- 每个实验只验证一个主要假设。
- 写作用域必须在任务提示中写清楚。
- 高风险源码改动、custom kernel、低精度、KV Cache、PagedAttention、Attention/Linear kernel 和 runtime routing 改动必须使用独立 worktree 或明确记录为什么不能使用 worktree。
- 主协调线程原则上不直接承载长时间实现和验证；如果因单卡资源或上下文需要在当前线程执行，实验记录必须写明原因、当前 diff 范围和回滚点。
- 不修改模型权重、tokenizer、chat template、服务接口、评测脚本、锁定参数或 batch scheduler 语义。
- 新增依赖、环境变量、custom kernel、`serve_args.txt` 或 `build_vllm.sh` 必须同步记录原因。
- worker final 必须列出改动文件、优化假设、合规判断、风险和建议测试命令。

### 4. 验证阶段

验证线程按风险选择测试等级：

- profiling-only：只采集 profile，不作为收益结论。
- 低风险：`./run_throughput.sh all 10`，加 `hotpotqa 10` 和 `retrieval_multi_point 10`。
- 高风险：三档吞吐小样本和四类精度小样本。
- 阶段候选：全量 `./run_throughput.sh` 和 `./run_accuracy.sh`。

构建、服务和测试必须串行。若服务异常、curl 失败、DCU 状态异常或安装失败，停止后先保存现场，再定位问题。

### 5. 合并阶段

主协调线程只合并满足以下条件的改动：

- 竞赛脚本结果显示收益或明确稳定性改善。
- TTFT P99、TPOT P99、完成率、显存和精度没有不可接受回归。
- 合规边界清楚，人工参赛者能解释每一处改动。
- 实验记录完整，包含命令、日志路径和对比数据。

若收益只出现在 hipprof 中，但不体现在竞赛脚本中，默认不保留该优化。
若收益只出现在 standalone microbench、单个 kernel timing 或 `all 1` smoke 中，默认不保留为候选配置；最多作为下一轮 profile 或更强 A/B 的准入证据。

## 提示模板

### Explorer 子 agent

```text
只读探索任务。请先读 AGENTS.md 和 .codex/competition-guides/README.md。
目标问题：<要定位的问题>
限制：不要修改文件，不要运行会改变仓库状态的命令，不要使用 rg。
请输出：
1. 热点路径或候选调用链。
2. 候选文件和函数。
3. 合规/精度/性能风险。
4. 是否需要 hipprof、PMC 或 dccobjdump。
5. 下一步建议。
```

### Worker 子 agent

```text
实现任务。你不是代码库中唯一的 worker，不要 revert 他人改动；请适配已有改动。
必须先读 AGENTS.md、rules-and-scoring.md、optimization-playbook.md 和 validation-checklist.md。
写作用域：<文件或模块范围>
优化假设：<具体假设>
禁止：不得修改模型权重、tokenizer、chat template、服务接口、评测脚本、锁定参数或 batch scheduler 语义。
完成时请列出：
1. 改动文件。
2. 优化假设和实现摘要。
3. 合规判断。
4. 风险和回滚点。
5. 建议测试命令。
```

### 验证线程

```text
验证任务。单卡测试必须串行，不得并发启动服务或运行多个 benchmark。
候选来源：<thread/worktree/branch/diff>
测试等级：<profiling-only/低风险/高风险/阶段候选>
日志目录：<绝对路径>
请按 build-and-test-runbook.md 构建、安装、启动服务和测试。
完成时请回填 experiments/ 下对应实验文件需要的吞吐、TTFT P99、TPOT P99、完成率、显存、精度、命令和日志路径。
```

## 经验沉淀规则

每个实验结束前，主协调线程或验证线程必须做一次经验复盘，并写入 [`experiments/`](experiments/) 下对应实验文件：

- 有效做法。
- 无效做法。
- 踩坑与原因。
- 新发现的环境事实。
- 测试成本和资源占用。
- 下一步建议。

经验按以下规则归档：

| 经验类型 | 归档位置 |
| --- | --- |
| 规则、禁令、合规边界 | [`rules-and-scoring.md`](rules-and-scoring.md) |
| 线程、worktree、子 agent、验证职责 | 本文 |
| 构建、安装、服务启动、测试命令 | [`build-and-test-runbook.md`](build-and-test-runbook.md) |
| hipprof、PMC、timeline、profile 方法 | [`hipprof-profiling-guide.md`](hipprof-profiling-guide.md) |
| DCU、DTK、驱动、硬件健康事实 | [`dcu-dtk-optimization-guide.md`](dcu-dtk-optimization-guide.md) |
| 方向级结论、已拒绝路线、保留候选、后续入口 | [`experiments/INDEX.md`](experiments/INDEX.md) |
| 单次实验数据、失败记录、临时观察 | [`experiments/`](experiments/) 下对应实验文件 |

升级门槛：

- 同类经验重复出现 2 次，才更新流程或专项文档。
- 单次经验如果造成明显时间损失、错误方向、合规风险或测试污染，可以立即更新流程或专项文档。
- 未达门槛的单次观察只保留在单次实验文件；如果会影响后续方向选择，则同步到 [`experiments/INDEX.md`](experiments/INDEX.md)，但不写入长期规则。

每次任务结束前，agent 必须回答：

1. 这次有什么可复用经验？
2. 该经验应该进台账、流程文档，还是暂不固化？
3. 是否达到更新 skill 的门槛？
4. 是否需要更新 [`experiments/INDEX.md`](experiments/INDEX.md) 的方向状态、不要重复项或后续建议？

## Skill 固化策略

短期不创建 skill，优先让 `.codex/competition-guides` 成为唯一事实来源。

当至少完成一次真实优化闭环后，再创建个人 skill `vllm-competition-optimizer`。该 skill 只放流程性知识：

- 阅读顺序。
- 任务准入模板。
- 线程和子 agent 分工模板。
- 实验记录模板入口：[`experiment-log.md`](experiment-log.md)。
- 禁止项检查入口。

具体赛题规则仍保留在 `.codex/competition-guides`，skill 只引用这些文档，避免规则复制后过期。

创建要求：

- 默认路径为 `${CODEX_HOME:-$HOME/.codex}/skills/vllm-competition-optimizer`。
- 必须使用 `skill-creator` 的 `init_skill.py` 初始化。
- `SKILL.md` 保持短小，只要求先读仓库 `AGENTS.md` 和 `.codex/competition-guides/README.md`。
- `description` 必须覆盖触发场景：vLLM CSCC 竞赛优化、worktree 实验、profiling、验证台账、agent 编排。
- 不复制具体赛题规则、测试命令表或性能结论。
- 如果要更新 skill，必须先更新仓库文档，再更新 skill，使 skill 只引用最新文档。

验证要求：

- 创建或更新 skill 后运行 `quick_validate.py`。
- 对非微小更新，使用新子 agent 做 forward-test，提示应接近真实请求，例如：`Use $vllm-competition-optimizer at <path> to plan a vLLM CSCC profiling-only task.`
- forward-test 通过标准：新 agent 能找到规则文档、提出正确线程分工、明确单卡测试串行化、不复制旧规则、不使用 `rg`。

## 启动节奏

1. 第一次只做文档级演练：拆一个只读 profiling 任务，不做代码改动。
2. 第一次真实优化只允许一个 worktree 实验线程和一个验证线程。
3. 闭环稳定后，最多允许两个实现 worktree 并行。
4. 单卡测试始终串行；服务启动、wheel 安装、吞吐和精度测试不得并行。
