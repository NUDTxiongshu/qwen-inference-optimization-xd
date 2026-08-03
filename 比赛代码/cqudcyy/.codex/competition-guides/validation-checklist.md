# 验证与提交前检查清单

每次 agent 修改 vLLM 后，按本文检查合规性、性能、精度和可复现性。只新增文档时不需要运行代码测试；涉及代码或 kernel 的改动必须补充相应验证。

## 改动前合规检查

- 改动是否保持官方 Qwen3.5-27B bf16 权重不变。
- 改动是否保持 tokenizer、tokenizer-mode、chat template 不变。
- 改动是否保持 OpenAI API 路径、请求格式、响应格式、served model name 不变。
- 改动是否保持 `max_tokens`、`temperature=0`、`max-model-len`、`max-num-seqs`、`max-num-batched-tokens` 等锁定项不变。
- 改动是否保持标准自回归解码流程，不引入投机解码或辅助模型。
- 改动是否没有修改 bench 统计口径、percentile、结果保存和解析逻辑。

## 禁止项检查

完整禁止项以 [`rules-and-scoring.md`](rules-and-scoring.md) 为准。每次改动至少确认没有引入以下行为：

- 截断输入、跳过长样本、过滤困难样本。
- 跳层、动态通道跳过、动态层跳过、early exit。
- token pruning、注意力头裁剪、结构化或非结构化剪枝。
- 预缓存测试集、答案、中间结果或预生成 token 序列。
- 持久化量化权重、剪枝权重、压缩权重缓存、模型图重构或模型格式转换。
- sparse attention、假 token warmup、跨样本 KV Cache 复用、影响实际模型计算的 CUDA Graph 裁剪。
- 跨 kernel step、跨 decode step 或跨请求复用的低精度权重副本。
- 针对盲测数据的 if-else 规则。
- 评测期间需要从外部网络下载依赖。

## 性能验证

性能评测应尽量对齐官方口径：

- 使用 `vllm bench serve` 压测服务。
- 分别记录 4k-8k、8k-16k、16k-32k 三档输出吞吐。
- 分别记录三档 TTFT P99。
- 记录全局 TPOT P99。
- 记录服务完成率、错误请求、OOM、异常日志。
- 记录峰值显存、显存碎片或可用显存变化。

证据分级：

- `all 1`、单任务 `1` 条 accuracy 和 curl 只用于 smoke，不作为收益结论。
- standalone microbench、isolated kernel timing 或 `rocblas-bench` 只能作为候选准入证据，不足以证明服务级收益。
- `all 10` 可用于低风险配置初筛，但小幅收益必须通过重复 A/B 确认。
- 高风险 kernel、低精度、KV Cache、PagedAttention、Attention/Linear routing 和显存管理改动必须跑分档吞吐和多任务 accuracy。
- 阶段候选必须用全量或接近全量测试确认 SLA、完成率、显存和精度。

小幅收益 A/B 协议：

- 使用同一份源码、同一 wheel 构建方式、同一 `start_vllm.sh`、同一环境变量和同一日志记录规则。
- 对比 baseline 与 candidate 时，记录两边的 commit/diff、wheel install 时间、服务启动日志、curl 结果和 DCU 状态。
- 低风险候选至少使用 `baseline -> candidate -> baseline` 或 `candidate -> baseline -> candidate` 的交叉顺序，避免单次服务状态、warmup、残留进程或噪声误判。
- 高风险候选先跑 smoke，再跑分档 throughput 和 accuracy；如果任何一档 TTFT/TPOT/完成率/显存明显回归，停止叠加新优化。
- 若 Output Tokens/s 提升小于运行噪声，或 TPOT/TTFT 改善只出现在单轮结果中，结论应写为“待复测”或“无服务级收益”，不要标为保留候选。
- 记录 benchmark 原始日志路径，不只记录手工摘抄数字。

SLA 判断：

```text
TTFT P99 <= 对应档 Baseline TTFT P99 * 1.5
TPOT P99 <= 全局 Baseline TPOT P99 * 1.5
```

不要写死 baseline 数值。baseline 数据应来自官方评测或同环境实测记录。

## 精度验证

- 精度评测使用 OpenCompass 或与官方一致的任务口径。
- Temperature 必须为 0.0。
- 分别记录问答、摘要、检索、聚合四类任务精度。
- 计算相对 baseline 的精度下降 Delta。
- 若任一类 Delta 超过 1%，必须说明原因并评估是否值得保留。
- 若任一类 Delta 超过 10%，该类任务不计分，应视为严重回归。

精度下降公式：

```text
Delta = (Baseline 精度 - 参赛方案精度) / Baseline 精度 * 100%
```

## Benchmark 记录模板

每项性能实验至少记录到 [`experiments/`](experiments/) 下对应实验文件：

- 改动目标和关键代码路径。
- 预期影响的指标：吞吐、TTFT P99、TPOT P99、显存、完成率或精度。
- 与 baseline 或上一版的对比结果。
- 是否引入环境变量、第三方库、custom kernel、`serve_args.txt` 或 `build_vllm.sh`。
- 是否存在精度风险，以及对应验证方法。

```markdown
## 实验记录

- 日期：
- 分支或提交：
- 改动摘要：
- 关键代码路径：
- 环境：
- 启动命令：
- 是否使用 custom kernel：
- 是否使用自定义环境变量：

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k |  |  |  |  |  |  |
| 8k-16k |  |  |  |  |  |  |
| 16k-32k |  |  |  |  |  |  |

精度结果：

| 任务类别 | Baseline | 当前方案 | Delta | 精度系数 |
| --- | ---: | ---: | ---: | ---: |
| 问答 |  |  |  |  |
| 摘要 |  |  |  |  |
| 检索 |  |  |  |  |
| 聚合 |  |  |  |  |

结论：
```

## 环境变量说明

如果方案依赖自定义环境变量，必须同步记录：

| 环境变量 | 取值 | 作用 | 配置原因 | 是否评测必需 |
| --- | --- | --- | --- | --- |
|  |  |  |  |  |

未提交说明文档但实际使用自定义环境变量，可能导致提交不完整或评测无效。

## 第三方代码与依赖

- 使用第三方库、公开算法、开源代码或引用他人源码时，必须在说明文档和项目 README.md 文件头部明确标注。
- 任何新增依赖必须能在统一容器中离线可用，不能依赖评测阶段联网下载。
- custom kernel 必须提供清晰编译脚本和失败排查说明。

## 提交前材料检查

- 完整源代码和编译脚本已包含。
- 在指定环境中完成源码编译并确认成功。
- 优化方案说明文档已说明技术路线、贡献分析和优化点汇总。
- 自定义环境变量说明文档已覆盖所有实际使用变量。
- 第三方知识产权、开源代码、公开算法或第三方库已明确标注。
- 性能对比数据已覆盖三档输入长度、TTFT P99、TPOT P99、吞吐、完成率和显存。
- 精度对比数据已覆盖问答、摘要、检索、聚合四类任务。
