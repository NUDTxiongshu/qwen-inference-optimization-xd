# 竞赛规则与评分摘要

本文提炼自赛题技术方案 PDF 和官方问答澄清，用于指导本地 agent 合规优化。若本文与官方评测脚本或后续通知冲突，以官方材料为准。

## 赛题目标

优化对象是统一容器环境中的 vLLM 0.18.1 推理服务，模型为 Qwen3.5-27B bf16 官方原始权重。初赛聚焦不同输入长度的单请求在线推理服务，并发数固定为 1。

核心目标是在 TTFT P99 和 TPOT P99 均满足 SLA 的前提下，最大化输出吞吐量，并改善显存使用效率与服务稳定性。SLA 是硬性约束，违反某档 SLA 时，该档吞吐量得分直接清零。

## 评测环境

- 硬件：国产 x86 处理器与 DCU 加速卡，初赛为单卡评测环境。
- 软件：Python 3.10.12、PyTorch 2.10.0、vLLM 0.18.1、transformers 5.5.0。
- 模型：Qwen3.5-27B bf16 官方原始权重。
- 其他固定内容：官方 tokenizer、官方 chat template、官方基准测试工具。
- 最终评测只在统一容器环境内执行，宿主机不注入额外库，评测期间禁止从外部网络下载依赖。
- 允许叠加自定义层，包括安装 Python 包和编译 custom kernel，但必须提交改动说明。

## 数据与任务

评测数据集由 LongBench 和 RULER 子集混合重组，按输入长度分为三档：

| 输入长度 | 分值权重 |
| --- | ---: |
| 4k-8k | 20% |
| 8k-16k | 50% |
| 16k-32k | 30% |

任务类型与精度指标：

| 任务类别 | 数据来源 | 任务形态 | 指标 |
| --- | --- | --- | --- |
| 问答 | LongBench | 单文档 QA、多文档 QA | Exact Match |
| 摘要 | LongBench | 单文档长文摘要、多文档摘要 | ROUGE-L |
| 检索 | RULER | 单点检索、多点检索 | Accuracy |
| 聚合 | RULER | 关键词聚合、数值统计 | Accuracy |

评测为黑盒盲测，参赛者无法提前获知完整样本内容和请求顺序。

## 性能指标

性能评测统一使用 `vllm bench serve`。

- Throughput：输出吞吐量，单位为 Output Tokens/s。计算方式为所有完成请求的生成 token 总数除以从第一个请求发出到最后一个请求完成的时间。Prompt token 不计入分子。
- TTFT：客户端端到端首 token 时延，从 HTTP 请求发出到客户端收到第一个生成 token。包含 tokenizer 编码时间和首 token prefill 计算时间。
- TPOT：每条请求从收到第一个 token 到收到最后一个 token 的时间差，除以输出 token 数减 1。输出 token 数为 1 的请求不参与 TPOT 统计。
- TTFT P99：按请求维度统计，各输入长度档分别计算。
- TPOT P99：所有请求的 TPOT 汇入全局池后取 P99，不分档。

## SLA 熔断

SLA 不单独计分，但作为硬约束：

- 各档 TTFT P99 必须小于等于对应档 Baseline TTFT P99 的 1.5 倍。
- 全局 TPOT P99 必须小于等于 Baseline TPOT P99 的 1.5 倍。
- 任一 SLA 指标不达标时，该输入长度档位的吞吐量得分直接清零。
- 若服务完成率下降超过 1%，对应档位也存在清零风险。

不要写死 baseline 数值。PDF 只规定相对 baseline 的门限，具体数值以官方评测为准。

## 吞吐评分

总分 100 分，三档输入长度分别计分：

| 输入长度 | 满分 |
| --- | ---: |
| 4k-8k | 20 |
| 8k-16k | 50 |
| 16k-32k | 30 |

单档相对提升率：

```text
(参赛方案该档吞吐量 - Baseline 该档吞吐量) / Baseline 该档吞吐量
```

单档得分：

```text
该档满分 * (60% + 40% * (1 - e^(-1.3 * 单档相对提升率)))
```

只有通过 SLA 的档位才按上述公式计算吞吐得分。

## 精度约束

精度评测统一使用 OpenCompass，Temperature 固定为 0.0。精度结果不参与吞吐或时延统计，但会作为最终得分系数。

精度下降幅度：

```text
Delta = (Baseline 精度 - 参赛方案精度) / Baseline 精度 * 100%
```

精度系数：

| 精度下降幅度 Delta | 精度系数 |
| --- | ---: |
| Delta <= 1.0% | 1.00 |
| 1.0% < Delta <= 2.0% | 0.97 |
| 2.0% < Delta <= 3.0% | 0.94 |
| 3.0% < Delta <= 5.0% | 0.90 |
| 5.0% < Delta <= 10.0% | 0.85 |
| Delta > 10.0% | 0，该类任务不计分 |

最终得分按吞吐量得分乘以四类任务精度系数均值理解。

## 锁定项

官方 baseline 示例：

```bash
vllm serve Qwen/Qwen3.5-27B --max-model-len 32768
```

以下内容不得调整或绕开：

- 模型权重、tokenizer、tokenizer-mode、chat template。
- `max_tokens`、`temperature=0`、`max-num-seqs`。
- `--max-model-len`、`--max-num-seqs`、`--max-num-batched-tokens`。
- 其他 batch scheduler 相关参数，以及 vLLM 内部 batch scheduler 相关代码。
- bench 的 percentile 统计口径、结果保存选项、结果解析脚本。
- `--served-model-name`、OpenAI API 路径、请求格式、响应格式。
- 平台固定的 host、port、路由。

如果本文与实际评测命令存在差异，以评测脚本和实际评测命令锁定项为准。

## 禁止行为

以下行为属于明确红线：

- 修改采样参数来规避真实推理开销，例如强行调低 max tokens。
- 截断输入、跳过长样本、过滤困难样本。
- 跳层、动态层跳过、early exit。
- 预缓存测试集、答案、中间结果、预生成 token 序列。
- 绕开统一服务接口、评测流程或资源统计路径。
- 引入题目规定外的辅助模型。
- 任何形式的投机解码，包括 draft model、MTP、多头预测、外挂小模型、自训练预测器、基于中间层的 early-exit draft。
- sparse attention。
- 假 token warmup 或用虚假请求预热正式评测路径。
- 修改模型结构、替换模型权重、改变模型推理语义或输出口径。
- 后训练、蒸馏、微调。
- 权重加载前、权重加载后、服务初始化阶段或正式推理前的持久化量化、结构化剪枝、权重重排压缩、模型图重构、模型格式转换或可复用量化权重缓存。
- 结构化剪枝、非结构化剪枝、动态通道跳过、注意力头裁剪、token pruning。
- 推理过程中生成可供后续样本复用的新模型文件、量化权重文件、剪枝权重文件或压缩权重缓存。
- 跨样本复用 KV Cache，或对已写入 KV Cache 做涉及跨样本复用的有损复用。
- 裁剪 CUDA Graph capture 且影响实际模型计算；任何与题目禁止项相关的裁剪都不可行。

## 允许优化边界

允许的优化必须保持模型语义、标准自回归解码流程、服务接口和评测统计口径不变。优先评估以下工程优化：

- Decode 执行路径、kernel 调用、Python 热路径、同步点和内存拷贝优化。
- KV Cache、PagedAttention、cache layout、显存碎片和访问局部性优化。
- DCU custom kernel、Attention 内核、Linear/GEMM 路径和算子融合。
- 推理过程中的非持久化、算子级低精度计算。

低精度计算的允许形态：

- kernel 内部、每步重算、不落盘、不跨请求复用的权重 BF16 到 FP8 临时 cast。
- 算子级临时低精度计算。
- 激活侧动态量化。
- weight tile 在 kernel 内临时 cast。
- KV Cache FP8 量化。

低精度计算的禁止形态：

- 生成 FP8/INT8 权重表示。
- 生成可复用低精度权重副本。
- 在单个请求开始时把 BF16 权重 cast 成 FP8 存在显存，并跨 decode step 复用，即使请求结束释放也不属于 kernel 内部临时转换。

Agent 判断标准：

- 允许的低精度结果必须只在 kernel 内部临时存在，或属于明确允许的 KV Cache 量化。
- 权重低精度副本一旦可跨 kernel step、跨 decode step 或跨请求复用，就不要做。
- 如果优化目标是降低 decode 权重带宽，不能通过请求级 FP8 权重副本实现。
