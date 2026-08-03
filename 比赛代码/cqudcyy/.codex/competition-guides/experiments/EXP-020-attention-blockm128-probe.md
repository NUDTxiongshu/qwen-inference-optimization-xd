# 实验：EXP-020 attention-blockm128-probe

- 日期：2026-07-08
- 分支或提交：`main` / `99d6583`
- 风险等级：microbenchmark-only
- 改动摘要：无源码改动；直接调用 `kernel_unified_attention_2d` 比较 EXP-017 当前 `BLOCK_M=64` 与更大的 `BLOCK_M=128/256`。
- 关键代码路径：`vllm/v1/attention/ops/triton_unified_attention.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。只做随机张量 kernel microbenchmark。
- 是否使用 custom kernel：使用仓库已有 Triton attention kernel；未新增第三方 kernel。
- 是否使用自定义环境变量：否。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-016 只探测到 `BLOCK_M=64`，没有测试更大的 128/256。EXP-018 中 `kernel_unified_attention_2d` 仍是最大单个 kernel，若更大的 `BLOCK_M` 能进一步减少 q-block 数量且不损失 occupancy，可能继续降低 TTFT。

## 命令

Standalone 构造 Qwen3.5 full-attention prefill shape：

- `num_query_heads=24`
- `num_kv_heads=4`
- `head_size=256`
- `block_size=16`
- `TILE_SIZE=16`
- single sequence

直接调用 `kernel_unified_attention_2d`，比较 `N={7574,13962,20574}` 下的 `BLOCK_M={64,128,256}`。

## 结果

| N tokens | BLOCK_M | BLOCK_Q | steady ms samples | avg ms | 结论 |
| ---: | ---: | ---: | --- | ---: | --- |
| 7574 | 64 | 10 | 15.25, 15.18, 15.15 | 15.19 | 当前最好 |
| 7574 | 128 | 21 | 29.62, 29.20, 29.38 | 29.40 | 约 1.9x 慢 |
| 7574 | 256 | 42 | error |  | shared memory 超限 |
| 13962 | 64 | 10 | 49.03, 48.92, 49.01 | 48.99 | 当前最好 |
| 13962 | 128 | 21 | 97.46, 97.56, 97.30 | 97.44 | 约 2.0x 慢 |
| 13962 | 256 | 42 | error |  | shared memory 超限 |
| 20574 | 64 | 10 | 104.71, 104.59, 104.68 | 104.66 | 当前最好 |
| 20574 | 128 | 21 | 209.56, 209.62, 210.00 | 209.73 | 约 2.0x 慢 |
| 20574 | 256 | 42 | error |  | shared memory 超限 |

`BLOCK_M=256` error:

```text
OutOfResources: shared memory, Required: 131072, Hardware limit: 65536
```

## 结论

- 是否建议改代码：否。
- EXP-017 的 `BLOCK_M=64` remains best among legal/probed larger values.
- `BLOCK_M=128` is consistently about 2x slower on the Qwen full-attention shape; `BLOCK_M=256` cannot compile/run on this device due shared memory.

## 回滚方式

无源码改动，无需回滚。

## 经验复盘

- 有效做法：用 direct kernel microbench quickly ruled out larger blocks without build/service cost.
- 无效做法：继续扩大 `BLOCK_M` beyond 64 is not promising for this kernel on gfx936.
- 踩坑：`BLOCK_M=256` exceeds the 64 KiB shared memory limit for this kernel.
- 环境事实：`BLOCK_M=64` remains the best tested prefill launch shape for Qwen3.5 full-attention on gfx936.
- 测试成本：约 35 秒 standalone probe，无服务启动或 benchmark。
- 固化判断：保留在 EXP-020；暂不更新长期 guide 或个人 skill。
