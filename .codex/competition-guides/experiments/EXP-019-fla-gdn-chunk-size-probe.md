# 实验：EXP-019 fla-gdn-chunk-size-probe

- 日期：2026-07-08
- 分支或提交：`main` / `99d6583`
- 风险等级：microbenchmark-only
- 改动摘要：无源码改动；用随机 Qwen3.5 GDN shape 张量离线比较 `chunk_gated_delta_rule` prefill 的合法 chunk sizes。
- 关键代码路径：
  - `vllm/model_executor/layers/fla/ops/chunk.py`
  - `vllm/model_executor/layers/fla/ops/chunk_o.py`
  - `vllm/model_executor/layers/fla/ops/chunk_delta_h.py`
  - `vllm/model_executor/layers/fla/ops/wy_fast.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。只做随机张量 microbenchmark。
- 是否使用 custom kernel：使用仓库已有 Triton FLA kernels；未新增第三方 kernel。
- 是否使用自定义环境变量：否。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-018 显示 FLA/chunk/conv 类 kernel 已占约 18.79%，其中 `chunk_fwd_kernel_o` 约 13.54%。GDN prefill 默认 `chunk_size=64`，如果更小的 chunk size 在 gfx936 上更快，可能降低 TTFT/prefill kernel time。反过来，如果 64 已最快，则不应改动 FLA chunking。

## 命令

在无 vLLM 服务运行、`hy-smi` VRAM 0% 的状态下执行 standalone probe。形状来自 Qwen3.5 config：

- `linear_num_key_heads=16`
- `linear_num_value_heads=48`
- `linear_key_head_dim=128`
- `linear_value_head_dim=128`

Probe 复现 `chunk_gated_delta_rule_fwd()` 的主要步骤，并把 `chunk_size` 参数传入 `chunk_local_cumsum`、`chunk_scaled_dot_kkt_fwd`、`chunk_gated_delta_rule_fwd_h` 和 `chunk_fwd_o`。

## 结果

第一次尝试比较 `32/64/128` 时，`chunk_size=128` 触发：

```text
AssertionError: solve_tril: A.shape[-1] in [16, 32, 64]
```

因此 128 不是合法候选。

第二次只比较合法 `16/32/64`：

| T | chunk_size | steady ms samples | avg ms | 判断 |
| ---: | ---: | --- | ---: | --- |
| 2048 | 16 | 4.39, 3.75, 4.14 | 4.09 | 慢 |
| 2048 | 32 | 2.65, 2.42, 2.61 | 2.56 | 慢于 64 |
| 2048 | 64 | 2.20, 2.05, 2.03 | 2.09 | 最快 |
| 8192 | 16 | 17.04, 12.67, 14.40 | 14.70 | 慢 |
| 8192 | 32 | 9.79, 8.44, 9.76 | 9.33 | 慢于 64 |
| 8192 | 64 | 6.61, 4.59, 4.56 | 5.25 | 最快 |

随机 `g` 输入下不同 chunk size 的输出 diff 出现 NaN，原因是本 microbench 未约束门控分布，`exp` 路径可溢出；本实验只用 timing 排除 chunk-size 降低方向，不用该 diff 作为正确性证据。

## 结论

- 是否建议改代码：否。
- `chunk_size=128` 不合法；`chunk_size=16/32` 在 tested Qwen-shaped tensors 上明显慢于当前默认 64。
- EXP-018 的 FLA 热点不应通过降低 GDN chunk size 处理。下一步应继续看真实 GEMM/Cijk shape gap、FLA kernel 内部实现，或其他 profile 证据，而不是改默认 chunk size。

## 回滚方式

无源码改动，无需回滚。

## 经验复盘

- 有效做法：先 standalone microbench 合法参数，避免把 FLA chunk-size 改动带进服务构建验证。
- 无效做法：盲试 128；`solve_tril` 明确限制 BT 只能是 16/32/64。
- 踩坑：随机门控输入会导致 diff 中出现 NaN，后续若做 FLA 数值比较，应使用更接近模型范围的 `g` / `beta` 分布或直接通过服务 accuracy 验证。
- 环境事实：当前 `chunk_size=64` 对 Qwen3.5 GDN prefill shape 仍是 tested set 中最快的合法配置。
- 测试成本：一次失败 probe 约 287 秒，第二次合法 probe 约 122 秒；没有服务启动或 benchmark。
- 固化判断：本次经验保留在 EXP-019；暂不更新长期 guide 或个人 skill。
