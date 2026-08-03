# 实验：EXP-046 KV Cache FP8 probe

- 日期：2026-07-08
- 主协调线程：当前 goal 主线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`28d67d4` 工作树 + 当前保留候选 wheel
- 优化方向：KV Cache / FP8 cache dtype
- 风险等级：高风险 runtime 参数 A/B，已拒绝
- 改动摘要：无源码改动；直接用服务启动参数测试 `--kv-cache-dtype fp8_e4m3` 的动态 scales 和静态 scales 两种变体。
- 关键代码路径：
  - `vllm/v1/attention/backends/triton_attn.py`
  - `vllm/v1/attention/ops/triton_reshape_and_cache_flash.py`
  - `vllm/model_executor/layers/attention/attention.py`
- 合规判断：KV Cache FP8 属于规则允许的推理期 KV Cache 量化；本实验不修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数、scheduler 语义或输出采样语义；不引入 speculative decoding、剪枝、样本过滤、预缓存或持久化低精度权重。
- 是否使用 custom kernel：否；使用现有 Triton attention / KV cache kernels。
- 是否使用自定义环境变量：沿用当前保留候选 TunableOp 环境。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

规则允许 KV Cache FP8 量化。当前长上下文服务中 attention 不是 decode 最大热点，但 FP8 KV 可能降低 KV cache 带宽并增加 cache capacity，从而改善长上下文 TTFT/TPOT 或稳定性。本轮先用 runtime 参数做最小服务 A/B，不改源码。

## 命令与日志

动态 scales 变体：

```bash
cd /public/home/xdzs2026_c250/testdata
PYTORCH_TUNABLEOP_ENABLED=1 \
PYTORCH_TUNABLEOP_TUNING=0 \
PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv \
vllm serve ../Qwen3.5-27B \
  --served-model-name Qwen3.5-27B \
  --port 8001 \
  --trust-remote-code \
  --dtype bfloat16 \
  --load-format runai_streamer \
  --tensor-parallel-size 1 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.95 \
  --kv-cache-dtype fp8_e4m3 \
  --calculate-kv-scales \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
```

- 日志路径：`/public/home/xdzs2026_c250/profiles/EXP-046-kv-fp8-20260708T203115Z/service.log`
- 结果：服务未 ready，CUDA graph capture / warmup 阶段失败。
- 关键错误：`AssertionError: A non 1.0 q_scale is not currently supported.`

静态 scales 变体：

```bash
cd /public/home/xdzs2026_c250/testdata
PYTORCH_TUNABLEOP_ENABLED=1 \
PYTORCH_TUNABLEOP_TUNING=0 \
PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv \
vllm serve ../Qwen3.5-27B \
  --served-model-name Qwen3.5-27B \
  --port 8001 \
  --trust-remote-code \
  --dtype bfloat16 \
  --load-format runai_streamer \
  --tensor-parallel-size 1 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.95 \
  --kv-cache-dtype fp8_e4m3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
```

- 日志路径：`/public/home/xdzs2026_c250/profiles/EXP-046-kv-fp8-static-20260708T204254Z`
- 测试命令：

```bash
./run_throughput.sh all 1
./run_accuracy.sh hotpotqa 1
```

服务事实：

- model loading：51.2 GiB，173.285484 秒。
- available KV cache memory：6.77 GiB。
- GPU KV cache size：54,880 tokens，约为默认 BF16 KV 的 2 倍。
- graph capture：17 秒，0.29 GiB。
- engine init：78.04 秒。
- curl：第一次 HTTP 200 / 14.336025 秒；第二次 HTTP 200 / 0.126142 秒。

## 性能结果

静态 `--kv-cache-dtype fp8_e4m3` 的 `./run_throughput.sh all 1`：

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 11.70 | 2293.14 ms | 48.55 ms | 1/1 | 约 95%，停止后 0% | 明显低于默认候选 12.72 / 46.65 ms |
| 8k-16k | 8.62 | 5238.22 ms | 50.81 ms | 1/1 | 约 95%，停止后 0% | 明显回归 |
| 16k-32k | 2.00 | 9360.67 ms | 52.94 ms | 1/1 | 约 95%，停止后 0% | 明显回归 |

## 精度结果

| 任务类别 | Baseline | 当前方案 | Delta | 精度系数 |
| --- | ---: | ---: | ---: | ---: |
| 问答 / hotpotqa 1 | 未写死 | 100.00 | 未计算 | smoke 通过 |
| 摘要 | 未测 | 未测 | 未测 | 未测 |
| 检索 | 未测 | 未测 | 未测 | 未测 |
| 聚合 | 未测 | 未测 | 未测 | 未测 |

输出目录：`/public/home/xdzs2026_c250/testdata/output/local_accuracy_qwen35/20260709_045213`

## 结论

- 是否建议合并：否。
- 是否需要继续 profiling：不沿当前 FP8 KV runtime 参数继续。FP8 KV 确实把 cache capacity 提高到 54,880 tokens，但当前 Triton attention path 上 TTFT/TPOT/吞吐全面回归。
- 已知风险：动态 scales 变体在 `triton_attn.py` 中因非 1.0 `q_scale` 不支持而启动失败；静态 scales 变体虽然能启动，但可能因 scale 固定为 1.0 带来精度风险，且性能已明显回归。
- 回滚方式：无源码和启动脚本改动；后续服务不再传 `--kv-cache-dtype fp8_e4m3` 或 `--calculate-kv-scales` 即可恢复默认 BF16 KV cache。

## 经验复盘

- 有效做法：先测试动态 scales 变体，失败后没有强行改 attention 逻辑，而是用静态 scales 变体验证 FP8 KV 本身的服务性能。
- 无效做法：仅根据 KV cache capacity 翻倍推断吞吐收益；当前瓶颈仍主要在 GEMM/Cijk，FP8 KV 的量化/反量化和 attention 路径成本超过收益。
- 踩坑：`--calculate-kv-scales` 会让 Triton attention 看到非 1.0 `q_scale`，当前实现直接 assertion；该组合不可用于 Qwen3.5 当前 TRITON_ATTN 服务。
- 环境事实：静态 FP8 KV 下 GPU KV cache size 从默认约 27,440 提升到 54,880，但 `all 1` 三档 TTFT 均明显变差，尤其 16k-32k TTFT P99 从约 6.1s 升到 9.36s。
- 测试成本：一次动态 scales 服务启动失败，约 11 分钟；一次静态 scales 服务启动、两次 curl、`all 1` 三档、`hotpotqa 1`，约 10 分钟。
- 下一步建议：不要重复 runtime FP8 KV 参数 A/B；除非未来 profile 证明 attention/KV 成为主瓶颈，并且先实现/验证 `q_scale` 支持或更快 FP8 prefill/decode kernel，否则继续优先 GEMM/Cijk 路线。
- 固化判断：进入实验记录并更新 `experiments/INDEX.md`；暂不更新长期流程文档；未达到更新个人 skill 的门槛。
