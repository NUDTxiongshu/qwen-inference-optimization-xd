# 实验：EXP-016 tile16-postprofile-and-blockm-probe

- 日期：2026-07-08
- 分支或提交：`main` / `99d6583`
- 风险等级：profiling-only / microbenchmark probe
- 改动摘要：无新增源码改动；在 EXP-015 tile16 候选上重新采集 `16-32K 1` hipprof，并用 standalone kernel microbench 探测 `TILE_SIZE=8` 和 `BLOCK_M` 变体。
- 关键代码路径：`vllm/v1/attention/ops/triton_unified_attention.py`
- 合规判断：本实验不修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；不引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。
- 是否使用 custom kernel：使用仓库已有 Triton attention kernel；未新增第三方 kernel。
- 是否使用自定义环境变量：沿用当前候选 TunableOp 环境。

## 目的

EXP-015 已将 Qwen3.5 full-attention prefill tile size 从 32 改为 16，并显著降低 TTFT。需要重新 profile 该版本，确认新热点；同时探测是否还有更优的 prefill kernel launch 参数。

## Profile 命令

```bash
cd /public/home/xdzs2026_c250/testdata
hipprof --hip-trace --trace-off --follow-fork --session exp016_tile16 \
  -o /public/home/xdzs2026_c250/profiles/EXP-016/tile16_trace \
  ./start_vllm.sh \
  > /public/home/xdzs2026_c250/profiles/EXP-016/service-hipprof-traceoff.log 2>&1 &

hipprof --session-client exp016_tile16 --start
./run_throughput.sh 16-32K 1 \
  2>&1 | tee /public/home/xdzs2026_c250/profiles/EXP-016/throughput-16-32K-1-traced.log
hipprof --session-client exp016_tile16 --stop
hipprof --session-client exp016_tile16 --flush
```

- 服务 backend：`TRITON_ATTN`
- curl cold/warm：HTTP 200，12.330694 秒 / 0.128708 秒
- hipprof 输出：`tile16_trace.hipkernel.csv`、`tile16_trace.hiptrace.csv`、`tile16_trace.pftrace`、`tile16_trace.db`
- 停止后 `hy-smi`：VRAM 0%

## Profile 结果

`16-32K 1` traced workload：

| Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 |
| ---: | ---: | ---: | ---: |
| 1.60 | 12270.23 ms | 49.52 ms | 1/1 |

`tile16_trace.hipkernel.csv` 去掉 `Total` 后：

| 类别 | Total | 占比 | Calls |
| --- | ---: | ---: | ---: |
| attention | 24424.79 ms | 55.857% | 1392 |
| GEMM/Cijk | 12729.56 ms | 29.111% | 46830 |
| FLA/chunk/conv | 4623.15 ms | 10.573% | 16596 |
| other | 1535.11 ms | 3.511% | 29055 |
| copy/layout/cache | 348.15 ms | 0.796% | 11655 |
| norm | 64.95 ms | 0.149% | 1728 |
| sampling/logits | 1.62 ms | 0.004% | 87 |

Top kernels:

| Kernel | Calls | Total | Avg | 占比 |
| --- | ---: | ---: | ---: | ---: |
| `kernel_unified_attention_2d` | 288 | 24141.44 ms | 83.82 ms | 55.209% |
| Cijk/GEMM top1 | 1680 | 5298.25 ms | 3.15 ms | 12.117% |
| `chunk_fwd_kernel_o` | 5652 | 3441.84 ms | 0.61 ms | 7.871% |
| Cijk/GEMM top2 | 2064 | 3092.90 ms | 1.50 ms | 7.073% |
| Cijk/GEMM small shape | 17751 | 2794.42 ms | 0.16 ms | 6.391% |

对比 EXP-013：`kernel_unified_attention_2d` 从 60.93 秒降到 24.14 秒，同窗口 attention 占比从约 76% 降到约 56%。GEMM 和 FLA/chunk 成为更明显的后续热点，但 attention仍是第一项。

## Microbenchmark: TILE_SIZE=8

Standalone Qwen3.5 full-attention shape：`num_q=24`、`num_kv=4`、`head=256`、`block=16`、single sequence，`BLOCK_M=16`。

| N tokens | tile8 avg | tile16 avg | tile32 avg | 结论 |
| ---: | ---: | ---: | ---: | --- |
| 7,574 | 1051.39 ms | 62.02 ms | 173.57 ms | tile8 严重回归 |
| 13,962 | 3550.53 ms | 208.05 ms | 598.17 ms | tile8 严重回归 |
| 20,574 | 7694.97 ms | 449.48 ms | 1301.77 ms | tile8 严重回归 |

结论：不采用 tile8。

## Microbenchmark: BLOCK_M

Standalone Qwen3.5 full-attention shape，固定 `TILE_SIZE=16`。Triton `tl.arange` 要求 `BLOCK_M` 为 2 的幂，`12/24/48` 编译失败。

| N tokens | BLOCK_M=8 | BLOCK_M=16 | BLOCK_M=32 | BLOCK_M=64 | 结论 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 7,574 | 1158.03 ms | 62.02 ms | 24.48 ms | 15.27 ms | 64 最快 |
| 13,962 | 3922.81 ms | 207.93 ms | 80.98 ms | 49.86 ms | 64 最快 |
| 20,574 | 8511.59 ms | 449.54 ms | 173.69 ms | 106.59 ms | 64 最快 |

输出均值与 `BLOCK_M=16` 一致到 BF16 量级，足以进入服务实验；最终正确性仍需 accuracy 验证。

## 结论

- `TILE_SIZE=8` 拒绝。
- `BLOCK_M=64` 是强候选：standalone prefill kernel 比当前 `BLOCK_M=16` 快约 4.1-4.2x。
- 下一步：以独立源码实验仅在非滑窗、`head_size >= 256`、BF16/FP16、prefill、`num_queries_per_kv <= 16` 时设置 `BLOCK_M=64`，保留 decode 原路径。

## 经验复盘

- 有效做法：EXP-015 后重新 profile，避免继续依据过期热点；先 standalone microbench 再 rebuild/service验证。
- 无效做法：更小 tile 不一定更快；tile8 因循环/launch工作量显著恶化。
- 踩坑：非 2 的幂 `BLOCK_M` 会在 Triton `tl.arange` 处编译失败。
- 环境事实：在 `gfx936` + Qwen3.5 full-attention prefill shape 上，`BLOCK_M=64` 是当前探测范围内的最佳 launch形状。
- 固化判断：保留在实验记录；若后续再出现类似收益，再考虑把 shape-level Triton launch probe写入长期 playbook。

