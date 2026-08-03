# 实验：EXP-018 blockm64-postprofile

- 日期：2026-07-08
- 分支或提交：`main` / `99d6583`
- 风险等级：profiling-only
- 改动摘要：无新增源码改动；在 EXP-017 `TILE_SIZE=16 + prefill BLOCK_M=64` 候选上采集 `16-32K 1` hipprof 短窗口，用于确认 attention prefill 优化后的新热点。
- 关键代码路径：`vllm/v1/attention/ops/triton_unified_attention.py`（沿用 EXP-017 候选）
- 合规判断：本实验只 profiling，不修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；不引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。
- 是否使用 custom kernel：使用仓库已有 Triton attention kernel；未新增第三方 kernel。
- 是否使用自定义环境变量：沿用当前 TunableOp CSV 候选：
  - `PYTORCH_TUNABLEOP_ENABLED=1`
  - `PYTORCH_TUNABLEOP_TUNING=0`
  - `PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv`
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-017 已显著降低 `kernel_unified_attention_2d` 的 prefill 成本和 TTFT。需要重新 profile 当前候选，确认新的主要瓶颈是否转回 decode GEMM/Cijk、FLA/chunk/conv，还是 attention 仍是首要优化方向。

## 服务与 profile 命令

日志目录：`/public/home/xdzs2026_c250/profiles/EXP-018`

```bash
cd /public/home/xdzs2026_c250/testdata
hipprof --hip-trace --trace-off --follow-fork --session exp018_blockm64 \
  -o /public/home/xdzs2026_c250/profiles/EXP-018/blockm64_trace \
  ./start_vllm.sh \
  > /public/home/xdzs2026_c250/profiles/EXP-018/service-hipprof-traceoff.log 2>&1 &
```

Ready 后执行两次 `max_tokens=1` curl，随后只在短 workload 窗口开启 trace：

```bash
hipprof --session-client exp018_blockm64 --start
./run_throughput.sh 16-32K 1
hipprof --session-client exp018_blockm64 --stop
hipprof --session-client exp018_blockm64 --flush
```

生成文件：

- `/public/home/xdzs2026_c250/profiles/EXP-018/blockm64_trace.hipkernel.csv`
- `/public/home/xdzs2026_c250/profiles/EXP-018/blockm64_trace.hiptrace.csv`
- `/public/home/xdzs2026_c250/profiles/EXP-018/blockm64_trace.pftrace`
- `/public/home/xdzs2026_c250/profiles/EXP-018/blockm64_trace.db`

服务事实：

- selected backend：`TRITON_ATTN`
- model loading：51.2 GiB，149.628442 秒
- `torch.compile`：11.59 秒
- initial profiling/warmup：22.15 秒
- graph capture：8 秒，0.29 GiB
- engine init：51.13 秒
- warm curl：HTTP 200，首次约 12.217 秒，第二次约 0.135 秒
- 停止后 `hy-smi`：VRAM 0%，无 vLLM / hipprof 残留进程

## Workload 结果

`./run_throughput.sh 16-32K 1`：

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 备注 |
| --- | ---: | ---: | ---: | ---: | --- |
| 16k-32K | 2.79 | 6151.13 ms | 49.43 ms | 1/1 | profile 窗口内单样本，不作为收益判断 |

## hipprof 结果

`blockm64_trace.hipkernel.csv` 总 kernel 时间（排除 Total 行）约 25.369 秒。

| 类别 | Total Duration | 占比 | 备注 |
| --- | ---: | ---: | --- |
| GEMM/Cijk | 12.742 s | 50.229% | 已重新成为最大热点 |
| attention | 6.057 s | 23.877% | 主要仍是 prefill `kernel_unified_attention_2d` |
| FLA/chunk/conv | 4.767 s | 18.790% | `chunk_fwd_kernel_o` 等线性注意力相关 kernel 占比已很高 |
| other | 1.455 s | 5.735% | fill/elementwise 等 |
| copy/layout/cache | 0.347 s | 1.368% | reshape/cache/copy 类 kernel 占比较低 |

Top kernels：

| Kernel | Calls | Total | Avg | 占比 |
| --- | ---: | ---: | ---: | ---: |
| `kernel_unified_attention_2d` | 288 | 5.774 s | 20.049 ms | 22.760% |
| top Cijk MT256x256x16 WGM5 | 1680 | 5.299 s | 3.154 ms | 20.888% |
| `chunk_fwd_kernel_o` | 5644 | 3.436 s | 0.609 ms | 13.544% |
| top Cijk MT256x256x16 WGM1 | 2064 | 3.106 s | 1.505 ms | 12.243% |
| Cijk MT32x16x4 small shape | 17751 | 2.795 s | 0.157 ms | 11.018% |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 864 | 0.703 s | 0.813 ms | 2.770% |
| `_causal_conv1d_fwd_kernel` | 864 | 0.284 s | 0.328 ms | 1.118% |
| `kernel_unified_attention_3d` | 1104 | 0.283 s | 0.257 ms | 1.117% |
| `recompute_w_u_fwd_kernel` | 864 | 0.211 s | 0.245 ms | 0.833% |

HIP API summary:

- `hipEventSynchronize`: 17.635 s, 177 calls
- `hipMemcpyAsync`: 17.481 s, 2793 calls
- `hipDeviceSynchronize`: 3.217 s, 99 calls
- `hipModuleLaunchKernel + hipLaunchKernel + hipExtModuleLaunchKernel`: many calls but low host-side total relative to waits

These API rows are mostly host wait/synchronization symptoms; kernel-side copy/layout/cache time is only about 1.37%, so this trace does not justify a copy-path-first experiment.

## 对比与判断

- EXP-013 当前候选 profile：`kernel_unified_attention_2d` 约 60.93 s / 75.6%，GEMM 约 15.8%。
- EXP-016 tile16 profile：`kernel_unified_attention_2d` 约 24.14 s / 55.2%。
- EXP-018 blockm64 profile：`kernel_unified_attention_2d` 降到 5.774 s / 22.76%，而 GEMM/Cijk 合计升为 50.229%。

结论：EXP-015/017 的 attention prefill launch-shape 优化已经把原最大热点大幅压低。继续只调 `kernel_unified_attention_2d` 的边际收益变小；下一轮优先应转向 GEMM/Cijk 和 FLA/chunk/conv 路径。当前 `kernel_unified_attention_3d` decode attention 只有约 1.12%，不是首要瓶颈。

## 回滚方式

本实验无新增源码改动。若回滚当前 retained candidate，按 EXP-017 记录恢复 `vllm/v1/attention/ops/triton_unified_attention.py` 的 `BLOCK_M` 和 `_get_tile_size()` 逻辑，并重建强制安装 wheel。

## 经验复盘

- 有效做法：优化后立即重新 profile，避免沿用过期热点；短窗口 `16-32K 1` 足以确认 hotspot rank 已从 prefill attention 转回 GEMM/Cijk。
- 无效做法：继续在 `kernel_unified_attention_2d` 上做更激进参数搜索的优先级下降，因为它已不再是全局主导瓶颈。
- 踩坑：HIP API 中 `hipMemcpyAsync` 时间很高，但 kernel 分类里 copy/layout/cache 占比很低，应先按同步等待现象解释，不能直接推断大规模拷贝是主因。
- 环境事实：EXP-017 后 `TRITON_ATTN` 路径仍有效；`kernel_unified_attention_3d` decode attention 占比约 1.12%，decode TPOT 的主要压力来自 GEMM/Cijk 和 FLA/chunk/conv。
- 测试成本：一次 hipprof trace-off 服务启动、两次 warm curl、一次 `16-32K 1` traced throughput、一次服务停止和 CSV 解析。
- 下一步建议：优先审计当前 TunableOp CSV 是否覆盖 EXP-018 剩余 Cijk signatures；并只读定位 `chunk_fwd_kernel_o`、`chunk_gated_delta_rule_fwd_kernel_h_blockdim64`、`_causal_conv1d_fwd_kernel`、`recompute_w_u_fwd_kernel` 的代码路径，选择一个可回滚、语义保持的窄实验。
- 固化判断：本次经验应保留在 EXP-018；尚未达到更新长期 guide 或个人 skill 的门槛。
