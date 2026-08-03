# 实验：EXP-029 all1-postretained-profile

- 日期：2026-07-08
- 分支或提交：`28d67d4` 后的实验层
- 风险等级：profiling-only
- 改动摘要：无源码改动；在当前 retained candidate 上成功采集 `./run_throughput.sh all 1` 的 hipprof trace，用于获得三档输入混合窗口的 hotspot 排序。
- 关键代码路径：无直接改动；运行时使用 `/public/home/xdzs2026_c250/testdata/start_vllm.sh` 和 `tools/vllm-rocm/tunableop_results0.csv`。
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。本实验只 profile，不作为收益结论。
- 是否使用 custom kernel：否。
- 是否使用自定义环境变量：沿用当前 TunableOp CSV 候选：
  - `PYTORCH_TUNABLEOP_ENABLED=1`
  - `PYTORCH_TUNABLEOP_TUNING=0`
  - `PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv`
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-018 只采集了 `16-32K 1`，显示 retained candidate 后热点为 GEMM/Cijk、prefill attention、FLA/chunk/conv。EXP-028 尝试混合 `all 1` profile 失败。本轮在清理外部 `pts/2` 服务后重跑，用三档混合 workload 判断下一轮优化应聚焦的真实热点。

## 命令与日志

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-029-all1-postretained-profile/run-20260708-204537
```

服务启动：

```bash
cd /public/home/xdzs2026_c250/testdata
hipprof --hip-trace --trace-off --follow-fork --session exp029_all1_20260708_204537 \
  -o /public/home/xdzs2026_c250/profiles/EXP-029-all1-postretained-profile/run-20260708-204537/all1_trace \
  ./start_vllm.sh
```

Ready 后两次 curl：

| curl | HTTP | time_total |
| --- | ---: | ---: |
| cold | 200 | 15.171702 s |
| warm | 200 | 0.176000 s |

Trace window：

```bash
hipprof --session-client exp029_all1_20260708_204537 --start
./run_throughput.sh all 1
hipprof --session-client exp029_all1_20260708_204537 --stop
hipprof --session-client exp029_all1_20260708_204537 --flush
```

生成文件：

```text
all1_trace.db
all1_trace.hipkernel.csv
all1_trace.hiptrace.csv
throughput-all-1.log
service-hipprof-traceoff.log
```

服务事实：

- selected backend：`TRITON_ATTN`
- GDN prefill backend：`Triton/FLA`
- model loading：51.2 GiB，262.386597 秒
- `torch.compile`：29.14 秒
- initial profiling/warmup：25.48 秒
- GPU KV cache size：27,440 tokens
- graph capture：10 秒，0.29 GiB
- engine init：75.15 秒
- stop 后：`hy-smi` VRAM 0%，无 vLLM / EngineCore / hipprof 残留

## Workload 结果

`./run_throughput.sh all 1`：

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 |
| --- | ---: | ---: | ---: | ---: |
| 4k-8k | 12.54 | 1858.84 ms | 47.78 ms | 1/1 |
| 8k-16k | 10.13 | 3763.48 ms | 49.03 ms | 1/1 |
| 16k-32K | 2.79 | 6152.96 ms | 49.87 ms | 1/1 |

这些是 traced `all 1` 小样本结果，只用于诊断，不作为收益判断。

## hipprof 结果

`all1_trace.hipkernel.csv` 总 kernel 时间（排除 Total 行）约 67.535 秒。

| 类别 | Total Duration | 占比 | 备注 |
| --- | ---: | ---: | --- |
| GEMM/Cijk | 46.151 s | 68.336% | 已成为压倒性热点 |
| attention | 10.757 s | 15.928% | 主要是 `kernel_unified_attention_2d` |
| FLA/GDN/conv | 6.860 s | 10.157% | chunk/conv 次级热点 |
| other | 1.873 s | 2.773% | 其他 kernel |
| elementwise/fill | 0.998 s | 1.478% | fill/elementwise |
| copy/layout/cache | 0.896 s | 1.327% | 不是主因 |

Top kernels：

| Kernel | Calls | Total | Avg | 占比 |
| --- | ---: | ---: | ---: | ---: |
| Cijk `MT32x16x4` | 158862 | 24.791 s | 0.156 ms | 36.708% |
| Cijk `MT256x256x16 WGM5` | 3024 | 9.536 s | 3.154 ms | 14.121% |
| `kernel_unified_attention_2d` | 576 | 9.238 s | 16.039 ms | 13.679% |
| Cijk `MT256x256x16 WGM1` | 3792 | 5.711 s | 1.506 ms | 8.456% |
| `chunk_fwd_kernel_o` | 6516 | 3.766 s | 0.578 ms | 5.576% |
| Cijk `MT256x256x16 WGM8` | 1776 | 3.134 s | 1.765 ms | 4.641% |
| `kernel_unified_attention_3d` | 9888 | 1.519 s | 0.154 ms | 2.249% |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 1728 | 1.439 s | 0.833 ms | 2.131% |
| `_causal_conv1d_fwd_kernel` | 1728 | 0.582 s | 0.337 ms | 0.862% |
| `recompute_w_u_fwd_kernel` | 1728 | 0.425 s | 0.246 ms | 0.630% |

HIP API 仍主要是 host wait/sync：

- `hipEventSynchronize`: 52.915 s / 46.654%
- `hipMemcpyAsync`: 52.310 s / 46.121%
- `hipDeviceSynchronize`: 3.222 s / 2.841%
- `hipGraphLaunch`: 2.857 s / 2.519%

kernel-side copy/layout/cache 只有约 1.33%，仍不支持 copy-path-first 优化。

## 结论

- 是否建议合并：不适用；无源码改动。
- 是否需要继续 profiling：需要，但方向更具体。`all 1` 混合窗口显示 Cijk/GEMM 占 68.3%，其中 `Cijk MT32x16x4` 单独占 36.7%，明显超过 attention 和 FLA。
- 下一步：不要继续盲加 TunableOp CSV rows；先做离线 shape-to-kernel 映射，确认 `MT32x16x4` 对应哪些实际 GEMM shape，再决定是否有可控 solution、custom kernel、fusion 或规避 launch 方案。
- 已知风险：`all 1` trace 覆盖每档 initial test、2 次 warmup 和 main run，因此热点包含 benchmark warmup；但三档混合下 `MT32x16x4` 调用量和总耗时足够高，值得作为下一步准入证据。
- 回滚方式：无源码改动；删除 `/public/home/xdzs2026_c250/profiles/EXP-029-all1-postretained-profile/` 即可清理 profile 产物。

## 经验复盘

- 有效做法：先清理外部 `pts/2` 服务，再使用全新 hipprof output prefix；ready 后两次 curl 区分冷/热请求；workload 后 stop/flush 再停止服务，成功导出 CSV。
- 无效做法：没有 shape 映射时继续扩展 TunableOp rows；EXP-027 已显示 missing rows 不能靠工作量排序直接添加。
- 踩坑：`all 1` trace 包含 warmup 和 main run，不能直接当服务级收益数据，但可用于热点排序。
- 环境事实：当前 retained candidate 下，三档混合窗口最大热点是 `Cijk MT32x16x4`，不是 `kernel_unified_attention_2d`；`kernel_unified_attention_3d` decode attention 仍不是主因。
- 测试成本：一次 hipprof trace-off 服务启动、两次 curl、一次 `all 1` traced throughput、一次服务停止和 CSV 解析。
- 下一步建议：新增一个离线 experiment，逐个 profile 候选 GEMM shapes，建立 `MT32x16x4` 与 TunableOp/模型层 shape 的对应关系。
- 固化判断：本次经验保留在 EXP-029，并同步到实验索引；暂不更新长期 guide 或个人 skill。
