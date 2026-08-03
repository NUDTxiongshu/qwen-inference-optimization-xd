# 实验：EXP-057 MT256 14336 prefill row

- 日期：2026-07-09
- 主协调线程：当前 Codex goal 线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`28d67d4` 后的当前工作树
- 优化方向：PyTorch TunableOp / rocBLAS GEMM solution for full-attention prefill projection
- 风险等级：低风险 runtime metadata
- 改动摘要：在 `tools/vllm-rocm/tunableop_results0.csv` 增加 `tn_14336_4096_5120_ld_5120_5120_14336 -> Gemm_Rocblas_20981`。该 row 来自 EXP-057 的 `MT256x256x16 WGM8` shape mapping 和定点 `rocblas-bench` A/B，不修改模型或 vLLM 源码。
- 关键代码路径：`tools/vllm-rocm/tunableop_results0.csv`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。只改变 rocBLAS 对同一 BF16 GEMM 的非语义性 solution 选择。
- 是否使用 custom kernel：否，使用现有 rocBLAS/Tensile solution。
- 是否使用自定义环境变量：沿用当前候选 TunableOp 运行环境。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 命令与日志

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-057-mt256-shape-map
```

离线 shape-to-kernel map：

```bash
HIP_VISIBLE_DEVICES=0 hipprof --hip-trace -o <prefix> python3 -c '
import torch
x=torch.randn((N,K),device="cuda",dtype=torch.bfloat16)
w=torch.randn((M,K),device="cuda",dtype=torch.bfloat16)
[torch.mm(x,w.t()) for _ in range(3)]
torch.cuda.synchronize()
[torch.mm(x,w.t()) for _ in range(8)]
torch.cuda.synchronize()
'
```

`rocblas-bench` A/B:

```bash
/lib64/ld-linux-x86-64.so.2 /opt/dtk-26.04-DCC2602-0317/lib/rocblas/benchmark_tool/rocblas-bench \
  -f gemm_ex --a_type bf16_r --b_type bf16_r --c_type bf16_r --d_type bf16_r \
  --compute_type f32_r --transposeA T --transposeB N \
  -m 14336 -n 4096 -k 5120 --lda 5120 --ldb 5120 --ldc 14336 --ldd 14336 \
  --alpha 1 --beta 0 --algo <0-or-1> --solution_index <index> --iters 20 --cold_iters 5
```

CSV change:

```text
GemmTunableOp_BFloat16_TN,tn_14336_4096_5120_ld_5120_5120_14336,Gemm_Rocblas_20981,1.7269
```

服务验证：

```bash
cd /public/home/xdzs2026_c250/testdata
setsid ./start_vllm.sh > <run>/service.log 2>&1 &
curl http://127.0.0.1:8001/v1/chat/completions ...
./run_throughput.sh all 1
```

服务验证目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-057-mt256-shape-map/service-14336-4096-row-20260709-172427
```

## 离线结果

MT256 shape map:

| Shape `(N,K,M)` | Top Cijk kernel | Calls | Total ms | Avg us |
| --- | --- | ---: | ---: | ---: |
| `(4096,5120,34816)` | `MT256x256x16 WGM5` | 11 | 45.186 | 4107.777 |
| `(4096,5120,16384)` | `MT256x256x16 WGM5` | 11 | 21.358 | 1941.597 |
| `(4096,5120,14336)` | `MT256x256x16 WGM8` | 11 | 20.948 | 1904.376 |
| `(4096,6144,5120)` | `MT256x256x16 WGM1` | 11 | 8.139 | 739.912 |
| `(4096,17408,5120)` | `MT256x256x16 WGM1` | 11 | 27.644 | 2513.132 |
| `(128,5120,34816)` | `MT128x64x32 WGM8` | 11 | 5.439 | 494.428 |
| `(128,5120,16384)` | `MT256x256x16 WGM4` | 11 | 2.217 | 201.570 |
| `(128,6144,5120)` | `MT128x128x32 WGM8` | 11 | 0.913 | 83.040 |
| `(128,17408,5120)` | `MT64x64x64 WGM8` | 11 | 3.179 | 289.003 |

`rocblas-bench` for `(M,N,K)=(14336,4096,5120)`:

| Solution | Algo | Time us | Relative |
| ---: | ---: | ---: | ---: |
| `0` | 0 | 1910.65 | 1.000 |
| `20981` | 1 | 1726.90 | 0.904 |
| `20849` | 1 | 223977 | 117.22 |
| `20854` | 1 | 119591 | 62.59 |

## 服务结果

Service facts:

- Model loading：51.2 GiB，187.417073 s
- Initial profiling/warmup：22.24 s
- GPU KV cache size：27,440 tokens
- Curl cold/warm：HTTP 200, 12.344233 s / 0.127421 s
- Stop 后：`hy-smi` VRAM 0%，无 vLLM/EngineCore 残留

`./run_throughput.sh all 1`:

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 12.72 | 1851.93 ms | 46.73 ms | 1/1 | 未单独采集 | 小样本，正向但可能含噪声 |
| 8k-16k | 10.27 | 3746.68 ms | 47.93 ms | 1/1 | 未单独采集 | 小样本，正向但可能含噪声 |
| 16k-32k | 2.80 | 6132.79 ms | 48.73 ms | 1/1 | 未单独采集 | 小样本，基本持平 |

Follow-up `./run_throughput.sh all 10`:

服务验证目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-057-mt256-shape-map/service-14336-4096-row-all10-20260709-173816
```

服务事实：

- Model loading：51.2 GiB，207.754585 s
- Initial profiling/warmup：22.27 s
- GPU KV cache size：27,440 tokens
- Curl cold/warm：HTTP 200, 12.310319 s / 0.129318 s
- Stop 后：`hy-smi` VRAM 0%，无 vLLM/EngineCore 残留

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | EXP-017 comparator | 备注 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 4k-8k | 19.04 | 1912.25 ms | 46.86 ms | 10/10 | 19.03 / 1914.39 / 46.92 | 持平噪声 |
| 8k-16k | 14.69 | 4419.52 ms | 48.19 ms | 10/10 | 14.68 / 4422.76 / 48.19 | 持平噪声 |
| 16k-32k | 9.80 | 6781.09 ms | 49.63 ms | 10/10 | 9.80 / 6788.37 / 49.59 | 持平噪声 |

## 精度结果

未运行 accuracy。`all 10` 已显示无噪声外收益，继续精度验证不能挽救该候选。

## 结论

- 是否建议合并：不建议，已回滚。
- 是否需要继续 profiling：不需要。离线 `rocblas-bench` 的 9.6% microbench gain 没有转化成服务级 `all 10` 收益。
- 已知风险：`tn_14336_4096_5120` 在服务中仅 448 次 rocBLAS API call，且 CUDAGraph replay 频次无法从 `ROCBLAS_LAYER=4` 直接推断，理论收益上限有限。
- 回滚方式：已删除 `tools/vllm-rocm/tunableop_results0.csv` 中的 `tn_14336_4096_5120_ld_5120_5120_14336` row；本实验只改 CSV runtime metadata，无需重建 wheel。

## 经验复盘

- 有效做法：先把 `MT256` kernel name 映射回具体 shape，再对单个高可信 solution 做 `rocblas-bench` A/B，避免全量 TunableOp tuning 的高成本。
- 无效做法：对 `20849/20854` 这类 small-N solution 直接套用到 prefill large-N，会慢两个数量级；即使 `20981` 对 `tn_14336_4096_5120` 有离线 microbench 收益，服务级 `all 10` 仍只有噪声级变化。
- 踩坑：`rocblas-bench` 的 installed file 没有 execute bit，需要通过 ELF loader 运行；shape map 要沿用 TunableOp runtime 环境，否则 kernel route 可能与服务不一致。
- 环境事实：`M=14336,N=4096,K=5120` 默认触发 `MT256x256x16 WGM8`，`Gemm_Rocblas_20981` 比默认约快 9.6%。
- 测试成本：9 个离线 hipprof microprofiles 约 3 分钟；4 个 `rocblas-bench` A/B 约 22 秒；一次服务启动、两次 curl、一次 `all 1` 约 9 分钟。
- 下一步建议：不要保留或重复 `tn_14336_4096_5120` row；继续 GEMM 需要不同实现路径或更高权重的 shape 证据。
- 固化判断：进入单次实验记录并更新 `experiments/INDEX.md`；不更新长期指南；未达到 skill 更新门槛。
