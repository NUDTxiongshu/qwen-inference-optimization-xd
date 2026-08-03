# 实验：EXP-055 HIPOPS artifact frequency map

- 日期：2026-07-09
- 主协调线程：当前 Codex goal 线程
- worktree 实验线程：无
- 验证线程：当前线程只读分析
- 分支或提交：`28d67d4`
- 优化方向：CUDAGraph / HIPOPS timeline / Inductor artifact frequency attribution
- 风险等级：profiling-only
- 改动摘要：无源码改动；复制 EXP-029 的 `all1_trace.db` 到 `/tmp`，解析 `HIPOPS` 明细表，结合 EXP-054 从 compile artifacts 恢复的 generated Triton kernel names，统计真实 all1 trace 中 Cijk 和 artifact 周边 kernels 的调用次数、总耗时和邻近关系。
- 关键代码路径：`/public/home/xdzs2026_c250/profiles/EXP-029-all1-postretained-profile/run-20260708-204537/all1_trace.db`、`/root/.cache/vllm/torch_compile_cache/ec80c590b5/rank_0_0/backbone/artifact_compile_range_1_4096_subgraph_*`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。本实验只读 profile/cache，不作为收益结论。
- 是否使用 custom kernel：否。
- 是否使用自定义环境变量：否。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 命令与日志

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-055-hipops-artifact-frequency-map
```

分析命令：

```bash
cp /public/home/xdzs2026_c250/profiles/EXP-029-all1-postretained-profile/run-20260708-204537/all1_trace.db /tmp/exp055_all1_trace.db
python3 - <<'PY'
# Read HIPOPS_* and STR_TABLE TYPE=6.
# Extract artifact kernel names from EXP-054 artifacts via strings.
# Aggregate kernel class totals, artifact kernel totals, MT32x16x4 neighbors,
# and gap>200ms segments.
PY
rm -f /tmp/exp055_all1_trace.db
```

主要输出：

```text
/public/home/xdzs2026_c250/profiles/EXP-055-hipops-artifact-frequency-map/summary.log
```

## 结果

Trace facts:

- HIPOPS events：667,612
- Timeline span：134.563 s
- Artifact kernel names recovered：17

Top class summary:

| Class | Calls | Total ms | Avg us |
| --- | ---: | ---: | ---: |
| `Cijk_MT32x16x4` | 158,862 | 24,790.637 | 156.051 |
| `Cijk_MT256_WGM5` | 3,024 | 9,536.453 | 3,153.589 |
| `attention_2d` | 576 | 9,238.265 | 16,038.654 |
| `Cijk_MT256_WGM1` | 3,792 | 5,710.655 | 1,505.974 |
| `chunk_fwd_o` | 6,516 | 3,766.076 | 577.974 |
| `Cijk_MT256_WGM8` | 1,776 | 3,134.109 | 1,764.701 |
| `attention_3d` | 9,888 | 1,518.816 | 153.602 |
| `Cijk_other` | 61,872 | 909.419 | 14.698 |

Largest artifact-side kernels:

| Kernel | Calls | Total ms | Avg us | Subgraphs |
| --- | ---: | ---: | ---: | --- |
| `triton_poi_fused_mul_rocm_unquantized_gemm_silu_slice_4` | 31,392 | 713.025 | 22.714 | 1,2,3 |
| `triton_poi_fused__to_copy__unsafe_view_add_clone_mean_mul_pow_reshape_rocm_unquantized_gemm_rsqrt_silu_view_2` | 31,392 | 492.726 | 15.696 | 1,2,3 |
| `triton_poi_fused_0` | 41,856 | 478.293 | 11.427 | 0,1,2,3,4 |
| `triton_red_fused__to_copy_add_copy__mean_mul_pow_rsqrt_5` | 20,928 | 362.821 | 17.337 | 1,2 |
| `triton_red_fused__to_copy_add_mean_mul_pow_rocm_unquantized_gemm_rsqrt_3` | 31,392 | 328.729 | 10.472 | 1,2,3 |
| `triton_per_fused_1` | 31,392 | 250.879 | 7.992 | 1,2,3 |

`MT32x16x4` neighbor patterns:

| Count | Previous class | Next class |
| ---: | --- | --- |
| 29,664 | `triton_poi_fused__to_copy__unsafe_view_add_clone_mean_mul_pow_reshape_rocm_unquantized_gemm_rsqrt_silu_view_2` | `triton_red_fused__to_copy_add_mean_mul_pow_rocm_unquantized_gemm_rsqrt_3` |
| 29,664 | `triton_red_fused__to_copy_add_mean_mul_pow_rocm_unquantized_gemm_rsqrt_3` | `triton_poi_fused_mul_rocm_unquantized_gemm_silu_slice_4` |
| 19,776 | `triton_poi_fused_mul_rocm_unquantized_gemm_silu_slice_4` | `triton_red_fused__to_copy_add_copy__mean_mul_pow_rsqrt_5` |
| 19,776 | `triton_red_fused__to_copy_add_copy__mean_mul_pow_rsqrt_5` | `Cijk_other` |
| 9,888 | `triton_poi_fused_mul_rocm_unquantized_gemm_silu_slice_4` | `triton_red_fused__to_copy_add_copy__mean_mul_pow_rocm_unquantized_gemm_rsqrt_5` |
| 9,888 | `triton_red_fused__to_copy_add_copy__mean_mul_pow_rocm_unquantized_gemm_rsqrt_5` | `triton_poi_fused_6` |

Gap `>200ms` segments:

| Segment | Events | Span s | MT32 calls | MT32 s | Artifact calls |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 28 | 0.008 | 0 | 0.000 | 3 |
| 1 | 185,059 | 17.366 | 45,236 | 7.048 | 80,997 |
| 2 | 88,226 | 6.027 | 22,618 | 3.524 | 40,500 |
| 3 | 197,060 | 16.739 | 48,838 | 7.616 | 89,100 |
| 4 | 98,530 | 8.372 | 24,419 | 3.808 | 44,550 |
| 5 | 65,806 | 14.488 | 11,834 | 1.863 | 26,100 |
| 6 | 32,903 | 7.240 | 5,917 | 0.931 | 13,050 |

## 结论

- 是否建议改代码：否，本轮只读分析。
- The artifact-side Triton kernels are frequent but cheap; their largest individual total is 0.713 s, while `Cijk_MT32x16x4` alone is 24.79 s.
- This makes pointwise/reduction kernel tuning a low-ROI path for the current top bottleneck. The true performance target remains dense GEMM/Cijk itself.
- The neighbor pattern validates EXP-032/054: `MT32x16x4` is replayed inside repeated linear-attn/MLP subgraph patterns, not a one-off startup artifact.
- Future work should either build a real gfx936/BW200 GEMM kernel route, or target a separate high-cost path such as full-attention prefill or lm_head only if a stronger kernel/algorithmic implementation exists and preserves semantics.

## 回滚方式

无源码改动。`/tmp/exp055_all1_trace.db` 已删除；删除 `/public/home/xdzs2026_c250/profiles/EXP-055-hipops-artifact-frequency-map/` 即可清理分析产物。

## 经验复盘

- 有效做法：把 artifact generated kernel names 与 HIPOPS timeline join，可把 generated-kernel source-node 信息和真实调用频次结合起来。
- 无效做法：继续调周边 Triton pointwise/reduction kernel，收益上限远低于 dense GEMM。
- 踩坑：SQLite schema 解析时不能在遍历 table cursor 的同时复用同一 cursor 查询 `pragma`，否则只会看到第一个表。
- 环境事实：EXP-029 DB 有 7 个表；`HIPOPS_*` 表通过 `STR_TABLE TYPE=6` 映射 kernel name。
- 测试成本：无服务启动、无 DCU workload；复制 132 MiB DB 到 `/tmp` 并解析约数秒。
- 下一步建议：停止 runtime knob 和 pointwise tuning；若继续推进性能，必须进入 native GEMM/custom kernel feasibility 或寻找另一个服务级 top hotspot。
- 固化判断：进入单次实验记录并更新 `experiments/INDEX.md`；不更新长期指南；未达到更新 personal skill 的门槛。
