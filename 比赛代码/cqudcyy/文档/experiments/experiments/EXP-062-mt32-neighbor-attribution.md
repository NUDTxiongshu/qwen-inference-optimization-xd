# 实验：EXP-062 MT32 neighbor attribution

- 日期：2026-07-09
- 主协调线程：当前 Codex goal 线程
- worktree 实验线程：无
- 验证线程：当前线程只读离线解析
- 分支或提交：当前工作树
- 优化方向：CUDAGraph replay / GEMM Cijk pattern attribution
- 风险等级：profiling-only / documentation-only
- 改动摘要：新增 `tools/experiments/exp062_mt32_neighbor_attribution.py`，解析 EXP-029 的 HIPOPS SQLite DB，将 `Cijk_MT32x16x4` 按 immediate previous/next kernel class 分组，统计调用数和总耗时。
- 关键代码路径：`tools/experiments/exp062_mt32_neighbor_attribution.py`、`/public/home/xdzs2026_c250/profiles/EXP-029-all1-postretained-profile/run-20260708-204537/all1_trace.db`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。本实验只读既有 profile DB，不作为收益结论。
- 是否使用 custom kernel：否。
- 是否使用自定义环境变量：否。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-055 已证明 `Cijk_MT32x16x4` 是最大单类热点，但只给出 class-level 总量。若能把 MT32 按邻近 artifact kernel pattern 分组，就能确认热点是否集中在少数 graph/submodule 区域，辅助下一步选择 custom GEMM 或其他实现目标。

## 命令与日志

无构建、安装、服务启动或 benchmark。离线解析命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
mkdir -p /public/home/xdzs2026_c250/profiles/EXP-062-mt32-neighbor-attribution
python3 tools/experiments/exp062_mt32_neighbor_attribution.py \
  /public/home/xdzs2026_c250/profiles/EXP-029-all1-postretained-profile/run-20260708-204537/all1_trace.db \
  --top 24 | tee /public/home/xdzs2026_c250/profiles/EXP-062-mt32-neighbor-attribution/summary.log
```

日志：

```text
/public/home/xdzs2026_c250/profiles/EXP-062-mt32-neighbor-attribution/summary.log
```

## 结果

全局：

```text
events=667612
mt32_calls=158862
mt32_total_ms=24790.637
```

Top neighbor patterns：

| Calls | Total ms | MT32 时间占比 | Prev | Next | 判断 |
| ---: | ---: | ---: | --- | --- | --- |
| 29,664 | 8,035.000 | 32.41% | `triton_red_fused__to_copy_add_mean_mul_pow_rocm_unquantized_gemm_rsqrt_3` | `triton_poi_fused_mul_rocm_unquantized_gemm_silu_slice_4` | 推断：MLP gate_up 到 down_proj 输入准备链路 |
| 19,776 | 2,912.967 | 11.75% | `triton_poi_fused_mul_rocm_unquantized_gemm_silu_slice_4` | `triton_red_fused__to_copy_add_copy__mean_mul_pow_rsqrt_5` | 推断：MLP down_proj 输出到残差/RMSNorm 或线性注意力状态链路 |
| 19,776 | 2,569.767 | 10.37% | `triton_red_fused__to_copy_add_copy__mean_mul_pow_rsqrt_5` | `Cijk_other` | 推断：紧邻另一个 Cijk，可能是连续小 GEMM/投影边界 |
| 9,888 | 2,678.253 | 10.80% | `triton_red_fused__to_copy_add_mean_mul_pow_rocm_unquantized_gemm_rsqrt_1` | `triton_poi_fused_mul_rocm_unquantized_gemm_silu_slice_2` | 推断：尾部 MLP gate_up 到 down_proj 输入准备链路 |
| 29,664 | 1,536.743 | 6.20% | `triton_poi_fused__to_copy__unsafe_view_add_clone_mean_mul_pow_reshape_rocm_unquantized_gemm_rsqrt_silu_view_2` | `triton_red_fused__to_copy_add_mean_mul_pow_rocm_unquantized_gemm_rsqrt_3` | 推断：MLP gate_up 前后归一化/激活链路 |
| 9,888 | 1,456.089 | 5.87% | `triton_poi_fused_mul_rocm_unquantized_gemm_silu_slice_2` | `triton_red_fused__to_copy_add_copy__mean_mul_pow_rsqrt_3` | 推断：尾部 MLP down_proj 输出到残差/RMSNorm |
| 654 | 1,240.676 | 5.00% | `other` | `other` | 非 artifact 边界，可能是启动/长 prefill 片段 |
| 9,270 | 1,204.944 | 4.86% | `triton_red_fused__to_copy_add_copy__mean_mul_pow_rsqrt_3` | `Cijk_other` | 推断：紧邻另一个 Cijk，可能是连续小 GEMM/投影边界 |

注意：这些模型位置是根据 artifact source comments 和邻近 kernel 名的推断，不是直接由 HIPOPS DB 记录的权重名。硬证据是 pattern 的调用数和耗时。

## 性能结果

未运行 benchmark。原因：本轮只是离线 profile attribution，没有候选配置。

## 精度结果

未运行 accuracy。原因同上。

## 结论

- 是否建议合并：无 runtime 候选可合并；保留脚本和记录用于后续归因。
- 是否需要继续 profiling：若继续 GEMM，应围绕 MLP gate_up/down 的 small-N replay pattern 做 native/custom GEMM feasibility，而不是调周边 pointwise/reduction。
- 已知风险：immediate neighbor pattern 不能完全替代真实 subgraph id 或权重名；CUDAGraph replay 中外部 GEMM 调用边界不直接暴露模型层名。
- 回滚方式：删除 `tools/experiments/exp062_mt32_neighbor_attribution.py`、本记录和 profile summary。

## 经验复盘

- 有效做法：按 immediate previous/next kernel 分组，比只看 MT32 总量更能定位重复 graph pattern；最大单一 pattern 占 MT32 时间 32.41%。
- 无效做法：继续优化 artifact-side Triton pointwise/reduction；这些 kernel 在 EXP-055 中总耗时远低于 Cijk。
- 踩坑：artifact benchmark snippet 的 run order 不等于真实 CUDAGraph 外部 GEMM 调用顺序；模型位置只能标注为推断。
- 环境事实：EXP-029 HIPOPS 中 `Cijk_MT32x16x4` 总计 158,862 calls / 24.791 s，top 8 neighbor patterns 覆盖约 87.26% MT32 时间。
- 测试成本：离线解析约数秒，无 DCU workload。
- 下一步建议：做一个 standalone native/Triton skinny GEMM feasibility probe，目标是 `N={1,2,4}, K=5120, M={16384,34816}` 和 MLP down-proj `M=5120,K=17408`，只在 isolated microbench 明显快于 rocBLAS/TunableOp 时再考虑 guarded service integration。
- 固化判断：进入单次实验记录并更新 `experiments/INDEX.md`；不更新长期指南；未达到更新 personal skill 的门槛。
