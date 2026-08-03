# 实验：EXP-054 Inductor artifact kernel map

- 日期：2026-07-09
- 主协调线程：当前 Codex goal 线程
- worktree 实验线程：无
- 验证线程：当前线程只读分析
- 分支或提交：`28d67d4`
- 优化方向：CUDAGraph / TorchInductor artifact kernel attribution
- 风险等级：profiling-only
- 改动摘要：无源码改动；对 `ec80c590b5` compile cache 下的 `artifact_compile_range_1_4096_subgraph_*` 做 `strings` 解析，抽取生成的 Triton kernel names、run calls、`rocm_unquantized_gemm` source nodes 和 tensor shape 注释。
- 关键代码路径：`/root/.cache/vllm/torch_compile_cache/ec80c590b5/rank_0_0/backbone/artifact_compile_range_1_4096_subgraph_*`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。本实验只读 compile artifacts，不作为收益结论。
- 是否使用 custom kernel：否。
- 是否使用自定义环境变量：否。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 命令与日志

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-054-inductor-artifact-kernel-map
```

分析命令：

```bash
python3 - <<'PY'
# for each artifact_compile_range_1_4096_subgraph_*:
#   strings <artifact>
#   parse async_compile.triton kernel names, .run calls,
#   Topologically Sorted Source Nodes, and rocm_unquantized_gemm tensor shapes
PY
```

主要输出：

```text
/public/home/xdzs2026_c250/profiles/EXP-054-inductor-artifact-kernel-map/summary.log
```

## 结果

Compile cache：

```text
/root/.cache/vllm/torch_compile_cache/ec80c590b5/rank_0_0/backbone
```

Artifacts：

| Subgraph | Artifact size | Kernel defs | Run calls | `rocm_unquantized_gemm` text count | 主要类型 |
| --- | ---: | ---: | ---: | ---: | --- |
| 0 | 2.7 MiB | 6 | 12 | 54 | 初始 layernorm + first linear-attn in-proj |
| 1 | 7.8 MiB | 14 | 20 | 1376 | linear-attn + MLP recurrent pattern |
| 2 | 7.8 MiB | 14 | 20 | 1376 | linear-attn + MLP recurrent pattern |
| 3 | 29 MiB | 18 | 28 | 1561 | full-attn block + MLP pattern |
| 4 | 4.4 MiB | 10 | 14 | 882 | tail/intermediate MLP pattern |
| 64 | 2.8 MiB | 8 | 8 | 1322 | final block/tail MLP pattern |

Key generated kernel names:

- `triton_poi_fused__to_copy__unsafe_view_add_clone_mean_mul_pow_reshape_rocm_unquantized_gemm_rsqrt_silu_view_2`
- `triton_red_fused__to_copy_add_mean_mul_pow_rocm_unquantized_gemm_rsqrt_3`
- `triton_poi_fused_mul_rocm_unquantized_gemm_silu_slice_4`
- `triton_red_fused__to_copy_add_copy__mean_mul_pow_rsqrt_5`
- `triton_poi_fused_mul_rocm_unquantized_gemm_sigmoid_view_0`

These match the kernel neighborhood pattern seen in EXP-032 around the hot Cijk kernels. The artifact source confirms those Triton kernels are surrounding pointwise/reduction work that consumes or prepares `rocm_unquantized_gemm` outputs, not replacements for the dense GEMM itself.

Representative GEMM tensor shapes found in artifact comments:

| Tensor shape annotation | Meaning |
| --- | --- |
| `bf16[s18, 34816][34816, 1]cuda:0` | MLP `gate_up_proj` output |
| `bf16[s18, 5120][5120, 1]cuda:0` | projection/down-projection residual-sized output |
| `bf16[s18, 17408][17408, 1]cuda:0` | MLP intermediate after slicing/activation |
| `bf16[s18, 14336][14336, 1]cuda:0` | full-attn `qkv_proj` output, present in subgraph 3 |

Subgraph 1/2 recurrent pattern includes:

```text
linear-attn in-proj/qkvz style fused pointwise
RMSNorm/reduction around rocm_unquantized_gemm
MLP gate_up rocm_unquantized_gemm
SiLU/slice pointwise
MLP down rocm_unquantized_gemm
post-MLP RMSNorm/reduction
```

Subgraph 3 adds full-attention related work and includes `bf16[s18, 14336]` qkv shape.

## 结论

- 是否建议改代码：否，本轮只读分析。
- EXP-054 strengthens the conclusion that EXP-032's hot pattern is dense GEMM replay embedded between Triton fused pointwise/reduction kernels.
- The artifact map does not reveal a new TunableOp row; it confirms the same GEMM shapes already covered by EXP-030/031/049 and explains why surrounding kernel names include `rocm_unquantized_gemm`.
- Continuing GEMM work should target native GEMM implementation feasibility or subgraph-level replay frequency attribution. It should not retry CSV row expansion, direct `F.linear`, LLMM1 routing, or HIP runtime knobs.

## 回滚方式

无源码改动。删除 `/public/home/xdzs2026_c250/profiles/EXP-054-inductor-artifact-kernel-map/` 即可清理分析产物。

## 经验复盘

- 有效做法：`strings` on vLLM compile artifacts can recover generated Triton source, run calls, source-node comments and tensor shape annotations without service startup.
- 无效做法：searching only `computation_graph.py` is insufficient for generated kernel names; artifact strings contain the concrete kernel names observed by hipprof.
- 踩坑：artifact comments contain `rocm_unquantized_gemm` in fused Triton kernel names because the fused kernels surround GEMM outputs, not because Triton implements the GEMM.
- 环境事实：artifact subgraphs for compile range `1-4096` are `0,1,2,3,4,64`; subgraph 3 is the largest and includes full-attention qkv shape `[s18,14336]`.
- 测试成本：无服务启动、无 DCU workload；一次 artifact string extraction.
- 下一步建议：build a subgraph replay frequency map from hipprof timeline and graph boundaries, or switch to native GEMM/custom kernel feasibility. Do not continue runtime env knobs.
- 固化判断：进入单次实验记录并更新 `experiments/INDEX.md`；不更新长期指南；未达到更新 personal skill 的门槛。
