# 实验方向索引

本文是后续 agent 的快速准入索引，只记录方向级结论和决策信息。单次命令、日志、指标明细和证据链仍以各 `EXP-*.md` 文件为准。

状态含义：

- `保留候选`：服务级 benchmark 有收益，且 SLA、完成率和精度风险可控。
- `已拒绝`：服务级无收益、回归、不可用或合规/稳定性风险过高。
- `待复测`：已有证据不足，不能作为收益结论。
- `profiling-only`：只用于诊断，不作为是否合并的依据。

启动新实验前必须先检查本索引。若要重试已拒绝方向，必须说明新的 profile 证据、不同实现路径或不同验证目标。

## 当前快速决策

| 方向 | 当前状态 | 后续动作 |
| --- | --- | --- |
| PyTorch TunableOp decode GEMM CSV | 保留候选 | 作为当前 decode GEMM/TPOT 主线；服务中只加载离线结果，不开启 tuning。 |
| Triton unified attention prefill `TILE_SIZE=16` + `BLOCK_M=64` | 保留候选 | 作为当前 TTFT/长上下文 prefill attention 主线。 |
| `_rocm_C` packaging | 前置能力可保留 | 只说明 extension 能构建打包；不能据此认定 gfx936 kernel route 可用。 |
| GEMM/Cijk MLP gate_up/down small-N replay | 当前 native route 暂停 | EXP-067 已以 exact gfx936 code object、rocprof traffic 和动态 occupancy 复核，MT32 同口径带宽余量约 9.9%，低于 15% native MFMA 准入门槛。 |
| 16k-32k `attention_2d` | 条件重开 | 仅在有实质内存访问、数据复用或算法等价优化思路时重开；简单 launch 参数不足以进入源码候选。 |
| Decode graph-external metadata / dirty slot mapping | 已拒绝 | EXP-073 的最终 `16-32K` 请求 decode 尾段中，全部 queue gap 只有 3.31%，实际 HIPCOPY 只有 0.26%，低于 5% 源码候选门槛。 |
| Decode 3D paged-attention K+V page layout | 已拒绝 | EXP-074 的 PMC 虽显示低 TCC hit 与 LDS wait，EXP-075 在精确 Q=1、16-segment、非连续页 fixture 上仍以 exact output 退化 57.64%。 |
| Decode 2D paged-attention fallback | 已拒绝 | EXP-076 的固定 Q=1、20,574-token、非连续页 fixture 中，2D 慢 4.89 倍且不满足 BF16 bitwise equality；不再做 2D/3D threshold 或 capture sweep。 |
| Profiling/attribution | 可继续 | 用 HIPOPS timeline、compile artifacts、rocBLAS trace 和分档 segment attribution 做准入证据；不要用 standalone microbench 或 `all 1` smoke 声明收益。 |

低 ROI 路线不要重复：

| 类别 | 不要重复 |
| --- | --- |
| TunableOp/GEMM 配置 | 单行 CSV 扩展、capture-size rows、`N=8/16/128` rows、假 row padding、direct `F.linear` routing、LLMM1 service routing、简单 Triton skinny GEMM。 |
| Attention 参数 | 全局 backend replacement、direct context attention route、简单 `BLOCK_M/TILE_SIZE/num_stages` sweep、inactive-row mask。 |
| Runtime 开关 | HIP runtime env 开关、prefix cache disable、CUDAGraph capture size 限制、FP8 KV runtime 参数。 |
| Decode metadata | 单请求 block-table/slot-mapping dirty-range patch、仅为 FULL graph 设计的 metadata fusion，除非新 trace 将图外成本提升到至少 5%。 |
| Decode KV layout | 3D decode 的 K-only 或 paired K+V token/dimension page-local transpose，以及由此派生的 stride/tile/stage/segment sweep。 |
| Decode attention routing | Q=1 2D fallback，以及 2D/3D route threshold、capture-size 或 launch-parameter sweep。 |
| 次级 kernel / 外部库 | FLA/GDN 简单 chunk/tile 参数、packed recurrent decode 开关、AITer/wvSplitK/RMSNorm 当前 gfx936 路线、简单 fused lm_head top-1 原型。 |

## PyTorch TunableOp / rocBLAS GEMM solution

- 状态：保留候选。
- 总结：离线选择 BF16 GEMM rocBLAS solution 并以 `PYTORCH_TUNABLEOP_TUNING=0` 加载 CSV，是当前已验证的 decode TPOT 优化主线。
- 已验证有效：`N={1,2,4}, K=5120, M={16384,34816}` decode rows 带来三档吞吐提升和 TPOT P99 约 28%-29% 下降；额外 `tn_14336_1_5120` row 进一步改善 TPOT，`gov_report 20` A/B 未发现该 row 导致精度差异。
- 待复测：无。
- 已验证无效：盲目扩展 prefill rows、actual-prefill rows、down-projection small-batch rows没有服务级收益或只有噪声级 microbench 收益；`N=8/16` 的 `M={14336,16384,34816},K=5120` large GEMM rows fresh-process A/B 也只有噪声级或更慢；EXP-049 证明 `N=128` capture-size rows 即使部分 fresh-process A/B 更快，服务级 `all 1` 仍无收益且启动/KV cache capacity 更差；EXP-057 证明 `tn_14336_4096_5120 -> Gemm_Rocblas_20981` 虽有 `rocblas-bench` 约 9.6% microbench 收益，但服务级 `all 10` 仅与 EXP-017 持平，row 已回滚；EXP-064 证明 `tn_5120_4096_6144 -> Gemm_Rocblas_20981` 只有约 3.6% fresh-process microbench 收益，服务级 4-8K `all 1` 持平，后续验证现场无效，row 已回滚；EXP-060 复核 EXP-031 服务 shape trace，确认没有 `N=3` row，剩余高频 `solution_index=0` rows 已被既有实验覆盖或属于 capture-size/tiny projection/lm_head 等拒绝路线；EXP-033 证明 small-N fake-row padding 到 N=2/N=4 在候选 TunableOp 环境下端到端更慢；EXP-035 证明全局强制 hipBLASLt/CK backend preference 不可取；EXP-040 证明 `_rocm_C.LLMM1` 虽在 isolated `N=1,K=5120` BF16 GEMM 上更快，但 Python-level service routing 会显著恶化 TPOT/吞吐；EXP-043 证明为 LLMM1 补 fake impl 后可消除 `torch.compile` fullgraph graph break，但服务级 routing 仍回归；EXP-045 证明 gfx936 全局绕过 `rocm_unquantized_gemm` custom op、直接 dispatch 到 `F.linear` 的 isolated compiled microbench 优势不能转化为服务级收益，且会略降 KV cache capacity；EXP-047 证明只对 `(16384,5120)`、`(5120,6144)`、`(5120,17408)` 做 shape-specific direct `F.linear` dispatch 仍无服务级收益；EXP-056 证明 rocBLAS solution-index API 并非缺失能力，PyTorch TunableOp 已通过 `Gemm_Rocblas_<id>` 使用同一机制；EXP-063 证明简单 Triton `tl.dot` skinny GEMM 对目标 small-N BF16 TN shapes isolated 也慢 2.5x-5.6x，不值得接入服务。
- EXP-066 收口：direct `rocblas_gemm_ex(solution_index)` wrapper 虽通过 build/import/fake、八个 target shape 的 BF16 exact equality、fullgraph、single-op graph 和 `all 1` smoke，但未出现服务级收益信号，且 `all 1` 不是 A/B 收益证据。因此该 exact runtime routing 已从源码移除并拒绝为当前候选；未继续 all10、分档吞吐或 accuracy。
- 不要重复：不要在 vLLM 服务中打开 `PYTORCH_TUNABLEOP_TUNING=1`；不要把 `RECORD_UNTUNED=1` 当正常运行模式；不要添加 fresh-process timing 更差的 row 或 `Default` row；不要继续扩展 TunableOp CSV 到 `N=128` 或 `N=24..120` capture rows；不要围绕不存在的 `N=3` row 做实验；不要重复添加 `tn_14336_4096_5120`、`tn_5120_4096_6144` 或其他只有 microbench 收益、无服务级收益的 prefill/down-proj row；不要在 `rocm_unquantized_gemm_impl` 中用额外 fake rows/临时 buffer padding 试图触发不同 small-N Tensile kernel；不要设置 `TORCH_BLAS_PREFER_CUBLASLT=1` 或用 PyTorch BLAS preference 全局强制 hipBLASLt；不要重复 LLMM1 service routing，包括补 fake impl 后的 gfx936 目标 shape 路线；不要全局绕过 gfx936 的 `rocm_unquantized_gemm` custom op 直接走 `F.linear`；不要重复 EXP-047 的 shape-specific direct `F.linear` dispatch 路线；不要重复简单 Triton `tl.dot` skinny GEMM prototype；不要把直接包装 `rocblas_gemm_ex(... rocblas_gemm_algo_solution_index ...)` 当作缺失 solution-index API 的新路线。
- 不要重复 EXP-066 的严格 shape-guarded direct rocBLAS wrapper/routing；只有不同 native kernel 实现并先有服务级 graph-replay attribution 与理论收益上限，才可按新实验重开。
- 可继续：EXP-029 显示三档混合窗口中 `Cijk MT32x16x4` 单独占 36.7%；EXP-030 证明该 kernel 是多 shape 聚合；EXP-031 给出服务 rocBLAS shape 清单但也确认 CUDAGraph replay 不反映在 rocBLAS call_count 中；EXP-032 进一步说明 `MT32x16x4` 是 graph replay 中穿插在 RMSNorm/SiLU/GEMM fused pattern 周围的重复热点；EXP-053 证明 compile cache 可低成本抽取 64 层的 GEMM 权重 shape 和 submod chain；EXP-054 进一步从 artifact strings 恢复了 generated Triton kernel names、run calls 和 GEMM tensor shape annotations，确认这些 Triton kernels 是 GEMM 周边 pointwise/reduction，不是 GEMM 本体；EXP-055 将 artifact names 与 HIPOPS timeline join 后显示最大周边 Triton kernel 总耗时仅 0.713s，而 `Cijk_MT32x16x4` 达 24.79s，因此 pointwise/reduction 调参 ROI 很低；EXP-056 证明目标 BF16 TN shapes 暴露 1319-1440 个合法 solution indices，但已有 TunableOp 主线已覆盖 solution-index 选择机制；EXP-057 将剩余 `MT256` 热点映射到 `N=4096` prefill/down-proj shapes，并确认单行 prefill row 无服务级收益；EXP-060 将漏网 row 审计收口，未发现可直接进入 CSV 实验的新 shape；EXP-062 按 HIPOPS immediate neighbor pattern 归因 `MT32x16x4`，最大 pattern 占 MT32 时间 32.41%，top 8 patterns 覆盖约 87.26%，指向 MLP gate_up/down small-N replay 链路而不是周边 pointwise；EXP-063 排除简单 Triton skinny GEMM；EXP-066 提供了 direct `rocblas_gemm_ex` event time 比 `F.linear` + TunableOp 低约 11%-20% 的 isolated overhead 证据；EXP-067 复核当前 CSV 下三个 N=1 target 全部落到同一 `MT32x16x4...ISA936` kernel，并采得无 scratch、无 LDS bank conflict、约 20% L2 hit 的 PMC，但尚无可比较 HBM roofline 或 occupancy/ISA 反汇编证据。native GEMM 必须先补齐这些证据，不能直接进入实现。不要重复 CSV 扩展、fake-row padding、周边 pointwise/reduction 调参、无 overhead 证据的 direct rocBLAS wrapper、简单 Triton GEMM 或全局 BLAS backend preference。
- EXP-066 的结果取代上一条中 direct wrapper 的临时准入表述：后续 GEMM 只考虑先精确映射 replay `(N,K,M)`、层位和分档频次的 gfx936/BW200 native MFMA/Tensile-style kernel feasibility；不要再试图只消除 rocBLAS/Python wrapper 开销。
- 关联实验：[EXP-005](EXP-005-pytorch-tunableop-gemm-probe.md), [EXP-006](EXP-006-tunableop-prefill-4096-gemm.md), [EXP-007](EXP-007-tunableop-record-untuned-shape-audit.md), [EXP-008](EXP-008-tunableop-extra-decode-14336.md), [EXP-010](EXP-010-gov-report-extra14336-ab.md), [EXP-011](EXP-011-tunableop-actual-prefill-shapes.md), [EXP-012](EXP-012-tunableop-decode-downproj-smallbatch.md), [EXP-013](EXP-013-current-candidate-hipprof.md), [EXP-018](EXP-018-blockm64-postprofile.md), [EXP-027](EXP-027-tunableop-n8-n16-gemm-probe.md), [EXP-029](EXP-029-all1-postretained-profile.md), [EXP-030](EXP-030-cijk-mt32-shape-map.md), [EXP-031](EXP-031-rocblas-service-shape-trace.md), [EXP-032](EXP-032-cudagraph-kernel-neighborhood.md), [EXP-033](EXP-033-n1-gemm-padding-probe.md), [EXP-035](EXP-035-blas-backend-preference-probe.md), [EXP-040](EXP-040-gfx936-llmm1-n1-gemm.md), [EXP-043](EXP-043-llmm1-fake-compile-route.md), [EXP-045](EXP-045-gfx936-direct-linear-dispatch.md), [EXP-047](EXP-047-shape-direct-linear-dispatch.md), [EXP-049](EXP-049-tunableop-n128-capture-rows.md), [EXP-053](EXP-053-compile-cache-graph-attribution.md), [EXP-054](EXP-054-inductor-artifact-kernel-map.md), [EXP-055](EXP-055-hipops-artifact-frequency-map.md), [EXP-056](EXP-056-rocblas-solution-index-audit.md), [EXP-057](EXP-057-mt256-14336-prefill-row.md), [EXP-060](EXP-060-missed-tunableop-row-audit.md), [EXP-062](EXP-062-mt32-neighbor-attribution.md), [EXP-063](EXP-063-triton-skinny-gemm-probe.md), [EXP-064](EXP-064-downproj-4096-row-aborted.md), [EXP-066](EXP-066-rocblas-direct-wrapper-overhead.md), [EXP-067](EXP-067-current-tunableop-mt32-pmc.md)。
- 是否应升级到长期指南：runtime env、tuning disabled 和 isolated service launch 已适合放入 runbook；具体 row 结论保留在实验记录和本索引。

## Triton unified attention prefill tiling

- 状态：保留候选。
- 总结：在 `TRITON_ATTN` 的 Qwen3.5 full-attention BF16/FP16 prefill path 上，`TILE_SIZE=16` 和 prefill `BLOCK_M=64` 是当前最有效的 TTFT/吞吐优化。
- 已验证有效：EXP-015 的 tile16 降低长上下文 prefill attention 成本；EXP-017 的 prefill `BLOCK_M=64` 进一步降低 TTFT，三档 Output Tokens/s 均提升，TPOT 和小样本精度无明显回归。
- 已验证无效：`TILE_SIZE=8` 严重回归；`TILE_SIZE=32` 在该 shape 上慢；`TILE_SIZE=64` 或 `BLOCK_M=256` shared memory 超限；`BLOCK_M=128` 约 2x 慢；显式 `num_stages=2` 仅噪声级；EXP-059 的 `BLOCK_M=64,num_queries_per_kv=6` inactive-row mask 虽有约 0.6%-0.9% standalone 收益，但服务级 `all 10` 持平或略低，已回滚；EXP-061 复测 Qwen3.5 prefill-like 2D kernel launch，`64x32`、`32x16`、`64x8`、`128x16` 在 13962/20574 tokens 随机张量上均明显慢于当前 `64x16`；EXP-065 证明直接复用现有 3D segmented softmax 做长 prefill 时，完整 3D partial kernel + reduce_segments 在 7574/13962/20574 tokens 上比当前 2D 慢约 1.5x-1.7x，并需要最高约 3.8 GiB 额外 fp32 workspace；EXP-068 证明 query-head-major paged prefill 虽保持正确性和非连续页，但破坏 6-head GQA KV tile 复用，五段真实 chunk 累计慢 28.29%，不可进入 runtime；EXP-069 保留 GQA reuse 后仅拆分 prefix/tail causal loop，仍累计慢 19.21%，也不可进入 runtime；EXP-070 证明 K-only page-local transpose 虽 exact equal，但在 `context=16384,q=3489` 随机页主形状慢 63.28%，不能进入 runtime。
- 不要重复：不要继续扩大 `BLOCK_M` beyond 64；不要重复 `TILE_SIZE=8/32`、`BLOCK_M=32/128` 这类简单 launch 参数 sweep；不要基于单轮 noisy microbench 改 launch meta；不要只看 `all 1` 就判定收益；不要重复 EXP-059 的 active/inactive query row mask 或类似小于 1% microbench-only attention row-mask patch；不要直接放开 `max_seqlen_q > 1` 让长 prefill 走现有 3D segmented softmax，除非是新的 prefill-specific kernel/workspace 设计且先有明显 standalone 总成本收益；不要重复 query-head-major paged prefill、仅靠 prefix mask-elision 的 GQA head 拆分、仅靠 prefix/tail loop 拆分的 group-major clone，或 K-only page-local transpose layout。
- 可继续：EXP-058 显示全局汇总会稀释长上下文瓶颈，16-32K 分档 segment 中 attention_2d 占约 28.27%，可作为重开长上下文 prefill attention 的新准入证据；EXP-061 已排除相邻 launch 参数，后续只有在存在更实质的算法/内存访问改变并先取得 standalone 明显收益时才进入 guarded source patch，不要重复全局 attention backend replacement、direct context attention route 或简单 launch sweep。
- 关联实验：[EXP-013](EXP-013-current-candidate-hipprof.md), [EXP-015](EXP-015-triton-prefill-tile16.md), [EXP-016](EXP-016-tile16-postprofile-and-blockm-probe.md), [EXP-017](EXP-017-triton-prefill-blockm64.md), [EXP-018](EXP-018-blockm64-postprofile.md), [EXP-020](EXP-020-attention-blockm128-probe.md), [EXP-021](EXP-021-attention-launch-meta-probe.md), [EXP-022](EXP-022-attention-tile-after-blockm64-probe.md), [EXP-058](EXP-058-segment-bucket-attribution.md), [EXP-059](EXP-059-attention-active-row-mask.md), [EXP-061](EXP-061-attention-2d-launch-sweep.md), [EXP-065](EXP-065-attention-3d-prefill-probe.md), [EXP-068](EXP-068-query-head-major-paged-prefill.md), [EXP-069](EXP-069-gqa-group-major-prefix-paged-prefill.md), [EXP-070](EXP-070-ktranspose-paged-attention-probe.md)。
- 是否应升级到长期指南：若后续再次出现 profile -> microbench -> service 验证闭环收益，可把“shape-level Triton launch probe”写入 `optimization-playbook.md`。

## Attention backend replacement

- 状态：已拒绝。
- 总结：全局切换内置 `ROCM_ATTN` 或把纯 prefill 改走 direct Triton context attention 都没有形成服务级收益。
- 已验证有效：无可保留服务级方案。
- 已验证无效：`--attention-config '{"use_prefill_decode_attention":true}'` 能降低部分 TTFT，但 TPOT P99 恶化到 105-206 ms，三档吞吐明显下降；direct `context_attention_fwd()` microbench 有 11%-14% 优势，但服务级 `all 10` 收益不足且 16-32K 回归。
- 不要重复：不要仅凭 isolated attention kernel microbench 或单个 prefill hotspot 全局替换 backend；不要保留影响 decode TPOT 的 attention backend 切换。
- 可继续：只在有新证据表明替换路径不影响 decode TPOT，且能通过 `all 10` 服务验证时重开。
- 关联实验：[EXP-014](EXP-014-rocm-attn-prefill-decode-backend.md), [EXP-023](EXP-023-direct-triton-prefill-rejected.md)。
- 是否应升级到长期指南：暂保留在索引；若后续 agent 再次提出全局 `ROCM_ATTN`，可把拒绝结论升级到 `optimization-playbook.md`。

## CUDA graph capture sizing

- 状态：已拒绝当前配置。
- 总结：将服务启动参数限制为 `--cudagraph-capture-sizes 1 2 4` 可以缩短 graph capture 阶段并降低 capture 额外显存，但没有改善竞赛脚本稳态吞吐。
- 已验证有效：graph capture 从默认约 8-10 s / 0.29 GiB 降到 2 s / 0.08 GiB。
- 已验证无效：`all 1` 三档吞吐没有收益，4-8K 从既有 12.74 tok/s 降到 12.60，8-16K 近似持平，16-32K 近似持平。
- 不要重复：不要只根据服务启动 capture 时间或 capture 显存下降保留该参数；不要在没有新 graph padding 证据时把 capture sizes 固化到启动脚本。
- 可继续：只有未来 profile 明确显示 capture size/padding 影响稳态 decode，或需要专门优化服务冷启动而非竞赛吞吐时再重开。
- 关联实验：[EXP-036](EXP-036-cudagraph-capture-sizes-probe.md)。
- 是否应升级到长期指南：暂不升级；单次 runtime 参数探测留在索引和实验记录。

## HIP graph runtime knobs

- 状态：已拒绝。
- 总结：已测试的 HIP graph/event runtime knobs 不能改善当前服务级 CUDAGraph replay 吞吐或 TPOT。
- 已验证有效：无服务级收益。
- 已验证无效：EXP-051 设置 `HIP_USE_GRAPH_QUEUE_POOL=0` 后服务可启动，但 `all 1` 三档吞吐为 `12.69 / 10.23 / 2.79`，与默认候选基本持平或略慢；KV cache size 只有 25,872 tokens，低于默认保留候选常见的约 27,440 tokens。EXP-052 设置 `HIP_KERNEL_EVENT_SYSTENFENCE=0` 后服务可启动且 KV cache size 保持 27,440 tokens，但 `all 1` 三档吞吐为 `12.69 / 10.25 / 2.80`，仍无服务级收益。
- 不要重复：不要把 `HIP_USE_GRAPH_QUEUE_POOL=0` 或 `HIP_KERNEL_EVENT_SYSTENFENCE=0` 固化到启动脚本；不要只根据 graph/capture 直觉改 HIP runtime 环境变量，必须用服务级 benchmark 判断。
- 可继续：只有未来 profile 明确显示 HIP graph queue pool、event fence 或 graph launch path 是主要稳态瓶颈，并且有不同实现路径或厂商明确建议时再重开。
- 关联实验：[EXP-051](EXP-051-hip-graph-queue-pool-off.md), [EXP-052](EXP-052-hip-event-systemfence-off.md)。
- 是否应升级到长期指南：暂不升级；单次 runtime env 结论保留在索引。

## Prefix caching runtime parameter

- 状态：已拒绝。
- 总结：在当前单请求长上下文服务中，临时追加 `--no-enable-prefix-caching` 能生效，但没有改善三档 all1 吞吐、TTFT P99 或 TPOT P99。
- 已验证有效：无服务级收益。
- 已验证无效：EXP-042 all1 结果为 `4K-8K 12.71 / TPOT 46.77 ms`、`8K-16K 10.25 / TPOT 47.98 ms`、`16K-32K 2.80 / TPOT 48.70 ms`，与 EXP-038 默认 all1 基本持平；`hotpotqa 1` 正常但仅证明 smoke 精度无异常。
- 不要重复：不要把 `--no-enable-prefix-caching` 作为吞吐优化保留；不要只根据 prefix caching 对单请求无复用这一推理来跳过服务级验证。
- 可继续：只有未来 profile 直接显示 prefix hashing/cache coordinator 是主要 TTFT 或 Python 热点，且用不同实现路径而不是简单 CLI 关闭时再重开。
- 关联实验：[EXP-042](EXP-042-prefix-cache-disable.md)。
- 是否应升级到长期指南：暂不升级；单次低风险 runtime 参数结论保留在索引。

## KV Cache dtype / FP8

- 状态：已拒绝当前 runtime 参数。
- 总结：`--kv-cache-dtype fp8_e4m3` 能显著增加 KV cache capacity，但当前 Qwen3.5 / TRITON_ATTN 服务上性能全面回归；带 `--calculate-kv-scales` 的动态 scales 变体启动失败。
- 已验证有效：静态 FP8 KV 将 GPU KV cache size 从默认约 27,440 tokens 提升到 54,880 tokens，`hotpotqa 1` smoke 正常。
- 已验证无效：动态 scales 变体在 CUDA graph capture/warmup 阶段触发 `AssertionError: A non 1.0 q_scale is not currently supported`；静态 scales 变体 `all 1` 三档吞吐回归到 `11.70 / 8.62 / 2.00`，TTFT P99 和 TPOT P99 均比默认候选更差。
- 不要重复：不要仅根据 KV cache capacity 翻倍保留或重试 FP8 KV runtime 参数；不要在当前 TRITON_ATTN 路径直接使用 `--calculate-kv-scales`；不要把静态 scale=1 的 FP8 KV 作为性能候选。
- 可继续：只有未来 profile 明确显示 attention/KV cache 成为主瓶颈，并且先解决非 1.0 `q_scale` 支持或提供更快 FP8 prefill/decode kernel 时，才重开 FP8 KV。
- 关联实验：[EXP-046](EXP-046-kv-cache-fp8-probe.md)。
- 是否应升级到长期指南：暂不升级；单次 runtime 参数结论保留在索引。

## FLA / GDN kernels

- 状态：已拒绝当前参数改动。
- 总结：EXP-018 显示 FLA/chunk/conv 已是次级热点，但已测试的 chunk size、`chunk_fwd_kernel_o` 配置和 GDN causal conv1d feature tile 改动不值得保留。
- 已验证有效：无服务级保留方案。
- 已验证无效：GDN `chunk_size=16/32` 慢于默认 64；`chunk_size=128` 不合法；`chunk_fwd_kernel_o` 当前 autotune 配置接近最优，固定其他配置只有噪声级收益或可能损害长上下文；`chunk_fwd_o` 长序列 warmup服务级无收益且拉长启动/降低 KV cache tokens；`chunk_gated_delta_rule_fwd_h` short-cache 与 fresh-long 配置一致，不支持 warmup 或配置 patch；`causal_conv1d_fn/update` 的 `BLOCK_N=1024` 虽有 isolated prefill microbench 收益，但 `all 1` 服务级三档吞吐/TPOT 基本持平或略慢；禁用 `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` 没有服务级收益；`recompute_w_u_fwd` 的 `BK/BV=128/128` 虽在 standalone microbench 比默认 `64/64` 快约 11%-17%，但 `all 10` 服务级三档吞吐仍与保留候选持平。
- 不要重复：不要降低 GDN chunk size；不要仅根据 `chunk_fwd_kernel_o` 占比就写死 Triton config；不要为 `chunk_fwd_o` 或 `fwd_h` 增加长序列启动 warmup；不要重复 GDN causal conv1d `BLOCK_N` 参数探测；不要重复 packed recurrent decode runtime 开关 A/B；不要重复 `recompute_w_u_fwd` 简单 `BK/BV` tile 放大；standalone probe 的 `g` 输入需用 fp32/fp64 以避免 `exp()` 编译错误，conv1d prefill probe 的 conv state 需匹配服务中的 transpose stride。
- 可继续：若重开 FLA/GDN，必须基于新的 profile 证据和不同实现路径，而不是已有参数探测重试。但当前 ROI 低于剩余 GEMM/Cijk 形状审计。
- 关联实验：[EXP-018](EXP-018-blockm64-postprofile.md), [EXP-019](EXP-019-fla-gdn-chunk-size-probe.md), [EXP-024](EXP-024-fla-chunk-o-config-probe.md), [EXP-025](EXP-025-gdn-long-chunk-o-warmup.md), [EXP-026](EXP-026-fla-fwd-h-config-probe.md), [EXP-039](EXP-039-gdn-conv1d-blockn-probe.md), [EXP-041](EXP-041-disable-packed-recurrent-decode.md), [EXP-044](EXP-044-wy-fast-bkbv128-probe.md)。
- 是否应升级到长期指南：暂保留在索引；还未形成可复用流程规则。

## lm_head / sampler path

- 状态：已拒绝当前低风险绕行。
- 总结：现有 `get_top_tokens()` 仍计算 full-vocab lm_head logits，不能消除主要 GEMM/写回成本；安全绕过 `_sample()` 的条件复杂且收益有限。
- 已验证有效：无。
- 已验证无效：TunableOp 对 `tn_248320_1_5120` 未优于 default；仅改用现有 argmax helper 不会避免 full logits materialization；EXP-034 的简单 Triton two-stage fused matvec+argmax 虽然 token 一致，但比 baseline `linear+argmax` 慢约 19%-50%。
- 不要重复：不要把 greedy/no-logprob 场景直接绕过 sampler，除非完整证明 penalties、grammar、bad words、allowed token mask、custom logits processors、logprobs 和输出格式都不受影响；不要把 `LogitsProcessor.get_top_tokens()` 当作单卡 lm_head 优化；不要接入 EXP-034 的简单 Triton top-1 prototype。
- 可继续：只有具备更强 native/custom fused matvec+argmax kernel，或其他避免 materializing full logits 且实测快于 rocBLAS/Tensile baseline 的方案，并配套正确性测试时再重启。
- 关联实验：[EXP-007](EXP-007-tunableop-record-untuned-shape-audit.md), [EXP-008](EXP-008-tunableop-extra-decode-14336.md), [EXP-009](EXP-009-greedy-lm-head-audit.md), [EXP-034](EXP-034-fused-lm-head-argmax-probe.md)。
- 是否应升级到长期指南：暂保留在索引。

## ROCm custom extension / AITer readiness

- 状态：packaging 可保留，目标 kernel 路线已拒绝。
- 总结：`vllm._rocm_C` packaging 可作为已有 extension 能力保留，但 `wvSplitK`、AITer/Triton A16W16 和当前安装的 AITER RMSNorm 在 gfx936/BW200 上不适合作为当前优化路线。
- 已验证有效：启用 `_rocm_C` wheel packaging 后 import 和 op registration 成功，且不改变默认推理路径。
- 已验证无效：`wvSplitK` target shapes 在 gfx936 runtime unsupported；EXP-048 证明把 skinny GEMM 真实实现扩编到 gfx936 不是简单宏遗漏，当前源码依赖 gfx936 不支持的 `v_dot2c_f32_f16`，fallback 变体也未形成可安装候选；AITer package 可 import 但 vLLM support gate 返回 unsupported，且 A16W16 configs 只有 MI300X/MI350X，没有 BW200 配置；EXP-050 证明当前安装的 AITER `rms_norm` 直接调用也因 `module_rmsnorm.so` 缺少当前 PyTorch/HIP 符号而失败；`LLMM1` 在 gfx936 上可执行但接入 vLLM 服务会导致 TPOT/吞吐明显回归；补 `_rocm_C::LLMM1` fake impl 后可以消除 isolated `torch.compile(fullgraph=True)` graph break，但服务级 routing 仍回归。
- 不要重复：不要把 op 注册成功等同于目标 ASIC/shape 可用；不要强行复用 MI300X/MI350X AITer configs 到 BW200/gfx936 服务路径；不要仅凭 `import aiter` 成功就打开 `VLLM_ROCM_USE_AITER*` 或把 `gfx936` 加入 AITER gate；不要重试 AITER RMSNorm，除非先有与当前 PyTorch/HIP ABI 匹配的新 AITER package；不要仅凭 isolated `_rocm_C` kernel microbench 收益接入服务 routing；不要重复 LLMM1 fake impl + gfx936 routing；不要继续把当前 `skinny_gemms.cu` 的 `wvSplitK` 通过宏或简单 DOT2C fallback 扩到 gfx936。
- 可继续：只作为只读 capability check 或未来 custom kernel packaging 前置；性能优化优先走已验证的 TunableOp/Triton attention 路线。
- 关联实验：[EXP-002](EXP-002-rocm-c-packaging.md), [EXP-003](EXP-003-wvsplitk-gfx936-shape-probe.md), [EXP-004](EXP-004-aiter-triton-a16w16-gfx936-probe.md), [EXP-040](EXP-040-gfx936-llmm1-n1-gemm.md), [EXP-043](EXP-043-llmm1-fake-compile-route.md), [EXP-048](EXP-048-gfx936-skinny-gemm-compile-probe.md), [EXP-050](EXP-050-aiter-rmsnorm-gfx936-probe.md)。
- 是否应升级到长期指南：如果后续再次遇到 ASIC unsupported 但 op registered 的问题，再更新专项环境或 kernel guide。

## Profiling and workflow

- 状态：profiling-only。
- 总结：hipprof trace 只有在正确 session、follow-fork 和关闭顺序下才生成有效 `hipkernel.csv`/`hiptrace.csv`/`pftrace`；profile 后必须重新排序热点，不能沿用过期瓶颈。
- 已验证有效：trace-off session、follow-fork、workload 后 stop/flush、再优雅停止 APIServer/EngineCore 的 close order 能导出有效 trace；每次保留优化后重新 profile 能发现热点从 attention 迁移到 GEMM/Cijk 和 FLA/chunk；清理外部服务后，`all 1` 混合 trace 可成功导出并给出三档混合 hotspot；复制 hipprof SQLite DB 到 `/tmp` 后解析 `HIPOPS` 明细表，可低成本分析 kernel 时间序列和邻近 pattern；PyTorch profiler 可提取 `aten::linear/matmul/mm` shapes，辅助把 Cijk/GEMM 映射回框架层 shape；读取 vLLM compile cache 的 `computation_graph.py` 可低成本抽取模型层、GEMM 权重 shape 和 submod chain；对 compile artifacts 运行 `strings` 可恢复 generated Triton kernel names、run calls、source-node comments 和 tensor shape annotations；将 artifact kernel names 与 HIPOPS timeline join，可判断 generated pointwise/reduction kernels 的真实调用频次和收益上限；重装后必须从 `/tmp` 或其他非源码目录验证 installed wheel 和 compiled extension。
- 已验证无效：在没有有效 `kernel.csv` 的情况下盲跑 PMC；把 HIP API 的 `hipMemcpyAsync` 等 wait 时间直接解释成 copy kernel 主因；服务启动被非本轮控制的 `pts/2` 进程重复启动或 hipprof DB 前缀冲突污染时，不能继续把该 profile 当作证据；rocBLAS `call_count` 不能代表 CUDAGraph replay kernel frequency；PyTorch profiler `record_shapes=true` 长窗口会显著放大启动/请求开销并可导致 EngineCore VMFault。
- 不要重复：不要从源码树验证 installed wheel compiled extension；不要在 `kernel.csv` 分类时把 `Total` 行当独立 kernel；不要用 profiling-only 结果声明收益；不要复用已存在的 hipprof `.db` 输出前缀；长 profile 前必须确认所有终端没有正在启动 `./start_vllm.sh`；不要把导出的 `hiptrace.csv` 当 timeline，它只是 HIP API 聚合，kernel 时间序列应从 SQLite `HIPOPS` 表解析；不要用 EXP-037 的 `torch_profiler_record_shapes=true,max_iterations=120` 配置跑服务 benchmark。
- 可继续：保留小样本 hipprof 作为任务准入证据，再用竞赛脚本验证收益；如需重跑 `all 1` 混合 profile，先确保单卡无残留服务、使用全新 output prefix，并记录 session / run dir；如需 shape 清单，可短时使用 `ROCBLAS_LAYER=4`，但不要把它当作 replay 频次；如需 PyTorch profiler，改用更短窗口、`record_shapes=false` 或手工单请求，且完成后必须跑无 profiler smoke；如需模型级 shape 入口，先读当前 compile cache；如需 generated kernel name 到 source-node 的映射，先跑 artifact `strings`；如需判断 artifact kernels 是否值得优化，再 join HIPOPS frequency；如需判断分档瓶颈，不要只看全局 kernel 汇总，可按 HIPOPS gap segment 与 throughput 日志顺序对齐。
- 关联实验：[EXP-000](EXP-000-workflow-doc-rehearsal.md), [EXP-001](EXP-001-pre-optimization-decode-profiling.md), [EXP-013](EXP-013-current-candidate-hipprof.md), [EXP-016](EXP-016-tile16-postprofile-and-blockm-probe.md), [EXP-018](EXP-018-blockm64-postprofile.md), [EXP-028](EXP-028-all1-postretained-profile-aborted.md), [EXP-029](EXP-029-all1-postretained-profile.md), [EXP-031](EXP-031-rocblas-service-shape-trace.md), [EXP-032](EXP-032-cudagraph-kernel-neighborhood.md), [EXP-037](EXP-037-torch-profiler-gemm-attribution.md), [EXP-038](EXP-038-post-reinstall-smoke.md), [EXP-053](EXP-053-compile-cache-graph-attribution.md), [EXP-054](EXP-054-inductor-artifact-kernel-map.md), [EXP-055](EXP-055-hipops-artifact-frequency-map.md), [EXP-058](EXP-058-segment-bucket-attribution.md), [EXP-060](EXP-060-missed-tunableop-row-audit.md), [EXP-062](EXP-062-mt32-neighbor-attribution.md)。
- 是否应升级到长期指南：close-order、force reinstall、isolated launcher 等已适合沉淀到 runbook/profile guide；单次热点数字留在实验文件。
