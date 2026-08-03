# 实验：EXP-067 current TunableOp MT32 PMC

- 日期：2026-07-10
- 主协调线程：当前 Codex 线程
- 验证线程：不适用；本轮为串行 standalone profiling-only 探针
- 分支或提交：当前工作树，无源码改动
- 优化方向：确认当前 TunableOp CSV 下 `N=1,K=5120,M={14336,16384,34816}` 的实际 rocBLAS/Tensile kernel，并采集其 PMC 资源与访存计数器。
- 风险等级：profiling-only
- 改动摘要：无 vLLM、CSV、启动脚本或评测脚本改动；只在空闲 DCU 上运行三个随机 BF16 `F.linear` standalone trace/PMC。
- 关键输入：`tools/vllm-rocm/tunableop_results0.csv`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、评测参数、scheduler 或服务代码；未引入缓存、量化、剪枝或模型语义变化。

## 准入与目的

EXP-058/062 说明 Cijk/GEMM 仍是高权重输入档的主要成本，但更早的 MT32 shape map 已不一定代表当前 TunableOp CSV 选出的 solution。先验证当前三个 N=1 MLP target shape 的实际 kernel，随后仅对精确 kernel name 跑静态 PMC。目标不是宣称吞吐收益，而是判断是否已有支持 gfx936 native GEMM 的瓶颈证据。

运行前 `hy-smi` 为 VRAM 0%、HCU 0%，且未见 vLLM、EngineCore、benchmark 或 hipprof 残留。输出根目录已经过写权限检查：

```text
/public/home/xdzs2026_c250/profiles/EXP-067-current-tunableop-pmc
```

## 命令与产物

三个 shape 均以独立进程串行运行；环境固定为：

```bash
HIP_VISIBLE_DEVICES=0 \
PYTORCH_TUNABLEOP_ENABLED=1 \
PYTORCH_TUNABLEOP_TUNING=0 \
PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv
```

每个 shape 先运行：

```bash
hipprof --hip-trace -o <shape>_trace python3 -c '<allocate BF16 x/w; 12 warmups; 120 F.linear calls; synchronize>'
```

然后对 trace 确认的完整 `Cijk_MT32x16x4...ISA936...WGM1` name 运行：

```bash
hipprof --pmc --kernel-name '<exact Cijk name>' --pmc-type 3 \
  -o <shape>_pmc python3 -c '<same BF16 F.linear workload>'
```

原始产物：

- `n1_k5120_m{14336,16384,34816}_trace.hipkernel.csv`
- `n1_k5120_m{14336,16384,34816}_pmc.csv`
- 同名 `.log` 和 `.db`
- `pmc_summary.csv`
- `rocm_bandwidth_test.log`

每个 trace 和 PMC log 都含 `HIP_PROF:finish`；每个 PMC CSV 都是 132 条精确 kernel-filter 记录。

## 当前 solution 与时间

三个 shape 都实际落到同一个当前 kernel：

```text
Cijk_Alik_Bljk_BBH_MT32x16x4_..._GRVW2_..._ISA936_..._WGM1
```

| Shape `(N,K,M)` | Trace calls | Cijk average | 有效 weight+output GB/s | BF16 GEMM GFLOP/s |
| --- | ---: | ---: | ---: | ---: |
| `(1,5120,14336)` | 132 | 115.655 us | 1269.6 | 1269.3 |
| `(1,5120,16384)` | 132 | 131.174 us | 1279.3 | 1279.0 |
| `(1,5120,34816)` | 132 | 271.775 us | 1312.1 | 1311.8 |

有效带宽按最少的 BF16 `weight + input + output` 字节除以 trace duration 计算。它是应用层有效带宽，不等同于 HBM transaction 带宽。

## PMC 结果

下表为每个 shape 的 132 条 PMC 记录平均值。`ISA936` 是 Tensile kernel name 的目标架构 tag；本轮没有可直接归属到该 rocBLAS library kernel 的 code object，因此未伪造 SASS/ISA 反汇编结论。

| 指标 | 14336 | 16384 | 34816 | 判断 |
| --- | ---: | ---: | ---: | --- |
| grid / workgroup | 1,835,008 / 512 | 2,097,152 / 512 | 4,456,448 / 512 | 大 grid，不是 launch 欠并行。 |
| LDS / scratch | 32 KiB / 0 | 32 KiB / 0 | 32 KiB / 0 | 无 spill 证据。 |
| arch VGPR / SGPR / wave | 128 / 112 / 64 | 128 / 112 / 64 | 128 / 112 / 64 | 寄存器可能限制 occupancy，但 PMC 没有直接 occupancy counter。 |
| `GRBM_GUI_ACTIVE / GRBM_COUNT` | 1.000 | 1.000 | 1.000 | kernel 执行期间 GPU 持续活跃；不是 CPU launch/sync 空洞。 |
| L2 hit rate (`TCC_HIT/(HIT+MISS)`) | 20.0% | 20.0% | 20.1% | streaming 读特征明显。 |
| `SQ_LDS_BANK_CONFLICT / SQ_INSTS_LDS` | 0.000 | 0.000 | 0.000 | 不支持 LDS bank-conflict 假设。 |
| `SQ_WAIT_INST_LDS / SQ_INSTS_LDS` | 1.136 | 1.172 | 1.058 | counter 单位为 quad-cycles，不能当占比；仅表明存在 LDS wait。 |
| `SQ_INSTS_VMEM_RD / SQ_INSTS_VALU` | 0.076 | 0.076 | 0.076 | 有显著全局读，不足以单独判定 HBM 饱和。 |
| `TCC_MISS` per call | 1,147,474 | 1,311,378 | 2,786,531 | 仅为 miss request count，文档未定义 byte conversion。 |

为了展示单位不确定性，若武断把每次 TCC miss 视作 64 B，得到 635.0/639.8/656.2 GB/s。这不是可认证的实际 HBM GB/s，不能用于 roofline 或余量判断。

同机 `/opt/dtk/bin/rocm-bandwidth-test` 的 GPU self-copy 峰值为 990.391 GB/s。该 copy benchmark 的传输路径、读写比和 cache 口径与 GEMM 不同，且低于本实验的应用层有效带宽；因此不能把 990.391 GB/s 当作 GEMM 的 HBM roofline。

## ROCprof 补充：同口径流量与占用

后续定位到 exact rocBLAS code object：

```text
/opt/dtk-26.04-DCC2602-0317/lib/rocblas/library_gpu5/
TensileLibrary_Type_BB_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx936.co
```

该 object 的 `llvm-readelf` resource metadata 为 gfx936、LDS 32 KiB、workgroup 512、VGPR 128、SGPR 100、wave64、无 spill；`llvm-objdump --mcpu=gfx936` 确认存在 `v_mmac_f32_16x16x16_bf16`。PMC 中 SGPR=112 与 object metadata 的 100 仍有工具口径差异，未将它们混为同一数值。

`rocprof` 的 gfx936 `FetchSize/WriteSize` 是 EA0+EA1 事务字节口径；`TCC_HIT/MISS` 只有 hit/miss count，不能换算为字节。本次使用 exact kernel filter、132 个 dispatch 的结果：

| Metric | MT32 median | 说明 |
| --- | ---: | --- |
| Duration | 120.799 us | `EndNs - BeginNs` |
| FetchSize | 143374.0625 KiB | video-memory read traffic |
| WriteSize | 28.0 KiB | video-memory write traffic |
| Read+write bandwidth | 1215.6 GB/s | 同口径 traffic / duration |
| Dynamic mean waves/CU | 11.69 | `SQ_ACCUM_PREV_HIRES / GRBM_GUI_ACTIVE / 80` |
| Dynamic occupancy ratio | 29.2% | 以 4 SIMD/CU x 10 waves/SIMD 为分母 |

作为同口径上限参照，512 MiB x 2 read + 512 MiB write 的 BF16 `torch.add` streaming kernel 在相同 `rocprof` metric 下达到 1335.8 GB/s。MT32 相对该实测流量带宽的余量约为 `(1335.8 / 1215.6 - 1) = 9.9%`。

原始产物：`rocprof_exact_mt32_split.csv`、`rocprof_streaming_bandwidth.csv`、对应 `.log` 和 input `.txt`，均位于本实验 profile 目录。

## 结论与停止条件

- 当前 N=1 目标确实全部使用 MT32，而不是旧 MT64/MT128 结论；P1 的“先对当前 solution 采 PMC”已完成。
- 当前证据排除了 launch/sync、scratch spill 和 LDS bank conflict 作为优先 native GEMM 假设。低 L2 hit 与 LDS wait 仍值得关注，但不是本轮 native kernel 的充分准入依据。
- **不进入 gfx936 native BF16 GEMM 实现。** 已补齐 exact ISA/resource、同口径 transaction bandwidth 和动态 occupancy；实测带宽余量只有约 9.9%，低于 15% 门槛。直接实现不具备足够的端到端收益空间。
- 不重复 direct rocBLAS wrapper（EXP-066）、LLMM1/wvSplitK、简单 Triton `tl.dot`、TunableOp CSV 扩展或 direct `F.linear` routing。
- attention 第二主线保持条件重开：EXP-065 已拒绝把现有 3D segmented softmax 直接用于长 prefill。若继续，必须是独立的 query-head-major paged clone，且先在随机非连续 block table、`q_len={4096,3489}`、`context={0,4096,8192,12288,16384}` 下通过 correctness 和 10%/8%/-2% 准入门槛；本轮未实现或运行该候选。

下一步仅可选其一：

1. 先建立可靠的 same-kernel roofline：确认 TCC transaction 字节语义，或用能报告 GPU HBM read/write throughput 的工具；同时从可定位的 rocBLAS code object 提取 `gfx936` resource/ISA。
2. 在独立 worktree 只实现新的 query-head-major paged prefill standalone clone，先做不连续页的 A/B，不改全局 backend。

## 经验复盘

- 有效做法：先在当前 TunableOp 环境重做 exact-kernel trace，再以 exact name 过滤 PMC，避免把旧 MT64 PMC 外推到当前 MT32。
- 无效做法：把 `rocm-bandwidth-test` self-copy 或 `TCC_MISS` request count直接解释为 GEMM HBM GB/s；两者都缺少与本 kernel 相同的流量口径。
- 本经验保留在 EXP-067 和索引，不更新长期 guide 或 personal skill；尚未完成真实优化闭环。
