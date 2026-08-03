# DCU/DTK 优化补充手册

本文补充 DCU 硬件参数、DTK 26.04 文档、性能问题排查资料和当前环境暴露的信息，用于指导后续 agent 在 vLLM 竞赛中选择更贴近 DCU 特性的优化方向。本文不替代 [`rules-and-scoring.md`](rules-and-scoring.md)、[`optimization-playbook.md`](optimization-playbook.md)、[`hipprof-profiling-guide.md`](hipprof-profiling-guide.md) 或 [`validation-checklist.md`](validation-checklist.md)。

所有优化仍必须保持官方 Qwen3.5-27B bf16 权重、tokenizer、chat template、OpenAI API、采样语义、benchmark 统计口径和锁定参数不变。

## 何时读

读本文的情况：

- 需要确认 `gfx936`、CU 数、wavefront、LDS、bank、HIP/DTK 版本或理论峰值等环境事实。
- 需要排查 `hy-smi`、驱动、库路径、编译器、ABI、AITER/Triton/ROCm capability 或 DCU 健康状态。
- 需要为 custom kernel 选择 block/wave/LDS/occupancy 的初始设计约束。

不必先读本文的情况：

- 只是判断某条优化路线是否已被拒绝；先读 [`experiments/INDEX.md`](experiments/INDEX.md)。
- 只是跑普通构建、服务启动或 benchmark；先读 [`build-and-test-runbook.md`](build-and-test-runbook.md)。
- 只是解释 benchmark 结果是否保留；先读 [`validation-checklist.md`](validation-checklist.md)。

## 当前环境与理论峰值

当前单卡环境通过 `rocminfo` 和 `hipconfig --full` 暴露的信息：

| 项目 | 值 |
| --- | --- |
| DCU target | `gfx936` |
| 设备标识 | C-3000 / BW / HCU |
| Compute Unit | 80 |
| SIMDs per CU | 4 |
| Shader Engines | 8 |
| Wavefront size | 64 |
| Workgroup max size | 1024 |
| 显存池 | 约 64GB |
| ISA | `amdgcn-amd-amdhsa--gfx936:sramecc+:xnack-` |
| HIP | 6.2.0 |
| 编译器 | DTK clang 18 |

图片资料给出的理论峰值：

| 精度 | 理论峰值 |
| --- | ---: |
| FP32 | 60 TFLOPS |
| TF32 | 240 TFLOPS |
| FP16 | 480 TFLOPS |
| BF16 | 480 TFLOPS |
| INT8 | 960 TOPS |
| INT4 | 1920 TOPS |

本赛题模型为 bf16。理论峰值说明 BF16/FP16 路径远高于 FP32 标量路径；优化 Linear、attention 局部矩阵乘或 fused kernel 时，应确认热点没有退化到低效 FP32 fallback、非向量化路径或过多标量辅助 kernel。理论峰值不是实测 baseline，不能写入评分或性能判断逻辑。

## Kernel 编写要点

### 线程与 Occupancy

- DCU wavefront 为 64，线程块大小优先从 128 或 256 开始尝试，并保持为 64 的倍数。
- block 数量应明显多于 80 个 CU，避免设备并行度不足。
- 不要只追求大 block。单线程 VGPR、SGPR、scratch 或每 block LDS 过高，会降低常驻 wave/block 数量。
- `__syncthreads()` 会让同一 block 内 wavefront 等待。只有 LDS 数据交换或正确性确实需要时才使用。
- 分支条件尽量按 wavefront 对齐，避免同一 wavefront 内大量 lane 分化。

### LDS 与 Bank

DTK 文档中对 LDS 的关键参数：

- 每个 CU 的 LDS/shared memory 为 64KB。
- LDS 有 32 个 bank。
- bank 按 4 字节粒度映射。
- 同一 wavefront 访问同一 bank 内不同地址时会串行化，形成 bank conflict。

对 custom kernel 的含义：

- 使用 LDS staging 前，先静态分析一个 wavefront 内 64 个 lane 的 LDS 地址映射。
- 相邻 lane 应尽量访问相邻 bank，而不是同一 bank 上不同地址。
- 二维 LDS tile 可以通过改变读写顺序、padding 最后一维、拆分连续读等方式降低 bank conflict。
- LDS 双缓冲可以隐藏 `global -> LDS -> register` 延迟，但会增加 LDS 占用，必须用 hipprof PMC 和资源占用验证收益。

### 寄存器、预取和 Wavefront 通信

- 寄存器是最快的线程私有存储，但过多寄存器会降低 occupancy，严重时 spill 到本地内存，本地内存物理上接近全局内存，延迟高。
- 可用寄存器预取和循环展开隐藏访存延迟，但需要观察 `arch_vgpr`、`sgpr`、`scratch` 和 TPOT 是否恶化。
- wavefront 内规约、广播、索引交换优先考虑 `__shfl*`、`__ballot`、`__any`、`__all`。
- `__ballot` 返回 64-bit mask；shuffle 默认 width 是 64。不要照搬 CUDA warp=32 的位掩码、lane 分组或 width 假设。

## vLLM 优先落点

### PagedAttention 与 KV Cache

长上下文 decode 阶段通常容易受 KV Cache 访存影响。优先检查：

- decode attention kernel 是否占比最高。
- `SQ_INSTS_VMEM_RD`、`TA_FLAT_READ_WAVEFRONTS`、`TCC_MISS` 是否偏高。
- block table、slot mapping、cache layout 是否导致 wavefront 内访问不连续。
- KV block 地址是否对齐，是否能让 lane 合并访问。
- 是否存在多余格式转换、host-device 拷贝或同步点。

如果引入 LDS 缓存 KV 片段，必须同时验证 LDS bank conflict、VGPR/LDS 使用和 occupancy。不要通过裁剪上下文、跳过 token 或改变 PagedAttention 语义换取性能。

### Decode Launch 与 Python 开销

单请求在线推理的 decode 每 token 路径会放大小 kernel 和 CPU 调度开销。优先检查：

- `hipLaunchKernel` 是否频繁，是否存在很多短 kernel。
- Compute stream 是否有明显空洞。
- decode 元数据、临时 tensor、block table 或 sampler 输入是否重复构建。
- memcpy 是否和 compute 串行。

可考虑减少 per-token kernel 数、复用 buffer、减少同步或合并可证明冗余的小 kernel。不要改变 batch scheduler 队列语义、锁定参数或评测可见行为。

### HIP Graph、Stream 与异步拷贝

DTK 26.04 Release Note 提到优化了 hipGraph 内部实现。对 vLLM decode 每 token 多 kernel 的场景，HIP Graph 可能降低 host launch overhead，但只能作为 profiling 后的专项实验：

- 只有当 decode kernel 序列、stream、输入输出指针更新方式相对稳定时，才评估 graph capture/replay。
- 如果每步 shape、kernel 参数、block table 或 pointer patch 成本很高，HIP Graph 可能无法带来收益。
- 不要为了使用 Graph 改变调度语义、batch scheduler 行为、请求可见顺序或评测参数。
- Graph 优化要单独记录 cold start、首请求 TTFT 和 steady-state TPOT，避免把 capture/instantiate 成本转移到评测首请求。

Stream 和拷贝路径排查要点：

- 避免在 decode 热路径频繁创建或销毁 stream/event/handle。
- 对必须发生的 host-device 数据传输，优先检查是否可以使用异步 copy、复用 pinned host buffer 或减少传输字段。
- 任何 `hipDeviceSynchronize`、阻塞 `hipMemcpy`、隐式 tensor materialize 都可能在 timeline 上形成 compute stream 空洞。
- 异步化只在不改变数据依赖和输出语义时使用；必须用 trace 确认 memcpy 与 compute 是否真正重叠。

### Linear/GEMM 与 hipBLASLt

DTK 26.04 hipBLASLt 文档中与推理相关的要点：

- `hipblasLtMatmulAlgoGetHeuristic()` 会在 CPU 侧做启发式搜索，单次通常为数十微秒，高频小 batch 推理中可能累积成明显开销。
- 对相同 shape/config，可在运行期缓存 `hipblasLtMatmulAlgo_t` 并复用，避免每次 matmul 重新查询 heuristic。
- `hipblasLtMatmulAlgo_t` 可序列化，但竞赛中不要生成可复用持久化调优产物；运行期内存缓存更符合合规边界。
- `HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES` 可放开更优 kernel 搜索。文档示例为 768MB，但 vLLM 长上下文 KV Cache 显存压力大，必须以峰值显存和完成率实测为准。
- rocBLAS/hipBLASLt handle、descriptor、preference 和 workspace 应尽量在初始化或可控缓存中复用，不要在 token 热路径反复 create/destroy。
- rocBLAS handle 内部包含当前 HIP stream 和内部缓存指针；如果切换 stream，必须确认与 vLLM 执行流和同步点一致。
- 对 bf16 Linear，应确认实际库路径支持 `bf16` 输入和合适 compute type，避免走低效 fallback 或额外 cast kernel。

调试 hipBLASLt/rocBLAS 路径时可临时使用：

| 环境变量 | 作用 |
| --- | --- |
| `HIPBLASLT_LOG_LEVEL=3` | 输出矩阵入参信息 |
| `HIPBLASLT_LOG_LEVEL=5` | 输出 API trace |
| `HIPBLASLT_LOG_MASK=32` | 输出可复现 bench 指令 |
| `TENSILE_DB=0x8000` | 打印实际 kernel 名称 |
| `TENSILE_DB=0x8040` | 打印 kernel 名称和更多 kernel 入参 |

这些变量用于诊断时必须记录，正式性能对比前应确认是否保留以及是否影响日志、TTFT 或吞吐。

## 硬件健康与基线确认

性能异常时先排硬件，再排软件。硬件异常会让任何代码优化结论失真。

### hy-smi 检查

基础检查：

```bash
hy-smi
hy-smi -g
```

关注：

- `Temp`：DCU core 温度。高于 95 度时优先怀疑散热、降频或机房环境。
- `AvgPwr`、`PwrCap`：功耗和功耗限制。
- `Perf`：性能调度等级，默认通常为 `auto`。
- `VRAM%`：显存占用比例。
- `HCU%` / `DCU%`：计算核心占用比例。
- 频率是否稳定，是否出现异常降频。

必要时可按资料使用：

```bash
hy-smi --setsclk 10
```

频率设置属于环境排查动作，不应在未记录原因和结果的情况下作为默认提交依赖。

### 带宽与拓扑

使用 `rocm-bandwidth-test` 检查带宽。若带宽明显异常，资料建议考虑 BIOS 中 IOMMU 和 ACS 设置。

单卡竞赛仍可能受 CPU NUMA 到 DCU 的 PCIe 路径影响。需要定位 NUMA 时：

```bash
lspci | grep -i kongming
lspci -s <bus-id> -vvv | grep -i numa
```

或使用 Hyqual 的 `GenerateSystemTopology` 输出拓扑。不同数据块大小的 PCIe 带宽可用类似命令补测：

```bash
rocm-bandwidth-test -s <dcu_ids> -d <numa_id> -m 16,32,64,128,512
```

NUMA 绑定只在确认 CPU 侧 tokenizer、HTTP、调度或 memcpy 受 NUMA 影响时评估。不要把多卡 NUMA 调优作为当前单卡初赛的默认优化方向。

### Hyqual 压测项目

Hyqual 用于确认机器健康，不替代竞赛 benchmark。

| 项目 | 用途 |
| --- | --- |
| ThermalCoreQualificationTest | 计算核心压力，记录功耗、温度、频率 |
| ThermalMemQualificationTest | 显存压力，记录功耗、温度、频率 |
| ThermalCoreandMemQualificationTest | 计算和显存联合压力 |
| PCIeBandwidthTest | DCU 与 CPU NUMA/其他 DCU 的 PCIe 带宽 |
| XHMIBandwidthTest | 多卡互联带宽；无互联扣板时可能提示不支持 |
| GraphicMemBandwidthTest | 显存读、写、读写带宽 |
| PeakPerformanceTest | FP32、TF32、FP16、BF16、INT8 等峰值算力 |

Hyqual 结果中 `PASS` 表示当前环境下测试符合标准，`FAIL` 表示未达到标准。xlsx 采样条数通常约为设定秒数的 65%-75%，不要把采样条数误解为完整秒级记录。

PeakPerformance 日志中的常见项目：

| 日志项 | 含义 |
| --- | --- |
| `sgemm[NT]` | FP32 |
| `hgemm[NT]` | FP16 |
| `tf32gemm[NT]` | TF32 |
| `bf16gemm[NT]` | BF16 |
| `i8gemm[NT]` | INT8 |
| `ui8gemm[NT]` | UINT8 |

## Profiling 与反汇编核验

先用 [`hipprof-profiling-guide.md`](hipprof-profiling-guide.md) 找热点，再用硬件计数器或反汇编验证优化假设。

hipprof 指标含义、瓶颈映射和记录模板统一维护在 [`hipprof-profiling-guide.md`](hipprof-profiling-guide.md)。本文只补充 DTK 环境下可用的反汇编核验方法。

### dccobjdump

`dccobjdump` 可查看设备端反汇编、kernel 描述符和资源使用，适合核验 custom kernel 或编译路径变化：

```bash
dccobjdump --inputs=<binary> --show-target-triple
dccobjdump --inputs=<binary> --show-symbols
dccobjdump --inputs=<binary> --function=<kernel_name> --show-sass
dccobjdump --inputs=<binary> --function=<kernel_name> --show-resource-usage
dccobjdump --inputs=<binary> --function=<kernel_name> --show-kernel-descriptor
```

重点确认：

- 是否生成目标 `gfx936` code object。
- 是否仍使用当前 DTK 支持的 Code Object V3/V4/V5；DTK 26.04 Release Note 中已说明旧 Code Object V2 程序不可用。
- VGPR、SGPR、scratch、LDS 是否按预期变化。
- 是否出现意外 spill 或本地内存访问。
- 指令路径是否符合 BF16/MMAC 或预期库 kernel。

## 软件环境补充

驱动与 DTK 版本异常会影响性能和可复现性：

```bash
rpm -qa | grep rock
ls -l /opt/dtk
hipconfig --full
```

多卡资料中的环境变量仅作为诊断补充。当前初赛以单卡为主，不要默认引入多卡通信调优：

```bash
export HSA_FORCE_FINE_GRAIN_PCIE=1
export ALLREDUCE_STREAM_WITH_COMPUTE=1
numactl --cpunodebind=0,1 --membind=0,1 <command>
```

如果实际评测脚本或官方启动脚本没有使用这些变量，不要把它们作为隐式依赖。确实使用时必须在实验记录和提交说明中写清楚。

vLLM 相关补充：

- 若开启 prefix caching，需要检查 Triton 版本；但本竞赛不得通过改变缓存语义、预缓存样本或复用盲测结果规避真实推理成本。
- 海光 CPU 环境可不添加 `--enforce-eager`。是否启用仍应以官方启动脚本、TTFT P99、TPOT P99 和吞吐实测为准。

## 精度与编译风险

性能优化不能只看吞吐。DTK/BLAS 文档中有几类需要在竞赛中特别记录的精度和编译风险：

- DTK 26.04 Release Note 提到 float 连续乘加可能被默认优化为 FMA，某些高精度 kernel 可能受影响。若 custom kernel 对 FP32 累加顺序或精度敏感，可评估 `#pragma STDC FP_CONTRACT OFF`，但必须同时记录性能影响。
- rocBLAS splitK 在某些极端 size 的 FP32 GEMM 中可能有精度下降风险，可通过 `ROCBLAS_ATOMICS_MODE=0` 规避，但可能降低性能。本赛题默认不应套用该变量，除非 profiling 和精度测试证明相关。
- TF32、FP8、INT8、INT4 路径虽然理论峰值高，但本赛题官方模型为 bf16。除非是推理过程中的非持久化、算子级优化且精度验证通过，否则不要把这些路径作为默认优化方向。
- 自定义 kernel 或 inline asm 必须确认编译目标为 `gfx936`，并在统一容器中离线可编译。不要依赖评测期间下载新的编译器、库或调优数据库。
- 汇编级优化应记录指令、tile、输入输出 layout、Code Object 版本和回滚方式，方便人工参赛者复核。

## 合规边界

通用锁定项、禁令和低精度边界统一维护在 [`rules-and-scoring.md`](rules-and-scoring.md)。DCU/DTK 相关优化只能作为语义保持的工程优化，例如 decode 执行路径、KV Cache/PagedAttention 访存、DCU kernel、非持久化算子级低精度计算、Python 开销、内存复用和同步减少。

## Agent 使用建议

1. 改动前先读规则和优化路线，确认合规边界。
2. 若性能异常，先用 `hy-smi`、频率、带宽和基础服务日志排除硬件/环境问题。
3. 用 hipprof 小样本定位 decode 稳态热点。
4. 根据热点选择 KV/PagedAttention、launch、GEMM/Linear、LDS/bank 或 CPU 调度方向。
5. 如果尝试 HIP Graph、异步 copy 或库对象缓存，单独记录首请求 TTFT 与 steady-state TPOT。
6. 对 custom kernel 或库路径变化，用 PMC 和 `dccobjdump` 核验资源、指令、Code Object 和目标架构。
7. 对任何低精度、FMA、splitK 或原子模式相关改动，先跑精度小样本再扩大测试。
8. 重新 build/install 后回到竞赛脚本验证吞吐、TTFT P99、TPOT P99、完成率、显存和精度。
9. 记录所有环境变量、服务命令、profile 证据和结果对比。
