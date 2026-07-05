# hipprof 性能分析手册

本文指导 agent 使用 hipprof 定位 vLLM 在 DCU 上的性能瓶颈。hipprof 用于找到优化方向，不替代竞赛吞吐、SLA 或精度测试结果。

## 使用原则

- 先用小样本 trace 找热点，再对热点 kernel 跑 PMC，最后回到竞赛测试脚本验证收益。
- 优先 profile 单档、小样本和 decode 稳态区间，不要一开始 profile 全量测试。
- Trace 和 PMC 分开跑，避免一次采集过多信息导致性能扰动和结果难以解释。
- hipprof 会影响运行时性能，采集结果只用于诊断，不作为最终性能对比依据。
- 实际可用参数以当前容器内 `hipprof -h` 为准。
- 官方建议在 `root` 下执行 hipprof，并将输出写到主 home 目录，避免卡住或输出异常。
- 输出目录优先选择 `/public/home/{用户名}` 下的明确子目录，不要放到临时易丢失目录。

## Trace 热点定位

Trace 用于观察 HIP API、memcpy、kernel launch、kernel timeline 和 stream 空洞。

基础命令：

```bash
hipprof --hip-trace <app command line>
```

对 vLLM 服务，优先选择小样本流程：

1. 用 hipprof 包住 `testdata/start_vllm.sh` 或脚本内部实际的 vLLM serve 命令。
2. 另开终端运行小样本吞吐测试，例如 `./run_throughput.sh all 1`，或单档 1 到 3 条。
3. 测试结束后正常停止服务，让 hipprof flush 输出文件。

服务型程序如果长时间不退出，且担心数据不落盘，可以临时使用：

```bash
hipprof --hip-trace --buffer-size 1 <app command line>
```

`--buffer-size 1` 只适合调试实时落盘问题，会牺牲性能准确性，不要用于正式对比。

Trace 输出通常包括：

- `result_<pid>.hiptrace.csv`：HIP API 统计。
- `result_<pid>.kernel.csv`：kernel 统计。
- `result_<pid>.json`：timeline，可用 `chrome://tracing` 打开。
- `hip-prof-<pid>.db`：数据库，可用于后处理，不必重新运行应用。

分析重点：

- `kernel.csv` 中 `TotalDurationNs`、`AverageNs`、`Percentage` 最高的 kernel。
- `hiptrace.csv` 中 `hipLaunchKernel` 是否调用频繁。
- memcpy 是否出现在 decode 热路径，并与 compute 串行。
- Compute stream 上是否有明显空洞，提示 CPU 调度、同步或数据准备拖慢。
- decode 稳态区间的 per-token kernel 模式，而不是只看启动和首请求。

## Trace 后处理

把 memcpy 合并进 stream 视图，便于判断拷贝是否阻塞 kernel：

```bash
hipprof --db hip-prof-<pid>.db --group-stream
```

只导出局部 HIP API 范围，减少长测试 timeline 的查看成本：

```bash
hipprof --db hip-prof-<pid>.db --index-range <start:end>
```

这些后处理基于已有 `.db` 文件，不需要重新运行 vLLM 服务。

## PMC 深入分析

PMC 用于分析热点 kernel 的硬件计数器。只在 trace 已确认热点 kernel 后使用。

基础命令：

```bash
hipprof --pmc <app command line>
```

如果环境支持 kernel 过滤，优先只采集目标 kernel：

```bash
hipprof --pmc --kernel-name <kernel_name> <app command line>
```

CSV 或读写方向指标可按环境支持情况使用：

```bash
hipprof --pmc --pmc-type 3 <app command line>
hipprof --pmc-read <app command line>
hipprof --pmc-write <app command line>
```

PMC 输出通常为 `pmc_results_<pid>.txt` 或对应 CSV。不要对整段长服务盲跑 PMC；先用 trace 缩小目标，再对热点 kernel 做短样本采集。

## 关键指标

### 资源占用

- `grd` / `grid size`：grid 总线程数。
- `wgr` / `work group size`：work group 或 block size。
- `lds` / `shared memory size`：kernel 使用的 LDS 字节数。
- `scr` / `scratch size`：每线程 scratch 字节数，过高通常提示寄存器压力或 spill。
- `arch_vgpr` / `vgpr count`：每线程 VGPR 数量。
- `accum_vgpr`：AccVGPR，常与 MFMA/tensor core 路径相关。
- `sgpr`：每个 wavefront 使用的 SGPR 数量。
- `wave_size`：wavefront 大小。

### 时间

- `DispatchNs`：Host 发起 kernel 请求的时刻。
- `BeginNs`：kernel 开始执行的时刻。
- `EndNs`：kernel 执行结束的时刻。
- `CompleteNs`：Host 端收到结束信号的时刻。
- `kernel time`：通常按 `EndNs - BeginNs` 理解。

### 计算

- `GRBM_COUNT`：GPU 总时钟周期。
- `GRBM_GUI_ACTIVE`：GPU 活跃时钟周期。
- `SQ_ACTIVE_INST_VALU`：调度器处理 VALU 指令的周期。
- `SQ_INSTS_VALU`：VALU 指令数量，包括 MFMA。
- `processed ALU instructions`：计算单元负载率参考。
- `performance`：GFLOPS 参考值。该指标可能依赖粗略计算假设，不要单独作为结论。

### 内存与 Cache

- `SQ_INSTS_VMEM_RD`：VMEM 读指令数。
- `SQ_INSTS_VMEM_WR`：VMEM 写指令数。
- `TA_FLAT_READ_WAVEFRONTS`：到达 TA/L1 的 flat read 请求。
- `TA_TA_BUSY`：TA 单元繁忙周期。
- `TCP_TCP_TA_DATA_STALL_CYCLES`：L1 cache 导致 TA 数据接口停顿周期。
- `TCC_HIT`：L2 cache 命中请求数。
- `TCC_MISS`：L2 cache 未命中请求数。
- `TCC_EA_WRREQ_STALL` / `TCC_EA1_WRREQ_STALL`：L2 写请求停顿周期。

### LDS

- `SQ_INSTS_LDS`：LDS 指令数。
- `SQ_INSTS_FLAT_LDS_ONLY`：仅访问 LDS 的 FLAT 指令数。
- `SQ_LDS_BANK_CONFLICT`：LDS bank conflict 停顿周期。
- `SQ_WAIT_INST_LDS`：等待 LDS 指令发出的 quad-cycles。

## 瓶颈判断与优化映射

| 现象 | 可能瓶颈 | 优先优化方向 |
| --- | --- | --- |
| decode attention kernel 占比最高，`SQ_INSTS_VMEM_RD` 高、`TCC_MISS` 高 | HBM/L2 访存瓶颈 | 优化 KV Cache layout、PagedAttention 访问连续性、block table、cache locality |
| `SQ_LDS_BANK_CONFLICT` 或 `SQ_WAIT_INST_LDS` 高 | LDS bank conflict 或 LDS 等待 | 调整共享内存布局、bank 对齐、tile 形状 |
| `arch_vgpr`、`sgpr` 或 `scratch` 高 | 寄存器压力、spill、occupancy 下降 | 减少临时变量、调整 unroll/tile、拆分或重写 kernel 热点 |
| `hipLaunchKernel` 调用次数多，很多短 kernel | launch overhead 明显 | 融合小 kernel、减少 per-token launch 次数 |
| memcpy 占比高，并与 compute 串行 | 不必要拷贝或同步 | 减少 host-device 拷贝、复用 buffer、排查同步点 |
| Compute stream 有明显空洞，`GRBM_GUI_ACTIVE` 低 | CPU 调度、Python 开销或同步等待 | 减少 Python 热路径开销、减少同步、优化元数据准备 |
| TTFT 异常但 decode 稳态正常 | prefill、tokenizer 或首请求路径瓶颈 | 单独 profile 首请求，排查 lazy 初始化和 prefill kernel |

## vLLM 竞赛建议

- 优先 profile `4-8K 1` 和 `16-32K 1`，分别观察短档和长上下文的瓶颈差异。
- 对吞吐优化，重点看 decode 稳态区间；对 TTFT 回归，单独看首请求和 prefill。
- PMC 采集前先从 `kernel.csv` 选出热点 kernel 名称，不要盲目采整段服务。
- 采集 hipprof 后必须回到 `run_throughput.sh` 和 `run_accuracy.sh` 做回归验证。
- 不要为了便于 profile 修改服务接口、采样参数、模型语义或 benchmark 统计逻辑。

## Agent 记录模板

```markdown
## hipprof 记录

- 日期：
- 源码版本或改动摘要：
- 服务启动命令：
- 测试命令：
- profile 命令：
- 样本档位与数量：
- 输出文件：

热点：

| Kernel 或 API | 指标 | 观察 |
| --- | --- | --- |
|  | TotalDurationNs / AverageNs / Percentage |  |
|  | VMEM / L2 / LDS / VGPR / scratch |  |

瓶颈判断：

下一步优化假设：

回归验证命令：

结论：
```
