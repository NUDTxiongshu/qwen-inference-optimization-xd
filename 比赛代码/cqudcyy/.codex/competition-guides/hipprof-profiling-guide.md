# hipprof 性能分析手册

本文指导 agent 使用 hipprof 定位 vLLM 在 DCU 上的性能瓶颈。hipprof 用于找到优化方向，不替代竞赛吞吐、SLA 或精度测试结果。

## 何时读

读本文的情况：

- 需要采集 hipprof trace、PMC、HIPOPS timeline 或 kernel 邻近 pattern。
- 需要把 kernel 热点映射到输入长度档、模型子图、compile artifact 或 rocBLAS shape。
- 服务级 benchmark 已显示问题，但还不知道瓶颈在 GEMM、attention、FLA/GDN、Python 开销还是环境状态。

不必先读本文的情况：

- 只是确认规则红线、实验准入或方向是否已被拒绝；先读 [`rules-and-scoring.md`](rules-and-scoring.md) 和 [`experiments/INDEX.md`](experiments/INDEX.md)。
- 只是源码改动后的构建、安装、启动或普通 benchmark；先读 [`build-and-test-runbook.md`](build-and-test-runbook.md)。
- 已经有候选方案需要判断能否保留；先按 [`validation-checklist.md`](validation-checklist.md) 做服务级 A/B。

## 使用原则

- 先用小样本 trace 找热点，再对热点 kernel 跑 PMC，最后回到竞赛测试脚本验证收益。
- 优先 profile 单档、小样本和 decode 稳态区间，不要一开始 profile 全量测试。
- Trace 和 PMC 分开跑，避免一次采集过多信息导致性能扰动和结果难以解释。
- hipprof 会影响运行时性能，采集结果只用于诊断，不作为最终性能对比依据。
- PyTorch Profiler 只作为可选辅助归因工具，用于把框架层 op、Python 开销或
  vLLM 模块路径映射回 hipprof 看到的底层热点；不要替代 hipprof、PMC 或竞赛
  throughput/accuracy 验证。
- 实际可用参数以当前容器内 `hipprof -h` 为准。
- 官方建议在 `root` 下执行 hipprof，并将输出写到主 home 目录，避免卡住或输出异常。
- 输出目录优先选择 `/public/home/{用户名}` 下的明确子目录，不要放到临时易丢失目录。

## Trace 热点定位

Trace 用于观察 HIP API、memcpy、kernel launch、kernel timeline 和 stream 空洞。

基础命令只适合短命令或小程序，不适合直接用于 Qwen3.5-27B vLLM 服务启动：

```bash
hipprof --hip-trace <app command line>
```

对 vLLM 服务，默认使用 trace 关闭的 session 方式启动服务，等 ready 和 warm curl 后再打开短 trace 窗口：

```bash
cd /public/home/{用户名}/testdata
hipprof --hip-trace --trace-off --follow-fork --session <session_name> \
  -o /public/home/{用户名}/profiles/<experiment>/<trace_name> \
  ./start_vllm.sh 2>&1 | tee /public/home/{用户名}/profiles/<experiment>/service_hipprof_traceoff.log
```

另开终端控制 trace 窗口：

```bash
hipprof --session-client <session_name> --start
# run exactly one small profiling workload, for example ./run_throughput.sh 4-8K 1
hipprof --session-client <session_name> --stop
hipprof --session-client <session_name> --flush
```

执行流程：

1. 使用 `hipprof --hip-trace --trace-off --follow-fork --session <name>` 包住 `testdata/start_vllm.sh` 启动服务，但不要在模型加载、torch.compile、warmup 或 CUDA graph capture 阶段开启 trace。vLLM 的 EngineCore 子进程负责主要 GPU 工作，本地 EXP-001 采集证明 `--follow-fork` 应作为默认参数保留。
2. 等 `Application startup complete` 后，完成一次 `max_tokens=1` curl，再重复一次相同 curl 作为 warm curl，确认服务已经过首请求编译/预热。
3. 通过 `hipprof --session-client <name> --start` 打开 trace，只覆盖一个最小 profiling workload，例如 `./run_throughput.sh 4-8K 1` 或 `./run_throughput.sh 16-32K 1`。不要并发 benchmark。
4. workload 完成后立即执行 `--stop` 和 `--flush`。不要对 vLLM/hipprof 所在终端直接 `Ctrl-C`，也不要在停止服务前先发 `hipprof --session-client <name> --exit`；这可能让 SQLite trace DB 保持 locked/journal 状态，最终回滚成只有 `CONFIG`、`STR_TABLE` 的空 DB。
5. `--flush` 返回后，用目标服务进程自己的优雅退出路径停止服务，让 hipprof 父进程自然收尾并打印 `HIP_PROF:finish`。本地验证可对 vLLM APIServer PID 发 `SIGTERM`，不要杀 hipprof PID 或整个 shell/进程组。看到 `HIP_PROF:finish`、`*.hipkernel.csv`、`*.hiptrace.csv` 或有效 `HIP_*`/`HIPOPS_*` SQLite 表后，再进行后处理。
6. 如果 `--flush` 后立即检查 DB，可能看到 `.db-journal` 和 `database is locked`。这是 hipprof 仍持有 trace 事务，不是可用输出。不要在此时后处理或中断 hipprof；先停止服务并等待 hipprof 完成导出。
7. 当前 DTK 26.04 环境中的 `hipprof --session-client` 只能控制已经由 `hipprof --session <name>` 启动的目标进程；没有发现可 attach 到普通 ready vLLM PID 的命令行入口。`hipprof_ctrl -h` / `--help` 也不暴露 attach 用法。
8. 本地 EXP-001 测得 `trace-off --session` 包启动可接受但仍有扰动：同日普通启动从首条服务日志到 ready 约 321 秒，trace-off 包启动约 393 秒；模型加载约从 198 秒增至 257 秒。后续采集默认接受该成本，以换取 ready 后可控短 trace 窗口。
9. `rocprof --trace-period` 和 `rocprofv2 -tp` 能延迟采集窗口，但仍要求 profiler 从目标命令启动时开始包住进程；除非 hipprof session 不可用，否则不要优先用它们替代上述方式。

启动观察节奏要低频：

- 启动后先等待约 2 分钟再看第一次日志和 `hy-smi`。
- 看到 `Runai Model Streamer` 进度后，每 2 分钟左右检查一次即可；不要为了刷新进度频繁读取终端或日志。
- 看到模型加载 100% 或 `Model loading took ...` 后，等待 2 到 3 分钟再检查 `torch.compile` / warmup / graph capture。
- 看到 `Capturing CUDA graphs` 后，等待 60 到 90 秒再检查 ready 状态。
- 看到 `Application startup complete` 后再执行 curl 和 session trace 控制。

服务型程序如果长时间不退出，且担心数据不落盘，可以临时使用：

```bash
hipprof --hip-trace --buffer-size 1 <app command line>
```

`--buffer-size 1` 只适合调试实时落盘问题，会牺牲性能准确性，不要用于正式对比。

如果当前 hipprof 版本不能对已 ready 的 vLLM 服务做低扰动短窗口采集，优先记录该限制并评估其他 ROCm 采集方式。不要为了 profile 方便修改服务接口、采样参数、模型语义、benchmark 参数或 scheduler 语义。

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

## PyTorch Profiler 辅助归因

PyTorch Profiler 用于回答“哪个 PyTorch op、Python 调用或 vLLM 模块路径触发了
当前热点”，不用于替代 hipprof 判断 DCU kernel 热点。默认不要每轮实验都跑；只有
在下列场景中作为可选分支使用：

- hipprof 只显示 `Cijk_*`、Triton、FLA 或其他底层 kernel 名称，无法确认对应
  哪段 vLLM/PyTorch 代码。
- TTFT 异常，需要区分 tokenizer、Python 调度、lazy init、`torch.compile`、
  graph capture、prefill kernel 或首请求路径开销。
- `kernel.csv` 显示 compute stream 有空洞，怀疑 CPU/Python 元数据准备、同步或
  logits 后处理影响请求路径。
- 做源码审计前，需要确认某个 `aten::linear`、`aten::matmul`、attention op 或
  模块调用是否真实出现在 profiling 窗口内。

使用前先确认当前环境可用：

```bash
python - <<'PY'
import torch
print("torch", torch.__version__)
print("hip", getattr(torch.version, "hip", None))
print("cuda_available", torch.cuda.is_available())
print("has_torch_profiler", hasattr(torch, "profiler"))
PY
```

vLLM 服务端必须通过 `--profiler-config` 启用 profiler，客户端或手动请求再控制
采集窗口。示例：

```bash
cd /public/home/{用户名}/testdata
mkdir -p /public/home/{用户名}/profiles/<experiment>/torch_profile

# 临时在本地实验启动命令中加入 profiler 配置；不要写入正式评测默认配置。
vllm serve ... \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"/public/home/{用户名}/profiles/<experiment>/torch_profile","torch_profiler_with_stack":false,"torch_profiler_record_shapes":false,"torch_profiler_with_memory":false}'
```

服务 ready 且完成两次 `max_tokens=1` warm curl 后，手动控制短窗口：

```bash
curl -X POST http://127.0.0.1:8001/start_profile
# run one tiny workload, for example ./run_throughput.sh 4-8K 1
curl -X POST http://127.0.0.1:8001/stop_profile
```

如果使用 `vllm bench serve`，client 侧的 `--profile` 只是自动调用
`/start_profile` 和 `/stop_profile`；server 侧仍必须已经设置
`--profiler-config`。官方测试脚本不应因为 profile 方便而修改请求格式、采样参数、
benchmark 参数或结果统计逻辑。

输出通常为 `*.pt.trace.json.gz` 和 `profiler_out_<rank>.txt`，可用 Perfetto
查看 trace。当前本地 PyTorch ROCm 后端仍使用 `ProfilerActivity.CUDA` 命名，
这是 PyTorch 接口名称，不表示运行在 NVIDIA CUDA 环境。

控制开销：

- 只采几个请求，不要 profile 全量 throughput 或 accuracy。
- 默认关闭 `record_shapes`、`with_memory`、`with_stack`、`with_flops`；只有需要
  shape、内存或调用栈归因时再单独打开。
- 使用 `wait_iterations`、`warmup_iterations`、`active_iterations` 或
  `max_iterations` 限制窗口时，注意前端 profiler 可能仍覆盖更大范围；必要时设置
  `ignore_frontend=true` 降低额外开销。
- PyTorch Profiler 结果只用于源码归因和假设生成。保留或拒绝优化仍必须回到无
  profiler 环境下的 `run_throughput.sh`、`run_accuracy.sh` 和必要的 hipprof/PMC
  证据。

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

当前 DTK 26.04 本地验证显示，`hipprof --pmc-off --session <name>` 加
`hipprof --session-client <name> --start/--stop/--flush` 对 PMC 不可靠：
standalone matmul 和 vLLM 服务中命令都返回 0，但不会生成 PMC CSV、DB 或
`pmc_results_*`。`--pmc-off` 动态窗口不要作为默认 PMC 流程。

当前可用的 vLLM PMC fallback 是静态 PMC 加精确 kernel 过滤：

```bash
cd /public/home/{用户名}/testdata
hipprof --pmc --follow-fork --kernel-name '<exact_kernel_name_from_hipkernel_csv>' \
  --pmc-type 3 \
  -o /public/home/{用户名}/profiles/<experiment>/<pmc_name> \
  ./start_vllm.sh
```

流程仍然是等待服务 ready、执行两次相同 `max_tokens=1` warm curl、只跑一个
最小 workload，例如 `./run_throughput.sh 4-8K 1`，然后对目标 APIServer PID
发 `SIGTERM` 并等待 `HIP_PROF:finish` 和 `<pmc_name>.csv`。该方式会从服务
启动开始 profile，因此必须使用 `--kernel-name` 限定到已由 trace 确认的热点
kernel，并在实验记录中说明可能包含启动、warmup 或 CUDA graph capture 阶段的
同名 kernel。不要去掉 kernel 过滤跑全服务静态 PMC。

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
- profile 前先确认普通服务启动路径健康：`vllm` CLI 可用、`import vllm._C` 成功、服务通过两次 `max_tokens=1` curl。首个 curl 很慢而第二个 curl 快，通常说明首请求路径仍在 warmup，trace 窗口应放在第二次之后。
- 普通服务日志中的 attention backend 是重要事实，应和 profile 一起记录。例如如果日志显示 `Using TRITON_ATTN attention backend`，不要把后续瓶颈先验归因到 AITER attention path。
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
- 是否使用 PyTorch Profiler 辅助归因：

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
