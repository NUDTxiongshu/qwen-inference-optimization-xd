# 实验：EXP-013 current-candidate-hipprof

- 日期：2026-07-08
- 分支或提交：`main` / `99d6583`
- 风险等级：profiling-only
- 改动摘要：无源码改动；使用 hipprof 对当前 TunableOp 候选方案采集 `16-32K 1` trace，确认当前长上下文单样本窗口的热点迁移。
- 关键代码路径：无直接改动；运行时使用 `/public/home/xdzs2026_c250/testdata/start_vllm.sh` 和 `tools/vllm-rocm/tunableop_results0.csv`。
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。
- 是否使用 custom kernel：沿用已构建 wheel 中现有 vLLM/ROCm 扩展；本实验不新增 kernel。
- 是否使用自定义环境变量：沿用当前候选 TunableOp 环境：
  - `PYTORCH_TUNABLEOP_ENABLED=1`
  - `PYTORCH_TUNABLEOP_TUNING=0`
  - `PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv`
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-005 到 EXP-012 已用 PyTorch TunableOp 降低 decode GEMM TPOT。当前需要重新 profile 当前候选，确认优化后主要瓶颈仍是 GEMM，还是已迁移到 attention、FLA/chunk、同步或其他路径。

本实验只采集和分析证据，不声明吞吐收益。

## 命令与日志

- 日志目录：`/public/home/xdzs2026_c250/profiles/EXP-013`
- 服务启动命令：

```bash
cd /public/home/xdzs2026_c250/testdata
hipprof --hip-trace --trace-off --follow-fork --session exp013_current \
  -o /public/home/xdzs2026_c250/profiles/EXP-013/current_candidate_trace \
  ./start_vllm.sh \
  > /public/home/xdzs2026_c250/profiles/EXP-013/service-hipprof-traceoff.log 2>&1 &
```

- warm curl：ready 后执行两次 `max_tokens=1` OpenAI-compatible `/v1/chat/completions` 请求。
- trace window：

```bash
cd /public/home/xdzs2026_c250/testdata
hipprof --session-client exp013_current --start
./run_throughput.sh 16-32K 1 \
  > /public/home/xdzs2026_c250/profiles/EXP-013/throughput-16-32K-1-traced.log 2>&1
hipprof --session-client exp013_current --stop
hipprof --session-client exp013_current --flush
```

- 停止服务：先向 APIServer PID `48796` 发送 SIGTERM，等待 EngineCore 退出和 hipprof 打印 `HIP_PROF:finish`。
- 资源清理：停止后 `hy-smi` 显示 VRAM 0%。

## 服务事实

- attention backend：`TRITON_ATTN`。
- 模型加载：51.2 GiB，52.050680 秒。
- 可用 KV cache memory：6.77 GiB。
- graph capture：8 秒，0.33 GiB。
- engine init：58.81 秒。
- `Application startup complete`：服务正常 ready。
- hipprof 输出：
  - `current_candidate_trace.db`
  - `current_candidate_trace.hipkernel.csv`
  - `current_candidate_trace.hiptrace.csv`
  - `current_candidate_trace.pftrace`

## 性能结果

该结果来自 hipprof trace 窗口内的 `16-32K 1` 小样本，只用于定位，不作为候选收益结论。

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k |  |  |  |  |  | 本实验未运行 |
| 8k-16k |  |  |  |  |  | 本实验未运行 |
| 16k-32K | 0.86 | 24529.73 ms | 49.99 ms | 1/1 | service ready 约 96% VRAM，停止后 0% | hipprof 窗口含 initial test、2 次 warmup 和 main run |

## Kernel 热点

`current_candidate_trace.hipkernel.csv` 去掉 `Total` 行后，GPU kernel 时间合计约 80.57 秒。

| 类别或 kernel | Calls | Total | Avg | 占比 | 判断 |
| --- | ---: | ---: | ---: | ---: | --- |
| `kernel_unified_attention_2d` | 288 | 60933.02 ms | 211.57 ms | 75.627% | 主热点，偏 prefill/长上下文 attention |
| Cijk/GEMM top 1 | 1680 | 5298.50 ms | 3.15 ms | 6.576% | TunableOp 后仍有成本，但不再是本窗口第一热点 |
| `chunk_fwd_kernel_o` | 5670 | 3454.82 ms | 0.61 ms | 4.288% | FLA/chunk 路径有次级成本 |
| Cijk/GEMM top 2 | 2064 | 3100.63 ms | 1.50 ms | 3.848% | 次级 GEMM |
| Cijk/GEMM small shape | 17751 | 2794.20 ms | 0.16 ms | 3.468% | 大量小 GEMM/短 kernel 成本 |
| `kernel_unified_attention_3d` | 1104 | 284.65 ms | 0.26 ms | 0.353% | decode attention 本窗口不是主耗时 |

按粗分类汇总：

| 类别 | Total | 占比 | Calls |
| --- | ---: | ---: | ---: |
| attention | 61217.68 ms | 75.980% | 1392 |
| GEMM/Cijk | 12736.69 ms | 15.808% | 46830 |
| FLA/chunk/conv | 4639.56 ms | 5.758% | 16614 |
| other | 1560.64 ms | 1.937% | 29070 |
| copy/layout/cache | 349.14 ms | 0.433% | 11655 |
| norm | 65.06 ms | 0.081% | 1728 |
| sampling/logits | 1.63 ms | 0.002% | 87 |

## HIP API 热点

`current_candidate_trace.hiptrace.csv` 仍主要显示 host-side wait/API duration：

| API | Calls | Total | Avg | 占比 | 判断 |
| --- | ---: | ---: | ---: | ---: | --- |
| `hipEventSynchronize` | 177 | 72701.11 ms | 410.74 ms | 48.532% | 大量等待 GPU 工作完成，不能直接解释为 CPU 计算热点 |
| `hipMemcpyAsync` | 2793 | 72548.42 ms | 25.98 ms | 48.430% | 需要进一步用 timeline/具体 copy 表验证是否是真拷贝还是异步排队/等待统计口径 |
| `hipDeviceSynchronize` | 99 | 3245.11 ms | 32.78 ms | 2.166% | 次级同步 |
| `hipGraphLaunch` | 264 | 327.85 ms | 1.24 ms | 0.219% | graph launch 开销不是主因 |

## 结论

- 当前 TunableOp 候选的 `16-32K 1` trace 显示主热点已明显转向 `TRITON_ATTN` 的 `kernel_unified_attention_2d`，该窗口中 attention 约 76%，GEMM/Cijk 约 16%。
- `kernel_unified_attention_3d` 仅约 0.35%，不支持把当前长上下文主要瓶颈归因到 decode PagedAttention 3d kernel。
- 该 trace 含 initial test、warmup 和 main run，且 `16-32K 1` 只有 23 个输出 token；因此它更强调 TTFT/prefill 长上下文成本，不能单独替代 `all 10` 或分档多样本吞吐验证。
- 下一步更有证据的方向是只读审计 `TRITON_ATTN` / `kernel_unified_attention_2d` 路由与实现，确认是否存在合规的 backend 选择、kernel 参数、prefill attention 或 graph/capture 改进空间。不要基于本 profile 盲目继续添加 TunableOp GEMM rows。

## 回滚方式

本实验无代码改动；删除本实验记录和 `/public/home/xdzs2026_c250/profiles/EXP-013` profiling 输出即可回滚记录。

## 经验复盘

- 有效做法：沿用 EXP-001 确认过的 close-order：trace `--stop`/`--flush` 后先停止 APIServer，等待 EngineCore 与 hipprof 自然 finalize，最终成功生成 `hipkernel.csv`、`hiptrace.csv`、`pftrace` 和 DB。
- 无效做法：仅看 TPOT 会忽略长上下文单样本中的 prefill/attention 主热点；当前 trace 说明优化 decode GEMM 后，下一步需要重新看完整窗口和分阶段指标。
- 踩坑：`hipkernel.csv` 第一行 `Total` 不是独立 kernel，分类汇总必须排除；否则会把总时间重复计入 `other`。
- 环境事实：当前候选服务使用 `TRITON_ATTN`，不是 AITER attention；TunableOp runtime 设置生效且 tuning 关闭。
- 测试成本：一次 hipprof trace-off 服务启动、两次 warm curl、一次 `16-32K 1` throughput、一次服务优雅退出；总 wall time 约数分钟。
- 下一步建议：对 `kernel_unified_attention_2d` 的 Python/C++/Triton 调用链做只读审计，比较可用 ROCm attention backend 条件和当前 Qwen3.5 shape；如果找到低风险 backend/env routing 候选，再作为独立实验验证。
- 固化判断：本次经验先保留在 EXP-013；还未达到更新长期 guide 或个人 `vllm-competition-optimizer` skill 的门槛。
