# 实验：EXP-037 torch-profiler-gemm-attribution

- 日期：2026-07-09
- 主协调线程：当前 goal 主线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`main` / 当前工作区
- 优化方向：PyTorch Profiler 辅助 GEMM shape / op 归因
- 风险等级：profiling-only
- 改动摘要：无源码改动；先重新构建并强制安装当前 wheel，然后用 `--profiler-config` 启动服务，短窗口采集 torch profiler。
- 关键代码路径：`vllm/config/profiler.py`、`vllm/v1/worker/gpu_worker.py`、`vllm/model_executor/layers/utils.py`、Qwen3.5 linear / GDN / logits path。
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。本实验只做本地 profile 归因，不作为收益结论。
- 是否使用 custom kernel：否
- 是否使用自定义环境变量：沿用当前候选 TunableOp 环境。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否

## 命令与日志

- 构建命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
```

- 构建日志：`/tmp/vllm_cscc_build_20260708_234100.log`
- 安装命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

- 安装验证：
  - `vllm`: `/usr/local/bin/vllm`
  - `vllm._C`: `/usr/local/lib/python3.10/dist-packages/vllm/_C.abi3.so`
  - `vllm._rocm_C`: `/usr/local/lib/python3.10/dist-packages/vllm/_rocm_C.abi3.so`

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-037-torch-profiler-gemm-attribution/run-20260709-002610
```

服务启动命令要点：

```bash
cd /public/home/xdzs2026_c250/testdata
PYTORCH_TUNABLEOP_ENABLED=1 \
PYTORCH_TUNABLEOP_TUNING=0 \
PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv \
vllm serve ../Qwen3.5-27B \
  --served-model-name Qwen3.5-27B \
  --port 8001 \
  --trust-remote-code \
  --dtype bfloat16 \
  --load-format runai_streamer \
  --tensor-parallel-size 1 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.95 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"<run_dir>/torch_profile","ignore_frontend":true,"torch_profiler_record_shapes":true,"torch_profiler_with_stack":false,"torch_profiler_with_memory":false,"max_iterations":120}'
```

Profile window：

```bash
curl -X POST http://127.0.0.1:8001/start_profile
./run_throughput.sh 4-8K 1
curl -X POST http://127.0.0.1:8001/stop_profile
```

输出文件：

- `service.log`
- `throughput-4-8K-1.log`
- `throughput-4-8K-result.json`
- `torch_profile/profiler_out_0.txt`
- `torch_profile/rank0.1783528794128133108.pt.trace.json.gz`

## 性能结果

本轮 profile 配置导致服务异常，吞吐结果不可作为性能结论：

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 0.00 | 0.00 ms | 0.00 ms | 0/1 | 启动后约 93%，停止后 0% | profile 窗口中 EngineCore VMFault |
| 8k-16k | 未测 | 未测 | 未测 | 未测 | 未测 | 未继续 |
| 16k-32k | 未测 | 未测 | 未测 | 未测 | 未测 | 未继续 |

服务启动侧观察：

- model loading：122.72 s，51.2 GiB。
- `torch.compile`：115.01 s。
- warmup/profile：165.13 s。
- KV cache：25,872 tokens，比正常服务 27,440 少。
- graph capture：18 s，0.28 GiB。
- cold curl：HTTP 200，109.99 s。
- warm curl：HTTP 200，0.17 s。

异常：

- `./run_throughput.sh 4-8K 1` 的 warmup 请求耗时 40-60 s，main request 返回 500。
- 服务日志出现 `KERNEL VMFault`，随后 `EngineCore died unexpectedly`。
- `stop_profile` 无法连接端口，服务已退出。
- 停止后 `hy-smi` 显示 VRAM 0%，无残留进程。

## Profiler 归因结果

`profiler_out_0.txt` 的 top CUDA/ROCm 侧事件：

| 名称 | Self CUDA | Calls | 备注 |
| --- | ---: | ---: | --- |
| `Cijk MT32x16x4` | 4.608 s | 29,559 | 最大单 kernel，仍是 GEMM 主热点 |
| `ChunkGatedDeltaRuleFunction` | 3.439 s self CUDA / 33.137 s CPU total | 192 | profiler 下 CPU overhead 极高，不能当收益结论 |
| `chunk_fwd_kernel_o` | 3.146 s | 4,882 | GDN prefill/chunk 热点 |
| `aten::mm` | 2.509 s | 1,335 | 可用于 shape 归因 |
| `kernel_unified_attention_2d` | 0.529 s | 64 | 该窗口中 attention 不是首要热点 |
| `aten::argmax` | 2.847 ms | 119 | sampler argmax 不是主要成本 |

从 trace 中提取到的主要 `aten::linear/matmul/mm` shapes：

| Count | Shape | 推断 |
| ---: | --- | --- |
| 128 | `[4096,6144] x [6144,5120]` | prefill down-proj class |
| 128 | `[4096,5120] x [5120,34816]` | prefill MLP gate/up class |
| 128 | `[4096,17408] x [17408,5120]` | prefill down-proj class |
| 128 | `[3489,6144] x [6144,5120]` | chunked prefill remainder/down-proj |
| 128 | `[3489,5120] x [5120,34816]` | chunked prefill remainder MLP |
| 128 | `[3489,17408] x [17408,5120]` | chunked prefill remainder down-proj |
| 119 | `[1,5120] x [5120,248320]` | decode lm_head |
| 96 | `[4096,5120] x [5120,16384]` | linear-attn in-proj |
| 96 | `[4096,5120] x [5120,96]` | small BA projection |
| 32 | `[4096,5120] x [5120,14336]` | candidate row previously rejected |

## 精度结果

未运行。profiling-only 且服务异常，不进入 accuracy。

## 结论

- 是否建议合并：不适用；无源码改动。
- 是否需要继续 profiling：可以继续用 PyTorch profiler 辅助 shape 归因，但不要使用本轮配置。
- 已知风险：`torch_profiler_record_shapes=true` + 长窗口在该 ROCm/vLLM 服务上触发 EngineCore VMFault，并显著增加启动、warmup 和请求时延。
- 回滚方式：不使用 `--profiler-config` 启动服务；删除 profile 目录即可清理产物。

## 经验复盘

- 有效做法：PyTorch profiler 能提取 `aten::linear/matmul/mm` shapes，补足 hipprof/rocBLAS API 对图回放归因不足的问题。
- 无效做法：server-side `torch_profiler_record_shapes=true` 对 Qwen3.5 长上下文服务负载过重，会导致 VMFault，不应作为常规 profile 方法。
- 踩坑：profiling-only 配置会减少可用 KV cache、放大 warmup 和请求时延，甚至让 benchmark main request 失败。
- 环境事实：即使在 profiler 异常窗口，`Cijk MT32x16x4` 仍是最大单 kernel；`aten::argmax` 只有毫秒级，不是当前主瓶颈。
- 测试成本：一次 build/install，1 次 profiler 服务启动，2 次 curl，1 次失败 `4-8K 1`。
- 下一步建议：后续若需要 PyTorch profiler，只使用 `record_shapes=false` 或更短 `max_iterations`，必要时只做单次手工请求，不跑 benchmark warmup/main；实际收益验证必须回到无 profiler 服务。
- 固化判断：进实验记录和索引；已更新 `hipprof-profiling-guide.md` 的 PyTorch profiler 方法，但需在索引标记本配置为不要重复；未达到 skill 更新门槛。
