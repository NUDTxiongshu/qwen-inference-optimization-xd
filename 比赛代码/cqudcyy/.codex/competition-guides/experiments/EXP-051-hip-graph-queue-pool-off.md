# 实验：EXP-051 HIP graph queue pool off

- 日期：2026-07-09
- 主协调线程：当前 Codex goal 线程
- worktree 实验线程：无
- 验证线程：当前线程串行验证
- 分支或提交：`28d67d4`
- 优化方向：HIP runtime / CUDAGraph launch behavior
- 风险等级：低风险 runtime env A/B
- 改动摘要：无源码改动；仅在服务启动环境中设置 `HIP_USE_GRAPH_QUEUE_POOL=0`，验证关闭 HIP graph queue pool 是否改善 CUDAGraph replay 或 TPOT。
- 关键代码路径：`/public/home/xdzs2026_c250/testdata/start_vllm.sh`、HIP runtime 环境变量。
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。
- 是否使用 custom kernel：否。
- 是否使用自定义环境变量：`HIP_USE_GRAPH_QUEUE_POOL=0` 仅用于本轮实验；不建议保留。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 命令与日志

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-051-hip-graph-queue-pool-off/run-20260709-082418
```

环境修复：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

原因：容器恢复后 `vllm` console script 不在 PATH，且从 `/tmp` 无法 import installed `vllm`；重装已有 wheel 后 `/usr/local/bin/vllm`、`vllm._C`、`vllm._rocm_C`、`vllm._moe_C` 均恢复可用。未重建 wheel，因为本轮无源码改动。

服务启动：

```bash
cd /public/home/xdzs2026_c250/testdata
HIP_USE_GRAPH_QUEUE_POOL=0 VLLM_REPO_DIR=/public/home/xdzs2026_c250/vllm_cscc ./start_vllm.sh
```

API smoke：

```bash
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.5-27B","messages":[{"role":"user","content":"ping"}],"temperature":0.0,"max_tokens":1}'
```

测试命令：

```bash
cd /public/home/xdzs2026_c250/testdata
./run_throughput.sh all 1
```

主要日志：

- `service.log`
- `startup_facts.log`
- `curl_1.log`
- `curl_2.log`
- `throughput_all1.log`
- `throughput_summary.log`
- `hy-smi-before.log`
- `hy-smi-after.log`

## 服务启动观察

- 服务可启动，OpenAI-compatible curl 正常。
- 首次 `curl max_tokens=1`：HTTP 200，`TIME_TOTAL=107.933904`。
- 第二次 `curl max_tokens=1`：HTTP 200，`TIME_TOTAL=0.126623`。
- `torch.compile took 108.86 s in total`。
- `Initial profiling/warmup run took 160.51 s`。
- `Available KV cache memory: 6.44 GiB`。
- `GPU KV cache size: 25,872 tokens`。
- 因 Mamba cache blocks，cudagraph capture sizes 从 256 capped 到 128。
- `Graph capturing finished in 18 secs, took 0.28 GiB`。
- 测试后服务已停止，`hy-smi` 显示 VRAM 0%，无 vLLM / EngineCore 残留。

## 性能结果

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 12.69 | 1863.28 ms | 46.76 ms | 1/1 | 未单独采样 | 与默认 all1 基本持平或略慢 |
| 8k-16k | 10.23 | 3770.18 ms | 48.03 ms | 1/1 | 未单独采样 | 与默认 all1 基本持平 |
| 16k-32k | 2.79 | 6167.32 ms | 48.69 ms | 1/1 | 未单独采样 | 与默认 all1 基本持平或略慢 |

对比参考：EXP-038 默认 all1 为 `12.72 / 10.25 / 2.80`；EXP-049 N=128 CSV rejected run 为 `12.71 / 10.24 / 2.80`。本轮不显示服务级收益。

## 精度结果

未运行 accuracy。原因：`all 1` 已无性能收益，且 KV cache capacity 低于默认保留候选；按 runtime env A/B 规则直接拒绝。

## 结论

- 是否建议合并：否。
- 是否需要继续 profiling：否，不建议继续围绕 `HIP_USE_GRAPH_QUEUE_POOL=0` 做服务级验证。
- 已知风险：关闭 graph queue pool 没有改善稳态吞吐/TPOT，且本轮 KV cache size 只有 25,872 tokens，低于默认保留候选常见的约 27,440 tokens。
- 回滚方式：不在服务启动环境中设置 `HIP_USE_GRAPH_QUEUE_POOL=0`；本轮未修改源码或脚本，无需代码回滚。

## 经验复盘

- 有效做法：runtime env 改动先用 `all 1` 小样本验证，并同时记录启动内存/KV cache capacity，避免只看 graph capture 秒数。
- 无效做法：关闭 `HIP_USE_GRAPH_QUEUE_POOL` 不能改善当前 vLLM CUDAGraph replay 的服务级吞吐。
- 踩坑：容器/会话恢复后可能丢失 `vllm` console script 或 installed package 路径；运行服务前应从 `/tmp` 验证 `vllm` CLI 和 compiled extensions，必要时强制重装已有 wheel。
- 环境事实：本轮重装 wheel 后 `/usr/local/bin/vllm` 恢复，`vllm._C`、`vllm._rocm_C`、`vllm._moe_C` 可 import。
- 测试成本：一次 wheel reinstall、一次服务启动、两次 curl、一次 `all 1`、一次服务停止。
- 下一步建议：不要把 `HIP_USE_GRAPH_QUEUE_POOL=0` 固化到启动脚本；继续优化应回到已 profile 的 GEMM/Cijk 主热点或重新采集更细 graph shape attribution。
- 固化判断：进入单次实验记录并更新 `experiments/INDEX.md`；不更新长期指南；未达到更新 personal skill 的门槛。
