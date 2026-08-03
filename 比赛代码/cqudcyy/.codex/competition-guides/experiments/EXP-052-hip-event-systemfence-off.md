# 实验：EXP-052 HIP event system fence off

- 日期：2026-07-09
- 主协调线程：当前 Codex goal 线程
- worktree 实验线程：无
- 验证线程：当前线程串行验证
- 分支或提交：`28d67d4`
- 优化方向：HIP runtime / event synchronization behavior
- 风险等级：低风险 runtime env A/B
- 改动摘要：无源码改动；仅在服务启动环境中设置 `HIP_KERNEL_EVENT_SYSTENFENCE=0`，验证关闭 HIP event system fence 是否改善 event/sync 或 graph replay 相关开销。
- 关键代码路径：`/public/home/xdzs2026_c250/testdata/start_vllm.sh`、HIP runtime 环境变量。
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。
- 是否使用 custom kernel：否。
- 是否使用自定义环境变量：`HIP_KERNEL_EVENT_SYSTENFENCE=0` 仅用于本轮实验；不建议保留。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 命令与日志

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-052-hip-event-systemfence-off/run-20260709-084249
```

服务启动：

```bash
cd /public/home/xdzs2026_c250/testdata
HIP_KERNEL_EVENT_SYSTENFENCE=0 HIP_USE_GRAPH_QUEUE_POOL=1 \
  VLLM_REPO_DIR=/public/home/xdzs2026_c250/vllm_cscc ./start_vllm.sh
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
- 首次 `curl max_tokens=1`：HTTP 200，`TIME_TOTAL=12.979383`。
- 第二次 `curl max_tokens=1`：HTTP 200，`TIME_TOTAL=0.126926`。
- `torch.compile took 11.60 s in total`，直接加载 AOT compilation。
- `Initial profiling/warmup run took 22.33 s`。
- `Available KV cache memory: 6.77 GiB`。
- `GPU KV cache size: 27,440 tokens`。
- 因 Mamba cache blocks，cudagraph capture sizes 从 256 capped 到 136。
- `Graph capturing finished in 9 secs, took 0.29 GiB`。
- 测试后服务已停止，`hy-smi` 显示 VRAM 0%，无 vLLM / EngineCore 残留。

## 性能结果

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 12.69 | 1857.39 ms | 46.86 ms | 1/1 | 未单独采样 | 与默认 all1 基本持平或略慢 |
| 8k-16k | 10.25 | 3759.26 ms | 47.96 ms | 1/1 | 未单独采样 | 与默认 all1 基本持平 |
| 16k-32k | 2.80 | 6149.91 ms | 48.86 ms | 1/1 | 未单独采样 | 与默认 all1 基本持平 |

对比参考：EXP-038 默认 all1 为 `12.72 / 10.25 / 2.80`。本轮不显示服务级收益。

## 精度结果

未运行 accuracy。原因：`all 1` 已无性能收益；按 runtime env A/B 规则直接拒绝。

## 结论

- 是否建议合并：否。
- 是否需要继续 profiling：否，不建议继续围绕 `HIP_KERNEL_EVENT_SYSTENFENCE=0` 做服务级验证。
- 已知风险：关闭 event system fence 没有改善稳态吞吐/TPOT；虽然启动侧保持了默认级别 KV cache capacity，但竞赛脚本指标没有收益。
- 回滚方式：不在服务启动环境中设置 `HIP_KERNEL_EVENT_SYSTENFENCE=0`；本轮未修改源码或脚本，无需代码回滚。

## 经验复盘

- 有效做法：对 HIP runtime knob 使用单变量 A/B，并记录启动内存、KV cache capacity、graph capture 和 `all 1` 指标。
- 无效做法：关闭 `HIP_KERNEL_EVENT_SYSTENFENCE` 不能改善当前 vLLM 服务级吞吐。
- 踩坑：启动指标改善或正常不等于稳态吞吐收益，仍必须看 `vllm bench serve`。
- 环境事实：在当前容器中该变量设为 0 时服务可启动、curl 正常、KV cache size 为 27,440 tokens。
- 测试成本：一次服务启动、两次 curl、一次 `all 1`、一次服务停止。
- 下一步建议：不要把 `HIP_KERNEL_EVENT_SYSTENFENCE=0` 固化到启动脚本；继续优化应回到 GEMM/Cijk 主热点或更细 graph shape attribution。
- 固化判断：进入单次实验记录并更新 `experiments/INDEX.md`；不更新长期指南；未达到更新 personal skill 的门槛。
