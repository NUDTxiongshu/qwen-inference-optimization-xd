# 实验：EXP-036 CUDA graph capture sizes probe

- 日期：2026-07-08
- 主协调线程：当前 goal 主线程
- worktree 实验线程：无
- 验证线程：当前线程，单卡串行验证
- 分支或提交：`main` / `28d67d4`
- 优化方向：限制 `--cudagraph-capture-sizes` 为 `1 2 4`，观察单请求竞赛负载是否减少 graph capture/padding 开销并改善吞吐。
- 风险等级：低风险运行参数探测
- 改动摘要：无源码改动；仅本轮服务启动命令追加 `--cudagraph-capture-sizes 1 2 4`。
- 关键代码路径：vLLM compilation/cudagraph runtime 配置路径；无代码 patch。
- 合规判断：不修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；该参数只改变 CUDA graph capture size 列表。
- 是否使用 custom kernel：否
- 是否使用自定义环境变量：沿用当前候选环境；本实验没有新增环境变量。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否

## 命令与日志

- 构建命令：未运行；无源码改动。
- 安装命令：未运行；无源码改动。
- 服务启动命令：

```bash
cd /public/home/xdzs2026_c250/testdata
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
  --cudagraph-capture-sizes 1 2 4
```

- 接口检查命令：

```bash
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.5-27B","messages":[{"role":"user","content":"ping"}],"temperature":0.0,"max_tokens":1}'
```

- 测试命令：

```bash
cd /public/home/xdzs2026_c250/testdata
./run_throughput.sh all 1
```

- 日志路径：`/public/home/xdzs2026_c250/profiles/EXP-036-cudagraph-capture-sizes-probe/run-20260708-221654/`
- 关键日志：
  - `service.log`
  - `throughput-all-1.log`
  - `throughput-4-8K-result.json`
  - `throughput-8-16K-result.json`
  - `throughput-16-32K-result.json`

## 性能结果

服务启动侧观察：

- 配置确认：`cudagraph_capture_sizes: [1, 2, 4]`，`max_cudagraph_capture_size: 4`。
- 模型加载：240.26 s，51.2 GiB。
- `torch.compile`：28.50 s。
- warmup/profile：23.16 s。
- KV cache：27,440 tokens。
- graph capture：2 s，0.08 GiB。
- 对比默认 capture size 的 EXP-031/既有记录：默认 graph capture 约 8-10 s、0.29 GiB；本实验只改善启动 capture 开销，不改善 benchmark 稳态吞吐。

`all 1` 结果：

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 12.60 | 1856.58 ms | 47.44 ms | 1/1 | 93% 启动后占用，停止后 0% | 低于 EXP-017 all1 的 12.74 |
| 8k-16k | 10.23 | 3755.57 ms | 48.18 ms | 1/1 | 同上 | 近似 EXP-017 all1 的 10.26 |
| 16k-32k | 2.79 | 6162.04 ms | 49.00 ms | 1/1 | 同上 | 近似 EXP-017/EXP-029 all1 的 2.79-2.80 |

## 精度结果

未运行精度测试。`all 1` 未显示吞吐收益，因此没有升级到 `all 10` 或精度 smoke。

| 任务类别 | Baseline | 当前方案 | Delta | 精度系数 |
| --- | ---: | ---: | ---: | ---: |
| 问答 | 未测 | 未测 | 未测 | 未测 |
| 摘要 | 未测 | 未测 | 未测 | 未测 |
| 检索 | 未测 | 未测 | 未测 | 未测 |
| 聚合 | 未测 | 未测 | 未测 | 未测 |

## 结论

- 是否建议合并：否。不建议把 `--cudagraph-capture-sizes 1 2 4` 写入固定启动参数。
- 是否需要继续 profiling：否，除非未来 profile 明确显示 graph replay padding 或 capture size 选择影响稳态 decode。
- 已知风险：过小的 capture size 列表可能让部分 batch/shape 走非理想 graph 或 fallback；当前 `all 1` 未体现吞吐收益。
- 回滚方式：去掉服务启动命令中的 `--cudagraph-capture-sizes 1 2 4`。

## 经验复盘

- 有效做法：用最小 `all 1` 先筛选 runtime 参数，避免无收益方向直接消耗 `all 10` 和精度测试成本。
- 无效做法：只根据 graph capture 时间和显存下降判断优化有效；竞赛吞吐测试不计服务启动阶段，稳态指标才是保留依据。
- 踩坑：启动侧日志看起来明显改善，但 4-8K 稳态吞吐反而略低。
- 环境事实：限制 capture sizes 为 `[1,2,4]` 后 KV cache tokens 未增加，仍为 27,440。
- 测试成本：使用已有服务运行 `all 1` 约 2.7 分钟；服务启动本身约 6 分钟。
- 下一步建议：不要继续该参数路线；回到 graph replay 中 `Cijk MT32x16x4` 的 shape attribution 或真正 custom/fused kernel。
- 固化判断：进实验记录并更新 `experiments/INDEX.md`；不更新长期 guide；未达到 skill 更新门槛。
