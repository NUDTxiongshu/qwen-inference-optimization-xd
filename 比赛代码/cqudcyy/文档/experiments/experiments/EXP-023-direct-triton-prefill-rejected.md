# 实验：EXP-023 direct-triton-prefill-rejected

- 日期：2026-07-08
- 分支或提交：`28d67d4` 后的实验层
- 风险等级：high-risk attention backend source experiment
- 改动摘要：临时在 `TritonAttentionImpl.forward()` 中对纯 prefill 请求改走 `context_attention_fwd()`，decode 和非纯 prefill 保持 `unified_attention()`；服务验证后因收益不足且 16-32K 回归，已回滚该分支并重建安装。
- 关键代码路径：`vllm/v1/attention/backends/triton_attn.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。实验只切换已有 Triton prefill attention operator。
- 是否使用 custom kernel：使用仓库已有 Triton kernels；未新增第三方 kernel。
- 是否使用自定义环境变量：沿用当前 TunableOp CSV 候选：
  - `PYTORCH_TUNABLEOP_ENABLED=1`
  - `PYTORCH_TUNABLEOP_TUNING=0`
  - `PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv`
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

Direct `context_attention_fwd()` 在 standalone Qwen3.5 full-attention prefill shape 上比 retained `kernel_unified_attention_2d` 快约 13-14%，且 BF16 输出差异在 0.0078125 量级。若服务纯 prefill 能命中该路径，可能进一步降低 TTFT。

## Microbenchmark 证据

Standalone shapes：`num_query_heads=24`、`num_kv_heads=4`、`head_size=256`、single sequence。

| N tokens | retained unified avg | direct context avg | 差异 |
| ---: | ---: | ---: | ---: |
| 7568 | 15.01 ms | 13.36 ms | direct 快约 11.0% |
| 13952 | 48.91 ms | 42.08 ms | direct 快约 14.0% |
| 20560 | 104.57 ms | 90.29 ms | direct 快约 13.7% |

## Source Guard

临时分支只在以下条件全部满足时触发：

- `max_seqlen_q > 1`
- `max_seqlen_q == max_seqlen_k`
- `key/value` 当前 step 可用
- 非 FP8 KV cache
- 无 alibi、sink、softcap、output scale、mm prefix
- 无 sliding window

其余路径仍调用 `unified_attention()`。

## Build / Install

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel 2>&1 | tee /public/home/xdzs2026_c250/profiles/EXP-023/build.log
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps \
  2>&1 | tee /public/home/xdzs2026_c250/profiles/EXP-023/install.log
```

- build：成功。
- install：成功。
- installed check：从 `/public/home/xdzs2026_c250/testdata` 读取 installed `TritonAttentionImpl.forward()`，确认包含 direct prefill branch。

## 服务与日志

- 日志目录：`/public/home/xdzs2026_c250/profiles/EXP-023`
- 服务启动：

```bash
cd /public/home/xdzs2026_c250/testdata
setsid ./start_vllm.sh > /public/home/xdzs2026_c250/profiles/EXP-023/service.log 2>&1 &
```

- 服务事实：
  - selected backend：`TRITON_ATTN`
  - model loading：51.2 GiB，72.097318 秒
  - `torch.compile`：11.55 秒
  - initial profiling/warmup：22.25 秒
  - graph capture：8 秒，0.29 GiB
  - engine init：51.20 秒
  - curl cold/warm：HTTP 200，14.786143 秒 / 0.124030 秒

## 性能结果

### Smoke: `./run_throughput.sh all 1`

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 |
| --- | ---: | ---: | ---: | ---: |
| 4k-8k | 12.74 | 1836.86 ms | 46.77 ms | 1/1 |
| 8k-16k | 10.11 | 3739.00 ms | 47.89 ms | 1/1 |
| 16k-32K | 2.80 | 6125.71 ms | 48.90 ms | 1/1 |

### Main small validation: `./run_throughput.sh all 10`

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | EXP-017 retained comparator |
| --- | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 19.01 | 1896.45 ms | 46.88 ms | 10/10 | 19.03 / 1914.39 / 46.92 |
| 8k-16k | 14.89 | 4410.51 ms | 48.30 ms | 10/10 | 14.68 / 4422.76 / 48.19 |
| 16k-32K | 9.44 | 6769.91 ms | 49.62 ms | 10/10 | 9.80 / 6788.37 / 49.59 |

## 精度结果

未运行。`all 10` 已显示收益不足且 16-32K throughput 回归，继续 accuracy 不能挽救该候选。

## 结论

- 是否保留：不保留。
- 原因：虽然 microbenchmark 显示 direct prefill kernel 更快，但服务级 `all 10` 没有转化为稳定吞吐收益；16-32K 从 EXP-017 的 9.80 降到 9.44，且 TTFT only improves by noise-level. 该实验不满足保留标准。
- 已回滚：是。移除 `TritonAttentionImpl.forward()` 的 direct prefill branch，重新 `python setup.py bdist_wheel` 并 `python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps`。
- rollback installed check：从 `/public/home/xdzs2026_c250/testdata` 读取 installed `TritonAttentionImpl.forward()`，确认 direct prefill branch absent。
- 服务状态：测试服务已停止，`hy-smi` VRAM 0%。

## 经验复盘

- 有效做法：microbench -> guarded source branch -> build/install -> `all 1` -> `all 10` 的验证顺序有效，避免直接进入 accuracy 或长测。
- 无效做法：direct kernel microbenchmark win 不能保证服务级收益；KV cache update、chunked prefill composition、request mix 和 decode占比会稀释或反转 isolated prefill收益。
- 踩坑：该实验被用户提交过一次中间状态；验证失败后只回滚本实验的 direct branch，不改动已保留的 tile16/BLOCK_M64/_rocm_C packaging。
- 环境事实：当前 retained `unified_attention()` prefill path 的 TTFT 已接近 direct context path，服务端收益空间小于 standalone kernel差异。
- 测试成本：两次 build/install、一次服务启动、两次 curl、一次 `all 1`、一次 `all 10`。
- 下一步建议：不要继续做 Triton prefill attention direct-context替换；回到 EXP-018 的 GEMM/Cijk 和 FLA/chunk/conv 热点，或 profile retained candidate 的多样本窗口定位服务级主因。
- 固化判断：本次经验保留在 EXP-023；暂不更新长期 guide 或个人 skill。
