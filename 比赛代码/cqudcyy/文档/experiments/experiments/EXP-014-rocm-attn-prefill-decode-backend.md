# 实验：EXP-014 rocm-attn-prefill-decode-backend

- 日期：2026-07-08
- 分支或提交：`main` / `99d6583`
- 风险等级：runtime backend experiment / high-risk validation smoke
- 改动摘要：无源码改动；通过官方 `--attention-config` 临时启用内置 `ROCM_ATTN` split prefill/decode attention backend，验证是否能改善 EXP-013 发现的 `kernel_unified_attention_2d` 长上下文 prefill hotspot。
- 关键代码路径：
  - `vllm/platforms/rocm.py`
  - `vllm/config/attention.py`
  - `vllm/v1/attention/backends/rocm_attn.py`
  - `vllm/v1/attention/ops/chunked_prefill_paged_decode.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。该实验只切换 vLLM 内置 attention backend。
- 是否使用 custom kernel：使用仓库/已安装 wheel 中已有 ROCm attention backend；未新增第三方 kernel。
- 是否使用自定义环境变量：沿用当前候选 TunableOp 环境：
  - `PYTORCH_TUNABLEOP_ENABLED=1`
  - `PYTORCH_TUNABLEOP_TUNING=0`
  - `PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv`
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-013 的 `16-32K 1` hipprof 显示当前 TunableOp 候选的 GPU kernel 时间主要由 `TRITON_ATTN` 的 `kernel_unified_attention_2d` 占据。`vllm.config.attention.AttentionConfig.use_prefill_decode_attention=True` 会让 ROCm backend priority 加入 `ROCM_ATTN`，使用 split prefill/decode attention 路径，可能降低长上下文 TTFT/prefill attention 成本。

预期风险是 decode TPOT 变差，因为 `ROCM_ATTN` 的 decode/paged path 与当前 `TRITON_ATTN` unified attention 不同。该风险需要先用最小 throughput smoke 验证。

## 只读准入检查

- `--attention-config '{"use_prefill_decode_attention":true}'` 能被 CLI parser 解析为 `AttentionConfig(use_prefill_decode_attention=True)`。
- 在 installed wheel 环境中，`current_platform.get_attn_backend_cls(AttentionBackendEnum.ROCM_ATTN, cfg)` 对 `head_size=128`、`dtype=torch.bfloat16`、`kv_cache_dtype='auto'` 通过，返回 `vllm.v1.attention.backends.rocm_attn.RocmAttentionBackend`。
- AITER unified attention 另行检查后被排除：虽然 `aiter.ops.triton.unified_attention` 可 import，但 vLLM 的 `rocm_aiter_ops` support gate 在 `gfx936`/`BW200` 上返回 `None`，与 EXP-004 的 AITER unsupported 结论一致。

## 命令与日志

- 日志目录：`/public/home/xdzs2026_c250/profiles/EXP-014`
- 安装修复：实验前发现 `/usr/bin/python3` 环境中 `vllm` 不可 import、`vllm` console script 缺失；按 runbook 强制重装已有 wheel：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

  - 验证：`/usr/local/bin/vllm` 存在，`vllm._C` 和 `vllm._rocm_C` 可从 `/public/home/xdzs2026_c250/testdata` import。

- 服务启动：临时脚本 `/public/home/xdzs2026_c250/profiles/EXP-014/start_rocm_attn_candidate.sh`，核心命令为当前 `start_vllm.sh` 等价参数加：

```bash
--attention-config '{"use_prefill_decode_attention":true}'
```

- 启动方式：

```bash
cd /public/home/xdzs2026_c250/testdata
setsid /public/home/xdzs2026_c250/profiles/EXP-014/start_rocm_attn_candidate.sh \
  > /public/home/xdzs2026_c250/profiles/EXP-014/service.log 2>&1 &
```

- 服务日志事实：
  - selected backend：`Using ROCM_ATTN attention backend out of potential backends: ['ROCM_ATTN', 'TRITON_ATTN']`
  - model loading：51.2 GiB，207.687153 秒
  - graph capture：12 秒，0.28 GiB
  - engine init：307.98 秒
  - `Application startup complete`：成功
- curl：
  - cold curl：HTTP 200，116.169365 秒
  - warm curl：HTTP 200，0.137540 秒
- throughput：

```bash
cd /public/home/xdzs2026_c250/testdata
./run_throughput.sh all 1 2>&1 \
  | tee /public/home/xdzs2026_c250/profiles/EXP-014/throughput-all-1.log
```

- accuracy：未运行。`all 1` 已显示严重 TPOT/throughput 回归，继续精度测试不能挽救该候选。
- 停止服务：向 APIServer PID 发送 SIGTERM，EngineCore 正常 shutdown；停止后 `hy-smi` 显示 VRAM 0%。

## 性能结果

该结果是 `all 1` smoke，只用于 reject/continue 判断。

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 6.83 | 2730.91 ms | 105.12 ms | 1/1 | service ready 约 96% VRAM，停止后 0% | TPOT 明显劣于当前 TunableOp 候选 |
| 8k-16k | 4.06 | 7784.70 ms | 155.17 ms | 1/1 | 同上 | TPOT 明显回归 |
| 16k-32K | 1.08 | 15837.73 ms | 206.31 ms | 1/1 | 同上 | TTFT 比 EXP-013 trace smoke 低，但 TPOT/吞吐不可接受 |

对比当前候选已记录小样本：

- EXP-008 `all 10` 当前候选：4-8K 16.79 tok/s，8-16K 8.97 tok/s，16-32K 3.78 tok/s；TPOT P99 约 47-50 ms。
- EXP-014 ROCM_ATTN：4-8K 6.83 tok/s，8-16K 4.06 tok/s，16-32K 1.08 tok/s；TPOT P99 105-206 ms。

## 精度结果

未运行。该候选已因性能回归被拒绝。

| 任务类别 | Baseline | 当前方案 | Delta | 精度系数 |
| --- | ---: | ---: | ---: | ---: |
| 问答 |  |  |  | 未测 |
| 摘要 |  |  |  | 未测 |
| 检索 |  |  |  | 未测 |
| 聚合 |  |  |  | 未测 |

## 结论

- 是否保留：不保留。
- 原因：`ROCM_ATTN` split prefill/decode backend 虽然在 `16-32K 1` smoke 中降低 TTFT，但 TPOT P99 从当前候选约 50 ms 级别恶化到 105-206 ms，Output Tokens/s 三档均明显下降。竞赛目标优先要求 SLA 和 Output Tokens/s，该候选不满足继续验证条件。
- 回滚方式：不把 `--attention-config '{"use_prefill_decode_attention":true}'` 写入 `/public/home/xdzs2026_c250/testdata/start_vllm.sh`、`serve_args.txt` 或源码；删除 `/public/home/xdzs2026_c250/profiles/EXP-014/start_rocm_attn_candidate.sh` 即可清理临时启动脚本。

## 经验复盘

- 有效做法：先用 installed wheel 做 backend validation，再用 CLI JSON 走官方配置入口；服务日志确认实际选择 `ROCM_ATTN` 后再跑 benchmark，避免误判。
- 无效做法：仅根据 EXP-013 的 `kernel_unified_attention_2d` hotspot 推断 split prefill/decode backend 会整体更快是不够的；decode TPOT 回归会直接吞掉 TTFT 收益。
- 踩坑：容器/环境中 `vllm` package 状态会丢失或不完整；遇到 `ModuleNotFoundError: No module named 'vllm'` 时，应按 runbook 强制重装已有 wheel，而不是用源码路径或临时 `PYTHONPATH`。
- 环境事实：`ROCM_ATTN` 在本机和 Qwen3.5 shape 上可启动、可完成请求，但 decode 性能远慢于 `TRITON_ATTN` 当前候选；AITER unified attention仍被 vLLM support gate 阻止。
- 测试成本：一次 wheel force reinstall、一次服务启动、两次 curl、一次 `all 1` throughput；未跑 accuracy。
- 下一步建议：不要保留全局 `ROCM_ATTN`。下一步应回到 `TRITON_ATTN` `kernel_unified_attention_2d` 本身，做只读 shape/kernel parameter audit，寻找不改变 decode backend 的 prefill-only优化；或者 profile current candidate 的 `4-8K/8-16K` 多样本主运行，避免只根据 `16-32K 1` warmup-heavy trace选择方向。
- 固化判断：本次经验先保留在 EXP-014；“vLLM package 缺失时 force reinstall wheel” 已在 build runbook 中存在，不需要再次更新长期 guide；未达到更新个人 skill 的门槛。
