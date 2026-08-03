# 实验：EXP-015 triton-prefill-tile16

- 日期：2026-07-08
- 分支或提交：`main` / `99d6583`，工作区含既有竞赛改动
- 风险等级：high-risk attention kernel parameter change
- 改动摘要：将 `TRITON_ATTN` unified attention 中非滑窗、大 head、BF16/FP16 prefill 的 tile size 从 32 改为 16；decode tile selection 不变。
- 关键代码路径：`vllm/v1/attention/ops/triton_unified_attention.py`
- 合规判断：保持模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数和 scheduler 语义不变；不引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。该改动只调整已有 Triton attention kernel 的 prefill tiling。
- 是否使用 custom kernel：使用仓库已有 Triton kernel；未新增第三方 kernel。
- 是否使用自定义环境变量：沿用当前候选 TunableOp 环境：
  - `PYTORCH_TUNABLEOP_ENABLED=1`
  - `PYTORCH_TUNABLEOP_TUNING=0`
  - `PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv`
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-013 显示当前 TunableOp 候选在 `16-32K 1` trace 中主要热点转移到 `TRITON_ATTN` 的 `kernel_unified_attention_2d`，偏 prefill/TTFT。Qwen3.5 full-attention层配置为 head_dim 256、24 Q heads、4 KV heads、无 sliding window；当前 prefill tile size 32 可能超过 `gfx936` 对该 shape 的最佳 LDS/occupancy点。

将非滑窗、`head_size >= 256`、BF16/FP16 prefill tile size 改为 16，预期降低 TTFT 和长上下文 prefill耗时，同时保持 decode TPOT 不变。

## 改动

```python
if is_prefill and sliding_window == 0 and head_size >= 256 and element_size >= 2:
    return 16
```

保留 Gemma3 特例和 decode 默认路径：

- Gemma3 sliding-window signature 仍返回 32。
- 普通 decode BF16/FP16 仍返回 16。
- FP8 默认逻辑不变。

## Microbenchmark

在 `/public/home/xdzs2026_c250/testdata` 中直接调用 installed wheel 的 `kernel_unified_attention_2d`，构造 Qwen3.5 full-attention shape：`num_q=24`、`num_kv=4`、`head=256`、`block=16`、single sequence。

- `TILE_SIZE=64`：Triton 编译失败，`Required: 67584, Hardware limit: 65536`，因此排除。
- `TILE_SIZE=16` vs `32`：

| N tokens | tile16 avg | tile32 avg | 判断 |
| ---: | ---: | ---: | --- |
| 7,574 | 62.03 ms | 173.13 ms | tile16 快约 2.8x |
| 13,962 | 208.20 ms | 595.53 ms | tile16 快约 2.9x |
| 20,574 | 449.36 ms | 1299.25 ms | tile16 快约 2.9x |

输出均值一致到 BF16 量级，作为进入服务验证的准入证据；最终正确性以服务 accuracy 为准。

## Build / Install

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel 2>&1 | tee /public/home/xdzs2026_c250/profiles/EXP-015-build.log
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps \
  2>&1 | tee /public/home/xdzs2026_c250/profiles/EXP-015-install.log
```

- build：成功。
- install：成功。
- installed check：从 `/public/home/xdzs2026_c250/testdata` 读取 `_get_tile_size()`，确认包含 tile16 branch。

## 服务与日志

- 日志目录：`/public/home/xdzs2026_c250/profiles/EXP-015`
- 服务启动：

```bash
cd /public/home/xdzs2026_c250/testdata
setsid ./start_vllm.sh > /public/home/xdzs2026_c250/profiles/EXP-015/service.log 2>&1 &
```

- 服务事实：
  - selected backend：`TRITON_ATTN`
  - model loading：51.2 GiB，213.960854 秒
  - graph capture：18 秒，0.29 GiB
  - engine init：79.25 秒
  - curl cold：HTTP 200，14.899288 秒
  - curl warm：HTTP 200，0.163397 秒
  - 停止后 `hy-smi`：VRAM 0%

## 性能结果

### Smoke: `./run_throughput.sh all 1`

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 |
| --- | ---: | ---: | ---: | ---: |
| 4k-8k | 11.36 | 2685.68 ms | 46.66 ms | 1/1 |
| 8k-16k | 7.86 | 6583.42 ms | 47.91 ms | 1/1 |
| 16k-32K | 1.60 | 12263.66 ms | 48.91 ms | 1/1 |

### Main small validation: `./run_throughput.sh all 10`

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 对比 EXP-008 all 10 |
| --- | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 18.27 | 2785.05 ms | 46.89 ms | 10/10 | 16.79 -> 18.27 |
| 8k-16k | 12.00 | 8145.97 ms | 48.22 ms | 10/10 | 8.97 -> 12.00 |
| 16k-32K | 6.41 | 14033.42 ms | 49.63 ms | 10/10 | 3.78 -> 6.41 |

### High-risk extension

| 输入长度档 | Command | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 |
| --- | --- | ---: | ---: | ---: | ---: |
| 8k-16k | `./run_throughput.sh 8-16K 20` | 12.35 | 8143.72 ms | 48.28 ms | 20/20 |
| 16k-32K | `./run_throughput.sh 16-32K 15` | 6.45 | 14035.46 ms | 49.68 ms | 15/15 |

## 精度结果

| 任务类别 | Command | 当前方案 | 备注 |
| --- | --- | ---: | --- |
| 问答 | `./run_accuracy.sh hotpotqa 10` | 67.71 | 与 EXP-008 记录一致 |
| 摘要 | `./run_accuracy.sh gov_report 10` | 34.98 | 不低于 EXP-008 记录 34.47 |
| 检索 | `./run_accuracy.sh retrieval_multi_point 10` | 100.00 | 与 EXP-008 记录一致 |
| 聚合 | `./run_accuracy.sh aggregation_keyword_aggregation 10` | 100.00 | 与 EXP-008 记录一致 |

## 结论

- 是否保留：建议保留。
- 收益：在当前 TunableOp 候选基础上，`all 10` 三档吞吐均提升，特别是 8-16K 和 16-32K；TTFT P99 明显下降；TPOT P99 保持约 47-50 ms；完成率无回归。
- 精度：四类小样本无可见回归。
- 风险：该改动会影响所有非滑窗 `head_size >= 256` BF16/FP16 prefill，不只 Qwen3.5。竞赛目标就是 Qwen3.5-27B；若需要更保守，可进一步加模型/arch guard，但当前 guard 已避免滑窗/Gemma3/FP8/decode路径。
- 仍未达到排行榜目标：本地 16-32K 约 6.45、8-16K 约 12.35、4-8K all10 约 18.27，仍低于目标 14.26 / 19.61 / 21.90，需要继续优化。

## 回滚方式

恢复 `vllm/v1/attention/ops/triton_unified_attention.py` 中 `_get_tile_size()` 的默认 prefill返回 32，重新执行：

```bash
python setup.py bdist_wheel
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

## 经验复盘

- 有效做法：先用 standalone kernel microbench 排除不可编译的 tile 64，并确认 tile16 对 Qwen full-attention prefill shape 有明显收益，再承担 rebuild/service验证成本。
- 无效做法：全局切换 `ROCM_ATTN` 能降低部分 TTFT 但严重损害 decode TPOT；相比 backend 切换，小范围调整当前 `TRITON_ATTN` prefill tile 更稳。
- 踩坑：单样本 throughput 容易被输出长度和 initial/warmup污染；需要 `all 10` 和扩展桶验证才能确认收益。
- 环境事实：`gfx936` 对 `head_dim=256`、prefill tile 64 的 Triton kernel shared memory需求超过 64 KiB；tile32 可跑但在 synthetic Qwen shape 上显著慢于 tile16。
- 测试成本：一次 microbench、一次 wheel build/install、一次服务启动、`all 1`、`all 10`、两档扩展 throughput、四项 accuracy small sample。
- 下一步建议：继续围绕 4-8K 和 8-16K 的剩余差距找 decode/FLA/chunk/GEMM热点；必要时用 EXP-015 版本重新 hipprof，确认 `kernel_unified_attention_2d` 占比下降后新的主热点。
- 固化判断：本次经验应先保留在 EXP-015。若后续再次通过 microbench->service验证找到 Triton kernel tile参数收益，可更新优化 playbook 增加“先做 shape-level Triton tile probe”的流程；当前尚不更新个人 skill。
