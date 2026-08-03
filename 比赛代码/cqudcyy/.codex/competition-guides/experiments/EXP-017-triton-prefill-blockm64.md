# 实验：EXP-017 triton-prefill-blockm64

- 日期：2026-07-08
- 分支或提交：`main` / `99d6583`
- 风险等级：high-risk attention kernel launch-parameter change
- 改动摘要：在 EXP-015 tile16 基础上，将非滑窗、大 head、BF16/FP16 prefill 的 `kernel_unified_attention_2d` launch shape 从 `BLOCK_M=16` 调整为 `BLOCK_M=64`；decode 仍保留原 `BLOCK_M=16` 路径。
- 关键代码路径：`vllm/v1/attention/ops/triton_unified_attention.py`
- 合规判断：保持模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数和 scheduler 语义不变；不引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。该改动只调整已有 Triton attention kernel 的 prefill launch 参数。
- 是否使用 custom kernel：使用仓库已有 Triton kernel；未新增第三方 kernel。
- 是否使用自定义环境变量：沿用当前候选 TunableOp 环境。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-016 standalone microbench 显示，在 Qwen3.5 full-attention prefill shape 上，固定 `TILE_SIZE=16` 时 `BLOCK_M=64` 比当前 `BLOCK_M=16` 快约 4.2x。该 launch shape 减少 q-block 数量并提升单 kernel工作粒度，预期进一步降低 TTFT，同时不影响 decode TPOT。

## 改动

```python
sliding_window_val = 1 + window_size[0] if window_size[0] >= 0 else 0

if (
    max_seqlen_q > 1
    and sliding_window_val == 0
    and head_size >= 256
    and q.element_size() >= 2
    and num_queries_per_kv <= 16
):
    BLOCK_M = 64
else:
    BLOCK_M = (
        16
        if num_queries_per_kv <= 16
        else triton.next_power_of_2(num_queries_per_kv)
    )
```

同时保留 EXP-015 的 prefill `TILE_SIZE=16` guard。

## Build / Install

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel 2>&1 | tee /public/home/xdzs2026_c250/profiles/EXP-017-build.log
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps \
  2>&1 | tee /public/home/xdzs2026_c250/profiles/EXP-017-install.log
```

- build：成功。
- install：成功。
- installed check：从 `/public/home/xdzs2026_c250/testdata` 读取 `unified_attention()` 和 `_get_tile_size()`，确认包含 `BLOCK_M=64` 和 tile16 guards。

## 服务与日志

- 日志目录：`/public/home/xdzs2026_c250/profiles/EXP-017`
- 服务启动：

```bash
cd /public/home/xdzs2026_c250/testdata
setsid ./start_vllm.sh > /public/home/xdzs2026_c250/profiles/EXP-017/service.log 2>&1 &
```

- 服务事实：
  - selected backend：`TRITON_ATTN`
  - model loading：51.2 GiB，139.659576 秒
  - graph capture：8 秒，0.29 GiB
  - engine init：51.25 秒
  - curl cold/warm：HTTP 200，13.808331 秒 / 0.128291 秒
  - 停止后 `hy-smi`：VRAM 0%

## 性能结果

### Smoke: `./run_throughput.sh all 1`

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 |
| --- | ---: | ---: | ---: | ---: |
| 4k-8k | 12.74 | 1854.05 ms | 46.60 ms | 1/1 |
| 8k-16k | 10.26 | 3753.75 ms | 47.90 ms | 1/1 |
| 16k-32K | 2.80 | 6136.81 ms | 48.88 ms | 1/1 |

### Main small validation: `./run_throughput.sh all 10`

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 对比 EXP-015 all 10 |
| --- | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 19.03 | 1914.39 ms | 46.92 ms | 10/10 | 18.27 -> 19.03 |
| 8k-16k | 14.68 | 4422.76 ms | 48.19 ms | 10/10 | 12.00 -> 14.68 |
| 16k-32K | 9.80 | 6788.37 ms | 49.59 ms | 10/10 | 6.41 -> 9.80 |

### High-risk extension

| 输入长度档 | Command | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 |
| --- | --- | ---: | ---: | ---: | ---: |
| 8k-16k | `./run_throughput.sh 8-16K 20` | 15.00 | 4424.34 ms | 48.23 ms | 20/20 |
| 16k-32K | `./run_throughput.sh 16-32K 15` | 9.86 | 6791.94 ms | 49.79 ms | 15/15 |

## 精度结果

| 任务类别 | Command | 当前方案 | 备注 |
| --- | --- | ---: | --- |
| 问答 | `./run_accuracy.sh hotpotqa 10` | 67.71 | 与 EXP-015 / EXP-008 记录一致 |
| 摘要 | `./run_accuracy.sh gov_report 10` | 34.78 | 小样本波动范围内，无明显回归 |
| 检索 | `./run_accuracy.sh retrieval_multi_point 10` | 100.00 | 与 EXP-015 / EXP-008 记录一致 |
| 聚合 | `./run_accuracy.sh aggregation_keyword_aggregation 10` | 100.00 | 与 EXP-015 / EXP-008 记录一致 |

## 结论

- 是否保留：建议保留。
- 收益：在 EXP-015 基础上继续显著降低 TTFT，尤其 16-32K `all 10` 从 14.03s 降到 6.79s；三档 Output Tokens/s 全部提升；TPOT P99 基本不变；完成率和小样本精度无回归。
- 与当前排行榜目标仍有差距：
  - 4K-8K：19.03 vs 21.90
  - 8K-16K：15.00 extended / 14.68 all10 vs 19.61
  - 16K-32K：9.86 extended / 9.80 all10 vs 14.26
- 下一步热点很可能重新转向 GEMM/Cijk、FLA/chunk/conv 或 decode TPOT；建议基于 EXP-017 重新 profile，而不是继续只调 prefill attention。

## 回滚方式

恢复 `vllm/v1/attention/ops/triton_unified_attention.py` 中 `BLOCK_M` 计算到原默认逻辑，并按 runbook 重建安装：

```bash
python setup.py bdist_wheel
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

若只回滚 EXP-017 而保留 EXP-015，则移除 `BLOCK_M=64` guard，保留 `_get_tile_size()` 的 tile16 guard。

## 经验复盘

- 有效做法：profile -> microbench -> source guard -> rebuild -> service validation的闭环有效；standalone `BLOCK_M` 探测准确预测了服务 TTFT收益。
- 无效做法：仅凭 `all 1` 不足以判断收益，但可快速筛掉崩溃/TPOT回归。
- 踩坑：`BLOCK_M` 必须为 2 的幂；非 2 的幂在 Triton `tl.arange` 编译阶段失败。
- 环境事实：Qwen3.5 full-attention prefill使用 `num_queries_per_kv=6`、`head_size=256`，`BLOCK_M=64/BLOCK_Q=10` 在本机可运行并显著降低 TTFT。
- 测试成本：一次 build/install、一次服务启动、`all 1`、`all 10`、两档扩展 throughput、四项 accuracy small sample。
- 固化判断：这次经验应先保留在 EXP-017；如果后续再次通过 launch-shape probe带来收益，可更新 `optimization-playbook.md`，暂不更新个人 skill。
