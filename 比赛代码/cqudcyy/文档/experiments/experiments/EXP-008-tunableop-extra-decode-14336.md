# 实验：EXP-008 TunableOp extra decode 14336 row

- 日期：2026-07-08
- 分支或提交：`main` / `99d6583`
- 优化方向：基于 EXP-007 shape audit，给缺失的 decode `tn_14336_1_5120` GEMM 选择更快 rocBLAS solution
- 风险等级：低到中；仍是 PyTorch/ROCm GEMM solution selection，但小样本 `gov_report` 有轻微分数变化
- 改动摘要：向 `tools/vllm-rocm/tunableop_results0.csv` 添加 `Gemm_Rocblas_20849` row for `tn_14336_1_5120_ld_5120_5120_14336`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。

## 命令与日志

Offline tuning:

```bash
cd /public/home/xdzs2026_c250/testdata
PYTORCH_TUNABLEOP_ENABLED=1 \
PYTORCH_TUNABLEOP_TUNING=1 \
PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/profiles/EXP-008/tunableop_decode_extra_results%d.csv \
python3 - <<'PY'
# Tune candidate N=1 rows from EXP-007 with max tuning iterations=4 and duration=3 ms
PY
```

Validation:

```bash
cd /public/home/xdzs2026_c250/testdata
setsid ./start_vllm.sh > /public/home/xdzs2026_c250/profiles/EXP-008/service-extra-decode14336.log 2>&1 &
./run_throughput.sh all 10
./run_accuracy.sh hotpotqa 10
./run_accuracy.sh gov_report 10
./run_accuracy.sh retrieval_multi_point 10
./run_accuracy.sh aggregation_keyword_aggregation 10
./run_throughput.sh 8-16K 20
./run_throughput.sh 16-32K 15
```

Artifacts:

```text
/public/home/xdzs2026_c250/profiles/EXP-008/
```

## CSV Addition

```text
GemmTunableOp_BFloat16_TN,tn_14336_1_5120_ld_5120_5120_14336,Gemm_Rocblas_20849,0.12004
```

Rows tested but not promoted:

| Signature | Decision |
| --- | --- |
| `tn_248320_1_5120` | Default remained best; do not add |
| `tn_5120_1_17408` | Fresh-process timing was worse than default; do not add |
| `tn_5120_1_6144` | Fresh-process timing was worse than default; do not add |
| `tn_14336_{2,4,8}_5120` | Fresh-process timing was worse than default; do not add |

## Microbenchmark Results

Fresh-process timing with tuning disabled:

| Shape `(N,K,M)` | Default mean ms | Tuned mean ms | Decision |
| --- | ---: | ---: | --- |
| `(1,5120,248320)` | 1.9424 | 1.9474 | reject |
| `(1,5120,14336)` | 0.2709 | 0.1579 | keep |
| `(1,17408,5120)` | 0.1863 | 0.1904 | reject |
| `(1,6144,5120)` | 0.0860 | 0.0941 | reject |

Follow-up small-batch probe:

| Shape `(N,K,M)` | Default mean ms | Tuned mean ms | Decision |
| --- | ---: | ---: | --- |
| `(2,5120,14336)` | 0.1553 | 0.1638 | reject |
| `(4,5120,14336)` | 0.1594 | 0.1654 | reject |
| `(8,5120,14336)` | 0.1635 | 0.1693 | reject |

## 性能结果

Compared against EXP-006 CSV before the extra `14336` row:

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | Comparator | 备注 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 4k-8k `all 10` | 16.79 | 4506.19 ms | 47.09 ms | 10/10 | EXP-006 16.26 / 4517.84 / 49.00 | Clear TPOT gain |
| 8k-16k `all 10` | 8.97 | 15573.73 ms | 48.39 ms | 10/10 | EXP-006 high-risk 9.24 / 15585.21 / 50.17 | TPOT gain, throughput sample differs |
| 16k-32k `all 10` | 3.78 | 28589.61 ms | 49.90 ms | 10/10 | EXP-006 3.59 / 28609.38 / 51.70 | TPOT gain |
| 8k-16k `20` | 9.23 | 15569.31 ms | 48.46 ms | 20/20 | EXP-006 9.24 / 15585.21 / 50.17 | High-risk TPOT gain |
| 16k-32k `15` | 3.81 | 28595.38 ms | 49.90 ms | 15/15 | EXP-006 3.59 / 28609.38 / 51.70 | High-risk TPOT gain |

## 精度结果

| 任务类别 | 当前方案 | EXP-006 comparator | 备注 |
| --- | ---: | ---: | --- |
| 问答 | hotpotqa 10: 67.71 | 67.71 | Same |
| 摘要 | gov_report 10: 34.47 | 34.72 | -0.25 abs; about -0.72% relative to local comparator |
| 检索 | retrieval_multi_point 10: 100.00 | 100.00 | Same |
| 聚合 | aggregation_keyword_aggregation 10: 100.00 | 100.00 | Same |

## 结论

- 是否建议保留：provisionally keep. The TPOT improvement is consistent and completion remains 100%. The `gov_report 10` change is below the documented 1% relative accuracy-penalty threshold against the local comparator, but it is a real risk signal and should be rechecked on larger accuracy samples before final submission.
- 是否需要继续 profiling：yes. Even with TPOT near 48-50 ms, absolute output throughput remains far below the stated leaderboard targets, especially 16k-32k.
- 回滚方式：remove the `tn_14336_1_5120` line from `tools/vllm-rocm/tunableop_results0.csv`, leaving EXP-005/EXP-006 rows intact.

## 经验复盘

- 有效做法：Use EXP-007 untuned signatures to target missing decode GEMMs, then promote only rows that win in a fresh process with tuning disabled.
- 无效做法：Do not add `Default` rows or rows whose tuned fresh-process timing is worse than default just because the tuning CSV reports a low candidate timing.
- 风险：GEMM solution changes can slightly alter deterministic text and therefore summarization scores. Treat any nonzero accuracy delta as a validation item even if it is under the penalty threshold.
- 固化判断：Keep in the experiment file. Do not update personal skill.
