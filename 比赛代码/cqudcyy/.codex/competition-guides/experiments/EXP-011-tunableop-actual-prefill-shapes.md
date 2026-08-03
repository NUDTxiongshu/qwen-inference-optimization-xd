# 实验：EXP-011 TunableOp actual prefill shapes

- 日期：2026-07-08
- 分支或提交：`main` / `99d6583`
- 优化方向：基于 EXP-007 untuned audit，调优实际服务中出现的 prefill GEMM shapes `N={1685,3489}`, `K=5120`, `M={16384,34816}`
- 风险等级：低到中；PyTorch/ROCm GEMM solution selection only
- 改动摘要：临时向 `tools/vllm-rocm/tunableop_results0.csv` 添加三条 actual-prefill rows 后验证；因服务级收益不可测，已回滚这些 rows
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换

## 命令与日志

Microbenchmark/tuning artifacts:

```text
/public/home/xdzs2026_c250/profiles/EXP-011/tunableop_actual_prefill_results0.csv
```

Validation artifacts:

```text
/public/home/xdzs2026_c250/profiles/EXP-011/service-actual-prefill.log
/public/home/xdzs2026_c250/profiles/EXP-011/throughput-all-10-actual-prefill.log
```

Representative commands:

```bash
cd /public/home/xdzs2026_c250/testdata
PYTORCH_TUNABLEOP_ENABLED=1 \
PYTORCH_TUNABLEOP_TUNING=1 \
PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/profiles/EXP-011/tunableop_actual_prefill_results%d.csv \
python3 - <<'PY'
# Tune actual prefill shapes with max tuning iterations=1 and duration=1 ms
PY
```

```bash
setsid ./start_vllm.sh > /public/home/xdzs2026_c250/profiles/EXP-011/service-actual-prefill.log 2>&1 &
./run_throughput.sh all 10
```

## Microbenchmark Results

Default timings:

| Shape `(N,K,M)` | Default mean ms | Default min ms |
| --- | ---: | ---: |
| `(1685,5120,16384)` | 0.9463 | 0.9402 |
| `(1685,5120,34816)` | 1.9553 | 1.9242 |
| `(3489,5120,16384)` | 1.9278 | 1.9144 |
| `(3489,5120,34816)` | 3.8075 | 3.7554 |

Fresh-process tuned vs default:

| Shape `(N,K,M)` | Tuned mean ms | Fresh default mean ms | Decision |
| --- | ---: | ---: | --- |
| `(1685,5120,34816)` | 1.8234 | 1.9278 | service-tested then rollback |
| `(3489,5120,34816)` | 3.4720 | 3.7895 | service-tested then rollback |
| `(1685,5120,16384)` | 0.9336 | 0.9417 | not promoted; gain too small |
| `(3489,5120,16384)` | 1.7725 | 1.8887 | service-tested then rollback |

All winning rows used `Gemm_Rocblas_20981`.

## 性能结果

Temporary promoted rows:

```text
GemmTunableOp_BFloat16_TN,tn_34816_1685_5120_ld_5120_5120_34816,Gemm_Rocblas_20981,1.76848
GemmTunableOp_BFloat16_TN,tn_16384_3489_5120_ld_5120_5120_16384,Gemm_Rocblas_20981,1.7288
GemmTunableOp_BFloat16_TN,tn_34816_3489_5120_ld_5120_5120_34816,Gemm_Rocblas_20981,3.40048
```

`./run_throughput.sh all 10` with these rows:

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | EXP-008 comparator |
| --- | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 16.78 | 4505.71 ms | 47.15 ms | 10/10 | 16.79 / 4506.19 / 47.09 |
| 8k-16k | 8.97 | 15577.81 ms | 48.45 ms | 10/10 | 8.97 / 15573.73 / 48.39 |
| 16k-32k | 3.78 | 28594.15 ms | 49.87 ms | 10/10 | 3.78 / 28589.61 / 49.90 |

Service-level TTFT/TPOT was essentially unchanged. The rows were rolled back.

## 结论

- 是否建议保留：no. Microbenchmark gains did not translate to service-level throughput or TTFT improvement on `all 10`.
- 是否已回滚：yes. Removed the three actual-prefill rows from `tools/vllm-rocm/tunableop_results0.csv`.
- 回滚方式：already performed; keep the CSV at the EXP-008 validated row set.

## 经验复盘

- 有效做法：Use service-level validation before keeping prefill rows. Standalone GEMM wins may be hidden by chunking, graph capture, other kernels, or request composition.
- 无效做法：Do not add prefill rows solely from microbenchmarks when `all 10` TTFT does not move.
- 固化判断：Keep in experiment file. No guide or skill update needed.
