# 实验：EXP-006 TunableOp prefill 4096 GEMM rows

- 日期：2026-07-08
- 主协调线程：当前线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`main` / `99d6583`
- 优化方向：在 EXP-005 decode GEMM TunableOp CSV 基础上，增加 prefill/chunk 大小 `N=4096` 的目标 BF16 GEMM rows
- 风险等级：低到中；仍是 PyTorch/ROCm TunableOp runtime GEMM solution selection，不修改 vLLM scheduler、API、模型权重或采样参数
- 改动摘要：向 `tools/vllm-rocm/tunableop_results0.csv` 添加两行 `N=4096,K=5120,M={16384,34816}`，使用 `Gemm_Rocblas_20981`
- 关键代码路径：PyTorch ROCm TunableOp (`torch.cuda.tunable`)；vLLM 通过普通 BF16 linear/GEMM 调用命中 CSV
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。CSV 只选择同精度 GEMM backend solution。
- 是否使用 custom kernel：否
- 是否使用自定义环境变量：沿用 EXP-005 的 `PYTORCH_TUNABLEOP_ENABLED=1`、`PYTORCH_TUNABLEOP_TUNING=0`、`PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv`

## 命令与日志

- Microbenchmark/tuning logs and CSV:

```text
/public/home/xdzs2026_c250/profiles/EXP-006/tunableop_prefill_probe0.csv
```

- Service and validation logs:

```text
/public/home/xdzs2026_c250/profiles/EXP-006/
```

- Representative commands:

```bash
cd /public/home/xdzs2026_c250/testdata
PYTORCH_TUNABLEOP_ENABLED=1 \
PYTORCH_TUNABLEOP_TUNING=1 \
PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/profiles/EXP-006/tunableop_prefill_probe%d.csv \
python3 - <<'PY'
# torch.nn.functional.linear BF16 probe for:
# (N,K,M) = (4096,5120,16384), (4096,5120,34816)
# bounded with max tuning iterations=1 and duration=1 ms
PY
```

```bash
cd /public/home/xdzs2026_c250/testdata
setsid ./start_vllm.sh > /public/home/xdzs2026_c250/profiles/EXP-006/service-prefill4096.log 2>&1 &
./run_throughput.sh 16-32K 15
./run_accuracy.sh hotpotqa 10
./run_accuracy.sh gov_report 10
./run_accuracy.sh retrieval_multi_point 10
./run_accuracy.sh aggregation_keyword_aggregation 10
./run_throughput.sh 4-8K 10
./run_throughput.sh 8-16K 20
```

- Environment recovery during validation:

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

  - Reason: after an interrupted background run, the active shell saw `vllm: command not found` and `python3 -m pip show vllm` reported no package. Force reinstall restored `/usr/local/bin/vllm` and the installed wheel path. Verification from `/public/home/xdzs2026_c250/testdata` confirmed `/usr/local/lib/python3.10/dist-packages/vllm/_rocm_C.abi3.so` and `torch.ops._rocm_C.wvSplitK`.

## CSV Additions

```text
GemmTunableOp_BFloat16_TN,tn_16384_4096_5120_ld_5120_5120_16384,Gemm_Rocblas_20981,1.93696
GemmTunableOp_BFloat16_TN,tn_34816_4096_5120_ld_5120_5120_34816,Gemm_Rocblas_20981,4.09664
```

Fresh-process load check with tuning disabled loaded all eight rows and did not create new entries.

## Microbenchmark Results

| Shape `(N,K,M)` | Default mean ms | Tuned mean ms | Ratio | Tuned solution | Tuning first call |
| --- | ---: | ---: | ---: | --- | ---: |
| `(4096,5120,16384)` | 2.1116 | 1.9801 | 0.938 | `Gemm_Rocblas_20981` | 504.6 s |
| `(4096,5120,34816)` | 4.4012 | 4.1365 | 0.940 | `Gemm_Rocblas_20981` | 1081.7 s |

The microbenchmark shows a small prefill GEMM gain, but tuning cost is very high. These rows must be generated offline and loaded with tuning disabled.

## 性能结果

Compared against EXP-005 high-risk TunableOp decode-only CSV:

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | EXP-005 comparator | 备注 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 4k-8k | 16.26 | 4517.84 ms | 49.00 ms | 10/10 | 16.27 / 4525.62 / 48.93 | Essentially unchanged |
| 8k-16k | 9.24 | 15585.21 ms | 50.17 ms | 20/20 | 9.20 / 15634.13 / 50.29 | Tiny improvement |
| 16k-32k | 3.59 | 28609.38 ms | 51.70 ms | 15/15 | 3.10 / 28702.16 / 51.66 | TTFT tiny improvement; throughput not directly comparable because generated token count differed (`1733` vs `1363`) |

The partial first `8k-16k` attempt was interrupted by goal continuation and left an invalid partial log. The service log showed no vLLM error; the bucket was rerun after reinstalling the wheel.

## 精度结果

| 任务类别 | 当前方案 |
| --- | ---: |
| 问答 | hotpotqa 10: 67.71 |
| 摘要 | gov_report 10: 34.72 |
| 检索 | retrieval_multi_point 10: 100.00 |
| 聚合 | aggregation_keyword_aggregation 10: 100.00 |

These match EXP-005 small-sample accuracy results.

## 结论

- 是否建议保留：可以保留，但收益很小。The two prefill rows are compliant, load cleanly with tuning disabled, and did not regress the four 10-row accuracy checks. They do not materially close the leaderboard gap, especially `16k-32k` target `14.26 tok/s`.
- 是否需要继续 profiling：需要。EXP-006 suggests target GEMM solution selection is mostly solved for the obvious `N=1/2/4/4096` rows, so the next experiment should inspect actual runtime shapes or a different top bottleneck instead of adding many expensive TunableOp rows blindly.
- 已知风险：`N=4096` tuning is extremely slow; never tune inside service runtime. Output-token throughput can be distorted by generated-token count changes at temperature 0 from small numerical differences between GEMM solutions, so use TTFT/TPOT/completion/accuracy as primary stability signals.
- 回滚方式：remove the two `N=4096` rows from `tools/vllm-rocm/tunableop_results0.csv`; keep EXP-005 decode rows. Or disable all TunableOp via `PYTORCH_TUNABLEOP_ENABLED=0`.

## 经验复盘

- 有效做法：Probe a single representative prefill chunk shape before adding broad CSV coverage. Verify `tunable.get_results()` in a fresh process with tuning disabled.
- 无效做法：Do not continue broad prefill tuning without observing actual service GEMM shapes; single-shape tuning took 8-18 minutes per row for only about 6% GEMM microbenchmark gain.
- 踩坑：If validation interruption leaves `vllm` missing from the active Python environment, force reinstall the built wheel before restarting service. Verify from `/public/home/xdzs2026_c250/testdata`, not the source tree, because source-tree imports shadow installed wheel compiled extensions.
- 固化判断：Keep this experience in the experiment file. The runbook already records the force reinstall and isolated background service guidance. Do not update the personal skill.
