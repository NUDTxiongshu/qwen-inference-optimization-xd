# 实验：EXP-010 gov_report A/B for extra 14336 row

- 日期：2026-07-08
- 分支或提交：`main` / `99d6583`
- 优化方向：验证 EXP-008 extra `tn_14336_1_5120` TunableOp row 是否导致 `gov_report` 精度下降
- 风险等级：accuracy A/B validation；无源码改动
- 合规判断：未修改模型、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或采样参数；只切换 TunableOp CSV 文件

## 背景

EXP-008 `gov_report 10` 从 EXP-006 的 `34.72` 变为 `34.47`。差值约为本地小样本 comparator 的 `0.72%`，低于规则中 `Delta <= 1.0%` 的 no-penalty 区间，但需要确认是否由 extra `14336` row 引起。

## 命令与日志

Current candidate CSV:

```bash
cd /public/home/xdzs2026_c250/testdata
setsid ./start_vllm.sh > /public/home/xdzs2026_c250/profiles/EXP-010/service-current-extra14336.log 2>&1 &
./run_accuracy.sh gov_report 20
```

Control CSV without the extra row:

```bash
awk 'index($0,"tn_14336_1_5120_ld_5120_5120_14336")==0 {print}' \
  /public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results0.csv \
  > /public/home/xdzs2026_c250/profiles/EXP-010/tunableop-no-extra14336-results0.csv

PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/profiles/EXP-010/tunableop-no-extra14336-results%d.csv \
setsid ./start_vllm.sh > /public/home/xdzs2026_c250/profiles/EXP-010/service-control-no-extra14336.log 2>&1 &
./run_accuracy.sh gov_report 20
```

Artifacts:

```text
/public/home/xdzs2026_c250/profiles/EXP-010/
```

## 精度结果

| Variant | gov_report rows | Score |
| --- | ---: | ---: |
| Current CSV with `tn_14336_1_5120` | 20 | 32.86 |
| Control CSV without `tn_14336_1_5120` | 20 | 32.86 |

## 结论

- 是否建议保留 extra row：yes. The larger focused A/B check shows identical `gov_report 20` scores with and without the row, so the earlier `gov_report 10` difference was not attributable to this TunableOp solution row.
- 是否需要继续验证：before final submission, still run broader accuracy because all local checks remain small samples. For current iterative work, EXP-008 row is cleared enough to keep.
- 回滚方式：remove `GemmTunableOp_BFloat16_TN,tn_14336_1_5120_ld_5120_5120_14336,Gemm_Rocblas_20849,0.12004` from `tools/vllm-rocm/tunableop_results0.csv`.

## 经验复盘

- 有效做法：Use an alternate `PYTORCH_TUNABLEOP_FILENAME` control CSV instead of editing the repo file during A/B validation.
- 踩坑：Small `gov_report 10` samples can move by a few tenths of ROUGE-L even when the TunableOp row is not causal.
- 固化判断：Keep in experiment file. No guide or skill update needed.
