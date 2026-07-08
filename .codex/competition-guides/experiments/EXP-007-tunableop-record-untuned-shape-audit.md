# 实验：EXP-007 TunableOp record-untuned shape audit

- 日期：2026-07-08
- 分支或提交：`main` / `99d6583`
- 优化方向：审计服务实际触发但 CSV 未覆盖的 PyTorch TunableOp GEMM signatures
- 风险等级：只读/审计；`PYTORCH_TUNABLEOP_RECORD_UNTUNED=1` 明显降低 TPOT，不是候选运行模式
- 改动摘要：无代码或 CSV 改动；生成并保存 untuned GEMM signature list
- 合规判断：未修改模型、API、benchmark、scheduler 或采样参数；只记录本地运行时 GEMM signatures

## 命令与日志

```bash
cd /public/home/xdzs2026_c250/testdata
PYTORCH_TUNABLEOP_RECORD_UNTUNED=1 \
setsid ./start_vllm.sh > /public/home/xdzs2026_c250/profiles/EXP-007/service-record-untuned.log 2>&1 &
./run_throughput.sh all 1
```

Artifacts:

```text
/public/home/xdzs2026_c250/profiles/EXP-007/service-record-untuned.log
/public/home/xdzs2026_c250/profiles/EXP-007/throughput-all-1-record-untuned.log
/public/home/xdzs2026_c250/profiles/EXP-007/tunableop_untuned0.csv
```

## 结果

- `tunableop_untuned0.csv` contained 147 signatures.
- 8 signatures were already in the active repo CSV; 139 were missing.
- `RECORD_UNTUNED=1` caused TPOT to fall back near no-Tunable levels in the `all 1` smoke (`TPOT P99` about 69-71 ms), so it must not be enabled in normal validation or final evaluation.
- A standalone reproduction with `PYTORCH_TUNABLEOP_RECORD_UNTUNED=1` showed `tunable.get_results()` length `0` even with `PYTORCH_TUNABLEOP_FILENAME` set, explaining why already-tuned rows were recorded too. Treat this mode as shape collection only.

Notable missing decode signatures:

```text
GemmTunableOp_BFloat16_TN,tn_248320_1_5120_ld_5120_5120_248320
GemmTunableOp_BFloat16_TN,tn_14336_1_5120_ld_5120_5120_14336
GemmTunableOp_BFloat16_TN,tn_5120_1_17408_ld_17408_17408_5120
GemmTunableOp_BFloat16_TN,tn_5120_1_6144_ld_6144_6144_5120
GemmTunableOp_BFloat16_TN,tn_96_1_5120_ld_5120_5120_96
```

Default microbenchmark costs for these missing `N=1` rows:

| Shape `(N,K,M)` | Default mean ms | Comment |
| --- | ---: | --- |
| `(1,5120,96)` | 0.0710 | Tiny |
| `(1,6144,5120)` | 0.0869 | Small |
| `(1,17408,5120)` | 0.1866 | Moderate |
| `(1,5120,14336)` | 0.2726 | Promising |
| `(1,5120,248320)` | 1.9403 | Expensive lm_head but tuning found Default best in EXP-008 |

## 结论

- 是否建议合并：No runtime change from this audit.
- 下一步：Tune the promising missing decode rows offline, especially `tn_14336_1_5120`. Do not broadly tune all 139 rows; many are prefill/cudagraph capture sizes or small projections and tuning cost can be high.
- 回滚方式：delete `/public/home/xdzs2026_c250/profiles/EXP-007/tunableop_untuned0.csv`; no repo behavior changed.

## 经验复盘

- 有效做法：Use `RECORD_UNTUNED=1` only in a cheap service smoke to discover real GEMM signatures.
- 踩坑：Audit mode can prevent result CSV loading or at least record already-covered rows. Always subtract the active CSV before treating entries as missing.
- 固化判断：Keep this in the experiment file. A runbook note may be useful later, but do not add `RECORD_UNTUNED=1` to normal service guidance.
