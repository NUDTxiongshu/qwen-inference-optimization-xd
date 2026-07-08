# 实验：EXP-012 TunableOp decode down-projection small batches

- 日期：2026-07-08
- 分支或提交：`main` / `99d6583`
- 优化方向：调优 EXP-007 记录的 decode down-projection GEMM rows: `K={6144,17408}`, `M=5120`, `N={2,4,8}`
- 风险等级：microbenchmark-only；未修改 repo runtime CSV
- 合规判断：未修改模型、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或采样参数；只做离线 TunableOp probe

## 命令与日志

Artifacts:

```text
/public/home/xdzs2026_c250/profiles/EXP-012/tunableop_decode_downproj_results0.csv
```

Representative command:

```bash
cd /public/home/xdzs2026_c250/testdata
PYTORCH_TUNABLEOP_ENABLED=1 \
PYTORCH_TUNABLEOP_TUNING=1 \
PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/profiles/EXP-012/tunableop_decode_downproj_results%d.csv \
python3 - <<'PY'
# Tune (N,K,M) in N={2,4,8}, K={6144,17408}, M=5120
# max tuning iterations=4, duration=3 ms
PY
```

## Results

Fresh-process timing:

| Shape `(N,K,M)` | Tuned mean ms | Default mean ms | Decision |
| --- | ---: | ---: | --- |
| `(2,17408,5120)` | 0.1937 | 0.1944 | reject; noise-level |
| `(4,17408,5120)` | 0.1942 | 0.1937 | reject |
| `(8,17408,5120)` | 0.1964 | 0.1995 | reject; small and likely graph-capture shape |
| `(2,6144,5120)` | 0.0925 | 0.0954 | reject; small absolute gain |
| `(4,6144,5120)` | 0.0985 | 0.0984 | reject |
| `(8,6144,5120)` | 0.0964 | 0.1051 | reject; likely graph-capture shape, small absolute gain |

## 结论

- 是否建议保留：no. No row has enough fresh-process and likely-service impact to justify adding numerical surface area.
- 是否已回滚：no repo runtime row was added.
- 下一步：do not spend more time on TunableOp down-projection rows unless new profiling shows these rows dominate.

## 经验复盘

- 有效做法：Fresh-process check prevented adding rows that looked good in tuning metadata but were noise-level or worse in actual timing.
- 固化判断：Keep in experiment file only. No guide or skill update.
