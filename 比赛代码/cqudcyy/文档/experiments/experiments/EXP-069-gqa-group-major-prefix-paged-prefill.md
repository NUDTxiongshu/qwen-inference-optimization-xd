# 实验：EXP-069 GQA-group-major prefix/tail paged prefill probe

- 日期：2026-07-10
- 分支：`codex/attention-qhead-major-exp068`
- 风险等级：standalone microbenchmark-only
- 改动：新增 `tools/experiments/exp069_gqa_group_major_prefix_probe.py`，未修改 runtime、metadata、启动脚本或评测脚本。
- 合规判断：仅使用随机 BF16 paged KV、随机非连续 physical page table 和预分配 output；未改变模型、请求、scheduler、评测数据或结果口径。

## 假设

EXP-068 已拒绝拆分 GQA query head 的做法。本实验保留当前 `(q_block, kv_head)` grid、64 rows、6-head K/V tile 复用、分页 table 和 online softmax；仅把每个 q-block 的循环拆为：所有行都可见的 full-prefix（不构造 causal predicate）和 partial-prefix/diagonal tail（保留完整 mask）。这不是 launch-meta sweep、3D segmented softmax、direct-context 或全局 backend replacement。

## 结果

与 EXP-068 完全相同的非连续 page table 和五段 chunk 运行：

```text
(0,4096), (4096,4096), (8192,4096), (12288,4096), (16384,3489)
```

所有输出相对现有 `kernel_unified_attention_2d` 都 exact equal（`max_abs=0`）。

| Context | q_len | Baseline ms | Candidate ms | Candidate 相对变化 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 4096 | 4.9239 | 11.2556 | -128.59% |
| 4096 | 4096 | 13.5384 | 18.6315 | -37.62% |
| 8192 | 4096 | 22.2351 | 26.2282 | -17.96% |
| 12288 | 4096 | 30.8449 | 34.1126 | -10.59% |
| 16384 | 3489 | 33.4280 | 34.9118 | -4.44% |
| 五段累计 | - | 104.9703 | 125.1397 | -19.21% |

日志：

```text
/public/home/xdzs2026_c250/profiles/EXP-069-gqa-group-major-prefix/probe_w1_i2.log
```

## 结论

- 不进入 runtime、build/install、服务 smoke、throughput 或 accuracy。
- 显式 prefix/tail 两段循环的 code generation/control overhead 大于省去 causal predicate 的收益；最长 context 仍慢 4.44%，累计慢 19.21%。
- 不要把这一路线改写成简单 `BLOCK_M/TILE_SIZE/num_stages` sweep 后重试。后续 attention 只有出现能减少 K/V transaction 或显式跨 head tile 共享的不同方案时才可重开。

## 经验复盘

对于带 GQA reuse 的 paged attention，保持原 grid 还不够；必须以真实 chunk cumulative cost 判断拆循环是否值得。此实验只保留台账，不更新长期 guide 或 skill。
