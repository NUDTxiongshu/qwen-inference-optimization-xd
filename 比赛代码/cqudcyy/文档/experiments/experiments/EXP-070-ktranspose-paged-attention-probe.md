# 实验：EXP-070 K-only transpose paged attention probe

- 日期：2026-07-10
- 分支：`codex/attention-qhead-major-exp068`
- 风险等级：standalone microbenchmark-only
- 改动：新增 `tools/experiments/exp070_ktranspose_paged_attention_probe.py`；未修改 runtime、KV metadata、启动脚本或评测脚本。
- 合规判断：随机 BF16 Q/K/V、预分配 output、随机非连续 physical block table；没有权重变换、持久化 cache、数据集、模型语义或 scheduler 改动。

## 假设

当前 `kernel_unified_attention_2d` 的 K stride 为 runtime ABI。测试同一逻辑 K 值的两种物理页内布局：baseline `[page,token,kv_head,dim]` 和 K-only transpose `[page,kv_head,dim,token]`；V 保持不变。目标是判断 K 的 token/dim 地址重排是否减少随机分页长 context 的实际 kernel 时间，先于更昂贵的 PMC 或 runtime layout 改造。

## 形状与正确性

主形状为 `context=16384,q_len=3489,seq_len=19873`，使用 1243 个逻辑 page 映射到 `2 * randperm(1243)` 的物理 page。实际传入原 kernel 的 K strides：

```text
baseline:              (16384, 1024, 256, 1)
K-only transposed ABI: (16384, 1, 4096, 16)
```

两种 layout 的输出 exact equal：`max_abs=0`、`mean_abs=0`。

## 性能

12 warmup、30 event-timed iterations，计时范围仅包含预分配 output 的 kernel launch：

| Layout | Median ms | Min ms | Max ms | 相对 baseline |
| --- | ---: | ---: | ---: | ---: |
| baseline K | 33.3683 | 33.2462 | 33.5800 | 1.00x |
| K-only transpose | 54.4853 | 54.3469 | 54.6379 | -63.28% |

日志：

```text
/public/home/xdzs2026_c250/profiles/EXP-070-attention2d-ktranspose-pmc/probe_16384_3489_w12_i30.log
```

## 结论

- 不运行 hipprof/rocprof PMC、不进入 runtime layout 改造、不 build/install、不启动服务或 benchmark。
- K-only transpose 在真实非连续 page fixture 中显著回归，不能以“可能降低 K transaction”为由继续投资。
- 不应把它变形为单独的 stride、tile、stage sweep 后重试。只有同时改变 K/V data movement、并有不同于本实验的明确 transaction 证据时，才可重新准入。

## 经验复盘

即使 K stride 是 runtime ABI，页内 token/dimension 转置仍可能破坏当前 `tl.dot` 的连续 dim 向量加载和编译器路径。必须先用 exact logical-K A/B 排除，再讨论昂贵的 KV layout 迁移。
