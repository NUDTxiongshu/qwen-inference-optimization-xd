# 实验：EXP-068 query-head-major paged prefill probe

- 日期：2026-07-10
- 分支：`codex/attention-qhead-major-exp068`
- 风险等级：standalone microbenchmark-only
- 改动：新增 `tools/experiments/exp068_query_head_major_paged_prefill_probe.py`，不修改 vLLM runtime、metadata、启动脚本或评测脚本。
- 合规判断：只使用随机 BF16 Q/K/V、paged KV cache 和物理非连续 block table；未使用权重、测试集、预缓存、量化、模型语义或 scheduler 改动。

## 假设

将当前 prefill `(q_block, kv_head)` 的 64 rows（约 10 token x 6 GQA query heads）重排为 `(64-token q_block, query_head)`。候选通过 `query_head // 6` 选择 KV head，维持单一 online softmax，并将完全可见 context prefix 与保留 causal mask 的 diagonal tail 分开，避免 EXP-065 的 K 维分段 workspace/reduce 路径。

## 运行方式

每次 launch 都复用预分配 output、同一 paged KV 和同一 block table。五段连续 chunk fixture：

```text
(context_len, q_len) =
(0,4096), (4096,4096), (8192,4096), (12288,4096), (16384,3489)
```

逻辑块被随机映射到 `2 * randperm(logical_blocks)` 的偶数物理页，确保相邻逻辑页不连续。baseline 是现有 `kernel_unified_attention_2d` 的 `BLOCK_M=64,TILE_SIZE=16`；候选和 baseline 共用所有输入。

命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc-exp068
PYTHONPATH=/public/home/xdzs2026_c250/vllm_cscc \
python3 tools/experiments/exp068_query_head_major_paged_prefill_probe.py \
  --warmup 1 --iters 2
```

`PYTHONPATH` 仅用于本次 standalone 从主工作树读取同一 HEAD 的 Python source，因为新 worktree 初始化期间其 checkout 尚未完整；不用于服务或评测。日志：

```text
/public/home/xdzs2026_c250/profiles/EXP-068-query-head-major-paged-prefill/probe_w1_i2.log
```

## Correctness

- 非对齐边界 `context=4103,q=97`：通过，`max_abs=0`、`mean_abs=0`。
- 全部五段 chunk：通过，均为 `max_abs=0`、`mean_abs=0`。

## 性能结果

| Context | q_len | Baseline ms | Candidate ms | Candidate 相对变化 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 4096 | 4.9480 | 15.2057 | -207.31% |
| 4096 | 4096 | 13.5682 | 21.4884 | -58.37% |
| 8192 | 4096 | 22.2207 | 27.1994 | -22.41% |
| 12288 | 4096 | 30.8380 | 35.5224 | -15.19% |
| 16384 | 3489 | 33.3873 | 35.2438 | -5.56% |
| 五段累计 | - | 104.9622 | 134.6597 | -28.29% |

## 结论

- 不进入 runtime source patch、build/install、服务 smoke、throughput 或 accuracy。
- 候选未通过准入门槛：长 context 未快 10%，累计未快 8%，短 context 回归远超 2%。
- 该设计应硬拒绝。原因与预判一致：将一个 KV-head program 内六个 query heads 的 K/V tile 片上复用拆为六次加载；消除 prefix causal comparison 不能抵消长 context 的额外 KV 流量。
- 不应把本路线改写为不同的 `BLOCK_M/TILE_SIZE` sweep、旧 3D segmented softmax 或全局 backend replacement 后重新提交。

## 经验复盘

先用真实 GQA 和物理非连续 page table 的 cumulative chunk A/B，能在不改服务的前提下快速排除表面上合理但破坏 KV 复用的重排。该经验保留在本实验记录和索引，不更新长期 guide 或 skill。
