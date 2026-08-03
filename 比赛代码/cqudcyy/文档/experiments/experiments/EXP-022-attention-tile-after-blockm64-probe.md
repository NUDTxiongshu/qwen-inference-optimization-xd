# 实验：EXP-022 attention-tile-after-blockm64-probe

- 日期：2026-07-08
- 分支或提交：`main` / `99d6583`
- 风险等级：microbenchmark-only
- 改动摘要：无源码改动；在 EXP-017 retained `BLOCK_M=64` 条件下重新比较 `kernel_unified_attention_2d` 的 `TILE_SIZE`。
- 关键代码路径：`vllm/v1/attention/ops/triton_unified_attention.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。
- 是否使用 custom kernel：使用仓库已有 Triton attention kernel；未新增第三方 kernel。
- 是否使用自定义环境变量：否。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-016 的 `TILE_SIZE` probe 固定 `BLOCK_M=16`；EXP-017 后实际 retained path 使用 `BLOCK_M=64`。需要确认 `BLOCK_M=64` 下最佳 tile size 是否仍为 16。

## 结果

Standalone Qwen3.5 full-attention prefill shape：`num_query_heads=24`、`num_kv_heads=4`、`head_size=256`、`block_size=16`、single sequence、`BLOCK_M=64`。

| N tokens | TILE_SIZE | steady ms samples | avg ms | 判断 |
| ---: | ---: | --- | ---: | --- |
| 7574 | 8 | 980.04, 980.19, 979.72, 982.94 | 980.72 | 严重回归 |
| 7574 | 16 | 15.16, 15.06, 15.07, 15.14 | 15.11 | 最快 |
| 7574 | 32 | 35.92, 35.47, 35.76, 35.70 | 35.71 | 慢约 2.4x |
| 7574 | 64 | error |  | shared memory 超限 |
| 13962 | 8 | 3294.42, 3293.16, 3286.12, 3293.57 | 3291.82 | 严重回归 |
| 13962 | 16 | 49.15, 48.95, 49.16, 49.06 | 49.08 | 最快 |
| 13962 | 32 | 120.47, 120.68, 121.44, 120.82 | 120.85 | 慢约 2.5x |
| 13962 | 64 | error |  | shared memory 超限 |
| 20574 | 8 | 7114.63, 7105.13, 7112.97, 7108.93 | 7110.41 | 严重回归 |
| 20574 | 16 | 104.70, 104.58, 104.55, 104.81 | 104.66 | 最快 |
| 20574 | 32 | 262.24, 261.06, 262.42, 262.06 | 261.95 | 慢约 2.5x |
| 20574 | 64 | error |  | shared memory 超限 |

`TILE_SIZE=64` error:

```text
OutOfResources: shared memory, Required: 73728, Hardware limit: 65536
```

## 结论

- 是否建议改代码：否。
- EXP-015/017 retained `TILE_SIZE=16` remains best after `BLOCK_M=64`.
- No further tile-size source change is justified by this probe.

## 回滚方式

无源码改动，无需回滚。

## 经验复盘

- 有效做法：retested tile size after changing the interacting `BLOCK_M` parameter.
- 无效做法：assuming tile32 might recover after `BLOCK_M=64`; it remains much slower.
- 环境事实：For this gfx936 Qwen full-attention prefill shape, `BLOCK_M=64` + `TILE_SIZE=16` is still the best tested pair.
- 测试成本：约 89 秒 standalone probe，无服务启动或 benchmark。
- 固化判断：保留在 EXP-022；暂不更新长期 guide 或个人 skill。
