# 实验：EXP-061 attention 2D launch sweep

- 日期：2026-07-09
- 主协调线程：当前 Codex goal 线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行 standalone probe
- 分支或提交：当前工作树，未修改 vLLM runtime 源码
- 优化方向：Triton unified attention 2D prefill launch 参数
- 风险等级：standalone microbenchmark-only
- 改动摘要：新增 `tools/experiments/exp061_attention_2d_launch_sweep.py`，直接调用 `kernel_unified_attention_2d`，对 Qwen3.5 full-attention prefill-like 随机张量 sweep `BLOCK_M/TILE_SIZE`。未修改服务源码、启动脚本或 benchmark。
- 关键代码路径：`vllm/v1/attention/ops/triton_unified_attention.py`（只读）、`tools/experiments/exp061_attention_2d_launch_sweep.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。本实验只用随机张量做 kernel launch 参数探测。
- 是否使用 custom kernel：否；使用仓库已有 Triton unified attention kernel。
- 是否使用自定义环境变量：否。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-058 显示 16-32K 分档 segment 中 `attention_2d` 占约 28.27%，是除 GEMM 以外仍有潜在 ROI 的长上下文热点。EXP-059 的 inactive-row mask 没有服务级收益。本轮只验证更粗粒度的 `BLOCK_M/TILE_SIZE` launch 参数是否存在 standalone 明显收益；若没有，不进入源码 patch 和服务验证。

## 命令与日志

无源码构建和 wheel 安装。运行前 `hy-smi` 显示 VRAM 0%，无 vLLM/EngineCore/benchmark/hipprof 残留。

新增 probe：

```text
tools/experiments/exp061_attention_2d_launch_sweep.py
```

第一轮：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python3 tools/experiments/exp061_attention_2d_launch_sweep.py \
  --warm 3 --iters 5 \
  --lengths 13962,20574 \
  --configs 64x16,64x32,32x16
```

第二轮：

```bash
python3 tools/experiments/exp061_attention_2d_launch_sweep.py \
  --warm 2 --iters 4 \
  --lengths 13962,20574 \
  --configs 64x16,64x8,128x16
```

运行时出现：

```text
WARNING ... Failed to import from vllm._C with ModuleNotFoundError("No module named 'vllm._C'")
```

该 warning 来自从源码树直接 import vLLM 的 lightweight probe，不影响本轮直接调用 Python/Triton attention kernel；本轮没有验证 installed wheel。

## Correctness

用 `n=257` 对候选输出与 baseline `64x16` 输出做对比：

| Config | ok | max_abs | mean_abs |
| --- | --- | ---: | ---: |
| `64x16` | True | 0.000000 | 0.000000 |
| `64x32` | True | 0.007812 | 0.000053 |
| `32x16` | True | 0.000000 | 0.000000 |
| `64x8` | True | 0.007812 | 0.000046 |
| `128x16` | True | 0.000000 | 0.000000 |

## 性能结果

第一轮：

| Config | n_tokens | mean_ms | median_ms | min_ms | max_ms | 相对 baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `64x16` | 13962 | 49.8437 | 49.8480 | 49.7024 | 49.9718 | 1.00x |
| `64x32` | 13962 | 121.3862 | 121.3687 | 121.0761 | 121.7636 | 2.44x slower |
| `32x16` | 13962 | 80.8986 | 80.8939 | 80.8524 | 80.9393 | 1.62x slower |
| `64x16` | 20574 | 106.5423 | 106.5406 | 106.4231 | 106.6342 | 1.00x |
| `64x32` | 20574 | 261.9847 | 261.6600 | 261.5198 | 262.6069 | 2.46x slower |
| `32x16` | 20574 | 173.7090 | 173.6570 | 173.6204 | 173.8580 | 1.63x slower |

第二轮：

| Config | n_tokens | mean_ms | median_ms | min_ms | max_ms | 相对 baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `64x16` | 13962 | 49.9180 | 49.9110 | 49.8475 | 50.0027 | 1.00x |
| `64x8` | 13962 | 3293.6397 | 3292.9969 | 3291.6216 | 3296.9434 | 66.0x slower |
| `128x16` | 13962 | 97.6779 | 97.7241 | 97.1613 | 98.1023 | 1.96x slower |
| `64x16` | 20574 | 106.6127 | 106.6060 | 106.4501 | 106.7887 | 1.00x |
| `64x8` | 20574 | 7110.7604 | 7110.1072 | 7106.5659 | 7116.2612 | 66.7x slower |
| `128x16` | 20574 | 209.5654 | 209.4447 | 209.3558 | 210.0166 | 1.97x slower |

## 精度结果

未运行 accuracy。原因：standalone launch 参数候选全部明显慢于 baseline，没有进入源码 patch 或服务验证。

## 结论

- 是否建议合并：不建议；没有源码候选。
- 是否需要继续 profiling：仅有新的实现思路时再继续 attention；简单 `BLOCK_M/TILE_SIZE` sweep 已无价值。
- 已知风险：standalone 随机张量 microbench 不能直接代表服务级收益，但所有候选均大幅慢于 baseline，足以拒绝本轮参数。
- 回滚方式：删除 `tools/experiments/exp061_attention_2d_launch_sweep.py` 和本记录；未改 vLLM runtime 源码，无需重建 wheel。

## 经验复盘

- 有效做法：直接调用 2D Triton kernel，可以在不重建、不启动服务的情况下快速排除 launch 参数候选。
- 无效做法：把 `TILE_SIZE` 调到 32、把 `BLOCK_M` 降到 32 或升到 128；这些都明显慢于当前 `64x16`。`TILE_SIZE=8` 极慢，不应重试。
- 踩坑：从源码树 import vLLM 会触发 `vllm._C` warning；standalone probe 只适合 kernel microbench，不代表 installed wheel 验证。
- 环境事实：BW/gfx936 上 Qwen3.5 prefill-like `kernel_unified_attention_2d` 当前 `BLOCK_M=64,TILE_SIZE=16` 明显优于测试过的相邻 launch 参数。
- 测试成本：约 2 分钟 DCU 时间，无服务启动、无构建安装。
- 下一步建议：不要重复简单 attention launch sweep；若继续 attention，应考虑更实质的算法/内存访问改变，并先给出 standalone 明显收益。若继续 GEMM，应转向 graph/submodule attribution 或 native custom GEMM，而不是 TunableOp CSV 扩展。
- 固化判断：进入单次实验记录并更新 `experiments/INDEX.md`；不更新长期指南；未达到更新 personal skill 的门槛。
