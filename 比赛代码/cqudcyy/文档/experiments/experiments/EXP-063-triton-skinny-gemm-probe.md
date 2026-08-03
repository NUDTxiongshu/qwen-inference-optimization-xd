# 实验：EXP-063 Triton skinny GEMM probe

- 日期：2026-07-09
- 主协调线程：当前 Codex goal 线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行 standalone probe
- 分支或提交：当前工作树，未修改 vLLM runtime 源码
- 优化方向：gfx936/BW200 custom GEMM feasibility for small-N BF16 TN shapes
- 风险等级：standalone microbenchmark-only
- 改动摘要：新增 `tools/experiments/exp063_triton_skinny_gemm_probe.py`，实现一个简单 `tl.dot` BF16 skinny GEMM kernel，测试 `x[N,K] @ w[M,K].T` 的 small-N target shapes，并与当前 TunableOp/rocBLAS baseline 对比。
- 关键代码路径：`tools/experiments/exp063_triton_skinny_gemm_probe.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。本实验只用随机张量做 isolated kernel feasibility。
- 是否使用 custom kernel：仅 standalone Triton prototype，未接入服务。
- 是否使用自定义环境变量：baseline timing 使用当前候选 TunableOp CSV 环境：`PYTORCH_TUNABLEOP_ENABLED=1`、`PYTORCH_TUNABLEOP_TUNING=0`、`PYTORCH_TUNABLEOP_FILENAME=tools/vllm-rocm/tunableop_results%d.csv`。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-062 显示 `MT32x16x4` replay 主要集中在 MLP gate_up/down small-N 链路。TunableOp CSV 扩展已经收口，但如果一个简单 native/Triton skinny GEMM 能在 isolated microbench 上明显快于 rocBLAS/TunableOp baseline，才值得进入更复杂的 custom kernel 或 guarded service integration。

## 命令与日志

无源码构建和 wheel 安装。运行前 `hy-smi` 显示 VRAM 0%，无 vLLM/EngineCore/benchmark/hipprof 残留。

第一轮：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
mkdir -p /public/home/xdzs2026_c250/profiles/EXP-063-triton-skinny-gemm-probe
PYTORCH_TUNABLEOP_ENABLED=1 \
PYTORCH_TUNABLEOP_TUNING=0 \
PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv \
python3 tools/experiments/exp063_triton_skinny_gemm_probe.py \
  --warm 4 --iters 8 \
  --shapes 1x5120x34816,4x5120x34816,1x17408x5120 \
  --configs 128x64,128x128,256x64 \
  | tee /public/home/xdzs2026_c250/profiles/EXP-063-triton-skinny-gemm-probe/summary.log
```

补测：

```bash
PYTORCH_TUNABLEOP_ENABLED=1 \
PYTORCH_TUNABLEOP_TUNING=0 \
PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv \
python3 tools/experiments/exp063_triton_skinny_gemm_probe.py \
  --warm 3 --iters 6 \
  --shapes 1x5120x16384,4x5120x16384 \
  --configs 256x64 \
  | tee /public/home/xdzs2026_c250/profiles/EXP-063-triton-skinny-gemm-probe/summary-16384.log
```

日志：

```text
/public/home/xdzs2026_c250/profiles/EXP-063-triton-skinny-gemm-probe/summary.log
/public/home/xdzs2026_c250/profiles/EXP-063-triton-skinny-gemm-probe/summary-16384.log
```

## Correctness

所有 Triton candidate 与 `torch.mm(x, w.t())` BF16 baseline 在 `atol=5e-2, rtol=5e-2` 下 `ok=True`。部分 shape 的 `max_abs` 为 `0.25-1.0`，但 `mean_abs` 约 `1e-5` 到 `5e-5`，属于 BF16 accumulation/order 差异；由于性能明显落后，没有进入更严格 correctness 或服务验证。

## 性能结果

| Shape `(N,K,M)` | Baseline mean ms | Best Triton config | Best Triton mean ms | 结论 |
| --- | ---: | --- | ---: | --- |
| `(1,5120,34816)` | 0.3170 | `256x64` | 0.8058 | 约 2.54x slower |
| `(4,5120,34816)` | 0.3329 | `256x64` | 1.3021 | 约 3.91x slower |
| `(1,17408,5120)` | 0.1909 | `128x128` | 1.0633 | 约 5.57x slower |
| `(1,5120,16384)` | 0.1803 | `256x64` | 0.4506 | 约 2.50x slower |
| `(4,5120,16384)` | 0.1793 | `256x64` | 0.9551 | 约 5.33x slower |

更慢的候选示例：

- `(1,5120,34816)` `128x64`：1.1676 ms；`128x128`：1.2417 ms。
- `(4,5120,34816)` `128x128`：3.1712 ms。
- `(1,17408,5120)` `256x64`：1.3792 ms。

## 精度结果

未运行 accuracy。原因：standalone candidate 全部明显慢于 baseline，没有进入源码 patch 或服务验证。

## 结论

- 是否建议合并：不建议；没有 runtime 候选。
- 是否需要继续 profiling：不需要继续简单 Triton `tl.dot` skinny GEMM；如果继续 custom GEMM，需要更接近 Tensile/MFMA 的 native kernel 设计，而不是这个通用 Triton prototype。
- 已知风险：isolated random-tensor microbench 不能代表服务级收益，但所有候选均显著慢于 baseline，足以拒绝本轮实现。
- 回滚方式：删除 `tools/experiments/exp063_triton_skinny_gemm_probe.py` 和本记录；未改 vLLM runtime 源码，无需重建 wheel。

## 经验复盘

- 有效做法：先 standalone 比较当前 TunableOp/rocBLAS baseline，避免把明显慢的 custom kernel 接入服务。
- 无效做法：简单 `tl.dot` skinny GEMM 对 `N={1,4}` target shapes 不具备竞争力；最好的 config 仍慢 2.5x 以上。
- 踩坑：BF16 GEMM 的 `max_abs` 可因 accumulation/order 出现较大单点差异，不能只看 max；但本轮性能已经足够拒绝。
- 环境事实：当前 rocBLAS/TunableOp baseline 对 small-N target shapes 已非常强，`N=1/4,K=5120,M=16384/34816` 在 isolated timing 中约 0.18-0.33 ms。
- 测试成本：两轮 standalone probe 合计约 50 秒 wall time，无服务启动、无构建安装。
- 下一步建议：不要重复简单 Triton skinny GEMM；若继续 custom GEMM，需要研究现有 Tensile/wvSplitK/rocBLAS kernel assembly 或可构建的 native MFMA route。否则应转向另一个服务级热点或做更细的 long-context attention implementation feasibility。
- 固化判断：进入单次实验记录并更新 `experiments/INDEX.md`；不更新长期指南；未达到更新 personal skill 的门槛。
