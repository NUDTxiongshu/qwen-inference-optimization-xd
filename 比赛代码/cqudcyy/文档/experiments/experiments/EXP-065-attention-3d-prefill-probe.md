# 实验：EXP-065 attention 3D prefill probe

- 日期：2026-07-09
- 主协调线程：当前 Codex goal 线程
- worktree 实验线程：无
- 子 agent：historian `019f4733-987c-79b0-8cfd-87aba9bca843`；explorer `019f4733-b53d-7872-bf2b-a21ad3b25756`
- 验证线程：无；本轮没有构建、安装、启动服务、吞吐测试或精度测试
- 分支或提交：当前工作树，未修改 vLLM runtime 源码
- 优化方向：复用现有 Triton unified attention 3D segmented softmax 做长上下文 prefill 的可行性
- 风险等级：standalone microbenchmark-only
- 改动摘要：新增 `tools/experiments/exp065_attention_3d_prefill_probe.py`，直接调用 `kernel_unified_attention_2d`、`kernel_unified_attention_3d` 和 `reduce_segments`，对 Qwen3.5 full-attention prefill-like 随机张量做 correctness/timing 探测。未改服务源码、启动脚本或 benchmark。
- 关键代码路径：
  - `vllm/v1/attention/ops/triton_unified_attention.py`
  - `vllm/v1/attention/backends/triton_attn.py`
  - `tools/experiments/exp065_attention_3d_prefill_probe.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。本实验只用随机张量探测现有 kernel 组合。
- 是否使用 custom kernel：否；使用仓库已有 Triton unified attention kernels。
- 是否使用自定义环境变量：否。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 准入假设

EXP-058 显示 16-32K 分档 segment 中 `attention_2d` 占约 28.27%，因此长上下文 prefill attention 仍可作为条件重开方向。现有 `unified_attention()` 在 `max_seqlen_q > 1` 时强制走 2D，3D segmented softmax 只用于 decode/small-batch 场景。本轮验证“完整 3D partial softmax + reduce_segments”是否能明显快于当前 2D `BLOCK_M=64,TILE_SIZE=16`，若不能，则不进入源码 patch。

historian 结论：该方向不是历史同名已拒绝项，但不能等同于 EXP-014/023 的 backend replacement 或 direct context route；若只是把现有 decode 3D 路径强行用于长 prefill，应先通过 standalone 总成本、workspace 和 correctness 准入。

explorer 结论：3D kernel 数学结构可覆盖 causal prefill，但服务路径不能直接放开 guard。现有 `softmax_segm_*` workspace 按 `seq_threshold_3D` 分配，prefill 几千到几万 token 会越界；若按 token 数分配，Qwen3.5 `24 heads x 256 head x fp32` 中间 buffer 会达到 GiB 级。

## 命令与日志

无源码构建、wheel 安装、服务启动、吞吐测试或精度测试。验证线程不适用。

运行前检查：无 vLLM/EngineCore/benchmark/hipprof 残留；`hy-smi` 显示 VRAM 0%。

语法检查：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python3 -m py_compile tools/experiments/exp065_attention_3d_prefill_probe.py
```

小规模 smoke：

```bash
python3 tools/experiments/exp065_attention_3d_prefill_probe.py \
  --correctness-n 257 --lengths 7574 --segments 2,4 --warm 1 --iters 2
```

长上下文探测：

```bash
python3 tools/experiments/exp065_attention_3d_prefill_probe.py \
  --correctness-n 257 --lengths 13962,20574 --segments 2,4,8 --warm 2 --iters 4
```

运行时出现：

```text
WARNING ... Failed to import from vllm._C with ModuleNotFoundError("No module named 'vllm._C'")
```

该 warning 来自从源码树直接 import vLLM 的 standalone probe；本轮没有验证 installed wheel，也不作为服务收益结论。

## Correctness

用 `n=257` 对 3D 输出与 baseline 2D `64x16` 输出做对比：

| Segments | ok | max_abs | mean_abs |
| ---: | --- | ---: | ---: |
| 2 | True | 0.003906 | 0.000028 |
| 4 | True | 0.003906 | 0.000062 |
| 8 | True | 0.003906 | 0.000089 |

该 correctness 只覆盖 single-seq、context_len=0、连续 block table、无 mm_prefix/alibi/sinks/fp8/qq_bias 的随机张量场景。

## 性能结果

Standalone kernel 总成本包含 3D partial kernel 和 `reduce_segments`，不包含服务构建/安装/启动或 benchmark。

| Mode | Segments | n_tokens | Buffer GiB | mean_ms | median_ms | min_ms | max_ms | 相对 2D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2D | 2 | 7574 | 0.349 | 15.3489 | 15.3489 | 15.2901 | 15.4077 | 1.00x |
| 3D | 2 | 7574 | 0.349 | 23.1473 | 23.1473 | 23.1365 | 23.1581 | 1.51x slower |
| 3D | 4 | 7574 | 0.699 | 24.5008 | 24.5008 | 24.4816 | 24.5200 | 1.60x slower |
| 2D | 2 | 13962 | 0.644 | 49.8628 | 49.8596 | 49.8292 | 49.9028 | 1.00x |
| 3D | 2 | 13962 | 0.644 | 80.0526 | 80.0739 | 79.6116 | 80.4508 | 1.61x slower |
| 3D | 4 | 13962 | 1.288 | 78.4957 | 78.3999 | 78.3263 | 78.8566 | 1.57x slower |
| 3D | 8 | 13962 | 2.576 | 80.8255 | 80.8136 | 80.7716 | 80.9033 | 1.62x slower |
| 2D | 2 | 20574 | 0.949 | 106.7633 | 106.7240 | 106.5925 | 107.0129 | 1.00x |
| 3D | 2 | 20574 | 0.949 | 176.5726 | 176.4524 | 176.3674 | 177.0181 | 1.65x slower |
| 3D | 4 | 20574 | 1.898 | 176.8952 | 177.1892 | 175.9296 | 177.2728 | 1.66x slower |
| 3D | 8 | 20574 | 3.797 | 169.7729 | 169.7737 | 169.7208 | 169.8234 | 1.59x slower |

## 精度结果

未运行 accuracy。原因：standalone 3D 总成本明显慢于 2D，且需要额外 GiB 级 workspace，没有进入源码 patch 或服务验证。

## 结论

- 是否建议合并：不建议；没有 vLLM runtime 源码候选。
- 是否需要验证线程：不需要。本轮没有 build/install/start service/run_throughput/run_accuracy；若未来出现服务候选，必须交给验证线程串行执行。
- 是否需要继续 profiling：不针对“直接复用现有 3D segmented softmax 做长 prefill”继续。该路径 standalone 已明显慢于当前 2D，并且显存风险高。
- 已知风险：standalone probe 没有覆盖 chunked prefill、非连续 block table、multi-seq、mm_prefix、alibi、sinks、fp8 或 output_scale；但候选在最简单目标场景已大幅慢于 baseline，足以拒绝。
- 回滚方式：删除 `tools/experiments/exp065_attention_3d_prefill_probe.py` 和本记录；未改 runtime 源码，无需重建 wheel。

## 经验复盘

- 有效做法：在进入源码 patch 前，把完整 3D partial kernel + reduce_segments 的总成本和中间 buffer 成本算进 standalone A/B。
- 无效做法：仅凭“分段 key 维度能提高并行度”的直觉直接放开 `max_seqlen_q > 1` guard；现有长 prefill 2D 已有足够 Q-block 并行，3D 额外读写 fp32 workspace 和 reduce 反而更慢。
- 踩坑：当前服务 metadata 的 `softmax_segm_output` 第一维只按 `seq_threshold_3D` 分配，不能直接用于长 prefill token；否则存在越界写风险。
- 环境事实：BW/gfx936 上 Qwen3.5 prefill-like 随机张量中，现有 3D segmented path 在 7.5K、13.9K、20.6K tokens 均比当前 2D `64x16` 慢约 1.5x-1.7x。
- 测试成本：语法检查和两次 standalone probe，合计约 1 分钟 DCU 时间；无构建安装、无服务启动。
- 下一步建议：不要重复现有 3D segmented softmax 直连长 prefill。若继续 attention，必须是新的内存访问/数据复用设计且先有明显 standalone 收益；若继续主线优化，应回到 GEMM/Cijk custom-kernel feasibility 或新的服务级 profile 准入。
- 固化判断：进入单次实验记录并更新 `experiments/INDEX.md`；不更新长期指南；未达到更新 personal skill 的门槛。
