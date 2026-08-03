# 实验：EXP-034 fused-lm-head-argmax-probe

- 日期：2026-07-08
- 主协调线程：当前线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行离线 microbench
- 分支或提交：`28d67d4` 后的实验层
- 优化方向：fused lm_head matvec + greedy argmax
- 风险等级：profiling-only / offline microbench
- 改动摘要：新增离线实验脚本 `tools/experiments/exp034_fused_lm_head_argmax_probe.py`，用随机 BF16 张量比较 `lm_head` 尺寸的 baseline `linear + argmax` 与 Triton 两阶段 fused matvec+block-argmax。
- 关键代码路径：
  - 审计对象：`vllm/model_executor/layers/logits_processor.py`
  - 审计对象：`vllm/v1/sample/sampler.py`
  - 离线脚本：`tools/experiments/exp034_fused_lm_head_argmax_probe.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未绕过 sampler 服务路径；仅用随机张量做 kernel feasibility probe。
- 是否使用 custom kernel：仅离线 Triton JIT microbench，不进入服务路径。
- 是否使用自定义环境变量：使用当前候选 TunableOp 运行环境以模拟服务 baseline：
  - `PYTORCH_TUNABLEOP_ENABLED=1`
  - `PYTORCH_TUNABLEOP_TUNING=0`
  - `PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv`
  - `HIP_VISIBLE_DEVICES=0`
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-029/030/032 显示 GEMM/Cijk 是 retained candidate 后的主热点；EXP-030/031 显示 `lm_head` shape `(N,K,M)=(1,5120,248320)` 触发 `MT32x16x4`，且 TunableOp default 已是最优。若 greedy/no-logprob 场景能用 fused matvec+argmax 避免 materializing full-vocab logits，可能降低 decode TPOT。

本轮先做两个准入判断：

- 现有 vLLM 是否已有不计算 full logits 的 top-token 路线。
- 一个简单 Triton fused top-1 kernel 是否有足够速度空间。

## 代码路径审计

- `Qwen3NextForCausalLM.compute_logits()` 只调用 `self.logits_processor(self.lm_head, hidden_states)`，没有模型级 `get_top_tokens()`。
- `LogitsProcessor.get_top_tokens()` 确实避免 TP full-logits gather，但它仍先执行 `lm_head.quant_method.apply(...)` 计算本地 full logits。当前单卡 TP=1 下，它不能减少 `lm_head` GEMM 或 full logits materialization。
- `Sampler.forward()` 对 greedy 仍要求输入 logits，因为它需要支持 allowed token ids、bad words、非 argmax-invariant logits processors、penalties、logprobs 等路径。任何服务内绕过都必须严格条件化，不可无条件替换 sampler。

## 命令与日志

日志：

```text
/public/home/xdzs2026_c250/profiles/EXP-034-fused-lm-head-argmax-probe/microbench.log
```

命令：

```bash
cd /public/home/xdzs2026_c250/testdata
HIP_VISIBLE_DEVICES=0 \
PYTORCH_TUNABLEOP_ENABLED=1 \
PYTORCH_TUNABLEOP_TUNING=0 \
PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv \
python3 /public/home/xdzs2026_c250/vllm_cscc/tools/experiments/exp034_fused_lm_head_argmax_probe.py \
  2>&1 | tee /public/home/xdzs2026_c250/profiles/EXP-034-fused-lm-head-argmax-probe/microbench.log
```

环境事实：

- PyTorch 2.10.0
- Triton 3.4.0
- Device：BW
- Shape：`M=248320, K=5120`
- 测试结束后 `hy-smi` 显示 VRAM 0%、HCU 0.0%。

## Microbench 结果

Baseline：

| Method | mean | median | p95 | token |
| --- | ---: | ---: | ---: | ---: |
| `torch.nn.functional.linear(x, w).argmax()` | 1.9816 ms | 1.9794 ms | 1.9883 ms | 131817 |

Triton 两阶段 block max 结果：

| BLOCK_M | BLOCK_K | mean | median | p95 | token match |
| ---: | ---: | ---: | ---: | ---: | --- |
| 8 | 64 | 2.4545 ms | 2.4510 ms | 2.4667 ms | true |
| 8 | 128 | 2.5080 ms | 2.4899 ms | 2.5352 ms | true |
| 8 | 256 | 2.3645 ms | 2.3642 ms | 2.3696 ms | true |
| 16 | 64 | 2.9654 ms | 2.9606 ms | 2.9947 ms | true |
| 16 | 128 | 2.3967 ms | 2.3943 ms | 2.4086 ms | true |
| 16 | 256 | 2.4414 ms | 2.4414 ms | 2.4493 ms | true |
| 32 | 64 | 2.7021 ms | 2.7021 ms | 2.7130 ms | true |
| 32 | 128 | 2.4683 ms | 2.4634 ms | 2.5080 ms | true |
| 32 | 256 | 2.4949 ms | 2.4928 ms | 2.5006 ms | true |

## 结论

- 是否建议改代码：否。
- 现有 `get_top_tokens()` 不能解决单卡 `lm_head` GEMM，因为仍 materialize 本地 full logits。
- 简单 Triton fused matvec+argmax 路线已拒绝：所有 tested configs 都比 baseline `linear+argmax` 慢约 19%-50%。
- 不应把该 Python/Triton 两阶段 prototype 接入服务；即使它避免 full logits 输出，计算效率不足以覆盖 rocBLAS/Tensile GEMM。
- 只有在有更强 custom kernel 设计、证明比 rocBLAS `lm_head` GEMM 更快且严格处理 greedy/no-logprob 条件时，才值得重开。
- 回滚方式：无服务源码改动；删除 `tools/experiments/exp034_fused_lm_head_argmax_probe.py` 和 `/public/home/xdzs2026_c250/profiles/EXP-034-fused-lm-head-argmax-probe/` 可清理本实验产物。

## 经验复盘

- 有效做法：先审计 sampler/logits 条件，再做离线 microbench；避免直接修改 correctness-sensitive sampler 路径。
- 无效做法：用简单 Triton elementwise-reduction matvec 替换 rocBLAS/Tensile `lm_head`；当前实现虽然 token 一致，但速度不够。
- 踩坑：Triton `@jit` 函数不能从 stdin 定义，必须放在实际 `.py` 文件中。
- 环境事实：单卡 TP=1 下 `LogitsProcessor.get_top_tokens()` 没有通信节省；`lm_head` baseline 已接近 1.98 ms，简单自写 kernel 难以超过。
- 测试成本：一次随机 `lm_head` 尺寸 microbench，约 26 秒；无服务启动、无构建、无 accuracy。
- 下一步建议：lm_head 方向暂不继续 Python/Triton top-1；若继续 GEMM，应寻找更强的 native/custom matvec kernel 证据或回到 graph-level attribution。
- 固化判断：进实验记录并更新索引；暂不更新长期 guide 或 skill。
