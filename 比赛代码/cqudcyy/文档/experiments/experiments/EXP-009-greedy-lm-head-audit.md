# 实验：EXP-009 greedy lm_head audit

- 日期：2026-07-08
- 分支或提交：`main` / `99d6583`
- 优化方向：评估是否能绕过 full-vocab logits/sampler path 来降低 decode TPOT
- 风险等级：审计，无代码改动
- 合规判断：未修改模型、API、scheduler、benchmark 或采样参数

## 背景

EXP-007 showed the decode `lm_head` GEMM signature:

```text
GemmTunableOp_BFloat16_TN,tn_248320_1_5120_ld_5120_5120_248320
```

Default microbenchmark cost was about `1.94 ms`. EXP-008 tuning found `Default` remained best, so rocBLAS solution selection did not improve this path.

## Code Audit

Relevant code:

- `vllm/v1/worker/gpu_model_runner.py`: computes `sample_hidden_states = hidden_states[logits_indices]`, then calls `self.model.compute_logits(sample_hidden_states)`, then later calls `_sample(logits, spec_decode_metadata)`.
- `vllm/model_executor/models/qwen3_next.py`: `compute_logits()` returns `self.logits_processor(self.lm_head, hidden_states)`.
- `vllm/model_executor/layers/logits_processor.py`: `LogitsProcessor.get_top_tokens()` already exists and can compute local argmax without TP all-gathering full logits.

## Finding

`get_top_tokens()` still calls:

```python
logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)
local_max_vals, local_max_indices = logits.max(dim=-1)
```

For this single-TP competition service, it still computes and writes the full lm_head logits tensor. It may avoid sampler-side float32 conversion and some full-vocab sampler work, but it does not remove the dominant lm_head GEMM/memory-write cost.

Wiring it safely would also require a gated path that proves all of the following before bypassing `_sample()`:

- all requests are greedy,
- no sample or prompt logprobs are requested,
- no grammar bitmask is present,
- no bad words, allowed-token mask, penalties, or custom logits processors can affect argmax,
- no speculative decoding path is active,
- output format remains identical.

This is source-code risk with limited likely gain, so no code change was made in this pass.

## 结论

- 是否建议继续：not as the next small experiment. A real lm_head optimization would need a fused matvec+argmax kernel or another way to avoid materializing full logits, not just using the existing `get_top_tokens()` helper.
- 回滚方式：none; no code changed.
- 下一步建议：continue with lower-risk runtime/kernel profiling or revisit lm_head only with a concrete fused-kernel plan and correctness tests for greedy/no-logprob requests.
