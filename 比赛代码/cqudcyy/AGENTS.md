# Agent Instructions for vLLM Competition Work

> These instructions apply to all AI-assisted work in this repository.
> This checkout is used for a local vLLM performance competition, not for
> preparing routine upstream PRs to `vllm-project/vllm`.

## 1. Scope and Priority

The primary objective is to optimize the local vLLM 0.18.1 service for the
competition described in `.codex/competition-guides/`. Agents must follow the
competition rules and the user's current experiment goals before applying
generic upstream contribution habits.

Before making non-trivial code changes, read the relevant competition guide:

1. `.codex/competition-guides/rules-and-scoring.md`
2. `.codex/competition-guides/optimization-playbook.md`
3. `.codex/competition-guides/workflow-orchestration.md`
4. `.codex/competition-guides/build-and-test-runbook.md`
5. `.codex/competition-guides/validation-checklist.md`

If these instructions conflict with official competition scripts, commands, or
later organizer notices, the official materials win.

## 2. Competition Goal

Optimize the unified OpenAI-compatible vLLM service for Qwen3.5-27B bf16 long
context, single-request online inference.

Priority order:

1. Satisfy TTFT P99 and TPOT P99 SLA constraints.
2. Maximize Output Tokens/s after SLA is satisfied.
3. Improve memory efficiency and service stability.
4. Preserve model semantics, standard autoregressive decoding, request/response
   interfaces, and benchmark statistics.

Throughput gains that break SLA, reduce completion rate, or cause meaningful
accuracy regression are not acceptable.

## 3. Hard Compliance Boundaries

Do not change or bypass:

- Official Qwen3.5-27B bf16 model weights.
- Tokenizer, tokenizer mode, or chat template.
- OpenAI API path, request format, response format, or served model name.
- Locked evaluation parameters such as `max_tokens`, `temperature=0`,
  `max-model-len`, `max-num-seqs`, and `max-num-batched-tokens`.
- Batch scheduler parameters, batch scheduler semantics, benchmark percentile
  logic, result saving, or result parsing.

Do not implement:

- Speculative decoding, draft models, MTP, multi-head prediction, external
  helper models, or trained token predictors.
- Layer skipping, early exit, dynamic channel skipping, attention head pruning,
  token pruning, structured pruning, or unstructured pruning.
- Prompt truncation, long-sample skipping, hard-example filtering, or any
  dataset-specific if/else behavior.
- Precached answers, precached benchmark samples, reusable intermediate results,
  or pregenerated token sequences.
- Persistent quantized weights, compressed weight caches, pruned weights, model
  graph rewrites, model format conversion, or reusable quantization artifacts.
- Changes that require downloading dependencies from the network during final
  evaluation.

Allowed optimization must be explainable as engineering work that preserves
output semantics, such as kernel improvements, non-persistent operator-level
low-precision computation, KV Cache improvements, PagedAttention memory access
optimization, reduced Python overhead, and better DCU execution paths.

## 4. Recommended Engineering Focus

Prefer changes that target the competition bottlenecks:

- Decode-stage TPOT optimization.
- KV Cache and PagedAttention memory layout, allocation, locality, and
  fragmentation.
- DCU kernel paths, kernel launch count, memory copies, and synchronization.
- TTFT risk control for tokenizer, prefill, lazy initialization, and first-token
  work.
- Stability under 4k-8k, 8k-16k, and 16k-32k input-length buckets.

Be conservative around scheduler behavior. It is acceptable to optimize decode
execution paths, metadata preparation, kernels, memory movement, and cache
access. It is not acceptable to alter locked scheduler parameters, queue
semantics, batching strategy, or evaluation-visible behavior.

## 5. Development Workflow

Inspect the existing code path before editing. Keep changes scoped to the
experiment or bug being addressed, and avoid unrelated cleanup.

For multi-agent or multi-thread work, follow
`.codex/competition-guides/workflow-orchestration.md`. Keep the current thread
as coordinator, use separate worktree threads for independent experiments, keep
sub-agents short-lived and narrowly scoped, and run all build/service/benchmark
validation serially on the single DCU. Record experiment outcomes in
`.codex/competition-guides/experiments/` under one file per experiment. Use
`.codex/competition-guides/experiment-log.md` only as the recording guide and
template.

This environment does not provide `rg`. Do not use `rg` as the default search
tool in this repository. Use available tools such as `find`, `grep`, `sed`,
`awk`, or targeted Python/package commands instead.

After source changes, rebuild and reinstall the wheel before serving or testing:

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
pip install dist/vllm-*.whl --no-deps
```

If `python setup.py bdist_wheel` fails, stop and fix the build. Do not install
an old wheel or run performance tests against stale code. If `pip install`
fails, stop and fix installation first.

Start the service from the prepared test data directory when needed:

```bash
cd /public/home/xdzs2026_c250/testdata
chmod +x *.sh
./start_vllm.sh
```

Check the OpenAI-compatible endpoint before throughput or accuracy tests:

```bash
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.5-27B","messages":[{"role":"user","content":"ping"}],"temperature":0.0,"max_tokens":1}'
```

Use `hy-smi` when diagnosing DCU state, OOM, or leftover processes.

## 6. Validation Expectations

Documentation-only changes do not require code tests. Code, kernel, memory,
scheduler-adjacent, or build changes require validation appropriate to risk.

Minimum useful smoke checks after reinstalling:

```bash
cd /public/home/xdzs2026_c250/testdata
./run_throughput.sh all 1
./run_accuracy.sh hotpotqa 1
```

For low-risk Python or metadata changes, prefer:

```bash
cd /public/home/xdzs2026_c250/testdata
./run_throughput.sh all 10
./run_accuracy.sh hotpotqa 10
./run_accuracy.sh retrieval_multi_point 10
```

For high-risk KV Cache, PagedAttention, kernel, low-precision, memory
management, or fusion changes, include both performance and accuracy coverage:

```bash
cd /public/home/xdzs2026_c250/testdata
./run_throughput.sh 4-8K 10
./run_throughput.sh 8-16K 20
./run_throughput.sh 16-32K 15

./run_accuracy.sh hotpotqa 10
./run_accuracy.sh gov_report 10
./run_accuracy.sh retrieval_multi_point 10
./run_accuracy.sh aggregation_keyword_aggregation 10
```

Stage-level full validation can use:

```bash
cd /public/home/xdzs2026_c250/testdata
./run_throughput.sh
./run_accuracy.sh
```

Record commands and results. At minimum, track Output Tokens/s, TTFT P99, TPOT
P99, completion rate, errors, OOMs, notable logs, peak memory, and relevant
accuracy results.

## 7. Experiment Records

For each performance experiment, capture:

- Date, branch or commit, and changed code paths.
- Optimization intent and expected metric impact.
- Build/install commands and whether they succeeded.
- Service command, environment variables, and custom kernel or dependency use.
- Baseline or previous-run comparison.
- Throughput, TTFT P99, TPOT P99, completion rate, memory, and accuracy result.
- Any compliance or precision risk.

Before ending an optimization or validation task, add an experience review to
the matching file under `.codex/competition-guides/experiments/` or explain why
none is needed. Use `.codex/competition-guides/experiment-log.md` only as the
recording guide and template. Answer whether the experience should remain in the
experiment file, update a guide, or eventually update the personal
`vllm-competition-optimizer` skill. Do not create or update that skill until at
least one real optimization loop has completed; when it is updated, update
repository guides first and keep the skill as a short pointer to those guides.

Do not write hard-coded baseline numbers into the implementation. Baseline data
must come from official evaluation or same-environment measurement records.

## 8. Dependency and Third-Party Code Rules

New dependencies must be available in the unified container without network
access during evaluation. If using third-party code, public algorithms, custom
kernels, or external libraries, document the source and license in the
submission materials and relevant README content.

Custom kernels must have clear build steps and failure diagnostics.

## 9. Collaboration and Submission Notes

AI-assisted changes must remain reviewable by the human competitor. The human
submitter is responsible for understanding every changed line, reviewing the
diff, and running relevant validation.

When preparing final competition materials, include:

- Optimization approach and contribution summary.
- Build and run instructions.
- Test commands and results.
- Custom environment variables, if any.
- Third-party code, dependency, and license notes.
- A clear statement that AI assistance was used, if applicable.

Do not open or prepare upstream vLLM PRs unless the user explicitly changes the
goal to upstream contribution work. If that happens, re-check the current
upstream contribution requirements separately before proceeding.
