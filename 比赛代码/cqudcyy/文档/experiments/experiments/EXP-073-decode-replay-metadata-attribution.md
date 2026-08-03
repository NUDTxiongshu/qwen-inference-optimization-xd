# EXP-073: decode replay metadata attribution

- Date: 2026-07-10
- Risk level: profiling-only
- Baseline: freshly rebuilt and force-installed default wheel from EXP-072;
  PyTorch TunableOp remains enabled in read-only CSV mode.

## Hypothesis and Scope

The remaining untested decode candidate is graph-external input metadata and
state-update work, not a GEMM or attention-kernel variant. In the single-request
uniform decode path, block-table commit, slot mapping, small metadata kernels,
and host-to-device copies may leave a measurable gap around FULL CUDAGraph
replay. This experiment measures that gap before any source patch.

Candidate source paths to evaluate only if the trace supports them:

- `vllm/v1/worker/gpu_model_runner.py` input preparation and FULL graph
  dispatch boundary.
- `vllm/v1/worker/block_table.py` block-table and slot-mapping updates.

## Admission Gates

- One default `16-32K 1` trace after two identical `max_tokens=1` warm curls.
- Random workload and normal benchmark script only; no scheduler, request, or
  sampling changes.
- Do not patch unless graph-external metadata, H2D, or recurrent idle time is
  at least about 5% of steady decode TPOT. Otherwise reject the direction.

## Validation Plan

Use a trace-off, follow-fork hipprof session. Close in the validated order:
`start -> one workload -> stop -> flush -> SIGTERM APIServer -> HIP_PROF:finish`.
This is profiling evidence only, not a throughput result.

## Current Result

### Service and Trace

- Profile path: `/public/home/xdzs2026_c250/profiles/EXP-073-decode-replay-metadata-attribution/`.
- Start mode: `hipprof --hip-trace --trace-off --follow-fork --session
  exp073_decode_replay ./start_vllm.sh` with the default read-only TunableOp
  CSV environment from `start_vllm.sh`.
- Model loading took 342.86 seconds; `torch.compile` took 126.33 seconds; FULL
  decode graph capture completed successfully.
- Two identical `max_tokens=1` warm curls succeeded. The first took 117.9
  seconds because it reached the first-request path; the second took 0.5
  seconds.
- Trace window contained exactly one `./run_throughput.sh 16-32K 1`, followed
  by `stop -> flush -> SIGTERM APIServer -> HIP_PROF:finish`.
- Valid exports: `trace.db`, `trace.hipkernel.csv`, `trace.hiptrace.csv`, and
  `trace.pftrace`. DCU was idle after export.

The profiled workload completed its one request without error: 20,574 input
tokens, 23 generated tokens, TTFT 6,150.95 ms, TPOT 49.63 ms, and output
throughput 2.79 tok/s. This profiled `all 1` result is diagnostic only and is
not compared as a candidate performance score.

### Decode Boundary Analysis

The trace includes the script's two warmup requests. The final workload starts
at HIPOPS `BeginNs=1783693207820181590`, identified by the final preceding
queue-0 gap greater than one second. Its wall span is 7.2342 seconds.

The final `kernel_unified_attention_2d` ends 6.0759 seconds into that request,
leaving a 1.1583-second decode tail, consistent with the 22 TPOT intervals.
For that tail, copied to `/tmp` and read after `HIP_PROF:finish`:

| Measure | Result | Fraction of decode tail |
| --- | ---: | ---: |
| HIPOPS GPU kernel time | 1,119.97 ms | 96.69% |
| Queue-0 positive gaps | 38.33 ms | 3.31% |
| HIPCOPY duration | 3.05 ms | 0.26% |
| Largest queue gap | 0.50 ms |  |

The MT32 `Cijk` solution alone accounts for 922.01 ms in the decode tail. No
single graph-external metadata/H2D component reaches the 5% admission gate.
The queue-gap figure is already an optimistic upper bound because it includes
all non-kernel intervals rather than only block-table or slot-mapping work.

## Decision and Experience Review

- **Reject** dirty-range block-table/slot-mapping updates and graph-external
  decode metadata fusion as a source candidate in the current configuration.
  Even a perfect removal of every measured decode queue gap cannot reach the
  required 5% pre-patch gain gate.
- Do not interpret aggregate `hipMemcpyAsync` API time as a copy bottleneck;
  actual decode-tail HIPCOPY time is only 3.05 ms and can overlap GPU work.
- The next optimization direction must have a new profile-backed mechanism
  that targets the still-dominant compute path, rather than retrying rejected
  MT32 native GEMM, attention layout, launch-parameter, or decode metadata
  variants.
- This experience should remain in the experiment record and INDEX-level
  decision history. It does not yet justify a personal skill update.
