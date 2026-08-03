# EXP-074: decode paged-attention 3D PMC gate

- Date: 2026-07-10
- Risk level: profiling-only
- Candidate: exact Q=1 long-context `kernel_unified_attention_3d` plus its
  `reduce_segments` epilogue, not a prefill attention change.

## Admission Evidence

EXP-073's final 16-32K request contains 23 decode steps through 16
full-attention layers. The exact kernel appears 368 times for 94.794 ms, and
`reduce_segments` adds 1.883 ms. Their combined 96.677 ms is 8.35% of the
1,158.3 ms post-prefill decode tail.

This is distinct from rejected EXP-065/068/069/070 paths:

- It is selected only for `max_seqlen_q == 1`, small sequence count, and
  preallocated segment workspace. Long prefill uses 2D instead.
- It keeps the current GQA, paged KV layout, CUDAGraph route, and 16-segment
  online-softmax/reduction algorithm.

## Gate

Run a static, exact-kernel-filtered PMC profile for
`kernel_unified_attention_3d` during one default 16-32K workload. Collect
resource use, HBM/L2 cache traffic, LDS/conflict or wait signals if available,
occupancy, and ISA data. No source patch or simple
`NUM_PAR_SOFTMAX_SEGMENTS`/launch sweep is allowed.

Only a concrete data-movement or segment-reduction mechanism with a plausible
combined standalone win of at least 20-25% can proceed. That is merely a
rough 1.7-2.1% TPOT ceiling; a smaller isolated gain is insufficient.

## Current Result

### Valid Profile

The static exact-kernel run completed with `HIP_PROF:finish`; its outputs are:

```text
/public/home/xdzs2026_c250/profiles/EXP-074-decode-attention3d-pmc/pmc.csv
/public/home/xdzs2026_c250/profiles/EXP-074-decode-attention3d-pmc/service.log
```

The service received two identical `max_tokens=1` warm curls and exactly one
`16-32K 1` workload before APIServer `SIGTERM`. It completed one request. Its
PMC-perturbed TPOT is diagnostic only and is not compared to unprofiled
throughput.

### Final Decode Cluster

The CSV has five dispatch clusters. The final three each contain 368 calls,
which is exactly 23 decode steps times 16 full-attention layers. The final
cluster is the main workload's decode phase and has the following medians:

| Metric | Value |
| --- | ---: |
| Kernel duration | 258.56 us |
| Grid / workgroup | 16,384 / 256 threads |
| LDS / scratch | 16,896 B / 0 B |
| Arch VGPR / SGPR / wave | 248 / 64 / 64 |
| TCC hit rate | 1.22% |
| TCC misses per kernel | 665,565 |
| `SQ_WAIT_INST_LDS / SQ_INSTS_VALU` | 0.640 |
| `TCP_TCP_TA_DATA_STALL_CYCLES / GRBM_COUNT` | 0.0378 |
| TCC external-write-request stalls | 0 |

The TCC hit rate and LDS wait provide the missing high-risk data-movement
evidence. They do **not** justify a segment-count, block-size, tile-size, or
stage sweep, nor do they revive the rejected prefill-only K transpose from
EXP-070. They permit one stricter, decode-shaped audit of a genuinely different
K+V page-local data-movement design, with exact output equality and the current
non-contiguous page table.

## Decision and Experience Review

- Retain this as a profiling-only feasibility result.
- A source candidate needs a combined 3D-plus-reduce standalone speedup of at
  least 20-25%, which is only a rough 1.7-2.1% TPOT ceiling.
- The next experiment may not be a parameter sweep. It must demonstrate that a
  new decode-specific K+V movement/synchronization design addresses the measured
  miss or LDS-wait mechanism without changing KV semantics.
- This evidence remains in the experiment record; it is not yet a guide or
  skill update.
