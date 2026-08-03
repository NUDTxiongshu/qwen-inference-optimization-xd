# EXP-075: decode K+V page-local layout probe

- Date: 2026-07-10
- Risk level: standalone microbenchmark only
- Scope: Q=1 long-context `kernel_unified_attention_3d + reduce_segments`.

## Hypothesis

EXP-074 showed 1.22% TCC hit rate and high LDS wait for the exact decode kernel.
EXP-070 rejected a K-only transpose for 2D prefill. This experiment is distinct:
it validates a paired K+V physical page layout under the actual 3D decode route,
with the exact 16-segment algorithm, BF16 values, and a randomized non-contiguous
block table.

## Gate

The candidate must preserve exact BF16 output and improve combined 3D attention
plus reduction time by at least 20-25%. Otherwise no runtime source patch,
build, service, throughput, or accuracy validation is allowed.

## Correctness and Timing

The probe used `seq_len=20,574`, 1,286 logical blocks mapped to random even
physical pages among 2,572 pages, Q shape `[1, 24, 256]`, four KV heads, BF16,
and the current 16 softmax segments. Both K and V preserved their exact logical
`[page, token, kv_head, dim]` values through `as_strided`.

| Layout | Median ms | Result |
| --- | ---: | --- |
| Current contiguous page layout | 0.5246 | baseline |
| Paired K+V `[page, kv_head, dim, token]` layout | 0.8270 | -57.64% |

Output was exact: `torch.equal=True`, `max_abs=0`, `mean_abs=0`.

Log:

```text
/public/home/xdzs2026_c250/profiles/EXP-075-decode-kv-both-layout-probe.log
```

## Decision and Experience Review

- **Reject** the paired K+V token/dimension page-local transpose for decode as
  well as prefill. The exact Q=1 3D route is substantially slower despite the
  EXP-074 TCC/LDS signals.
- Do not repeat this as stride, tile, stage, or segment sweeps. The current
  `tl.dot` path depends on contiguous dimension access; a future retry needs a
  demonstrably different K/V movement mechanism, not the same physical
  transpose.
- No runtime source patch, wheel build, service startup, throughput test, or
  accuracy test was performed for this rejected standalone result.
- Keep this result in the experiment record and INDEX; it does not warrant a
  guide or skill update.
