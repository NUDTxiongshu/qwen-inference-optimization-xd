# EXP-076: Q=1 decode 2D versus 3D paged attention probe

- Date: 2026-07-10
- Risk level: standalone microbenchmark only

## Scope

This is one fixed Q=1 comparison of the existing unified-attention 2D and 3D
routes: BF16 Q `[1,24,256]`, four KV heads, `seq_len=20,574`, 16-token pages,
16 softmax segments, and a random non-contiguous physical block table. It is
not a tile/stage/segment sweep, backend replacement, or runtime patch.

## Gate

Require exact output and at least 20-25% total 2D-versus-3D+reduce improvement.
Without both, reject the route before source, build, service, throughput, or
accuracy work.

## Result

The first fixed-shape gate used `seq_len=20,574`, 1,286 logical pages mapped
to random even physical pages, Q `[1,24,256]`, four KV heads, BF16, and the
existing 16-segment 3D workspace.

| Route | Median ms | Relative to 3D |
| --- | ---: | ---: |
| Existing 2D online softmax | 2.9520 | -489.08% |
| Existing 3D + `reduce_segments` | 0.5011 | baseline |

The outputs are also not bitwise identical: `max_abs=0.000244`,
`mean_abs=0.000018`, `torch.equal=False`. Therefore the promotion gate fails
on both correctness and speed; no CUDAGraph replay or further context cases are
justified.

Log:

```text
/public/home/xdzs2026_c250/profiles/EXP-076-decode-2d-vs-3d-probe.log
```

## Decision and Experience Review

- **Reject** a Q=1 2D fallback for current 3D paged decode attention.
- The 3D route's 64 CTAs compensate for its segment workspace/reduction;
  the 2D route exposes only four CTAs for one request and cannot saturate the
  device at this long context length.
- Do not revisit this as a threshold, tile, stage, segment, or capture-size
  sweep. No runtime source patch, wheel build, service, throughput, or accuracy
  run occurred for this rejected standalone result.
