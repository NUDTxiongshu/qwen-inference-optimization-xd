# EXP-077: clean-wheel unprofiled all-10 baseline

- Date: 2026-07-10
- Risk level: baseline validation
- Wheel: EXP-072 local-mirror build, force-installed and imported from
  site-packages outside the source tree.

## Purpose

All prior service traces in this phase used hipprof and are not performance
comparators. Establish a clean current default baseline with the retained
read-only TunableOp CSV configuration before admitting any further source
candidate.

## Plan

1. Start one ordinary `testdata/start_vllm.sh` service with no profiler.
2. Verify two identical warm `max_tokens=1` curls.
3. Run one serial `./run_throughput.sh all 10`.
4. Record all three bucket throughput, TTFT P99, global TPOT P99, completion,
   logs, and DCU state. No implementation change is being evaluated.

## Current Result

Pending ordinary service startup and benchmark completion.
