# SPDX-License-Identifier: Apache-2.0
"""Standalone EXP-063 Triton skinny GEMM probe.

The target operation is x[N, K] @ w[M, K].T -> out[N, M] for very small N.
This script uses random tensors only and does not modify or import vLLM.
"""

import argparse
import os
import statistics
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _skinny_gemm_tn_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    N: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        k_idxs = k0 + offs_k
        x = tl.load(
            x_ptr + offs_n[:, None] * K + k_idxs[None, :],
            mask=(offs_n[:, None] < N) & (k_idxs[None, :] < K),
            other=0.0,
        )
        w = tl.load(
            w_ptr + offs_m[None, :] * K + k_idxs[:, None],
            mask=(offs_m[None, :] < M) & (k_idxs[:, None] < K),
            other=0.0,
        )
        acc += tl.dot(x, w, out_dtype=tl.float32)

    tl.store(
        out_ptr + offs_n[:, None] * M + offs_m[None, :],
        acc,
        mask=(offs_n[:, None] < N) & (offs_m[None, :] < M),
    )


def run_triton(x, w, out, block_m: int, block_k: int):
    n, k = x.shape
    m = w.shape[0]
    block_n = triton.next_power_of_2(n)
    _skinny_gemm_tn_kernel[(triton.cdiv(m, block_m),)](
        x,
        w,
        out,
        N=n,
        M=m,
        K=k,
        BLOCK_N=block_n,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
    )
    return out


def time_fn(fn, warm: int, iters: int):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    torch.cuda.synchronize()
    return times


def bench_shape(shape: tuple[int, int, int], configs, warm: int, iters: int):
    n, k, m = shape
    torch.manual_seed(1000 + n + k + m)
    x = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((n, m), device="cuda", dtype=torch.bfloat16)

    ref = x @ w.t()
    torch.cuda.synchronize()
    base_times = time_fn(lambda: torch.mm(x, w.t()), warm, iters)
    print(
        f"baseline shape={n}x{k}x{m} mean_ms={statistics.mean(base_times):.4f} "
        f"median_ms={statistics.median(base_times):.4f} min_ms={min(base_times):.4f} "
        f"max_ms={max(base_times):.4f}"
    )

    for block_m, block_k in configs:
        run_triton(x, w, out, block_m, block_k)
        torch.cuda.synchronize()
        max_abs = (out - ref).abs().max().item()
        mean_abs = (out - ref).abs().float().mean().item()
        ok = torch.allclose(out, ref, atol=5e-2, rtol=5e-2)
        times = time_fn(lambda: run_triton(x, w, out, block_m, block_k), warm, iters)
        print(
            f"triton shape={n}x{k}x{m} config={block_m}x{block_k} ok={ok} "
            f"max_abs={max_abs:.6f} mean_abs={mean_abs:.6f} "
            f"mean_ms={statistics.mean(times):.4f} "
            f"median_ms={statistics.median(times):.4f} min_ms={min(times):.4f} "
            f"max_ms={max(times):.4f}"
        )


def parse_shapes(raw: str):
    shapes = []
    for item in raw.split(","):
        if not item:
            continue
        n, k, m = item.lower().split("x")
        shapes.append((int(n), int(k), int(m)))
    return shapes


def parse_configs(raw: str):
    configs = []
    for item in raw.split(","):
        if not item:
            continue
        block_m, block_k = item.lower().split("x")
        configs.append((int(block_m), int(block_k)))
    return configs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warm", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument(
        "--shapes",
        default="1x5120x34816,4x5120x34816,1x17408x5120",
        help="Comma-separated N x K x M shapes.",
    )
    parser.add_argument("--configs", default="128x64,128x128,256x64")
    args = parser.parse_args()

    print("torch", torch.__version__)
    print("device", torch.cuda.get_device_name(0))
    for key in [
        "PYTORCH_TUNABLEOP_ENABLED",
        "PYTORCH_TUNABLEOP_TUNING",
        "PYTORCH_TUNABLEOP_FILENAME",
    ]:
        print(f"{key}={os.environ.get(key, '')}")
    started = time.time()
    for shape in parse_shapes(args.shapes):
        bench_shape(shape, parse_configs(args.configs), args.warm, args.iters)
    print(f"elapsed_s={time.time() - started:.1f}")


if __name__ == "__main__":
    main()
