# SPDX-License-Identifier: Apache-2.0
"""Standalone EXP-034 fused lm_head argmax microbench.

This script uses random tensors only. It does not import vLLM internals or
modify service state.
"""

import gc
import math
import statistics

import torch
import triton
import triton.language as tl


@triton.jit
def _matvec_block_max_kernel(
    x,
    w,
    vals,
    idxs,
    K: tl.constexpr,
    M: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M,), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs_k
        xv = tl.load(x + k, mask=k < K, other=0.0).to(tl.float32)
        wv = tl.load(
            w + offs_m[:, None] * K + k[None, :],
            mask=(offs_m[:, None] < M) & (k[None, :] < K),
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)
    acc = tl.where(offs_m < M, acc, -float("inf"))
    mval = tl.max(acc, axis=0)
    rel = tl.argmax(acc, axis=0)
    midx = pid * BLOCK_M + rel
    tl.store(vals + pid, mval)
    tl.store(idxs + pid, midx)


def bench(fn, warm=5, iters=20):
    for _ in range(warm):
        y = fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        y = fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    torch.cuda.synchronize()
    return (
        statistics.mean(times),
        statistics.median(times),
        sorted(times)[int(0.95 * len(times)) - 1],
        y,
    )


def main():
    k_size = 5120
    vocab = 248320
    print("torch", torch.__version__)
    print("triton", triton.__version__)
    print("device", torch.cuda.get_device_name(0))
    print("shape", {"M": vocab, "K": k_size})

    scale = math.sqrt(2 / k_size)
    torch.manual_seed(789)
    x = (
        (torch.rand((k_size,), device="cuda", dtype=torch.bfloat16) * 2 - 1)
        * scale
    ).contiguous()
    w = (
        (torch.rand((vocab, k_size), device="cuda", dtype=torch.bfloat16) * 2 - 1)
        * scale
    ).contiguous()

    def baseline():
        return torch.nn.functional.linear(x.view(1, k_size), w, None).argmax(dim=-1)

    bmean, bmed, bp95, bout = bench(baseline, warm=8, iters=25)
    print(
        "baseline_linear_argmax "
        f"mean_ms={bmean:.4f} median_ms={bmed:.4f} "
        f"p95_ms={bp95:.4f} token={int(bout.item())}"
    )

    print("| BLOCK_M | BLOCK_K | mean_ms | median_ms | p95_ms | token_match | token |")
    print("| ---: | ---: | ---: | ---: | ---: | --- | ---: |")
    for block_m in [8, 16, 32]:
        for block_k in [64, 128, 256]:
            gc.collect()
            torch.cuda.empty_cache()
            nblocks = triton.cdiv(vocab, block_m)
            vals = torch.empty((nblocks,), device="cuda", dtype=torch.float32)
            idxs = torch.empty((nblocks,), device="cuda", dtype=torch.int64)
            out = torch.empty((1,), device="cuda", dtype=torch.int64)

            def fused():
                _matvec_block_max_kernel[(nblocks,)](
                    x,
                    w,
                    vals,
                    idxs,
                    k_size,
                    vocab,
                    BLOCK_M=block_m,
                    BLOCK_K=block_k,
                    num_warps=4,
                )
                # Keep the probe simple: reduce block maxima with torch. This
                # still avoids materializing full vocab logits.
                j = torch.argmax(vals)
                out.copy_(idxs[j : j + 1])
                return out

            try:
                mean, med, p95, y = bench(fused, warm=3, iters=12)
                torch.cuda.synchronize()
                print(
                    f"| {block_m} | {block_k} | {mean:.4f} | {med:.4f} | "
                    f"{p95:.4f} | {int(y.item()) == int(bout.item())} | "
                    f"{int(y.item())} |",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"| {block_m} | {block_k} | ERROR | ERROR | ERROR | "
                    f"{type(exc).__name__}: {exc} | - |",
                    flush=True,
                )
            del vals, idxs, out

    del x, w
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
