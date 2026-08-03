# SPDX-License-Identifier: Apache-2.0
"""Standalone EXP-059 Triton unified-attention probe.

The script uses random tensors only. It directly calls the local
`unified_attention()` implementation for Qwen3.5 full-attention prefill-like
shapes and does not start vLLM service or touch benchmark data.
"""

import argparse
import math
import statistics

import torch

from vllm.v1.attention.ops.triton_unified_attention import unified_attention


def make_inputs(n_tokens: int, seed: int):
    torch.manual_seed(seed)
    num_q_heads = 24
    num_kv_heads = 4
    head_size = 256
    block_size = 16
    num_blocks = (n_tokens + block_size - 1) // block_size

    q = torch.randn(
        (n_tokens, num_q_heads, head_size), device="cuda", dtype=torch.bfloat16
    )
    k_cache = torch.randn(
        (num_blocks, block_size, num_kv_heads, head_size),
        device="cuda",
        dtype=torch.bfloat16,
    )
    v_cache = torch.randn_like(k_cache)
    out = torch.empty_like(q)
    cu_seqlens_q = torch.tensor([0, n_tokens], device="cuda", dtype=torch.int32)
    seq_lens = torch.tensor([n_tokens], device="cuda", dtype=torch.int32)
    block_table = torch.arange(num_blocks, device="cuda", dtype=torch.int32).view(1, -1)
    scale = 1.0 / math.sqrt(head_size)
    descale = torch.ones((1, num_kv_heads), device="cuda", dtype=torch.float32)
    return q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table, scale, descale


def run_attention(args_tuple):
    q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table, scale, descale = (
        args_tuple
    )
    unified_attention(
        q=q,
        k=k_cache,
        v=v_cache,
        out=out,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=q.shape[0],
        seqused_k=seq_lens,
        max_seqlen_k=q.shape[0],
        softmax_scale=scale,
        causal=True,
        window_size=(-1, -1),
        block_table=block_table,
        softcap=0.0,
        q_descale=None,
        k_descale=descale,
        v_descale=descale,
        seq_threshold_3D=None,
        num_par_softmax_segments=None,
        softmax_segm_output=None,
        softmax_segm_max=None,
        softmax_segm_expsum=None,
    )
    return out


def check_correctness(n_tokens: int) -> None:
    args_tuple = make_inputs(n_tokens, seed=123)
    out = run_attention(args_tuple)
    torch.cuda.synchronize()

    q, k_cache, v_cache, _, _, _, _, scale, _ = args_tuple
    k = k_cache.reshape(-1, k_cache.shape[2], k_cache.shape[3])[:n_tokens]
    v = v_cache.reshape(-1, v_cache.shape[2], v_cache.shape[3])[:n_tokens]

    refs = []
    mask = torch.ones((n_tokens, n_tokens), device="cuda", dtype=torch.bool).tril()
    for h in range(q.shape[1]):
        kv_h = h // (q.shape[1] // k.shape[1])
        scores = torch.matmul(
            q[:, h, :].float(), k[:, kv_h, :].float().transpose(0, 1)
        )
        scores *= scale
        scores = scores.masked_fill(~mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        refs.append(torch.matmul(probs, v[:, kv_h, :].float()).to(torch.bfloat16))
    ref = torch.stack(refs, dim=1)
    max_abs = (out - ref).abs().max().item()
    mean_abs = (out - ref).abs().float().mean().item()
    ok = torch.allclose(out, ref, atol=3e-2, rtol=3e-2)
    print(
        f"correctness n={n_tokens} ok={ok} "
        f"max_abs={max_abs:.6f} mean_abs={mean_abs:.6f}"
    )


def bench(n_tokens: int, warm: int, iters: int) -> None:
    args_tuple = make_inputs(n_tokens, seed=1000 + n_tokens)
    for _ in range(warm):
        run_attention(args_tuple)
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        run_attention(args_tuple)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    torch.cuda.synchronize()
    print(
        f"bench n={n_tokens} mean_ms={statistics.mean(times):.4f} "
        f"median_ms={statistics.median(times):.4f} "
        f"min_ms={min(times):.4f} max_ms={max(times):.4f} "
        f"samples={','.join(f'{t:.4f}' for t in times)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--correctness-n", type=int, default=257)
    parser.add_argument("--warm", type=int, default=4)
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument(
        "--lengths",
        type=str,
        default="7574,13962,20574",
        help="Comma-separated token lengths.",
    )
    args = parser.parse_args()

    print("torch", torch.__version__)
    print("device", torch.cuda.get_device_name(0))
    check_correctness(args.correctness_n)
    for n_tokens in [int(x) for x in args.lengths.split(",") if x]:
        bench(n_tokens, args.warm, args.iters)


if __name__ == "__main__":
    main()
