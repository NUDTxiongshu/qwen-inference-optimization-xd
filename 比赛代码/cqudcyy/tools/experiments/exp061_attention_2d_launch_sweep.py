# SPDX-License-Identifier: Apache-2.0
"""Standalone EXP-061 Triton unified-attention 2D launch sweep.

This script uses random tensors only. It directly launches
`kernel_unified_attention_2d` for Qwen3.5 full-attention prefill-like shapes and
does not start the vLLM service or touch benchmark data.
"""

import argparse
import math
import statistics
import time

import torch

from vllm.triton_utils import triton
from vllm.v1.attention.ops.triton_unified_attention import (
    kernel_unified_attention_2d,
)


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
    descale = torch.ones((1, num_kv_heads), device="cuda", dtype=torch.float32)
    return q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table, descale


def run_kernel(args_tuple, block_m: int, tile_size: int):
    q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table, descale = args_tuple
    num_q_heads = q.shape[1]
    num_kv_heads = k_cache.shape[2]
    num_queries_per_kv = num_q_heads // num_kv_heads
    block_q = block_m // num_queries_per_kv
    assert block_q > 0
    total_num_q_blocks = q.shape[0] // block_q + 1
    head_size = q.shape[2]
    block_size = v_cache.shape[1]
    softmax_scale = 1.0 / math.sqrt(head_size)

    kernel_unified_attention_2d[(total_num_q_blocks, num_kv_heads)](
        output_ptr=out,
        query_ptr=q,
        key_cache_ptr=k_cache,
        value_cache_ptr=v_cache,
        sink_ptr=None,
        block_tables_ptr=block_table,
        seq_lens_ptr=seq_lens,
        alibi_slopes_ptr=None,
        qq_bias_ptr=None,
        scale=softmax_scale,
        k_scale=descale,
        v_scale=descale,
        out_scale=1.0,
        softcap=0.0,
        num_query_heads=num_q_heads,
        num_queries_per_kv=num_queries_per_kv,
        block_table_stride=block_table.stride(0),
        query_stride_0=q.stride(0),
        query_stride_1=q.stride(1),
        output_stride_0=out.stride(0),
        output_stride_1=out.stride(1),
        qq_bias_stride_0=0,
        BLOCK_SIZE=block_size,
        TILE_SIZE=tile_size,
        HEAD_SIZE=head_size,
        HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
        USE_ALIBI_SLOPES=False,
        USE_ALIBI_SQRT=False,
        USE_QQ_BIAS=False,
        USE_SOFTCAP=False,
        USE_SINKS=False,
        USE_MM_PREFIX=False,
        MAX_MM_RANGES=0,
        mm_prefix_range_ptr=None,
        SLIDING_WINDOW=0,
        stride_k_cache_0=k_cache.stride(0),
        stride_k_cache_1=k_cache.stride(1),
        stride_k_cache_2=k_cache.stride(2),
        stride_k_cache_3=k_cache.stride(3),
        stride_v_cache_0=v_cache.stride(0),
        stride_v_cache_1=v_cache.stride(1),
        stride_v_cache_2=v_cache.stride(2),
        stride_v_cache_3=v_cache.stride(3),
        query_start_len_ptr=cu_seqlens_q,
        BLOCK_Q=block_q,
        num_seqs=1,
        BLOCK_M=block_m,
        USE_FP8=False,
    )
    return out


def check_pair(n_tokens: int, config: tuple[int, int]) -> None:
    base_args = make_inputs(n_tokens, seed=123)
    cand_args = list(base_args)
    cand_args[3] = torch.empty_like(base_args[3])
    cand_args = tuple(cand_args)

    base = run_kernel(base_args, 64, 16).clone()
    cand = run_kernel(cand_args, *config).clone()
    torch.cuda.synchronize()

    max_abs = (base - cand).abs().max().item()
    mean_abs = (base - cand).abs().float().mean().item()
    ok = torch.allclose(base, cand, atol=3e-2, rtol=3e-2)
    print(
        f"correctness config={config[0]}x{config[1]} n={n_tokens} ok={ok} "
        f"max_abs={max_abs:.6f} mean_abs={mean_abs:.6f}"
    )


def bench_config(n_tokens: int, config: tuple[int, int], warm: int, iters: int) -> None:
    args_tuple = make_inputs(n_tokens, seed=1000 + n_tokens + config[0] + config[1])
    for _ in range(warm):
        run_kernel(args_tuple, *config)
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        run_kernel(args_tuple, *config)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    torch.cuda.synchronize()
    print(
        f"bench config={config[0]}x{config[1]} n={n_tokens} "
        f"mean_ms={statistics.mean(times):.4f} "
        f"median_ms={statistics.median(times):.4f} "
        f"min_ms={min(times):.4f} max_ms={max(times):.4f} "
        f"samples={','.join(f'{t:.4f}' for t in times)}"
    )


def parse_configs(raw: str) -> list[tuple[int, int]]:
    configs = []
    for item in raw.split(","):
        if not item:
            continue
        block_m, tile = item.lower().split("x")
        configs.append((int(block_m), int(tile)))
    return configs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--correctness-n", type=int, default=257)
    parser.add_argument("--warm", type=int, default=3)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--lengths", type=str, default="13962,20574")
    parser.add_argument("--configs", type=str, default="64x16,64x32,32x16")
    args = parser.parse_args()

    configs = parse_configs(args.configs)
    print("torch", torch.__version__)
    print("device", torch.cuda.get_device_name(0))
    print("configs", configs)
    started = time.time()
    for config in configs:
        check_pair(args.correctness_n, config)
    for n_tokens in [int(x) for x in args.lengths.split(",") if x]:
        for config in configs:
            bench_config(n_tokens, config, args.warm, args.iters)
    print(f"elapsed_s={time.time() - started:.1f}")


if __name__ == "__main__":
    main()
