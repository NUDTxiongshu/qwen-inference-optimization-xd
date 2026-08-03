# SPDX-License-Identifier: Apache-2.0
"""EXP-062 MT32x16x4 neighbor-pattern attribution.

This is an offline parser for an existing hipprof SQLite DB. It maps HIPOPS
kernel ids to names and groups hot Cijk MT32x16x4 kernels by their immediate
previous/next kernel class.
"""

import argparse
import collections
import sqlite3


def short_name(name: str) -> str:
    if "Cijk" in name and "MT32x16x4" in name:
        return "Cijk_MT32x16x4"
    if "Cijk" in name and "MT256x256x16" in name and "WGM5" in name:
        return "Cijk_MT256_WGM5"
    if "Cijk" in name and "MT256x256x16" in name and "WGM1" in name:
        return "Cijk_MT256_WGM1"
    if "Cijk" in name and "MT256x256x16" in name and "WGM8" in name:
        return "Cijk_MT256_WGM8"
    if "Cijk" in name:
        return "Cijk_other"
    if "kernel_unified_attention_2d" in name:
        return "attention_2d"
    if "kernel_unified_attention_3d" in name:
        return "attention_3d"
    if "chunk_fwd_kernel_o" in name:
        return "chunk_fwd_o"
    if name.startswith("triton_"):
        return f"artifact:{name}"
    return "other"


def pattern_hint(prev: str, nxt: str) -> str:
    p = prev.removeprefix("artifact:")
    n = nxt.removeprefix("artifact:")
    if "reshape_rocm_unquantized_gemm_rsqrt_silu_view_2" in p and (
        "add_mean_mul_pow_rocm_unquantized_gemm_rsqrt_3" in n
        or "add_mean_mul_pow_rocm_unquantized_gemm_rsqrt_1" in n
    ):
        return "推断：MLP gate_up 前后归一化/激活链路"
    if "add_mean_mul_pow_rocm_unquantized_gemm_rsqrt" in p and (
        "mul_rocm_unquantized_gemm_silu_slice" in n
    ):
        return "推断：MLP gate_up 到 down_proj 输入准备链路"
    if "mul_rocm_unquantized_gemm_silu_slice" in p and (
        "add_copy__mean_mul_pow" in n or "poi_fused_6" in n
    ):
        return "推断：MLP down_proj 输出到残差/RMSNorm 或线性注意力状态链路"
    if "poi_fused_0" in p and "add_mean_mul_pow_rocm_unquantized_gemm_rsqrt" in n:
        return "推断：线性注意力 out_proj 后进入下一 MLP"
    if n == "Cijk_other":
        return "推断：紧邻另一个 Cijk，可能是连续小 GEMM/投影边界"
    return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("db")
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()

    con = sqlite3.connect(args.db)
    tables = [
        r[0]
        for r in con.execute("select name from sqlite_master where type='table'")
    ]
    hipops_table = next(t for t in tables if t.startswith("HIPOPS_"))
    str_map = {
        int(row[0]): row[1]
        for row in con.execute(
            "select STR_ID, STR_NAME from STR_TABLE where TYPE=6"
        )
    }
    raw = []
    for begin, end, name_id, duration in con.execute(
        f"select BeginNs, EndNs, Name, DurationNs from {hipops_table} order by BeginNs"
    ):
        name = str_map.get(int(name_id), str(name_id))
        raw.append((begin, end, name, short_name(name), duration))
    con.close()

    pattern = collections.Counter()
    pattern_ns = collections.Counter()
    prev_total = collections.Counter()
    next_total = collections.Counter()
    total_calls = 0
    total_ns = 0
    for i, (_, _, name, cls, duration) in enumerate(raw):
        if cls != "Cijk_MT32x16x4":
            continue
        prev = raw[i - 1][3] if i > 0 else "START"
        nxt = raw[i + 1][3] if i + 1 < len(raw) else "END"
        key = (prev, nxt)
        pattern[key] += 1
        pattern_ns[key] += duration
        prev_total[prev] += 1
        next_total[nxt] += 1
        total_calls += 1
        total_ns += duration

    print(f"events={len(raw)}")
    print(f"mt32_calls={total_calls}")
    print(f"mt32_total_ms={total_ns / 1e6:.3f}")
    print()
    print("pattern_top")
    for (prev, nxt), calls in pattern.most_common(args.top):
        ms = pattern_ns[(prev, nxt)] / 1e6
        pct = pattern_ns[(prev, nxt)] * 100 / total_ns if total_ns else 0
        hint = pattern_hint(prev, nxt)
        print(
            f"calls={calls:6d} total_ms={ms:9.3f} pct={pct:6.2f} "
            f"prev={prev} next={nxt} hint={hint}"
        )
    print()
    print("prev_top")
    for prev, calls in prev_total.most_common(args.top):
        print(f"{calls:6d} {prev}")
    print()
    print("next_top")
    for nxt, calls in next_total.most_common(args.top):
        print(f"{calls:6d} {nxt}")


if __name__ == "__main__":
    main()
