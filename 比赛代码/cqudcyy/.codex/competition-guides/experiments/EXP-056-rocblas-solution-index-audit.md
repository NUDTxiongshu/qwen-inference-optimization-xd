# 实验：EXP-056 rocBLAS solution-index audit

- 日期：2026-07-09
- 主协调线程：当前 Codex goal 线程
- worktree 实验线程：无
- 验证线程：当前线程只读/离线探针
- 分支或提交：`28d67d4` 后的当前工作树
- 优化方向：rocBLAS/Tensile GEMM solution-index capability audit
- 风险等级：profiling-only / capability audit
- 改动摘要：新增 `tools/experiments/rocblas_solution_probe.cpp`，只调用 rocBLAS beta API 枚举 Qwen3.5 目标 BF16 TN GEMM shapes 的合法 `solution_index`；未修改 vLLM 推理路径、启动脚本或 TunableOp CSV。
- 关键代码路径：`tools/experiments/rocblas_solution_probe.cpp`、`/opt/dtk-26.04-DCC2602-0317/include/rocblas/internal/rocblas-beta.h`、`tools/vllm-rocm/tunableop_results0.csv`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。本实验只审计本机 rocBLAS 能力，不作为收益结论。
- 是否使用 custom kernel：否。
- 是否使用自定义环境变量：否。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 命令与日志

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-056-rocblas-solution-index-audit
```

工具和 API 审计：

```bash
strings /opt/dtk-26.04-DCC2602-0317/lib/librocblas.so | grep -E 'ROCBLAS_|TENSILE_|solution|Solution'
nm -D /opt/dtk-26.04-DCC2602-0317/lib/librocblas.so | grep -Ei 'solution|gemm_ex'
/lib64/ld-linux-x86-64.so.2 /opt/dtk-26.04-DCC2602-0317/lib/rocblas/benchmark_tool/rocblas-bench --help
sed -n '40,230p' /opt/dtk-26.04-DCC2602-0317/include/rocblas/internal/rocblas-beta.h
```

编译：

```bash
/opt/dtk/bin/hipcc -std=c++17 -O2 \
  -I/opt/dtk-26.04-DCC2602-0317/include \
  tools/experiments/rocblas_solution_probe.cpp \
  -L/opt/dtk-26.04-DCC2602-0317/lib -lrocblas \
  -Wl,-rpath,/opt/dtk-26.04-DCC2602-0317/lib \
  -o /tmp/rocblas_solution_probe
```

运行：

```bash
mkdir -p /public/home/xdzs2026_c250/profiles/EXP-056-rocblas-solution-index-audit
/tmp/rocblas_solution_probe 2>&1 \
  | tee /public/home/xdzs2026_c250/profiles/EXP-056-rocblas-solution-index-audit/solution_probe.log
```

汇总：

```bash
python3 - <<'PY'
# Parse solution_probe.log and summarize count/min/max/known retained indices.
PY
```

## 结果

Environment/API facts:

- `librocblas.so` exports `rocblas_gemm_ex_get_solutions`, `rocblas_gemm_ex_get_solutions_by_type`, and `rocblas_set_solution_fitness_query`.
- `rocblas-bench` supports `--algo` and `--solution_index`, but the installed file lacks execute permission; running through `/lib64/ld-linux-x86-64.so.2` works for help output.
- `rocblas_gemm_ex` uses `solution_index` only when `algo == rocblas_gemm_algo_solution_index`; otherwise `solution_index <= 0` uses the default.
- `libtorch_hip.so` strings confirm PyTorch TunableOp already has `Gemm_Rocblas_<id>` candidates and calls `rocblas_gemm_ex_get_solutions_by_type()`.

Target BF16 TN shape solution counts:

| M | N | K | Solutions | Known retained/rejected indices present |
| ---: | ---: | ---: | ---: | --- |
| 14336 | 1 | 5120 | 1440 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 16384 | 1 | 5120 | 1440 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 34816 | 1 | 5120 | 1440 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 14336 | 2 | 5120 | 1440 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 16384 | 2 | 5120 | 1440 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 34816 | 2 | 5120 | 1440 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 14336 | 4 | 5120 | 1440 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 16384 | 4 | 5120 | 1440 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 34816 | 4 | 5120 | 1440 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 14336 | 8 | 5120 | 1440 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 16384 | 8 | 5120 | 1440 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 34816 | 8 | 5120 | 1440 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 14336 | 16 | 5120 | 1440 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 16384 | 16 | 5120 | 1440 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 34816 | 16 | 5120 | 1440 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 14336 | 128 | 5120 | 1438 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 16384 | 128 | 5120 | 1438 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 34816 | 128 | 5120 | 1319 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 14336 | 4096 | 5120 | 1319 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 16384 | 4096 | 5120 | 1319 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |
| 34816 | 4096 | 5120 | 1319 | `20846, 20848, 20849, 20854, 20857, 20981, 20982` |

Set-level observations:

- `N={1,2,4,8,16}` and `M={14336,16384,34816}` all return the same 1440 solution-index set.
- `N=128` returns two sets: `M={14336,16384}` have 1438 indices, while `M=34816` has 1319.
- `N=4096` returns the same 1319-index set for all three M values.

## 结论

- 是否建议改代码：暂不建议。This audit does not reveal a new service route beyond PyTorch TunableOp; it confirms TunableOp is already using rocBLAS solution-index selection.
- The legal solution list is broad and mostly shared across target shapes. The bottleneck is not lack of API access, but finding a better kernel/solution than already selected by TunableOp or providing a different custom implementation.
- Because EXP-005/006/027/049 already used TunableOp timing for the relevant retained/rejected shape families, rerunning solution-index selection alone is not a new optimization path.
- A direct vLLM wrapper around `rocblas_gemm_ex(..., rocblas_gemm_algo_solution_index, ...)` would likely duplicate PyTorch TunableOp behavior and add graph/compile integration risk; it should not be attempted without evidence that TunableOp overhead, not GEMM kernel time, is material.

## 回滚方式

No vLLM source path was modified. Delete `tools/experiments/rocblas_solution_probe.cpp` and `/public/home/xdzs2026_c250/profiles/EXP-056-rocblas-solution-index-audit/` to remove this audit.

## 经验复盘

- 有效做法：直接调用 `rocblas_gemm_ex_get_solutions()` can distinguish API capability from performance tuning and avoids service startup cost.
- 无效做法：treating solution-index API discovery as a new optimization route; PyTorch TunableOp already wraps the same rocBLAS mechanism.
- 踩坑：the installed `rocblas-bench` and `rocblas-gemm-tune` files lack execute bits, but can still show help via the ELF loader; do not mutate `/opt` permissions just for inspection.
- 环境事实：gfx936 BF16 TN target shapes expose 1319-1440 legal rocBLAS solution indices; retained TunableOp indices are valid members of those sets.
- 测试成本：one `hipcc` compile and one short DCU capability probe; no vLLM service startup, no benchmark, no wheel rebuild.
- 下一步建议：stop treating rocBLAS solution-index access as missing infrastructure; continue only if there is a different custom GEMM implementation path or profile evidence for another top hotspot.
- 固化判断：enter experiment record and update `experiments/INDEX.md`; no long-term guide update; no personal skill update threshold.
