# 实验：EXP-060 missed TunableOp row audit

- 日期：2026-07-09
- 主协调线程：当前 Codex goal 线程
- worktree 实验线程：无
- 验证线程：当前线程只读审计
- 分支或提交：当前工作树，基于 EXP-059 后已回滚源码补丁的状态
- 优化方向：PyTorch TunableOp / rocBLAS GEMM solution 覆盖审计
- 风险等级：profiling-only / documentation-only
- 改动摘要：无源码和 CSV 改动；重新解析 EXP-031 的 `ROCBLAS_LAYER=4` 服务日志，检查 `solution_index=0` 高频 shape、是否存在 `N=3` decode row，以及是否还有未被既有实验覆盖的高价值 TunableOp row。
- 关键代码路径：`tools/vllm-rocm/tunableop_results0.csv`（只读对照）、`/public/home/xdzs2026_c250/profiles/EXP-031-rocblas-service-shape-trace/run-20260708-211954/rocblas.log`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。本实验只做记录审计，不作为收益结论。
- 是否使用 custom kernel：否。
- 是否使用自定义环境变量：否；复用 EXP-031 已采集日志。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-059 后剩余 GEMM/Cijk 仍是主要瓶颈，但已有 TunableOp CSV 扩展路线多次被拒绝。本轮验证是否存在一个遗漏的服务级 `solution_index=0` 高频 row，例如 `N=3` 或其他未进入索引的 decode/capture shape，可以作为下一轮低风险 CSV 实验。

## 命令与日志

无构建、安装、服务启动或 benchmark。只读命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python3 - <<'PY'
import re, pathlib
p = pathlib.Path('/public/home/xdzs2026_c250/profiles/EXP-031-rocblas-service-shape-trace/run-20260708-211954/rocblas.log')
rows = []
for line in p.read_text(errors='replace').splitlines():
    vals = {}
    for key in ['M', 'N', 'K', 'solution_index', 'call_count']:
        m = re.search(r'\b' + re.escape(key) + r':\s*(-?\d+)', line)
        if m:
            vals[key] = int(m.group(1))
    if len(vals) == 5:
        rows.append((vals['call_count'], vals['M'], vals['N'], vals['K'], vals['solution_index']))
print('rows', len(rows), 'calls', sum(r[0] for r in rows))
print('N_values', sorted(set(N for _, M, N, K, sol in rows)))
print('n3_rows', [r for r in rows if r[2] == 3])
PY
```

输出摘要：

```text
rows 147 calls 35121
N_values [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 1685, 3489, 4096, 16384, 65536]
n3_rows []
```

## 审计结果

Top `solution_index=0` rows：

| call_count | M | N | K | 既有结论 |
| ---: | ---: | ---: | ---: | --- |
| 1792 | 5120 | 4096 | 17408 | prefill/down-proj class；EXP-031 已标为低优先级，EXP-057 证明单行 prefill microbench 收益不能转服务级收益 |
| 1792 | 5120 | 4096 | 6144 | prefill/down-proj class；同上 |
| 1344 | 96 | 4096 | 5120 | tiny projection，不是当前 GEMM 主瓶颈 |
| 656 | 248320 | 1 | 5120 | lm_head；EXP-008 found Default best，EXP-034 fused top-1 prototype 更慢 |
| 448 | 14336 | 4096 | 5120 | EXP-057：`rocblas-bench` 约 9.6% gain 但服务级 `all 10` 持平，row 已回滚 |
| 320 | 34816 | 128 | 5120 | EXP-049：capture-size row 服务级无收益且 KV cache capacity 变差 |
| 320 | 5120 | 128 | 17408 | EXP-049：capture-size row 服务级无收益 |
| 320 | 5120 | 128 | 6144 | EXP-049：capture-size row 服务级无收益 |
| 256 | 34816 | 8/16 | 5120 | EXP-027：fresh-process A/B 噪声级或更慢，不保留 |
| 256 | 5120 | 1/2/4/8 | 6144/17408 | EXP-008/012：decode down-projection small-batch rows 无收益或更慢 |

`N=24..120` 的大量 rows 是 CUDAGraph capture-size / warmup shape 系列。EXP-036 证明限制 capture sizes 到 `1 2 4` 只改善启动 capture 成本、不改善稳态吞吐；EXP-049 证明即使 `N=128` capture-size rows 有部分 fresh-process microbench 收益，服务级 `all 1` 也无收益且 KV cache capacity 变差。因此没有新的证据支持继续把 CSV 扩展到中间 capture-size rows。

当前保留 CSV rows：

```text
tn_16384_1_5120 -> Gemm_Rocblas_20849
tn_34816_1_5120 -> Gemm_Rocblas_20849
tn_16384_2_5120 -> Default
tn_34816_2_5120 -> Default
tn_16384_4_5120 -> Gemm_Rocblas_20854
tn_34816_4_5120 -> Gemm_Rocblas_20854
tn_16384_4096_5120 -> Gemm_Rocblas_20981
tn_34816_4096_5120 -> Gemm_Rocblas_20981
tn_14336_1_5120 -> Gemm_Rocblas_20849
```

## 性能结果

未运行 benchmark。原因：本轮没有候选配置或源码变更，审计结果没有发现可验证的新 TunableOp row。

## 精度结果

未运行 accuracy。原因同上。

## 结论

- 是否建议合并：无代码/CSV 候选可合并。
- 是否需要继续 profiling：GEMM 方向需要不同实现路径或更细 graph/submodule frequency attribution；不建议继续单行 TunableOp CSV 扩展。
- 已知风险：`ROCBLAS_LAYER=4` 的 `call_count` 不代表 CUDAGraph replay 频次，因此该审计只能排除明显遗漏 row，不能证明所有 graph replay shape 的真实权重。
- 回滚方式：无源码改动；删除本文件和索引条目即可回滚记录。

## 经验复盘

- 有效做法：用原始 EXP-031 日志重新抽取 `N_values` 和 top Default rows，可以快速排除“是否漏了 N=3 row”这类疑问。
- 无效做法：把 capture-size rows 当成新的 decode 热点继续调 CSV；既有 EXP-036/049 已显示这类路线服务级收益不足。
- 踩坑：解析 rocBLAS 日志不能假设字段顺序，`solution_index` 出现在 `M/N/K` 前面。
- 环境事实：EXP-031 服务日志没有任何 `N=3` row；`solution_index=0` 高频 rows 已被 EXP-008/012/027/031/034/036/049/057 覆盖或拒绝。
- 测试成本：只读解析和索引更新，未占用 DCU。
- 下一步建议：停止 TunableOp 单行漏网扩展；下一轮若继续 GEMM，应做 CUDAGraph replay GEMM 到 graph/submodule 的更细 attribution，或转向真正的 gfx936/BW200 custom GEMM kernel。若转向 attention，应只基于 EXP-058 的 16-32K segment 证据做 prefill attention 形状级 probe。
- 固化判断：进入单次实验记录并更新 `experiments/INDEX.md`；不更新长期指南；未达到更新 personal skill 的门槛。
