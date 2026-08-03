# 实验：EXP-059 attention active row mask

- 日期：2026-07-09
- 主协调线程：当前 Codex goal 线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：当前工作树，基于 EXP-058 分档 attribution 证据
- 优化方向：Triton unified attention prefill row masking
- 风险等级：高风险 attention kernel 逻辑改动
- 改动摘要：临时修改 `kernel_unified_attention_2d`，当 `BLOCK_M` 不是 `num_queries_per_kv` 的整数倍时，只计算 `BLOCK_Q * num_queries_per_kv` 个有效 query-head rows，并把 `max_seq_prefix_len` / sliding-window `qpos_hi` 改为按有效 rows 计算。服务级 `all 10` 无收益后已回滚源码并重建安装默认 wheel。
- 关键代码路径：
  - `vllm/v1/attention/ops/triton_unified_attention.py`
  - `tools/experiments/exp059_attention_active_rows_probe.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。候选只改变数学等价 attention kernel 中无效/重复 rows 的处理方式。
- 是否使用 custom kernel：否，修改仓库已有 Triton attention kernel。
- 是否使用自定义环境变量：沿用当前候选 TunableOp 环境。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否

## 命令与日志

Standalone probe：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python3 tools/experiments/exp059_attention_active_rows_probe.py --warm 4 --iters 10
```

候选构建和安装：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

候选日志：

```text
/tmp/exp059_active_rows_patched_probe_10iters.log
/tmp/exp059_active_rows_baseline_probe_10iters.log
/tmp/vllm_cscc_build_exp059_active_rows_20260709T102206Z.log
/tmp/vllm_cscc_install_exp059_active_rows_20260709T102428Z.log
/public/home/xdzs2026_c250/profiles/EXP-059-attention-active-row-mask/service-smoke-20260709-182547
```

服务验证：

```bash
cd /public/home/xdzs2026_c250/testdata
setsid ./start_vllm.sh > <run>/service.log 2>&1 &
curl http://127.0.0.1:8001/v1/chat/completions ...
./run_throughput.sh all 1
./run_throughput.sh all 10
```

回滚后重装：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
cd /tmp
python3 - <<'PY'
import pathlib
import vllm
from vllm.v1.attention.ops import triton_unified_attention as tua
text = pathlib.Path(tua.__file__).read_text()
print("has_active_query_row", "active_query_row" in text)
PY
```

回滚日志：

```text
/tmp/vllm_cscc_build_reinstall_after_exp059_20260709T104337Z.log
/tmp/vllm_cscc_install_reinstall_after_exp059_20260709T104534Z.log
```

回滚验证：installed package `has_active_query_row False`；服务停止后 `hy-smi` VRAM 0%。

## Standalone 结果

Correctness:

| Variant | N | Correctness | Max abs | Mean abs |
| --- | ---: | --- | ---: | ---: |
| patched | 257 | pass | 0.015625 | 0.000164 |
| baseline | 257 | pass | 0.015625 | 0.000164 |

10-iteration timing:

| N tokens | Baseline mean ms | Patched mean ms | Relative |
| ---: | ---: | ---: | ---: |
| 7574 | 15.3030 | 15.2083 | 0.994 |
| 13962 | 49.8198 | 49.4123 | 0.992 |
| 20574 | 106.6436 | 105.7046 | 0.991 |

判断：standalone 有约 0.6%-0.9% microbench 收益，且小 N reference 正确性通过。

## 服务结果

服务事实：

- Curl cold/warm：HTTP 200，13.865642 s / 0.124659 s
- `./run_throughput.sh all 1` 完成 1/1、无失败
- `./run_throughput.sh all 10` 完成 10/10、无失败
- 候选验证后已停止服务并回滚源码 / wheel

`./run_throughput.sh all 1`:

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 备注 |
| --- | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 12.71 | 1856.17 ms | 46.75 ms | 1/1 | 正常 |
| 8k-16k | 10.26 | 3752.66 ms | 47.88 ms | 1/1 | 正常 |
| 16k-32k | 2.80 | 6152.27 ms | 48.82 ms | 1/1 | 正常 |

`./run_throughput.sh all 10`:

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | EXP-017/057 comparator | 备注 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 4k-8k | 19.02 | 1911.08 ms | 46.91 ms | 10/10 | 19.03-19.04 / ~1912-1914 / 46.86-46.92 | 持平或略低 |
| 8k-16k | 14.68 | 4429.95 ms | 48.22 ms | 10/10 | 14.68-14.69 / ~4419-4423 / 48.19 | 持平或略低 |
| 16k-32k | 9.79 | 6790.58 ms | 49.68 ms | 10/10 | 9.80 / ~6781-6788 / 49.59-49.63 | 持平或略低 |

## 精度结果

未运行 accuracy。服务级 `all 10` 没有收益，继续精度验证不能挽救该候选。

## 结论

- 是否建议合并：否，已回滚。
- 是否需要继续 profiling：不针对 inactive-row mask 继续。该优化的 standalone 收益太小，未转化为服务级吞吐或 TTFT 改善。
- 已知风险：虽然 masked rows 在 Qwen `num_queries_per_kv=6`、`BLOCK_M=64` 下看起来是重复/无效计算，但修改 query coverage 和 prefix length 属于 attention kernel 逻辑改动，收益不足以承担保留风险。
- 回滚方式：已恢复 `vllm/v1/attention/ops/triton_unified_attention.py` 原逻辑，重建并强制安装回滚后的 wheel；installed package 验证不含 `active_query_row`。

## 经验复盘

- 有效做法：从 EXP-058 的分档 attention_2d 证据出发，先做 standalone correctness/timing，再进入 build/service `all 1` 和 `all 10`，避免只凭 microbench 保留高风险 attention 改动。
- 无效做法：屏蔽 `BLOCK_M=64` 中因 `num_queries_per_kv=6` 产生的尾部重复 rows，standalone 只有约 0.6%-0.9% 收益，服务级无收益。
- 踩坑：Triton JITFunction 不能直接 `inspect.getsource()`，installed wheel 验证应读取 `tua.__file__` 对应源码文本。
- 环境事实：服务级 `all 10` 对小于 1% 的 attention microbench 收益不敏感，尤其当前主要瓶颈仍是 GEMM/Cijk。
- 测试成本：standalone A/B 约 1.5 分钟；候选 build/install；一次服务启动；`all 1`；`all 10`；回滚 build/install。
- 下一步建议：不要重复 inactive-row mask。若继续 attention，需要更大机制收益，例如新的 16-32K prefill kernel 实现，而不是细小 row mask；主线仍应回到 GEMM/Cijk 或新的服务级 top hotspot。
- 固化判断：进入单次实验记录并更新 `experiments/INDEX.md`；不更新长期指南；未达到 skill 更新门槛。
