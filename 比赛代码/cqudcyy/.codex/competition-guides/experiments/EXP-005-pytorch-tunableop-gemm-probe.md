# 实验：EXP-005 pytorch-tunableop-gemm-probe

- 日期：2026-07-08
- 主协调线程：当前线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`main` / `99d6583`，工作区包含既有未提交文档与版本文件改动，以及 EXP-002 的 `setup.py` packaging 改动
- 优化方向：rocBLAS/Tensile solution 选择入口只读审计后的 PyTorch TunableOp GEMM probe
- 风险等级：低风险 runtime backend selection probe；未修改 vLLM source routing
- 改动摘要：无源码改动；生成 PyTorch TunableOp results CSV，覆盖 Qwen3.5 target BF16 GEMM shapes `N={1,2,4}, K=5120, M={16384,34816}`
- 关键代码路径：PyTorch ROCm TunableOp (`torch.cuda.tunable`)，`/usr/local/lib/python3.10/dist-packages/torch/include/ATen/hip/tunable/GemmRocblas.h`，`vllm/model_executor/layers/utils.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。TunableOp 选择 rocBLAS/hipBLASLt GEMM implementation/solution，保持 GEMM 数学语义。
- 是否使用 custom kernel：否；使用 PyTorch/ROCm 内置 TunableOp 与 rocBLAS solution indexes
- 是否使用自定义环境变量：probe 使用 `PYTORCH_TUNABLEOP_ENABLED=1`、`PYTORCH_TUNABLEOP_TUNING=0`、`PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/profiles/EXP-005/tunableop_results%d.csv`；确认收益后已将 CSV 固化到 `tools/vllm-rocm/tunableop_results0.csv`，并更新 `/public/home/xdzs2026_c250/testdata/start_vllm.sh` 默认加载 `${VLLM_REPO_DIR}/tools/vllm-rocm/tunableop_results%d.csv`
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否

## 命令与日志

- TunableOp audit facts:
  - PyTorch exposes `torch.cuda.tunable`.
  - `GemmTunableOp` registers `Default`, rocBLAS solutions, and hipBLASLt solutions when enabled.
  - `GemmRocblas.h` calls `rocblas_gemm_ex(... rocblas_gemm_algo_solution_index, solution_)`.
  - With tuning disabled and a valid CSV loaded, missing shapes fall back to default instead of tuning at runtime.

- Microbenchmark/tuning command summary:

```bash
cd /public/home/xdzs2026_c250/testdata
python3 - <<'PY'
# BF16 torch.nn.functional.linear for shapes:
# (N, K, M) in (1,2,4) x 5120 x (16384,34816)
# 1. measure default
# 2. enable torch.cuda.tunable with max tuning iterations 8 and duration 5 ms
# 3. invoke each shape once to tune
# 4. measure post-tune in the same process
PY
```

- Generated file:

```text
/public/home/xdzs2026_c250/profiles/EXP-005/tunableop_results0.csv
```

- CSV contents:

```text
Validator,PT_VERSION,2.10.0
Validator,HIP_VERSION,603
Validator,HIPBLASLT_VERSION,1000-a6254b89-dirty
Validator,GCN_ARCH_NAME,gfx936:sramecc+:xnack-
Validator,ROCBLAS_VERSION,4.3.0.ef408db7-dirty
GemmTunableOp_BFloat16_TN,tn_16384_1_5120_ld_5120_5120_16384,Gemm_Rocblas_20849,0.1373
GemmTunableOp_BFloat16_TN,tn_34816_1_5120_ld_5120_5120_34816,Gemm_Rocblas_20849,0.27676
GemmTunableOp_BFloat16_TN,tn_16384_2_5120_ld_5120_5120_16384,Default,0.13828
GemmTunableOp_BFloat16_TN,tn_34816_2_5120_ld_5120_5120_34816,Default,0.27938
GemmTunableOp_BFloat16_TN,tn_16384_4_5120_ld_5120_5120_16384,Gemm_Rocblas_20854,0.14518
GemmTunableOp_BFloat16_TN,tn_34816_4_5120_ld_5120_5120_34816,Gemm_Rocblas_20854,0.2951
```

- Fresh-process load check:

```bash
cd /public/home/xdzs2026_c250/testdata
PYTORCH_TUNABLEOP_ENABLED=1 \
PYTORCH_TUNABLEOP_TUNING=0 \
PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/profiles/EXP-005/tunableop_results%d.csv \
python3 - <<'PY'
import math, torch
import torch.cuda.tunable as tunable
print('enabled', tunable.is_enabled(), 'tuning', tunable.tuning_is_enabled())
# run one BF16 linear shape and print timing/results
PY
```

  - 结果：`enabled True`，`tuning False`；validators load successfully；`N=1,K=5120,M=16384` timing `0.13158 ms`；`tunable.get_results()` shows all six CSV entries.

- Service validation with TunableOp:

```bash
cd /public/home/xdzs2026_c250/testdata
PYTORCH_TUNABLEOP_ENABLED=1 \
PYTORCH_TUNABLEOP_TUNING=0 \
PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/profiles/EXP-005/tunableop_results%d.csv \
./start_vllm.sh
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.5-27B","messages":[{"role":"user","content":"ping"}],"temperature":0.0,"max_tokens":1}'
./run_throughput.sh all 10
./run_accuracy.sh hotpotqa 10
./run_accuracy.sh retrieval_multi_point 10
```

  - Logs: `/public/home/xdzs2026_c250/profiles/EXP-005/service-tunable-20260708/`
  - First curl: HTTP 200, `TIME_TOTAL=106.698305` seconds.
  - Second curl: HTTP 200, `TIME_TOTAL=0.126475` seconds.
  - Accuracy: `hotpotqa 10` score `67.71`; `retrieval_multi_point 10` accuracy `100.00`.

- Matched no-Tunable control:

```bash
cd /public/home/xdzs2026_c250/testdata
./start_vllm.sh   # prior to adding the default TunableOp env block
./run_throughput.sh all 10
```

  - Logs: `/public/home/xdzs2026_c250/profiles/EXP-005/service-control-20260708/`
  - First curl: HTTP 200, `TIME_TOTAL=13.872884` seconds.
  - Second curl: HTTP 200, `TIME_TOTAL=0.125718` seconds.

- High-risk validation with startup-script default TunableOp env:

```bash
cd /public/home/xdzs2026_c250/testdata
./start_vllm.sh
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.5-27B","messages":[{"role":"user","content":"ping"}],"temperature":0.0,"max_tokens":1}'
./run_throughput.sh 4-8K 10
./run_throughput.sh 8-16K 20
./run_throughput.sh 16-32K 15
./run_accuracy.sh hotpotqa 10
./run_accuracy.sh gov_report 10
./run_accuracy.sh retrieval_multi_point 10
./run_accuracy.sh aggregation_keyword_aggregation 10
```

  - Logs: `/public/home/xdzs2026_c250/profiles/EXP-005/highrisk-20260708/`
  - Warm curl x2: HTTP 200, one-token completions.
  - Initial accuracy attempt after throughput failed because the service process had exited at `02:29:50` with `Shutdown initiated (timeout=0)` / `EngineCore died unexpectedly`. The accuracy wrapper printed empty tables and did not propagate the OpenCompass connection failure.
  - Restarted service and reran accuracy. `hotpotqa`, `gov_report`, and `retrieval_multi_point` passed. `aggregation_keyword_aggregation` failed once when the service was started as a normal background child of the Codex shell; rerunning with service launched in a separate session via `setsid ./start_vllm.sh` produced a valid `100.00` score and the service stayed live afterward.
  - Launcher note: for Codex-managed background validation, start the service in a separate session so client-side OpenCompass failures or process-group cleanup cannot kill the service and create false accuracy failures.

## Microbenchmark Results

| Shape `(N,K,M)` | Default ms | Tuned ms | Ratio | Tuned solution |
| --- | ---: | ---: | ---: | --- |
| `(1,5120,16384)` | 0.238186 | 0.132284 | 0.555 | `Gemm_Rocblas_20849` |
| `(1,5120,34816)` | 0.497516 | 0.272688 | 0.548 | `Gemm_Rocblas_20849` |
| `(2,5120,16384)` | 0.133090 | 0.133064 | 1.000 | `Default` |
| `(2,5120,34816)` | 0.274084 | 0.274328 | 1.001 | `Default` |
| `(4,5120,16384)` | 0.139664 | 0.138794 | 0.994 | `Gemm_Rocblas_20854` |
| `(4,5120,34816)` | 0.289692 | 0.288842 | 0.997 | `Gemm_Rocblas_20854` |

## 性能结果

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 16.26 | 4523.23 ms | 48.97 ms | 10/10 | 95% observed during validation | TunableOp CSV loaded, tuning disabled |
| 8k-16k | 8.96 | 15619.24 ms | 50.31 ms | 10/10 | 95% observed during validation | TunableOp CSV loaded, tuning disabled |
| 16k-32k | 3.46 | 28688.74 ms | 51.77 ms | 10/10 | 95% observed during validation | TunableOp CSV loaded, tuning disabled |

High-risk validation, larger sample:

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 16.27 | 4525.62 ms | 48.93 ms | 10/10 | 96% observed with model resident | TunableOp CSV loaded, tuning disabled |
| 8k-16k | 9.20 | 15634.13 ms | 50.29 ms | 20/20 | 96% observed with model resident | TunableOp CSV loaded, tuning disabled |
| 16k-32k | 3.10 | 28702.16 ms | 51.66 ms | 15/15 | 96% observed with model resident | TunableOp CSV loaded, tuning disabled |

Matched no-Tunable control:

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 备注 |
| --- | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 12.22 | 4546.84 ms | 69.32 ms | 10/10 | Control service, no TunableOp env |
| 8k-16k | 7.24 | 15632.84 ms | 70.78 ms | 10/10 | Control service, no TunableOp env |
| 16k-32k | 3.22 | 28712.40 ms | 72.06 ms | 10/10 | Control service, no TunableOp env |

Small-sample delta:

| 输入长度档 | Output Tokens/s delta | TPOT P99 delta | TTFT P99 delta |
| --- | ---: | ---: | ---: |
| 4k-8k | +33.1% | -29.4% | -0.5% |
| 8k-16k | +23.8% | -28.9% | -0.1% |
| 16k-32k | +7.5% | -28.2% | -0.1% |

## 精度结果

| 任务类别 | Baseline | 当前方案 | Delta | 精度系数 |
| --- | ---: | ---: | ---: | ---: |
| 问答 |  | hotpotqa 10: 67.71 |  |  |
| 摘要 |  | gov_report 10: 34.72 |  |  |
| 检索 |  | retrieval_multi_point 10: 100.00 |  |  |
| 聚合 |  | aggregation_keyword_aggregation 10: 100.00 |  |  |

## 结论

- 是否建议合并：建议保留当前候选。Matched `all 10` validation shows throughput improvement in all three buckets, TPOT P99 drops by about 28-29%, completion remains 10/10, and accuracy smoke tasks pass. High-risk validation keeps TPOT P99 near 49-52 ms with 0 failed throughput requests and four accuracy datasets passing after isolating the service launcher.
- 是否需要继续 profiling：需要继续找下一条优化路径；当前 TunableOp 明显改善 TPOT，但 16k-32k high-risk throughput remains `3.10 tok/s`, far below leaderboard target `14.26 tok/s`.
- 已知风险：Tuning itself is expensive (`N=1` shapes took about 34s and 65s to tune), so service must run with `PYTORCH_TUNABLEOP_TUNING=0`; runtime tuning during official evaluation would harm TTFT and produce new files. CSV validators bind it to the local PyTorch/HIP/rocBLAS stack. Codex background service launch should use an isolated session for long validation; otherwise process-group cleanup can create false service-death accuracy failures.
- 回滚方式：set `PYTORCH_TUNABLEOP_ENABLED=0`, remove the `PYTORCH_TUNABLEOP_*` exports from `/public/home/xdzs2026_c250/testdata/start_vllm.sh`, and optionally delete `tools/vllm-rocm/tunableop_results0.csv`. No model or scheduler code rollback is required.

## 经验复盘

- 有效做法：Use PyTorch TunableOp as a safe rocBLAS solution-selection probe after custom `wvSplitK` and AITer paths were rejected. Keep tuning offline/microbenchmark only, then load CSV with tuning disabled.
- 无效做法：Do not enable `PYTORCH_TUNABLEOP_TUNING=1` in vLLM service; tuning latency is far too high for TTFT.
- 踩坑：`tunable.get_filename()` may print empty when filename is supplied via env, but the CSV still loads and `get_results()` confirms entries.
- 踩坑：The accuracy wrapper can print an empty final table and still exit 0 when OpenCompass failed internally. Check `accuracy_debug/opencompass_run.log` and rerun against a live service before treating blank accuracy rows as real scores. For Codex-managed background service runs, launch with `setsid ./start_vllm.sh > log 2>&1 &` to avoid client process-group cleanup killing the service.
- 环境事实：For BF16 `TN` target shapes on `gfx936`, rocBLAS solution `20849` is much faster than default for `N=1`; `N=2` defaults remain best; `N=4` solution `20854` is roughly neutral in microbenchmark.
- 测试成本：One bounded tuning run took about 3 minutes; fresh-process load check took about 20 seconds. High-risk throughput plus accuracy reruns took about 40 minutes, mostly service load and long-context throughput.
- 下一步建议：Keep TunableOp default env, then move to the next compliant decode/prefill bottleneck because this experiment alone does not approach the 16k-32k leaderboard target.
- 固化判断：This is a real optimization loop with service-level benefit. Keep the experience in this experiment file and update the repository runbook with both the runtime env requirement and the isolated background-launch note. Do not update the personal skill yet; repo guides remain the source of truth.
