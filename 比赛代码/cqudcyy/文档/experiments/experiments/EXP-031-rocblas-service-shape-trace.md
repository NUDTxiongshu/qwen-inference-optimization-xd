# 实验：EXP-031 rocblas-service-shape-trace

- 日期：2026-07-08
- 分支或提交：`28d67d4` 后的实验层
- 风险等级：profiling-only / runtime shape audit
- 改动摘要：无源码改动；用 `ROCBLAS_LAYER=4` 记录服务启动和 `./run_throughput.sh all 1` 期间触发的 rocBLAS GEMM shape、solution 和 call_count。
- 关键代码路径：PyTorch BF16 matmul / rocBLAS / TunableOp；只读对照 `tools/vllm-rocm/tunableop_results0.csv`。
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。本实验只记录库层 GEMM shape，不作为收益结论。
- 是否使用 custom kernel：否。
- 是否使用自定义环境变量：仅本次 profiling 启动使用 `ROCBLAS_LAYER=4` 和 `ROCBLAS_LOG_PATH=<run_dir>/rocblas.log`；不属于候选运行配置。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-029 显示 `Cijk MT32x16x4` 是三档混合 trace 的最大 kernel hotspot，EXP-030 证明该 kernel name 对应多个 GEMM shape。本轮验证 rocBLAS 日志能否在服务级给出实际触发的 GEMM shape 清单，辅助判断哪些 shape 已被 TunableOp 覆盖、哪些仍可继续。

## 命令与日志

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-031-rocblas-service-shape-trace/run-20260708-211954
```

离线预检查确认：

```bash
ROCBLAS_LAYER=4 ROCBLAS_LOG_PATH=<path>/rocblas.log python3 - <<'PY'
# random bf16 matmul
PY
```

可输出类似：

```text
M: 16384, N: 2, K: 5120, solution_index: 0, call_count: 3
```

服务启动：

```bash
cd /public/home/xdzs2026_c250/testdata
ROCBLAS_LAYER=4 ROCBLAS_LOG_PATH=/public/home/xdzs2026_c250/profiles/EXP-031-rocblas-service-shape-trace/run-20260708-211954/rocblas.log \
setsid ./start_vllm.sh > /public/home/xdzs2026_c250/profiles/EXP-031-rocblas-service-shape-trace/run-20260708-211954/service-rocblas.log 2>&1 &
```

Ready 后两次 curl：

| curl | HTTP | time_total |
| --- | ---: | ---: |
| cold | 200 | 12.804818 s |
| warm | 200 | 0.139692 s |

测试：

```bash
./run_throughput.sh all 1
```

服务事实：

- selected backend：`TRITON_ATTN`
- GDN prefill backend：`Triton/FLA`
- model loading：51.2 GiB，318.009370 秒
- `torch.compile`：11.76 秒
- initial profiling/warmup：23.30 秒
- GPU KV cache size：27,440 tokens
- graph capture：8 秒，0.29 GiB
- stop 后：`hy-smi` VRAM 0%，无 vLLM / EngineCore 残留

## Workload 结果

`./run_throughput.sh all 1`：

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 |
| --- | ---: | ---: | ---: | ---: |
| 4k-8k | 12.68 | 1853.23 ms | 46.97 ms | 1/1 |
| 8k-16k | 10.23 | 3753.21 ms | 48.25 ms | 1/1 |
| 16k-32K | 2.79 | 6148.39 ms | 49.19 ms | 1/1 |

这些是带 rocBLAS logging 的 diagnostic 小样本结果，只用于确认服务可用和 shape audit，不作为收益判断。

## rocBLAS Shape 结果

`rocblas.log` 共 147 行，`call_count` 合计 35,121。注意：CUDAGraph replay 不会重新调用 rocBLAS API，因此该 `call_count` 是库 API 层记录，不等于 EXP-029 hipprof 中的 runtime kernel replay 次数。

Top call_count rows：

| call_count | M | N | K | solution_index | 备注 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1792 | 5120 | 4096 | 6144 | 0 | prefill/down-proj class |
| 1792 | 34816 | 4096 | 5120 | 20981 | prefill MLP, tuned row |
| 1792 | 5120 | 4096 | 17408 | 0 | prefill/down-proj class |
| 1344 | 96 | 4096 | 5120 | 0 | small projection |
| 1344 | 16384 | 4096 | 5120 | 20981 | prefill in-proj, tuned row |
| 656 | 248320 | 1 | 5120 | 0 | lm_head; EXP-008 found Default best |
| 448 | 14336 | 4096 | 5120 | 0 | prefill row; not retained |
| 320 | 34816 | 128 | 5120 | 0 | cudagraph/capture shape |
| 320 | 5120 | 128 | 17408 | 0 | cudagraph/capture shape |
| 320 | 5120 | 128 | 6144 | 0 | cudagraph/capture shape |

Known `MT32x16x4` candidates from EXP-030 that appear in service log:

| call_count | M | N | K | solution_index | Prior conclusion |
| ---: | ---: | ---: | ---: | ---: | --- |
| 656 | 248320 | 1 | 5120 | 0 | lm_head Default best in EXP-008 |
| 256 | 5120 | 1 | 6144 | 0 | rejected in EXP-008/012 family |
| 256 | 5120 | 2 | 6144 | 0 | rejected in EXP-012 |
| 256 | 5120 | 1 | 17408 | 0 | rejected in EXP-008/012 family |
| 256 | 34816 | 2 | 5120 | 0 | active CSV row uses Default |
| 192 | 96 | 2 | 5120 | 0 | tiny shape |
| 192 | 96 | 4 | 5120 | 0 | tiny shape |
| 192 | 96 | 8 | 5120 | 0 | tiny shape |
| 192 | 16384 | 2 | 5120 | 0 | active CSV row uses Default |
| 64 | 14336 | 2 | 5120 | 0 | rejected in EXP-008 |

## 结论

- 是否建议改代码：否，本轮只做 shape audit。
- `ROCBLAS_LAYER=4` 是有用的 shape 清单工具，可以替代 Python 层诊断补丁，避免源码改动。
- 该工具也有关键限制：它看不到 CUDAGraph replay 频次，因此不能直接解释 EXP-029 的 158,862 次 `MT32x16x4` kernel calls。
- 与 EXP-030 结合后，`MT32x16x4` 的服务相关 shape 基本都已在已有 TunableOp 实验中被覆盖、拒绝或属于 Default 最优；继续盲调 CSV 预期收益低。
- 下一步若继续 GEMM，需要非 TunableOp 路线，或者能把 CUDAGraph replay 中的具体 graph/shape 与 kernel call count 对齐的更细 profile 方法。

## 回滚方式

无源码改动。删除 `/public/home/xdzs2026_c250/profiles/EXP-031-rocblas-service-shape-trace/` 即可清理日志产物。

## 经验复盘

- 有效做法：先离线验证 `ROCBLAS_LAYER=4` 输出格式，再用于服务；普通服务加库层日志比 hipprof trace 更轻，但仍会拉长模型加载。
- 无效做法：把 rocBLAS `call_count` 当作 runtime kernel 次数；CUDAGraph replay 绕过 rocBLAS API。
- 踩坑：rocBLAS logging 下模型加载从约 260 秒级拉长到 318 秒，后续只应短窗口使用。
- 环境事实：服务级 shape 清单 147 行，出现大量 capture-size rows；active TunableOp rows `N=4096` 和 `N={1,2,4}` 的部分 target shape 正常命中对应 solution。
- 测试成本：一次普通服务启动、两次 curl、一次 `all 1`、一次服务停止；无 hipprof trace、无源码构建。
- 下一步建议：不要继续 GEMM CSV 扩展；考虑是否存在对 `lm_head`、down-proj 或 N=2 大投影的非 TunableOp kernel/fusion路线，但需要先做正确性与服务级收益评估。
- 固化判断：本次经验保留在 EXP-031，并同步到实验索引；暂不更新长期 guide 或个人 skill。
