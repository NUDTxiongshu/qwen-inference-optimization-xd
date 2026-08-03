# 实验：EXP-049 TunableOp N=128 capture rows

- 日期：2026-07-09
- 主协调线程：当前 Codex goal 线程
- worktree 实验线程：无
- 验证线程：当前线程串行验证
- 分支或提交：`28d67d4`
- 优化方向：PyTorch TunableOp / rocBLAS GEMM solution
- 风险等级：低风险 runtime CSV 配置实验
- 改动摘要：临时向 `tools/vllm-rocm/tunableop_results0.csv` 追加 3 条 fresh-process A/B 更快的 `N=128` BF16 TN GEMM rows；服务验证无收益后已移除这些 rows。
- 关键代码路径：`tools/vllm-rocm/tunableop_results0.csv`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；只测试 PyTorch TunableOp 对 rocBLAS solution 的非持久化运行时选择。
- 是否使用 custom kernel：否。
- 是否使用自定义环境变量：使用既有 TunableOp CSV 加载环境；离线 tuning 使用 `PYTORCH_TUNABLEOP_TUNING=1`，服务验证使用 tuning disabled 加载 CSV。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 命令与日志

- 构建命令：无源码改动，未重建 wheel。
- 安装命令：无源码改动，沿用 EXP-048 后已重建并安装的默认 wheel。
- 离线 tuning 命令：见 `/public/home/xdzs2026_c250/profiles/EXP-049-tunableop-n128-capture-rows/tune_n128.log`。
- fresh-process A/B 命令：见 `/public/home/xdzs2026_c250/profiles/EXP-049-tunableop-n128-capture-rows/fresh_ab_n128.log`。
- 服务启动命令：`cd /public/home/xdzs2026_c250/testdata && ./start_vllm.sh`。
- API smoke 命令：`curl http://127.0.0.1:8001/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"Qwen3.5-27B","messages":[{"role":"user","content":"ping"}],"temperature":0.0,"max_tokens":1}'`。
- 测试命令：`cd /public/home/xdzs2026_c250/testdata && ./run_throughput.sh all 1`。
- 日志路径：`/public/home/xdzs2026_c250/profiles/EXP-049-tunableop-n128-capture-rows/`。

## 离线结果

Tuning 生成的候选 rows：

| Shape | Tuning solution | Tuning time ms |
| --- | --- | ---: |
| `tn_16384_128_5120` | `Default` | 0.207582 |
| `tn_34816_128_5120` | `Gemm_Rocblas_20846` | 0.43251 |
| `tn_14336_128_5120` | `Gemm_Rocblas_20844` | 0.186573 |
| `tn_5120_128_6144` | `Gemm_Rocblas_20982` | 0.0756912 |
| `tn_5120_128_17408` | `Gemm_Rocblas_20982` | 0.202294 |

Fresh-process A/B 结果：

| Shape | Default mean ms | Candidate mean ms | 结论 |
| --- | ---: | ---: | --- |
| `(128,5120,16384)` | 0.243405 | 0.249977 | 拒绝，更慢 |
| `(128,5120,34816)` | 0.551938 | 0.490118 | 离线更快 |
| `(128,5120,14336)` | 0.219670 | 0.222701 | 拒绝，更慢 |
| `(128,6144,5120)` | 0.131350 | 0.116058 | 离线更快 |
| `(128,17408,5120)` | 0.345544 | 0.247199 | 离线更快 |

临时追加到 CSV 的 rows：

```text
GemmTunableOp_BFloat16_TN,tn_34816_128_5120_ld_5120_5120_34816,Gemm_Rocblas_20846,0.43251
GemmTunableOp_BFloat16_TN,tn_5120_128_6144_ld_6144_6144_5120,Gemm_Rocblas_20982,0.0756912
GemmTunableOp_BFloat16_TN,tn_5120_128_17408_ld_17408_17408_5120,Gemm_Rocblas_20982,0.202294
```

## 服务启动观察

- 首次 `curl max_tokens=1`：HTTP 200，`TIME_TOTAL=134.285889`。
- 第二次 `curl max_tokens=1`：HTTP 200，`TIME_TOTAL=0.131118`。
- `Initial profiling/warmup run took 190.36 s`。
- `Available KV cache memory: 6.44 GiB`。
- `GPU KV cache size: 25,872 tokens`。
- 因 Mamba cache blocks，cudagraph capture sizes 从 256 capped 到 128。

以上启动事实比默认保留候选更差，说明即使部分 N=128 row 离线更快，也可能增加 warmup/capture 或内存压力。

## 性能结果

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 12.71 | 1856.21 ms | 46.73 ms | 1/1 | 未单独采样 | 与 EXP-038 默认 all1 基本持平 |
| 8k-16k | 10.24 | 3758.92 ms | 48.09 ms | 1/1 | 未单独采样 | 与 EXP-038 默认 all1 基本持平 |
| 16k-32k | 2.80 | 6149.33 ms | 48.82 ms | 1/1 | 未单独采样 | 与 EXP-038 默认 all1 基本持平 |

## 精度结果

未运行 accuracy。原因：`all 1` 已显示无服务级收益，且启动/KV capacity 变差；按低风险 runtime 参数实验准入规则直接拒绝并回滚。

## 结论

- 是否建议合并：否。
- 是否需要继续 profiling：否，当前 N=128 capture-size CSV 扩展路线不值得继续。
- 已知风险：离线 TunableOp microbench 不能代表服务级 graph replay、warmup 和内存行为；本轮 KV cache size 降至 25,872 tokens，低于默认保留候选常见的约 27,440 tokens。
- 回滚方式：移除上述 3 条 `N=128` rows；已回滚，`tools/vllm-rocm/tunableop_results0.csv` 不再包含 EXP-049 追加项。

## 经验复盘

- 有效做法：对 tuning 输出再做 fresh-process A/B，避免保留 tuning 噪声更差的 rows。
- 无效做法：即使 fresh-process A/B 中 `M=34816`、down/gate 相关 N=128 rows 有明显 microbench 优势，服务级 `all 1` 仍没有吞吐或 TPOT 收益。
- 踩坑：N=128 rows 可能改变 warmup/capture 内存压力，导致 KV cache capacity 降低；服务启动事实必须和吞吐指标一起看。
- 环境事实：本轮服务可启动并通过 OpenAI-compatible curl，但首个请求耗时 134 s，warmup/profile 阶段 190.36 s。
- 测试成本：离线 tuning 约 8 分钟以上，服务启动约 10 分钟，`all 1` 三档约数分钟。
- 下一步建议：不要继续扩展 TunableOp CSV 到 N=128 capture rows；若继续 GEMM，转向新的 gfx936/BW200 native kernel 或重新 profile 找更可控热点。
- 固化判断：进入单次实验记录并更新 `experiments/INDEX.md` 的 TunableOp 方向；不更新长期指南；未达到更新 personal skill 的门槛。
