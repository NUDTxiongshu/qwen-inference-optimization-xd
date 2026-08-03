# 实验：EXP-032 cudagraph-kernel-neighborhood

- 日期：2026-07-08
- 主协调线程：当前线程
- worktree 实验线程：无
- 验证线程：当前线程只读离线分析
- 分支或提交：`28d67d4` 后的实验层
- 优化方向：CUDAGraph replay kernel neighborhood analysis
- 风险等级：profiling-only
- 改动摘要：无源码改动；复制 EXP-029 的 hipprof SQLite DB 到 `/tmp`，解析 `HIPOPS` 明细表，按时间顺序分析 `Cijk MT32x16x4` 的邻近 kernel pattern 和 workload 分段。
- 关键代码路径：无直接改动；分析对象为 PyTorch BF16 matmul / rocBLAS / Tensile / TorchInductor fused kernels。
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。
- 是否使用 custom kernel：否。
- 是否使用自定义环境变量：否。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-029 只用 `hipkernel.csv` 聚合看到了 `Cijk MT32x16x4` 是最大热点；EXP-030 和 EXP-031 说明该 kernel name 是多 shape 聚合，且 rocBLAS API log 不能代表 CUDAGraph replay 频次。本轮尝试从 hipprof DB 的 kernel 时间序列中推断 `MT32x16x4` 属于哪些图回放邻近模式，为后续非 TunableOp GEMM 路线提供更细证据。

## 命令与日志

输入 DB：

```text
/public/home/xdzs2026_c250/profiles/EXP-029-all1-postretained-profile/run-20260708-204537/all1_trace.db
```

解析方式：

```bash
cp /public/home/xdzs2026_c250/profiles/EXP-029-all1-postretained-profile/run-20260708-204537/all1_trace.db /tmp/exp029_all1_trace_analysis.db
sqlite3 /tmp/exp029_all1_trace_analysis.db '.schema'
python3 - <<'PY'
# 读取 HIPOPS_* 表，使用 STR_TABLE TYPE=6 将 kernel Name ID 解析为真实名称，
# 再按 BeginNs 排序，统计 class total、gap-based segments 和 MT32 邻近 pattern。
PY
rm -f /tmp/exp029_all1_trace_analysis.db
```

原路径 SQLite 直接大范围 `group by` 超过 60 秒；复制到 `/tmp` 后解析 667,612 条 kernel events 约 1.4 秒。

## 结果

`HIPOPS` 明细表共有 667,612 条 kernel events，时间范围约 134.56 秒。按 kernel 总时间的 top 类别与 EXP-029 的 `hipkernel.csv` 聚合一致：

| 类别 | Calls | Total | Avg | 备注 |
| --- | ---: | ---: | ---: | --- |
| `Cijk MT32x16x4` | 158,862 | 24.791 s | 0.156 ms | 最大热点 |
| `Cijk MT256 WGM5` | 3,024 | 9.536 s | 3.154 ms | 次级 GEMM |
| `kernel_unified_attention_2d` | 576 | 9.238 s | 16.039 ms | prefill attention |
| `Cijk MT256 WGM1` | 3,792 | 5.711 s | 1.506 ms | 次级 GEMM |
| `chunk_fwd_kernel_o` | 6,516 | 3.766 s | 0.578 ms | FLA/chunk |

按 kernel 间 gap 分段，`gap > 200ms` 得到 7 个主要 workload segment。`MT32x16x4` 分布在 6 个长 segment 中，单段 `MT32` 总耗时约 0.931s 到 7.616s，说明它主要来自 benchmark 多轮请求和 CUDAGraph replay，而不是单个 prefill burst。

`MT32x16x4` 没有连续 run，158,862 次全部是单个 kernel 夹在其他 kernel 中。最常见的前后邻近 pattern：

| Count | Previous | Next |
| ---: | --- | --- |
| 29,664 | `triton_poi_fused__to_copy__unsafe_view_add_clone_mean_mul_pow_reshape_rocm_unquantized_gemm_rsqrt_silu_view_2` | `triton_red_fused__to_copy_add_mean_mul_pow_rocm_unquantized_gemm_rsqrt_3` |
| 29,664 | `triton_red_fused__to_copy_add_mean_mul_pow_rocm_unquantized_gemm_rsqrt_3` | `triton_poi_fused_mul_rocm_unquantized_gemm_silu_slice_4` |
| 19,776 | `triton_poi_fused_mul_rocm_unquantized_gemm_silu_slice_4` | `triton_red_fused__to_copy_add_copy__mean_mul_pow_rsqrt_5` |
| 19,776 | `triton_red_fused__to_copy_add_copy__mean_mul_pow_rsqrt_5` | `Cijk MT32x32x32 ...` |
| 9,888 | `triton_poi_fused_mul_rocm_unquantized_gemm_silu_slice_4` | `triton_red_fused__to_copy_add_copy__mean_mul_pow_rocm_unquantized_gemm_rsqrt_5` |

模型结构对照：

- Qwen3.5 text config：64 层，48 个 linear-attention 层，16 个 full-attention 层。
- hidden size 5120，MLP intermediate 17408，linear-attn `in_proj_qkvz` 输出 16384，`in_proj_ba` 输出 96。
- 邻近 kernel 名包含 `rocm_unquantized_gemm`、`rsqrt`、`silu_slice`，更像 dense MLP / linear-attn projection 周围的 compiled graph pattern，而不是独立 attention kernel。

## 结论

- 是否建议改代码：否，本轮只做离线证据细化。
- `MT32x16x4` 是 graph replay 中穿插在 RMSNorm / SiLU / GEMM fused pattern 周围的重复热点，不是孤立可替换 kernel。
- 该分析支持继续把 GEMM 作为主线，但不支持仅按 kernel name 做 TunableOp row 扩展。
- 后续更可行的低风险 probe 是 microbench 级别验证某些 shape 是否能通过 padding 或不同 batch shape 触发更快 kernel；若无收益，不应进入源码补丁。
- 回滚方式：无源码改动；`/tmp/exp029_all1_trace_analysis.db` 已删除。

## 经验复盘

- 有效做法：从 hipprof DB 的 `HIPOPS` 明细表解析真实 kernel 时间序列；`STR_TABLE TYPE=6` 可将 `Name` 字符串 ID 映射回 kernel 名。
- 无效做法：直接在原 profile DB 上做大范围 SQLite `group by`；原路径随机访问很慢，复制到 `/tmp` 后再解析更高效。
- 踩坑：导出的 `hiptrace.csv` 只是 HIP API 聚合，不是 timeline；时间序列要从 SQLite DB 读。
- 环境事实：`HIPOPS` 表中 `Name` 字段是文本形式的数字 ID，需要通过 `STR_TABLE` 映射。
- 测试成本：无服务启动；一次 132MB DB 复制和离线解析。
- 下一步建议：做 N=1/N=2 GEMM padding microprobe，验证是否存在不改语义的 shape-routing 机会。
- 固化判断：进实验记录并更新索引；暂不更新长期 guide 或 skill。
