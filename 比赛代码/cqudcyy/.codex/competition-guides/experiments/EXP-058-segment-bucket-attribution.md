# 实验：EXP-058 segment bucket attribution

- 日期：2026-07-09
- 主协调线程：当前 Codex goal 线程
- worktree 实验线程：无
- 验证线程：当前线程只读分析
- 分支或提交：当前工作树，EXP-057 row 已回滚
- 优化方向：HIPOPS timeline / input-bucket hotspot attribution
- 风险等级：profiling-only
- 改动摘要：无源码改动；复制 EXP-029 的 `all1_trace.db` 到 `/tmp`，解析 HIPOPS 明细表并按 `>200ms` gap 切分 segment，将 6 个非平凡 segment 与 `run_throughput.sh all 1` 的三档顺序对齐，得到分档 kernel class 占比。
- 关键代码路径：`/public/home/xdzs2026_c250/profiles/EXP-029-all1-postretained-profile/run-20260708-204537/all1_trace.db`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。本实验只读 profile，不作为收益结论。
- 是否使用 custom kernel：否
- 是否使用自定义环境变量：否
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否

## 命令与日志

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-058-segment-bucket-attribution
```

分析命令：

```bash
cp /public/home/xdzs2026_c250/profiles/EXP-029-all1-postretained-profile/run-20260708-204537/all1_trace.db /tmp/exp058_all1_trace.db
python3 - <<'PY' > /public/home/xdzs2026_c250/profiles/EXP-058-segment-bucket-attribution/summary.log
# Read HIPOPS_* and STR_TABLE TYPE=6.
# Split timeline by gaps >200 ms.
# Classify Cijk, attention, chunk and artifact-side kernels.
# Pair nontrivial segments with 4-8K / 8-16K / 16-32K all1 order.
PY
rm -f /tmp/exp058_all1_trace.db
```

主要输出：

```text
/public/home/xdzs2026_c250/profiles/EXP-058-segment-bucket-attribution/summary.log
```

## 结果

Trace facts:

- HIPOPS events：667,612
- Timeline span：134.563 s
- Segments by gap `>200ms`：7，其中 segment 0 是 8 ms preamble，后 6 个 segment 与三档 all1 的 phase A/B 对齐。
- `HIPOPS.Name` 是文本数字 ID，需要通过 `STR_TABLE(STR_ID, STR_NAME, TYPE=6)` 映射 kernel name。

Bucket pair summary:

| 输入长度档 | Kernel total ms | Cijk ms | Attention ms | Chunk ms | Artifact ms | Cijk share | Attention share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4k-8k | 21570.258 | 14253.479 | 1214.986 | 3239.182 | 1104.443 | 66.08% | 5.63% |
| 8k-16k | 24534.266 | 17853.178 | 3484.750 | 210.965 | 1497.118 | 72.77% | 14.20% |
| 16k-32k | 21428.134 | 11972.499 | 6057.345 | 315.929 | 1252.023 | 55.87% | 28.27% |

Throughput metrics from the same `all 1` log:

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 |
| --- | ---: | ---: | ---: |
| 4k-8k | 12.54 | 1858.84 ms | 47.78 ms |
| 8k-16k | 10.13 | 3763.48 ms | 49.03 ms |
| 16k-32k | 2.79 | 6152.96 ms | 49.87 ms |

Top segment facts:

- 4k-8k phase B：`Cijk_MT32x16x4` 60.06% kernel time；attention_2d 4.51%。
- 8k-16k phase B：`Cijk_MT32x16x4` 46.54%，`Cijk_MT256_WGM5` 12.95%，attention_2d 10.88%。
- 16k-32k phase B：attention_2d 26.96%，`Cijk_MT256_WGM5` 24.72%，`Cijk_MT256_WGM1` 14.49%，`Cijk_MT32x16x4` 13.04%。

## 结论

- 是否建议改代码：否，本轮只读分析。
- 4k-8k 和 8k-16k 仍主要受 Cijk/GEMM 支配；继续在这两档提升吞吐需要真正的 GEMM/custom-kernel 路线，而不是周边 pointwise/reduction 或 runtime knobs。
- 16k-32k 的热点结构不同：attention_2d 在分档 segment 中占约 28.27%，明显高于全局汇总中的 attention share。若下一步重开 attention，目标应限定为长上下文 prefill `attention_2d`，且必须是不同于 EXP-014/EXP-023 的实现路径或 launch-meta 证据。
- 该实验不证明收益，只提供任务准入证据。

## 回滚方式

无源码改动。`/tmp/exp058_all1_trace.db` 已删除；删除 `/public/home/xdzs2026_c250/profiles/EXP-058-segment-bucket-attribution/` 即可清理分析产物。

## 经验复盘

- 有效做法：按 HIPOPS gap 切 segment 后再与 throughput 日志三档顺序对齐，比全局 kernel 汇总更能看出分档瓶颈差异。
- 无效做法：把 all1 全局汇总直接外推到每个输入长度档；16k-32k 中 attention_2d 占比被全局汇总稀释。
- 踩坑：`HIPOPS.Name` 是文本数字 ID，必须转换为整数后通过 `STR_TABLE.STR_ID` 映射；否则所有 kernel 都会被误分到 `other`。
- 环境事实：EXP-029 的 all1 trace 能低成本复用做分档 attribution，无需重新启动服务或占用 DCU。
- 测试成本：无服务启动、无 DCU workload；复制 132 MiB DB 到 `/tmp` 并解析约数秒。
- 下一步建议：保留 GEMM 作为 4k-8k/8k-16k 主线；若针对 16k-32k，应以新 profile 证据重开长上下文 `attention_2d` prefill tiling/launch route，而不是重复全局 attention backend replacement。
- 固化判断：进入单次实验记录并更新 `experiments/INDEX.md`；不更新长期指南；未达到 skill 更新门槛。
