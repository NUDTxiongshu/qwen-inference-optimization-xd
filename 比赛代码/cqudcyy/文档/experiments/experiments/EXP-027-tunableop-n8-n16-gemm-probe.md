# 实验：EXP-027 tunableop-n8-n16-gemm-probe

- 日期：2026-07-08
- 分支或提交：`28d67d4` 后的实验层
- 风险等级：microbenchmark-only
- 改动摘要：无源码改动；基于 EXP-007 untuned shape audit，对仍未覆盖的较大 `N=8/16` GEMM rows 做离线 TunableOp probe 和 fresh-process A/B。
- 关键代码路径：`tools/vllm-rocm/tunableop_results0.csv`（只读对照，未修改）
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。只做随机张量 GEMM microbenchmark。
- 是否使用 custom kernel：否；使用 PyTorch TunableOp / rocBLAS 现有 GEMM solution。
- 是否使用自定义环境变量：仅离线 microbench 使用 `PYTORCH_TUNABLEOP_ENABLED` / `PYTORCH_TUNABLEOP_TUNING` / `PYTORCH_TUNABLEOP_FILENAME`，没有改变服务运行配置。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-018 显示当前保留候选的最大热点回到 GEMM/Cijk，EXP-007 记录中仍有未覆盖的 `N=8/16` rows，且绝对工作量高于已拒绝的 down-projection rows。本轮验证这些 rows 是否存在 fresh-process 也稳定更快的 rocBLAS solution；若没有，不应添加 CSV row 或启动昂贵的服务验证。

候选 rows：

```text
tn_16384_8_5120
tn_16384_16_5120
tn_34816_8_5120
tn_34816_16_5120
tn_14336_8_5120
tn_14336_16_5120
```

## 命令与日志

输出目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-027/
```

调优命令形态：

```bash
cd /public/home/xdzs2026_c250/testdata
PYTORCH_TUNABLEOP_ENABLED=1 \
PYTORCH_TUNABLEOP_TUNING=1 \
PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/profiles/EXP-027/tunableop_candidate_n8n16_results%d.csv \
python3 - <<'PY'
# construct random bf16 x[N,K] and w[M,K], run x @ w.T
PY
```

第一次一次性调 6 个 shape 超过 120 秒 timeout，但已写出前 3 个 rows。随后分批用更短 tuning 限制补剩余 rows。fresh-process A/B 使用独立 Python 进程，默认路径为 `PYTORCH_TUNABLEOP_ENABLED=0`，候选路径为 `PYTORCH_TUNABLEOP_ENABLED=1` 且 `PYTORCH_TUNABLEOP_TUNING=0` 读取对应候选 CSV。

## Tuned Rows

```text
GemmTunableOp_BFloat16_TN,tn_16384_8_5120_ld_5120_5120_16384,Gemm_Rocblas_20982,0.15
GemmTunableOp_BFloat16_TN,tn_16384_16_5120_ld_5120_5120_16384,Gemm_Rocblas_20848,0.14936
GemmTunableOp_BFloat16_TN,tn_34816_8_5120_ld_5120_5120_34816,Default,0.30792
GemmTunableOp_BFloat16_TN,tn_34816_16_5120_ld_5120_5120_34816,Gemm_Rocblas_20857,0.309519
GemmTunableOp_BFloat16_TN,tn_14336_8_5120_ld_5120_5120_14336,Gemm_Rocblas_20857,0.12888
GemmTunableOp_BFloat16_TN,tn_14336_16_5120_ld_5120_5120_14336,Gemm_Rocblas_20857,0.12848
```

## Fresh-Process A/B

| Shape `(N,K,M)` | Default mean ms | Candidate mean ms | Candidate min ms | 判断 |
| --- | ---: | ---: | ---: | --- |
| `(8,5120,16384)` | 0.14751 | 0.14672 | 0.14653 | 噪声级，不保留 |
| `(16,5120,16384)` | 0.14826 | 0.14821 | 0.14797 | 噪声级，不保留 |
| `(8,5120,34816)` | 0.30527 | 0.30548 | 0.30509 | 更慢/Default，不保留 |
| `(16,5120,34816)` | 0.30846 | 0.30942 | 0.30902 | 更慢，不保留 |
| `(8,5120,14336)` | 0.12699 | 0.12659 | 0.12645 | 噪声级，不保留 |
| `(16,5120,14336)` | 0.12815 | 0.12722 | 0.12715 | 受 default outlier 影响，绝对收益过小，不保留 |

fresh A/B 命令输出了完整结果，但 shell 收尾时触发 240 秒 timeout；后续检查无 Python、vLLM、benchmark 或 hipprof 残留。期间发现另一个 `pts/2` 上的 `start_vllm.sh`/`vllm serve` 进程正在启动并占用单卡，为保持验证串行，已按进程组停止，`hy-smi` 回到 VRAM 0%。

## 结论

- 是否建议修改 `tools/vllm-rocm/tunableop_results0.csv`：否。
- `N=8/16` large GEMM rows 没有 fresh-process 明显收益；添加它们只会增加 GEMM solution surface 和精度验证成本。
- EXP-018 的 top Cijk 剩余时间不能通过这些 rows 获得明确优化。下一步若继续 GEMM，应需要新的 profile/trace 证据定位具体 shape 与 kernel 对应关系，或转向其他非 TunableOp 路线。

## 回滚方式

无源码或 CSV 改动。删除 `/public/home/xdzs2026_c250/profiles/EXP-027/` 即可清理本次离线产物。

## 经验复盘

- 有效做法：对候选 TunableOp row 做 fresh-process A/B，而不是信任 tuning 阶段报告的 candidate time。
- 无效做法：把 EXP-007 的 missing row 按工作量排序后直接添加；`N=8/16` rows 即使 tuning 给出非 Default，fresh-process 也基本是噪声。
- 踩坑：一次性调多个较大 shape 容易超时；后续应分 shape 或分小组跑，并把 timeout 设到足够覆盖调优成本。
- 环境事实：服务/benchmark 仍需单卡串行；发现非本轮需要的 vLLM 服务启动时，应先释放资源再继续离线/验证任务。
- 测试成本：约数分钟离线 TunableOp tuning 和 fresh-process timing；无服务 benchmark、无 accuracy、无 wheel build。
- 固化判断：本次经验保留在 EXP-027，并同步到实验索引的 TunableOp/GEMM 方向；暂不更新长期 guide 或个人 skill。
