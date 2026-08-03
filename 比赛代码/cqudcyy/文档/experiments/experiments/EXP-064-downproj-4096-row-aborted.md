# 实验：EXP-064 downproj 4096 row aborted

- 日期：2026-07-09
- 主协调线程：当前 Codex goal 线程
- 验证线程：未独立创建；当前线程误承担验证职责
- 分支或提交：`main` / `debbfd5` 工作树
- 优化方向：PyTorch TunableOp / prefill down-projection `N=4096,K=6144,M=5120`
- 风险等级：runtime metadata / service validation aborted
- 改动摘要：临时评估 `tn_5120_4096_6144_ld_6144_6144_5120 -> Gemm_Rocblas_20981` TunableOp row。因服务级验证不完整且 curl 超时，已从 `tools/vllm-rocm/tunableop_results0.csv` 移除该 row。
- 关键代码路径：`tools/vllm-rocm/tunableop_results0.csv`
- 合规判断：本实验只涉及 TunableOp 离线 rocBLAS solution row，不修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；不引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。
- 是否使用 custom kernel：否。
- 是否使用自定义环境变量：沿用 `PYTORCH_TUNABLEOP_ENABLED=1`、`PYTORCH_TUNABLEOP_TUNING=0`、`PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv`。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-060 将 `tn_5120_4096_6144` 归入 prefill/down-proj class。若该 row 能稳定降低 prefill GEMM 时间，并在服务级降低 TTFT 或提升三档 Output Tokens/s，才值得保留。

## 离线结果

候选文件：

```text
/public/home/xdzs2026_c250/profiles/EXP-064-downproj-4096-rows/candidate_results0.csv
```

`rocblas-bench` 显示 `M=5120,N=4096,K=6144` 上 `Gemm_Rocblas_20981` 为 705.1 us，对比默认 764.3 us。fresh-process A/B：

| 路径 | Mean ms | Median ms | 备注 |
| --- | ---: | ---: | --- |
| default | 0.8019 | 0.7752 | 12 samples |
| candidate | 0.7734 | 0.7487 | 约 3.6% mean microbench gain |

该证据只够进入服务级候选，不足以声明收益。

## 服务验证现场

第一次候选服务只完成了 `./run_throughput.sh all 1` 的 4-8K 片段：

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 备注 |
| --- | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 12.72 | 1848.64 ms | 46.74 ms | 1/1 | 与默认 smoke 基本持平 |

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-064-downproj-4096-rows/service-candidate-all1-20260709-191727
```

第二次尝试在当前主线程中强制安装已有 wheel、启动服务并准备跑 `all 10`，但没有使用独立验证线程。服务启动成功，但存在验证污染风险：

- `python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps` 成功。
- installed wheel 从 `/tmp` 验证：direct context attention rejected route 不存在，`BLOCK_M=64` 和 tile16 guard 存在。
- 服务 ready，但 KV cache size 为 25,872 tokens，低于保留候选常见约 27,440 tokens。
- 两次 curl 命令第一次使用缺失的 `/usr/bin/time` 未发出请求；第二次 curl 超时，`curl_1.json` 为 0 字节。
- 未运行有效 `all 10`，未运行 accuracy。
- 现场已停止服务并清理残留，`hy-smi` VRAM 回到 0%。

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-064-downproj-4096-rows/service-candidate-all10-20260709-195949
```

## 结论

- 是否建议保留：否。
- 原因：只有约 3.6% isolated GEMM/fresh-process 优势；服务级只完成 4-8K `all 1` 且无收益，第二次验证因当前线程混用验证职责和 curl 超时而无效。
- 已执行回滚：删除 `tools/vllm-rocm/tunableop_results0.csv` 中的 `tn_5120_4096_6144_ld_6144_6144_5120` row。
- 是否需要重建：仅回滚 CSV runtime metadata 不需要重建 wheel；后续源码改动仍必须按 runbook 重建安装。

## 经验复盘

- 有效做法：发现 installed package 只指向源码目录后，先强制安装 wheel，并从 `/tmp` 验证 installed package，避免对不可导入环境跑测试。
- 无效做法：当前主协调线程直接承担安装、启动服务和 benchmark 准备，违反工作流中“验证线程串行执行”的分工要求；后续构建、安装、启动服务、吞吐和精度测试必须交给独立验证线程或明确记录当前线程临时承担验证职责的例外。
- 踩坑：容器没有 `/usr/bin/time`，curl 计时脚本应使用 shell 时间戳或 `time` shell keyword；缺失工具导致首次 curl 未发出请求。
- 环境事实：本次服务启动因重新 compile，`torch.compile` 约 109.17 s，initial profiling/warmup 约 162.58 s，KV cache size 降到 25,872 tokens，不能作为干净保留候选验证。
- 下一步建议：不要保留或重复单独 `tn_5120_4096_6144` row；若重开 prefill/down-proj TunableOp，必须提供新的 profile 证据和完整验证线程 A/B。
- 固化判断：进入单次实验记录并更新 `experiments/INDEX.md`；本次主要是流程违规纠偏，应在后续执行中遵守现有 workflow，暂不更新 personal skill。
