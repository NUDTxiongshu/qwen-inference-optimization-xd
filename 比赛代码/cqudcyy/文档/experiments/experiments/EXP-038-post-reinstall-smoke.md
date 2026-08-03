# 实验：EXP-038 post-reinstall-smoke

- 日期：2026-07-09
- 主协调线程：当前 goal 主线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`main` / 当前工作区
- 优化方向：build/install 后正常服务 smoke 验证
- 风险等级：低风险验证
- 改动摘要：无新增源码改动；在 EXP-037 前重新构建并强制安装当前 wheel 后，启动无 profiler 的正常服务验证链路。
- 关键代码路径：当前 installed wheel，`/public/home/xdzs2026_c250/testdata/start_vllm.sh`，`tools/vllm-rocm/tunableop_results0.csv`。
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。
- 是否使用 custom kernel：使用已打包的 vLLM 标准 `_C` / `_rocm_C` extension，但本实验未新增 custom kernel。
- 是否使用自定义环境变量：沿用当前候选 TunableOp 环境。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否

## 命令与日志

- 构建命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
```

- 构建日志：`/tmp/vllm_cscc_build_20260708_234100.log`
- 安装命令：

```bash
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

- 安装验证：
  - `vllm`: `/usr/local/bin/vllm`
  - `vllm._C`: `/usr/local/lib/python3.10/dist-packages/vllm/_C.abi3.so`
  - `vllm._rocm_C`: `/usr/local/lib/python3.10/dist-packages/vllm/_rocm_C.abi3.so`

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-038-post-reinstall-smoke/run-20260709-004225
```

服务启动：

```bash
cd /public/home/xdzs2026_c250/testdata
./start_vllm.sh
```

测试：

```bash
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.5-27B","messages":[{"role":"user","content":"ping"}],"temperature":0.0,"max_tokens":1}'
./run_throughput.sh all 1
./run_accuracy.sh hotpotqa 1
```

关键日志：

- `service.log`
- `throughput-all-1.log`
- `throughput-4-8K-result.json`
- `throughput-8-16K-result.json`
- `throughput-16-32K-result.json`
- `accuracy-hotpotqa-1.log`

服务事实：

- model loading：132.54 s，51.2 GiB。
- `torch.compile`：11.75 s，直接加载 compile cache。
- initial warmup/profile：24.67 s。
- KV cache：27,440 tokens。
- graph capture：10 s，0.29 GiB。
- cold curl：HTTP 200，15.26 s。
- warm curl：HTTP 200，0.14 s。
- 测试后服务已停止，`hy-smi` VRAM 0%，无 vLLM / EngineCore 残留。

## 性能结果

`./run_throughput.sh all 1`：

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 12.72 | 1854.82 ms | 46.65 ms | 1/1 | 约 93%-96% | smoke，接近既有 retained all1 |
| 8k-16k | 10.25 | 3755.20 ms | 47.99 ms | 1/1 | 同上 | smoke，接近既有 retained all1 |
| 16k-32k | 2.80 | 6146.38 ms | 48.74 ms | 1/1 | 同上 | smoke，接近既有 retained all1 |

## 精度结果

| 任务类别 | Baseline | 当前方案 | Delta | 精度系数 |
| --- | ---: | ---: | ---: | ---: |
| 问答 / hotpotqa 1 | 未写死 | 100.00 | 未计算 | smoke 通过 |
| 摘要 | 未测 | 未测 | 未测 | 未测 |
| 检索 | 未测 | 未测 | 未测 | 未测 |
| 聚合 | 未测 | 未测 | 未测 | 未测 |

输出目录：

```text
/public/home/xdzs2026_c250/testdata/output/local_accuracy_qwen35/20260709_005331
```

## 结论

- 是否建议合并：本实验本身无新增优化；它证明当前重装后的候选 wheel 能正常启动、通过 curl、`all 1` 和 `hotpotqa 1`。
- 是否需要继续 profiling：需要，目标仍未达到排行榜第一。
- 已知风险：`all 1` 是 smoke，不能证明阶段候选领先；需要 `all 10` / 分档高风险验证才能判断收益。
- 回滚方式：无新增改动；若要回滚环境，安装上一版 wheel 或重建指定提交。

## 经验复盘

- 有效做法：发现当前环境没有 installed vLLM 后，先 rebuild + force reinstall，再做服务实验，避免测到源码树或旧环境。
- 无效做法：在仓库根目录 import `vllm` 验证安装状态；会优先导入源码树，不能证明 installed wheel 可用。
- 踩坑：`pip install` 曾显示已有同版本但无文件可卸载；必须用 `python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps`。
- 环境事实：当前正常服务中 `VLLM_ROCM_USE_SKINNY_GEMM=True` 但本机 `on_gfx9()` 不触发 wvSplitK 路径；服务稳定。
- 测试成本：build 约 41 分钟，正常服务启动约 5 分钟，`all 1` + `hotpotqa 1` 约 4 分钟。
- 下一步建议：继续围绕 GEMM/FLA attribution 或更低风险 kernel/fusion 路线；不要把 EXP-037 的 profiler 配置带入性能验证。
- 固化判断：进实验记录和索引；安装验证方法可保留在 runbook，未达到 skill 更新门槛。
