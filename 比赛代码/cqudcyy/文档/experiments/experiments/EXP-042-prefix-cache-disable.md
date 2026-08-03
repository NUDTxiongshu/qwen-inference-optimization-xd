# 实验：EXP-042 prefix-cache-disable

- 日期：2026-07-09
- 主协调线程：当前线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`main` / `28d67d4`
- 优化方向：禁用 prefix caching runtime 参数
- 风险等级：低风险
- 改动摘要：临时在 `/public/home/xdzs2026_c250/testdata/start_vllm.sh` 追加 `--no-enable-prefix-caching`，验证后因无收益已回滚。
- 关键代码路径：无 vLLM 源码改动；仅临时修改服务启动参数。
- 合规判断：不修改模型权重、tokenizer、chat template、OpenAI API、served model name、评测脚本、benchmark 参数或 scheduler 代码；prefix caching 参数在 runbook 中列为允许的服务启动参数，且本实验不复用跨样本 KV Cache 或预缓存盲测结果。
- 是否使用 custom kernel：否
- 是否使用自定义环境变量：沿用当前候选 TunableOp 环境变量。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否

## 命令与日志

- 构建命令：无源码改动，未构建。
- 安装命令：无源码改动，未安装。
- 服务启动命令：

```bash
cd /public/home/xdzs2026_c250/testdata
setsid ./start_vllm.sh > /public/home/xdzs2026_c250/profiles/EXP-042-prefix-cache-disable-20260708T184423Z/service.log 2>&1 &
```

- 临时启动参数：`--no-enable-prefix-caching`
- 测试命令：

```bash
cd /public/home/xdzs2026_c250/testdata
curl http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.5-27B","messages":[{"role":"user","content":"ping"}],"temperature":0.0,"max_tokens":1}'
./run_throughput.sh all 1
./run_accuracy.sh hotpotqa 1
```

- 日志路径：`/public/home/xdzs2026_c250/profiles/EXP-042-prefix-cache-disable-20260708T184423Z`
- 开关生效证据：服务日志 `non-default args` 和 EngineCore config 均显示 `enable_prefix_caching=False`。
- 启动事实：模型加载 51.2 GiB / 143.644751 s；因源码状态变化重新 torch.compile，耗时 28.95 s；KV cache memory 6.77 GiB；GPU KV cache size 27,440 tokens。
- curl：第一次 HTTP 200 / 12.308713 s；第二次 HTTP 200 / 0.129356 s。
- 回滚：测试后删除 `--no-enable-prefix-caching`，`start_vllm.sh` 恢复到实验前状态。

## 性能结果

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 12.71 | 1855.31 ms | 46.77 ms | 1/1 | 未单独记录；停止后 VRAM 0% | 与 EXP-038 默认 all1 基本持平 |
| 8k-16k | 10.25 | 3757.05 ms | 47.98 ms | 1/1 | 未单独记录；停止后 VRAM 0% | 与 EXP-038 默认 all1 基本持平 |
| 16k-32k | 2.80 | 6148.24 ms | 48.70 ms | 1/1 | 未单独记录；停止后 VRAM 0% | 与 EXP-038 默认 all1 基本持平 |

对比 EXP-038 默认 all1：`4K-8K 12.72 / TTFT 1854.82 / TPOT 46.65`，`8K-16K 10.25 / TTFT 3755.20 / TPOT 47.99`，`16K-32K 2.80 / TTFT 6146.38 / TPOT 48.74`。本实验没有可保留收益。

## 精度结果

| 任务类别 | Baseline | 当前方案 | Delta | 精度系数 |
| --- | ---: | ---: | ---: | ---: |
| 问答 hotpotqa 1 | 未记录 | 100.00 | 未计算 | smoke 正常 |
| 摘要 |  |  |  | 未运行 |
| 检索 |  |  |  | 未运行 |
| 聚合 |  |  |  | 未运行 |

## 结论

- 是否建议合并：否。
- 是否需要继续 profiling：否；小样本三档吞吐、TTFT 和 TPOT 均未改善。
- 已知风险：禁用 prefix caching 会改变 cache coordinator 路径并触发独立 torch.compile cache；首次启动可能重新编译，但稳态性能仍无收益。
- 回滚方式：删除 `/public/home/xdzs2026_c250/testdata/start_vllm.sh` 中的 `--no-enable-prefix-caching`；本实验已回滚。

## 经验复盘

- 有效做法：先用服务日志确认 `enable_prefix_caching=False` 进入 APIServer 和 EngineCore，再跑最小 `all 1` 和 `hotpotqa 1`，避免把低收益 runtime 参数推进到长测。
- 无效做法：单请求长上下文场景下，禁用 prefix caching 没有降低 TTFT/TPOT，也没有改善三档吞吐。
- 踩坑：该参数会让 torch.compile 认为源码或配置发生变化并重新编译；启动成本不能作为稳态收益判断，但需要在记录中说明。
- 环境事实：禁用 prefix caching 后 KV cache memory 与既有记录仍为 6.77 GiB，GPU KV cache size 27,440 tokens，说明该参数没有改善本服务的 KV cache 容量。
- 测试成本：一次服务启动、两次 curl、`all 1` 三档吞吐、`hotpotqa 1` 精度；约数分钟。
- 下一步建议：不要重复 prefix caching runtime 参数 A/B。继续优化应回到 GEMM/Cijk 或新的 profile 证据，而不是调整 prefix caching。
- 固化判断：进实验记录并更新方向索引；未达到更新长期流程文档或个人 skill 的门槛。
