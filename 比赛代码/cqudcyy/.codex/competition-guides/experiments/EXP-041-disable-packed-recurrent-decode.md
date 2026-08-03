# 实验：EXP-041 disable-packed-recurrent-decode

- 日期：2026-07-09
- 主协调线程：当前 goal 主线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`main` / `28d67d4` + 当前工作区保留候选
- 优化方向：GDN decode path runtime 开关 A/B
- 风险等级：低风险 runtime 参数探测
- 改动摘要：无源码改动；用 `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0` 禁用 Qwen3.5 GDN non-spec decode fast path，回退到通用 `causal_conv1d_update + fused_sigmoid_gating_delta_rule_update` 路径。
- 关键代码路径：`vllm/model_executor/models/qwen3_next.py`、`vllm/model_executor/layers/fla/ops/fused_recurrent.py`、`vllm/model_executor/layers/fla/ops/fused_sigmoid_gating.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。该实验只切换数学等价的 GDN decode implementation path。
- 是否使用 custom kernel：使用现有 Triton kernels；无新增 custom kernel。
- 是否使用自定义环境变量：`VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0`。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否

## 命令与日志

服务启动：

```bash
cd /public/home/xdzs2026_c250/testdata
VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0 ./start_vllm.sh
```

验证：

```bash
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.5-27B","messages":[{"role":"user","content":"ping"}],"temperature":0.0,"max_tokens":1}'
./run_throughput.sh all 1
```

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-041-disable-packed-recurrent-decode/run-20260708-182715
```

服务事实：

- Ready after：约 360 s。
- 服务关闭后：`hy-smi` VRAM 0%，无 vLLM / EngineCore 残留。
- 关闭日志有 `destroy_process_group()` warning，属于退出清理提示，未影响 benchmark 完成。

## 性能结果

`VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0 ./run_throughput.sh all 1`：

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 12.72 | 1856.52 ms | 46.67 ms | 1/1 | 约 96% | 与 EXP-038 12.72 / 1854.82 / 46.65 基本持平 |
| 8k-16k | 10.26 | 3761.20 ms | 47.85 ms | 1/1 | 约 96% | 只有噪声级改善 |
| 16k-32k | 2.80 | 6155.31 ms | 48.66 ms | 1/1 | 约 96% | 与 EXP-038 2.80 / 6146.38 / 48.74 基本持平 |

结果文件：

- `throughput-4-8K-result.json`
- `throughput-8-16K-result.json`
- `throughput-16-32K-result.json`

## 精度结果

未运行。该 runtime 开关没有服务级性能收益，不进入 accuracy 扩测。

## 结论

- 是否建议合并：否。
- 是否需要继续 profiling：不需要围绕此开关继续；EXP-001 已显示 packed recurrent decode kernel 占比很低，本轮服务 A/B 也没有收益。
- 已知风险：禁用 packed fast path 不改善 TPOT/吞吐，还增加配置复杂度。
- 回滚方式：不设置 `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0`，默认环境为 `1`。

## 经验复盘

- 有效做法：用 env-only A/B 快速验证 decode GDN fast path，无需 rebuild。
- 无效做法：把占比约 0.49% 的 packed recurrent decode kernel 当作主优化入口；端到端收益不可见。
- 踩坑：无源码改动时仍要完整记录环境变量，否则后续容易误以为结果来自默认服务。
- 环境事实：禁用 packed fast path 的 `all 1` 指标与默认服务基本一致，说明当前主要瓶颈仍在 GEMM/Cijk 和 prefill/chunk，而不是该 GDN decode fast path。
- 测试成本：一次服务启动，`all 1`，无 build/install，无 accuracy。
- 下一步建议：不要重复此 runtime 开关；继续寻找更高占比路径或需要新的 profiling 证据。
- 固化判断：进实验记录和索引；暂不更新长期指南；未达到 skill 更新门槛。
