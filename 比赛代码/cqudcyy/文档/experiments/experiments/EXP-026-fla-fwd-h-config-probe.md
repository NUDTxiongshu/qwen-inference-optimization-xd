# 实验：EXP-026 fla-fwd-h-config-probe

- 日期：2026-07-08
- 分支或提交：`28d67d4` 后的实验层
- 风险等级：microbenchmark-only
- 改动摘要：无源码改动；standalone 检查 `chunk_gated_delta_rule_fwd_h` 相关 Triton autotune cache 是否也存在短序列 warmup 污染长上下文配置的问题。
- 关键代码路径：`vllm/model_executor/layers/fla/ops/gated_delta_rule.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。只用随机张量做 kernel 配置探针。
- 是否使用 custom kernel：使用仓库已有 Triton FLA kernel；未新增第三方 kernel。
- 是否使用自定义环境变量：否。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-024/EXP-025 说明 `chunk_fwd_kernel_o` 的 short warmup cache-order 现象在 standalone microbench 中存在，但服务级长序列 warmup补丁无收益并已回滚。本轮只读检查另一个 FLA 热点 `chunk_gated_delta_rule_fwd_h` 是否存在类似的 autotune cache 污染：如果 `T=16/32/64` warmup 选择的配置与 fresh `T=8192` 不同，才值得考虑下一步源码实验。

## 命令形态

在无 vLLM 服务运行的状态下，构造 Qwen3.5 GDN 形状随机张量，对比两种 cache 顺序：

- short warm cache：先执行 `T=16/32/64` warmup，再测 `T=8192`
- fresh long cache：清空/隔离 autotune cache 后直接测 `T=8192`

重点观察 `chunk_gated_delta_rule_fwd_h` / `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` 的 autotune 配置和长序列 tail latency。

## 结果

两种 cache 顺序选中的长序列配置相同：

```text
{'BV': 32}, num_warps=4, num_stages=2
```

测得长序列 tail latency 存在噪声和 outlier：

| cache 顺序 | T | 配置 | avg tail ms | 判断 |
| --- | ---: | --- | ---: | --- |
| short warm cache | 8192 | `BV=32,warps=4,stages=2` | 约 2.142 | 当前 warmup 未选错配置 |
| fresh long cache | 8192 | `BV=32,warps=4,stages=2` | 约 2.622 | 受 outlier 影响更慢，不支持改动 |

## 结论

- 是否建议改代码：否。
- `chunk_gated_delta_rule_fwd_h` 没有复现 `chunk_fwd_o` 那种短序列 warmup 选错长序列配置的证据。
- 不应为 `fwd_h` 增加长序列 warmup或写死配置；这会增加启动成本和内存风险，但没有明确服务级收益假设。
- 下一步 FLA 方向如果继续，只应转向其他仍未排除的 kernel，例如 causal conv 或 `recompute_w_u_fwd_kernel`；但根据 EXP-018 占比，整体 ROI 低于剩余 GEMM/Cijk 形状审计。

## 回滚方式

无源码改动，无需回滚。

## 经验复盘

- 有效做法：先检查 cache-order 是否真的改变 config，再决定是否进入源码 warmup 实验，避免重复 EXP-025 的服务启动成本。
- 无效做法：仅因为 FLA/chunk/conv 在 profile 中仍有占比，就假设每个 FLA kernel 都存在 autotune 污染。
- 踩坑：fresh long timing 有明显 outlier，standalone microbench 只应作为方向排除或准入证据，不能替代服务级 benchmark。
- 环境事实：`fwd_h` 在当前 gfx936/Qwen3.5 形状下的 short-cache 和 fresh-long autotune 配置一致。
- 测试成本：standalone microbench；无服务启动、无 wheel 构建、无 benchmark。
- 固化判断：本次经验保留在 EXP-026，并同步到实验索引的 FLA 方向；暂不更新长期 guide 或个人 skill。
