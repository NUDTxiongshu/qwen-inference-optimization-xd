# 实验：EXP-021 attention-launch-meta-probe

- 日期：2026-07-08
- 分支或提交：`main` / `99d6583`
- 风险等级：microbenchmark-only
- 改动摘要：无源码改动；直接调用 `kernel_unified_attention_2d` 比较 Triton launch meta `num_warps` / `num_stages`。
- 关键代码路径：`vllm/v1/attention/ops/triton_unified_attention.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。
- 是否使用 custom kernel：使用仓库已有 Triton attention kernel；未新增第三方 kernel。
- 是否使用自定义环境变量：否。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

`kernel_unified_attention_2d` 没有显式 launch `num_warps` / `num_stages`。如果 gfx936 上存在更好的 explicit meta 配置，可以用小范围源码改动降低 TTFT。

## 结果

第一轮在 `N=13962`、`BLOCK_M=64`、`TILE_SIZE=16` 上扫 `num_warps={1,2,4,8}` 和 `num_stages={2,3,4}`：

- `num_warps=1/2/8` 明显慢。
- `num_warps=4,num_stages=2`：约 49.02 ms。
- `num_warps=4,num_stages=3`：约 49.86 ms。
- `num_warps=4,num_stages=4`：约 67.33 ms。

第二轮只比较 current default、`nw4/ns2`、`nw4/ns3`：

| N tokens | default avg | nw4/ns2 avg | nw4/ns3 avg | 判断 |
| ---: | ---: | ---: | ---: | --- |
| 7574 | 15.31 ms | 15.47 ms | 15.75 ms | default 最好 |
| 13962 | 49.52 ms | 49.47 ms | 51.42 ms | ns2 与 default 噪声级 |
| 20574 | 107.32 ms | 106.92 ms | 108.70 ms | ns2 微弱、不可单独 justify |

## 结论

- 是否建议改代码：否。
- `num_warps=4` 是唯一合理范围；显式 `num_stages=2` 相比 current default 没有稳定、足够大的收益。
- 不为 sub-1% microbench 差异增加 source patch / rebuild / service validation 成本。

## 回滚方式

无源码改动，无需回滚。

## 经验复盘

- 有效做法：把 launch meta 与 `BLOCK_M` 分开测，快速排除非主因。
- 无效做法：基于单轮 noisy default timing 判断 `num_stages=2` 更快；复测后差异接近噪声。
- 环境事实：当前 Triton default launch meta for this kernel is already near best tested configuration on gfx936.
- 测试成本：两次 standalone probe，总计约 106 秒，无服务启动或 benchmark。
- 固化判断：保留在 EXP-021；暂不更新长期 guide 或个人 skill。
