# 实验：EXP-024 fla-chunk-o-config-probe

- 日期：2026-07-08
- 分支或提交：`28d67d4` 后的实验层
- 风险等级：microbenchmark-only
- 改动摘要：无源码改动；standalone 枚举 `chunk_fwd_kernel_o` 在 Qwen3.5 GDN 形状上的 Triton 配置，确认当前 autotune 是否已选中 gfx936 上的合理配置。
- 关键代码路径：`vllm/model_executor/layers/fla/ops/chunk_o.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。只用随机张量做 kernel 参数 microbenchmark。
- 是否使用 custom kernel：使用仓库已有 Triton FLA kernel；未新增第三方 kernel。
- 是否使用自定义环境变量：否。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-018 显示 FLA/chunk/conv 类 kernel 占约 18.79%，其中 `chunk_fwd_kernel_o` 约 13.54%。EXP-019 已排除修改 chunk size；本轮验证当前 Triton autotune 是否在 gfx936 上误选了较慢的 BK/BV/warps/stages 配置。

## 命令

在无 vLLM 服务运行、`hy-smi` VRAM 0% 的状态下执行 standalone probe。形状来自 Qwen3.5 线性注意力/GDN 配置：

- `B=1`
- `Hg=16`
- `H=48`
- `K=128`
- `V=128`
- `BT=64`
- `T in {8192, 16384}`

第一次探针使用 bf16 `g` 触发 Triton 编译错误：

```text
ValueError: Expected dtype ['fp32', 'fp64'] but got bf16
```

原因是 `chunk_fwd_o` 的 `USE_G` 路径对 `exp()` 输入要求 fp32/fp64。后续使用 fp32 `g` 继续测试。

## 结果

`chunk_fwd_o()` autotune 对 `T=8192` 选中的 cache entry：

```text
BK=64, BV=64, num_warps=4, num_stages=2
```

手动枚举 `BK in {32,64}`、`BV in {32,64}`、`num_warps in {2,4,8}`、`num_stages in {2,3,4}`。`BK=64,BV=64,stages=4` 因 shared memory 超限不可用。

| T | 最快配置 | avg tail ms | 当前 autotune 配置 | avg tail ms | 判断 |
| ---: | --- | ---: | --- | ---: | --- |
| 8192 | `BK=32,BV=64,warps=2,stages=3` | 1.122 | `BK=64,BV=64,warps=4,stages=2` | 1.123 | 差异约 0.1%，不值得改 |
| 16384 | `BK=64,BV=64,warps=4,stages=2` | 2.129 | `BK=64,BV=64,warps=4,stages=2` | 2.129 | 当前配置最快 |

所有成功配置相对第一份输出的 `max abs diff` 为 0。

## 结论

- 是否建议改代码：否。
- 当前 `chunk_fwd_kernel_o` autotune 对长上下文 Qwen3.5 形状选择合理；固定配置最多只能在 8K 形状上带来噪声级收益，并可能损害 16K+ 形状。
- EXP-018 的 FLA 热点不应优先通过 `chunk_fwd_kernel_o` 配置白名单处理。下一步应回到 GEMM/Cijk 剩余形状、其他 FLA kernels，或重新 profile 多样本服务窗口。

## 回滚方式

无源码改动，无需回滚。

## 经验复盘

- 有效做法：先用底层 JIT kernel 手动枚举配置，避免把 runtime autotune 配置假设直接写入源码。
- 无效做法：仅根据 `chunk_fwd_kernel_o` 在 EXP-018 的占比就固定配置；实际当前 autotune 已接近最优。
- 踩坑：standalone `g` 需要使用 fp32/fp64，否则 Triton `exp()` 编译失败；这属于 probe 输入构造问题，不是服务路径错误。
- 环境事实：gfx936 下 `BK=64,BV=64,stages=4` 会 shared memory 超限；当前可用最佳配置为 `BK=64,BV=64,warps=4,stages=2` 或非常接近的 `BK=32,BV=64,warps=2,stages=3`。
- 测试成本：一次失败 probe 约 20 秒，两次成功 probe 合计约 45 秒；没有服务启动或 benchmark。
- 固化判断：本次经验保留在 EXP-024；暂不更新长期 guide 或个人 skill。
