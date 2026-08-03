# 实验：EXP-025 gdn-long-chunk-o-warmup

- 日期：2026-07-08
- 分支或提交：`28d67d4` 后的实验层
- 风险等级：low-to-medium source experiment
- 改动摘要：在 `Qwen3NextGatedDeltaNet._warmup_prefill_kernels()` 中为 `chunk_fwd_o` 增加一次 `T=8192` 的直接长序列 warmup，使 Triton autotune 的 `BT=64` cache 优先选择长上下文配置，而不是被既有 `T=64` 短序列 warmup 固定为短序列配置。
- 关键代码路径：`vllm/model_executor/models/qwen3_next.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。补丁只影响启动/初始化阶段已有 Triton FLA kernel autotune cache，不改变真实请求的模型计算语义。
- 是否使用 custom kernel：使用仓库已有 Triton FLA kernel；未新增第三方 kernel。
- 是否使用自定义环境变量：沿用当前 TunableOp CSV 候选：
  - `PYTORCH_TUNABLEOP_ENABLED=1`
  - `PYTORCH_TUNABLEOP_TUNING=0`
  - `PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv`
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-024 发现 `chunk_fwd_kernel_o` fresh long-shape autotune 在 `T=8192/16384` 选择的配置优于短序列 warmup 选择。现有 `Qwen3NextGatedDeltaNet._warmup_prefill_kernels()` 只用 `T=16/32/64` 触发 GDN prefill kernels；由于 `chunk_fwd_kernel_o` 标记 `T` 为 `do_not_specialize`，`BT=64` 的 cache 可能被 `T=64` 的短序列配置占用，随后服务长上下文 prefill 复用该较慢配置。

Standalone cache-order 复现：

| warmup 顺序 | `BT=64` cache 配置 | `T=8192` 后续 avg tail |
| --- | --- | ---: |
| 只用 `T=64` | `BK=32,BV=32,warps=4,stages=2` | 约 1.52 ms |
| fresh `T=8192` | `BK=64,BV=64,warps=4,stages=2` | 约 1.20 ms |
| `T=16/32/8192` 走完整 `chunk_gated_delta_rule` | `BK=32,BV=64,warps=2,stages=3` | 未服务验证 |

## Source Change

新增一次 class-level guarded warmup：

- 只在第一个 `Qwen3NextGatedDeltaNet` 实例执行一次。
- 构造随机 `q/k/v/h/g`，形状为 `T=8192`、`num_k_heads`、`num_v_heads`、`head_dim`。
- 直接调用 `chunk_fwd_o()`，只用于填充 Triton autotune cache。
- 失败时记录 warning 并回退到原有短序列 warmup。

## Build / Install

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python3 -m py_compile vllm/model_executor/models/qwen3_next.py
python setup.py bdist_wheel
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

- `py_compile`：成功。
- build：成功，日志见 `/public/home/xdzs2026_c250/profiles/EXP-025-build.log`。
- install：成功；第一次安装后元数据仍指向源码树，随后按 runbook 重新 `--force-reinstall`。
- installed check：从 `/public/home/xdzs2026_c250/testdata` 导入 installed package，确认：
  - `vllm_file=/usr/local/lib/python3.10/dist-packages/vllm/__init__.py`
  - `long_chunk_o_warmup_present=True`
  - `direct_prefill_branch_present=False`

## 服务验证

当前 Codex 沙箱曾短暂切换为受限模式，导致 `/dev/dri` 不可见，无法直接运行 `hy-smi`、服务或 benchmark。权限恢复后继续验证。沙箱外硬件检查确认 DCU 空闲、VRAM 0%。

第一次服务启动误从仓库目录直接调用脚本，Python 优先导入源码树而不是 installed wheel，触发 compiled op 缺失：

```text
AttributeError: '_OpNamespace' '_C' object has no attribute 'silu_and_mul'
```

该错误与 EXP-025 补丁无关。随后停止失败服务，按 runbook 从 `/public/home/xdzs2026_c250/testdata` 作为 cwd 重新启动。

服务启动命令：

```bash
cd /public/home/xdzs2026_c250/testdata
setsid ./start_vllm.sh > /public/home/xdzs2026_c250/profiles/EXP-025/service.log 2>&1 &
```

服务事实：

- selected backend：`TRITON_ATTN`
- GDN prefill backend：`Triton/FLA`
- model loading：51.2 GiB，233.718515 秒
- `torch.compile`：111.91 秒
- initial profiling/warmup：196.47 秒
- available KV cache memory：6.37 GiB
- GPU KV cache size：25,872 tokens
- graph capture：18 秒，0.28 GiB
- engine init：342.56 秒
- curl cold/warm：HTTP 200，109.120931 秒 / 0.126311 秒
- stop 后 `hy-smi`：VRAM 0%，无 vLLM / EngineCore 残留进程

相较 EXP-018/023 的 retained candidate，EXP-025 显著拉长启动 warmup，并降低可用 KV cache（retained profile 中曾记录 GPU KV cache size 27,440 tokens）。

## 性能结果

### Smoke: `./run_throughput.sh all 1`

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 |
| --- | ---: | ---: | ---: | ---: |
| 4k-8k | 12.70 | 1854.18 ms | 46.83 ms | 1/1 |
| 8k-16k | 10.23 | 3758.64 ms | 48.13 ms | 1/1 |
| 16k-32K | 2.79 | 6150.88 ms | 48.94 ms | 1/1 |

### Main small validation: `./run_throughput.sh all 10`

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | EXP-017 retained comparator |
| --- | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 18.97 | 1913.70 ms | 47.04 ms | 10/10 | 19.03 / 1914.39 / 46.92 |
| 8k-16k | 14.65 | 4428.09 ms | 48.37 ms | 10/10 | 14.68 / 4422.76 / 48.19 |
| 16k-32K | 9.77 | 6796.65 ms | 49.81 ms | 10/10 | 9.80 / 6788.37 / 49.59 |

精度未运行。`all 10` 已显示无收益且启动/缓存指标回归，继续 accuracy 不能挽救该候选。

## 当前结论

- 是否保留：不保留。
- 原因：`all 10` 三档吞吐均未超过 retained comparator，TPOT 轻微变差；同时启动 warmup 明显变慢、首个 curl 极慢、KV cache tokens 从 27,440 降到 25,872。
- 已回滚：是。移除 `T=8192` direct `chunk_fwd_o()` warmup，重新 `python setup.py bdist_wheel` 并 `python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps`。
- rollback installed check：从 `/public/home/xdzs2026_c250/testdata` 导入 installed package，确认 `long_chunk_o_warmup_present=False` 且 `direct_prefill_branch_present=False`。

## 回滚方式

移除 `vllm/model_executor/models/qwen3_next.py` 中：

- `from vllm.model_executor.layers.fla.ops.chunk_o import chunk_fwd_o`
- `Qwen3NextGatedDeltaNet._long_chunk_o_warmed_up`
- `_warmup_prefill_kernels()` 中 `T=8192` direct `chunk_fwd_o()` warmup block

然后重新：

```bash
python setup.py bdist_wheel
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

## 经验复盘

- 有效做法：先用 standalone cache-order probe 验证短序列 warmup 可能污染长序列 `BT=64` autotune cache，再做窄源码补丁；服务验证后及时回滚没有收益的启动期优化。
- 无效做法：只看 fresh long-shape microbench 不足以证明服务收益；该补丁虽然让 isolated `chunk_fwd_o` 更快，但服务级吞吐没有改善。
- 踩坑：权限环境切换后，沙箱内无法访问 `/dev/dri`；硬件检查和服务验证需要沙箱外授权。另一次 installed check 显示 `pip show` 元数据存在但 import 不可用，必须按 runbook 强制重装并从 `/testdata` 验证 installed package。
- 环境事实：直接从仓库 cwd 调用 `/testdata/start_vllm.sh` 会让 Python 导入源码树并导致 compiled op 缺失；必须从 `/public/home/xdzs2026_c250/testdata` 作为 cwd 启动服务。EXP-025 后可用 KV cache tokens 降低，说明启动期额外 warmup/缓存选择可能影响内存预算。
- 测试成本：两次源码构建、三次强制安装、若干 standalone microbench、一次失败服务启动、一次成功服务启动、两次 curl、一次 `all 1`、一次 `all 10`。
- 固化判断：本次经验先保留在 EXP-025；暂不更新长期 guide 或个人 skill。
