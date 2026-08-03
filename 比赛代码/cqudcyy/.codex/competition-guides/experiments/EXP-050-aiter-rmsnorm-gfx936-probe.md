# 实验：EXP-050 AITER RMSNorm gfx936 probe

- 日期：2026-07-09
- 主协调线程：当前 Codex goal 线程
- worktree 实验线程：无
- 验证线程：当前线程只读 capability probe
- 分支或提交：`28d67d4`
- 优化方向：ROCm AITER readiness / RMSNorm 小算子
- 风险等级：profiling-only / capability probe
- 改动摘要：无源码改动；检查 AITER 在 BW/gfx936 上是否能作为非 GEMM RMSNorm 小算子优化入口。
- 关键代码路径：`vllm/_aiter_ops.py`、`vllm/platforms/rocm.py`、AITER installed package。
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。
- 是否使用 custom kernel：只尝试调用已安装 AITER package 的 `rms_norm`，未接入服务。
- 是否使用自定义环境变量：否。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 命令与日志

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-050-aiter-rmsnorm-gfx936-probe
```

Probe 命令：

```bash
python3 - <<'PY'
import importlib.util, torch
from vllm.platforms import current_platform
from vllm._aiter_ops import is_aiter_found, is_aiter_found_and_supported, rocm_aiter_ops
import aiter
from aiter import rms_norm
x=torch.randn((1,5120),device='cuda',dtype=torch.bfloat16)
w=torch.randn((5120,),device='cuda',dtype=torch.bfloat16)
y=rms_norm(x,w,1e-6)
torch.cuda.synchronize()
PY
```

完整输出：

```text
/public/home/xdzs2026_c250/profiles/EXP-050-aiter-rmsnorm-gfx936-probe/probe.log
```

## Probe 结果

环境事实：

- PyTorch：`2.10.0`
- HIP：`6.3.26093`
- AITER package：存在，路径 `/usr/local/lib/python3.10/dist-packages/aiter/__init__.py`
- 设备：`BW`
- GCN：`gfx936:sramecc+:xnack-`
- `current_platform.is_rocm()`：`True`
- `is_aiter_found()`：`True`
- `is_aiter_found_and_supported()`：`False`
- `rocm_aiter_ops.is_enabled()`：`None`
- `rocm_aiter_ops.is_rmsnorm_enabled()`：`None`

`vllm/platforms/rocm.py` 中 `_ON_GFX9` 只包含 `gfx90a`、`gfx942`、`gfx950`，不包含 `gfx936`，所以 vLLM AITER gate 默认禁用。

即使绕过 vLLM gate 直接调用 AITER package，`aiter.rms_norm` 也失败：

```text
ImportError: /usr/local/lib/python3.10/dist-packages/aiter/jit/module_rmsnorm.so: undefined symbol: _ZN3c103hip28c10_hip_check_implementationEiPKcS2_ib
```

Probe 后 `hy-smi` 显示 VRAM 0%，无服务残留。

## 性能结果

未运行服务 benchmark。原因：capability probe 已失败，不能形成可运行候选。

## 精度结果

未运行 accuracy。原因：AITER RMSNorm 无法执行，未接入服务。

## 结论

- 是否建议合并：否。
- 是否需要继续 profiling：否，当前安装的 AITER RMSNorm 与 PyTorch/HIP 符号不兼容，且 vLLM gate 不支持 `gfx936`。
- 已知风险：强行把 `gfx936` 加入 AITER gate 也不能解决 `module_rmsnorm.so` undefined symbol；如果未来要重试，必须先更换或重建与当前 PyTorch/HIP ABI 匹配的 AITER package，并先做 isolated correctness/perf probe。
- 回滚方式：无源码改动；删除 `/public/home/xdzs2026_c250/profiles/EXP-050-aiter-rmsnorm-gfx936-probe/` 即可清理产物。

## 经验复盘

- 有效做法：在改 vLLM gate 或环境变量前先直接 probe package function，快速发现 ABI/symbol blocker。
- 无效做法：仅根据 `import aiter` 成功或 AITER wrapper 函数存在就假设可接入服务。
- 踩坑：vLLM 的 AITER gate 和 package ABI 是两个独立 blocker；只修 gate 不够。
- 环境事实：当前容器中 AITER package 可 import，但 `rms_norm` JIT module 缺少 `c10::hip` 符号，不能在当前 PyTorch 2.10.0/HIP 6.3.26093 上直接运行。
- 测试成本：一次 Python capability probe，约 70 秒；无服务启动、无 benchmark、无 build。
- 下一步建议：不要重试 AITER RMSNorm 或打开 `VLLM_ROCM_USE_AITER*`，除非先有 ABI 匹配的新 AITER package；继续优化应回到 profile 证据更强的 GEMM/Cijk 或 attention/FLA 剩余热点。
- 固化判断：进入单次实验记录并更新 `experiments/INDEX.md`；不更新长期指南；未达到更新 personal skill 的门槛。
