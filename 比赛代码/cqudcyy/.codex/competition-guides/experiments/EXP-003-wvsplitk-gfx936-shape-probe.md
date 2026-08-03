# 实验：EXP-003 wvsplitk-gfx936-shape-probe

- 日期：2026-07-08
- 主协调线程：当前线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`main` / `99d6583`，工作区包含既有未提交文档与版本文件改动，以及 EXP-002 的 `setup.py` packaging 改动
- 优化方向：Candidate A 前置 shape/correctness probe，验证 `wvSplitK` 是否可用于 gfx936 + Qwen3.5 decode GEMM target shapes
- 风险等级：高风险 kernel probe；未修改 routing
- 改动摘要：无新增源码改动；直接调用已打包注册的 `torch.ops._rocm_C.wvSplitK`
- 关键代码路径：`csrc/rocm/skinny_gemms.cu`，`vllm/model_executor/layers/utils.py`，`vllm/_custom_ops.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。该实验只用随机张量做 kernel correctness probe。
- 是否使用 custom kernel：是，调用仓库已有 `_rocm_C.wvSplitK`
- 是否使用自定义环境变量：否
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否

## 命令与日志

- 前置安装：沿用 EXP-002 成功构建并 force reinstall 的 wheel。
- 平台检查：

```bash
cd /public/home/xdzs2026_c250/testdata
python3 - <<'PY'
from vllm.platforms import current_platform
from vllm.platforms import rocm
print('platform:', current_platform)
print('_GCN_ARCH:', getattr(rocm, '_GCN_ARCH', None))
print('on_gfx9:', rocm.on_gfx9())
print('on_gfx942:', rocm.on_gfx942())
print('on_gfx950:', rocm.on_gfx950())
PY
```

  - 结果：`_GCN_ARCH: gfx936`；`on_gfx9: False`；`on_gfx942: False`；`on_gfx950: False`。

- correctness probe：

```bash
cd /public/home/xdzs2026_c250/testdata
python3 - <<'PY'
import math
import torch
import vllm._custom_ops as ops
from vllm.utils.platform_utils import num_compute_units

torch.manual_seed(0)
cu = num_compute_units()
print('cu_count', cu)
for dtype in (torch.bfloat16, torch.float16):
    for n in (1, 2, 4):
        for m in (16384, 34816):
            k = 5120
            scale = math.sqrt(2 / k)
            x = ((torch.rand(n, k, device='cuda', dtype=dtype) * 2 - 1) * scale).contiguous()
            w = ((torch.rand(m, k, device='cuda', dtype=dtype) * 2 - 1) * scale).contiguous()
            ref = torch.nn.functional.linear(x, w, None)
            out = ops.wvSplitK(w, x.view(-1, x.size(-1)), cu, None)
            torch.cuda.synchronize()
            print(dtype, n, m, torch.allclose(out, ref, atol=1e-3, rtol=1e-2))
PY
```

  - 结果：失败。首个 BF16 target shape 触发 device-side assertion / VM fault，进程 `Aborted (core dumped)`。
  - 关键错误：`wvSplitK_hf_sml_ ... [scalar_t = __hip_bfloat16 ... N = 1]: Device-side assertion false failed`，随后 `KERNEL VMFault`。

- DCU 状态检查：

```bash
hy-smi
ps -ef | grep -E 'vllm|python.*wvSplitK|run_throughput|run_accuracy' | grep -v grep || true
```

  - 结果：DCU `VRAM% 0%`、`HCU% 0.0%`、`Mode Normal`；无相关残留进程。

- 源码解释：

```text
csrc/rocm/skinny_gemms.cu

#if defined(__HIPCC__) && \
    (defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__))
  #define __HIP__GFX9__
#endif
...
#else   // !defined(__HIP__GFX9__) TODO: Add NAVI support
...
  UNREACHABLE_CODE
```

  - 结论：当前 `_rocm_C` skinny GEMM 在 `gfx936` 上编译到 assertion stub，不是可安全 routing 的实现。

- 服务启动命令：未运行；Candidate A 在 direct kernel probe 阶段失败。
- 测试命令：未运行 throughput 或 accuracy；没有启用 routing，不具备服务验证条件。
- 日志路径：本轮未单独 tee 长日志；关键信息保存在当前线程命令输出与本文件。

## 性能结果

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k |  |  |  |  |  | Candidate A probe 失败，未跑服务 benchmark |
| 8k-16k |  |  |  |  |  | Candidate A probe 失败，未跑服务 benchmark |
| 16k-32k |  |  |  |  |  | Candidate A probe 失败，未跑服务 benchmark |

## 精度结果

| 任务类别 | Baseline | 当前方案 | Delta | 精度系数 |
| --- | ---: | ---: | ---: | ---: |
| 问答 |  |  |  |  |
| 摘要 |  |  |  |  |
| 检索 |  |  |  |  |
| 聚合 |  |  |  |  |

## 结论

- 是否建议合并：不建议启用 Candidate A routing。保留 EXP-002 的 `_rocm_C` packaging 可以作为后续只读/备用能力，但不得在 `gfx936` 上调用 `wvSplitK` target shapes。
- 是否需要继续 profiling：不需要继续 `wvSplitK` route profiling；该方向在 correctness/safety gate 已失败。
- 已知风险：如果后续改动绕过 `gfx936` guard 并调用 `wvSplitK`，会导致服务进程 assertion / VM fault。现有 `rocm_unquantized_gemm_impl` 的 broad `on_gfx9()` skinny branch在本机为 false，因此 EXP-002 packaging 本身未触发该调用。
- 回滚方式：无 Candidate A routing patch 需要回滚；如需完全移除 B0，按 EXP-002 回滚 `setup.py` 并重建安装 wheel。

## 经验复盘

- 有效做法：先做 direct kernel shape probe，避免把 `wvSplitK` assertion 带入 vLLM 服务路径；失败后立即检查 DCU 状态确认无残留占用。
- 无效做法：不要假设 `on_gfx9` 或编译 arch 列表等价于 `gfx936` runtime 支持；`skinny_gemms.cu` 当前只给 `gfx90a/gfx942/gfx950` 编译真实实现。
- 踩坑：`_rocm_C` op 注册成功不代表每个 op 在当前 ASIC 上可执行；`wvSplitK` 在 unsupported arch 下会注册但实际 kernel 是 assertion stub。
- 环境事实：本机 `_GCN_ARCH` 是 `gfx936`，`rocm.on_gfx9()` 返回 false；`csrc/rocm/skinny_gemms.cu` 的 `__HIP__GFX9__` 宏不覆盖 `gfx936`。
- 测试成本：一次 direct probe 约 32 秒后失败；DCU 自动恢复到空闲状态。
- 下一步建议：跳过 Candidate A。继续做 AITer/Triton A16W16 shape probe时只做 capability/readiness 检查，不强行打开不支持的 `gfx936` 路径；或做 rocBLAS/Tensile solution 只读审计，确认是否存在安全可控的 solution 选择入口。
- 固化判断：本次经验保留在实验记录即可；若后续再次遇到 op 注册成功但 ASIC unsupported 的问题，再更新专项 guide。尚未达到更新个人 skill 的门槛。
