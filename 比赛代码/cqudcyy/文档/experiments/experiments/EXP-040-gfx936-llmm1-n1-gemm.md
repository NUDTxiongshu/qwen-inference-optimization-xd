# 实验：EXP-040 gfx936-llmm1-n1-gemm

- 日期：2026-07-09
- 主协调线程：当前 goal 主线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`main` / `28d67d4` + 当前工作区保留候选
- 优化方向：gfx936 上用 `_rocm_C.LLMM1` 优化 `N=1,K=5120` BF16 decode GEMM
- 风险等级：高风险 kernel routing probe
- 改动摘要：临时在 `rocm_unquantized_gemm_impl()` 中加入严格 guard，将 `n == 1, k == 5120, m in {14336,16384,34816}, bias is None, weight contiguous` 的 ROCm BF16/FP16 GEMM route 到 `ops.LLMM1(weight, x, rows_per_block=4)`；服务验证回归后已回滚并重装默认 wheel。
- 关键代码路径：`vllm/model_executor/layers/utils.py`、`vllm/_custom_ops.py`、`csrc/rocm/skinny_gemms.cu`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。该实验只替换部分数学等价 GEMM kernel。
- 是否使用 custom kernel：是，使用仓库已有 `_rocm_C.LLMM1`。
- 是否使用自定义环境变量：沿用当前候选 TunableOp 环境；无新增运行环境变量。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否

## 命令与日志

Direct kernel probe：

```bash
cd /tmp
python3 - <<'PY'
import math, torch
import vllm._custom_ops as ops
for dtype in [torch.bfloat16, torch.float16]:
    for n, k, m in [(1,5120,16384), (1,5120,34816), (1,5120,14336)]:
        x = torch.randn(n, k, device="cuda", dtype=dtype).contiguous()
        w = torch.randn(m, k, device="cuda", dtype=dtype).contiguous()
        ref = torch.nn.functional.linear(x, w, None)
        out = ops.LLMM1(w, x, 4)
        torch.cuda.synchronize()
        print(dtype, n, k, m, torch.allclose(out, ref, atol=1e-2, rtol=1e-2))
PY
```

候选构建和安装：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

- 候选构建日志：`/tmp/vllm_cscc_build_exp040_llmm1_20260708_175838.log`
- 候选安装日志：`/tmp/vllm_cscc_install_exp040_llmm1_20260708_180100.log`

候选服务和测试：

```bash
cd /public/home/xdzs2026_c250/testdata
./start_vllm.sh
./run_throughput.sh all 1
```

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-040-gfx936-llmm1-n1-gemm/run-20260708-180150
```

回滚后重装：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
cd /tmp
python3 - <<'PY'
import inspect
from vllm.model_executor.layers import utils
src = inspect.getsource(utils.rocm_unquantized_gemm_impl)
print("contains_use_gfx936_llmm1", "use_gfx936_llmm1" in src)
print("contains_gfx936_guard", "gfx936" in src)
PY
```

- 回滚构建日志：`/tmp/vllm_cscc_build_reinstall_after_exp040_20260708_181913.log`
- 回滚安装日志：`/tmp/vllm_cscc_install_reinstall_after_exp040_20260708_182143.log`
- 回滚验证：`contains_use_gfx936_llmm1 False`，`contains_gfx936_guard False`；服务停止后 `hy-smi` VRAM 0%。

## Microbench 结果

Direct `_rocm_C.LLMM1` probe 使用随机张量，对比 `torch.nn.functional.linear`：

| dtype | Shape `(N,K,M)` | Correctness | PyTorch linear ms | LLMM1 ms | Ratio |
| --- | --- | --- | ---: | ---: | ---: |
| BF16 | `(1,5120,16384)` | pass | 0.2380 | 0.1744 | 0.73 |
| BF16 | `(1,5120,34816)` | pass | 0.4979 | 0.3614 | 0.73 |
| BF16 | `(1,5120,14336)` | pass | 0.2348 | 0.1541 | 0.66 |
| FP16 | `(1,5120,16384)` | pass | 0.3717 | 0.1272 | 0.34 |
| FP16 | `(1,5120,34816)` | pass | 0.4919 | 0.2723 | 0.55 |
| FP16 | `(1,5120,14336)` | pass | 0.2824 | 0.1110 | 0.39 |

## 性能结果

候选 `./run_throughput.sh all 1`：

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 11.47 | 1856.19 ms | 55.32 ms | 1/1 | 约 95% | 相比 EXP-038 12.72 / 46.65 明显回归 |
| 8k-16k | 9.43 | 3755.10 ms | 56.61 ms | 1/1 | 约 95% | 相比 EXP-038 10.25 / 47.99 明显回归 |
| 16k-32k | 2.73 | 6150.30 ms | 57.51 ms | 1/1 | 约 95% | 相比 EXP-038 2.80 / 48.74 明显回归 |

候选服务 ready 用时约 720 秒，明显慢于 EXP-038 正常服务启动；4-8K warmup 首个请求约 40 秒，疑似触发额外 compile/capture 或 graph break。

## 精度结果

未运行。性能 smoke 已出现明确 TPOT/吞吐回归，不进入 accuracy。

## 结论

- 是否建议合并：否。
- 是否需要继续 profiling：不需要沿当前 Python routing 继续；如果未来重试 LLMM1，必须先证明不会破坏 CUDA graph / torch compile 稳态路径。
- 已知风险：isolated LLMM1 kernel 更快，但在 vLLM 服务中 route 后 TPOT P99 从约 47-49 ms 恶化到 55-58 ms，说明端到端路径受到 graph/capture/kernel mix 影响。
- 回滚方式：已删除 `use_gfx936_llmm1` routing patch，重建并强制安装默认 wheel。

## 经验复盘

- 有效做法：先做 direct kernel correctness/timing，确认 `LLMM1` 在 gfx936 上不是 assertion stub，区别于 EXP-003 的 `wvSplitK`。
- 无效做法：把 isolated `N=1` GEMM microbench 收益直接接到 vLLM `rocm_unquantized_gemm_impl`；服务中可能破坏 compile/cudagraph 或引入额外 launch/shape路径成本。
- 踩坑：从源码树直接调用 `rocm_unquantized_gemm_impl` 无法加载 installed `_rocm_C`，会误报 `_rocm_C.LLMM1` 未注册；必须从 `/tmp` 验证 installed wheel。
- 环境事实：`_rocm_C.LLMM1` 在 gfx936 上可执行且正确，但不适合当前服务 routing；candidate 服务 cold ready 明显变慢。
- 测试成本：direct microbench 约 23 秒，候选 build/install，候选服务启动约 12 分钟，`all 1` 约 3 分钟，回滚 build/install。
- 下一步建议：不要重复 LLMM1 Python-level routing；若继续 GEMM，优先寻找不破坏 graph/capture 的实现或回到 rocBLAS/Tensile/compile-level 路线。
- 固化判断：进实验记录和索引；该经验暂不升级长期指南；未达到 skill 更新门槛。
