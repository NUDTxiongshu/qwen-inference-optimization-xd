# 实验：EXP-066 rocBLAS direct wrapper overhead

- 日期：2026-07-09
- 主协调线程：当前 Codex goal 线程
- worktree 实验线程：无
- 子 agent：historian `019f4741-0802-7911-9d1a-adc522d03bd4`；explorer `019f4741-299d-7171-97bb-47f14ddaecd8`
- 验证线程：无；本轮没有构建 vLLM wheel、安装、启动服务、吞吐测试或精度测试
- 分支或提交：当前工作树，未修改 vLLM runtime 源码
- 优化方向：direct `rocblas_gemm_ex(solution_index)` 相对 PyTorch/TunableOp 高层 GEMM 路径的 isolated overhead 准入
- 风险等级：standalone microbenchmark-only / capability timing
- 改动摘要：新增 `tools/experiments/rocblas_gemm_timing_probe.cpp` 和 `tools/experiments/exp066_torch_tunableop_gemm_timing.py`，用随机或常量 BF16 张量对 Qwen3.5 target TN GEMM shapes 做 event timing。未改服务源码、启动脚本、TunableOp CSV 或 benchmark。
- 关键代码路径：
  - `tools/experiments/rocblas_gemm_timing_probe.cpp`
  - `tools/experiments/exp066_torch_tunableop_gemm_timing.py`
  - `vllm/model_executor/layers/utils.py`（只读接入点审查）
  - `csrc/rocm/torch_bindings.cpp`（只读 extension 注册审查）
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。本实验只测同语义 BF16 GEMM 调用开销。
- 是否使用 custom kernel：否；只直接调用 rocBLAS。
- 是否使用自定义环境变量：PyTorch 对照使用当前候选 TunableOp 环境。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 准入背景

EXP-056 已证明 rocBLAS solution-index API 不是缺失能力，PyTorch TunableOp 已使用 `Gemm_Rocblas_<id>` 选择机制，因此“直接包装 rocBLAS”不能被当作单纯补 API。此前索引要求：只有证明 TunableOp 框架开销而不是 GEMM kernel 时间成为主因，才允许重开 direct wrapper。

本轮只回答一个窄问题：在相同 target shape 上，C++ 直接调用 `rocblas_gemm_ex(..., rocblas_gemm_algo_solution_index, solution_index, ...)` 的 GPU event time 是否明显低于 PyTorch `F.linear` / `torch.mm` 加 TunableOp 的 event time。

historian 结论：GEMM/Cijk 仍是高价值入口，但单行 CSV、direct `F.linear`、LLMM1、简单 Triton、wvSplitK/gfx936 宏扩展都不要重复。

explorer 结论：原则上可以在 `rocm_unquantized_gemm_impl()` 下用严格 shape guard 接入新的 `_rocm_C` custom op，但必须有 fake/meta、CUDAGraph capture/replay 兼容和服务级验证；现有 LLMM1/wvSplitK 路线不要重复。

## 命令与日志

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-066-rocblas-direct-wrapper-overhead
```

运行前状态：无 vLLM/EngineCore/benchmark/hipprof 残留；`hy-smi` 显示 VRAM 0%。

direct rocBLAS probe 编译：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
/opt/dtk/bin/hipcc -std=c++17 -O2 \
  tools/experiments/rocblas_gemm_timing_probe.cpp \
  -L/opt/dtk-26.04-DCC2602-0317/lib -lrocblas \
  -Wl,-rpath,/opt/dtk-26.04-DCC2602-0317/lib \
  -o /tmp/rocblas_gemm_timing_probe \
  2>&1 | tee /public/home/xdzs2026_c250/profiles/EXP-066-rocblas-direct-wrapper-overhead/build.log
```

第一次编译未加 `-L` 时失败于 `unable to find library -lrocblas`，随后用显式 lib path 编译成功；仅有 `hipFree` 返回值 warning。

direct rocBLAS timing：

```bash
/tmp/rocblas_gemm_timing_probe --warm 4 --iters 8 \
  2>&1 | tee /public/home/xdzs2026_c250/profiles/EXP-066-rocblas-direct-wrapper-overhead/rocblas_timing.log
```

PyTorch/TunableOp 对照：

```bash
PYTORCH_TUNABLEOP_ENABLED=1 \
PYTORCH_TUNABLEOP_TUNING=0 \
PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv \
python3 tools/experiments/exp066_torch_tunableop_gemm_timing.py --warm 4 --iters 8 \
  2>&1 | tee /public/home/xdzs2026_c250/profiles/EXP-066-rocblas-direct-wrapper-overhead/torch_tunableop_linear_timing.log
```

TunableOp 状态确认：

```text
torch.cuda.tunable.is_enabled() True
torch.cuda.tunable.tuning_is_enabled() False
```

## 性能结果

Best direct rocBLAS 从 `standard`、`solution:20849`、`solution:20854`、`solution:20981` 中选最小 mean。PyTorch 列使用 `F.linear(x, w, None)`，与 vLLM unquantized linear 高层调用更接近。

| Shape `(N,K,M)` | Best direct rocBLAS ms | Algo/solution | `F.linear` + TunableOp ms | Direct / `F.linear` |
| --- | ---: | --- | ---: | ---: |
| `(1, 5120, 14336)` | 0.12580 | `solution:20849` | 0.15682 | 0.802 |
| `(1, 5120, 16384)` | 0.14268 | `solution:20849` | 0.17160 | 0.831 |
| `(1, 5120, 34816)` | 0.27876 | `solution:20849` | 0.31540 | 0.884 |
| `(1, 17408, 5120)` | 0.15734 | `solution:20854` | 0.19140 | 0.822 |
| `(2, 5120, 16384)` | 0.14284 | `solution:20849` | 0.17562 | 0.813 |
| `(2, 5120, 34816)` | 0.28066 | `solution:20849` | 0.31944 | 0.879 |
| `(4, 5120, 16384)` | 0.14800 | `solution:20854` | 0.17772 | 0.833 |
| `(4, 5120, 34816)` | 0.29592 | `solution:20854` | 0.33208 | 0.891 |

Raw log notes:

- For retained `N=1` rows, direct `solution:20849` matches the TunableOp CSV chosen solution and is still lower than `F.linear` event time.
- For retained `N=4` rows, direct `solution:20854` matches the TunableOp CSV chosen solution and is lower than `F.linear` event time.
- For `N=2`, direct `standard` and `solution:20849` are essentially tied, consistent with the CSV using `Default`.
- For down-proj-like `(1,17408,5120)`, direct `standard/20849/20854` are close and all much faster than `solution:20981`.

## 精度结果

未运行 accuracy。原因：没有 runtime 候选或服务 patch。

## 结论

- 是否建议合并：不建议；本轮没有 vLLM runtime 源码候选。
- 是否需要验证线程：暂不需要；本轮没有 build/install/start service/run_throughput/run_accuracy。
- 是否需要继续：可以作为下一步 guarded `_rocm_C` direct-rocBLAS prototype 的准入证据，但不能声明服务收益。
- 已知风险：
  - direct rocBLAS probe 使用 C++ 常量 BF16 buffer，PyTorch 对照使用随机张量；GEMM kernel 时间通常不依赖数据分布，但这不是 correctness 测试。
  - event timing 不覆盖 Python CPU dispatch，也不证明 CUDAGraph replay 中收益会保留。
  - 新 custom op 可能复现 EXP-040/043 的服务级 TPOT 回归，除非先证明 fake/meta、`torch.compile(fullgraph=True)` 和 single-op CUDAGraph capture/replay 兼容。
  - direct wrapper 如果只重复 TunableOp solution selection 而没有降低 graph replay 里的实际成本，不应进入服务验证。
- 回滚方式：删除 `tools/experiments/rocblas_gemm_timing_probe.cpp`、`tools/experiments/exp066_torch_tunableop_gemm_timing.py`、本记录和 profile 目录；未改 runtime 源码，无需重建 wheel。

## 下一步验证门槛

若继续 direct wrapper，只允许作为独立 worker/worktree 的小范围原型：

1. 新增 `_rocm_C` op 直接调用 `rocblas_gemm_ex`，严格 guard `gfx936`、BF16、bias None、contiguous、目标 `(N,K,M)`。
2. 为 op 注册 fake/meta，确认 `torch.compile(fullgraph=True)` 无 graph break。
3. 离线验证 single-op CUDA/HIP graph capture/replay 正常，且 event timing 接近本轮 direct rocBLAS。
4. 只有离线全部通过，才交给验证线程构建安装、启动服务、curl、`all 1` smoke；如果 smoke 不回归，再按高风险路线跑分档吞吐和 accuracy。

## 经验复盘

- 有效做法：用 direct C++ rocBLAS event timing 对比 `F.linear` + TunableOp event timing，补足 EXP-056 “API 不缺”之外的 overhead 证据。
- 无效做法：把 solution-index capability discovery 直接当服务优化；没有 overhead timing 时 direct wrapper 不是新路线。
- 踩坑：`hipcc` 默认链接路径找不到 `librocblas`，需要显式 `-L/opt/dtk-26.04-DCC2602-0317/lib` 和 rpath。
- 环境事实：BW/gfx936 上 target BF16 TN shapes 的 direct rocBLAS event time 比 `F.linear` + TunableOp 低约 11%-20%；这提供了下一步原型准入，但仍需要 compile/graph/service 验证。
- 测试成本：一次成功 C++ 编译、两次 standalone timing，未启动服务，未构建 vLLM wheel。
- 固化判断：进入单次实验记录并更新 `experiments/INDEX.md`；不更新长期指南；未达到更新 personal skill 的门槛。

## 后续 prototype patch：guarded `_rocm_C` direct rocBLAS

- 日期：2026-07-09
- 分支或提交：当前工作树，未提交
- 改动摘要：实现最小 guarded `_rocm_C.rocblas_bf16_tn_gemm` BF16 TN GEMM prototype，并在 `rocm_unquantized_gemm_impl()` 中只对 EXP-066 target shapes 路由。
- 关键代码路径：
  - `csrc/rocm/rocblas_direct_gemm.cpp`
  - `csrc/rocm/ops.h`
  - `csrc/rocm/torch_bindings.cpp`
  - `CMakeLists.txt`
  - `vllm/_custom_ops.py`
  - `vllm/model_executor/layers/utils.py`
- Guard 条件：仅当 `_GCN_ARCH` 包含 `gfx936`、`bias is None`、`x.dtype == weight.dtype == torch.bfloat16`、`x`/`weight` 都是 CUDA/HIP tensor 且同设备、二者均为 2D contiguous、`x.shape[1] == weight.shape[1]`，并且 `(N,K,M)` 命中 `{(1,5120,14336),(1,5120,16384),(1,5120,34816),(2,5120,16384),(2,5120,34816),(4,5120,16384),(4,5120,34816),(1,17408,5120)}` 时启用；其它情况完全 fallback 到原路径。
- Solution mapping：`N=1,K=5120 -> 20849`；`N=2,K=5120 -> 0`；`N=4,K=5120 -> 20854`；`(1,17408,5120) -> 20854`。
- 离线检查：
  - `python -m py_compile vllm/_custom_ops.py vllm/model_executor/layers/utils.py`
  - `git diff --check -- CMakeLists.txt csrc/rocm/ops.h csrc/rocm/torch_bindings.cpp csrc/rocm/rocblas_direct_gemm.cpp vllm/_custom_ops.py vllm/model_executor/layers/utils.py`
  - `grep` 确认 CMake source、C++ op schema、Python fake impl 和 routing guard 均存在。
- 未执行：未构建 wheel、未安装、未启动服务、未跑 throughput 或 accuracy，符合本轮 worker 限制。
- 风险：尚未证明 `_rocm_C` direct op 能在当前 wheel 中成功编译链接；尚未验证 `torch.compile(fullgraph=True)`、single-op HIP graph capture/replay、数值一致性或服务级 TPOT/TTFT。该 patch 仍是高风险 prototype，不能作为服务收益结论。
- 下一步：交给专门验证线程先构建但不安装旧 wheel，随后做 isolated import/op/fake/compile/graph/correctness 检查；通过后再按高风险验证路线启动服务并跑分档 throughput 与多任务 accuracy。
- 经验固化：本轮只把实现细节留在 EXP-066；不更新长期指南、不更新 personal skill。`experiments/INDEX.md` 已有 direct wrapper prototype 入口，本轮不再重复更新。

## 验证线程结果：guarded direct rocBLAS prototype

- 日期：2026-07-09
- 验证线程：delegated validation thread from `019f46b5-42ae-7be3-b158-ad63dcc9f9b5`
- 日志目录：`/public/home/xdzs2026_c250/profiles/EXP-066-rocblas-direct-wrapper-overhead/validation-20260709T145218Z`
- 初始环境检查：`ps_vllm_enginecore_benchmark_hipprof.txt` 显示无 vLLM/EngineCore/benchmark/hipprof 残留；`hy_smi_initial.txt` 显示 VRAM 0%、HCU 0%。
- 初始快照：`git_status.txt`、`key_diff_stat.txt`、`git_diff_check.txt` 已保存；`git diff --check` 无输出。

执行命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

第一次构建和安装结果：

- `build_bdist_wheel.log`：成功，exit `0`；日志确认编译了 `csrc/rocm/rocblas_direct_gemm.cpp`。
- `pip_install.log`：成功，安装 `vllm-0.18.1+das.dtk2604`。
- `/tmp` installed package 验证 `installed_import_check.log`：`import vllm, vllm._rocm_C` 成功；`torch.ops._rocm_C.rocblas_bf16_tn_gemm` 存在；`vllm._custom_ops` fake impl/wrapper 可 import。

第一次 isolated 结果：

- 命令：从 `/tmp` 使用 BF16 random tensors 对指定 target shapes 跑 `ops.rocblas_bf16_tn_gemm(x, w, solution)` 对比 `torch.nn.functional.linear(x, w, None)`。
- 结果：第一组 `(1,5120,14336)` 在 real op 调用前即失败，未得到 correctness 或 timing 数据。
- 错误：`RuntimeError: HIPGuardImpl initialized with non-HIP DeviceType: cuda`。
- 日志：`isolated_correctness_timing.log`。
- 补充 probe：`compile_graph_probe.log` 显示 `torch.compile(fullgraph=True)` 和单 op `torch.cuda.CUDAGraph` capture/replay 均复现同一 `HIPGuardImpl initialized with non-HIP DeviceType: cuda` 错误。
- 结论：未满足 isolated correctness/compile/graph 准入，按纪律未启动服务。

主协调线程随后做了窄修补：

- 文件：`csrc/rocm/rocblas_direct_gemm.cpp`
- 内容：把 `#include <c10/hip/HIPGuard.h>` / `c10::hip::HIPGuard device_guard(x.device())` 改为仓库常见 guard 写法 `#include <c10/cuda/CUDAGuard.h>` / `const at::cuda::OptionalCUDAGuard device_guard(device_of(x));`。
- 验证线程记录：`validation_notes.md`、`rocblas_direct_gemm_after_guard_fix.diff`。

修补后重新构建：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
```

结果：

- `build_bdist_wheel_after_guard_fix.log`：失败，exit `1`。
- 失败点：`CMakeFiles/_rocm_C.dir/csrc/rocm/rocblas_direct_gemm.cpp.o`。
- 关键错误：`/usr/local/lib/python3.10/dist-packages/torch/include/c10/cuda/CUDAMacros.h:9:10: fatal error: c10/cuda/impl/cuda_cmake_macros.h: No such file or directory`。
- 错误摘要：`build_after_guard_fix_error_extract.txt`。
- 按纪律：修补后 build 失败，因此没有安装旧 wheel，没有重新运行 installed package、isolated correctness/timing、compile、graph、服务 smoke、throughput 或 accuracy。

服务与性能结果：

| 项目 | 结果 |
| --- | --- |
| 修补后 build/install | build failed；install not run |
| installed package op 验证 | 仅第一次 wheel 通过；修补后未安装 |
| isolated correctness/timing | failed at first shape before metrics |
| `torch.compile(fullgraph=True)` | failed with same guard runtime error on first wheel |
| single-op CUDA/HIP graph | failed with same guard runtime error on first wheel |
| 服务启动 | 未启动 |
| `run_throughput.sh all 1` | 未运行 |
| TTFT P99 / TPOT P99 / Output Tokens/s | 无数据 |
| accuracy | 未运行 |

结论与下一步建议：

- 当前 direct rocBLAS prototype 不能继续服务 smoke：第一次安装包 real op 因 guard 错误失败；主线程修补后当前工作树又无法构建。
- 不建议继续 `all10` 或 accuracy；应先修复 `rocblas_direct_gemm.cpp` 的 device guard/include 兼容性，并重新从 build/install 开始验证。
- 本次经验应保留在 EXP-066 实验文件中，不更新长期 guide，不更新 personal skill。是否更新 `experiments/INDEX.md` 为“prototype blocked by build/runtime guard failure”由主协调线程决定。

## 验证线程结果：validation-20260710T024615Z

- 日期：2026-07-10
- 验证线程：delegated validation thread from `019f46b5-42ae-7be3-b158-ad63dcc9f9b5`；旧验证线程 `019f475c-0a87-7293-a591-5994161862b0` 未并发使用。
- 日志目录：`/public/home/xdzs2026_c250/profiles/EXP-066-rocblas-direct-wrapper-overhead/validation-20260710T024615Z`
- 当前源码状态：`csrc/rocm/rocblas_direct_gemm.cpp` 使用 `#include <c10/hip/HIPGuard.h>` 和 `c10::hip::HIPGuard(static_cast<c10::DeviceIndex>(x.get_device()))`。
- 初始检查：`ps_vllm_enginecore_benchmark_hipprof_build.txt` 为空；`hy_smi_initial.txt` 显示 VRAM 0%、HCU 0%。`old_validation_failure_summary.txt` 记录旧轮次的 `HIPGuardImpl initialized with non-HIP DeviceType: cuda` 和 `c10/cuda/impl/cuda_cmake_macros.h` 构建失败。
- 最终停止状态：服务已通过 `kill -TERM -<service pid>` 停止；`service_after_stop_session_ps.txt` 和 `ps_final_vllm_enginecore_benchmark_hipprof.txt` 为空；`hy_smi_final.txt` 显示 VRAM 0%、HCU 0%。

执行命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps

cd /tmp
# installed package import/op/fake check
# isolated correctness/timing over eight target BF16 TN shapes
# torch.compile(fullgraph=True) and single-op torch.cuda.CUDAGraph capture/replay

cd /public/home/xdzs2026_c250/testdata
chmod +x *.sh
setsid ./start_vllm.sh > /public/home/xdzs2026_c250/profiles/EXP-066-rocblas-direct-wrapper-overhead/validation-20260710T024615Z/service.log 2>&1 &
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.5-27B","messages":[{"role":"user","content":"ping"}],"temperature":0.0,"max_tokens":1}'
./run_throughput.sh all 1
```

Gate 结果：

| Gate | 结果 | 日志 |
| --- | --- | --- |
| build | 通过，exit `0` | `build_bdist_wheel.log` |
| install | 通过，安装 `vllm-0.18.1+das.dtk2604` | `pip_install_force_reinstall.log` |
| installed package import/op/fake | 通过；从 `/tmp` import installed `vllm`、`vllm._rocm_C`；`torch.ops._rocm_C.rocblas_bf16_tn_gemm`、Python wrapper 和 meta fake 均存在 | `installed_package_op_fake_check.log` |
| isolated correctness/timing | 通过；八个 target shape 均与 `torch.nn.functional.linear` BF16 结果 exact equal，`max_abs=0.0`、`mean_abs=0.0`、`allclose=True` | `isolated_correctness_timing.log` |
| `torch.compile(fullgraph=True)` | 通过；target `(1,5120,14336)` first/second compiled output exact equal | `compile_fullgraph_and_cudagraph.log` |
| single-op CUDA/HIP graph capture/replay | 通过；target `(1,5120,14336)` replay output exact equal | `compile_fullgraph_and_cudagraph.log` |
| service startup | 通过；模型加载 52.83s，`torch.compile` 111.00s，graph capture 18s，`Application startup complete` | `service.log`, `service_final_key_lines.txt` |
| curl smoke | 通过；两次 HTTP 200，第一次 cold `111.222117s`，第二次 warm `0.125738s` | `curl_chat_1.log`, `curl_chat_2.log` |
| `./run_throughput.sh all 1` | 通过；三档 failed=0 | `throughput_all1.log`, `throughput_results/*.json` |

Isolated event timing 摘要：

| Shape `(N,K,M)` | Solution | Direct mean ms | `F.linear` mean ms | Direct / linear |
| --- | ---: | ---: | ---: | ---: |
| `(1,5120,14336)` | 20849 | 0.1480 | 0.1554 | 0.952 |
| `(1,5120,16384)` | 20849 | 0.1627 | 0.1713 | 0.950 |
| `(1,5120,34816)` | 20849 | 0.3092 | 0.3174 | 0.974 |
| `(2,5120,16384)` | 0 | 0.1659 | 0.1745 | 0.951 |
| `(2,5120,34816)` | 0 | 0.3111 | 0.3192 | 0.975 |
| `(4,5120,16384)` | 20854 | 0.1700 | 0.1789 | 0.950 |
| `(4,5120,34816)` | 20854 | 0.3229 | 0.3324 | 0.971 |
| `(1,17408,5120)` | 20854 | 0.1796 | 0.1924 | 0.933 |

`all 1` smoke 指标：

| 输入长度档 | Output Tokens/s | TTFT P99 ms | TPOT P99 ms | completed | failed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4k-8k | 12.68 | 1857.90 | 46.88 | 1 | 0 |
| 8k-16k | 10.23 | 3759.12 | 48.13 | 1 | 0 |
| 16k-32k | 2.79 | 6150.44 | 48.96 | 1 | 0 |

结论：

- 本轮修复后的 direct rocBLAS guarded prototype 已通过 build/install/import/fake/isolated correctness/timing/`torch.compile(fullgraph=True)`/single-op graph capture/replay/service smoke/`all 1` 全部准入 gate。
- `all 1` 只证明服务链路可用，不能证明收益。三档指标与既有 `all 1` 水平基本持平或略低，没有服务级收益信号。
- 按主协调线程决策，不继续 `all10`、分档高风险吞吐或 accuracy。
- 建议回滚或默认禁用 runtime 路由；保留 direct rocBLAS isolated timing、compile/graph 兼容性和 smoke 结果作为 EXP-066 记录。若未来重开，必须先有新的服务级 profile 证据或更明确的 graph replay kernel attribution，再进入高风险分档吞吐和 accuracy。
- 经验归档：本次经验保留在 EXP-066 实验文件；不更新长期 guide，不更新 personal skill。是否更新 `experiments/INDEX.md` 的方向状态由主协调线程决定。

## Cleanup reinstall after rejecting runtime route

- 日期：2026-07-10
- 主协调线程决策：active direct-rocBLAS runtime route 已拒绝/回滚；源码不再注册或调用 `rocblas_bf16_tn_gemm`，standalone 实验工具和 EXP 记录保留。
- Cleanup 日志：`validation-logs/EXP-066-cleanup-20260710/`。原请求路径 `.codex/competition-guides/experiments/validation-logs/EXP-066-cleanup-20260710/` 在当前 managed sandbox 中为 read-only，无法创建。
- Runtime source refs：对 `CMakeLists.txt`、`csrc`、`vllm` 搜索 `rocblas_bf16_tn_gemm|rocblas_direct_gemm|_ROCM_DIRECT_ROCBLAS`，无命中。
- 进程状态：filtered process check 为空；cleanup 未启动服务、未跑 throughput、未跑 accuracy。
- DCU 状态：当前 managed sandbox 不暴露 `/dev/dri`，`hy-smi` 返回 `No device available`，因此无法在本 cleanup 环境内确认 DCU 读数。
- Build：`python setup.py bdist_wheel` 成功，exit `0`。
- Install：`python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps` 失败，exit `1`。pip 因 normal site-packages 不可写而 fallback 到 user install，随后被 sandbox 阻止写 `/root/.local/lib`：`ERROR: Could not install packages due to an OSError: [Errno 30] Read-only file system: '/root/.local/lib'`。
- Installed package smoke：未运行。原因是 cleanup install 失败，继续从 `/tmp` import 会验证旧/stale installed wheel，不符合清理验证目的。
- 结论：cleanup wheel 已从当前回滚源码成功构建，但当前 sandbox 阻止 reinstall，环境中已安装包可能仍是此前 prototype wheel。需要在允许写 site-packages 的验证环境重新执行 force reinstall 后，再从 `/tmp` 确认 `torch.ops._rocm_C.rocblas_bf16_tn_gemm` 不存在。
- 经验归档：本次只记录在 EXP-066；不更新长期 guide，不更新 personal skill。

## 协调线程最终处置

- 决策：严格 shape-guarded direct `rocblas_gemm_ex(solution_index)` runtime wrapper 已拒绝作为当前竞赛服务候选，相关 CMake source、`_rocm_C` schema/implementation、Python fake/wrapper 和 `rocm_unquantized_gemm_impl()` routing 已从源码移除。
- 依据：prototype 通过 build、isolated exact BF16 correctness、fullgraph、single-op graph capture、service smoke 和 `all 1`，但 `all 1` 不是 A/B 收益证据，且没有出现足以进入高风险分档吞吐与 accuracy 阶段的服务级收益信号。
- 未执行：`all 10`、分档 `10/20/15` 和四类 accuracy。原因是候选不保留，不得将 isolated exact equality 或 `all 1` 表述为端到端精度、SLA 或吞吐收益证明。
- 环境处置：回滚源码的 cleanup wheel 已在 `validation-logs/EXP-066-cleanup-20260710/` 成功构建；受管验证 sandbox 阻止写入 `/root/.local/lib`，force reinstall 失败，因此当前 installed wheel 仍可能是 prototype 版本。下一次服务或 benchmark 前，具备 site-packages 写权限的验证线程必须重新 build、force-reinstall，并从 `/tmp` 确认 direct op 不存在。
- 重新准入条件：只能是有新的服务级 graph-replay attribution 的不同 native MFMA/Tensile-style 实现，或其他能证明实际 replay kernel time 会下降的不同路径；不得重做同一 direct rocBLAS wrapper/routing。
