# 实验：EXP-048 gfx936-skinny-gemm-compile-probe

- 日期：2026-07-09
- 主协调线程：当前线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`main` / `28d67d4`
- 优化方向：ROCm custom extension / skinny GEMM readiness
- 风险等级：高风险 kernel compile probe
- 改动摘要：临时尝试让 `csrc/rocm/skinny_gemms.cu` 的真实 `wvSplitK` 实现也为 `gfx936` 编译；未接入 vLLM 服务 routing，未运行 benchmark。构建失败/超时后已回滚源码并重建安装默认 wheel。
- 关键代码路径：
  - `csrc/rocm/skinny_gemms.cu`
  - `vllm/model_executor/layers/utils.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、样本过滤、预缓存、持久化量化或模型格式转换。本实验仅验证已有 custom kernel 源码是否能为 gfx936 编译出真实实现。
- 是否使用 custom kernel：是，目标是仓库已有 `_rocm_C.wvSplitK` / skinny GEMM 源码；未进入服务路径。
- 是否使用自定义环境变量：否
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否

## 假设

EXP-003 证明当前 `_rocm_C.wvSplitK` 在 gfx936 上注册成功但运行时进入 assertion stub，因为 `skinny_gemms.cu` 只把 `gfx90a/gfx942/gfx950` 纳入 `__HIP__GFX9__` 真实实现。EXP-048 验证一个不同实现路径：如果只是编译宏遗漏 gfx936，则把 `__gfx936__` 纳入 `__HIP__GFX9__` 后，可能得到可 direct-probe 的真实 kernel，再决定是否进入后续 correctness/timing。

## 尝试 1：直接把 gfx936 纳入 GFX9 宏

临时 diff：

```diff
-#if defined(__HIPCC__) && \
-    (defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__))
+#if defined(__HIPCC__) &&                           \
+    (defined(__gfx90a__) || defined(__gfx936__) || \
+     defined(__gfx942__) || defined(__gfx950__))
   #define __HIP__GFX9__
 #endif
```

构建命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
```

结果：失败。终端输出显示 `20 errors generated when compiling for gfx936`，关键错误为 `instruction not supported on this GPU`，来自 `DOT2C` 宏中的 inline asm：

```text
v_dot2c_f32_f16
```

判断：gfx936 不是简单宏遗漏。现有 skinny GEMM 的 FP16 dot inline asm 不被当前 gfx936 编译目标支持。

## 尝试 2：gfx936 专用 DOT2C 标量 fallback

临时 diff：在 `__gfx936__` 下把 FP16 `DOT2C` 改为 `__half22float2` unpack 后做标量 float 累加，BF16 维持已有标量路径。

构建命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
```

结果：无有效构建产物。该构建跑满 3600 秒超时，未生成新 wheel。日志只停留在早期 `bdist_wheel` / `egg_info` 阶段：

```text
/tmp/vllm_cscc_build_exp048_gfx936_skinny_fallback_20260709T042239Z.log
```

超时后检查：

- 无 `python setup.py`、`cmake --build`、`ninja`、`hipcc`、`dcc`、`clang++` 残留进程。
- `hy-smi` 显示 VRAM 0%，HCU 0%。
- `dist/vllm-0.18.1+das.dtk2604-cp310-cp310-linux_x86_64.whl` 仍是旧 wheel，没有 EXP-048 新产物。

判断：即使绕过不支持的 dot asm，这条源码改动也没有形成可安装候选。不能继续 direct probe，更不能进入服务验证。

## 回滚与恢复

回滚方式：

- 恢复 `csrc/rocm/skinny_gemms.cu` 的 `__HIP__GFX9__` 宏条件。
- 恢复原始 `DOT2C` 宏。
- 重新构建并强制安装默认 wheel。

恢复命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

恢复日志：

- 构建日志：`/tmp/vllm_cscc_build_reinstall_after_exp048_20260709T052503Z.log`
- 安装日志：`/tmp/vllm_cscc_install_reinstall_after_exp048_20260709T061836Z.log`

恢复验证：

- `git diff -- csrc/rocm/skinny_gemms.cu vllm/model_executor/layers/linear.py vllm/platforms/rocm.py` 无输出。
- installed `vllm` 来源：`/usr/local/lib/python3.10/dist-packages/vllm/__init__.py`
- `dispatch_unquantized_gemm().__name__ == "rocm_unquantized_gemm"`
- `has_shape_guard False`
- `vllm._rocm_C` 可 import，`torch.ops._rocm_C.wvSplitK` 已注册。
- 无 vLLM / EngineCore / benchmark / hipprof 残留进程，`hy-smi` VRAM 0%。

## 性能结果

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k |  |  |  |  |  | 未生成候选 wheel，未运行服务 benchmark |
| 8k-16k |  |  |  |  |  | 未生成候选 wheel，未运行服务 benchmark |
| 16k-32k |  |  |  |  |  | 未生成候选 wheel，未运行服务 benchmark |

## 精度结果

| 任务类别 | Baseline | 当前方案 | Delta | 精度系数 |
| --- | ---: | ---: | ---: | ---: |
| 问答 |  |  |  |  |
| 摘要 |  |  |  |  |
| 检索 |  |  |  |  |
| 聚合 |  |  |  |  |

未运行。候选未构建成功，不进入服务或精度验证。

## 结论

- 是否建议合并：否。
- 是否需要继续 profiling：不针对 `wvSplitK` / skinny GEMM gfx936 编译路线继续。
- 已知风险：该源码依赖当前 gfx936 不支持的 `v_dot2c_f32_f16` inline asm；fallback 标量累加会显著增加编译复杂度或导致构建不可用，且即使能编译也很可能损失 kernel 性能。
- 回滚方式：已回滚并重建安装默认 wheel。

## 经验复盘

- 有效做法：没有直接把 `on_gfx9()` runtime guard 扩到 gfx936，而是先做编译级 probe；构建失败后没有安装旧候选 wheel，也没有启动服务。
- 无效做法：把 unsupported ASIC 的 assertion stub 视为简单宏遗漏。真实源码路径依赖具体 ISA 指令，gfx936 不具备当前实现需要的 FP16 dot asm。
- 踩坑：构建超时也必须视为失败候选；即使没有残留进程，也不能拿旧 wheel 做后续 probe。
- 环境事实：本机 installed `_rocm_C` 可以注册 `wvSplitK`，但注册成功仍不等价于 gfx936 可用实现；gfx936 编译真实 skinny GEMM 路线当前不可取。
- 测试成本：一次失败构建、一次超时构建、一次默认 wheel 恢复构建和安装；没有占用服务 benchmark。
- 下一步建议：不要继续 `wvSplitK` / skinny GEMM gfx936 路线。若继续 GEMM，需要写新的 gfx936/BW MMAC kernel 或寻找不依赖 `v_dot2c_f32_f16` 的已验证实现，而不是复用当前 skinny GEMM。
- 固化判断：进实验记录，并更新 `experiments/INDEX.md` 的 ROCm custom extension 方向“已验证无效 / 不要重复 / 关联实验”；不更新长期指南；未达到更新 skill 的门槛。
