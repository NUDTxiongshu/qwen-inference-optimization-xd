# 实验：EXP-002 rocm-c-packaging

- 日期：2026-07-08
- 主协调线程：当前线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`main` / `99d6583`，工作区包含既有未提交文档与版本文件改动；本实验新增 `setup.py` 改动
- 优化方向：B0，启用 HIP 下 `vllm._rocm_C` 构建和打包
- 风险等级：低风险构建/packaging 前置实验；不改变运行时 GEMM routing
- 改动摘要：取消 `setup.py` 中 HIP-only `CMakeExtension(name="vllm._rocm_C")` 注释，使已有 CMake `_rocm_C` target 进入 wheel 构建
- 关键代码路径：`setup.py`，`CMakeLists.txt`，`csrc/rocm/torch_bindings.cpp`，`csrc/rocm/skinny_gemms.cu`，`csrc/rocm/attention.cu`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。只启用已有 ROCm extension 的构建和 op 注册。
- 是否使用 custom kernel：是，仓库已有 `_rocm_C` extension / `wvSplitK` custom op 被打包；本轮未启用任何 runtime routing
- 是否使用自定义环境变量：否
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否

## 命令与日志

- 构建命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
```

  - 结果：成功。CMake 日志显示 `Running hipify on _rocm_C extension source files`，并构建 `_rocm_C` target。

- wheel 内容检查：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python3 - <<'PY'
import glob, zipfile
wheels = sorted(glob.glob('dist/vllm-*.whl'))
wheel = wheels[-1]
print(wheel)
with zipfile.ZipFile(wheel) as z:
    hits = [n for n in z.namelist() if n == 'vllm/_rocm_C.abi3.so']
    print('vllm/_rocm_C.abi3.so:', bool(hits))
    if hits:
        print('size:', z.getinfo(hits[0]).file_size)
PY
```

  - 结果：`dist/vllm-0.18.1+das.dtk2604-cp310-cp310-linux_x86_64.whl` 包含 `vllm/_rocm_C.abi3.so`，大小 `84370280` bytes。

- 安装命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

  - 结果：成功安装 `vllm-0.18.1+das.dtk2604`。

- installed package / op 注册检查：

```bash
cd /public/home/xdzs2026_c250/testdata
command -v vllm
python3 - <<'PY'
import importlib.util
for name in ['vllm', 'vllm._C', 'vllm._rocm_C']:
    spec = importlib.util.find_spec(name)
    print(name, spec.origin if spec else None)
PY
python3 - <<'PY'
import torch
import vllm._rocm_C
print('import vllm._rocm_C ok')
print('has namespace:', hasattr(torch.ops, '_rocm_C'))
print('has wvSplitK:', hasattr(torch.ops._rocm_C, 'wvSplitK'))
print('has wvSplitKrc:', hasattr(torch.ops._rocm_C, 'wvSplitKrc'))
print('has LLMM1:', hasattr(torch.ops._rocm_C, 'LLMM1'))
PY
```

  - 结果：`vllm` resolves to `/usr/local/bin/vllm`; installed package resolves under `/usr/local/lib/python3.10/dist-packages`; `import vllm._rocm_C ok`; `torch.ops._rocm_C.wvSplitK`、`wvSplitKrc`、`LLMM1` 均存在。

- 服务启动命令：未运行；B0 验证门槛是 build/install/op-registration。
- 测试命令：未运行 throughput 或 accuracy；B0 不改变 runtime routing，且目标文件只作为 Candidate A 前置能力。
- 日志路径：本轮未单独 tee 长日志；关键信息保存在当前线程命令输出与本文件。

## 性能结果

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k |  |  |  |  |  | B0 未跑服务 benchmark |
| 8k-16k |  |  |  |  |  | B0 未跑服务 benchmark |
| 16k-32k |  |  |  |  |  | B0 未跑服务 benchmark |

## 精度结果

| 任务类别 | Baseline | 当前方案 | Delta | 精度系数 |
| --- | ---: | ---: | ---: | ---: |
| 问答 |  |  |  |  |
| 摘要 |  |  |  |  |
| 检索 |  |  |  |  |
| 聚合 |  |  |  |  |

## 结论

- 是否建议合并：建议保留作为 Candidate A 前置条件。它只启用已有 extension 构建打包，不改变默认推理路径。
- 是否需要继续 profiling：不需要为 B0 单独 profiling；下一步应进入 Candidate A 前先做 `wvSplitK` shape/correctness probe 与受限 routing 代码审计。
- 已知风险：wheel 增加约 84 MB compiled extension；如果后续平台缺失相关 ROCm runtime symbols，服务 import 可能暴露动态链接问题。本轮 installed import 已通过。
- 回滚方式：恢复 `setup.py` 中 `if _is_hip(): ext_modules.append(CMakeExtension(name="vllm._rocm_C"))` 为注释状态，重新 `python setup.py bdist_wheel` 并 `python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps`。

## 经验复盘

- 有效做法：先单独验证 packaging，避免把 extension build 问题和 GEMM routing 性能/正确性问题混在同一实验里；从 `/public/home/xdzs2026_c250/testdata` 验证 installed package，避免源码树导入污染。
- 无效做法：无。
- 踩坑：`pip install` 仍可能报告旧安装不可卸载，因此本仓库继续使用 `python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps` 作为源码改动后的唯一安装方式。
- 环境事实：当前 CMake 已有 `_rocm_C` target，`setup.py` package data 也已有 `vllm/_rocm_C.abi3.so` 预编译 wheel抽取入口；缺口只是 HIP extension 未加入 `ext_modules`。启用后 `torch.ops._rocm_C.wvSplitK` 能注册。
- 测试成本：一次 wheel 构建约 5.5 分钟，force reinstall 约 15 秒，import/op-registration 检查约 18 秒。
- 下一步建议：Candidate A 只在 `rocm_unquantized_gemm_impl` 中对 gfx936、Qwen3.5 target decode shapes、`n <= 4`、`K=5120`、`M in {16384, 34816}`、BF16/FP16、weight contiguous、`bias is None`、`VLLM_ROCM_USE_SKINNY_GEMM` enabled 的场景受限调用 `torch.ops._rocm_C.wvSplitK`；先做 correctness，再启动服务与小样本 throughput/accuracy。
- 固化判断：本次经验保留在实验记录即可；尚未达到更新长期 guide 或个人 skill 的门槛。
