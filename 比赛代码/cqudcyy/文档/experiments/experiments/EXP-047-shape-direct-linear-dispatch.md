# 实验：EXP-047 shape-direct-linear-dispatch

- 日期：2026-07-09
- 主协调线程：当前线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`main` / `28d67d4`
- 优化方向：PyTorch TunableOp / rocBLAS GEMM solution 后的 shape-specific direct `F.linear` routing
- 风险等级：高风险
- 改动摘要：临时在 gfx936 上只针对少数 EXP-045 microbench 显示 direct compiled linear 更快的权重 shape 绕过 `rocm_unquantized_gemm` custom op，改走 `torch.nn.functional.linear`；服务级无收益后已回滚并重装默认 wheel。
- 关键代码路径：
  - `vllm/platforms/rocm.py`
  - `vllm/model_executor/layers/linear.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、样本过滤、预缓存、持久化量化或模型格式转换。该实验只改变目标 shape 的 GEMM dispatch 路径。
- 是否使用 custom kernel：否；依赖现有 PyTorch/rocBLAS 路径。
- 是否使用自定义环境变量：保留当前候选 TunableOp 运行环境，服务启动脚本继续使用 `PYTORCH_TUNABLEOP_ENABLED=1`、`PYTORCH_TUNABLEOP_TUNING=0` 和既有 CSV。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否

## 假设

EXP-045 显示 gfx936 上全局 direct `F.linear` routing 的服务级收益为负，但 isolated compiled microbench 中少数 target shape 仍有 direct linear 优势。本实验只覆盖这些候选 shape，试图避免全局绕过 custom op 的副作用：

- `(16384, 5120)`
- `(5120, 6144)`
- `(5120, 17408)`

预期如果 microbench 优势可在服务 CUDAGraph replay 中保留，应主要改善 decode TPOT 和三档 Output Tokens/s。

## 命令与日志

- 候选构建命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
```

- 候选安装命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

- 服务启动命令：

```bash
cd /public/home/xdzs2026_c250/testdata
chmod +x *.sh
./start_vllm.sh
```

- 测试命令：

```bash
cd /public/home/xdzs2026_c250/testdata
./run_throughput.sh all 1
```

- 日志路径：
  - 候选构建日志：`/tmp/vllm_cscc_build_exp047_shape_direct_linear_20260708T205620Z.log`
  - 候选安装日志：`/tmp/vllm_cscc_install_exp047_shape_direct_linear_20260708T205620Z.log`
  - 服务与吞吐日志目录：`/public/home/xdzs2026_c250/profiles/EXP-047-shape-direct-linear-20260708T210242Z`
  - 吞吐日志：`/public/home/xdzs2026_c250/profiles/EXP-047-shape-direct-linear-20260708T210242Z/throughput_all1.log`
  - 回滚构建日志：`/tmp/vllm_cscc_build_reinstall_after_exp047_20260708T211241Z.log`
  - 回滚安装日志：`/tmp/vllm_cscc_install_reinstall_after_exp047_20260708T211241Z.log`

服务日志事实：

- `load_format=runai_streamer`
- `Model loading took 51.2 GiB memory and 160.303978 seconds`
- `Available KV cache memory: 6.76 GiB`
- `GPU KV cache size: 27,440 tokens`
- `Application startup complete`

## 性能结果

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 12.69 | 1857.93 ms | 46.82 ms | 1/1 | 未单独记录 | 无服务级收益 |
| 8k-16k | 10.06 | 3770.58 ms | 48.05 ms | 1/1 | 未单独记录 | 无服务级收益 |
| 16k-32k | 2.79 | 6162.17 ms | 49.02 ms | 1/1 | 未单独记录 | 无服务级收益 |

参考对比：EXP-038 post-reinstall smoke 的默认候选 `all 1` 为 `4K-8K 12.72`、`8K-16K 10.25`、`16K-32K 2.80`。本实验三档均未超过默认候选，8K-16K 还略慢。

## 精度结果

| 任务类别 | Baseline | 当前方案 | Delta | 精度系数 |
| --- | ---: | ---: | ---: | ---: |
| 问答 |  |  |  |  |
| 摘要 |  |  |  |  |
| 检索 |  |  |  |  |
| 聚合 |  |  |  |  |

未运行精度测试。原因：`all 1` 吞吐/TPOT 没有收益，实验已按高风险失败路线回滚，不扩大测试成本。

## 结论

- 是否建议合并：否。
- 是否需要继续 profiling：不针对同一路线继续。shape-specific direct `F.linear` dispatch 没有把 isolated microbench 优势转化为服务级收益。
- 已知风险：该路线改变 compiled graph/custom op boundary，可能影响 CUDAGraph replay、TunableOp 命中、KV cache capacity 或 kernel 邻近 pattern；服务结果已显示没有净收益。
- 回滚方式：移除 `vllm/platforms/rocm.py` 中的 gfx936 helper 和 `vllm/model_executor/layers/linear.py` 中的 shape guard，然后重新执行 `python setup.py bdist_wheel` 与 `python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps`。
- 回滚验证：当前安装包检查结果为 `dispatch rocm_unquantized_gemm`，`has_shape_guard False`；源码 `linear.py` / `rocm.py` 中未检出 `_GFX936_DIRECT_LINEAR_WEIGHTS` 或 `on_gfx936`。

## 经验复盘

- 有效做法：先把 EXP-045 的全局失败路线缩小为 shape-specific probe，并在 `all 1` 无收益后立即回滚，避免把高风险 dispatch 改动叠加到后续实验。
- 无效做法：isolated compiled microbench 的少数 direct linear 优势不足以证明服务 CUDAGraph replay 中的端到端收益；custom op boundary 和 TunableOp 环境的相互作用必须用竞赛脚本验证。
- 踩坑：direct `F.linear` 路线容易重复诱导为“更少自定义 op 即更快”，但 EXP-045 和 EXP-047 都显示服务级不成立。
- 环境事实：默认候选环境下 `GPU KV cache size` 仍为 27,440 tokens；本实验没有改善 KV capacity 或长档吞吐。
- 测试成本：一次源码 patch、一次 build/install、一次服务启动、一次 `all 1`、一次回滚 build/install。
- 下一步建议：不要继续做 direct `F.linear` service routing，包括全局绕过和少数 shape guard。若继续 GEMM，应转向新的 profile 证据、真正 custom kernel、或更细粒度 graph/kernel attribution。
- 固化判断：进实验记录，并更新 `experiments/INDEX.md` 的 GEMM 方向“已验证无效 / 不要重复 / 关联实验”；不更新流程文档；未达到更新 skill 的门槛。
