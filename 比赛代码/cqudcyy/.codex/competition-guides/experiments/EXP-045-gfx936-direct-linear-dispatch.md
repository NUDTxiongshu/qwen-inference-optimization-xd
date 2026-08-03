# 实验：EXP-045 gfx936 direct linear dispatch

- 日期：2026-07-08
- 主协调线程：当前 goal 主线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`28d67d4` 工作树 + 当前保留候选
- 优化方向：GEMM / `rocm_unquantized_gemm` dispatch 边界
- 风险等级：高风险服务 A/B，已拒绝并回滚
- 改动摘要：临时新增 `on_gfx936()` 平台 helper，并在 `dispatch_unquantized_gemm()` 中对 gfx936 直接返回 `default_unquantized_gemm`，绕过 `torch.ops.vllm.rocm_unquantized_gemm` custom op。服务 `all 1` 无收益且略回归后，已删除该补丁并重建安装默认 wheel。
- 关键代码路径：
  - `vllm/platforms/rocm.py`
  - `vllm/model_executor/layers/utils.py`
- 合规判断：只改变未量化 linear 的数学等价调用路径，不修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数、scheduler 语义或输出采样语义；不引入 speculative decoding、剪枝、样本过滤、预缓存或持久化低精度权重。
- 是否使用 custom kernel：否；候选反而绕过 vLLM custom op，直接使用 PyTorch `F.linear`。
- 是否使用自定义环境变量：沿用当前保留候选 TunableOp 环境。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

gfx936 默认不会进入 `on_gfx9()` skinny GEMM 分支，因此 `rocm_unquantized_gemm_impl()` 多数目标 GEMM 最终仍回落到 `torch.nn.functional.linear()`。但模型图中保留 `torch.ops.vllm.rocm_unquantized_gemm` custom op 可能形成 opaque op 边界。若在 gfx936 上直接使用 `F.linear`，可能减少 compiled custom op 调度开销或改善 Inductor/TunableOp 路径。

## 命令与日志

离线 microbench：

```bash
cd /tmp
PYTORCH_TUNABLEOP_ENABLED=1 \
PYTORCH_TUNABLEOP_TUNING=0 \
PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv \
HIP_VISIBLE_DEVICES=0 \
python3 - <<'PY'
# compare torch.compile(torch.ops.vllm.rocm_unquantized_gemm)
# against torch.compile(torch.nn.functional.linear)
PY
```

候选构建和安装：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

- 候选构建日志：`/tmp/vllm_cscc_build_exp045_direct_linear_20260708T200824Z.log`
- 候选安装日志：`/tmp/vllm_cscc_install_exp045_direct_linear_20260708T200824Z.log`
- 候选服务日志：`/public/home/xdzs2026_c250/profiles/EXP-045-direct-linear-20260708T201124Z/service.log`
- 候选 throughput 日志：`/public/home/xdzs2026_c250/profiles/EXP-045-direct-linear-20260708T201124Z/throughput_all1.log`

候选 installed wheel 验证：

```text
vllm_origin /usr/local/lib/python3.10/dist-packages/vllm/__init__.py
on_gfx936 True
dispatch_name default_unquantized_gemm
```

服务和测试：

```bash
cd /public/home/xdzs2026_c250/testdata
setsid ./start_vllm.sh > <run_dir>/service.log 2>&1 &
curl http://127.0.0.1:8001/v1/chat/completions ...
./run_throughput.sh all 1
```

回滚构建和安装：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

- 回滚构建日志：`/tmp/vllm_cscc_build_reinstall_after_exp045_20260708T202123Z.log`
- 回滚安装日志：`/tmp/vllm_cscc_install_reinstall_after_exp045_20260708T202123Z.log`
- 回滚 installed wheel 验证：`dispatch_name rocm_unquantized_gemm`，`has_on_gfx936_in_dispatch False`。

## 离线 microbench

随机 BF16 tensor，TunableOp 读取当前 CSV，比较 compiled custom op 与 compiled direct `F.linear`。结果均 `diff=0.0`。

| Shape `(N,K,M)` | compiled custom | compiled linear | linear/custom | 备注 |
| --- | ---: | ---: | ---: | --- |
| `(1,5120,16384)` | 0.1739 ms | 0.1321 ms | 0.760 | direct 更快 |
| `(1,5120,34816)` | 0.2729 ms | 0.2726 ms | 0.999 | 持平 |
| `(2,5120,16384)` | 0.1939 ms | 0.1337 ms | 0.690 | direct 更快 |
| `(2,5120,34816)` | 0.2743 ms | 0.2741 ms | 0.999 | 持平 |
| `(4,5120,16384)` | 0.1906 ms | 0.1397 ms | 0.733 | direct 更快 |
| `(4,5120,34816)` | 0.2900 ms | 0.2898 ms | 0.999 | 持平 |
| `(1,5120,248320)` | 1.8980 ms | 1.8976 ms | 1.000 | 持平 |
| `(1,17408,5120)` | 0.2002 ms | 0.1505 ms | 0.752 | direct 更快 |
| `(1,6144,5120)` | 0.2001 ms | 0.1354 ms | 0.676 | direct 更快 |

该 microbench 只证明 isolated compiled call 有潜在收益，不能代表服务 CUDAGraph / Inductor graph mix。

## 性能结果

候选 `./run_throughput.sh all 1`：

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 12.68 | 1857.63 ms | 46.88 ms | 1/1 | 约 95%，停止后 0% | 相比 EXP-038/EXP-044 smoke 无收益 |
| 8k-16k | 10.06 | 3769.21 ms | 48.09 ms | 1/1 | 约 95%，停止后 0% | 低于保留候选 smoke |
| 16k-32k | 2.75 | 6286.88 ms | 48.99 ms | 1/1 | 约 95%，停止后 0% | 低于保留候选 smoke |

服务启动事实：

- model loading：51.2 GiB，138.218619 秒。
- available KV cache memory：6.69 GiB。
- GPU KV cache size：26,656 tokens，低于常规候选的 27,440 tokens。
- graph capture：8 秒，0.29 GiB。
- engine init：107.04 秒。
- curl：第一次 HTTP 200 / 12.942239 秒；第二次 HTTP 200 / 0.127507 秒。

## 精度结果

未运行。候选 all1 无性能收益且略回归，已回滚，不进入 accuracy。

| 任务类别 | Baseline | 当前方案 | Delta | 精度系数 |
| --- | ---: | ---: | ---: | ---: |
| 问答 |  |  |  |  |
| 摘要 |  |  |  |  |
| 检索 |  |  |  |  |
| 聚合 |  |  |  |  |

## 结论

- 是否建议合并：否。
- 是否需要继续 profiling：不沿 direct-linear dispatch 路线继续。离线 compiled microbench 的收益没有转化成服务级吞吐，并且 KV cache capacity 略降，说明图结构/内存占用或 capture mix 可能更差。
- 已知风险：绕过 custom op 会改变 compiled graph 边界和内存规划，服务中不一定保留 isolated GEMM timing 优势。
- 回滚方式：已删除 `on_gfx936()` helper 和 dispatch direct-linear 分支，重建并强制安装默认 wheel；当前源码对这两个文件无 diff，installed wheel 恢复 `dispatch_name rocm_unquantized_gemm`。

## 经验复盘

- 有效做法：先用 installed wheel 在 `/tmp` 做 compiled custom-vs-linear microbench，再进入服务 all1；服务验证后立即从 `/tmp` 验证 dispatch 已回滚。
- 无效做法：仅凭 isolated compiled op 更快就认为服务图会获益；该路径在 `all 1` 三档没有提升。
- 踩坑：direct `F.linear` 候选把 GPU KV cache size 从常规约 27,440 降到 26,656，说明 seemingly simple graph-boundary changes 也会影响内存预算。
- 环境事实：gfx936 当前默认 dispatch 回到 `rocm_unquantized_gemm`；TunableOp 保留候选仍是更稳的 GEMM 路线。
- 测试成本：一次离线 microbench、候选 build/install、服务启动、两次 curl、`all 1` 三档、回滚 build/install。
- 下一步建议：不要重复 gfx936 全局 direct-linear dispatch；若继续 custom-op 边界方向，需要更局部、更可控的层级 A/B，而不是全局绕过。
- 固化判断：进入实验记录并更新 `experiments/INDEX.md`；暂不更新长期流程文档；未达到更新个人 skill 的门槛。
