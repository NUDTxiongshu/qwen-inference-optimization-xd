# 实验：EXP-043 llmm1-fake-compile-route

- 日期：2026-07-09
- 主协调线程：当前 goal 主线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`main` / `28d67d4` + 当前工作区保留候选
- 优化方向：为 `_rocm_C.LLMM1` 补 fake impl 后重试 gfx936 目标 decode GEMM routing
- 风险等级：高风险 kernel routing probe
- 改动摘要：临时为 `_rocm_C::LLMM1` 注册 fake impl，使其可被 `torch.compile(fullgraph=True)` 捕获；同时在 `rocm_unquantized_gemm_impl()` 中只对 gfx936、`n==1,k==5120,m in {14336,16384,34816},bias is None,weight contiguous` 路由到 `ops.LLMM1()`。服务验证回归后已回滚并重装默认 wheel。
- 关键代码路径：`vllm/_custom_ops.py`、`vllm/model_executor/layers/utils.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。该实验只替换部分数学等价 GEMM kernel。
- 是否使用 custom kernel：是，使用仓库已有 `_rocm_C.LLMM1`。
- 是否使用自定义环境变量：沿用当前候选 TunableOp 环境；无新增运行环境变量。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否

## 命令与日志

离线 graph-break 验证：

```bash
cd /tmp
python3 - <<'PY'
import torch, torch._dynamo as dynamo
import vllm._custom_ops as ops
x = torch.randn(1, 5120, device="cuda", dtype=torch.bfloat16).contiguous()
w = torch.randn(14336, 5120, device="cuda", dtype=torch.bfloat16).contiguous()
def f(x, w): return ops.LLMM1(w, x, 4)
print(dynamo.explain(f)(x, w))
torch.compile(f, fullgraph=True, backend="inductor")(x, w)
PY
```

候选构建和安装：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

- 候选构建日志：`/tmp/vllm_cscc_build_exp043_llmm1_fake_20260708T190102Z.log`
- 候选安装日志：`/tmp/vllm_cscc_install_exp043_llmm1_fake_20260708T190318Z.log`
- 候选服务日志：`/public/home/xdzs2026_c250/profiles/EXP-043-llmm1-fake-gfx936-20260708T190422Z/service.log`

候选服务和测试：

```bash
cd /public/home/xdzs2026_c250/testdata
setsid ./start_vllm.sh > /public/home/xdzs2026_c250/profiles/EXP-043-llmm1-fake-gfx936-20260708T190422Z/service.log 2>&1 &
curl http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.5-27B","messages":[{"role":"user","content":"ping"}],"temperature":0.0,"max_tokens":1}'
./run_throughput.sh all 1
```

回滚后重装：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
cd /tmp
python3 - <<'PY'
import inspect
import vllm._custom_ops as ops
from vllm.model_executor.layers import utils
print("contains_llmm1_fake", "_llmm1_fake" in inspect.getsource(ops))
print("contains_gfx936_guard", "use_gfx936_llmm1" in inspect.getsource(utils.rocm_unquantized_gemm_impl))
PY
```

- 回滚构建日志：`/tmp/vllm_cscc_build_reinstall_after_exp043_20260708T191442Z.log`
- 回滚安装日志：`/tmp/vllm_cscc_install_reinstall_after_exp043_20260708T191651Z.log`
- 回滚验证：`contains_llmm1_fake False`，`contains_gfx936_guard False`；服务停止后 VRAM 0%。

## Microbench 结果

无 fake impl 时：

- `torch._dynamo.explain(f_llmm1)`：`graph_count=0`，`graph_break_count=-1`。
- `torch.compile(f_llmm1, fullgraph=True)`：失败，错误为 `_rocm_C.LLMM1.default` 不支持 fake tensors。
- eager `LLMM1` 对 `(1,5120,14336)` BF16 约 `0.156 ms`，eager/compiled linear 约 `0.238-0.240 ms`。

临时 fake impl 后：

- `torch._dynamo.explain(f_llmm1)`：`graph_count=1`，`graph_break_count=0`，ops 为 `_rocm_C.LLMM1`。
- `torch.compile(f_llmm1, fullgraph=True)`：成功，compiled LLMM1 约 `0.158 ms`。
- 随机 BF16 大 GEMM 与 PyTorch linear 的逐元素差异存在，`max_abs_diff=2.0`、`mean_abs_diff=0.150`；该差异未进入精度长测，因为服务性能已回归。

## 性能结果

候选 `./run_throughput.sh all 1`：

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 11.43 | 1859.75 ms | 55.58 ms | 1/1 | 约 95%，停止后 0% | 相比 EXP-038 12.72 / 46.65 明显回归 |
| 8k-16k | 9.40 | 3762.98 ms | 56.82 ms | 1/1 | 约 95%，停止后 0% | 相比 EXP-038 10.25 / 47.99 明显回归 |
| 16k-32k | 2.73 | 6152.25 ms | 57.54 ms | 1/1 | 约 95%，停止后 0% | 相比 EXP-038 2.80 / 48.74 明显回归 |

服务启动事实：模型加载 51.2 GiB / 184.884876 s；源码变化触发重新 `torch.compile`，耗时 28.89 s；KV cache memory 6.77 GiB；GPU KV cache size 27,440 tokens。两次 curl 均 HTTP 200，耗时分别为 12.342911 s 和 0.133078 s。

## 精度结果

未运行。候选性能 smoke 已出现明确 TPOT/吞吐回归，不进入 accuracy。

## 结论

- 是否建议合并：否。
- 是否需要继续 profiling：不沿 LLMM1 service routing 继续；fake impl 只解决了 Dynamo 捕获问题，不能解决端到端 TPOT 回归。
- 已知风险：LLMM1 isolated kernel 快，但服务中替换目标 decode GEMM 仍使 TPOT P99 从约 47-49 ms 恶化到 55-58 ms。原因可能不是单纯 graph break，而是该 kernel 在服务 graph/capture/kernel mix 中破坏了更优的 rocBLAS/TunableOp 路径或增加了其它同步/launch 代价。
- 回滚方式：已删除 `_llmm1_fake`、`on_gfx936()` 和 `use_gfx936_llmm1` routing patch，重建并强制安装默认 wheel。

## 经验复盘

- 有效做法：先用离线 `torch.compile(fullgraph=True)` 验证 fake impl 是否能消除 LLMM1 graph break，再进入服务级小样本，避免只凭 isolated GEMM timing 判断。
- 无效做法：即使补齐 fake impl，LLMM1 gfx936 service routing 仍明显回归，不能保留。
- 踩坑：EXP-040 的回归不只是缺 fake impl；修复 Dynamo fake tensor 后仍无法转化为服务收益。
- 环境事实：默认 `on_gfx9()` 不覆盖 gfx936，默认服务不会进入上游 skinny GEMM 分支；Qwen3.5 当前服务日志显示 `enable_prefix_caching=False`，即使 `start_vllm.sh` 未显式传 `--no-enable-prefix-caching`。
- 测试成本：离线 graph-break probe 约 25 秒；候选 build/install；一次服务启动；`all 1` 三档吞吐；回滚 build/install。
- 下一步建议：不要再重试 LLMM1 service routing，包括 fake impl 路线。GEMM 方向应回到 rocBLAS/TunableOp 可控 solution、真正服务级 custom kernel，或新的 profile 证据。
- 固化判断：进实验记录并更新方向索引；该经验未达到更新长期流程文档或个人 skill 的门槛。
