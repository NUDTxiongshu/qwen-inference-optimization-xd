# 实验：EXP-039 gdn-conv1d-blockn-probe

- 日期：2026-07-09
- 主协调线程：当前 goal 主线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`main` / `28d67d4` + 当前工作区保留候选
- 优化方向：GDN causal conv1d feature tile (`BLOCK_N`) 参数探测
- 风险等级：低风险参数探测，服务级 smoke
- 改动摘要：临时给 `causal_conv1d_fn()` 和 `causal_conv1d_update()` 的 Triton launch 增加 `VLLM_GDN_CONV1D_BLOCK_N` 环境变量开关，默认保持 256；服务验证后已回滚源码并重装默认 wheel。
- 关键代码路径：`vllm/model_executor/layers/mamba/ops/causal_conv1d.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。只改变同一 conv1d kernel 的 launch tile 参数。
- 是否使用 custom kernel：否，使用现有 Triton kernel。
- 是否使用自定义环境变量：候选服务使用 `VLLM_GDN_CONV1D_BLOCK_N=1024`；验证后已回滚代码，当前 installed wheel 不再包含该开关。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否

## 命令与日志

候选构建：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

- 候选构建日志：`/tmp/vllm_cscc_build_exp039_20260708_170946.log`
- 候选安装日志：`/tmp/vllm_cscc_install_exp039_20260708_172355.log`

候选服务：

```bash
cd /public/home/xdzs2026_c250/testdata
VLLM_GDN_CONV1D_BLOCK_N=1024 ./start_vllm.sh
```

测试：

```bash
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.5-27B","messages":[{"role":"user","content":"ping"}],"temperature":0.0,"max_tokens":1}'
./run_throughput.sh all 1
./run_accuracy.sh hotpotqa 1
```

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-039-gdn-conv1d-blockn/run-20260708-172444
```

回滚后重装：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
cd /tmp
python3 - <<'PY'
import importlib.util
import vllm
from vllm.model_executor.layers.mamba.ops import causal_conv1d
print(vllm.__file__)
print(hasattr(causal_conv1d, "GDN_CONV1D_BLOCK_N"))
for mod in ["vllm._C", "vllm._rocm_C"]:
    print(mod, importlib.util.find_spec(mod).origin)
PY
```

- 回滚构建日志：`/tmp/vllm_cscc_build_reinstall_after_exp039_20260708_174833.log`
- 回滚安装日志：`/tmp/vllm_cscc_install_reinstall_after_exp039_20260708_175105.log`
- 回滚验证：installed `vllm` 来自 `/usr/local/lib/python3.10/dist-packages/vllm/__init__.py`；`has_GDN_CONV1D_BLOCK_N False`；`vllm._C` 和 `vllm._rocm_C` 均存在。

## Microbench 结果

构造 Qwen3.5 text config 对应的 conv 维度：

- `dim=10240`
- `width=4`
- decode update：单 token、单 sequence
- prefill fn：`T=4096`、服务一致的 transposed conv state stride

| `BLOCK_N` | Decode update ms | Prefill 4096 fn ms | 备注 |
| ---: | ---: | ---: | --- |
| 128 | 0.1445 | 1.2134 | prefill 明显慢 |
| 256 | 0.1485 | 0.9620 | 当前默认 |
| 512 | 0.1462 | 0.9278 | prefill 小幅快 |
| 1024 | 0.1472 | 0.8933 | prefill microbench 最快，decode 持平 |

结论：`BLOCK_N=1024` 对 isolated 4096-token prefill conv 约有 7% microbench 收益，但 decode update 无明确收益。

## 性能结果

`VLLM_GDN_CONV1D_BLOCK_N=1024 ./run_throughput.sh all 1`：

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 12.69 | 1850.65 ms | 46.90 ms | 1/1 | 约 96% | 与 EXP-038 12.72 / 1854.82 / 46.65 基本持平，吞吐略低 |
| 8k-16k | 10.25 | 3746.54 ms | 48.07 ms | 1/1 | 约 96% | 与 EXP-038 10.25 / 3755.20 / 47.99 基本持平 |
| 16k-32k | 2.80 | 6139.00 ms | 48.94 ms | 1/1 | 约 96% | 与 EXP-038 2.80 / 6146.38 / 48.74 基本持平 |

结果文件：

- `throughput-4-8K-result.json`
- `throughput-8-16K-result.json`
- `throughput-16-32K-result.json`

## 精度结果

| 任务类别 | Baseline | 当前方案 | Delta | 精度系数 |
| --- | ---: | ---: | ---: | ---: |
| 问答 / hotpotqa 1 | 未写死 | 100.00 | 未计算 | smoke 通过 |
| 摘要 | 未测 | 未测 | 未测 | 未测 |
| 检索 | 未测 | 未测 | 未测 | 未测 |
| 聚合 | 未测 | 未测 | 未测 | 未测 |

输出目录：

```text
/public/home/xdzs2026_c250/testdata/output/local_accuracy_qwen35/20260709_013241
```

## 结论

- 是否建议合并：否。
- 是否需要继续 profiling：若后续 profile 明确显示 `_causal_conv1d_fwd_kernel` 成为主导热点，可重开不同实现路径；当前不建议继续调 `BLOCK_N`。
- 已知风险：isolated kernel microbench 收益没有转化为服务级吞吐或 TPOT 收益；保留 env 开关会增加运行配置复杂度。
- 回滚方式：已删除 `VLLM_GDN_CONV1D_BLOCK_N` 代码开关，`causal_conv1d.py` 无本实验 diff，并重建/强制安装默认 wheel。

## 经验复盘

- 有效做法：先用真实 Qwen3.5 conv 维度和服务一致 stride 做 microbench，可以快速排除不值得长测的 launch 参数。
- 无效做法：把 `BLOCK_N=1024` 的 isolated prefill conv 约 7% 收益直接外推到服务级收益；该 kernel 在端到端占比不足或被其他热点掩盖。
- 踩坑：初始 prefill microbench 使用了错误的 conv state stride，触发 `stride_istate_dim == 1` 断言；需要按服务中的 `kv_cache[0].transpose(-1, -2)` 布局构造。
- 环境事实：容器重启后 `/tmp` 下无法 import installed `vllm`，需要重新 `pip install --force-reinstall` 当前 wheel；回滚后需从 `/tmp` 验证 installed package，而不是源码树。
- 测试成本：一次候选 build/install，一次服务启动，`all 1`，`hotpotqa 1`，一次回滚 build/install。
- 下一步建议：不要重复 GDN causal conv1d `BLOCK_N` 参数探测；继续转向新的 top hotspot 证据或更强 GEMM/custom kernel 路线。
- 固化判断：进实验记录和索引；stride 构造经验保留在本实验，不更新长期指南；未达到 skill 更新门槛。
