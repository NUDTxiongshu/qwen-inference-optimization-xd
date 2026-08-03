# 实验：EXP-053 compile cache graph attribution

- 日期：2026-07-09
- 主协调线程：当前 Codex goal 线程
- worktree 实验线程：无
- 验证线程：当前线程只读分析
- 分支或提交：`28d67d4`
- 优化方向：CUDAGraph / TorchInductor graph shape attribution
- 风险等级：profiling-only
- 改动摘要：无源码改动；读取当前 vLLM Torch compile cache 中的 `computation_graph.py` 和 `vllm_compile_cache.py`，抽取模型层、权重 shape、submod 调用结构和 `rocm_unquantized_gemm` 文本出现次数，为后续 GEMM/Cijk attribution 提供低成本入口。
- 关键代码路径：`/root/.cache/vllm/torch_compile_cache/ec80c590b5/rank_0_0/backbone/`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。本实验只读 compile cache，不作为收益结论。
- 是否使用 custom kernel：否。
- 是否使用自定义环境变量：否。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 命令与日志

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-053-compile-cache-graph-attribution
```

分析命令：

```bash
python3 - <<'PY'
# Read /root/.cache/vllm/torch_compile_cache/ec80c590b5/rank_0_0/backbone/
# Extract weight parameter names/shapes, submod calls, and compile cache entries.
PY
```

主要输出：

```text
/public/home/xdzs2026_c250/profiles/EXP-053-compile-cache-graph-attribution/summary.log
```

## 结果

Cache 路径：

```text
/root/.cache/vllm/torch_compile_cache/ec80c590b5/rank_0_0/backbone
```

基础事实：

- `computation_graph.py` 存在，大小 1,525,601 bytes。
- `vllm_compile_cache.py` 存在，大小 2,446 bytes。
- `rocm_unquantized_gemm` 在 `computation_graph.py` 文本中出现 1,280 次。
- `vllm_compile_cache.py` 当前记录 `((1, 4096), subgraph_id, 'inductor_standalone')` entries，subgraph ids 为 `0,1,2,3,4,64`。

从 `forward` 签名抽取的模型层和权重 shape：

| 项目 | 数量 |
| --- | ---: |
| weight params | 512 |
| layers | 64 |
| linear-attention layers | 48 |
| full-attention layers | 16 |
| MLP layers | 64 |

GEMM 相关权重 shape：

| Count | Weight | Shape |
| ---: | --- | --- |
| 48 | `linear_attn_modules_in_proj_qkvz` | `[16384, 5120]` |
| 48 | `linear_attn_modules_in_proj_ba` | `[96, 5120]` |
| 48 | `linear_attn_modules_out_proj` | `[5120, 6144]` |
| 16 | `self_attn_modules_qkv_proj` | `[14336, 5120]` |
| 16 | `self_attn_modules_o_proj` | `[5120, 6144]` |
| 64 | `mlp_modules_gate_up_proj` | `[34816, 5120]` |
| 64 | `mlp_modules_down_proj` | `[5120, 17408]` |

Submod 调用结构：

- 有权重输入的 submod 调用数为 65。
- `submod_0` 只覆盖 layer 0 的 input layernorm 和 linear-attn in-proj。
- 中间 submods 通常跨相邻两层，例如上一层 norm/out/mlp 和下一层 input/in-proj。
- 最后 `submod_128` 覆盖 layer 63 的 self-attn out-proj、post-attn norm 和 MLP。

## 结论

- 是否建议改代码：否，本轮只读分析。
- 该 cache 提供比 hipprof kernel name 更清楚的模型级 shape 入口：当前 1-4096 compile range 中的主 GEMM shapes 与 EXP-030/EXP-031 已识别的 TunableOp/rocBLAS shapes 一致。
- `computation_graph.py` 能确认 layer/type/weight shape，但不能直接给出 CUDAGraph replay 中每个 submod 或 GEMM shape 的 runtime kernel frequency；仍需结合 hipprof `HIPOPS` timeline 或更细 tracing。
- 后续如果继续 GEMM/Cijk，应优先做 graph/submod-level frequency attribution 或 native custom kernel feasibility，而不是继续 TunableOp CSV row 扩展。

## 回滚方式

无源码改动。删除 `/public/home/xdzs2026_c250/profiles/EXP-053-compile-cache-graph-attribution/` 即可清理分析产物。

## 经验复盘

- 有效做法：直接读取 vLLM compile cache，低成本抽取模型层和 GEMM shape，避免重新跑长 profile。
- 无效做法：仅搜索 Triton kernel name；cache 中不包含 EXP-032 的 concrete generated kernel 名，主要保留 FX/Inductor graph 和 compiled artifact handle。
- 踩坑：`computation_graph.py` 很长且单行很大，必须脚本抽取，不适合手工 `sed` 阅读。
- 环境事实：当前 compile cache key `ec80c590b5` 对应 `compile_range_1_4096`，subgraph ids 只有 `0,1,2,3,4,64` entries。
- 测试成本：无服务启动、无 DCU workload；一次只读 cache 解析。
- 下一步建议：若要继续 attribution，解析 hipprof `HIPOPS` timeline 中 Cijk 邻近 submod/graph replay 边界，或对 compiled artifact/subgraph id 进行更细映射。
- 固化判断：进入单次实验记录并更新 `experiments/INDEX.md`；不更新长期指南；未达到更新 personal skill 的门槛。
