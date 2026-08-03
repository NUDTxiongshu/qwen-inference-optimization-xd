# 实验：EXP-000 workflow-doc-rehearsal

- 日期：2026-07-05
- 主协调线程：当前线程
- worktree 实验线程：无
- 验证线程：无
- 分支或提交：提交前工作区
- 优化方向：workflow-doc-rehearsal
- 风险等级：profiling-only
- 改动摘要：无代码改动；只读搜索 decode、KV cache、attention 候选路径，验证工作流记录格式。
- 关键代码路径：
  - `vllm/_aiter_ops.py`
  - `vllm/compilation/passes/fusion/rope_kvcache_fusion.py`
  - `vllm/config/compilation.py`
  - `tests/kernels/attention/test_rocm_attention_selector.py`
  - `tests/compile/passes/test_rope_kvcache_fusion.py`
- 合规判断：只读探索，不涉及模型权重、tokenizer、服务接口、评测脚本、锁定参数或 scheduler 语义。
- 是否使用 custom kernel：否
- 是否使用自定义环境变量：否
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否

## 命令与日志

- 构建命令：未运行
- 安装命令：未运行
- 服务启动命令：未运行
- 测试命令：未运行
- 只读搜索命令：
  - `find vllm -type f \( -name '*attention*' -o -name '*model_runner*' -o -name '*gpu*' \) | head -120`
  - `grep -RIn "PagedAttention\|decode\|KV Cache\|kv_cache\|model_runner" vllm | head -120`
  - `find tests -type f \( -name '*attention*' -o -name '*kv*' -o -name '*decode*' \) | head -80`
- 日志路径：无

## 结论

- 是否建议合并：不适用
- 是否需要继续 profiling：是；下一步可用 hipprof 小样本确认 decode 稳态中 KV cache、RoPE+KV cache fusion、ROCm attention selector 的实际占比。
- 已知风险：本实验没有运行服务或 benchmark，不能作为性能结论。
- 回滚方式：删除本实验记录即可。

## 经验复盘

- 有效做法：先做只读路径搜索和台账登记，能在不污染代码和测试环境的情况下验证工作流。
- 无效做法：无性能数据时不能把候选路径当作优化结论。
- 踩坑：大范围 `find`/`grep` 可能耗时，应尽量限制目录、关键词和输出行数。
- 环境事实：当前环境没有 `rg`，后续搜索继续使用 `find`、`grep`、`sed`、`awk`。
- 测试成本：未运行构建、服务或 benchmark。
- 下一步建议：启动 `profiling-only` 任务，用 hipprof 小样本确认真实 decode 稳态热点。
- 固化判断：本经验已支持 `workflow-orchestration.md` 的只读探索和不使用 `rg` 规则；暂不创建 skill，因为尚未完成真实优化闭环。
