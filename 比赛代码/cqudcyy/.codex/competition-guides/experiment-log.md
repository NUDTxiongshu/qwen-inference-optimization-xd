# 实验记录指南

本文只作为实验记录的使用说明和模板入口，不再直接承载单次实验正文。

单次实验记录统一存放在 [`experiments/`](experiments/) 目录，一个实验一个文件。文件名使用：

```text
EXP-<三位编号>-<短方向名>.md
```

例如：

- [`experiments/EXP-000-workflow-doc-rehearsal.md`](experiments/EXP-000-workflow-doc-rehearsal.md)
- [`experiments/EXP-001-pre-optimization-decode-profiling.md`](experiments/EXP-001-pre-optimization-decode-profiling.md)

不要写死官方 baseline 数值；baseline 必须来自官方评测或同环境实测记录。

## 使用规则

- 每个实验只记录一个主要优化假设。
- 每个实验结束后，在 `experiments/` 下新增或更新对应实验文件。
- profiling 结果只能作为诊断证据，不能单独作为收益结论。
- 构建、启动服务、吞吐测试和精度测试必须串行执行。
- 若改动涉及环境变量、第三方依赖、custom kernel、`serve_args.txt` 或 `build_vllm.sh`，必须记录原因和是否评测必需。
- 合并候选必须同时有 diff 摘要、测试结果和合规判断。
- 每个实验结束必须记录“经验复盘”，但未达升级门槛的单次观察只留在对应实验文件中。
- 废弃或误记的实验不要保留空壳文件；在相关提交或工作说明中解释删除原因即可。

## 实验索引维护

实验索引应通过 `experiments/` 目录中文件名和每个文件标题维护。需要快速查看时可运行：

```bash
find .codex/competition-guides/experiments -maxdepth 1 -type f -name 'EXP-*.md' | sort
```

如果某个阶段需要人工汇总，可以在阶段总结文档中引用对应实验文件，而不是把正文复制回本文。

## 记录模板

```markdown
# 实验：<实验 ID> <短方向名>

- 日期：
- 主协调线程：
- worktree 实验线程：
- 验证线程：
- 分支或提交：
- 优化方向：
- 风险等级：profiling-only / 低风险 / 高风险 / 阶段候选
- 改动摘要：
- 关键代码路径：
- 合规判断：
- 是否使用 custom kernel：
- 是否使用自定义环境变量：
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：

## 命令与日志

- 构建命令：
- 安装命令：
- 服务启动命令：
- 测试命令：
- 日志路径：

## 性能结果

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k |  |  |  |  |  |  |
| 8k-16k |  |  |  |  |  |  |
| 16k-32k |  |  |  |  |  |  |

## 精度结果

| 任务类别 | Baseline | 当前方案 | Delta | 精度系数 |
| --- | ---: | ---: | ---: | ---: |
| 问答 |  |  |  |  |
| 摘要 |  |  |  |  |
| 检索 |  |  |  |  |
| 聚合 |  |  |  |  |

## 结论

- 是否建议合并：
- 是否需要继续 profiling：
- 已知风险：
- 回滚方式：

## 经验复盘

- 有效做法：
- 无效做法：
- 踩坑：
- 环境事实：
- 测试成本：
- 下一步建议：
- 固化判断：进实验记录 / 更新流程文档 / 更新专项文档 / 暂不固化 / 达到 skill 更新门槛
```
