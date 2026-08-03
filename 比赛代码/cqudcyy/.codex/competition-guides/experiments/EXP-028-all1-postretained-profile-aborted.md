# 实验：EXP-028 all1-postretained-profile-aborted

- 日期：2026-07-08
- 分支或提交：`28d67d4` 后的实验层
- 风险等级：profiling-only
- 改动摘要：无源码改动；计划在当前 retained candidate 上采集 `./run_throughput.sh all 1` 的 hipprof trace，以获得三档输入下更代表性的 hotspot 排序。由于重复出现非本轮控制的 `pts/2` 服务启动以及 hipprof DB 残留/进程链异常，本轮中止，未运行 workload。
- 关键代码路径：无。
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。
- 是否使用 custom kernel：否。
- 是否使用自定义环境变量：沿用 `start_vllm.sh` 当前 TunableOp CSV 服务环境；未额外改变 runtime 配置。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-018 只 profile 了 `16-32K 1`，显示热点排序为 GEMM/Cijk、prefill attention、FLA/chunk/conv。由于 leaderboard 目标覆盖三档输入，本轮计划采 `all 1` trace，确认三档混合时 hotspot 是否仍然相同，再决定下一轮优化入口。

## 执行记录

日志目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-028-all1-postretained-profile/
```

计划启动命令：

```bash
cd /public/home/xdzs2026_c250/testdata
hipprof --hip-trace --trace-off --follow-fork --session exp028_all1_<ts> \
  -o /public/home/xdzs2026_c250/profiles/EXP-028-all1-postretained-profile/run-<ts>/all1_trace \
  ./start_vllm.sh
```

实际情况：

- 第一次启动前检查发现 `pts/2` 上已有 `./start_vllm.sh` / `vllm serve` / `EngineCore`，随后仍产生了一个 hipprof 包装服务，形成潜在双服务冲突。
- 清理冲突服务后重启，第一次 hipprof 因同一输出前缀残留 `all1_trace.db` 失败：

```text
File .../all1_trace.db already exists,please delete it first.
HIP_PROF:Child exited with code 3
```

- 换新 run 目录后，hipprof 包装服务启动并加载模型；期间再次出现 `pts/2` 上的独立 `start_vllm.sh` / `vllm serve`，已停止该非 hipprof 服务。
- 后续等待检查命令收到 `SIGTERM`。恢复检查时，hipprof 父进程和 EngineCore 均已退出，只剩孤儿 APIServer 进程，`hy-smi` 显示 VRAM 0%，端口未监听。
- 已停止/强制清理孤儿 APIServer；最终 `ps` 无 vLLM/EngineCore/hipprof/benchmark 残留，`hy-smi` VRAM 0%。
- 后续状态检查再次发现同一个 `pts/2` shell 重新启动 `./start_vllm.sh`。该 shell 对 `SIGTERM` 无响应，已使用 `SIGKILL` 清理 `pts/2` shell 及其 `start_vllm.sh` / `vllm serve` 子进程；清理后 `hy-smi` VRAM 0%，无 vLLM/EngineCore/hipprof 残留。

## 结果

- 未执行 curl。
- 未执行 `./run_throughput.sh all 1`。
- 未打开 trace window。
- 未生成有效 `hipkernel.csv` / `hiptrace.csv`。
- 不产生性能或 hotspot 结论。

## 结论

- 是否建议保留或合并：不适用。
- 是否需要重跑：可以重跑，但应先确保没有其他终端会启动 `./start_vllm.sh`，并使用全新的 hipprof output prefix。若只需要下一步优化准入，优先考虑更便宜的离线 probe；服务级 profile 应在资源可控窗口执行。
- 下一步：暂不重复 EXP-028；继续以已有 EXP-018 hotspot 和离线 probes 排除低价值方向。

## 回滚方式

无源码改动。清理 `/public/home/xdzs2026_c250/profiles/EXP-028-all1-postretained-profile/` 即可删除本次失败 profile 产物。

## 经验复盘

- 有效做法：发现重复服务后先停止，避免双服务污染 benchmark/profile；发现 hipprof output DB 残留后改用新 run 目录。
- 无效做法：在另一个终端可能同时启动服务时继续尝试 service profile，成本高且容易得到不可用 trace。
- 踩坑：`hipprof` 不覆盖已存在的 `.db`；服务加载过程中如果 hipprof/EngineCore 进程链异常退出，残留 APIServer 可能不占显存但仍需清理。
- 环境事实：`pts/2` 上存在独立 shell，且会重复启动 `./start_vllm.sh`；本轮已强制清理该 shell。后续长服务验证前仍需确认所有终端都没有正在启动服务。
- 测试成本：两次短启动尝试和一次接近完成的模型加载；没有 benchmark。
- 固化判断：本次经验保留在 EXP-028；重复出现后可考虑更新 workflow/runbook，但当前先不更新长期 guide 或个人 skill。
