# 实验：EXP-001 pre-optimization-decode-profiling

- 日期：2026-07-05
- 主协调线程：当前线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`main` / `99d6583`
- 优化方向：pre-optimization-decode-profiling
- 风险等级：profiling-only
- 改动摘要：无源码改动；完成任务准入、候选路径映射、hipprof 环境修复验证、wheel 安装修复、多次服务 profile 启动尝试、普通 ready 服务后的 attach/session 可行性检查，以及 hipprof trace 导出故障定位。`4-8K 1` decode workload 曾跑通但未导出有效稳态 trace；后续确认根因是 vLLM 服务关闭 / hipprof finalize 顺序错误，而不是 hipprof session、fork/spawn 或 CUDA graph replay 一般不可用。
- 关键代码路径：
  - `vllm/v1/attention/selector.py`
  - `vllm/platforms/rocm.py`
  - `vllm/v1/attention/backends/rocm_attn.py`
  - `vllm/v1/attention/backends/rocm_aiter_fa.py`
  - `vllm/v1/attention/backends/rocm_aiter_unified_attn.py`
  - `vllm/compilation/passes/fusion/rope_kvcache_fusion.py`
  - `vllm/_aiter_ops.py`
  - `vllm/v1/worker/gpu_model_runner.py`
- 合规判断：本阶段不修改模型权重、tokenizer、chat template、OpenAI API、评测脚本、锁定参数、batch scheduler 语义或 benchmark 统计口径；不使用 speculative decoding、剪枝、样本过滤、预缓存或持久化量化。
- 是否使用 custom kernel：否
- 是否使用自定义环境变量：否；`/public/home/xdzs2026_c250/bootstrap-agent.sh` 已在容器启动时恢复 `hipprof` 所需的 `libLLVM-17git.so` 软链接。如软链接缺失，可临时追加 `LD_LIBRARY_PATH=/opt/dtk-26.04-DCC2602-0317/dcc/lib:$LD_LIBRARY_PATH` 作为 fallback。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否

## 任务准入

- 优化假设：Qwen3.5-27B 单请求长上下文 decode 稳态的 TPOT/吞吐瓶颈可能来自 KV Cache/PagedAttention 访存、RoPE+KV Cache fusion、ROCm attention selector/AITER attention path，或 Python decode 热路径与 kernel launch overhead。
- 风险等级：profiling-only；不得直接进入 kernel、KV cache、低精度或 scheduler-adjacent 实现。
- 候选路径：
  - KV Cache / PagedAttention 访存：看 decode attention kernel 占比、VMEM/L2 miss、block table/cache update 相关 kernel。
  - RoPE + KV Cache fusion：看 `fused_qk_rope_reshape_and_cache` 或对应 RoPE/cache update kernel 是否占比高，以及是否已替代分离 RoPE 与 cache update。
  - ROCm attention selector / AITER attention path：看服务日志选择的 backend、AITER kernel 名称和 `rocm_aiter_ops.pa_fwd_asm` / flash attention / unified attention 占比。
  - Python decode 热路径或 launch overhead：看 `hipLaunchKernel` 次数、短 kernel 数量、compute stream 空洞、memcpy/sync 串行化。
- 预期影响指标：本轮只定位瓶颈，不声明收益；后续优化才关注 Output Tokens/s、TTFT P99、TPOT P99、完成率、峰值显存和精度。
- 禁止项检查结论：profile 小样本不得改评测参数以规避真实推理，不改 `max_tokens`、`temperature=0`、`max-model-len`、`max-num-seqs`、`max-num-batched-tokens`、served model name 或 API 路径。
- 是否需要 hipprof 证据：需要。没有 trace/PMC 证据前，不启动高风险 kernel、PagedAttention、KV cache fusion、AITER path 或 Python 热路径改动。

## 命令与日志

- 构建命令：未运行；无源码改动，不需要构建。
- 安装命令：
  - `pip install dist/vllm-*.whl --no-deps` 返回成功但因同版本元数据安装而跳过，`vllm` CLI 仍缺失。
  - `python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps` 成功；之后 `/usr/local/bin/vllm` 可用，`import vllm._C` 成功。
- 工具预检查：
  - `command -v hipprof`
  - `hipprof -h`
  - `find /opt/dtk /opt -name 'libLLVM-17git.so' -print 2>/dev/null | head -20`
  - `ls -l /opt/dtk/llvm/lib/libLLVM-17git.so`
- 只读搜索命令：
  - `find vllm -type f \( -name '*attention*' -o -name '*kv*' -o -name '*cache*' -o -name '*model_runner*' -o -name '*selector*' \) | sort | head -200`
  - `grep -RIn "PagedAttention\|paged_attention\|KV Cache\|kv_cache\|block_table\|slot_mapping" vllm | head -160`
  - `grep -RIn --include='*.py' "class ROCm\|get_attn_backend_cls\|ROCM.*ATTENTION\|VLLM_ATTENTION_BACKEND\|rocm_aiter" vllm/platforms vllm/v1/attention vllm/envs.py | head -180`
- 日志目录：`/public/home/xdzs2026_c250/profiles/EXP-001`
- 服务启动命令（原计划，attempt1 使用后失败）：

```bash
mkdir -p /public/home/xdzs2026_c250/profiles/EXP-001
cd /public/home/xdzs2026_c250/testdata
chmod +x *.sh
hipprof --hip-trace --follow-fork --flush-interval 1000 \
  -o /public/home/xdzs2026_c250/profiles/EXP-001/trace_decode_4-8K_16-32K \
  ./start_vllm.sh \
  2>&1 | tee /public/home/xdzs2026_c250/profiles/EXP-001/service_hiptrace.log
```

- 连通性检查命令（服务加载完成后执行）：

```bash
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.5-27B","messages":[{"role":"user","content":"ping"}],"temperature":0.0,"max_tokens":1}'
```

- 测试命令（计划，串行执行，不并发 benchmark）：

```bash
cd /public/home/xdzs2026_c250/testdata
./run_throughput.sh 4-8K 1 \
  2>&1 | tee /public/home/xdzs2026_c250/profiles/EXP-001/throughput_4-8K_1.log
./run_throughput.sh 16-32K 1 \
  2>&1 | tee /public/home/xdzs2026_c250/profiles/EXP-001/throughput_16-32K_1.log
```

- 停止服务方式：trace workload 后先执行 `hipprof --session-client <name> --stop` 和 `--flush`，随后通过目标 vLLM APIServer/服务进程的优雅退出路径停止服务，等待 hipprof 父进程自然打印 `HIP_PROF:finish` 并导出 CSV/PFTrace；不要在停止服务前先发 `--exit`，也不要直接 `Ctrl-C` hipprof 终端或杀 hipprof 进程。
- PMC 后续命令：仅在 trace 的 `kernel.csv` 确认热点 kernel 后，另起一次短样本 `hipprof --pmc --kernel-name '<hot_kernel_name>' ...`；不盲跑整段 PMC。
- 本次实际执行：
  - `hipprof --hip-trace ... ./start_vllm.sh` attempt1 失败：`vllm: command not found`。
  - 创建并后续删除过 `/public/home/xdzs2026_c250/profiles/EXP-001/bin/vllm` 临时 wrapper；该方案因源码导入缺少 `vllm._C` 不可用，已回退。
  - attempt3 进入 EngineCore 后失败，根因是源码路径导入未注册 compiled op：`torch.ops._C.silu_and_mul` 缺失。
  - attempt4 在 wheel 正式安装后可进入模型加载，但从服务启动开始 trace 导致第 1/11 个 shard 耗时约 322 秒，已中断。
  - attempt5 使用 `hipprof --hip-trace --trace-off --session exp001 ...`，加载速度明显好于 attempt4，但仍在第 2/11 个 shard 后长时间 I/O 等待；约 10 分钟仍未监听 `8001`，为避免长时间占用单卡已中断。
  - 前一轮因服务未 ready，未执行 curl、`run_throughput.sh` 或 accuracy。
- 本轮继续执行（不从模型加载阶段用 hipprof 包住服务）：
  - 环境检查：`hy-smi` 显示 DCU 空闲；`command -v vllm` 返回 `/usr/local/bin/vllm`；在 `/public/home/xdzs2026_c250/testdata` 下 `python3 -c 'import vllm._C; print("ok")'` 成功。
  - 注意事项：在源码仓库根目录直接执行 `python3 -c 'import vllm._C; print("ok")'` 会优先导入源码树并失败，不能用来判断 installed wheel 状态。
  - 普通服务启动命令：`cd /public/home/xdzs2026_c250/testdata && ./start_vllm.sh 2>&1 | tee /public/home/xdzs2026_c250/profiles/EXP-001/ready-window-20260705/service_plain_start.log`
  - 启动开始：`2026-07-05T19:53:13+08:00`；`Application startup complete`：`2026-07-05T19:58:34+08:00`；从首条服务日志到 ready 约 321 秒。
  - 日志确认：`load_format=runai_streamer`；decoder attention backend 仍为 `TRITON_ATTN`，不是 AITER attention。
  - 模型加载：51.2 GiB，198.202911 秒。
  - `torch.compile`：11.99 秒，命中 `/root/.cache/vllm/torch_compile_cache` 缓存。
  - 初始 profiling/warmup：26.22 秒；graph capturing：10 秒；engine init：58.19 秒。
  - KV cache 日志：available KV cache memory 6.77 GiB；GPU KV cache size 27,440 tokens；262,144 token max context 下 maximum concurrency 0.42x。
  - curl 验证 1：`max_tokens=1`，HTTP 200，`TIME_TOTAL=18.092837` 秒，response 保存到 `/public/home/xdzs2026_c250/profiles/EXP-001/ready-window-20260705/curl_warmup_1.response.json`。
  - curl 验证 2：相同请求，HTTP 200，`TIME_TOTAL=0.130811` 秒，response 保存到 `/public/home/xdzs2026_c250/profiles/EXP-001/ready-window-20260705/curl_warmup_2.response.json`。
  - 工具能力检查：`hipprof -h` 只显示通过 `--session <name>` 启动被 profile 进程，再用 `--session-client <name> --start/--stop/--flush/--exit` 控制；没有 attach 到任意已 ready PID 的参数。
  - `timeout 10 hipprof --session-client exp001 --show-nodes` 在普通 ready 服务场景返回 `/tmp/hipprof_session_0_exp001` 不存在，说明 session client 无法控制未由 hipprof session 启动的服务。
  - `hipprof_ctrl -h` 和 `hipprof_ctrl --help` 无输出；未发现可 attach 普通服务的用户接口。
  - `rocprof -h`、`rocprofv2 --help` 显示 `--trace-period`/`-tp` 可以延迟采集，但仍要求以 profiler 启动目标命令；这会重新落入从模型加载阶段包住服务的高扰动路径。
  - 因无低扰动 attach/ready-window 采集方式，本轮未运行 `hipprof` 长 trace、未运行 PMC、未运行 `run_throughput.sh` 或 accuracy。
  - 服务停止：普通服务通过 `Ctrl-C` 停止；停止后 `ps` 未见 vLLM/EngineCore/hipprof 残留，`hy-smi` 显示 VRAM 0%。
- `hipprof --trace-off --session` 包启动耗时测试（按用户要求，只测启动到 ready，不开启 trace，不跑 benchmark）：
  - 命令：`cd /public/home/xdzs2026_c250/testdata && hipprof --hip-trace --trace-off --session exp001_traceoff_start -o /public/home/xdzs2026_c250/profiles/EXP-001/hipprof-traceoff-start-20260705/hipprof_traceoff_start ./start_vllm.sh 2>&1 | tee /public/home/xdzs2026_c250/profiles/EXP-001/hipprof-traceoff-start-20260705/service_hipprof_traceoff_start.log`
  - 首条 vLLM 日志：`2026-07-05T20:18:31+08:00`；`Application startup complete`：`2026-07-05T20:25:04+08:00`；从首条服务日志到 ready 约 393 秒。
  - 日志确认：`load_format=runai_streamer`；decoder attention backend 仍为 `TRITON_ATTN`。
  - 模型加载：51.2 GiB，257.159702 秒。
  - `torch.compile`：18.59 秒，命中 `/root/.cache/vllm/torch_compile_cache` 缓存。
  - 初始 profiling/warmup：33.42 秒；graph capturing：8 秒；engine init：69.80 秒。
  - 对比同日普通启动 ready-window：普通启动从首条服务日志到 ready 约 321 秒，模型加载 198.202911 秒，`torch.compile` 11.99 秒，engine init 58.19 秒。因此 trace-off hipprof 包启动总 ready 时间约慢 72 秒，模型加载约慢 59 秒。
  - 未发送 `hipprof --session-client --start`，因此没有开启 trace、没有采 decode 稳态；输出仅有 `service_hipprof_traceoff_start.log`、约 12 KiB 的 `hipprof_traceoff_start.db` 和 `.db-journal`。
  - 服务停止：通过 `Ctrl-C` 停止 hipprof 管理下服务；停止后 `ps` 未见 vLLM/EngineCore/hipprof 残留，`hy-smi` 显示 VRAM 0%。
- 普通启动验证（用户修改 `start_vllm.sh` 后）：
  - 启动命令：`cd /public/home/xdzs2026_c250/testdata && ./start_vllm.sh`
  - 新启动参数：`--load-format runai_streamer`
  - 启动开始：`2026-07-05T19:18:08+08:00`
  - 日志目录：`/public/home/xdzs2026_c250/profiles/EXP-001/startup-validation`
  - 日志确认 `load_format=runai_streamer`，并使用 `Runai Model Streamer` 加载。
  - 模型加载：51.2 GiB，147.458784 秒。
  - `torch.compile`：118.67 秒。
  - 初始 profiling/warmup：169.20 秒。
  - engine init：323.85 秒。
  - API startup complete：`2026-07-05T19:27:31+08:00`，从启动命令到服务 ready 约 563 秒。
  - curl 验证 1：`/v1/chat/completions` 返回 200，`max_tokens=1`，耗时 111 秒，触发首请求额外编译/路径 warmup。
  - curl 验证 2：同请求返回 200，耗时 1 秒。
  - 服务峰值观测显存：约 94% VRAM。

## 本轮 hipprof decode 稳态短窗口采集

- 执行日期：`2026-07-05`
- 执行约束：未改代码；未使用 `rg`；未启动实现 worktree；未修改模型、tokenizer、chat template、API、benchmark 参数或 scheduler 语义；benchmark 串行执行，只跑 `./run_throughput.sh 4-8K 1`；未运行 `16-32K 1`，因为 `4-8K 1` 的 hipprof 输出未产生有效 trace。
- Git 状态：尝试读取 `git status` / branch / commit 时被 dubious ownership 保护拒绝；本轮不修改 Git 配置，沿用本文件既有记录 `main` / `99d6583`，并记录该查询限制。
- 预检：`ps` 未见 vLLM、hipprof、benchmark 残留进程；`hy-smi` 显示 DCU 空闲、VRAM 0%；`127.0.0.1:8001` 未监听；`command -v hipprof` 返回 `/opt/dtk/bin/hipprof`；`command -v vllm` 返回 `/usr/local/bin/vllm`。一次 `cd /public/home/xdzs2026_c250/testdata && python3 -c 'import vllm._C; print("vllm._C ok")'` 因触发 torch/triton DCU lazy init 迟迟未返回，被手动中断，不作为安装失败证据。

### attempt6：按要求使用 trace-off session 包启动

- 日志目录：`/public/home/xdzs2026_c250/profiles/EXP-001/hipprof-decode-steady-20260705-2035`
- 服务启动命令：

```bash
cd /public/home/xdzs2026_c250/testdata
chmod +x *.sh
hipprof --hip-trace --trace-off --session exp001_decode_20260705_2035 \
  -o /public/home/xdzs2026_c250/profiles/EXP-001/hipprof-decode-steady-20260705-2035/hipprof_decode_4-8K \
  ./start_vllm.sh \
  2>&1 | tee -a /public/home/xdzs2026_c250/profiles/EXP-001/hipprof-decode-steady-20260705-2035/service_hipprof_decode.log
```

- 启动节奏：按文档低频查看日志，约 2 分钟一次；启动阶段未开启 trace。
- 启动时间：`SERVICE_START` 为 `2026-07-05T20:35:43+08:00`；首条 vLLM 日志为 `2026-07-05 20:36:09`；`Application startup complete` 为 `2026-07-05 20:42:39`；从首条 vLLM 日志到 ready 约 390 秒，从 `SERVICE_START` 到 ready 约 416 秒。
- 启动日志事实：decoder attention backend 为 `TRITON_ATTN`，不是 AITER attention path；模型加载 51.2 GiB、259.165055 秒；`torch.compile` 11.97 秒；初始 profiling/warmup 34.00 秒；available KV cache memory 6.77 GiB；GPU KV cache size 27,440 tokens；graph capture 8 秒、0.33 GiB。
- curl：第一次 `max_tokens=1` curl HTTP 200，`TIME_TOTAL=12.753432` 秒；第二次相同 curl HTTP 200，`TIME_TOTAL=0.137306` 秒。
- trace 控制和 workload：

```bash
hipprof --session-client exp001_decode_20260705_2035 --start
./run_throughput.sh 4-8K 1
hipprof --session-client exp001_decode_20260705_2035 --stop
hipprof --session-client exp001_decode_20260705_2035 --flush
```

  - trace start：`2026-07-05T20:43:37+08:00`，RC 0。
  - workload：`2026-07-05T20:43:37+08:00` 到 `2026-07-05T20:45:16+08:00`，RC 0。
  - trace stop/flush：`2026-07-05T20:45:16+08:00`，RC 0。
  - 服务停止后 `ps` 无 vLLM/EngineCore/hipprof 残留，`hy-smi` 显示 VRAM 0%。
- `4-8K 1` 结果：completed 1，failed 0；total input tokens 7574；total generated tokens 88；Output token throughput 7.69 tok/s；TTFT P99 4349.93 ms；TPOT P99 70.10 ms。
- hipprof 输出：初始 `hipprof_decode_4-8K.db` 约 31 MiB，`.db-journal` 约 12 KiB；`hipprof --db hipprof_decode_4-8K.db --group-stream ...` 输出 `has not valid trace data`；SQLite 表只有 `CONFIG`、`STR_TABLE`；未产生 `kernel.csv`、`hiptrace.csv`、timeline JSON/PFTrace/HTML。
- 判断：session start/stop/flush 成功，但没有可分析 decode trace。推测原因是 vLLM GPU 工作在 fork 出的 EngineCore 子进程中，而本次启动未加 `--follow-fork`；因此追加 attempt7。

### attempt7：trace-off session 加 follow-fork

- 日志目录：`/public/home/xdzs2026_c250/profiles/EXP-001/hipprof-decode-steady-followfork-20260705-2047`
- 服务启动命令：

```bash
cd /public/home/xdzs2026_c250/testdata
chmod +x *.sh
hipprof --hip-trace --trace-off --follow-fork --session exp001_decode_ff_20260705_2047 \
  -o /public/home/xdzs2026_c250/profiles/EXP-001/hipprof-decode-steady-followfork-20260705-2047/hipprof_decode_4-8K_followfork \
  ./start_vllm.sh \
  2>&1 | tee -a /public/home/xdzs2026_c250/profiles/EXP-001/hipprof-decode-steady-followfork-20260705-2047/service_hipprof_decode_followfork.log
```

- 启动节奏：按文档低频查看日志，约 2 分钟一次；启动阶段未开启 trace。
- 启动时间：`SERVICE_START` 为 `2026-07-05T20:48:01+08:00`；首条 vLLM 日志为 `2026-07-05 20:48:26`；`Application startup complete` 为 `2026-07-05 20:54:49`；从首条 vLLM 日志到 ready 约 383 秒，从 `SERVICE_START` 到 ready 约 408 秒。
- 启动日志事实：decoder attention backend 为 `TRITON_ATTN`，不是 AITER attention path；模型加载 51.2 GiB、260.352371 秒；`torch.compile` 11.69 秒；初始 profiling/warmup 26.34 秒；available KV cache memory 6.77 GiB；GPU KV cache size 27,440 tokens；graph capture 8 秒、0.33 GiB。
- curl：第一次 `max_tokens=1` curl HTTP 200，`TIME_TOTAL=16.112584` 秒；第二次相同 curl HTTP 200，`TIME_TOTAL=0.146303` 秒。
- trace 控制和 workload：

```bash
hipprof --session-client exp001_decode_ff_20260705_2047 --start
./run_throughput.sh 4-8K 1
hipprof --session-client exp001_decode_ff_20260705_2047 --stop
hipprof --session-client exp001_decode_ff_20260705_2047 --flush
```

  - trace start：`2026-07-05T20:57:04+08:00`，RC 0。
  - workload：`2026-07-05T20:57:04+08:00` 到 `2026-07-05T20:58:13+08:00`，RC 0。
  - trace stop/flush：`2026-07-05T20:58:13+08:00`，RC 0。
  - 用户中断后先确认 workload 已完成且 trace 已 stop/flush，再停止服务。停止后 `ps` 无 vLLM/EngineCore/hipprof 残留，`hy-smi` 显示 VRAM 0%。
- `4-8K 1` 结果：completed 1，failed 0；total input tokens 7574；total generated tokens 88；Output token throughput 7.68 tok/s；TTFT P99 4354.08 ms；TPOT P99 70.22 ms；E2EL P99 10462.84 ms。服务日志观测 workload 期间 prompt throughput 约 758.5 tok/s，generation throughput 约 6.9-8.8 tok/s，GPU KV cache usage 峰值日志约 9.3%。
- hipprof 输出：初始 `hipprof_decode_4-8K_followfork.db` 约 31 MiB，`.db-journal` 约 12 KiB；离线导出 `hipprof --db hipprof_decode_4-8K_followfork.db --group-stream -o export_followfork/hipprof_decode_4-8K_followfork_export` 输出 `has not valid trace data`；SQLite 表只有 `CONFIG`、`STR_TABLE`；未产生 `kernel.csv`、`hiptrace.csv`、timeline JSON/PFTrace/HTML。
- decode 稳态热点分析：`kernel.csv` 不存在，无法提取 kernel 级 TotalDurationNs、AverageNs、Percentage；`hiptrace.csv` 不存在，无法统计 `hipLaunchKernel`、memcpy、sync 或 HIP API 时间；`.db` 无有效 trace event 表，无法观察 stream 空洞或 per-token kernel 模式。可报告的唯一执行路径事实是服务选择 `TRITON_ATTN`，因此不能把瓶颈归到 ROCm AITER attention path。
- 瓶颈判断：KV Cache / PagedAttention 访存无 trace/PMC 证据，暂不能判定；RoPE + KV Cache fusion 无 kernel 名称或时间占比证据，暂不能判定；ROCm attention selector / AITER attention path 不是本轮实际路径；Python decode 热路径或 kernel launch overhead 无 HIP API/timeline 证据，暂不能判定。
- 是否建议 PMC：不建议。两次短窗口均没有有效 `kernel.csv` 或热点 kernel 名称；盲跑 PMC 不符合本实验规则。
- 后续定位：后续 toolcheck 证明 hipprof session、fork/spawn 和 CUDA graph replay 基础能力可用；vLLM 无有效 trace 的关键问题转向服务关闭 / hipprof finalize 顺序。正确 close-order 已在下文确认，下一步应直接按修正顺序重跑 `4-8K 1` 稳态窗口，仍不得修改服务接口、benchmark 参数或 scheduler 语义。

## 性能结果

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 7.69 | 4351.51 ms | 69.97 ms | 1/1 | 96% service ready / workload 日志峰值 KV cache usage 9.8% | close-order 重跑成功导出 `hipkernel.csv` / `hiptrace.csv` / `pftrace` |
| 8k-16k |  |  |  |  |  | 本轮不优先采集 |
| 16k-32K |  |  |  |  |  | 未运行；因 4k-8k hipprof 输出无有效 trace，未继续扩大采集 |

## 精度结果

| 任务类别 | Baseline | 当前方案 | Delta | 精度系数 |
| --- | ---: | ---: | ---: | ---: |
| 问答 |  |  |  |  |
| 摘要 |  |  |  |  |
| 检索 |  |  |  |  |
| 聚合 |  |  |  |  |

## 结论

- 是否建议合并：不适用；无源码改动。
- 是否需要继续 profiling：是，但已有可用 decode trace 入口。`hipprof --hip-trace --trace-off --session` 能包住服务并动态 start/stop/flush；toolcheck 与 close-order 重试已确认 hipprof 能导出有效 trace。下一步 profiling 应从当前 `4-8K 1` 热点出发做定向 PMC 或进一步缩小 timeline，而不是继续盲查导出机制。
- 是否成功采到 decode 稳态：是。`4-8K 1` workload 成功完成，并在正确关闭顺序下生成 `hipkernel.csv`、`hiptrace.csv`、`pftrace` 和有效 SQLite trace 表。注意该 trace 覆盖 `run_throughput.sh` 的 initial test、2 次 benchmark warmup 和 main run，分析时要区分 prefill/TTFT 与 per-token decode。
- 热点 kernel/API：完整窗口 GPU kernel 时间主要是 Cijk/GEMM 类约 57.894%、attention 合计约 24.810%（其中 `kernel_unified_attention_2d` 23.579%，更偏 prefill/TTFT）、GDN/chunk/recurrent/conv 类约 11.072%。per-token decode 中 `kernel_unified_attention_3d` 1.231%，`reshape_and_cache_kernel_flash` 0.071%，不是主耗时。HIP API 中 `hipEventSynchronize` 45.384%、`hipMemcpyAsync` 44.892%，但实际 HIPCOPY 表总 copy 时间只有约 55 ms，应先按 host 等待/同步现象看待，不能直接归因为大规模数据搬运。
- 是否建议 PMC：建议，但只做定向 PMC。优先候选是完整窗口 top Cijk/GEMM kernel；若专门验证 KV/PagedAttention，再单独对 `kernel_unified_attention_3d` 做短样本 PMC。不要对整段服务盲跑 PMC。
- 下一步 ROCm 采集方向：从 `hipprof_decode_4-8K_closeorder.hipkernel.csv` 选 top Cijk kernel 做 PMC，另保留 `kernel_unified_attention_3d` 作为 KV/PagedAttention 验证候选；如果继续 trace，应尽量把 timeline 分析聚焦到 main benchmark decode 区间，避免 benchmark warmup 和 prefill 长 kernel 污染 TPOT 判断。
- 已知风险：`hipprof --trace-off --session` 仍会扰动服务启动和权重加载；早期本地观测 ready 约 383-408 秒，最新 close-order 重跑因重新触发较重 torch.compile/warmup，从首条 vLLM 日志到 ready 约 753 秒。本轮最小 workload 指标受 profiling 环境影响，只作链路与诊断记录，不作为优化收益结论。
- 回滚方式：删除 EXP-001 记录和后续 `/public/home/xdzs2026_c250/profiles/EXP-001` profiling 输出即可。

## 经验复盘

- 有效做法：先验证 wheel 安装和 `vllm._C`，并在非源码目录验证 installed wheel；避免用源码路径或临时 wrapper 启动服务；`hipprof --hip-trace --trace-off --session` 包启动可接受，后续可作为默认 profiling 启动方式；ready 后做两次相同 `max_tokens=1` curl 能区分首请求 warmup 和 warm 状态。
- 无效做法：直接用 hipprof 包住 `./start_vllm.sh` 从进程启动开始 trace，会把权重加载放大到不可接受；临时 `PYTHONPATH` wrapper 会绕开 wheel 安装并导致 compiled op 缺失；`hipprof --session-client` 不能 attach 到未由 `hipprof --session` 启动的普通 ready 服务。
- 踩坑：普通 `pip install dist/vllm-*.whl --no-deps` 因同版本元数据安装跳过，实际没有恢复 console script；需要 `--force-reinstall --no-deps` 才把 wheel 文件安装到当前环境。另一个新踩坑是在仓库根目录验证 `import vllm._C` 会导入源码树并失败，应该切到 `/public/home/xdzs2026_c250/testdata` 等非源码目录验证。
- 环境事实：当前服务日志显示 decoder attention backend 为 `TRITON_ATTN`，不是 AITER attention；用户新增 `--load-format runai_streamer` 后，普通启动可完成并通过 curl；本轮普通启动模型加载 198.2 秒、torch.compile 11.99 秒、warmup/profile 58.19 秒、ready 约 321 秒；首个 curl 18.09 秒，第二个 curl 0.13 秒。`hipprof --trace-off --session` 包启动但不开 trace 时，ready 约 393 秒，模型加载 257.2 秒，仍有约 72 秒启动扰动。
- 测试成本：attempt4 和 attempt5 分别占用约数分钟和十余分钟启动时间；普通启动验证占用约 6 分钟并已成功；trace-off hipprof 包启动耗时约 6.5 分钟；attempt6/attempt7 各跑了一次 `4-8K 1` 但因关闭顺序未得到有效 trace；后续 close-order 重跑已得到有效 `4-8K 1` trace，详见下文。
- 下一步建议：后续采集 hipprof 数据时，默认用 trace-off session 包启动服务；启动阶段按 2 分钟左右的低频率查看日志，ready 后完成两次 warm curl，再只对一个最小 workload 打开短 trace 窗口。workload 后必须先 `--stop`/`--flush`，再停止目标 APIServer，等待 `HIP_PROF:finish`；优化方向仍应等 decode trace/PMC 证据后再定。
- 固化判断：本次经验已更新到 EXP-001、`hipprof-profiling-guide.md` 和 `build-and-test-runbook.md`；尚未完成真实优化闭环，不达到更新个人 skill 的门槛。

### 本轮新增复盘

- 有效做法：第二次加 `--follow-fork` 后仍只跑同一个最小 workload，避免在无有效 trace 时继续扩大到 `16-32K 1`；用户中断后先检查 trace control 日志，确认 workload 已结束且 trace 已 stop/flush，再停止服务。
- 无效做法：仅靠 `hipprof --session-client --start` 返回 0 不能证明采到了 trace；必须检查导出的 CSV/timeline 或 SQLite event 表。
- 踩坑：`hipprof --db ... --group-stream` 对无有效 trace 的 DB 只报 warning 并 finish，不会生成 `kernel.csv` / `hiptrace.csv`；后处理不能替代真实采集成功。
- 环境事实：加 `--follow-fork` 是必要但不充分的；attempt7 仍无有效输出的关键原因更可能是服务关闭 / hipprof finalize 顺序错误。服务端日志显示 `TRITON_ATTN`，所以 AITER attention path 不是当前实际路径。
- 测试成本更新：本轮新增两次 trace-off 服务启动和两次 `4-8K 1` workload；最初成功得到 benchmark 指标但未得到稳态 trace。后续 close-order 重试新增一次服务启动、一个 warm curl trace，并最终完成一次有效 `4-8K 1` trace。
- 下一步建议：已按修正后的 close-order 回到 vLLM `4-8K 1` 稳态采集；优化方向现在应基于该 trace 的 Cijk/GEMM、GDN/chunk 和 attention 热点判断。
- 固化判断：本轮经验已进入 EXP-001，并同步到 `hipprof-profiling-guide.md`；尚未完成真实优化闭环，不达到更新个人 skill 的门槛。

## hipprof trace 导出故障定位

- 执行日期：`2026-07-05` 至 `2026-07-07`
- 目标：解释为什么 `hipprof --hip-trace --trace-off --session ... --start/--stop/--flush` 返回 0、workload 成功结束，但后处理只看到 `CONFIG` / `STR_TABLE`，并报 `has not valid trace data`。
- 约束：未改代码；未使用 `rg`；未并发运行 benchmark；未启动实现 worktree；未修改模型、tokenizer、chat template、API、benchmark 参数或 scheduler 语义；未盲跑 PMC。

### toolcheck：排除 hipprof 基础能力问题

- 日志目录：`/public/home/xdzs2026_c250/profiles/EXP-001/hipprof-toolcheck-20260705`
- 已验证成功导出 `*.hipkernel.csv` / `*.hiptrace.csv` 的场景：
  - 普通 `hipprof --hip-trace` 包住极小 PyTorch matmul。
  - `hipprof --hip-trace --trace-off --session` 对极小 PyTorch matmul 动态 `--start/--stop/--flush`。
  - 长驻进程 stop/flush 后再退出。
  - subprocess / fork 子进程。
  - Python multiprocessing spawn 子进程。
  - CUDA Graph replay 探针。
- 结论：当前 DTK hipprof 基础 trace、session 动态开关、fork/spawn 跟踪和 CUDA graph replay 不是普遍失效点；vLLM 无有效 trace 需要继续看服务生命周期和 finalize 顺序。

### flushwait：复现错误关闭顺序导致空 DB

- 日志目录：`/public/home/xdzs2026_c250/profiles/EXP-001/hipprof-decode-flushwait-20260705-2150`
- 服务启动命令：

```bash
cd /public/home/xdzs2026_c250/testdata
hipprof --hip-trace --trace-off --follow-fork --session exp001_decode_flushwait_20260705_2150 \
  -o /public/home/xdzs2026_c250/profiles/EXP-001/hipprof-decode-flushwait-20260705-2150/hipprof_decode_flushwait_4-8K \
  ./start_vllm.sh
```

- ready 后两次相同 `max_tokens=1` curl 均成功；随后打开 trace，串行执行 `./run_throughput.sh 4-8K 1`，workload 返回成功。
- 控制命令：

```bash
hipprof --session-client exp001_decode_flushwait_20260705_2150 --start
./run_throughput.sh 4-8K 1
hipprof --session-client exp001_decode_flushwait_20260705_2150 --stop
hipprof --session-client exp001_decode_flushwait_20260705_2150 --flush
hipprof --session-client exp001_decode_flushwait_20260705_2150 --exit
```

- 关键现象：
  - `--stop` / `--flush` / `--exit` 均返回 0。
  - `--flush` 后 5、10、20、40 秒检查，`hipprof_decode_flushwait_4-8K.db` 仍约 31 MiB，且存在 `.db-journal`。
  - `--exit` 后继续等待 5、20、60 秒，SQLite 仍报 `database is locked`。
  - 后续停止 APIServer 后，最终 DB 缩为约 12 KiB，只剩 `CONFIG`、`STR_TABLE`，没有 `HIP_*`、`HIPOPS_*`、`HIPCOPY_*` 或 `SUMMARY` 表，也没有 `kernel.csv` / `hiptrace.csv` / timeline。
- 判断：`--flush` 返回不代表 vLLM 场景 trace DB 已完成提交。DB locked + journal 表明 hipprof 仍持有未 finalize 的事务；在此状态下先 `--exit` 或中断 hipprof 管理路径，最终容易回滚成空 DB。

### close-order：正确关闭顺序成功导出

- 日志目录：`/public/home/xdzs2026_c250/profiles/EXP-001/hipprof-close-order-20260707-1740`
- 预修复：第一次 close-order 尝试因 `/usr/local/bin/vllm` console script 缺失失败；使用以下命令恢复 wheel 安装后重试成功：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

- 服务启动命令：

```bash
cd /public/home/xdzs2026_c250/testdata
hipprof --hip-trace --trace-off --follow-fork --session exp001_close_order_retry_20260707_1740 \
  -o /public/home/xdzs2026_c250/profiles/EXP-001/hipprof-close-order-20260707-1740/hipprof_close_order_retry \
  ./start_vllm.sh
```

- 两次相同 `max_tokens=1` warm curl：
  - 第一次 `TIME_TOTAL=110.232907` 秒。
  - 第二次 `TIME_TOTAL=0.132163` 秒。
- 本次只验证导出机制，trace 窗口覆盖一个 warm `max_tokens=1` curl，不是 decode 稳态 workload：

```bash
hipprof --session-client exp001_close_order_retry_20260707_1740 --start
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.5-27B","messages":[{"role":"user","content":"ping"}],"temperature":0.0,"max_tokens":1}'
hipprof --session-client exp001_close_order_retry_20260707_1740 --stop
hipprof --session-client exp001_close_order_retry_20260707_1740 --flush
kill -TERM <APIServer_PID>
```

- 关键差异：`--flush` 后立即检查 DB，仍只有 12 KiB、存在 `.db-journal`、表只有 `CONFIG STR_TABLE`；这次没有执行 `--exit`，而是对目标 APIServer PID 发 `SIGTERM`，等待 hipprof 父进程自然收尾。
- 成功输出：
  - `service_hipprof_close_order_retry.log` 中出现 `HIP_PROF:finish`。
  - `hipprof_close_order_retry.hiptrace.csv`：约 1.7 KiB。
  - `hipprof_close_order_retry.hipkernel.csv`：约 17 KiB。
  - `hipprof_close_order_retry.pftrace`：约 3.5 MiB。
  - `hipprof_close_order_retry.db`：约 1.3 MiB，SQLite 表包含 `HIP_*`、`HIPOPS_*`、`HIPCOPY_*`、`SUMMARY`、`TRACE_COUNTER`。
- 该短 curl trace 的 kernel 摘要：
  - `Cijk_Alik_Bljk_BBH_MT32x16x256...`：64 calls，19,399,352 ns，33.899%。
  - `Cijk_Alik_Bljk_BBH_MT32x16x128...`：112 calls，10,870,876 ns，18.996%。
  - `Cijk_Alik_Bljk_BBH_MT16x16x256...`：64 calls，9,949,433 ns，17.386%。
  - `chunk_gated_delta_rule_fwd_kernel_h_blockdim64`：48 calls，1,576,800 ns，2.755%。
  - `kernel_unified_attention_2d`：16 calls，465,279 ns，0.813%。
- 该短 curl trace 的 HIP API 摘要：
  - `hipModuleUnload`：101 calls，65,787,546 ns，81.549%。
  - `hipModuleLaunchKernel`：513 calls，4,494,305 ns，5.571%。
  - `hipLaunchKernel`：524 calls，2,667,297 ns，3.306%。
  - `hipGraphLaunch`：65 calls，1,917,963 ns，2.377%。
  - `hipMemcpyAsync`：71 calls，853,826 ns，1.058%。
- 解释：`hipModuleUnload` 占比高是因为 trace 窗口虽然 stop/flush 了，但 hipprof 导出发生在服务终止阶段；该 curl trace 只能证明正确关闭顺序可以导出有效数据，不能作为 decode 稳态热点证据。

### 根因结论

- “不能导出有效 trace data”的根因更可能是 vLLM 服务关闭 / hipprof finalize 顺序错误，而不是 HIP 事件不存在、`--session` 无效、fork/spawn 无法跟踪或 CUDA graph replay 无法采集。
- 对 vLLM session trace，`--flush` 返回后 DB 可能仍 locked 并带 `.db-journal`；这时不能后处理、不能 `--exit`、不能 Ctrl-C hipprof 终端、不能杀 hipprof 进程。
- 正确顺序：
  1. `hipprof --session-client <name> --stop`
  2. `hipprof --session-client <name> --flush`
  3. 停止目标 vLLM APIServer/服务进程，让 hipprof 父进程自然退出。
  4. 等到 `HIP_PROF:finish` 和 `*.hipkernel.csv` / `*.hiptrace.csv` / `.pftrace` 出现后，再做 SQLite 或 CSV 分析。
- 后续进展：下文已用该正确关闭顺序重跑 `./run_throughput.sh 4-8K 1`，成功得到有效 `hipkernel.csv` / `hiptrace.csv` / `pftrace` 并提取 decode 热点。
- 是否建议 PMC：close-order curl 样本本身不建议 PMC；后续 `4-8K 1` 有效 trace 已给出明确热点，因此可以做定向 PMC，候选见下文。

## close-order decode 稳态重跑

- 执行日期：`2026-07-07`
- 日志目录：`/public/home/xdzs2026_c250/profiles/EXP-001/hipprof-decode-steady-closeorder-20260707-221108`
- 约束：未改代码；未使用 `rg`；未并发运行 benchmark；未启动实现 worktree；未修改模型、tokenizer、chat template、API、benchmark 参数或 scheduler 语义；启动阶段未开启 trace；未运行 PMC。
- 预检与修复：`vllm` console script 一度不可见，`pip show vllm` 只有元数据；按 runbook 使用已有 wheel 执行 `python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps`，恢复 `/usr/local/bin/vllm`。未重新构建 wheel，未改源码。
- 服务启动命令：

```bash
cd /public/home/xdzs2026_c250/testdata
hipprof --hip-trace --trace-off --follow-fork --session exp001_decode_close_20260707-221108 \
  -o /public/home/xdzs2026_c250/profiles/EXP-001/hipprof-decode-steady-closeorder-20260707-221108/hipprof_decode_4-8K_closeorder \
  ./start_vllm.sh
```

- 启动时间：
  - `SERVICE_START=2026-07-07T22:11:08+08:00`
  - 首条 vLLM 日志：`2026-07-07T22:11:34+08:00`
  - `Application startup complete`：`2026-07-07T22:24:07+08:00`
  - 从首条 vLLM 日志到 ready 约 753 秒；从 `SERVICE_START` 到 ready 约 779 秒。
- 启动日志事实：
  - decoder attention backend：`TRITON_ATTN`，不是 AITER attention path。
  - 模型加载：51.2 GiB，324.397106 秒。
  - `torch.compile`：113.55 秒。
  - Initial profiling/warmup：163.84 秒。
  - Available KV cache memory：6.44 GiB。
  - GPU KV cache size：25,872 tokens。
  - Graph capturing：21 秒，0.32 GiB。
- 两次相同 `max_tokens=1` warm curl：
  - 第一次 HTTP 200，`TIME_TOTAL=110.933609` 秒。
  - 第二次 HTTP 200，`TIME_TOTAL=0.169858` 秒。
- trace 控制与 workload：

```bash
hipprof --session-client exp001_decode_close_20260707-221108 --start
./run_throughput.sh 4-8K 1
hipprof --session-client exp001_decode_close_20260707-221108 --stop
hipprof --session-client exp001_decode_close_20260707-221108 --flush
kill -TERM <APIServer_PID>
```

  - trace start：`2026-07-07T22:26:48+08:00`，RC 0。
  - workload：`2026-07-07T22:26:48+08:00` 到 `2026-07-07T22:28:26+08:00`，RC 0。
  - trace stop/flush：`2026-07-07T22:28:26+08:00`，RC 0。
  - `--flush` 后立即检查 DB：约 31 MiB，存在 `.db-journal`，SQLite 报 `database is locked`。这符合前述 close-order 判断。
  - 未执行 `--exit`；`2026-07-07T22:28:43+08:00` 对 APIServer PID 961 发 `SIGTERM`。
  - `2026-07-07T22:29:23+08:00`，约 40 秒后看到 `HIP_PROF:finish`。
- `4-8K 1` benchmark 结果：
  - completed 1，failed 0。
  - total input tokens 7574。
  - total generated tokens 88。
  - Output token throughput 7.69 tok/s。
  - TTFT P99 4351.51 ms。
  - TPOT P99 69.97 ms。
  - E2EL P99 10438.80 ms。
  - 服务日志 workload 期间：prompt throughput 758.5 tok/s，generation throughput 2.2 到 8.2 tok/s，GPU KV cache usage 9.8%。
- profile 输出：
  - `hipprof_decode_4-8K_closeorder.db`：约 48 MiB，有效 SQLite 表包括 `HIP_*`、`HIPOPS_*`、`HIPCOPY_*`、`SUMMARY`、`TRACE_COUNTER`。
  - `hipprof_decode_4-8K_closeorder.hipkernel.csv`：约 18 KiB。
  - `hipprof_decode_4-8K_closeorder.hiptrace.csv`：约 2.2 KiB。
  - `hipprof_decode_4-8K_closeorder.pftrace`：约 176 MiB。
- 完整 trace window 的 top kernel：
  - `Cijk_Alik_Bljk_BBH_MT64x32x32...`：29,568 calls，11,550,897,110 ns，33.194%。
  - `kernel_unified_attention_2d`：96 calls，8,205,195,223 ns，23.579%。
  - `Cijk_Alik_Bljk_BBH_MT32x16x4...`：34,062 calls，3,867,726,494 ns，11.115%。
  - `chunk_fwd_kernel_o`：4,987 calls，3,202,001,397 ns，9.202%。
  - `Cijk_Alik_Bljk_BBH_MT256x256x16...WGM8`：768 calls，1,890,488,653 ns，5.433%。
- 按 kernel 名称聚合：
  - Cijk/GEMM 类：99,246 calls，20,146,222,495 ns，57.894%。
  - attention 类合计：4,320 calls，8,633,645,216 ns，24.810%。
  - 其中 `kernel_unified_attention_2d`：96 calls，8,205,195,223 ns，23.579%，更偏 long-prefill / TTFT。
  - 其中 `kernel_unified_attention_3d`：4,224 calls，428,449,993 ns，1.231%，更接近 per-token decode attention。
  - GDN/chunk/recurrent/conv 类：31,771 calls，3,852,806,856 ns，11.072%。
  - Triton pointwise/reduce 类：121,500 calls，1,035,500,318 ns，2.978%。
  - `reshape_and_cache_kernel_flash`：4,320 calls，24,537,595 ns，0.071%。
- per-token decode 形态的代表 kernel：
  - `Cijk_Alik_Bljk_BBH_MT128x32x32...`：4,224 calls，954,262,950 ns，2.742%。
  - `kernel_unified_attention_3d`：4,224 calls，428,449,993 ns，1.231%。
  - `fused_recurrent_gated_delta_rule_packed_decode_kernel`：12,672 calls，170,646,471 ns，0.490%。
  - `_causal_conv1d_update_kernel`：12,672 calls，62,941,561 ns，0.181%。
  - `reshape_and_cache_kernel_flash`：4,320 calls，24,537,595 ns，0.071%。
- HIP API 摘要：
  - `hipEventSynchronize`：543 calls，27,976,234,327 ns，45.384%。
  - `hipMemcpyAsync`：6,234 calls，27,672,867,411 ns，44.892%。
  - `hipDeviceSynchronize`：99 calls，3,192,273,366 ns，5.179%。
  - `hipGraphLaunch`：264 calls，1,241,541,148 ns，2.014%。
  - `hipModuleLaunchKernel` + `hipLaunchKernel` 合计约 0.370% API 时间。
  - HIPCOPY 表按 device copy event 汇总的实际 copy duration 约 55 ms，远小于 HIP API 中 `hipMemcpyAsync` 的 host duration；因此这里更像 host 等待 / runtime 同步现象，不应直接判定为大规模 memcpy 带宽瓶颈。
- 瓶颈判断：
  1. KV Cache / PagedAttention 访存：对 decode TPOT 不是当前最强证据。`kernel_unified_attention_3d` 仅 1.231%，`reshape_and_cache_kernel_flash` 仅 0.071%，GPU KV cache usage 约 9.8%。`kernel_unified_attention_2d` 很重，但更偏 prefill/TTFT，不能直接当作 decode 稳态 KV 瓶颈。
  2. RoPE + KV Cache fusion：不是当前主瓶颈。cache 更新 kernel 时间占比很低，没有看到分离 RoPE/cache update 成为热点。
  3. ROCm attention selector / AITER attention path：不是当前实际路径。服务日志明确 `Using TRITON_ATTN attention backend out of potential backends: ['TRITON_ATTN']`。
  4. Python decode 热路径或 kernel launch overhead：证据不足。`hipLaunchKernel` 和 `hipModuleLaunchKernel` 的 API 时间占比很低；虽然 HIP API 中同步/异步 memcpy host duration 很高，但 GPU kernel 聚合显示主要时间在 GEMM/GDN/attention 计算。若要验证 CPU/timeline 空洞，应进一步看 pftrace 主 benchmark decode 区间。
- 更可能的实际瓶颈：在四个候选之外，当前 trace 更支持 Cijk/GEMM 类和 GDN/chunk recurrent 路径是主要 GPU 时间来源；如果只在四个候选中选择，当前没有足够证据把 TPOT 主瓶颈归到任一项。TTFT/prefill 方向可以关注 `kernel_unified_attention_2d`。
- 是否建议 PMC：建议定向 PMC，但本轮不执行。优先对完整窗口 top Cijk/GEMM kernel 做 PMC；若专门验证 KV/PagedAttention，再对 `kernel_unified_attention_3d` 做 PMC。不要对整段服务盲跑 PMC。
- 下一步优化方向：
  - 先用 PMC 判断 top Cijk/GEMM kernel 是否受计算、LDS、VMEM/L2 或 occupancy 限制。
  - 若目标转向 TTFT，再看 `kernel_unified_attention_2d` 的 timeline 和 PMC。
  - 若目标转向 TPOT 的 attention/KV，单独研究 `kernel_unified_attention_3d`，但当前收益上限看起来小于 GEMM/GDN 路径。
  - 继续保持不改 scheduler 语义、不改 benchmark 参数、不改模型/tokenizer/chat template/API。
- 经验复盘：
  - 有效做法：`--stop`/`--flush` 后不要 `--exit`，先 SIGTERM 目标 APIServer 并等待 `HIP_PROF:finish`；这一次成功把 `.db-journal` locked 状态推进到有效 CSV/PFTrace 导出。
  - 踩坑：`--flush` 立即返回时 DB 仍 locked 是正常中间态，不能据此后处理或杀 hipprof。
  - 记录归属：本经验应继续保留在 EXP-001；正确 close-order 已进入 `hipprof-profiling-guide.md`，当前仍未完成真实优化闭环，不更新个人 skill。
  - 服务收尾：停止后 `ps` 未见 vLLM/EngineCore/hipprof/benchmark 残留，`hy-smi` 显示 VRAM 0%、HCU 0%。

## 定向 PMC 方案与最小采集尝试

- 执行日期：`2026-07-07`
- 日志目录：`/public/home/xdzs2026_c250/profiles/EXP-001/hipprof-pmc-top-cijk-4-8K-20260707-223803`
- 约束：未改代码；未使用 `rg`；未并发运行 benchmark；未启动实现 worktree；未修改模型、tokenizer、chat template、API、benchmark 参数或 scheduler 语义；未跑 `16-32K`；未对整段服务做未过滤 PMC。
- PMC 目标选择：
  - 已有有效 trace：`/public/home/xdzs2026_c250/profiles/EXP-001/hipprof-decode-steady-closeorder-20260707-221108/hipprof_decode_4-8K_closeorder.hipkernel.csv`。
  - `hipkernel.csv` 第一行是 `Total` 汇总行；实际 top Cijk/GEMM kernel 是 `Cijk_Alik_Bljk_BBH_MT64x32x32_SE_AMAS3_BW_DTL0_BL1_DRB16_ALT_KME0_ETSP_EPS1_FL0_GRVW4_GSU1_ISA936_IU1_KME_GRCMn2_K1_KLA_LDL1_LRVW4_MAC_MMAC_BW1_MMAC_KM0_MMAC_KME1_NLCA1_NLCB1_OLDSR1_PGR1_PLR1_RK0_SU32_SUM0_SUS256_SVW4_TT8_4_TLM0_ULDSWM0_USFGRO0_USSB0_VAW2_VSn1_VW4_WG8_8_1_WGM8`：29,568 calls，11,550,897,110 ns，Average 390,655 ns，33.194%。
  - `kernel_unified_attention_3d` 保留为 KV/PagedAttention 验证候选：4,224 calls，428,449,993 ns，Average 101,432 ns，1.231%。本次未采它，因为当前目标优先 top Cijk/GEMM。
- hipprof 能力检查：
  - `hipprof -h` 显示 `--pmc`、`--pmc-read`、`--pmc-write`、`--pmc-type`、`--pmc-off` 和 `--kernel-name <kernel>`。
  - 因此当前 CLI 支持按 kernel-name 过滤 PMC；但 session 帮助只明确 `--start` 控制 tracing 或 leak-check，实际 vLLM 动态 PMC 窗口见下方采集结果。
- 服务启动命令：

```bash
cd /public/home/xdzs2026_c250/testdata
hipprof --pmc --pmc-off --follow-fork --session exp001_pmc_cijk_20260707_223803 \
  --kernel-name 'Cijk_Alik_Bljk_BBH_MT64x32x32_SE_AMAS3_BW_DTL0_BL1_DRB16_ALT_KME0_ETSP_EPS1_FL0_GRVW4_GSU1_ISA936_IU1_KME_GRCMn2_K1_KLA_LDL1_LRVW4_MAC_MMAC_BW1_MMAC_KM0_MMAC_KME1_NLCA1_NLCB1_OLDSR1_PGR1_PLR1_RK0_SU32_SUM0_SUS256_SVW4_TT8_4_TLM0_ULDSWM0_USFGRO0_USSB0_VAW2_VSn1_VW4_WG8_8_1_WGM8' \
  --pmc-type 3 \
  -o /public/home/xdzs2026_c250/profiles/EXP-001/hipprof-pmc-top-cijk-4-8K-20260707-223803/hipprof_pmc_top_cijk \
  ./start_vllm.sh
```

- 启动事实：
  - `HIP_PROF:on`：`2026-07-07T22:38:03+08:00`。
  - 首条 vLLM 日志：`2026-07-07T22:38:28+08:00`。
  - `Application startup complete`：`2026-07-07T22:44:15+08:00`。
  - 从首条 vLLM 日志到 ready 约 347 秒；从 hipprof 启动到 ready 约 372 秒。
  - decoder attention backend：`TRITON_ATTN`，不是 AITER attention path。
  - 模型加载：51.2 GiB，227.602370 秒。
  - `torch.compile`：11.62 秒。
  - Initial profiling/warmup：23.37 秒。
  - Available KV cache memory：6.77 GiB。
  - GPU KV cache size：27,440 tokens。
  - Graph capturing：9 秒，0.33 GiB。
- 两次相同 `max_tokens=1` warm curl：
  - 第一次 HTTP 200，`TIME_TOTAL=13.413225` 秒。
  - 第二次 HTTP 200，`TIME_TOTAL=0.166482` 秒。
- PMC 控制与 workload：

```bash
hipprof --session-client exp001_pmc_cijk_20260707_223803 --start
./run_throughput.sh 4-8K 1
hipprof --session-client exp001_pmc_cijk_20260707_223803 --stop
hipprof --session-client exp001_pmc_cijk_20260707_223803 --flush
kill -TERM <APIServer_PID>
```

  - PMC start：`2026-07-07T22:46:05+08:00`，RC 0。
  - workload：`2026-07-07T22:46:05+08:00` 到 `2026-07-07T22:47:11+08:00`，RC 0。
  - PMC stop/flush：`2026-07-07T22:47:11+08:00`，RC 0。
  - 未执行 `--exit`；`2026-07-07T22:47:26+08:00` 对 APIServer PID 21457 发 `SIGTERM`。
  - hipprof 进程于 `2026-07-07T22:47:31+08:00` 退出；服务日志未出现 `HIP_PROF:finish`。
- `4-8K 1` benchmark 结果：
  - completed 1，failed 0。
  - total input tokens 7574。
  - total generated tokens 88。
  - Output token throughput 7.74 tok/s。
  - TTFT P99 4355.12 ms。
  - TPOT P99 69.12 ms。
  - E2EL P99 10368.17 ms。
  - 服务日志 workload 期间：prompt throughput 758.5 tok/s，generation throughput约 5.5 到 8.3 tok/s，GPU KV cache usage 9.3%。
- PMC 输出结果：
  - 目录中只生成 `meta.env`、`hipprof_service.pid`、`curl_warm_*.json`、`curl_warm_timings.log`、`pmc_control_4-8K.log`、`service_hipprof_pmc_top_cijk.log`。
  - 未生成 `hipprof_pmc_top_cijk`、`hipprof_pmc_top_cijk.db`、`pmc_results_*.txt`、PMC CSV 或其他 counter 文件。
  - `/public/home/xdzs2026_c250/profiles/EXP-001` 和 `/tmp` 下未发现本次相关 PMC 结果文件。
- PMC 瓶颈判断：
  - 无可用硬件 counter 输出，因此不能严谨判断目标 Cijk/GEMM kernel 更偏 compute、VMEM/L2、LDS、occupancy、同步/launch 或其他。
  - 仅基于已有 trace，仍只能说 GPU kernel 时间主要集中在 Cijk/GEMM 类，decode TPOT 的 KV/PagedAttention 证据较弱；不能用本次 PMC 进一步细分。
- 限制判断：
  - 当前 hipprof CLI 暴露 `--kernel-name`，说明支持按 kernel name 过滤 PMC 的静态命令形式。
  - 但在 vLLM 服务场景中，`--pmc --pmc-off --follow-fork --session --kernel-name ...` 加 ready 后动态 `--start/--stop/--flush` 没有产出 PMC 文件；这很可能是当前 hipprof 的 session 动态控制未实际覆盖 PMC，或 PMC finalize 路径不同于 trace。
  - 按本轮约束，不改跑 `hipprof --pmc --kernel-name ... ./start_vllm.sh` 的整段服务 PMC，因为那会从模型加载和 warmup 阶段开始采集，且不符合已要求的 off-session ready-window 流程。
- 替代方案：
  - 先用极小 standalone HIP/PyTorch probe 验证 `--pmc-off --session --start/--stop/--flush` 是否能对 PMC 产出结果，确认是通用工具限制还是 vLLM/follow-fork 限制。
  - 如果必须对 vLLM 继续 PMC，应先确认是否有 hipprof/rocprofv2 的低扰动 attach、延迟窗口或可动态控制 PMC 方式；若只能静态 `--pmc --kernel-name` 包住整段服务，需要用户明确放宽“ready 后最小窗口”约束后再执行。
  - 若下一步仍聚焦 top Cijk/GEMM，可并行准备不改代码的离线 kernel metadata/code object 分析方案，用于补充寄存器、LDS、scratch、occupancy 线索；真实瓶颈归类仍需要 PMC 或等价硬件 counter。
- 经验复盘：
  - 有效做法：先从已成功 trace 的 `hipkernel.csv` 选出明确 top kernel，并把 `kernel_unified_attention_3d` 降级为验证候选，避免盲跑全服务 PMC。
  - 踩坑：`hipprof --session-client --start/--stop/--flush` 对 PMC 返回 0 不代表会产出 PMC counter 文件；必须检查 `pmc_results`、DB 或 CSV 实物。
  - 记录归属：本经验应继续保留在 EXP-001；由于这只是一次工具链限制确认，还不足以更新个人 `vllm-competition-optimizer` skill。若后续 probe 证明 `--pmc-off` session 在当前 DTK 中普遍不能控制 PMC，应再更新 `hipprof-profiling-guide.md`。
  - 服务收尾：停止后未见 vLLM/EngineCore/hipprof/benchmark 残留，`hy-smi` 显示 VRAM 0%、HCU 0%。

## PMC 问题修复：静态 kernel-filter PMC

- 执行日期：`2026-07-07`
- 目标：解决上一轮 `--pmc-off --session --start/--stop/--flush` 返回 0 但不产出 PMC 文件的问题，并得到 top Cijk/GEMM kernel 的硬件 counter。
- 约束：未改代码；未使用 `rg`；未并发运行 benchmark；未启动实现 worktree；未修改模型、tokenizer、chat template、API、benchmark 参数或 scheduler 语义；未跑 `16-32K`；未去掉 kernel 过滤跑全服务 PMC。

### standalone toolcheck

- 静态 PMC 探针：

```bash
cd /public/home/xdzs2026_c250/testdata
hipprof --pmc --pmc-type 3 \
  -o /public/home/xdzs2026_c250/profiles/EXP-001/hipprof-pmc-toolcheck-20260707-225817/static_pmc_matmul \
  python3 -c "import torch; a=torch.randn((2048,2048),device='cuda',dtype=torch.float16); b=torch.randn((2048,2048),device='cuda',dtype=torch.float16); torch.cuda.synchronize(); c=a@b; torch.cuda.synchronize(); print(c[0,0].item())"
```

  - 结果：成功生成 `static_pmc_matmul.csv`，日志出现 `HIP_PROF:finish`。
  - 判断：当前 hipprof 的静态 PMC 功能可用。

- 动态 PMC 探针：

```bash
hipprof --pmc --pmc-off --session exp001_pmc_probe_20260707_225905 \
  --pmc-type 3 \
  -o /public/home/xdzs2026_c250/profiles/EXP-001/hipprof-pmc-toolcheck-session-20260707-225905/session_pmc_matmul \
  python3 -u -c "<sleep, torch matmul, sleep>"

hipprof --session-client exp001_pmc_probe_20260707_225905 --start
hipprof --session-client exp001_pmc_probe_20260707_225905 --stop
hipprof --session-client exp001_pmc_probe_20260707_225905 --flush
```

  - 结果：start/stop/flush 均返回 0，但只生成日志，不生成 `session_pmc_matmul.csv`、DB 或 `pmc_results_*`。
  - 判断：`--pmc-off` 动态 session 不能作为当前 DTK 下的 PMC 采集方式；问题不是 vLLM 或 follow-fork 特有。

### vLLM 静态定向 PMC

- 日志目录：`/public/home/xdzs2026_c250/profiles/EXP-001/hipprof-pmc-static-top-cijk-4-8K-20260707-230109`
- PMC 目标 kernel：`Cijk_Alik_Bljk_BBH_MT64x32x32_SE_AMAS3_BW_DTL0_BL1_DRB16_ALT_KME0_ETSP_EPS1_FL0_GRVW4_GSU1_ISA936_IU1_KME_GRCMn2_K1_KLA_LDL1_LRVW4_MAC_MMAC_BW1_MMAC_KM0_MMAC_KME1_NLCA1_NLCB1_OLDSR1_PGR1_PLR1_RK0_SU32_SUM0_SUS256_SVW4_TT8_4_TLM0_ULDSWM0_USFGRO0_USSB0_VAW2_VSn1_VW4_WG8_8_1_WGM8`
- 选择理由：该 kernel 是有效 trace 的实际 top Cijk/GEMM kernel，29,568 calls，11,550,897,110 ns，33.194%。`kernel_unified_attention_3d` 仍保留为 KV/PagedAttention 候选，本次不采。
- 服务启动命令：

```bash
cd /public/home/xdzs2026_c250/testdata
hipprof --pmc --follow-fork \
  --kernel-name 'Cijk_Alik_Bljk_BBH_MT64x32x32_SE_AMAS3_BW_DTL0_BL1_DRB16_ALT_KME0_ETSP_EPS1_FL0_GRVW4_GSU1_ISA936_IU1_KME_GRCMn2_K1_KLA_LDL1_LRVW4_MAC_MMAC_BW1_MMAC_KM0_MMAC_KME1_NLCA1_NLCB1_OLDSR1_PGR1_PLR1_RK0_SU32_SUM0_SUS256_SVW4_TT8_4_TLM0_ULDSWM0_USFGRO0_USSB0_VAW2_VSn1_VW4_WG8_8_1_WGM8' \
  --pmc-type 3 \
  -o /public/home/xdzs2026_c250/profiles/EXP-001/hipprof-pmc-static-top-cijk-4-8K-20260707-230109/hipprof_pmc_static_top_cijk \
  ./start_vllm.sh
```

- 启动事实：
  - `HIP_PROF:on`：`2026-07-07T23:01:09+08:00`。
  - 首条 vLLM 日志：`2026-07-07T23:01:33+08:00`。
  - `Application startup complete`：`2026-07-07T23:07:05+08:00`。
  - 从首条 vLLM 日志到 ready 约 332 秒；从 hipprof 启动到 ready 约 356 秒。
  - decoder attention backend：`TRITON_ATTN`。
  - 模型加载：51.2 GiB，215.037124 秒。
  - `torch.compile`：11.57 秒。
  - Initial profiling/warmup：22.40 秒。
  - Available KV cache memory：6.77 GiB。
  - GPU KV cache size：27,440 tokens。
  - Graph capturing：9 秒，0.33 GiB。
- 两次相同 `max_tokens=1` warm curl：
  - 第一次 HTTP 200，`TIME_TOTAL=12.867080` 秒。
  - 第二次 HTTP 200，`TIME_TOTAL=0.177286` 秒。
- workload：

```bash
cd /public/home/xdzs2026_c250/testdata
./run_throughput.sh 4-8K 1
kill -TERM <APIServer_PID>
```

  - workload：`2026-07-07T23:08:21+08:00` 到 `2026-07-07T23:09:53+08:00`，RC 0。
  - `2026-07-07T23:10:06+08:00` 对 APIServer PID 26789 发 `SIGTERM`。
  - `2026-07-07T23:10:41+08:00` 看到 `HIP_PROF:finish`。
- `4-8K 1` benchmark 结果：
  - completed 1，failed 0。
  - total input tokens 7574。
  - total generated tokens 88。
  - Output token throughput 4.30 tok/s。
  - TTFT P99 4523.01 ms。
  - TPOT P99 171.98 ms。
  - E2EL P99 19485.24 ms。
  - 该结果受静态 PMC 明显扰动，只用于诊断，不作为性能对比。
- PMC 输出：
  - `hipprof_pmc_static_top_cijk.csv`：约 34,602,798 bytes。
  - CSV 行数：29,792。
  - unique kernel：1，只包含目标 Cijk/GEMM kernel。
  - 与 trace 中同 kernel 29,568 calls 相比多 224 行，说明静态全生命周期采集有少量启动/预热同名 kernel 污染，但过滤后污染比例约 0.76%，可接受用于 kernel 级瓶颈判断。
- 资源与时间：
  - grid size：16,384 或 34,816。
  - workgroup：64。
  - LDS：14,336 bytes。
  - scratch：0。
  - arch VGPR：116。
  - accum VGPR：0。
  - SGPR：112。
  - wave size：64。
  - kernel duration 总和：11,541,276,877 ns。
  - 平均 duration：387,395 ns；P50 483,680 ns；P95 514,880 ns；P99 520,800 ns。
- PMC counter 摘要：
  - `GRBM_GUI_ACTIVE / GRBM_COUNT`：1.0，GPU 对目标 kernel 处于活跃状态，不支持 launch/sync 或 CPU 空洞是该 kernel 内主瓶颈。
  - `SQ_INSTS_VMEM_RD / SQ_INSTS_VALU`：0.312；`SQ_INSTS_VMEM_WR / SQ_INSTS_VALU`：0.010。
  - `TCC_HIT`：1,923,706,825；`TCC_MISS`：128,350,664,745；L2 hit rate 约 1.48%，说明目标 GEMM 读路径高度 streaming / L2 复用差。
  - `SQ_INSTS_LDS / SQ_INSTS_VALU`：1.559。
  - `SQ_LDS_BANK_CONFLICT / SQ_INSTS_LDS`：4.8；`SQ_WAIT_INST_LDS / SQ_INSTS_LDS`：0.341，说明 LDS bank conflict / LDS 等待明显。
  - `TCP_TCP_TA_DATA_STALL_CYCLES / TA_TA_BUSY`：约 0.0054；`TCC_EA_WRREQ_STALL + TCC_EA1_WRREQ_STALL` 为 0，未见明显写请求 stall。
  - scratch 为 0，未见 spill 证据；VGPR 116、SGPR 112 偏高，可能限制 occupancy，但本次没有 occupancy 直接 counter，不能单独归因为 occupancy。
- 瓶颈判断：
  - 目标 top Cijk/GEMM kernel 不是 launch/sync 瓶颈，也不是明显 scratch/spill 瓶颈。
  - 更像 VMEM/L2 streaming 读瓶颈与 LDS bank conflict/LDS 等待叠加，同时 GEMM 计算路径本身保持高活跃。
  - 若只选一个优化方向，优先看 Cijk/MMAC kernel 的 tile、LDS layout/bank conflict、global read locality/L2 reuse 和寄存器/occupancy 权衡，而不是 KV/PagedAttention 或 Python launch overhead。
  - KV/PagedAttention 仍应以后续 `kernel_unified_attention_3d` 定向 PMC 验证，但当前 top Cijk 的收益上限更高。
- 解决结论：
  - 已解决“PMC 没有输出”的问题：当前可用流程是静态 `hipprof --pmc --follow-fork --kernel-name <exact hotspot> --pmc-type 3`，ready 后只跑最小 workload，最后 SIGTERM APIServer 等 `HIP_PROF:finish`。
  - 已更新 `hipprof-profiling-guide.md`，记录当前 DTK 下不要默认使用 `--pmc-off` session 采 PMC。
- 经验复盘：
  - 有效做法：先用 standalone 静态/动态 probe 区分工具问题，再把 vLLM PMC 改成静态 kernel-filter，避免盲跑全服务 PMC。
  - 无效做法：继续依赖 `--pmc-off --session`；该方式在 standalone 和 vLLM 场景都没有产出结果。
  - 新环境事实：当前 PATH 中只有 `hipprof`，没有 `rocprof`/`rocprofv2`；可用 PMC 工具以 `hipprof` 为主。
  - 固化判断：本经验已进入 EXP-001 和 `hipprof-profiling-guide.md`；仍未完成真实优化闭环，不更新个人 skill。
  - 服务收尾：停止后未见 vLLM/EngineCore/hipprof/benchmark 残留，`hy-smi` 显示 VRAM 0%、HCU 0%。

## 2026-07-07 只读 Cijk/MMAC 来源定位与下一步方案

- 任务约束：本轮只做只读源码、构建产物、profile 输出和日志分析；未改实现代码；未创建 worktree；未启动 vLLM 服务；未运行 benchmark；未使用 `rg`。
- 输入 profile：
  - PMC：`/public/home/xdzs2026_c250/profiles/EXP-001/hipprof-pmc-static-top-cijk-4-8K-20260707-230109/hipprof_pmc_static_top_cijk.csv`
  - trace：`/public/home/xdzs2026_c250/profiles/EXP-001/hipprof-decode-steady-closeorder-20260707-221108/`

### 定位结论

- 目标 kernel：

```text
Cijk_Alik_Bljk_BBH_MT64x32x32_SE_AMAS3_BW_DTL0_BL1_DRB16_ALT_KME0_ETSP_EPS1_FL0_GRVW4_GSU1_ISA936_IU1_KME_GRCMn2_K1_KLA_LDL1_LRVW4_MAC_MMAC_BW1_MMAC_KM0_MMAC_KME1_NLCA1_NLCB1_OLDSR1_PGR1_PLR1_RK0_SU32_SUM0_SUS256_SVW4_TT8_4_TLM0_ULDSWM0_USFGRO0_USSB0_VAW2_VSn1_VW4_WG8_8_1_WGM8
```

- 来源判断：
  - `Cijk_...Tensile/MMAC...` 命名不是 Triton/Inductor 生成 kernel，也不是 vLLM attention custom op 名称。
  - `libtorch_hip.so` 链接 `libhipblaslt.so.0`、`libhipblas.so.2` 和 `librocblas.so.4`。
  - 目标命名模式存在于 `/opt/dtk-26.04-DCC2602-0317/lib/rocblas/library_gpu5/TensileLibrary_Type_BB_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx936.dat`；hipBLASLt 的同目录库更偏 bias/fused matmul 命名，未匹配该目标模式。
  - 因此当前证据支持：vLLM unquantized BF16 linear -> `torch.ops.vllm.rocm_unquantized_gemm` -> fallback `torch.nn.functional.linear` -> PyTorch ROCm BLAS -> rocBLAS/Tensile Cijk kernel。hipBLASLt 仍由 PyTorch 链接，但本目标 kernel 更像 rocBLAS Tensile 路径。
- 上层 vLLM 路径：
  - `vllm/model_executor/layers/linear.py` 的 `UnquantizedLinearMethod.apply()` 在 ROCm 上调用 `dispatch_unquantized_gemm()`。
  - `vllm/model_executor/layers/utils.py` 的 `dispatch_unquantized_gemm()` 返回 `rocm_unquantized_gemm`，实际实现是 `rocm_unquantized_gemm_impl()`。
  - Qwen3.5 模型路径在 `vllm/model_executor/models/qwen3_5.py` 和 `vllm/model_executor/models/qwen3_next.py`。
  - compile cache `computation_graph.py` 中共有 304 个 `torch.ops.vllm.rocm_unquantized_gemm`，对应 64 层每层若干 linear。
- 算子归属：
  - PMC 中目标 kernel 的 grid size 只有 `16384` 和 `34816`。
  - `16384` 等于 Qwen3.5 linear-attention `linear_attn.in_proj_qkvz` 输出宽度。
  - `34816` 等于所有层 MLP `mlp.gate_up_proj` 输出宽度。
  - 两类 grid 计数为 `12768:17024 = 48:64`，正好对应 48 个 `linear_attention` 层和 64 个 MLP 层。
  - 结论：目标 top Cijk/MMAC kernel 主要对应 `linear_attn.in_proj_qkvz` 与 `mlp.gate_up_proj` 的 unquantized BF16 GEMM，不是 `kernel_unified_attention_3d`，也不是 full-attention `qkv_proj/o_proj` 或 GDN core kernel 本身。
- PMC 复核：
  - CSV rows：29,792。
  - total target kernel time：约 11.541 s。
  - average：约 387.4 us；P50：约 483.7 us；P99：约 520.8 us。
  - L2 hit rate：约 1.4767%。
  - `SQ_LDS_BANK_CONFLICT / SQ_INSTS_LDS`：4.8。
  - `SQ_WAIT_INST_LDS / SQ_INSTS_LDS`：约 0.341。
  - scratch：0；VGPR 116；SGPR 112。
  - 判断保持不变：目标 kernel 更像 VMEM/L2 streaming read 与 LDS bank conflict/LDS wait 混合瓶颈；occupancy 可能受寄存器影响，但不能单独归因。

### 可控优化入口

- vLLM 入口：
  - `vllm/model_executor/layers/utils.py::rocm_unquantized_gemm_impl()` 已有三条选择：vLLM skinny GEMM、AITer Triton GEMM、fallback `torch.nn.functional.linear`。
  - 当前 top shape 没有进入 AITer Triton GEMM：`use_aiter_triton_gemm()` 的白名单只覆盖 2880/4096/512/640/128 等 shape，不覆盖 Qwen3.5 的 `K=5120, M=16384/34816`。
  - AITer 支持检查依赖 `on_gfx9()`；当前源码的 `on_gfx9()` 只包含 `gfx90a/gfx942/gfx950`，不含本机 trace 中的 `ISA936/gfx936`。AITer Triton config 目录只见 MI300X/MI350X A16W16 配置，未见 BW200/gfx936 配置。因此 AITer Triton GEMM 不是最小低风险首选。
  - vLLM skinny GEMM 当前也被 `on_gfx9()` gate 限制。`csrc/rocm/skinny_gemms.cu` 中 `wvSplitK`/`LLMM1` 是面向 `__HIP__GFX9__` 的小 batch GEMM kernel；如果只在 `rocm_unquantized_gemm_impl()` 内对 gfx936 目标 shape 放开 skinny 分支，可能替换 decode 阶段的小 `n` GEMM，避免走 rocBLAS Cijk。
- BLAS/Tensile 入口：
  - rocBLAS/Tensile solution 选择理论上影响该 Cijk kernel，但 PyTorch `F.linear` 路径没有在 vLLM 侧暴露 per-shape solution index。
  - 直接修改 `/opt/dtk` Tensile dat/hsaco、持久化替换系统库或评测环境外部依赖不适合作为竞赛实现方案。
  - `ROCBLAS_LAYER` 等日志变量可用于后续确认 API/solution，但不是性能优化手段，且会扰动性能。
- 不适合作为当前首选：
  - KV/PagedAttention：`kernel_unified_attention_3d` 在 trace 中约 1.231%，仍可作为后续验证候选，但不是当前 top priority。
  - 持久化低精度权重、请求级 FP8 权重副本、模型格式转换、scheduler 参数/语义变化、采样/benchmark 参数变化：全部不合规。
  - 直接重写 rocBLAS/Tensile MMAC kernel：收益上限存在，但开发和合规/维护风险高，不是最小实验。

### 最小实验候选

#### 候选 A：gfx936 上为目标 decode GEMM 放开 vLLM skinny GEMM

- 假设：当前 `linear_attn.in_proj_qkvz` 和 `mlp.gate_up_proj` 的 decode 小 batch BF16 GEMM 因 gfx936 未命中 vLLM skinny 分支而落到 rocBLAS Cijk；对 `n <= 4`、`K=5120`、`M in {16384, 34816}` 等目标 shape 放开 `wvSplitK`，可降低 TPOT 和提高 Output Tokens/s。
- 可能改动范围：仅限 `vllm/model_executor/layers/utils.py`，可新增局部 `on_gfx936` 判断或读取 `_GCN_ARCH` 后只影响 `rocm_unquantized_gemm_impl()` 的 skinny 分支；不改全局 `on_gfx9()`，避免误启 AITer/MoE/FP8 等其他 gfx9 路径。
- 合规风险：低到中。保持 BF16 权重、标准 linear 语义和输出接口；风险在自定义 kernel 数值/shape 覆盖、gfx936 编译宏、长上下文稳定性和 TPOT/TTFT 回归。
- 预期影响指标：主要影响 TPOT P99 和 Output Tokens/s；TTFT 可能小幅受益但不作为主要目标；完成率和精度必须不回归。
- 验证命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
pip install dist/vllm-*.whl --no-deps

cd /public/home/xdzs2026_c250/testdata
./start_vllm.sh
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.5-27B","messages":[{"role":"user","content":"ping"}],"temperature":0.0,"max_tokens":1}'
./run_throughput.sh all 10
./run_accuracy.sh hotpotqa 10
./run_accuracy.sh retrieval_multi_point 10
```

  - 若 trace 验证需要补充，可对目标 Cijk 重新跑短窗口 trace，确认 `Cijk_...MT64x32x32...` 占比下降并出现 `wvSplitK*` kernel；profile 结果只作诊断，不作收益结论。
- 回滚方式：还原 `vllm/model_executor/layers/utils.py` 对 skinny 分支的局部改动，重建并重装 wheel。

#### 候选 B：shape-targeted AITER/Triton A16W16 GEMM 探针

- 假设：AITer 的 `gemm_a16w16` Triton kernel 若能在 gfx936/BW200 上使用，可能替代 rocBLAS Cijk，改善目标 shape 的 L2/LDS 行为。
- 可能改动范围：只读 micro-probe 先确认 `/usr/local/lib/python3.10/dist-packages/aiter/ops/triton/gemm_a16w16.py` 是否能在 `M=1..4, N=16384/34816, K=5120` 运行；若能，再考虑在 `use_aiter_triton_gemm()` 增加目标 shape 白名单和 gfx936 支持。
- 合规风险：中。Triton kernel 仍是 BF16 linear 语义，原则上合规；但 AITer 当前支持 gate 和配置文件未显式覆盖 BW200/gfx936，强行放开可能引入 JIT、性能、数值或启动 TTFT 风险。
- 预期影响指标：若成功，主要影响 TPOT P99 和 Output Tokens/s；也可能增加首次编译/TTFT 风险。
- 验证命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
pip install dist/vllm-*.whl --no-deps

cd /public/home/xdzs2026_c250/testdata
./start_vllm.sh
./run_throughput.sh all 10
./run_accuracy.sh hotpotqa 10
./run_accuracy.sh retrieval_multi_point 10
```

  - 如果涉及 AITer JIT/配置，额外记录首次 curl 和第二次 curl 时间，避免把 lazy compile 推迟到评测首请求。
- 回滚方式：删除 shape 白名单/gfx936 AITer gate 改动，清理相关实验环境变量，重建并重装 wheel。

#### 候选 C：rocBLAS/Tensile solution 确认与非实现调优审计

- 假设：PyTorch fallback `F.linear` 通过 rocBLAS/Tensile 选择了当前 `MT64x32x32` solution；可能存在同库候选 solution 但 vLLM/PyTorch 层没有直接选择入口。
- 可能改动范围：profiling-only 或 microbench-only。使用 rocBLAS 日志变量确认 API、shape、solution，不改 vLLM 代码；只用于决定是否值得后续做 vLLM 侧替代 kernel。
- 合规风险：低，但不是直接优化。日志变量不可作为最终性能方案；不能修改系统 Tensile dat/hsaco 或依赖评测阶段外部库替换。
- 预期影响指标：无直接收益；降低误判风险。
- 验证命令：不跑正式 benchmark；如后续需要，仅在单独 profiling 线程运行最小 microbench 或短窗口 trace，并记录日志扰动。
- 回滚方式：取消 `ROCBLAS_LAYER` 等日志环境变量，删除 profiling 输出。

### 推荐第一个实现实验

- 推荐先做候选 A：在独立实现 worktree 中做 shape-targeted gfx936 skinny GEMM routing。
- 理由：
  - profile 证据最强，直接命中 33.194% 单 kernel / 57.894% GEMM 类热点中的最大 Cijk。
  - 改动可局限于一个 Python 分发函数，不改变模型权重、tokenizer、chat template、API、scheduler、benchmark 参数或推理语义。
  - 相比 AITer/Triton，候选 A 复用仓库已有 `csrc/rocm/skinny_gemms.cu` 和 `torch.ops._rocm_C.wvSplitK`，不引入新依赖。
  - 不建议改全局 `on_gfx9()`，否则会连带开启 AITer/FP8/MoE 等其它 gfx9 路径，风险过大。
- 第一版实现建议：
  - 仅当 `envs.VLLM_ROCM_USE_SKINNY_GEMM` 为 true、dtype 为 BF16/FP16、`n <= 4`、`k % 8 == 0`、`weight.is_contiguous()`、`bias is None`、且 `m`/`k` 命中 Qwen3.5 top shapes 时，对 gfx936 走 `ops.wvSplitK(weight, x_view, cu_count, bias)`。
  - 不处理 prefill `n > 4`，不触碰 MLP down、full-attention qkv/o 或 `in_proj_ba`，先验证最小收益与稳定性。

### 合规筛选

- 保留：kernel routing、已有 custom kernel 复用、非持久化算子级 BF16 GEMM 替换、profile/日志确认。
- 暂缓：AITER/Triton A16W16 shape 白名单、rocBLAS solution 深度调优、KV/PagedAttention。
- 排除：持久化量化权重、权重重排压缩或可复用低精度权重副本；scheduler 语义或锁定参数变化；模型结构/层跳过/early exit；benchmark 参数、tokenizer、chat template、served model/API 改动；修改系统 rocBLAS/Tensile 库作为提交依赖。

### 本次经验复盘

- 有效做法：用 grid size 和调用次数比把 Cijk 从“泛 GEMM 热点”进一步定位到 `linear_attn.in_proj_qkvz` 与 `mlp.gate_up_proj`，避免误投到 PagedAttention。
- 无效做法：只按 kernel 名中的 `Cijk/GEMM` 推断 MLP 或 attention projection；必须结合模型 config、compile cache 和 grid/call ratio。
- 新环境事实：gfx936/BW200 不在当前源码 `on_gfx9()` 白名单中；这会同时影响 vLLM skinny GEMM 和 AITer enablement。若后续只想验证 skinny GEMM，应避免扩大修改全局 `on_gfx9()`。
- 测试成本：本轮无服务/benchmark 成本；只读分析成本低。后续候选 A 属于 kernel/GEMM 高风险实现，验证应至少跑普通小改测试，若收益明显再补高风险三档和四类精度。
- 固化判断：本经验先保留在 EXP-001。它是一次重要定位，但还没有完成真实优化闭环；暂不更新长期 guide，也不更新个人 `vllm-competition-optimizer` skill。

## 2026-07-07 Candidate A 前置阻塞与回滚记录

- 背景：在只读方案后，曾按候选 A 做过一次极小实现探针，目标是在 gfx936 上对 `n <= 4`、`K=5120`、`M in {16384, 34816}`、`bias is None` 的 decode GEMM 走仓库已有 `wvSplitK` skinny GEMM，而不是 PyTorch fallback 的 rocBLAS/Tensile Cijk kernel。
- 当时改动范围：
  - `vllm/platforms/rocm.py`：临时增加 gfx936 判断。
  - `vllm/model_executor/layers/utils.py`：临时在 `rocm_unquantized_gemm_impl()` 中对目标 shape 放开 skinny GEMM routing。
- 构建安装：
  - `python3 -m py_compile vllm/platforms/rocm.py vllm/model_executor/layers/utils.py` 成功。
  - `python setup.py bdist_wheel` 成功。
  - 普通 `pip install dist/vllm-*.whl --no-deps` 因同版本可能跳过文件覆盖；随后使用 `python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps` 成功。
- 运行前阻塞：
  - 安装后的 wheel 中存在 `vllm/_C.abi3.so`，但不存在 `vllm/_rocm_C.abi3.so`。
  - 在 `/public/home/xdzs2026_c250/testdata` 中验证：`importlib.util.find_spec("vllm._rocm_C")` 为 `None`；`torch.ops._rocm_C` namespace 存在，但 `torch.ops._rocm_C.wvSplitK` 不存在。
  - `csrc/rocm/torch_bindings.cpp` 明确把 `LLMM1`、`wvSplitK`、`wvSplitKrc`、`wvSplitKQ` 和 ROCm paged attention 注册在 `TORCH_EXTENSION_NAME` 对应的 `_rocm_C` 扩展中。
  - `CMakeLists.txt` 在 HIP 下定义了 `_rocm_C` 目标，源码包括 `csrc/rocm/torch_bindings.cpp`、`csrc/rocm/skinny_gemms.cu`、`csrc/rocm/attention.cu`。
  - `setup.py` 的预编译 wheel 拷贝列表包含 `vllm/_rocm_C.abi3.so`，但实际 extension 注册处仍被注释：

```python
# if _is_hip():
#     ext_modules.append(CMakeExtension(name="vllm._rocm_C"))
```

  - 当前 `dist/vllm-0.18.1+das.dtk2604-cp310-cp310-linux_x86_64.whl` 只包含 `vllm/_C.abi3.so`、`vllm/_moe_C.abi3.so` 和 `vllm/cumem_allocator.abi3.so`，不包含 `_rocm_C`。
- 结论：候选 A 不能直接落地。只改 Python routing 会在目标 shape 上调用未注册的 `torch.ops._rocm_C.wvSplitK`，导致运行时失败。
- 回滚：
  - 已还原 `vllm/platforms/rocm.py` 和 `vllm/model_executor/layers/utils.py` 的临时实现改动。
  - 回滚后重新执行 `python setup.py bdist_wheel` 成功，并使用 `python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps` 安装恢复后的 wheel。
  - 当前这两个源码文件无 Candidate A diff；没有启动 vLLM 服务，没有运行 benchmark。
- 合规判断：
  - 已回滚的 Candidate A 不改变模型权重、tokenizer、chat template、API、benchmark 参数或 scheduler 语义；风险主要是 kernel routing 与数值/稳定性。
  - 在 `_rocm_C` 未注册前，任何依赖 `wvSplitK` 的 routing 都不可保留。

### 新的最小前置实验 B0：启用并验证 `_rocm_C` packaging

- 假设：当前 wheel 缺失 `_rocm_C` 只是 `setup.py` 没有把 CMake HIP target 注册到 `ext_modules`；最小改动是仅在 HIP 构建时启用 `CMakeExtension(name="vllm._rocm_C")`，先验证扩展能否构建、打包、安装和注册 `wvSplitK`。
- 可能改动范围：只改 `setup.py` 的 HIP extension 注册；不改 GEMM routing，不改 `on_gfx9()`，不改模型执行路径。
- 合规风险：低。B0 是构建产物完整性实验，不改变推理语义；但如果 `_rocm_C` 构建失败，需要先解决编译问题，不能安装旧 wheel 或继续做 Candidate A。
- 预期影响指标：
  - 直接指标：wheel 中出现 `vllm/_rocm_C.abi3.so`；安装后 `import vllm._rocm_C` 成功；`torch.ops._rocm_C.wvSplitK` 为 true。
  - 性能指标：B0 本身不声明吞吐/TPOT 收益；它只解除候选 A 的前置阻塞。
- 验证命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
python3 - <<'PY'
import glob, zipfile
for whl in glob.glob("dist/*.whl"):
    print("WHEEL", whl)
    with zipfile.ZipFile(whl) as z:
        print(any(n == "vllm/_rocm_C.abi3.so" for n in z.namelist()))
PY
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps

cd /public/home/xdzs2026_c250/testdata
python3 - <<'PY'
import importlib.util
import torch
import vllm._C
import vllm._rocm_C
print(importlib.util.find_spec("vllm._rocm_C"))
print(hasattr(torch.ops._rocm_C, "wvSplitK"))
PY
```

- 回滚方式：还原 `setup.py` 中 `_rocm_C` extension 注册改动，重新 `python setup.py bdist_wheel` 并 `python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps`。
- 推荐下一步：先请求明确授权执行 B0。若 B0 通过，再在独立实现轮次中重做候选 A 的 shape-targeted routing；若 B0 不通过，停止 Candidate A，改做 AITer/Triton probe 或 rocBLAS/Tensile solution 审计。

### 本次经验复盘

- 有效做法：在真正启动服务/benchmark 前，先检查 wheel 内容和 `torch.ops` 注册，提前发现 `wvSplitK` 不可用，避免把不可运行的 routing 带入服务验证。
- 无效做法：只因为源码中存在 `csrc/rocm/skinny_gemms.cu` 和 Python 里调用了 `ops.wvSplitK`，就假设当前 wheel 已经包含 `_rocm_C`。
- 新环境事实：当前本地 HIP wheel 没有打包 `_rocm_C`；`setup.py` 注释掉了 HIP extension 注册，而 CMake 侧目标仍存在。
- 测试成本：B0 只需要构建、安装和 Python op-registration 检查；无需启动 vLLM 服务或运行 benchmark。候选 A routing 才需要服务与吞吐/精度验证。
- 固化判断：本经验先保留在 EXP-001。它还不是完整优化闭环，暂不更新长期 guide，也不更新个人 `vllm-competition-optimizer` skill。
