# 实验：EXP-001 pre-optimization-decode-profiling

- 日期：2026-07-05
- 主协调线程：当前线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`main` / `99d6583`
- 优化方向：pre-optimization-decode-profiling
- 风险等级：profiling-only
- 改动摘要：无源码改动；完成任务准入、候选路径映射、hipprof 环境修复验证、wheel 安装修复、多次服务 profile 启动尝试，以及普通 ready 服务后的 attach/session 可行性检查；未采到 decode 稳态 trace。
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

- 停止服务方式：测试结束后在 hipprof 包住的服务终端按 `Ctrl-C`，等待 hipprof flush/export 完成；若服务无响应，先记录日志和 `hy-smi`，再按服务 PID 定点终止，不删除输出目录。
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
- 下一步方向：先定位为什么 `hipprof --trace-off --session --start` 返回 0 但 `.db` 无有效 trace event。优先用极小 HIP 示例或短命令验证当前 DTK hipprof session 动态开关是否可用，再回到 vLLM；或使用 hipprof 支持的 HIPTX/HIP trace 组合、`--show-nodes` 在服务运行期确认 session 管理节点。若 hipprof session 仍不可用，再评估 `rocprofv2 --trace-period`、ROCTX/HIPTX 标注或其他支持 fork 子进程和延迟窗口的 ROCm 工具。仍不得修改服务接口、benchmark 参数或 scheduler 语义。

## 性能结果

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 7.68 | 4354.08 ms | 70.22 ms | 1/1 | 96% service ready / workload 日志峰值 KV cache usage 9.3% | `hipprof --trace-off --follow-fork --session` 短窗口跑通，但无有效 trace event |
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
- 是否需要继续 profiling：是。`hipprof --hip-trace --trace-off --session` 能包住服务并动态 start/stop/flush，但本轮两次短窗口都没有产生有效 trace event；下一步应先验证 hipprof session 动态开关对 fork 子进程和 HIP workload 的有效性，再继续 vLLM 采集。
- 是否成功采到 decode 稳态：否。`4-8K 1` workload 成功完成，但 `kernel.csv`、`hiptrace.csv`、timeline 均未生成，`.db` 只有 `CONFIG`、`STR_TABLE`，`hipprof --db` 报 `has not valid trace data`。
- 热点 kernel/API：无可报告热点；没有 trace 证据时不能把瓶颈归因到 KV Cache/PagedAttention、RoPE+KV Cache fusion 或 Python launch overhead。已确认的环境事实是 decoder attention backend 为 `TRITON_ATTN`，不是 AITER attention path。
- 是否建议 PMC：不建议。PMC 必须先由 trace 选出目标 kernel；当前没有热点 kernel 名称，盲跑 PMC 不合规也难以解释。
- 下一步 ROCm 采集方向：先用极小 HIP 示例或短命令验证 `hipprof --trace-off --session --start/--stop/--flush` 是否能导出有效 `kernel.csv`/`hiptrace.csv`；确认工具链后再回到 vLLM。若 hipprof session 仍不可用，再评估 `rocprofv2 --trace-period`、ROCTX/HIPTX 标注或其他支持延迟窗口和 fork 子进程的 ROCm 工具。
- 已知风险：`hipprof --trace-off --session` 仍会扰动服务启动和权重加载，本地观测 ready 约 383-408 秒；本轮最小 workload 指标受 profiling 环境影响，只作链路与诊断记录，不作为优化收益结论。
- 回滚方式：删除 EXP-001 记录和后续 `/public/home/xdzs2026_c250/profiles/EXP-001` profiling 输出即可。

## 经验复盘

- 有效做法：先验证 wheel 安装和 `vllm._C`，并在非源码目录验证 installed wheel；避免用源码路径或临时 wrapper 启动服务；`hipprof --hip-trace --trace-off --session` 包启动可接受，后续可作为默认 profiling 启动方式；ready 后做两次相同 `max_tokens=1` curl 能区分首请求 warmup 和 warm 状态。
- 无效做法：直接用 hipprof 包住 `./start_vllm.sh` 从进程启动开始 trace，会把权重加载放大到不可接受；临时 `PYTHONPATH` wrapper 会绕开 wheel 安装并导致 compiled op 缺失；`hipprof --session-client` 不能 attach 到未由 `hipprof --session` 启动的普通 ready 服务。
- 踩坑：普通 `pip install dist/vllm-*.whl --no-deps` 因同版本元数据安装跳过，实际没有恢复 console script；需要 `--force-reinstall --no-deps` 才把 wheel 文件安装到当前环境。另一个新踩坑是在仓库根目录验证 `import vllm._C` 会导入源码树并失败，应该切到 `/public/home/xdzs2026_c250/testdata` 等非源码目录验证。
- 环境事实：当前服务日志显示 decoder attention backend 为 `TRITON_ATTN`，不是 AITER attention；用户新增 `--load-format runai_streamer` 后，普通启动可完成并通过 curl；本轮普通启动模型加载 198.2 秒、torch.compile 11.99 秒、warmup/profile 58.19 秒、ready 约 321 秒；首个 curl 18.09 秒，第二个 curl 0.13 秒。`hipprof --trace-off --session` 包启动但不开 trace 时，ready 约 393 秒，模型加载 257.2 秒，仍有约 72 秒启动扰动。
- 测试成本：未运行 throughput/accuracy；attempt4 和 attempt5 分别占用约数分钟和十余分钟启动时间；普通启动验证占用约 6 分钟并已成功；trace-off hipprof 包启动耗时约 6.5 分钟；本轮未产生可用 trace 或 PMC 输出。
- 下一步建议：后续采集 hipprof 数据时，默认用 trace-off session 包启动服务；启动阶段按 2 分钟左右的低频率查看日志，ready 后完成两次 warm curl，再只对一个最小 workload 打开短 trace 窗口。优化方向仍应等 decode trace/PMC 证据后再定。
- 固化判断：本次经验已更新到 EXP-001、`hipprof-profiling-guide.md` 和 `build-and-test-runbook.md`；尚未完成真实优化闭环，不达到更新个人 skill 的门槛。

### 本轮新增复盘

- 有效做法：第二次加 `--follow-fork` 后仍只跑同一个最小 workload，避免在无有效 trace 时继续扩大到 `16-32K 1`；用户中断后先检查 trace control 日志，确认 workload 已结束且 trace 已 stop/flush，再停止服务。
- 无效做法：仅靠 `hipprof --session-client --start` 返回 0 不能证明采到了 trace；必须检查导出的 CSV/timeline 或 SQLite event 表。
- 踩坑：`hipprof --db ... --group-stream` 对无有效 trace 的 DB 只报 warning 并 finish，不会生成 `kernel.csv` / `hiptrace.csv`；后处理不能替代真实采集成功。
- 环境事实：即使加 `--follow-fork`，当前 hipprof session 短窗口仍未记录 vLLM decode HIP trace；服务端日志显示 `TRITON_ATTN`，所以 AITER attention path 不是当前实际路径。
- 测试成本更新：本轮新增两次 trace-off 服务启动和两次 `4-8K 1` workload；成功得到 benchmark 指标，但未得到可用 trace 或 PMC 入口。
- 下一步建议：先验证 hipprof session 工具链本身，再回到 vLLM；优化方向仍应等 decode trace/PMC 证据后再定。
- 固化判断：本轮经验先进入 EXP-001，不更新长期指南或个人 skill；尚未完成真实优化闭环，不达到更新个人 skill 的门槛。
