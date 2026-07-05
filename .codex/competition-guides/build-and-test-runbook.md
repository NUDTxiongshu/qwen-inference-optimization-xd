# 编译与测试运行手册

本文只指导 agent 在本地完成 vLLM 编译、安装、服务启动和分层测试。默认模型、测试数据和脚本已经准备好，不包含平台操作、下载流程或截图说明。

## 编译与安装

源码改动后必须重新构建 wheel，并安装新生成的包后再启动服务或运行测试。

```bash
cd /public/home/{用户名}/vllm_cscc
python setup.py bdist_wheel
pip install dist/vllm-*.whl --no-deps
```

执行要求：

- 如果当前工作目录就是仓库根目录，可以用当前真实路径替代 `/public/home/{用户名}/vllm_cscc`。
- `python setup.py bdist_wheel` 失败时停止，不要继续安装旧 wheel 或运行性能测试。
- `pip install dist/vllm-*.whl --no-deps` 失败时停止，先修复安装问题。
- 改了 kernel、调度、算子融合、编译参数、Python 热路径后，都要重新构建并安装 wheel。
- 容器重启后需要重新编译和安装，再启动服务。

### `build_vllm.sh`

如果编译 vLLM 时需要必要环境变量，可以在用户仓库根目录放置：

```text
build_vllm.sh
```

评测脚本会执行该脚本。Agent 添加该文件时必须：

- 只设置构建所需环境变量或构建前置步骤。
- 在文件注释或配套说明中写明每个自定义变量的用途。
- 不在脚本中下载依赖、绕过评测流程或改变运行时模型语义。

## 服务启动与连通性检查

测试脚本默认通过本地 OpenAI 兼容接口访问服务。服务终端必须保持运行。

```bash
cd /public/home/{用户名}/testdata
chmod +x *.sh
./start_vllm.sh
```

另开终端检查服务是否可用：

```bash
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.5-27B",
    "messages": [
      {"role": "user", "content": "你好，简单回复一句话。"}
    ],
    "temperature": 0.0,
    "max_tokens": 64
  }'
```

执行要求：

- 首次服务启动可能较久，等待服务完成模型加载后再运行测试。
- curl 无响应、返回错误或端口不可达时，不要继续跑吞吐或精度测试。
- 关闭服务终端、关闭容器或服务异常退出后，必须重新执行 `./start_vllm.sh`。
- 测试前可用 `hy-smi` 检查 DCU 状态，确认没有残留异常进程占用资源。

### `serve_args.txt`

只要不是第三方工具，也不属于赛题禁止的修改，可以为 `vllm serve` 增加自定义启动参数。参数文件放在 vLLM 源码主仓库根目录，命名为：

```text
serve_args.txt
```

格式要求：

- 每行放一组需要追加的参数。
- 参数和值写在同一行。
- 示例格式：

```text
--A B
--kv-transfer-config path_or_value
```

Agent 使用规则：

- 只能放合规的 `vllm serve` 启动参数。
- 不要用它修改采样语义、模型语义、服务接口、benchmark 统计或赛题禁止项。
- 修改 prefix caching 相关参数是允许的，例如添加：

```text
--no-enable-prefix-caching
```

## 推荐测试分层

不要每次改动都全量测试。按改动风险选择最小足够测试集。

### 1. 冒烟测试

适用场景：每次重新安装 wheel 后，或只想确认服务链路可用。

```bash
cd /public/home/{用户名}/testdata
./run_throughput.sh all 1
./run_accuracy.sh hotpotqa 1
```

同时执行一次 curl 连通性检查。冒烟测试只判断服务、脚本和基本输出是否正常，不用于评价优化效果。

### 2. 普通小改测试

适用场景：Python 路径、小范围调度元数据、日志、非核心内存路径等低风险改动。

```bash
cd /public/home/{用户名}/testdata
./run_throughput.sh all 10
./run_accuracy.sh hotpotqa 10
./run_accuracy.sh retrieval_multi_point 10
```

关注三档吞吐趋势、TTFT P99、TPOT P99、请求完成率，以及问答和检索精度是否异常。

### 3. 高风险改动测试

适用场景：KV Cache、PagedAttention、Attention kernel、Linear kernel、低精度计算、显存管理、算子融合、编译参数等改动。

```bash
cd /public/home/{用户名}/testdata
./run_throughput.sh 4-8K 10
./run_throughput.sh 8-16K 20
./run_throughput.sh 16-32K 15

./run_accuracy.sh hotpotqa 10
./run_accuracy.sh gov_report 10
./run_accuracy.sh retrieval_multi_point 10
./run_accuracy.sh aggregation_keyword_aggregation 10
```

必须同时看性能和精度。若吞吐提升伴随 TTFT P99、TPOT P99、完成率或任一精度任务明显回归，先定位原因，不要继续叠加新优化。

### 4. 阶段性全量测试

适用场景：准备提交、合并多项优化、修改核心 kernel 或需要建立本地 baseline。

```bash
cd /public/home/{用户名}/testdata
./run_throughput.sh
./run_accuracy.sh
```

全量测试耗时长，只在阶段性节点运行。结果只作为本地调试 baseline，最终成绩以官方评测机和官方 baseline 为准。

## 长时间测试操作规范

长测的目标是避免测试因为终端关闭、服务退出、日志丢失或资源状态不明而失效。

### 推荐方式：tmux 或 screen

服务和测试分别放在不同会话或窗口中运行。

```bash
tmux new -s vllm-service
cd /public/home/{用户名}/testdata
./start_vllm.sh
```

另开测试会话：

```bash
tmux new -s vllm-test
cd /public/home/{用户名}/testdata
./run_throughput.sh all 10 2>&1 | tee throughput_all_10.log
```

如果系统没有 `tmux`，可使用 `screen` 达到同样目的。

### 备选方式：后台运行并保存日志

无法使用会话工具时，必须重定向日志并记录 PID。

```bash
cd /public/home/{用户名}/testdata
nohup ./run_throughput.sh all 10 > throughput_all_10.log 2>&1 &
echo $! > throughput_all_10.pid
```

查看日志：

```bash
tail -f throughput_all_10.log
```

精度测试日志可额外查看：

```bash
tail -f accuracy_debug/opencompass_run.log
```

### 长测前检查

每次长测前记录：

- 当前源码版本或改动摘要。
- 已执行的构建安装命令和是否成功。
- 服务启动时间与服务日志位置。
- 测试命令、开始时间、日志文件路径。
- DCU 状态、可用磁盘空间、是否存在旧测试进程。

建议检查命令：

```bash
hy-smi
df -h /public/home
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.5-27B","messages":[{"role":"user","content":"ping"}],"temperature":0.0,"max_tokens":1}'
```

### 长测期间不要做的事

- 不要关闭服务终端或测试终端。
- 不要重启容器。
- 不要在同一个服务实例上并发运行多个会互相干扰的吞吐或精度测试。
- 不要在测试进行中重新安装 wheel。
- 不要删除 `accuracy_debug`、输出目录或当前测试日志。

## 异常处理顺序

测试异常时先保存现场，再定位问题：

1. 保存服务日志、测试日志、命令、开始时间和最近一次源码改动摘要。
2. 检查服务是否仍在监听 `127.0.0.1:8001`。
3. 用 curl 重新做最小请求，判断 API 是否可用。
4. 用 `hy-smi` 检查 DCU 是否有异常进程、OOM 或资源占用。
5. 确认最近一次 `python setup.py bdist_wheel` 和 `pip install dist/vllm-*.whl --no-deps` 是否成功。
6. 若服务已退出，重启 `./start_vllm.sh` 后先跑冒烟测试，再恢复更大规模测试。
