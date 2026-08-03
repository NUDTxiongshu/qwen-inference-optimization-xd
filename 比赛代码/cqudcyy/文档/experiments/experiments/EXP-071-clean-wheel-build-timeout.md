# 实验：EXP-071 clean wheel rebuild timeout

- 日期：2026-07-10
- 风险等级：environment validation
- 目标：在不存在全局 `vllm` 安装包的当前环境中，从已回滚 direct-rocBLAS 源码重建并重新安装默认 wheel，为新的服务基线与 trace 清除 prototype/stale-wheel 风险。

## 前置检查

- 从 `/tmp` 导入 `vllm` 和 `pip show vllm` 都失败，说明当前 Python 未安装 vLLM；源码树内 import 不能代表 installed wheel。
- 当前 `dist/vllm-0.18.1+das.dtk2604-cp310-cp310-linux_x86_64.whl` 经只读审计不含 `rocblas_bf16_tn_gemm`/`rocblas_direct_gemm` runtime symbol。
- 运行前 DCU 空闲且无 vLLM/EngineCore/benchmark/profiler 残留。

## 停止点

执行 `python setup.py bdist_wheel` 后停在 setuptools `build_py/egg_info` 阶段：已写入 `PKG-INFO`、entry points、requirements 和 top-level names，但超过 14 分钟没有 compiler child、日志推进或 wheel 时间戳更新。进程仍有 CPU 活动而无明确异常，故发送 `SIGTERM` 结束本轮，而非把它误记为成功。

日志：

```text
.codex/competition-guides/experiments/validation-logs/EXP-070-clean-baseline-20260710/build.log
```

## 结论

- 未执行 `pip install`、`/tmp` import、服务启动、throughput 或 accuracy。
- 不使用旧 wheel 绕过本轮 build-timeout；服务级 baseline 和 attention trace 必须等待一次成功的默认 wheel rebuild/install 后再执行。
- 下一次环境修复先定位 `setup.py` 在 egg_info 之后的停滞原因，成功构建是硬 gate。
