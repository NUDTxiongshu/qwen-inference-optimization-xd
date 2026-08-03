# 实验：EXP-035 blas-backend-preference-probe

- 日期：2026-07-08
- 主协调线程：当前线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行离线 microbench
- 分支或提交：`28d67d4` 后的实验层
- 优化方向：PyTorch ROCm BLAS backend preference for target GEMMs
- 风险等级：profiling-only / offline microbench
- 改动摘要：无源码改动；用随机 BF16 张量测试 `torch.backends.cuda.preferred_blas_library()` 的 `default`、`hipblas`、`hipblaslt`、`ck` 对目标 GEMM shape 的影响，并分别覆盖 TunableOp disabled/enabled 两种环境。
- 关键代码路径：PyTorch BF16 GEMM / rocBLAS / hipBLASLt / TunableOp；候选服务环境为 `/public/home/xdzs2026_c250/testdata/start_vllm.sh`。
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未进入服务路径，仅做随机张量 microbench。
- 是否使用 custom kernel：否。
- 是否使用自定义环境变量：对比使用：
  - `PYTORCH_TUNABLEOP_ENABLED=0`
  - `PYTORCH_TUNABLEOP_ENABLED=1`
  - `PYTORCH_TUNABLEOP_TUNING=0`
  - `PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv`
  - `HIP_VISIBLE_DEVICES=0`
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

PyTorch ROCm 文档显示 `preferred_blas_library()` 可在 hipBLAS、hipBLASLt、CK/default 之间切换，且 TunableOp 可在 rocBLAS/hipBLASLt solution 中选择。EXP-029/030/032 表明 GEMM 仍是最大热点，因此本轮验证是否存在简单运行时环境变量或 backend preference 可改善目标 small-N BF16 GEMM。

## 命令与日志

日志：

```text
/public/home/xdzs2026_c250/profiles/EXP-035-blas-backend-preference-probe/tunable_0.log
/public/home/xdzs2026_c250/profiles/EXP-035-blas-backend-preference-probe/tunable_1.log
```

命令形态：

```bash
cd /public/home/xdzs2026_c250/testdata
for tun in 0 1; do
  # set PYTORCH_TUNABLEOP_ENABLED and current CSV when tun=1
  HIP_VISIBLE_DEVICES=0 python3 - <<'PY'
import torch
for backend in ["default", "hipblas", "hipblaslt", "ck"]:
    torch.backends.cuda.preferred_blas_library(backend)
    # benchmark target BF16 linear shapes with torch.cuda.Event
PY
done
```

本地只读事实：

- `torch.backends.cuda.preferred_blas_library()` initial value 为 `_BlasBackend.Cublas`，即 hipBLAS/rocBLAS alias。
- PyTorch 文档仍用历史环境变量名 `TORCH_BLAS_PREFER_CUBLASLT=1` 表示偏好 cuBLASLt/hipBLASLt。
- `/opt/dtk-26.04-DCC2602-0317/lib/hipblaslt/library_bw/Kernels.so-000-gfx936.hsaco` 存在，hipBLASLt 具备 gfx936 库文件。
- CK backend 设置失败：当前架构或 PyTorch build 不支持 CK GEMM。

## 关键结果

TunableOp disabled：

| Backend | lm_head `(1,5120,248320)` | in_proj N2 `(2,5120,16384)` | gate_up N2 `(2,5120,34816)` | down N1 `(1,17408,5120)` |
| --- | ---: | ---: | ---: | ---: |
| hipBLAS | 1.9494 ms | 0.1758 ms | 0.3229 ms | 0.1930 ms |
| hipBLASLt | 3.2365 ms | 0.2771 ms | 0.5125 ms | 0.5066 ms |

TunableOp enabled with current CSV:

| Backend preference | lm_head `(1,5120,248320)` | in_proj N1 `(1,5120,16384)` | in_proj N2 `(2,5120,16384)` | gate_up N2 `(2,5120,34816)` | down N1 `(1,17408,5120)` |
| --- | ---: | ---: | ---: | ---: | ---: |
| initial hipBLAS/default service-like path | about 1.95 ms from EXP-034 | about 0.17 ms from EXP-033/035 | about 0.17 ms | about 0.32 ms | about 0.19 ms |
| forced hipBLASLt | 3.2466 ms | 0.1723 ms | 0.2766 ms | 0.5136 ms | 0.5074 ms |
| forced hipBLAS | 1.9549 ms | 0.1956 ms mean / 0.1714 ms median | 0.1748 ms | 0.3369 ms mean / 0.3206 ms median | 0.1918 ms |

CK:

```text
RuntimeError: Cannot set preferred blas backend to CK since architecture supported for CK: 0, PyTorch built with CK GEMM support: 0
```

## 结论

- 是否建议改代码或服务环境：否。
- 不要在服务中设置 `TORCH_BLAS_PREFER_CUBLASLT=1` 或强制 hipBLASLt。它会显著回归 `lm_head`、N=2 large projection 和 down-projection shapes。
- CK backend 当前不可用，不是可行路线。
- 当前服务保持 TunableOp CSV +默认初始 hipBLAS preference 更合理；继续 BLAS backend preference 不具备收益证据。
- 回滚方式：无源码改动；删除 `/public/home/xdzs2026_c250/profiles/EXP-035-blas-backend-preference-probe/` 可清理日志。

## 经验复盘

- 有效做法：同一脚本内先读 PyTorch backend API，再按 target shape 做 backend preference A/B，避免把 hipBLASLt 库文件存在误判为收益。
- 无效做法：强制 hipBLASLt 或 CK；本机 BW/gfx936 上 hipBLASLt 对若干关键 small-N shape 明显慢。
- 踩坑：`preferred_blas_library("default")` 的返回值显示为 `Cublaslt`，不等同于服务初始状态；服务真实初始 preference 是 `Cublas`，应以进程启动后未调用 setter 的状态为准。
- 环境事实：PyTorch 2.10.0 的 BLAS preference API 可用，但 CK backend 不支持当前架构/build。
- 测试成本：两个短 Python 进程，约 44 秒；无服务启动、无构建、无 accuracy。
- 下一步建议：不要继续尝试全局 BLAS preference；如果继续 GEMM，只能走更细的 custom kernel 或 graph attribution 路线。
- 固化判断：进实验记录并更新索引；暂不更新长期 guide 或 skill。
