# 实验：EXP-004 aiter-triton-a16w16-gfx936-probe

- 日期：2026-07-08
- 主协调线程：当前线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`main` / `99d6583`，工作区包含既有未提交文档与版本文件改动，以及 EXP-002 的 `setup.py` packaging 改动
- 优化方向：Candidate A 失败后的 AITer/Triton A16W16 shape/readiness probe
- 风险等级：profiling-only / readiness probe；未启用 runtime routing
- 改动摘要：无源码改动；只读检查 vLLM AITer gate、installed AITer/Triton package、A16W16 config availability
- 关键代码路径：`vllm/_aiter_ops.py`，`vllm/model_executor/layers/utils.py`，`/usr/local/lib/python3.10/dist-packages/aiter/ops/triton/gemm_a16w16.py`
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。
- 是否使用 custom kernel：未调用 AITer GEMM kernel；只做 readiness/config probe
- 是否使用自定义环境变量：仅在 probe 命令中临时设置 `LD_LIBRARY_PATH=/public/home/xdzs2026_c250/profiles/EXP-004/libprobe:$LD_LIBRARY_PATH` 以验证 Triton library resolution；未写入服务脚本或提交运行时配置
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否

## 命令与日志

- package availability：

```bash
cd /public/home/xdzs2026_c250/testdata
python3 - <<'PY'
import importlib.util
mods = ['aiter', 'aiter.ops.triton.gemm_a16w16', 'triton']
for mod in mods:
    spec = importlib.util.find_spec(mod)
    print(mod, spec.origin if spec else None)
PY
```

  - 结果：`aiter`、`aiter.ops.triton.gemm_a16w16`、`triton` 均已安装。

- vLLM AITer gate：

```bash
cd /public/home/xdzs2026_c250/testdata
python3 - <<'PY'
from vllm._aiter_ops import is_aiter_found, is_aiter_found_and_supported, rocm_aiter_ops
print('found', is_aiter_found())
print('supported', is_aiter_found_and_supported())
print('is_enabled', rocm_aiter_ops.is_enabled())
print('is_triton_gemm_enabled', rocm_aiter_ops.is_triton_gemm_enabled())
PY
```

  - 结果：`found True`，`supported False`，`is_enabled None`，`is_triton_gemm_enabled None`。原因是 `is_aiter_found_and_supported()` 要求 ROCm + AITer + `on_gfx9()`，而本机 `_GCN_ARCH` 为 `gfx936` 且 `on_gfx9()` 为 false。

- 首次 Triton arch probe：

```bash
cd /public/home/xdzs2026_c250/testdata
python3 - <<'PY'
import aiter.ops.triton.utils.arch_info as arch_info
from aiter.ops.triton.utils.core import AITER_TRITON_CONFIGS_PATH
print('device', arch_info.get_device())
print('configs', AITER_TRITON_CONFIGS_PATH)
PY
```

  - 结果：失败，`RuntimeError: cannot get address for 'hipGetDeviceProperties' from libamdhip64.so`。
  - 环境解释：当前 `LD_LIBRARY_PATH` 优先包含 `/opt/dtk/hip/lib` 和 `/opt/dtk/lib`，其中 `libamdhip64.so` symlink 指向 `libgalaxyhip.so`。Triton AMD driver 对该 resolution 不满意。

- 临时 library resolution probe：

```bash
mkdir -p /public/home/xdzs2026_c250/profiles/EXP-004/libprobe
ln -sf /opt/dtk/lib/libamdhip64.so.6 /public/home/xdzs2026_c250/profiles/EXP-004/libprobe/libamdhip64.so
cd /public/home/xdzs2026_c250/testdata
LD_LIBRARY_PATH=/public/home/xdzs2026_c250/profiles/EXP-004/libprobe:$LD_LIBRARY_PATH python3 - <<'PY'
import aiter.ops.triton.utils.arch_info as arch_info
from aiter.ops.triton.utils.core import AITER_TRITON_CONFIGS_PATH
print('device', arch_info.get_device())
print('configs', AITER_TRITON_CONFIGS_PATH)
PY
```

  - 结果：成功解析 `device BW200`，configs path 为 `/usr/local/lib/python3.10/dist-packages/aiter/ops/triton/configs`。

- A16W16 config availability：

```bash
find /usr/local/lib/python3.10/dist-packages/aiter/ops/triton/configs/gemm \
  -maxdepth 1 -type f | sed 's#.*/##' | sort
LD_LIBRARY_PATH=/public/home/xdzs2026_c250/profiles/EXP-004/libprobe:$LD_LIBRARY_PATH python3 - <<'PY'
from aiter.ops.triton.gemm_a16w16 import _get_config
try:
    print(_get_config(1, 16384, 5120))
except Exception as e:
    print(type(e).__name__, e)
PY
```

  - 结果：AITer ships `MI300X-*` and `MI350X-*` A16W16 GEMM configs, but no `BW200-GEMM-A16W16.json`; `_get_config(1, 16384, 5120)` fails with `FileNotFoundError: .../BW200-GEMM-A16W16.json`。

- 服务启动命令：未运行。
- 测试命令：未运行 throughput 或 accuracy；未启用 AITer routing。
- 日志路径：临时 probe symlink under `/public/home/xdzs2026_c250/profiles/EXP-004/libprobe`; no service logs.

## 性能结果

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k |  |  |  |  |  | AITer/Triton route unsupported，未跑服务 benchmark |
| 8k-16k |  |  |  |  |  | AITer/Triton route unsupported，未跑服务 benchmark |
| 16k-32k |  |  |  |  |  | AITer/Triton route unsupported，未跑服务 benchmark |

## 精度结果

| 任务类别 | Baseline | 当前方案 | Delta | 精度系数 |
| --- | ---: | ---: | ---: | ---: |
| 问答 |  |  |  |  |
| 摘要 |  |  |  |  |
| 检索 |  |  |  |  |
| 聚合 |  |  |  |  |

## 结论

- 是否建议合并：不涉及合并；不建议为 `gfx936` 强行启用 AITer/Triton A16W16 routing。
- 是否需要继续 profiling：不需要继续该 AITer A16W16 route；vLLM gate 和 AITer config 均显示当前平台未支持。
- 已知风险：通过临时 `LD_LIBRARY_PATH` 可以让 Triton识别设备为 `BW200`，但这不是可提交的优化路线；强行复用 MI300X/MI350X configs 到 BW200/gfx936 属于未经验证的 kernel tuning，容易导致错误结果或性能回退。
- 回滚方式：无源码改动；删除 `/public/home/xdzs2026_c250/profiles/EXP-004/libprobe` 即可清理临时 probe symlink。

## 经验复盘

- 有效做法：先检查 vLLM support gate 和 AITer config 文件，再决定是否运行 target shape kernel；避免把 unsupported AITer path带入服务。
- 无效做法：不要把 AITer package import 成功等同于目标 ASIC/kernel/shape 可用。
- 踩坑：Triton AMD driver 对当前 `libamdhip64.so -> libgalaxyhip.so` resolution 失败；临时指向 `libamdhip64.so.6` 可继续只读探测，但不应直接成为服务运行依赖。
- 环境事实：AITer maps `gfx936` to `BW200`，但 installed A16W16 GEMM configs只有 MI300X/MI350X；vLLM 的 `rocm_aiter_ops.is_triton_gemm_enabled()` 在本机返回 `None`。
- 测试成本：只读/import probe 合计约 1 分钟；未占用长时间 DCU 服务。
- 下一步建议：转向 rocBLAS/Tensile solution 只读审计，确认是否存在可控 solution 选择入口；若无安全入口，回到 EXP-001 trace 的其他真实 top kernels。
- 固化判断：本次经验保留在实验记录即可；如果后续需要使用 Triton，再将 `libamdhip64.so` resolution 写入专项环境文档。尚未达到更新个人 skill 的门槛。
