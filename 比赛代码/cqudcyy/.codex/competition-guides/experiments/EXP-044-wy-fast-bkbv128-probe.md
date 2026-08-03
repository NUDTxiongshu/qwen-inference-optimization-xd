# 实验：EXP-044 wy_fast recompute_w_u_fwd BK/BV 128 probe

- 日期：2026-07-08
- 主协调线程：当前线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行
- 分支或提交：`28d67d4` 工作树，保留既有候选改动基础上做临时参数探测
- 优化方向：FLA / GDN `recompute_w_u_fwd_kernel` tile 参数
- 风险等级：低风险参数探测，服务验证后已拒绝
- 改动摘要：临时将 `vllm/model_executor/layers/fla/ops/wy_fast.py` 中 `recompute_w_u_fwd()` 的 `BK/BV` 从 `64/64` 改为 `128/128`；服务验证无收益后已恢复 `64/64` 并重新构建安装。
- 关键代码路径：
  - `vllm/model_executor/layers/fla/ops/wy_fast.py`
- 合规判断：只调整单个 Triton kernel launch tile 参数，不修改模型权重、tokenizer、chat template、OpenAI API、评测脚本、锁定参数、scheduler 语义、输出采样语义或 benchmark 统计口径；不引入 speculative decoding、剪枝、样本过滤、预缓存或持久化低精度权重。
- 是否使用 custom kernel：否；使用现有 Triton kernel。
- 是否使用自定义环境变量：沿用当前保留候选 TunableOp 运行环境。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 命令与日志

- 构建命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python setup.py bdist_wheel
```

- 安装命令：

```bash
cd /public/home/xdzs2026_c250/vllm_cscc
python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps
```

- 候选构建日志：`/tmp/vllm_cscc_build_exp044_wy_bk128_20260708T...log`
- 候选安装日志：`/tmp/vllm_cscc_install_exp044_wy_bk128_20260708T...log`
- 回滚构建日志：`/tmp/vllm_cscc_build_exp044_revert_20260708T195542Z.log`
- 回滚安装日志：`/tmp/vllm_cscc_install_exp044_revert_20260708T195542Z.log`
- 服务启动命令：

```bash
cd /public/home/xdzs2026_c250/testdata
chmod +x *.sh
./start_vllm.sh
```

- 测试命令：

```bash
cd /public/home/xdzs2026_c250/testdata
./run_throughput.sh all 1
./run_throughput.sh all 10
```

- 日志路径：`/public/home/xdzs2026_c250/profiles/EXP-044-wy-bk128-20260708T193212Z`
- 回滚验证：

```bash
cd /tmp
python3 - <<'PY'
import inspect
from vllm.model_executor.layers.fla.ops import wy_fast
src = inspect.getsource(wy_fast.recompute_w_u_fwd)
print('installed_has_BK_128', 'BK = 128' in src)
print('installed_has_BV_128', 'BV = 128' in src)
print('installed_has_BK_64', 'BK = 64' in src)
print('installed_has_BV_64', 'BV = 64' in src)
PY
```

回滚后结果：`installed_has_BK_128=False`、`installed_has_BV_128=False`、`installed_has_BK_64=True`、`installed_has_BV_64=True`。

## 离线 microbench

真实 GDN shape 来自当前模型配置：`Hg=16`、`H=48`、`K=128`、`V=128`、`BT=64`、BF16，varlen `cu_seqlens`。

- `{BK,BV} in {32,64,128}` 的组合在 `T=1024` 下与默认输出一致：`dw=0`、`du=0`。
- `T=4096`：默认 `64/64` 为 `0.2804 ms`，`128/128` 为 `0.2337 ms`，ratio `0.833`。
- `T=8192`：默认 `64/64` 为 `0.6058 ms`，`128/128` 为 `0.5303 ms`，ratio `0.875`。
- `T=16384`：默认 `64/64` 为 `1.2457 ms`，`128/128` 为 `1.1068 ms`，ratio `0.888`。

## 性能结果

`all 1`：

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 12.72 | 1853.02 ms | 46.70 ms | 1/1 |  | 与 EXP-038/保留候选基本持平 |
| 8k-16k | 10.27 | 3748.73 ms | 47.89 ms | 1/1 |  | 噪声级差异 |
| 16k-32k | 2.80 | 6133.60 ms | 48.75 ms | 1/1 |  | 基本持平 |

`all 10`：

| 输入长度档 | Output Tokens/s | TTFT P99 | TPOT P99 | 完成率 | 峰值显存 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4k-8k | 19.00 | 1910.31 ms | 46.89 ms | 10/10 |  | 与 EXP-017/EXP-038 保留候选水平持平 |
| 8k-16k | 14.68 | 4426.28 ms | 48.19 ms | 10/10 |  | 无服务级收益 |
| 16k-32k | 9.80 | 6778.32 ms | 49.61 ms | 10/10 |  | 无服务级收益 |

## 精度结果

未运行 accuracy。本实验在 `all 10` 未体现性能收益，且改动已回滚；没有保留候选进入精度验证的必要。

| 任务类别 | Baseline | 当前方案 | Delta | 精度系数 |
| --- | ---: | ---: | ---: | ---: |
| 问答 |  |  |  |  |
| 摘要 |  |  |  |  |
| 检索 |  |  |  |  |
| 聚合 |  |  |  |  |

## 结论

- 是否建议合并：否。
- 是否需要继续 profiling：不针对同一路线继续。`recompute_w_u_fwd_kernel` 在 EXP-018/EXP-029 中占比只有约 `0.6%-0.8%`，本轮即使 isolated kernel 加速 11%-17%，端到端也被噪声和更大热点淹没。
- 已知风险：简单增大 `BK/BV` 没发现正确性差异，但服务级无收益；保留会增加后续排查变量。
- 回滚方式：已将 `BK = 64`、`BV = 64` 恢复，并完成 `python setup.py bdist_wheel` 与 `python3 -m pip install --force-reinstall dist/vllm-*.whl --no-deps`。当前源码对 `wy_fast.py` 无 diff，installed wheel 验证不含 `BK/BV=128`。

## 经验复盘

- 有效做法：先用真实 GDN shape 做 standalone correctness/timing，再进入服务验证；服务验证直接跑 `all 10`，避免把 `all 1` 噪声当收益。
- 无效做法：对低占比 FLA kernel 做简单 tile 放大，即使 microbench 更快，也不足以推动三档服务吞吐。
- 踩坑：容器重启后候选服务仍可能残留；回滚前必须检查 `ps` 和 `hy-smi`，避免在旧服务或旧 wheel 上继续验证。
- 环境事实：本轮停止残留服务后 VRAM 从 96% 回到 0%；从 `/tmp` 验证 installed wheel 才能避开源码树导入干扰。
- 测试成本：一次候选构建安装、一次服务启动、`all 1`、`all 10`，以及一次回滚构建安装。
- 下一步建议：不要重复 `recompute_w_u_fwd` 的简单 `BK/BV` tile 参数探测；下一轮应回到 GEMM/Cijk 主热点或做低开销 profile 寻找新的可控 shape。
- 固化判断：进入实验记录并更新 `experiments/INDEX.md`；暂不更新流程文档；未达到更新个人 skill 的门槛。
