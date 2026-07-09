# 实验：EXP-033 n1-gemm-padding-probe

- 日期：2026-07-08
- 主协调线程：当前线程
- worktree 实验线程：无
- 验证线程：当前线程串行执行离线 microbench
- 分支或提交：`28d67d4` 后的实验层
- 优化方向：N padding for small-N BF16 GEMM
- 风险等级：profiling-only / offline microbench
- 改动摘要：无源码改动；用随机 BF16 张量测试 N=1 到 N=2、N=2 到 N=4 padding 是否能触发更快 GEMM path，并计入 expand/copy/slice 端到端开销。
- 关键代码路径：候选未来路径为 `vllm/model_executor/layers/utils.py::rocm_unquantized_gemm_impl`，本轮未修改。
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；padding 只在随机张量 microbench 中验证，没有进入服务路径。
- 是否使用 custom kernel：否。
- 是否使用自定义环境变量：使用当前候选 TunableOp 运行环境以模拟服务 GEMM 选择：
  - `PYTORCH_TUNABLEOP_ENABLED=1`
  - `PYTORCH_TUNABLEOP_TUNING=0`
  - `PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv`
  - `HIP_VISIBLE_DEVICES=0`
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-030 显示部分 small-N shape 在 N=2/N=4 时触发不同 Tensile kernel。若 N=1 或 N=2 的真实服务 GEMM 可通过临时 padding 到更优 batch shape 后 slice 回原输出，理论上能保持语义不变并减少 GEMM 时间。本轮只用随机张量比较端到端 microbench 时间，若 padding 本身更慢则拒绝该路线。

## 命令与日志

日志：

```text
/public/home/xdzs2026_c250/profiles/EXP-033-n1-gemm-padding-probe/timing.log
```

命令形态：

```bash
cd /public/home/xdzs2026_c250/testdata
PYTORCH_TUNABLEOP_ENABLED=1 \
PYTORCH_TUNABLEOP_TUNING=0 \
PYTORCH_TUNABLEOP_FILENAME=/public/home/xdzs2026_c250/vllm_cscc/tools/vllm-rocm/tunableop_results%d.csv \
HIP_VISIBLE_DEVICES=0 \
python3 - <<'PY'
# torch.cuda.Event timing:
# base_n1, expand_to_n2_slice, copy_to_n2_slice
# base_n2, copy_to_n4_slice
PY
```

预检和收尾：

- `ps` 未见 vLLM / EngineCore / hipprof / benchmark 残留。
- `hy-smi` 显示 VRAM 0%、HCU 0.0%、Mode Normal。
- 测试结束后 `hy-smi` 仍显示 VRAM 0%。

## N=1 到 N=2 结果

| Shape `(N,K,M)` | base N=1 mean | expand to N=2 slice mean | copy to N=2 slice mean | 判断 |
| --- | ---: | ---: | ---: | --- |
| `(1,5120,14336)` | 0.1563 ms | 0.1884 ms | 0.1868 ms | padding 更慢 |
| `(1,5120,16384)` | 0.1724 ms | 0.2047 ms | 0.2017 ms | padding 更慢 |
| `(1,5120,34816)` | 0.3187 ms | 0.3509 ms | 0.3499 ms | padding 更慢 |
| `(1,6144,5120)` | 0.0925 ms | 0.1213 ms | 0.1199 ms | padding 更慢 |
| `(1,17408,5120)` | 0.1943 ms | 0.2204 ms | 0.2188 ms | padding 更慢 |
| `(1,5120,248320)` | 1.9507 ms | 1.9839 ms | 1.9828 ms | padding 更慢 |

## N=2 到 N=4 结果

| Shape `(N,K,M)` | base N=2 mean | copy to N=4 slice mean | 判断 |
| --- | ---: | ---: | --- |
| `(2,5120,14336)` | 0.1600 ms | 0.1910 ms | padding 更慢 |
| `(2,5120,16384)` | 0.1753 ms | 0.2033 ms | padding 更慢 |
| `(2,5120,34816)` | 0.3221 ms | 0.3616 ms | padding 更慢 |
| `(2,6144,5120)` | 0.1047 ms | 0.1220 ms | padding 更慢 |
| `(2,17408,5120)` | 0.1915 ms | 0.2177 ms | padding 更慢 |

## 结论

- 是否建议改代码：否。
- N padding 路线已拒绝。无论使用 zero-stride `expand` 还是临时 buffer copy，端到端耗时都比 base GEMM 慢。
- 该路线不应进入 `rocm_unquantized_gemm_impl` 源码补丁，也不应在服务中用额外 fake rows 触发不同 Tensile kernel。
- `lm_head` N=1 padding 到 N=2 也更慢，不能作为绕开 full-vocab GEMM 成本的低风险方案。
- 回滚方式：无源码改动；删除 `/public/home/xdzs2026_c250/profiles/EXP-033-n1-gemm-padding-probe/` 可清理 microbench 日志。

## 经验复盘

- 有效做法：microbench 直接包含 expand/copy/slice 开销，比只看 raw GEMM kernel 更贴近可实现路径。
- 无效做法：仅因 N=2/N=4 raw GEMM kernel 名或平均时间看似接近，就假设 padding 有收益。
- 踩坑：TunableOp 开启后部分 base N=1/N=2 timing 已比 EXP-030 raw profile 更快，padding更难覆盖额外开销。
- 环境事实：当前服务候选 TunableOp 环境下，小 N padding在所有测试 shape 上均回归。
- 测试成本：两段随机张量 microbench，约 42 秒；无服务启动、无构建、无 accuracy。
- 下一步建议：GEMM 继续方向不应是 fake-row padding；若继续，应转向真正的 custom kernel / fused lm_head argmax / 更细 graph shape attribution，但这些都需要新的正确性证据。
- 固化判断：进实验记录并更新索引；暂不更新长期 guide 或 skill。
