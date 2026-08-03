# 实验：EXP-030 cijk-mt32-shape-map

- 日期：2026-07-08
- 分支或提交：`28d67d4` 后的实验层
- 风险等级：profiling-only / offline microprofile
- 改动摘要：无源码改动；对 EXP-029 中最大的 `Cijk MT32x16x4` hotspot 做离线 shape-to-kernel 映射，逐个候选 BF16 GEMM shape 单独运行 hipprof。
- 关键代码路径：PyTorch BF16 matmul / rocBLAS / Tensile；只读对照 `tools/vllm-rocm/tunableop_results0.csv` 和 EXP-007 untuned signatures。
- 合规判断：未修改模型权重、tokenizer、chat template、OpenAI API、served model name、benchmark 参数、scheduler 参数或 scheduler 语义；未引入 speculative decoding、剪枝、样本过滤、预缓存、持久化量化或模型格式转换。只用随机张量做离线 GEMM profile。
- 是否使用 custom kernel：否。
- 是否使用自定义环境变量：无服务 runtime 环境变量；离线 profile 使用 `HIP_VISIBLE_DEVICES=0`。
- 是否修改 `serve_args.txt` 或 `build_vllm.sh`：否。

## 实验假设

EXP-029 的 `all 1` 混合窗口中，`Cijk MT32x16x4` 单个 kernel name 占约 24.79 秒 / 36.7%，但 hipprof 聚合无法直接给出 GEMM shape。继续优化前需要确认哪些 PyTorch matmul shape 会触发该 Tensile kernel，避免盲目添加 TunableOp rows 或误把多个 shape 当成一个瓶颈。

## 命令与日志

输出目录：

```text
/public/home/xdzs2026_c250/profiles/EXP-030-cijk-shape-map
```

命令形态：

```bash
cd /public/home/xdzs2026_c250/testdata
HIP_VISIBLE_DEVICES=0 hipprof --hip-trace -o <prefix> python3 - <<'PY'
import torch
x = torch.randn((N, K), dtype=torch.bfloat16, device="cuda")
w = torch.randn((M, K), dtype=torch.bfloat16, device="cuda")
for _ in range(30):
    y = x @ w.t()
torch.cuda.synchronize()
PY
```

每个 shape 使用独立 hipprof prefix，避免 `hipkernel.csv` 聚合后无法归因。

## 映射结果

下表列出候选 shape 的 top Cijk kernel。shape 约定为 `(N,K,M)`，对应 TunableOp signature `tn_M_N_K`。

| Shape `(N,K,M)` | Top Cijk kernel | Avg ns | 判断 |
| --- | --- | ---: | --- |
| `(1,5120,16384)` | `MT64x32x32` | 238351 | 不是 EXP-029 top kernel |
| `(2,5120,16384)` | `MT32x16x4` | 133562 | 命中 |
| `(4,5120,16384)` | `MT32x32x4` | 140943 | 相邻小-N kernel |
| `(8,5120,16384)` | `MT32x16x128` | 146645 | 不是 top kernel |
| `(16,5120,16384)` | `MT32x16x128` | 147658 | 不是 top kernel |
| `(1,5120,34816)` | `MT64x32x32` | 499002 | 不是 EXP-029 top kernel |
| `(2,5120,34816)` | `MT32x16x4` | 274378 | 命中 |
| `(4,5120,34816)` | `MT32x32x4` | 289898 | 相邻小-N kernel |
| `(8,5120,34816)` | `MT32x16x256` | 304037 | 不是 top kernel |
| `(16,5120,34816)` | `MT32x16x256` | 306437 | 不是 top kernel |
| `(1,5120,14336)` | `MT128x32x32` | 229029 | 不是 EXP-029 top kernel |
| `(2,5120,14336)` | `MT32x16x4` | 118037 | 命中 |
| `(4,5120,14336)` | `MT32x32x4` | 123327 | 相邻小-N kernel |
| `(8,5120,14336)` | `MT64x16x128` | 125434 | 不是 top kernel |
| `(16,5120,14336)` | `MT64x16x128` | 125823 | 不是 top kernel |
| `(1,5120,96)` | `MT32x32x32` | 13360 | 小成本 |
| `(2,5120,96)` | `MT32x16x4` | 4917 | 命中但小成本 |
| `(4,5120,96)` | `MT32x16x4` | 5008 | 命中但小成本 |
| `(8,5120,96)` | `MT32x16x4` | 6160 | 命中但小成本 |
| `(16,5120,96)` | `MT32x32x4` | 7920 | 小成本 |
| `(1,17408,5120)` | `MT32x16x4` | 148911 | 命中 |
| `(2,17408,5120)` | `MT32x32x4` | 147962 | 相邻小-N kernel |
| `(4,17408,5120)` | `MT32x32x4` | 148367 | 相邻小-N kernel |
| `(8,17408,5120)` | `MT16x16x256` | 152453 | 不是 top kernel |
| `(16,17408,5120)` | `MT16x16x256` | 154890 | 不是 top kernel |
| `(1,6144,5120)` | `MT32x16x4` | 49968 | 命中 |
| `(2,6144,5120)` | `MT32x16x4` | 50346 | 命中 |
| `(4,6144,5120)` | `MT32x32x4` | 54346 | 相邻小-N kernel |
| `(8,6144,5120)` | `MT16x16x256` | 58549 | 不是 top kernel |
| `(16,6144,5120)` | `MT32x16x128` | 55312 | 不是 top kernel |
| `(1,5120,248320)` | `MT32x16x4` | 1897828 | 命中，但 EXP-008 已确认 TunableOp default 最优 |

## 结论

- 是否建议改代码：否，本轮只做映射。
- `MT32x16x4` 是多 shape 聚合，不是单一 GEMM。它覆盖 `N=2` 的 `M={14336,16384,34816},K=5120`，部分 down-projection `K={6144,17408},M=5120`，`M=96` 小投影，以及 `lm_head N=1`。
- 这解释了 EXP-029 中 `MT32x16x4` 调用数极高：它可能混合了多个模型层和 decode/prefill/cudagraph warmup shape。
- 已有实验覆盖情况：
  - `N=2,K=5120,M={16384,34816}` 已在保留 TunableOp CSV 中，但 fresh timing 选择 Default。
  - `tn_14336_2_5120` 在 EXP-008 follow-up 中 fresh timing 更差，已拒绝。
  - down-projection rows 在 EXP-012 已拒绝。
  - `lm_head tn_248320_1_5120` 在 EXP-008 已确认 Default 最优。
- 因此当前证据不支持继续通过 TunableOp CSV 优化 `MT32x16x4`。下一步若继续 GEMM，需要更细粒度的服务内 shape frequency 或非 TunableOp 实现路线，而不是只根据 Cijk kernel name 改 row。

## 回滚方式

无源码改动。删除 `/public/home/xdzs2026_c250/profiles/EXP-030-cijk-shape-map/` 即可清理离线产物。

## 经验复盘

- 有效做法：逐 shape 独立 hipprof，避免 kernel name 聚合导致误归因。
- 无效做法：把 `MT32x16x4` 当成单一 shape；它实际由多类 GEMM shape 共享。
- 踩坑：同一个 `MT32x16x4` name 既可对应昂贵 lm_head，也可对应很小的 `M=96`，仅凭平均耗时无法判断服务内主要来源。
- 环境事实：离线 profile 后无 vLLM/hipprof 残留，`hy-smi` VRAM 0%。
- 测试成本：31 个独立 hipprof microprofiles，约 14 分钟；无服务启动、无 benchmark、无 accuracy。
- 下一步建议：如果继续追 GEMM，需要采集服务内 GEMM shape frequency 或在 Python/Torch 层做低开销 shape logging 的短实验；但必须避免改变服务语义和 benchmark 参数，并在日志实验后恢复。
- 固化判断：本次经验保留在 EXP-030，并同步到实验索引；暂不更新长期 guide 或个人 skill。
