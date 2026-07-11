# INT8 量化 GEMM 优化方案

> **分支**: `int8_quantization`（基于 `submit07081758`，提交 `0acaa7e`）
> **创建日期**: 2026-07-11
> **状态**: 方案文档，尚未实现

---

## 1. 背景与动机

### 1.1 当前性能瓶颈

经过 77 次实验（EXP-000 ~ EXP-077），当前保留的有效优化只有两项：

| 优化 | 效果 |
| --- | --- |
| PyTorch TunableOp decode GEMM CSV | TPOT 从 ~70ms 降至 ~49ms |
| Triton unified attention prefill `TILE_SIZE=16 + BLOCK_M=64` | TTFT 大幅下降，三档吞吐提升 |

当前性能（EXP-077 干净 wheel all10 baseline）：

| 输入长度档 | Output Tokens/s | 排行榜目标 |
| --- | ---: | ---: |
| 4k-8k | ~19.03 | 21.90 |
| 8k-16k | ~15.00 | 19.61 |
| 16k-32k | ~9.86 | 14.26 |

**最新 profiling（EXP-018 + EXP-029 + EXP-058）显示，attention prefill 优化后，GEMM/Cijk 重新成为最大瓶颈**：

| 热点 | 占比 | 说明 |
| --- | ---: | --- |
| GEMM / Cijk | **50.2%** | 主要为 MLP gate_up/down 的 `Cijk_MT32x16x4` 小 N 回放 |
| attention_2d | 23.9% | 主要是 prefill，tile16+BLOCK_M64 已优化 |
| FLA / chunk / conv | 18.8% | `chunk_fwd_kernel_o` 等，参数探测均已拒绝 |

### 1.2 为什么 BF16 native GEMM 路线被暂停

EXP-067 对三个核心 decode shape（`N=1, K=5120, M={14336,16384,34816}`）的精确 PMC 分析：

| 指标 | 数值 | 判断 |
| --- | --- | --- |
| 同口径实测流量带宽 | 1215.6 GB/s | 参考 streaming kernel 1335.8 GB/s 上限 |
| **带宽余量** | **仅 ~9.9%** | **低于 15% native MFMA 准入门槛** |
| 动态 occupancy | 29.2% | 受限于 VGPR=128 / SGPR=112 |
| scratch spill | 0 | 无寄存器溢出 |
| LDS bank conflict | 0 | 无 shared memory 冲突 |

结论：**当前 BF16 精度下，rocBLAS Tensile `MT32x16x4` 已经接近 gfx936 的硬件带宽上限。继续优化 BF16 GEMM kernel 的收益空间不足。**

### 1.3 INT8 的理论机会

gfx936 / BW200 理论峰值：

| 精度 | 理论峰值 |
| --- | ---: |
| BF16 | 480 TFLOPS |
| **INT8** | **960 TOPS（2× BF16）** |

gfx936 硬件支持的 INT8 指令：
- `v_mmac_i32_16x16x32_i8`：有符号 INT8 输入，INT32 累加，tile 16×16×32
- `v_mmac_i32_16x16x32_u8`：无符号 UINT8 输入，INT32 累加

每 cycle 每个 CU 的 INT8 吞吐量是 BF16（`v_mmac_f32_16x16x16_bf16`）的 **2 倍**（tile K 维 32 vs 16）。

---

## 2. 竞赛规则合规分析

### 2.1 明确禁止（不能做）

来自 `rules-and-scoring.md` 第 129-177 行：

> - 权重加载前、权重加载后、服务初始化阶段或正式推理前的**持久化量化**
> - 推理过程中生成可供后续样本复用的新模型文件、**量化权重文件**
> - 在单个请求开始时把 BF16 权重 cast 成 FP8 存在显存，并**跨 decode step 复用**

### 2.2 明确允许（可以做）

> - kernel 内部、每步重算、**不落盘、不跨请求复用的权重 BF16 到 FP8 临时 cast**
> - **算子级临时低精度计算**
> - **激活侧动态量化**
> - weight tile 在 kernel 内临时 cast

### 2.3 合规关键判断

| 行为 | 合规？ | 理由 |
| --- | --- | --- |
| 每次 GEMM 调用时在 kernel 内将 BF16 weight tile 临时转 INT8 | ✅ | 算子级临时低精度，不跨调用复用 |
| 每次 GEMM 调用时在 kernel 内将 BF16 activation 临时转 INT8 | ✅ | 激活侧动态量化 |
| INT8 结果在 kernel 内转回 BF16 输出 | ✅ | 结果仍是 BF16，保持下游精度 |
| 预先把整个 weight 矩阵转成 INT8 存下来 | ❌ | 持久化量化 |
| 一次 decode step 的 INT8 weight 复用到下一个 decode step | ❌ | 跨 step 复用 |

**核心原则**：INT8 量化必须发生在每次 GEMM kernel 调用内部，kernel 结束后 INT8 表示消失。对外暴露的接口和精度语义与 BF16 GEMM 一致。

---

## 3. 技术路线概览

三条路线按难度和可行性排序：

### 路线 A：rocBLAS INT8 GEMM 探针（最低风险，推荐优先）

利用 rocBLAS 已有的 `rocblas_gemm_ex` INT8 支持，在 standalone 微基准上测量完整端到端成本。

**流程**：
1. BF16 weight tile → INT8（含 scale 计算）
2. BF16 activation tile → INT8（含 scale 计算）
3. `rocblas_gemm_ex` INT8 GEMM（INT32 累加）
4. INT32 结果 → FP32 → BF16（scale 还原）

**优点**：无需写 custom kernel，利用成熟的 rocBLAS 库。
**风险**：量化/反量化开销可能淹没 GEMM 加速（尤其 decode M=1, N=1 极小时），需要实际测量。

### 路线 B：Triton fused INT8 GEMM

使用 Triton 编写融合 kernel，在一个 kernel 内完成 BF16→INT8 量化、INT8 dot product、INT32→BF16 反量化。

**优点**：消除多 kernel launch 开销，可精确控制 tile 和 pipeline。
**风险**：EXP-063 证明简单 Triton `tl.dot` BF16 skinny GEMM 比 rocBLAS 慢 2.5-5.6×。INT8 Triton 未经测试，需要在 Triton 中正确使用 INT8 dot 指令。

### 路线 C：HIP native MMAC INT8 kernel（最高风险/收益）

使用 HIP C++ 直接编写 `v_mmac_i32_16x16x32_i8` 的 custom kernel，在一个 kernel 内融合量化、GEMM、反量化、以及可能的激活函数（SiLU/gate）。

**优点**：最极致的性能，可与周边 pointwise 融合。
**风险**：
- 需处理 VGPR/SGPR/LDS 约束和 occupancy
- gfx936 的 TensorCore 调度细节需要深入研究
- 开发周期长，debug 困难
- EXP-048 证明 gfx936 缺乏某些指令（如 `v_dot2c_f32_f16`），需验证 INT8 指令是否完全可用

---

## 4. 目标 GEMM 形状

### 4.1 每层 Transformer 的 GEMM 调用

Qwen3.5-27B 共 64 层，每层 4 个主要 GEMM：

```
Attention:
  QKV 投影:   hidden(16384) × weight(16384×5120)  → (5120,)    # 实际是 3× 拼接
  Output 投影: attn_out(5120) × weight(5120×16384)  → (16384,)

MLP (gate + up + down):
  gate_up:    hidden(16384) × weight(16384×34816)  → (34816,)
  down:       intermediate(17408) × weight(17408×16384) → (16384,)
```

### 4.2 Decode 阶段关键形状

Decode 时 batch=1（或 CUDAGraph capture 到 N=4），K 维永远是 hidden size：

| 操作 | M (output) | N (batch) | K (inner) | 出现位置 |
| --- | ---: | ---: | ---: | --- |
| QKV proj up | 5120 | 1 | 16384 | 每层 attention |
| attn output | 16384 | 1 | 5120 | 每层 attention |
| gate_up | 34816 | 1 | 16384 | 每层 MLP |
| gate_up | 14336 | 1 | 16384 | 另一 variant |
| down | 6144 | 1 | 17408 | 每层 MLP down-proj |
| down | 16384 | 1 | 17408 | 每层 MLP down-proj |

其中 **gate_up (M=34816, N=1, K=16384)** 是最大的单次 GEMM，也是 `Cijk_MT32x16x4` 的主要热点。

---

## 5. 实验计划（分阶段）

### 阶段 0：环境准备（不涉及产品代码）

- [ ] 确认分支 `int8_quantization` 工作目录干净
- [ ] 确认 rocBLAS 版本支持 `rocblas_gemm_ex` + INT8
- [ ] 编写 standalone 微基准脚本 `tools/experiments/int8_gemm_probe.py`
- [ ] 参考文件：`tools/experiments/exp063_triton_skinny_gemm_probe.py`（模板）

### 阶段 1：rocBLAS INT8 端到端探针（路线 A）

**目标**：判断 INT8 路线在 gfx936 上是否有净收益。

**实验脚本** `tools/experiments/int8_rocblas_probe.py`：

```python
# 伪代码
for shape in target_shapes:
    # 1. 生成随机 BF16 weight 和 activation（模拟真实分布）
    weight_bf16 = torch.randn(M, K, dtype=torch.bfloat16)
    act_bf16 = torch.randn(N, K, dtype=torch.bfloat16)

    # 2. BF16 baseline（带 TunableOp）
    t0 = time()
    out_bf16 = F.linear(act_bf16, weight_bf16)
    baseline_ms = time() - t0

    # 3. INT8 端到端
    # 3a. 量化：BF16 → INT8（per-tensor 或 per-tile scale）
    # 3b. rocBLAS INT8 GEMM
    # 3c. 反量化：INT32 → FP32 → BF16
    t0 = time()
    out_int8 = int8_gemm_e2e(act_bf16, weight_bf16)
    int8_ms = time() - t0

    # 4. 比较：时间、数值误差
    report(shape, baseline_ms, int8_ms, max_abs_error)
```

**关键测量指标**：

| 指标 | 阈值 | 操作 |
| --- | ---: | --- |
| isolated INT8 端到端 vs BF16 加速 | >1.5× | 进入阶段 2 |
| isolated INT8 端到端 vs BF16 | 1.0-1.5× | 分析量化/反量化占比，判断路线 B/C 能否消除 |
| isolated INT8 端到端 vs BF16 | <1.0× | 拒绝路线 A；考虑路线 B/C 或放弃 INT8 |
| max_abs_error vs BF16 baseline | — | 记录，不设阈值；后续按竞赛精度系数评估 |
| rocBLAS INT8 solution 可用性 | — | 若无可用 solution，INT8 路线不可行 |

**参考已有实验**：
- EXP-063：BF16 Triton skinny GEMM 模板（`tools/experiments/exp063_triton_skinny_gemm_probe.py`）
- EXP-067：当前 MT32 PMC 数据（`文档/experiments/experiments/EXP-067-current-tunableop-mt32-pmc.md`）

### 阶段 2：Triton fused INT8 GEMM（路线 B，条件触发）

**触发条件**：阶段 1 显示 rocBLAS INT8 有净收益但量化/反量化 launch 开销过大。

**目标**：消除分离量化/GEMM/反量化 kernel 的 launch 开销。

**实现路径**：
- 编写 Triton kernel，在一个 kernel 内完成：
  1. 从 global memory 读取 BF16 weight tile 和 activation tile
  2. 转 INT8（per-tile scale，存储在 register 或 LDS）
  3. `tl.dot` INT8（或直接调用 INT8 MMA 指令）
  4. INT32 累加器 × scale → BF16
  5. 写回 global memory
- 参考：Triton 官方 INT8 matmul tutorial

**风险**：
- Triton 对 gfx936/BW200 的 INT8 dot 支持未经测试
- 简单 Triton GEMM 在 gfx936 上可能仍然慢（EXP-063 教训）

### 阶段 3：HIP native MMAC INT8 kernel（路线 C，高门槛）

**触发条件**：阶段 1 或阶段 2 证明 INT8 加速潜力足够（>2× isolated gain），且简单路线无法达到。

**实现路径**：
- 使用 HIP C++ + inline asm `v_mmac_i32_16x16x32_i8`
- 融合：BF16 load → INT8 quantize → MMAC → INT32 accum → dequant → BF16 store
- 可选融合：SiLU 激活函数（gate_up 后）、residual add
- 参考：vLLM 现有 skinny_gemms.cu 结构（但需用 INT8 指令而非 FP16 dot）

**关键约束**：
- gfx936 wavefront=64，workgroup 需为 64 的倍数
- VGPR=128、SGPR=112 已接近限制，INT8 kernel 不能进一步恶化
- LDS 64KB/CU，32 banks，需避免 bank conflict
- 需要 build 验证（EXP-048 构建失败的教训）
- 离线编译为 `.co` code object，通过 `_rocm_C` extension 注册为 PyTorch custom op

### 阶段 4：服务集成（所有路线共用）

**触发条件**：任一路线在 standalone 微基准上取得 >1.5× 加速，且 max_abs_error 可接受。

**集成点**：`vllm/model_executor/layers/utils.py:rocm_unquantized_gemm_impl()`（第 122-178 行）。

当前该函数在 gfx936 上所有加速路径失败后 fallback 到 `F.linear()`。INT8 路径在此处插入，按 shape guard 分发：

```python
def rocm_unquantized_gemm_impl(x, weight, bias):
    # 新增：INT8 路径
    if USE_INT8_GEMM and is_int8_target_shape(x, weight):
        return int8_gemm_fused(x, weight, bias)

    # 现有：wvSplitK（gfx950）、AITer（MI300X）、skinny_gemms（gfx9）
    # ... 全部失败后 fallback 到 F.linear()
    return F.linear(x, weight, bias)
```

**验证流程**（按 `build-and-test-runbook.md` 规范）：

1. **构建**：`python setup.py bdist_wheel && pip install dist/vllm-*.whl --no-deps`
2. **冒烟**：`./run_throughput.sh all 1 && ./run_accuracy.sh hotpotqa 1`
3. **低风险**：`./run_throughput.sh all 10 && ./run_accuracy.sh hotpotqa 10 && ./run_accuracy.sh retrieval_multi_point 10`
4. **高风险**：
   ```
   ./run_throughput.sh 4-8K 10
   ./run_throughput.sh 8-16K 20
   ./run_throughput.sh 16-32K 15
   ./run_accuracy.sh hotpotqa 10
   ./run_accuracy.sh gov_report 10
   ./run_accuracy.sh retrieval_multi_point 10
   ./run_accuracy.sh aggregation_keyword_aggregation 10
   ```

---

## 6. 风险矩阵

| 风险 | 可能性 | 影响 | 缓解措施 |
| --- | --- | --- | --- |
| gfx936 rocBLAS INT8 无可用 solution | 中 | 路线 A 不可行 | 回退到路线 B/C 或放弃 INT8 |
| INT8 量化/反量化开销吃掉加速 | 高 | 端到端无净收益 | 路线 B 或 C 融合消除 launch 开销 |
| INT8 GEMM kernel VGPR 溢出 | 中 | kernel 性能劣化 | 缩减 tile size、减少融合 |
| 构建失败（类似 EXP-048） | 中 | 路线 C 不可行 | 先做编译级探针，不直接写 custom op |
| 精度下降超 1%（影响精度系数） | 中 | 扣分 | per-tile/channel scale 降低误差 |
| Triton INT8 dot 在 gfx936 上不支持 | 中 | 路线 B 不可行 | 回退到路线 C HIP native |
| 竞赛规则误判（被判定为持久化量化） | 低 | 成绩作废 | 严格确保无落盘/跨调用 INT8 数据 |

---

## 7. 参考文件索引

### 竞赛文档
- `文档/competition-guides/competition-guides/rules-and-scoring.md` — 规则与评分（禁止/允许行为见第 129-177 行）
- `文档/competition-guides/competition-guides/optimization-playbook.md` — 优化剧本
- `文档/competition-guides/competition-guides/dcu-dtk-optimization-guide.md` — DCU 硬件参数与 kernel 编写要点
- `文档/competition-guides/competition-guides/mmac-kernel-optimization-guide.md` — MMAC 指令参考（INT8 指令见第 19-20 行）
- `文档/competition-guides/competition-guides/build-and-test-runbook.md` — 构建与测试流程
- `文档/competition-guides/competition-guides/validation-checklist.md` — 验证清单

### 实验记录（关键）
- `文档/experiments/experiments/INDEX.md` — 所有 77 个实验的方向级结论索引
- `文档/experiments/experiments/EXP-048-gfx936-skinny-gemm-compile-probe.md` — gfx936 编译失败教训
- `文档/experiments/experiments/EXP-063-triton-skinny-gemm-probe.md` — Triton GEMM 2.5-5.6× 慢于 rocBLAS
- `文档/experiments/experiments/EXP-067-current-tunableop-mt32-pmc.md` — MT32 仅 9.9% 带宽余量
- `文档/experiments/experiments/EXP-005 ~ EXP-012` — TunableOp GEMM 优化主线
- `文档/experiments/experiments/EXP-015 ~ EXP-022` — Triton attention prefill 优化主线

### 关键源码
- `vllm/model_executor/layers/utils.py` — `rocm_unquantized_gemm_impl()`（INT8 路径接入点，第 122-178 行）
- `vllm/platforms/rocm.py` — gfx936 不在 `_ON_GFX9` 白名单中（第 149 行）
- `vllm/model_executor/models/qwen3.py` — Qwen3 模型定义
- `tools/experiments/exp063_triton_skinny_gemm_probe.py` — Triton GEMM 探针模板

---

## 8. 下一步行动

1. **立即**（在 `int8_quantization` 分支）：
   - 编写 `tools/experiments/int8_rocblas_probe.py` standalone 微基准
   - 验证 rocBLAS INT8 solution 在目标 shape 上的可用性
   - 测量 INT8 端到端 vs BF16 的 isolated 性能

2. **根据阶段 1 结果决定**：
   - 若 INT8 有 >1.5× 加速 → 进入 Triton fused 或 HIP native kernel 设计
   - 若 INT8 有 1.0-1.5× 加速 → 分析瓶颈，判断是否值得继续
   - 若 INT8 无加速 → 记录结论，返回 attention / FLA 等其他热点

3. **达成服务级收益后**：
   - 按 `validation-checklist.md` 完整验证
   - 记录实验到 `文档/experiments/experiments/EXP-078-*.md`
   - 更新 `INDEX.md`

---

> **注意**：本文档是方案规划，**不是实现指南**。所有实现必须在 standalone 微基准上验证可行性后才能进入服务代码。不要在未经过阶段 1 standalone 验证的情况下直接修改 vLLM 源码、构建 wheel 或启动服务。
