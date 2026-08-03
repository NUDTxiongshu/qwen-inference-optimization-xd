# MMAC Kernel 优化手册

本文指导 agent 判断何时、如何把 HYGON DCU BOWEN 的 MMAC/TensorCore 指令用于 vLLM 竞赛优化。MMAC 属于中后期 custom kernel 高阶优化资料，不是通用 vLLM 调参入口。

## 何时读

读本文的情况：

- hipprof、HIPOPS 或 rocBLAS/compile artifact attribution 已确认 BF16 matmul、Linear、attention 内部矩阵乘或 fused kernel 是主要热点。
- 准备评估 gfx936/BW200 native/custom skinny GEMM、MMAC/MFMA 类 kernel 或相关 feasibility probe。
- 已经排除 TunableOp CSV、runtime 开关、简单 Triton `tl.dot`、Python-level routing 等低 ROI 路线。

不必先读本文的情况：

- 还没有 profile 证据，只是在选择优化方向；先读 [`experiments/INDEX.md`](experiments/INDEX.md) 和 [`optimization-playbook.md`](optimization-playbook.md)。
- 目标瓶颈可能是 KV Cache 访存、attention memory access、Python 调度、服务启动或环境异常。
- 只是构建、安装、服务验证或实验记录。

## 定位

MMAC 是 BOWEN DCU 的底层矩阵乘指令，可通过 builtin 或 inline asm 在 HIP custom kernel 中使用。它适合在 hipprof 已经证明某个 BF16 matmul、Linear、attention 内部矩阵乘或 fused kernel 是瓶颈后，作为底层实现参考。

不要在没有 profiling 证据时直接重写 kernel。MMAC 改动成本高，容易引入精度、排布、寄存器压力、编译和维护风险。

## 指令速览

| 指令 | 输入精度 | 累加精度 | Tile 规模 MxNxK | 竞赛相关性 |
| --- | --- | --- | --- | --- |
| `v_mmac_16x16x8_f32` | FP32 | FP32 | 16x16x8 | 可作为 FP32 路径参考，通常不是本赛题优先方向 |
| `v_mmac_f32_16x16x8_tf32` | TF32 | FP32 | 16x16x8 | 可能影响数值，默认不作为优先方向 |
| `v_mmac_f32_16x16x16_f16` | FP16 | FP32 | 16x16x16 | 可作为 FP16 custom kernel 参考 |
| `v_mmac_f32_16x16x16_bf16` | BF16 | FP32 | 16x16x16 | 本竞赛最相关，模型权重为 BF16 |
| `v_mmac_i32_16x16x32_i8` | INT8 | INT32 | 16x16x32 | 有合规风险，默认不作为优先路线 |
| `v_mmac_i32_16x16x32_u8` | UINT8 | INT32 | 16x16x32 | 有合规风险，默认不作为优先路线 |

本赛题优先关注 `v_mmac_f32_16x16x16_bf16`：BF16 输入、FP32 累加、16x16x16 tile。

INT8/UINT8 路径只有在非持久化、算子级、且不改变模型语义的前提下才可评估。不得生成可复用量化权重、压缩缓存或中间结果。

## 适用场景

只有满足以下条件时，才考虑 MMAC custom kernel：

- hipprof 已确认热点在 BF16 matmul、Linear、attention 局部矩阵乘或 fused kernel。
- 现有 kernel 在目标场景下表现低效，例如小 batch decode、长上下文访存受限但仍存在局部矩阵乘热点。
- 可以用最小实验 kernel 验证收益，而不是直接大范围替换 vLLM 路径。
- 改动能保持标准自回归解码流程、输出语义、服务接口和评测参数不变。

不适用场景：

- 没有 profiling 证据，只是猜测 TensorCore 会更快。
- 目标瓶颈其实是 KV Cache 访存、Python 调度、kernel launch、memcpy 或同步等待。
- 需要替换模型权重、改模型结构、持久化量化或改变输出口径。
- 需要修改 benchmark 统计、服务接口、采样参数或跳过真实推理开销。

## Agent 决策流程

1. 先按 [`hipprof-profiling-guide.md`](hipprof-profiling-guide.md) 采集小样本 trace，确认热点 kernel。
2. 判断热点是否是 matmul、Linear、attention 内部矩阵乘或可融合的 BF16 计算路径。
3. 如果瓶颈主要是 VMEM/L2/HBM 访存、LDS bank conflict、launch overhead 或 CPU 空洞，优先修对应问题，不要直接上 MMAC。
4. 如果确认是 BF16 计算热点，再设计最小 custom kernel 实验，限定输入形状和替换范围。
5. 构建 wheel，跑冒烟测试和高风险小样本测试。
6. 只有在吞吐、TTFT P99、TPOT P99、完成率和精度都没有明显回归时，才考虑扩大使用范围。

## 实现约束

MMAC 以 wave 为单位执行，一组 64 个线程共同完成一个矩阵 tile。

BF16/F16 指令约束：

- Tile 规模为 16x16x16。
- 输入 A 的矩阵大小为 16x16。
- 输入 B 的矩阵大小为 16x16。
- A 和 B 各包含 256 个 BF16/F16 元素。
- wave 内按 16 个线程为一组取数。
- 每线程沿 K 方向读取 4 个 BF16/F16 数据。
- A 数据通常放入 `v4:v5`，B 数据通常放入 `v6:v7`。
- 输出为 16x16 矩阵块，每线程输出 4 个 N 方向间隔为 4 的 FP32 累加结果。
- 输出寄存器排布通常为 `v0:v1:v2:v3`，写回必须匹配 MMAC 输出布局。

实现时重点控制：

- VGPR、SGPR 和 scratch 使用，避免 occupancy 明显下降。
- LDS 使用和 bank conflict。
- global memory 读取是否合并、对齐、连续。
- tile 形状是否适合 decode 单请求场景。
- 结果写回排布是否与上层 tensor layout 一致。
- kernel 是否引入额外同步、memcpy 或 launch。

必要时用 hipprof PMC 验证 `arch_vgpr`、`sgpr`、`scratch`、`SQ_LDS_BANK_CONFLICT`、`SQ_WAIT_INST_LDS`、`SQ_INSTS_VMEM_RD`、`TCC_HIT` 和 `TCC_MISS`。

## 合规边界

MMAC 优化必须满足 [`rules-and-scoring.md`](rules-and-scoring.md) 中的锁定项、禁令和低精度边界。新增 custom kernel 必须能在统一容器中离线编译；使用厂商资料、公开算法或第三方代码时，必须在说明文档中标注来源。

## 验证要求

每次 MMAC kernel 改动后：

1. 按 [`build-and-test-runbook.md`](build-and-test-runbook.md) 重新构建、安装、启动服务并运行高风险改动测试。
2. 按 [`validation-checklist.md`](validation-checklist.md) 记录吞吐、TTFT P99、TPOT P99、完成率、精度和显存结果。
3. 若性能收益只在 hipprof 中出现，但竞赛脚本没有收益，不应保留该优化。

记录内容：

- hipprof 证据和热点 kernel。
- MMAC 指令类型和替换范围。
- 输入输出 layout 假设。
- 编译命令和 wheel 安装结果。
- 性能、精度和显存结果。
- 已知风险和回滚方式。
