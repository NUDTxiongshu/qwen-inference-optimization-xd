# 优化路线手册

本文面向后续 agent 和参赛开发者，给出合规的 vLLM 优化方向。通用规则、锁定项和禁止项以 [`rules-and-scoring.md`](rules-and-scoring.md) 为准；测试命令以 [`build-and-test-runbook.md`](build-and-test-runbook.md) 为准；实验记录以 [`validation-checklist.md`](validation-checklist.md) 为准。

## 优先级判断

首要目标是通过 SLA，其次才是提升吞吐。任何提升吞吐但显著恶化 TTFT P99、TPOT P99 或精度的改动都应回滚或隔离。

推荐优先级：

1. Decode 阶段 TPOT 优化。吞吐按 Output Tokens/s 计分，decode 每 token 成本直接影响得分。
2. KV Cache 与 PagedAttention 内存访问优化。长上下文 4k-32k 下，KV Cache 占用、访存带宽和碎片会放大。
3. DCU kernel 与执行路径优化。减少 kernel launch、内存拷贝和 Python 调度开销。
4. TTFT 风险控制。Prefill 和 tokenizer 端到端耗时计入 TTFT，不能只看 decode。
5. 精度风险控制。任何低精度优化都必须保持输出语义和精度系数。

## 后期阶段方向选择

截至 EXP-062，实验台账已经完成一轮较宽的低成本路线排查。后续 agent 应把 [`experiments/INDEX.md`](experiments/INDEX.md) 当作准入门槛，而不是从头重新枚举开关。

当前保留候选主要有两类：

- PyTorch TunableOp 加载离线 rocBLAS solution CSV，用于 Qwen3.5 decode GEMM。
- Triton unified attention prefill 的 `TILE_SIZE=16` 和 prefill `BLOCK_M=64` 参数。

除非有新的 profile 证据和不同实现路径，不要继续投入以下路线：

- 简单扩展 TunableOp CSV 到单个 prefill row、capture-size row、`N=8/16/128` row 或不存在的 `N=3` row。
- 全局 attention backend replacement、direct context attention route 或简单 `BLOCK_M/TILE_SIZE/num_stages` launch sweep。
- HIP runtime env 开关、prefix cache 开关、CUDAGraph capture size 开关。
- FP8 KV runtime 参数、FLA/GDN chunk/tile 参数、packed recurrent decode 开关。
- AITer/wvSplitK/LLMM1/direct `F.linear` service routing，除非先解决已记录的 gfx936 支持、ABI、compile graph 或服务级回归问题。
- lm_head fused argmax 原型，除非有比 rocBLAS/Tensile baseline 更强的 native/custom top-1 kernel 和完整采样正确性证明。

后续高价值方向应满足更高准入：

- GEMM/Cijk：EXP-058 和 EXP-062 指向 MLP gate_up/down small-N replay pattern。若继续，应围绕 gfx936/BW200 native/custom skinny GEMM feasibility、CUDAGraph 兼容性、fake impl/compile graph 和服务级 routing 成本设计；不要再做单行 CSV 或 Python-level dispatch 包装。
- 长上下文 attention：EXP-058 显示 16k-32k 分档中 `attention_2d` 占比更高。若继续，应限定在长上下文 prefill attention 的实质内存访问、数据复用或算法等价优化；standalone 改动必须先有明显收益，再进入 guarded source patch。
- Profiling/attribution：继续优先用 HIPOPS timeline、compile cache artifact、rocBLAS trace 和短窗口 profiler 把热点映射到模型子图。不要只看全局 kernel 汇总；按输入长度档位分段判断 ROI。

经验规则：standalone microbench 的收益只有在热点占比足够大、服务路径不会破坏 CUDAGraph/torch.compile、且预期端到端提升超过噪声时，才值得进入源码候选。

## 推荐优化方向

### Decode 执行路径

- 减少 decode 单步中的 Python 层调度开销，避免重复构建不必要的对象、元数据或临时张量。
- 优化 decode 阶段的 kernel launch 路径，合并或消除可证明冗余的小 kernel。
- 关注单请求长上下文场景，不要为了多并发场景引入对 `max-num-seqs` 或 batch scheduler 语义的依赖。
- 对热点路径做 profiling 后再改动，记录每项优化对 TPOT P99 和吞吐的影响。

### KV Cache 与 PagedAttention

- 优化 KV Cache 块分配、回收、对齐和访问局部性，降低长上下文下显存碎片和 HBM 访问开销。
- 检查 block size、block table、slot mapping、cache layout 等路径中的不必要同步、拷贝或格式转换。
- 优先做不改变请求语义的内存管理优化；不要跳过 token、裁剪上下文或缓存盲测样本结果。
- 如果实现 KV Cache 量化，必须是推理过程中的非持久化、算子级优化，不得生成可复用压缩缓存或量化权重文件。

### Attention 与 Linear Kernel

- 针对 DCU 的显存带宽、片上缓存层级、并行执行特征和数据搬运成本优化 Attention kernel。
- 评估 decode 阶段 Attention、Linear、RMSNorm、activation 等热点是否存在融合收益。
- 允许 kernel 内部临时类型转换、动态激活量化、低精度矩阵乘法等非持久化优化，但必须验证精度。
- custom kernel 必须能在统一容器内编译运行，不能依赖评测期间联网下载。

### TTFT 控制

- TTFT 包含客户端请求、tokenizer 编码和 prefill 计算。优化 decode 时不能引入明显初始化开销或首 token 路径开销。
- 避免把大量 lazy compile、cache build 或一次性初始化推迟到首个评测请求中。
- 对会改变启动、模型加载或首请求行为的改动，单独记录 cold start 与首请求 TTFT 影响。

### 显存与稳定性

- 监控峰值显存、碎片、OOM、完成率和异常日志。
- 优化显存预算控制时，不得通过缩短上下文、降低 max tokens、过滤样本或修改 scheduler 锁定参数来换取稳定性。
- 长上下文档位 16k-32k 权重为 30%，但容易暴露 KV Cache 和碎片问题，应作为稳定性重点。

## 保守解释调度规则

PDF 同时提到允许对 Decode 阶段调度进行深度定制，又列出 batch scheduler 相关参数和内部代码不可调整。后续 agent 应按保守边界执行：

- 可以优化 decode 执行路径、kernel 调用、KV Cache 访问、元数据准备和内存搬运。
- 不要改变 batch scheduler 的任务定义、队列语义、批处理策略、锁定参数或评测可见行为。
- 不要通过修改 `--max-num-seqs`、`--max-num-batched-tokens` 或内部 scheduler 分支来规避真实推理开销。

## 专项资料路由

- 性能异常或需要确认机器状态时，先读 [`dcu-dtk-optimization-guide.md`](dcu-dtk-optimization-guide.md) 的健康检查和环境部分。
- 需要定位 decode、kernel、memcpy、stream 空洞或硬件计数器瓶颈时，读 [`hipprof-profiling-guide.md`](hipprof-profiling-guide.md)。
- hipprof 已确认 BF16 matmul、Linear、attention 局部矩阵乘或 fused kernel 是瓶颈后，再读 [`mmac-kernel-optimization-guide.md`](mmac-kernel-optimization-guide.md)。
- 涉及低精度、持久化缓存、scheduler、服务接口或评测口径时，先回到 [`rules-and-scoring.md`](rules-and-scoring.md) 做合规判断。
