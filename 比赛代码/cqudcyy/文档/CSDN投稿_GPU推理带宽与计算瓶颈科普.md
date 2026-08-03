# 搞懂 GPU 推理的两堵墙：带宽瓶颈 vs 计算瓶颈，以及怎么判断你撞了哪堵

> 面向对象：刚上手大模型推理优化的同学（大学生竞赛 / 课程项目都适用）
> 你将学到：为什么「GPU 看着一直很忙」却不代表没优化空间；怎么用 Roofline 和 profiler 判断瓶颈在带宽还是算力；这套分析怎么落到 LLM 推理（prefill / decode）和实际赛题上。
> 本文只讲**原理与思路**，不贴具体工程代码，重在让你建立正确的「判断框架」。

@[TOC](目录)

---

## 0. 从一个很常见的困惑说起

有同学问我：

> 「我跑 torch profile 看，推理时 GPU 上几乎**总有 kernel 在运行**，这不就说明 GPU 一直在干活、问题和调度关系不大吗？是不是没什么可优化的了？」

这个困惑非常典型，而且**结论恰恰相反**。GPU「一直在跑 kernel」≠「GPU 在高效干活」。很多时候，那些 kernel 正趴在那里**等内存**——计算单元空转，等着数据从显存搬过来。

要看懂这件事，你得先理解 GPU 上的**两堵墙**：**计算墙**和**带宽墙**。

---

## 1. GPU 的两种「忙」：算力 vs 访存带宽

一块 GPU 干活，本质上消耗两种资源：

- **算力**（compute）：每秒能做多少次浮点运算，单位 FLOP/s（比如几十 TFLOP/s）；
- **访存带宽**（memory bandwidth）：每秒能从显存（HBM/GDDR）搬多少字节，单位 GB/s（比如 1~3 TB/s）。

任何一个 kernel（GPU 上的一段并行计算），跑起来要么**卡在算力上**，要么**卡在带宽上**：

- **计算瓶颈（compute-bound）**：数据早就搬到了，但运算太多，算不过来 → 卡算力；
- **带宽瓶颈（memory-bound）**：运算很少，但要搬的数据太多，搬不过来 → 卡带宽，**计算单元在等数据**。

判断一个 kernel 属于哪种，看一个关键指标——**算术强度（Arithmetic Intensity）**：

$$
I = \frac{\text{这个 kernel 做的浮点运算次数 (FLOPs)}}{\text{它要读写的字节数 (Bytes)}}
$$

直观理解：**搬一个字节进来，能顺带做多少次运算**。
- $I$ 大 → 搬一次算很多次 → 算力先撑不住 → compute-bound；
- $I$ 小 → 搬一堆数据只算几下 → 带宽先撑不住 → memory-bound。

---

## 2. Roofline 模型：一张图判断瓶颈

把上面两堵墙画成一张图，就是经典的 **Roofline 模型**。一个 kernel 实际能达到的性能上限是：

$$
P_{\text{achievable}} = \min\big(\,P_{\text{peak}},\; B \times I\,\big)
$$

其中 $P_{\text{peak}}$ 是 GPU 峰值算力（FLOP/s），$B$ 是峰值带宽（Bytes/s），$I$ 是算术强度。

- 当 $B \times I < P_{\text{peak}}$（即 $I$ 小）：性能被 **带宽** 限制 → memory-bound，处在 roofline 的「斜坡」上；
- 当 $B \times I \ge P_{\text{peak}}$（即 $I$ 大）：性能被 **算力** 限制 → compute-bound，处在 roofline 的「平顶」上。

两者的分界点叫**脊点（ridge point）**：

$$
I_{\text{ridge}} = \frac{P_{\text{peak}}}{B}
$$

> 📌 一句话记住：**$I < I_{\text{ridge}}$ 就是带宽墙，$I > I_{\text{ridge}}$ 就是计算墙。**

```
 性能 P
  ▲
  │            ________________  ← 平顶：compute-bound（卡算力 P_peak）
  │           /
  │          /  ← 斜坡：memory-bound（卡带宽，斜率 = B）
  │         /
  └────────●─────────────────▶ 算术强度 I
        I_ridge
```

为什么这张图重要？因为它告诉你**优化的天花板在哪**：
- 如果你在斜坡上（memory-bound），再怎么优化算法/减少计算都没用——**你得减少数据搬运，或提高带宽利用率**；
- 如果你在平顶上（compute-bound），优化访存没用——**你得减少计算量，或用更高吞吐的算力单元（如 Tensor Core）**。

**搞错了墙，方向就全错了。**

---

## 3. 为什么「GPU 总有 kernel」看不出瓶颈

回到开头的困惑。profiler 的 timeline 上「一直有 kernel」，反映的是 **GPU 占用率（occupancy/utilization）高**，但占用率高 ≠ 高效：

- 一个 memory-bound 的 kernel，计算单元大部分时间在 **stall（停顿）等 HBM 返回数据**。从 timeline 看，这个 kernel「在运行」（占着 GPU），但实际**有效算力利用率可能只有个位数百分比**。
- 也就是说，timeline 的「满」只能说明「没空闲」，**不能说明「跑得快」**。

> ⚠️ **关键认知**：判断「还有没有优化空间」，不要看「GPU 忙不忙 / 有没有 kernel」，要看 **带宽利用率** 或 **算力利用率**——实测吞吐距离硬件峰值还有多远。

所以那位同学的 timeline 分析**没错，但解读错了层次**：timeline 能告诉你「谁在跑、跑多久」，但要定位瓶颈，得进一步看每个 kernel 的 **memory throughput / compute throughput**（profiler 里有这些指标），算出它离 roofline 哪条边更近。

---

## 4. 怎么判断 / 测试：一套可操作的方法论

下面是定位瓶颈的标准流程，用伪代码描述（工具用 NVIDIA Nsight Compute、AMD rocprof，或框架自带 profiler 都行）：

```text
流程 1：把 kernel 按类别归并，找大头
─────────────────────────────────────
导出 profiler trace（含每个 GPU kernel 的耗时）
按算子类别聚合（GEMM / attention / norm / elementwise / ...）
对每类：总耗时、调用次数、占总时间百分比
→ 找出占大头的那 1~2 类，优化它们性价比最高
```

```text
流程 2：对大头 kernel 做 Roofline 判断
─────────────────────────────────────
对目标 kernel：
    估算 FLOPs（这步做了多少次乘加）
    估算 Bytes（读写了多少字节：输入/权重/输出）
    I = FLOPs / Bytes                      # 算术强度
    I_ridge = P_peak / B                   # 硬件脊点
    if I < I_ridge:
        瓶颈 = "memory-bound（带宽墙）"
        理论下界时间 = Bytes / B           # 搬完数据至少要这么久
    else:
        瓶颈 = "compute-bound（计算墙）"
        理论下界时间 = FLOPs / P_peak
```

```text
流程 3：算「利用率」，判断还有多少肉
─────────────────────────────────────
实测时间 = profiler 测得的 kernel 耗时
利用率 = 理论下界时间 / 实测时间          # 越接近 1 越到墙
if 利用率 < 0.7:
    "kernel 没喂满硬件，有优化空间"        # 改访存模式 / 调度 / 融合
elif 利用率 > 0.9:
    "已贴近硬件墙，这条路到顶了"           # 换思路，别死磕
```

> 💡 **技巧**：很多 profiler（如 Nsight Compute）直接给你 `Memory Throughput %` 和 `Compute (SM) Throughput %` 两个百分比——哪个高就卡哪个。这比自己估 FLOPs/Bytes 更快，但自己会估能帮你建立物理直觉。

---

## 5. 把框架套到 LLM 推理：prefill 和 decode 是两堵不同的墙

大模型自回归推理分两个阶段，**它们撞的墙完全不同**，这是理解 LLM 推理优化的核心：

### 5.1 Prefill（处理输入 prompt）—— 偏计算墙

一次性处理整段输入（比如几千个 token），内部是**大矩阵乘**（GEMM）和注意力。token 多 → 矩阵大 → 算术强度高 → 通常 **compute-bound**。

- 它决定 **TTFT（Time To First Token，首字延迟）**；
- 注意力是 $O(n^2)$，长输入时往往是 prefill 的最大头。

### 5.2 Decode（逐 token 生成）—— 典型带宽墙

生成阶段一次只算 **1 个 token**。但即使只算 1 个 token，也要把**整个模型的权重从显存读一遍**。于是：

$$
I_{\text{decode}} = \frac{\text{少量运算}}{\text{读整个模型权重的字节}} \;\approx\; \text{非常小}
$$

算术强度极低 → **铁板钉钉的 memory-bound**。decode 的速度几乎完全由「**把权重从显存搬一遍要多久**」决定：

$$
T_{\text{decode per token}} \;\gtrsim\; \frac{\text{每 token 需读取的权重字节数}}{B_{\text{HBM}}}
$$

这就是 **TPOT（Time Per Output Token，每个输出 token 的耗时）** 的理论下界。

> 📌 **划重点**：decode 是 memory-bound，瓶颈是**权重读取带宽**，不是算力。在 decode 上拼命优化「计算」是白费力气——计算单元本来就在等内存。

### 5.3 吞吐怎么由这两段决定

单条请求生成 $N_{\text{out}}$ 个 token 的总时间约为：

$$
T_{\text{total}} \approx \text{TTFT} + (N_{\text{out}} - 1)\times \text{TPOT}
$$

输出吞吐：

$$
\text{Throughput} \approx \frac{N_{\text{out}}}{\text{TTFT} + N_{\text{out}}\times \text{TPOT}}
$$

当输出很长（$N_{\text{out}}$ 大）时，$N_{\text{out}}\times\text{TPOT}$ 主导分母，于是：

$$
\text{Throughput} \xrightarrow{N_{\text{out}}\text{ 大}} \frac{1}{\text{TPOT}}
$$

**输出越长，吞吐越由 TPOT（也就是 decode 带宽）说了算。**

---

## 6. 对应到赛题：优化点到底在哪

很多大模型推理赛题的评测设定是：**单条请求（并发为 1）、固定且较长的输出长度**，在时延 SLA 约束下比吞吐。把第 5 节的结论套进去：

1. **吞吐 ≈ 1 / TPOT**（输出长 → decode 主导）→ **核心是降 TPOT**，其次是降长输入档的 TTFT。
2. **TPOT 是 memory-bound** → 要盯的是 **decode 阶段权重读取的带宽利用率**：你用的计算后端 / 注意力实现，有没有把 HBM 喂满？库的默认 kernel 在「逐 token」这种**又瘦又长的矩阵-向量乘**形状上，往往不是最优的。
3. **调度参数基本无效**：像「关闭 chunked prefill」「关闭 prefix caching」这类调度优化，是为**多请求 batch / 重复前缀**设计的。单请求、无重复前缀的场景下，它们基本是**杯水车薪**——方向不在调度。
4. **判断到没到顶的标尺**：用第 4 节的方法，算出 decode 的「带宽利用率」。利用率离峰值还远 → 有肉；已贴近 HBM 峰值 → 这条路到顶，得换思路或承认硬件天花板。

用伪代码把「赛题瓶颈定位」串起来：

```text
赛题瓶颈定位
─────────────────────────────────────
1. 确认评测口径：并发数、输出长度
2. if 输出长 and 并发=1:
       主瓶颈 = TPOT（decode, memory-bound）
       次瓶颈 = 长输入档的 TTFT（prefill, compute-bound）
3. 测 decode：每 token 权重读字节 / HBM 峰值带宽 = TPOT 地板
4. 带宽利用率 = TPOT地板 / 实测TPOT
5. if 利用率低: 优化 decode 的权重读 kernel（喂满带宽）
   else:        撞带宽墙，承认或换非带宽路线
```

---

## 7. 四个层次的优化，各自在打哪堵墙（原理版）

业界常把推理优化分成四层。理解了「两堵墙」，就能看清每层在干嘛：

- **模型层**（权重 / 显存）：减少**要搬的数据量**——量化（权重用更少 bit）、压缩。本质是**降带宽墙的压力**。⚠️ 注意：很多赛题禁止持久化量化/剪枝，且「运行时不改变读取字节数的伪量化」对 memory-bound 没用。
- **框架层**（KV-cache / 调度）：管理 KV cache、batch 调度。对**多请求**收益大；对单请求长输出，KV 读在 decode 里占比可能很小，收益有限。
- **算子层**（tuning / 融合）：让单个或多个 kernel 更高效——**算子融合**减少中间结果往返显存（降带宽墙）、kernel tuning 提升带宽/算力利用率。**memory-bound 场景下，融合和访存优化是主战场。**
- **硬件层**（Tensor Core / 低精度）：用专用矩阵单元和低精度提算力——主要帮 **compute-bound**（如 prefill 的 GEMM）。对 memory-bound 的 decode，低精度计算帮不上（瓶颈在访存不在算力），但低精度**存储**（减字节）能帮——前提是合规。

> 一句话：**先用 Roofline 判断每个热点撞的是哪堵墙，再去对应的层找手段。** 拿打 compute 的招去治 memory-bound，必然无效。

---

## 8. 在 HIP / 国产加速卡（DCU 等）上怎么落地

前面的「两堵墙 + Roofline + profile」方法论是**硬件无关**的——带宽墙的物理本质，在 NVIDIA 和 AMD / 海光上一模一样。但工具链和术语不同：国产 DCU 走的是 **ROCm / HIP** 体系（HIP 是对标 CUDA 的编程模型，`hipcc` 编译，绝大多数 CUDA 代码可一键 `hipify` 移植）。给一份对照和注意点。

### 8.1 术语 / 工具对照（CUDA → HIP / ROCm）

```
能力               CUDA (NVIDIA)        HIP/ROCm (AMD / 海光 DCU)
----------------   ------------------   ---------------------------
监控               nvidia-smi           rocm-smi / hy-smi(海光)
kernel profiler    Nsight Compute       rocprof / rocprofiler / omniperf
设备 / 架构信息    deviceQuery          rocminfo
编程模型           CUDA C++             HIP C++ (hipcc 编译)
线程束             warp = 32 线程       wavefront = 64 线程 (gfx9 wave64)
shared memory      __shared__           LDS (Local Data Share)
BLAS 库            cuBLAS/cuBLASLt      rocBLAS / hipBLASLt
注意力 / DNN       cuDNN                MIOpen
低精度矩阵单元     Tensor Core          Matrix Core (gfx9 的 MFMA/mmac 类指令)
```

### 8.2 在 HIP 上做 Roofline / 瓶颈判断

方法论和第 4 节完全一样，只是换工具：

- **抓 kernel 指标**：用 `rocprof` 导出 trace，或用 **omniperf**（AMD 的性能分析套件，能直接出 Roofline 图、给 memory/compute throughput），对应 Nsight Compute。
- **峰值带宽 $B$ 怎么拿**：一是查卡的 HBM 规格；二是写一个**纯读带宽探针**——一个「只把数据读进来、几乎不算」的 kernel，测它达成的 GB/s，这就是该卡**实际可持续的读带宽上限**（比理论规格更可信，用来当 Roofline 斜坡的真实斜率）。
- **判断逻辑不变**：`实测带宽 / 峰值带宽 = 利用率`，越接近 1 越到墙。

```text
HIP 上判断「decode 到没到带宽墙」
─────────────────────────────────────
探针带宽 = 跑「纯读 kernel」测得的可持续 GB/s     # 该卡真实上限
理论下界 = 每 token 权重字节 / 探针带宽
利用率   = 理论下界 / 实测 TPOT
if 利用率 ≈ 1: "已撞 HBM 墙，访存侧到顶"
else:          "kernel 没喂满带宽，还有肉"
```

### 8.3 HIP 编程里影响优化的关键差异

- **wavefront = 64**（gfx9）：跨线程规约、`__shfl` 类操作的宽度是 64 不是 32，搬移 CUDA kernel 时这点最容易错。
- **访存合并 / 对齐**：用宽 load（如 128-bit 的 `dwordx4`）保证 coalesced，对齐到 128B；流式只读数据可用 non-temporal load 绕开 cache。
- **double-buffer / 软件流水**：memory-bound kernel 提带宽利用率的核心手段——用 LDS 或寄存器做双缓冲，预取下一块数据与当前计算重叠，把 global load 延迟藏起来（这点 CUDA/HIP 通用）。
- **inline asm 与矩阵单元**：HIP 也支持 inline 汇编调矩阵核指令，但**不同代、不同厂商的指令助记符可能不同**（移植时编译器内建函数 `__builtin_*` 在某些定制工具链里可能未声明，需用对应汇编指令），这是国产卡移植的常见坑。
- **后端生态成熟度**：很多为 NVIDIA 高度优化的 kernel（如某些 flash attention 实现、库的特定路径），在 HIP 上可能落到 **Triton 通用实现** 或需重编译，性能未必最优——**要按你的实际形状 A/B 实测选后端**，别默认照搬。

### 8.4 国产 DCU（海光 gfx9 系）部署注意

- 容器必须映射设备节点：`--device=/dev/kfd --device=/dev/dri`，否则框架看不到卡。
- 架构 override：`HSA_OVERRIDE_GFX_VERSION` 要和实际 gfx 架构号对应（`rocminfo` 查），填错算子会崩。
- **库的形状敏感性**：`rocBLAS` / `hipBLASLt` 在不同 batch / 矩阵形状上表现可能和 NVIDIA 很不一样——尤其推理 **decode 那种 M=1 的瘦长矩阵-向量乘**，库的默认 kernel 选择不一定最优，**务必 A/B**。
- **新算子库的适配面**：一些为较新架构优化的算子库（如 AITER）在老 gfx 架构上可能反而更慢，按实测开关，别盲目开。

> 💡 **一句话**：换到 HIP / 国产卡，**方法论（Roofline 判墙、盯带宽利用率）一个字不用改**，改的只是工具（rocprof / omniperf）、要注意 wave64 与库后端选择。**「带宽墙」是 HBM 的物理属性，decode 的 memory-bound 不会因为换成 HIP 就消失**——这也是为什么国产卡上做 LLM 推理优化，主战场同样是「把权重读带宽喂满」。

---

## 9. 推荐参考（GitHub / 资料）

- **vLLM**：`github.com/vllm-project/vllm` —— 主流推理框架，PagedAttention、连续批处理、CUDA Graph，读它的 attention/线性层实现能学到工程化的瓶颈处理。
- **FlashAttention**：`github.com/Dao-AILab/flash-attention` —— 注意力的访存优化经典（tiling + online softmax 减少 HBM 往返），理解「算子融合降带宽墙」的范本。
- **flash-linear-attention (FLA)**：`github.com/fla-org/flash-linear-attention` —— 线性注意力 / 状态空间模型的高效 kernel，新架构（Mamba/GatedDeltaNet 等）的递归 decode 优化。
- **NVIDIA Nsight Compute**：官方 kernel 级 profiler，直接给 Memory/Compute Throughput，判断瓶颈的首选工具（AMD 对应 `rocprofiler` / `rocprof`）。
- **Roofline 模型原文**：Williams et al., *Roofline: An Insightful Visual Performance Model* (CACM 2009) —— 想吃透 roofline 看这篇。
- **mit-han-lab** 系列（`github.com/mit-han-lab`）：量化、稀疏、KV cache 等推理优化工作的集合，竞赛找思路的好去处。
- **ROCm / HIP**（`github.com/ROCm/ROCm`、`github.com/ROCm/HIP`）：AMD / 国产卡的开源计算栈；CUDA→HIP 移植看 HIP 文档与 `hipify` 工具。
- **omniperf**（`github.com/ROCm/omniperf`）：ROCm 上的性能分析 + Roofline 工具，对应 NVIDIA 的 Nsight Compute，国产卡判瓶颈用它。
- **Triton**（`github.com/triton-lang/triton`）：跨 NVIDIA / AMD 的 kernel 语言，很多框架的算子用它写，HIP 后端也能跑，是看「融合 kernel 怎么写」的好入口。

---

## 10. 小结

1. GPU 有两堵墙：**计算墙（compute-bound）** 和 **带宽墙（memory-bound）**，由算术强度 $I$ 与脊点 $I_{\text{ridge}}=P_{\text{peak}}/B$ 决定。
2. **「GPU 一直有 kernel 在跑」不能判断瓶颈**——要看带宽 / 算力**利用率**，timeline 的「满」只是「没空闲」。
3. 用 **Roofline + profiler** 三步走：归并热点 → 判断撞哪堵墙 → 算利用率看还有多少肉。
4. LLM 推理：**prefill 偏计算墙（影响 TTFT）**，**decode 是带宽墙（影响 TPOT）**；输出越长，吞吐越由 **1/TPOT** 决定。
5. 单请求长输出的赛题：**主攻 decode 的权重读带宽利用率**，调度参数基本无效；用带宽利用率判断有没有到硬件天花板。

> 觉得有用点个赞👍收藏⭐。看懂「两堵墙」，你做推理优化就不会再「拿错锤子砸错钉子」了。

---

<!--
投稿建议：
标题：搞懂 GPU 推理的两堵墙：带宽瓶颈 vs 计算瓶颈（Roofline 实战判断）
标签：GPU优化 / 大模型推理 / Roofline / 性能分析 / CUDA
专栏：大模型推理优化入门
摘要：GPU 一直在跑 kernel 就没优化空间了吗？用 Roofline 和 profiler 判断你撞的是带宽墙还是计算墙，搞懂 prefill/decode 两个阶段的瓶颈本质。
-->
