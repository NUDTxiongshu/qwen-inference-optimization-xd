# 第三课：vLLM 和 PagedAttention 到底在优化什么？

适合对象：已经理解第一课（token/tokenizer/embedding/logits/自回归生成）和第二课（Transformer/Attention/QKV/KV Cache/prefill/decode/TTFT/TPOT）的计算机专业本科生。

本课目标：理解 vLLM 和 PagedAttention 主要不是优化模型能力，而是优化推理服务中的 KV Cache 显存管理、请求调度和批处理效率。

---

## 目录

- [1. 快速复习](#1-快速复习)
- [2. vLLM 为什么存在](#2-vllm-为什么存在)
- [3. 朴素 KV Cache 管理方法的三大问题](#3-朴素-kv-cache-管理方法的三大问题)
- [4. 什么是显存碎片](#4-什么是显存碎片)
- [5. PagedAttention 的核心思想](#5-pagedattention-的核心思想)
- [6. PagedAttention 怎么存 KV Cache](#6-pagedattention-怎么存-kv-cache)
- [7. Attention 怎么找到正确的 KV](#7-attention-怎么找到正确的-kv)
- [8. 三个请求的完整例子](#8-三个请求的完整例子)
- [9. block size 的取舍](#9-block-size-的取舍)
- [10. block 回收为什么重要](#10-block-回收为什么重要)
- [11. vLLM 的调度器](#11-vllm-的调度器)
- [12. continuous batching](#12-continuous-batching)
- [13. 为什么 batching 能提高吞吐](#13-为什么-batching-能提高吞吐)
- [14. Prefill 和 Decode 调度的冲突](#14-prefill-和-decode-调度的冲突)
- [15. 和先导杯比赛的连接](#15-和先导杯比赛的连接)
- [16. 诊断表：从指标判断瓶颈](#16-诊断表从指标判断瓶颈)
- [17. 常见误区](#17-常见误区)
- [18. 本课小结](#18-本课小结)
- [19. 自测题](#19-自测题)
- [20. 下一课预告](#20-下一课预告)

---

## 1. 快速复习

大模型一次推理请求的基本流程：

```text
用户请求
   |
   v
Tokenizer：文本 -> token IDs
   |
   v
Prefill：处理整个 prompt
   |
   v
建立 KV Cache
   |
   v
输出第一个 token
   |
   v
Decode：一个 token 一个 token 继续生成
   |
   v
输出结束
```

对应指标：

| 概念            | 含义                       | 主要影响          |
| --------------- | -------------------------- | ----------------- |
| Prefill         | 一次性处理输入 prompt      | TTFT              |
| Decode          | 一个 token 一个 token 生成 | TPOT              |
| KV Cache        | 保存历史 token 的 K/V      | 显存、TPOT、P99   |
| TTFT            | Time To First Token        | 首 token 延迟     |
| TPOT            | Time Per Output Token      | 每 token 生成速度 |
| output tokens/s | 每秒输出多少 token         | 吞吐              |
| P99             | 最慢 1% 附近的尾部延迟     | 稳定性            |

> 一句话：Prefill 决定第一个 token 来得快不快。Decode 决定后续 token 生成得快不快。KV Cache 决定长上下文下显存和带宽压力大不大。

---

## 2. vLLM 为什么存在

大模型推理服务的核心问题是：

> **GPU 很贵，显存也很贵，但显存经常被浪费。**

不同请求的长度完全不一样：

| 请求 | Prompt 长度 |    输出长度 |
| ---- | ----------: | ----------: |
| A    |  100 tokens |   50 tokens |
| B    | 2000 tokens |  100 tokens |
| C    |   50 tokens | 2000 tokens |
| D    |  800 tokens |   30 tokens |

它们都需要 KV Cache，但 KV Cache 的大小随序列长度不断增长。

如果普通方式提前给每个请求分配一大块显存：

```text
请求 A: [用了][用了][空][空][空][空]
请求 B: [用了][用了][用了][用了][空]
请求 C: [用了][空][空][空][空][空]
```

三个问题：

| 问题         | 后果                 |
| ------------ | -------------------- |
| 请求长度不同 | 很难提前知道分配多大 |
| 预留太大     | 显存浪费             |
| 预留太小     | 生成中途可能不够     |
| 要求连续显存 | 容易碎片化           |
| 显存利用率低 | batch 变小，吞吐下降 |

所以 vLLM 的一个重要目标就是：**更高效地管理 KV Cache 显存**。

---

## 3. 朴素 KV Cache 管理方法的三大问题

### 方法一：按最大长度预分配

例如系统允许最大上下文 32768 tokens。每个请求一进来就给 32768 的 KV Cache 空间。

| 请求 | 实际用到 token | 分配的空间 | 浪费   |
| ---- | -------------: | ---------: | ------ |
| A    |           1000 |      32768 | 很多   |
| B    |           4000 |      32768 | 很多   |
| C    |          16000 |      32768 | 一半   |
| D    |          32000 |      32768 | 较少   |

> 类比：每个客人给总统套房，即使只住一人一晚。房间很快满了，但大量空间空置。

### 方法二：按当前长度分配连续空间，不够再扩容

请求开始时按实际 token 数分配，生成更多 token 后扩容。

问题：如果原位置后面没有连续空闲空间，就要：

```text
找一块更大的连续空间
复制整个旧 KV Cache
释放旧空间
```

KV Cache 本就很大，复制又慢又占带宽。

### 方法三：估着分配，不太多也不太少

比如估计这个请求可能用 4096 tokens，就给 4096。

问题：

```text
估小了：不够用，要搬迁
估大了：浪费
```

而且连续空间分配容易碎片化。

---

## 4. 什么是显存碎片

用电影院座位理解：

```text
一排座位：
[空][空][占][空][空][空][占][空]
```

现在来了一个小组，要坐 4 个连续座位。

空位总数 = 6。但连续空位最多 3 个。

所以坐不下。

这就是碎片：

> 总空闲空间够，但不连续，无法满足大块连续分配。

显存同理。KV Cache 如果要求连续空间，可能出现：

```text
总显存还有空闲
但没有足够大的连续块
新请求进不来
长请求扩容失败
系统不得不整理/搬迁
P99 延迟变差
```

---

## 5. PagedAttention 的核心思想

PagedAttention 借鉴操作系统的虚拟内存分页。

操作系统中，程序看到的是连续虚拟地址，物理内存可以分散存放：

```text
程序看到的逻辑内存：
[ page 0 ][ page 1 ][ page 2 ][ page 3 ]

真实物理内存：
[ page 2 ][空][ page 0 ][ page 3 ][空][ page 1 ]
```

中间靠页表映射：

```text
逻辑 page 0 -> 物理位置 2
逻辑 page 1 -> 物理位置 5
逻辑 page 2 -> 物理位置 0
逻辑 page 3 -> 物理位置 3
```

PagedAttention 用同样思路管理 KV Cache：

> **把每个请求的 KV Cache 切成固定大小的 block。**
> **逻辑上 token 序列连续，物理 block 可以不连续。**
> **靠 block table 做映射。**

---

## 6. PagedAttention 怎么存 KV Cache

假设 block size = 4 tokens。

请求 A 有 10 个 token：

```text
逻辑 token 序列：
A1 A2 A3 A4 A5 A6 A7 A8 A9 A10
```

按 4 个 token 一块切：

```text
逻辑 block 0: A1 A2 A3 A4
逻辑 block 1: A5 A6 A7 A8
逻辑 block 2: A9 A10 空 空    <= 最后一块没满，尾部浪费
```

物理显存中的 block 池：

```text
位置 0: [B1 B2 B3 B4]
位置 1: [A5 A6 A7 A8]
位置 2: [空 空 空 空]
位置 3: [A1 A2 A3 A4]
位置 4: [C1 C2 C3 C4]
位置 5: [A9 A10 空 空]
位置 6: [空 空 空 空]
```

请求 A 的 block table：

```text
逻辑 block 0 -> 物理位置 3
逻辑 block 1 -> 物理位置 1
逻辑 block 2 -> 物理位置 5
```

所以 A 逻辑上连续的 token 序列：

```text
A1 A2 A3 A4 A5 A6 A7 A8 A9 A10
```

物理上分散在：

```text
位置 3, 位置 1, 位置 5
```

---

## 7. Attention 怎么找到正确的 KV

问题：如果 KV Cache 物理不连续，Attention 怎么读历史 K/V？

答案：通过 block table。

假设要读第 7 个 token 的 KV（从 0 开始编号索引为 6）。

```text
block size = 4
逻辑 block id  = 6 // 4 = 1
block 内偏移   = 6 % 4  = 2
```

查 block table：

```text
逻辑 block 1 -> 物理位置 1
```

就去物理位置 1 的 block 里找第 2 个 K/V。

流程：

```text
要读 token i 的 KV
   |
   v
i // block_size  = 逻辑 block id
i %  block_size  = block 内偏移
   |
   v
查 block table 找物理 block
   |
   v
在物理 block 内用偏移取 K/V
```

三句话：

```text
逻辑连续
物理不连续
靠 block table 连接
```

---

## 8. 三个请求的完整例子

block size = 4 tokens。

三个请求：

| 请求 | token 数 | 需要 block |
| ---- | -------: | ---------: |
| A    |       10 |          3 |
| B    |        5 |          2 |
| C    |        8 |          2 |

逻辑分块：

```text
A: [A1 A2 A3 A4] [A5 A6 A7 A8] [A9 A10 空 空]
B: [B1 B2 B3 B4] [B5 空 空 空]
C: [C1 C2 C3 C4] [C5 C6 C7 C8]
```

物理 block 池：

```text
位置 0: B1 B2 B3 B4
位置 1: A5 A6 A7 A8
位置 2: C5 C6 C7 C8
位置 3: A1 A2 A3 A4
位置 4: B5 空 空 空
位置 5: C1 C2 C3 C4
位置 6: A9 A10 空 空
位置 7: 空 空 空 空
```

各自 block table：

```text
请求 A:
逻辑 0 -> 物理 3
逻辑 1 -> 物理 1
逻辑 2 -> 物理 6

请求 B:
逻辑 0 -> 物理 0
逻辑 1 -> 物理 4

请求 C:
逻辑 0 -> 物理 5
逻辑 1 -> 物理 2
```

关键结论：

> 只要有空 block 就能分配，不需要找一大块连续空间。物理可以乱序。

---

## 9. block size 的取舍

block size 不是越大越好，也不是越小越好。

### block 太大

假设 block size = 1024 tokens。请求只用 1100 tokens，需要 2 个 block：

```text
block 0: 1024 用满
block 1: 只用 76，浪费 948
```

| 优点                   | 缺点           |
| ---------------------- | -------------- |
| block 数少，block table 小 | 尾部浪费大     |
| 管理开销低             | 显存利用率下降 |

### block 太小

假设 block size = 1 token。几乎没有尾部浪费。

| 优点             | 缺点                   |
| ---------------- | ---------------------- |
| 空间浪费少       | block 数巨大，table 大   |
| 分配灵活         | 管理和索引开销高       |
|                  | kernel 访问可能更复杂   |

### 所以是折中

| block size | 优点           | 缺点             |
| ---------- | -------------- | ---------------- |
| 太大       | 管理简单，表小 | 尾部浪费多       |
| 太小       | 空间利用率高   | 管理和访问开销高 |
| 适中       | 平衡浪费和开销 | 需要根据场景调参 |

比赛里如果允许调整相关策略，需结合：

```text
长上下文场景
单并发 / 低并发
不同 bucket 长度
DCU 显存带宽
kernel 访问效率
```

选择更合适的策略。

---

## 10. block 回收为什么重要

请求结束后，它占用的 KV block 应该释放。

请求 B 完成：

```text
B: 逻辑 0 -> 物理 0，逻辑 1 -> 物理 4
```

释放后：

```text
物理位置 0: 空
物理位置 4: 空
```

放回空闲池：

```text
free pool = [0, 4, 7, ...]
```

新请求可以复用。

如果回收慢或管理不好：

```text
显存明明空出来了
系统暂时用不上
新请求等待
P99 变差
```

所以 block allocation / recycle 是比赛可能关注的点。

---

## 11. vLLM 的调度器

PagedAttention 解决 KV Cache 管理。但推理服务还要解决：**哪些请求什么时候跑？**

一个时刻服务里可能有：

```text
请求 A：正在 prefill，prompt 很长
请求 B：decode 第 20 个 token
请求 C：decode 第 3 个 token
请求 D：刚进来，等待 prefill
请求 E：快结束了
```

调度器要决定：

| 调度器考虑什么       | 为什么重要                |
| -------------------- | ------------------------- |
| 哪些请求一起 decode  | 合 batch，提高 GPU 利用率 |
| 谁需要新的 KV block  | 避免显存超限              |
| 谁完成了             | 及时回收 block            |
| 谁太长               | 避免拖慢其他请求          |
| TTFT / TPOT 是否变差 | 不能只追求吞吐            |

---

## 12. continuous batching

普通 batching：

```text
收集一批请求
一起跑
等全部结束
再跑下一批
```

问题：有的请求很短，有的很长。短请求会被长请求拖住。

```text
A 只需生成 10 tokens
B 需要生成 1000 tokens

如果必须等 batch 全结束，
A 早就完成了，但资源和释放都不灵活
```

Continuous batching 的思路：

> **每一步 decode 后，动态更新 batch。完成的退出，新请求加入。**

```text
step 1: decode [A, B, C]
A 完成

step 2: decode [B, C, D]
C 完成

step 3: decode [B, D, E]
```

GPU 更持续地有活干。

---

## 13. 为什么 batching 能提高吞吐

GPU 擅长并行。一次只处理一个请求的一个 token，GPU 可能吃不饱。

把多个请求的 decode step 合在一起：

```text
[A 下一步, B 下一步, C 下一步, D 下一步]
```

形成 batch，GPU 一次处理多个 token。利用率更高。

类比食堂打饭：

```text
一个人来 -> 师傅打一份
十个人排队 -> 连续操作，效率更高
```

但人不是越多越好。队伍太长：

```text
后面的人等待太久
拥堵
体验变差
```

对应推理：

| batch 太大可能导致 | 后果         |
| ------------------ | ------------ |
| 显存不够           | OOM 或等待   |
| 单步耗时变长       | TPOT 变差    |
| 新请求排队         | TTFT 变差    |
| 长请求占资源       | 短请求被拖慢 |
| 尾部请求很慢       | P99 变差     |

---

## 14. Prefill 和 Decode 调度的冲突

| 阶段    | 特点                                   |
| ------- | -------------------------------------- |
| Prefill | 一次处理很多 prompt tokens，计算量大   |
| Decode  | 每个请求一次生成一个 token，频繁重复   |

如果系统一直跑长 prefill：

```text
新请求首 token 可能快
但 decode 请求可能被饿死
TPOT 变差
```

如果一直优先 decode：

```text
已有请求输出稳定
但新请求 prefill 等待
TTFT 变差
```

调度器要平衡：

```text
prefill 不能压死 decode
decode 也不能让新请求永远进不来
```

这和比赛 SLA 很相关。

---

## 15. 和先导杯比赛的连接

先导杯初赛关注：

```text
Qwen3.5-27B
长上下文（4K-8K、8K-16K、16K-32K）
vLLM
国产 DCU
单卡
concurrency = 1
```

虽然并发是 1，但长上下文 KV Cache 仍然关键：

```text
16K-32K prompt -> 巨大 KV Cache
decode 每步读大量历史 K/V
影响 TPOT、output tokens/s、HBM 带宽
长 prefill 影响 TTFT
```

可能优化方向：

| 方向                        | 可能改善                     |
| --------------------------- | ---------------------------- |
| prefill attention/kernel    | 降低 TTFT                    |
| decode attention/kernel     | 降低 TPOT，提高 tokens/s     |
| KV Cache layout             | 提高读取效率                 |
| block 分配/回收             | 降低碎片和管理开销           |
| 减少 Python 调度开销        | 降低服务端 overhead          |
| operator fusion             | 减少 kernel launch           |
| 低精度 KV Cache / attention | 降低显存带宽，守住准确率     |

比赛核心约束：

```text
更高 output tokens/s
        +
TTFT P99 不超 SLA
        +
TPOT P99 不超 SLA
        +
准确率不能明显下降
        +
不能改变模型语义
```

---

## 16. 诊断表：从指标判断瓶颈

| 现象                            | 可能问题                                               | 关注方向                         |
| ------------------------------- | ------------------------------------------------------ | -------------------------------- |
| TTFT 很高，TPOT 正常            | prefill 慢，长 prompt attention 慢，KV 初始化慢        | prefill kernel, memory alloc     |
| TTFT 正常，TPOT 很高            | decode 慢，KV Cache 读取慢，显存带宽瓶颈               | decode kernel, KV Cache layout   |
| TTFT 和 TPOT 都高               | 长上下文整体压力大，显存/带宽/调度都有问题             | 全面分析                         |
| output tokens/s 低，TPOT 不算差 | prefill 占比太大，或输出太短被 TTFT 拉低               | prefill 优化                     |
| P99 很差，平均值还行            | 尾部偶发慢，内存碎片，调度抖动，block 分配等待         | allocator, recycle, 异常 profiling |

---

## 17. 常见误区

| 误区                                        | 正确认识                               |
| ------------------------------------------- | -------------------------------------- |
| vLLM 会让模型更聪明                         | 不会，主要提升推理服务效率             |
| PagedAttention 是新的 Transformer Attention | 是 KV Cache 管理和访问方式，不是新模型 |
| 显存占满就是好用                            | 不一定，可能是浪费或碎片               |
| block 越大越好                              | 不一定，尾部浪费增加                   |
| block 越小越好                              | 不一定，元数据和访问开销增加           |
| batch 越大越好                              | 不一定，可能让 TTFT/TPOT/P99 变差      |
| 只优化平均速度就行                          | 不行，比赛会看 P99 SLA                 |
| 有 KV Cache 后长上下文就不慢了              | 仍然要读大量历史 KV                    |
| 并发为 1 就不需要关心 KV Cache               | 仍然需要，长上下文单请求压力也大       |

---

## 18. 本课小结

核心因果链：

```text
Transformer 推理慢
不只是因为计算多
也因为 KV Cache 很大
```

朴素 KV Cache 管理的问题：

```text
预留浪费
连续空间困难
显存碎片
动态增长麻烦
```

PagedAttention 的思路：

```text
KV Cache 切成固定 block
逻辑连续，物理可分散
block table 做映射
按需分配，及时回收
```

vLLM 在此基础上做：

```text
KV Cache 管理
block 分配/回收
continuous batching
prefill/decode 调度
```

最终目标：

```text
更高 output tokens/s
控制 TTFT
控制 TPOT
控制 P99
守住准确率
```

---

## 19. 自测题

<details>
<summary><b>1. vLLM 主要优化模型能力，还是推理服务效率？</b></summary>

推理服务效率。vLLM 不改变模型参数和输出语义。
</details>

<details>
<summary><b>2. 为什么 KV Cache 不适合用一大块连续显存管理？</b></summary>

因为请求长度不同且动态增长。连续空间容易预留浪费、碎片化、扩容时需要复制。
</details>

<details>
<summary><b>3. PagedAttention 和操作系统分页有什么相似点？</b></summary>

都通过 block/page table 将逻辑连续映射到物理不连续，减少对大块连续空间的需求。
</details>

<details>
<summary><b>4. block 太大有什么问题？</b></summary>

尾部浪费大。比如 block=1024，请求只用 1100 tokens 时第二个 block 浪费约 948。
</details>

<details>
<summary><b>5. block 太小有什么问题？</b></summary>

block 数巨大，block table 大，管理和 kernel 访问开销高。
</details>

<details>
<summary><b>6. 为什么 batch 不是越大越好？</b></summary>

batch 太大可能导致显存不够、单步耗时变长（TPOT 变差）、新请求排队（TTFT 变差）、P99 恶化。
</details>

<details>
<summary><b>7. 为什么比赛不能只看 output tokens/s？</b></summary>

还要看 TTFT P99 和 TPOT P99 SLA 是否满足，准确率是否下降。只追求吞吐可能牺牲稳定性和准确性。
</details>

<details>
<summary><b>8. 如果 P99 很差，可能和哪些因素有关？</b></summary>

显存碎片、block 分配等待、部分长度触发慢路径、调度不稳定、batching 策略导致尾部请求被拖慢。
</details>

<details>
<summary><b>9. 如果 TPOT 很差，优先怀疑 prefill 还是 decode？</b></summary>

优先怀疑 decode。TPOT 主要受 decode 阶段影响，可能是 KV Cache 读取慢或 decode kernel 效率低。
</details>

<details>
<summary><b>10. continuous batching 比普通 batching 好在哪里？</b></summary>

普通 batching 要等整批完成才更新；continuous batching 每一步 decode 后可以动态加入/退出请求，GPU 利用率更高，短请求不会被长请求拖死。
</details>

---

## 20. 下一课预告

**第四课：第一次上手比赛环境——如何跑 baseline、看日志、读 benchmark 指标**

内容预告：

- 如何登录 SCNet、克隆镜像、创建容器
- 如何下载 vLLM 源码、Qwen3.5-27B 权重、测试数据
- 如何编译安装 vLLM
- 如何启动推理服务
- 如何跑 `run_throughput.sh` 和 `run_accuracy.sh`
- 如何解读输出日志
- 如何建立 baseline 性能表（分 bucket、记录 TTFT P99 / TPOT P99 / output tokens/s）
- hipprof 基本使用
