# Qwen3.5-27B 模型流程课：从 token ID 到 logits

> 面向读者：大模型零基础，但想知道一次请求进入 Qwen3.5-27B 后，数据怎样一步步从整数 token ID 变成 logits。
>
> 学习方式：本文先讲概念、原因、数据流、图和例子；每节最后才给"源码验真"。源码不是正文主线，只用来证明本文没有凭空编故事。

## 0. 先看一张全模型地图

一次语言模型推理，本质上是在回答一个问题：**给定前面的 token，下一个 token 更可能是谁？**

我们用一个贯穿全文的小例子：

- Prompt 已经被 tokenizer 切成 4 个 token：`A B C D`。
- Prefill 阶段一次处理这 4 个 prompt token。
- Prefill 结束会得到预测第 5 个 token 的 logits；下游选出第 5 个 token `E` 后，第一次 Decode 再处理 `E`，继续预测第 6 个 token。
- 本文只讲模型内部到 `logits` 为止；从 logits 选出最终 token 的采样/贪心选择在下游。

```mermaid
flowchart LR
    A[文字 prompt] --> B[tokenizer<br/>切成 token ID]
    B --> C["input_ids<br/>形状 [T]"]
    C --> D["Embedding<br/>token ID 查表成向量"]
    D --> E["hidden_states<br/>形状 [T,H]"]
    E --> F["Decoder Layer x N<br/>Full Attention 或 GDN + MLP"]
    F --> G[Final RMSNorm]
    G --> H[lm_head]
    H --> I["logits<br/>形状 [要预测的位置数,V]"]
    I --> J[采样/贪心选择<br/>得到真正 token]
```

ASCII 兜底图：

```text
token IDs [T]
    |
    v
Embedding 查表
    |
    v
hidden_states [T, H]  H 在当前部署观察为 5120
    |
    v
多层 Decoder Layer
    |      每层 = RMSNorm -> Full Attention 或 GDN -> RMSNorm -> MLP
    v
Final RMSNorm
    |
    v
lm_head / LogitsProcessor
    |
    v
logits [需要预测的位置数, V]  # V 是词表大小
```

先记住四个形状：

| 名字 | 形状 | 小白解释 |
|---|---|---|
| `input_ids` | `[T]` | 本次被模型处理的 token ID 列表。 |
| `positions` | `[T]` | 每个 token 在自己序列里的位置编号。 |
| `hidden_states` | `[T,H]` | 每个 token 当前的隐藏表示；当前部署观察 `H=5120`。 |
| `logits` | `[要预测的位置数,V]` | 对词表中每个候选 next token 的未归一化分数。 |

> 准确性边界：`5120` 来自当前部署的形状证据；`64 层 / 16 个 Full Attention / 48 个 GDN` 来自某次配置证据。它们不是所有 Qwen3.5 部署都写死的宇宙常量。

学完本节应能回答：

1. 为什么 logits 还不是最终 token？
2. `hidden_states [T,H]` 中的 `T` 和 `H` 分别是什么意思？
3. 模型主体和采样/贪心选择是不是同一件事？

源码验真：

- 顶层 `forward()` 返回 hidden states；`compute_logits()` 再调用 `lm_head` 和 `LogitsProcessor` 得到 logits。
- `Qwen3_5Model` 创建 embedding、layers、final norm；层数来自运行时配置。
- vLLM 模型主干常以 packed token 行传递张量，所以正文用 `[T,H]` 而不是教科书里常见的显式 padded `[B,S,H]`。

---

## 1. 贯穿示例：4 个 prompt token 做 Prefill，第 5 个 token 做 Decode

### 它是什么

Prefill 和 Decode 是同一个模型的两种工作形态：

- **Prefill**：已有 prompt 一次性进模型，建立后续生成要复用的历史状态。
- **Decode**：每轮只处理新生成的 token，但会读 Prefill 留下的历史信息。

### 为什么需要

如果生成第 5、6、7 个 token 时，每一步都重新计算前面所有 token，会非常浪费。模型有两种复用历史的方式：

- **Full Attention** 把 key/value 向量存进 **KV Cache**（就像一个"历史便签本"，后面可以直接翻看）。Decode 时新 token 的 query 直接去翻这本便签，不用重写。
- **GDN**（Gated Delta Net，第 6 节会详细教）是另一种模块，它不走 KV Cache，而是把历史压缩成**recurrent state**——"recurrent"意思是不断自我更新的记忆状态。可以想象成一个活页夹：每处理一个 token，就把新信息更新进活页夹，但不需要保留整本历史便签。Decode 时 GDN 直接读这个活页夹（conv_state / ssm_state），再写回更新后的版本。

所以 Decode 只需处理新 token，再复用历史，不用每步重跑全文。

### 输入/输出

| 阶段 | 输入示意 | `positions` | 主干 hidden_states |
|---|---|---|---|
| Prefill | `A B C D` | `[0,1,2,3]` | 约 `[4,5120]` |
| 第一次 Decode | 已有 `A B C D`，新处理 `E` 的输入行 | 通常 `[4]` | 约 `[1,5120]` |

> 这里的 `A B C D E` 是 token 位置示意，不代表具体中文字符。真实输入是整数 token ID，例如 `[101, 202, 303, 404]`。

### 流程图

```mermaid
flowchart TB
    A[Prefill 输入: A B C D] --> B[input_ids: 4 行]
    B --> C[positions: 0 1 2 3]
    C --> D[Embedding + Decoder Layers]
    D --> E[写入 Full Attention KV Cache]
    D --> F[写入 GDN conv_state / ssm_state]
    E --> G[Decode 第一步]
    F --> G
    G --> H[只处理新位置 position=4]
    H --> I[得到预测下一个 token 的 logits]
```

具体数据示意：

```text
Prefill:
  input_ids  = [id(A), id(B), id(C), id(D)]   shape [4]
  positions  = [0,     1,     2,     3    ]   shape [4]
  hidden     = 4 行向量，每行 5120 维             shape [4,5120]

Decode 第一步:
  input_ids  = [id(E)]                         shape [1]
  positions  = [4]                             shape [1]
  hidden     = 1 行向量，每行 5120 维             shape [1,5120]
```

### 常见误解

- 误解：Prefill 和 Decode 是两个不同模型。  
  正解：它们用同一套层，只是本次处理的 token 数和历史状态复用方式不同。
- 误解：Decode 完全不看 prompt。  
  正解：Decode 不重新逐行计算 prompt，但会通过 KV Cache / GDN state 使用 prompt 的历史信息。
- 误解：所有 hidden_states 行都会直接用于生成。  
  正解：vLLM 常只选择需要预测位置的隐藏状态去算 logits。

学完本节应能回答：

1. Prefill 为什么通常是多 token？
2. Decode 为什么通常每轮只有一行新 token？
3. KV Cache 和 GDN state 解决的共同问题是什么？

源码验真：

- Full Attention 的核心模块会读写 attention cache。
- GDN 路径在 Prefill 中走 chunk/recurrent 更新，在 Decode 中走 recurrent update 或 packed decode fast path。
- `LogitsProcessor` 接收最终 hidden states，但实际哪些位置需要 logits 由上游调度/选择逻辑决定。

---

## 2. positions：模型怎样知道"第几个 token"

### 它是什么

`positions` 是 **每个 token 在自身序列中的位置编号**。

在贯穿示例中：

- Prefill 处理 `A B C D`：`positions = [0,1,2,3]`。
- 第一次 Decode 处理第 5 个位置：`positions = [4]`。

它不是：

| 不是这个 | 为什么不是 |
|---|---|
| token ID | token ID 表示"这个词/片段是谁"；position 表示"它站在第几个位置"。 |
| 显存地址 | position 不指向物理内存。 |
| packed tensor 数组下标 | packed 后的行号可能混合多个请求；position 仍是请求内部序列位置。 |
| 全局请求编号 | 每个请求都有自己的 0、1、2、3…… |

### 为什么需要

只看 token 内容，模型分不清顺序。例如：

```text
句子 1: 猫 追 老鼠
句子 2: 老鼠 追 猫
```

token 内容类似，但顺序不同，含义相反。Qwen3.5 的 Full Attention 用 RoPE 把 `positions` 注入 Q/K，让 attention 分数知道相对顺序。

### 输入/输出

| 输入 | 输出/作用 |
|---|---|
| `positions [T]` | 给每个 token 一个位置信号。 |
| Q/K 向量 | 被 RoPE 按 position 旋转，变成 position-aware Q/K。 |

### 流程图

```mermaid
flowchart LR
    A[请求已计算 token 数<br/>num_computed_tokens] --> C[positions]
    B[本次调度内局部 arange<br/>0,1,2,...] --> C
    C --> D[RoPE]
    E[Q 向量] --> D
    F[K 向量] --> D
    D --> G[带位置信息的 Q/K]
    G --> H[Attention 分数能感知顺序]
```

具体数据示意：

```text
同一个请求：
  Prefill 还没算过历史 token:
    num_computed_tokens = 0
    arange = [0,1,2,3]
    positions = [0,1,2,3]

  第一次 Decode 前已经算过 4 个 token:
    num_computed_tokens = 4
    arange = [0]
    positions = [4]
```

### RoPE 具体怎么把位置信息"写进"Q/K？

上面说了"RoPE 把 Q/K 按 position 旋转"，但旋转具体是什么意思？

Q 和 K 的向量很长（比如 128 个数）。RoPE 把这 128 个数分成 64 对，每对看成二维平面上的一个点 `(x, y)`：

```text
Q 向量（简化成 8 个数来示意）:
  [0.2, -0.5,  0.8, -0.1,  0.3,  0.7, -0.4,  0.6]
    ^^^^^^^^^    ^^^^^^^^^    ^^^^^^^^^    ^^^^^^^^^
    第 0 对      第 1 对      第 2 对      第 3 对
```

然后对每一对，根据 position 旋转一个角度：

- position=0 → 旋转 0°（不转）
- position=1 → 每对按自己的"转速"转一点点
- position=4 → 转更多

不同对转的速度不同：第 0 对转得慢（适合感知"远处"的位置关系），第 3 对转得快（适合感知"近处"的精确位置）。

**为什么要旋转？** 因为 attention 计算的是 Q 和 K 的点积。如果同一个词在位置 0 和位置 4 的 Q/K 完全一样，模型就分不出"前面的猫"和"后面的猫"。把 Q/K 按位置旋转后，位置 0 的 Q 和位置 4 的 K 做点积时会自动产生一个**只和位置差有关**的偏向，模型不需要额外记"现在第几个"。

```text
同一 token 在不同位置，Q 向量会不同：

position=0 的 Q:  [ 0.20, -0.50,  0.80, -0.10,  0.30,  0.70, -0.40,  0.60]
                      ^第0对不动      ^第1对不动       ^第2对不动      ^第3对不动

position=4 的 Q:  [ 0.15, -0.52,  0.75, -0.22,  0.12,  0.78, -0.10,  0.65]
                      ^第0对转了一点  ^第1对转得     ^第2对转得更   ^第3对转得最多
                                         多一些          多一些
```

#### 旋转到底怎么算？

每一对 `(x, y)` 的旋转，本质是二维平面上的一次坐标变换。公式很简单：

```
x' = x · cos(θ) - y · sin(θ)
y' = x · sin(θ) + y · cos(θ)
```

其中 `θ = position × 这一对的"转速"`。

用一个具体数字走一遍。假设第 0 对的转速固定是 0.05 弧度：

```text
原始 Q 的第 0 对:  x = 0.20,  y = -0.50

position=0:   θ = 0 × 0.05 = 0
              cos(0)=1, sin(0)=0
              x' = 0.20×1 - (-0.50)×0 = 0.20    ← 不变
              y' = 0.20×0 + (-0.50)×1 = -0.50    ← 不变

position=4:   θ = 4 × 0.05 = 0.20 弧度
              cos(0.20)≈0.98, sin(0.20)≈0.199
              x' = 0.20×0.98 - (-0.50)×0.199 = 0.196 + 0.100 = 0.296
              y' = 0.20×0.199 + (-0.50)×0.98 = 0.040 - 0.49 = -0.45
```

position=0 和 position=4 的第 0 对数值确实不同了，而且**同一对的两个组件 (`x'`, `y'`) 都变了**。第 1 对、第 2 对……各自有自己的转速，所以不同维度被旋转的量不同，整体 Q/K 向量被"扭曲"成一个带位置签名的版本。

> 一句话：RoPE 对 Q/K 里的每一对 `(x,y)` 做一次二维旋转变换，旋转角度 = position × 频率。每对频率不同，所以旋转后整个向量同时携带了位置信息和语义信息。

关键结论：**positions 不是贴在向量旁边的标签，而是通过旋转改变了 Q/K 向量本身的数值**。这之后 Q 和 K 做点积算 attention 分数时，两个 token 的位置差就自然反映在分数里了。

### 常见误解

- 误解：`positions=[4]` 意味着 input_ids 数组第 4 个下标。  
  正解：它表示这个新 token 在自己的序列里是第 5 个位置。
- 误解：GDN 和 Full Attention 都直接用 RoPE positions。  
  正解：本文核验的 RoPE 消费点在 Full Attention 的 Q/K 上；GDN 主要依赖 recurrent state / chunk rule。
- 误解：相同 token ID 的向量永远完全一样。  
  正解：embedding 查表后相同 token 的初始向量一样，但进入 Attention 后会因 position 和上下文不同而变成不同 hidden state。

学完本节应能回答：

1. `positions=[0,1,2,3]` 和 `input_ids=[0,1,2,3]` 是同一件事吗？
2. 第一次 Decode 为什么通常是 `position=[4]`？
3. RoPE 把位置信息作用在哪两个张量上？

源码验真：

- `gpu_model_runner.py` 中 positions 由 `num_computed_tokens_cpu[req_indices] + arange` 写入；这正是"请求已计算长度 + 本次局部偏移"。
- `qwen3_next.py` 的 Full Attention forward 中，`q, k = rotary_emb(positions, q, k)`，positions 进入 RoPE 并作用于 Q/K。

---

## 3. Embedding 与 hidden_states：把整数变成模型能计算的向量

### 它是什么

Embedding 是一张大表：token ID 是行号，查出来的是一条浮点向量。

`hidden_states` 是模型内部对每个 token 的当前表示。它可以翻译为 **隐藏状态** 或 **隐藏表示**。

### 为什么需要

神经网络不能直接理解"第 1512 号 token"这个整数的语义。它需要把离散 ID 变成连续向量，让后面的矩阵乘、归一化、attention 和 MLP 可以计算。

### 输入/输出

| 项 | 贯穿示例 |
|---|---|
| 输入 `input_ids` | `[id(A), id(B), id(C), id(D)]`，形状 `[4]` |
| Embedding 表 | `[V,H]`，每个词表项一行向量 |
| 输出 `hidden_states` | 4 行隐藏向量，形状约 `[4,5120]` |

### 流程图

```mermaid
flowchart LR
    A[input_ids<br/>id(A) id(B) id(C) id(D)] --> B[Embedding table]
    B --> C[h_A]
    B --> D[h_B]
    B --> E[h_C]
    B --> F[h_D]
    C --> G[hidden_states<br/>4 x H]
    D --> G
    E --> G
    F --> G
```

具体数据示意：

```text
input_ids:      [1512, 318, 245, 7890]        shape [4]

Embedding table:
  row 1512 -> [0.02, -0.11, ...]              H 维
  row  318 -> [0.44,  0.08, ...]              H 维
  row  245 -> [...]
  row 7890 -> [...]

hidden_states:
  [h_A]
  [h_B]                                      shape [4,H]
  [h_C]                                      当前部署观察 H=5120
  [h_D]
```

### 常见误解

- 误解：`hidden_states` 是文字。  
  正解：文字已经被 tokenizer 变成 ID，hidden_states 是浮点向量。
- 误解：`hidden_states` 是 logits。  
  正解：logits 是最后对词表每个候选 token 的打分；hidden_states 是中间表示。
- 误解：`[T,H]` 一定等于完整 prompt 长度乘隐藏宽度。  
  正解：`T` 是本次被 vLLM 调度并打包进模型执行的 token 行数；chunked prefill、padding、microbatch 等都可能影响单次执行的 `T`。

学完本节应能回答：

1. Embedding 为什么像"查表"？
2. `hidden_states` 和 `input_ids` 最大区别是什么？
3. 为什么本文说当前部署观察 `H=5120`，而不是说所有模型永远如此？

源码验真：

- `Qwen3_5Model` 创建 `VocabParallelEmbedding`。
- 继承的模型 forward 在第一段 pipeline rank 上调用 embedding，把结果赋给 `hidden_states`。
- 当前部署的 GEMM 形状记录显示主干线性层输入宽度包含 `5120`，因此本文用它作为当前工作负载 hidden width 证据。

---

## 4. Decoder Layer：每层都在做"上下文交流 + 独立加工"

### 它是什么

Decoder Layer 是大模型反复堆叠的基本块。Qwen3.5 的每层主干可以理解为：

1. 先归一化，稳定数值。
2. 走一种上下文模块：Full Attention 或 GDN。
3. 再归一化。
4. 走 MLP，对每个 token 自己的向量做非线性加工。

### 残差连接（residual）是什么？

**residual = 残差连接**，也叫 skip connection。一句话：**把输入抄一份留着，算完再加回去。**

```text
进去:   hidden_states = [2.0, -0.5, 1.3, ...]    ← 先抄一份（这就是 residual）
        │
        ▼  经过 Attention（或 GDN）+ RMSNorm 一顿计算
        │
        ▼  算完得到: attention_output = [0.1, -0.2, 0.05, ...]
        │
        ▼  把抄的那份加回去: hidden_states + attention_output
        │
        ▼  得到: [2.1, -0.7, 1.35, ...]
```

**为什么需要残差？**

1. **防信息丢失** — 64 层传下来，每层如果只做变换不做保留，原始 token embedding 里的信息可能被一层层"洗没"。残差保证每一层至少原封不动保留了上一层全部信息，Attention/GDN/MLP 只是在上面做"增量修改"。

2. **稳定训练** — 深层网络反向传播时梯度容易衰减到零（越往前传越接近 0），残差给梯度留了一条直达早期的"高速公路"，不至于在前几层就消失。

**在哪一步发生？**

Decoder Layer 里有两处残差：

| 位置 | 描述 |
|------|------|
| Attention/GDN 前 | 进入 Attention 或 GDN 之前，先把 hidden_states 抄下来；算完后加回去 |
| MLP 前 | 进入 MLP 之前，把 post-attention 的 hidden_states 抄下来；MLP 算完后加回去 |

所以流程图里 `A[hidden_states + residual]` 不是"额外参数传入"，它就是**上一层的输出被抄下来当 residual 用**。当前实现里 residual 的相加可能融合在 RMSNorm 的调用里（GemmaRMSNorm 支持 fused residual），不一定是单独的 `+` 操作。

### 为什么需要

单层能力有限，多层堆叠让 token 表示逐步变丰富：浅层可能更偏局部/词法信息，深层逐步融合更复杂的上下文关系。Full Attention/GDN 负责"和上下文交互"，MLP 负责"每个 token 内部变换"。

### 输入/输出

| 输入 | 输出 |
|---|---|
| `hidden_states [T,H]` 和 residual | 新的 `hidden_states [T,H]` 和 residual |

层内部可能产生更宽、更分片的 Q/K/V 或 MLP 中间张量，但层与层之间仍回到主干隐藏宽度 `H`。

### 流程图

```mermaid
flowchart LR
    A[hidden_states + residual] --> B[input RMSNorm<br/>可能融合 residual]
    B --> C{本层类型}
    C -->|full_attention| D[Full Attention]
    C -->|linear_attention| E[GDN]
    D --> F[post-attention RMSNorm]
    E --> F
    F --> G[MLP]
    G --> H[下一层 hidden_states + residual]
```

具体数据示意：

```text
一层的外部形状：

输入 hidden_states:  [T,5120]
       |
       +-- Full Attention 或 GDN 可能拆成多头/状态/中间维度
       |
输出 hidden_states:  [T,5120]

不要把所有内部 head 维度都编造成固定常数；配置和并行策略会影响内部形状。
```

### 常见误解

- 误解：每层都是 Full Attention。  
  正解：Qwen3.5 根据 `config.layer_types` 混合 Full Attention 和 GDN。
- 误解：residual 一定是单独一行代码/单独一个 kernel 相加。  
  正解：当前实现里 residual 可能和 RMSNorm 调用融合处理。
- 误解：Attention 后就够了，不需要 MLP。  
  正解：Attention/GDN 主要混合上下文，MLP 提供逐 token 的非线性变换能力。

学完本节应能回答：

1. Decoder Layer 的两个主要子模块是什么？
2. 为什么层输入和层输出都回到 `[T,H]`？
3. Full Attention / GDN 由什么决定？

源码验真：

- `Qwen3_5DecoderLayer` 根据 `layer_type` 创建 `linear_attention` 的 GDN 或 `full_attention` 的 Full Attention。
- 继承的 decoder forward 先处理 input RMSNorm/residual，再路由 Full Attention 或 GDN，再做 post-attention RMSNorm 和 MLP。
- `config.layer_types` 决定每层路由；某次配置可观察到 64 层、16 个 Full Attention、48 个 GDN，但这不是硬编码通用事实。

---

## 5. Full Attention：让当前位置直接看见历史 token

### 它是什么

Full Attention 是标准 causal self-attention：每个 query token 会和允许范围内的历史 key token 计算相关性，再按相关性加权汇总 value。

在 Decode 第一步中，新 token 位置 4 的 query 会读取历史 `A B C D` 的 K/V cache，再得到当前位置的上下文输出。

### 为什么需要

语言理解离不开上下文。例如 "它" 指代谁，通常要看前面出现过什么。Full Attention 用 `QK^T -> mask -> softmax -> P V` 让当前 token 聚合历史信息。

### 输入/输出

| 输入 | 输出 |
|---|---|
| `hidden_states [T,H]`, `positions [T]` | attention output，投影回 `[T,H]` |
| Decode 时的 KV Cache | 让新 token 不必重算所有历史 K/V |

### 流程图

```mermaid
flowchart TB
    A[hidden_states] --> B[qkv projection<br/>一次投影生成 Q/K/V 和可选 gate]
    B --> C[split Q K V gate]
    C --> D[Q norm]
    C --> E[K norm]
    D --> F[RoPE positions]
    E --> F
    F --> G[QK^T<br/>相关性分数]
    G --> H[causal mask<br/>禁止看未来]
    H --> I[softmax<br/>变成权重]
    I --> J[P V<br/>按权重汇总 V]
    J --> K{有 attention output gate?}
    K -->|有| L["sigmoid(gate) × output"]
    K -->|无| M[output]
    L --> N[o_proj<br/>回到隐藏宽度]
    M --> N
    N --> O[Full Attention 输出]
```

ASCII 兜底图：

```text
hidden_states
  |
  v
qkv_proj -> Q, K, V, optional gate
             |  |
             v  v
          Q norm / K norm
             |  |
             v  v
       RoPE(positions)  # position 作用于 Q/K
             |
             v
      QK^T -> causal mask -> softmax -> P
                                      |
                                      v
                                   P @ V
                                      |
                           optional gate + o_proj
                                      |
                                      v
                              output [T,H]
```

### 贯穿示例

```text
Prefill: A B C D
  Q: A/B/C/D 都有 query
  K/V: A/B/C/D 都写入或参与 cache
  mask: A 只能看 A；B 看 A,B；C 看 A,B,C；D 看 A,B,C,D

Decode 第一步: E at position 4
  Q: 只为 E 计算新 query
  K/V: E 的 K/V 加入 cache，同时读取 A/B/C/D 的历史 K/V
  输出: E 这一行融合了前文上下文
```

### 常见误解

- 误解：RoPE 直接改 token ID。  
  正解：RoPE 作用于 Q/K 向量，不改原始 token ID。
- 误解：mask 是为了隐藏 padding。  
  正解：这里重点是 causal mask：当前位置不能看未来 token；实现中还可能有 sliding window、多模态 prefix 等其他 mask 逻辑。
- 误解：Full Attention 就是保存所有 hidden_states。  
  正解：Decode 主要复用 K/V cache，而不是简单保存每层所有 hidden_states 直接再用。

学完本节应能回答：

1. Full Attention 为什么要做 `QK^T`？
2. causal mask 禁止了什么？
3. Decode 时 KV Cache 帮模型省掉了什么计算？

源码验真：

- Full Attention forward 中先 `qkv_proj`，再 split Q/K/V/gate，Q/K 做 RMSNorm，随后 `rotary_emb(positions, q, k)`，再调用 attention core，最后可选 gate 和 `o_proj`。
- Triton unified attention kernel 中可以看到 `scale * dot(Q,K)`、mask、指数/softmax 归一化和 `P @ V` 的计算形态。
- Prefill 多 query 时可走 2D attention kernel；Decode 单 token 长上下文场景可走 3D segmentation + reduce path，具体由运行条件决定。

---

## 6. GDN：不是普通 Full Attention，而是带状态的线性注意力路径

### 它是什么

GDN 是 Gated Delta Net，在配置里常以 `linear_attention` 路由出现。它不是把 Full Attention 的 `QK^T -> softmax -> V` 简单换个名字，而是用 q/k/v/z、b/a gating、卷积状态和 SSM/recurrent state 来更新并输出当前 token 表示。

### 为什么需要

长上下文下，Full Attention 直接看所有历史 K/V 的成本很高。GDN 用状态更新的方式压缩历史影响，让很多层通过 recurrent state 传递上下文信息。它和 Full Attention 混合使用：部分层直接全局看历史，更多层用状态化路径高效传播信息。

### 输入/输出

| 输入 | 输出 |
|---|---|
| `hidden_states [T,H]` | GDN output，回到 `[T,H]` |
| Prefill 的多 token | chunk delta rule 更新 final state |
| Decode 的新 token | 读取/更新 `conv_state` 和 `ssm_state` |

### 流程图

```mermaid
flowchart TB
    A[hidden_states] --> B[qkvz projection]
    B --> C[split mixed_qkv + z]
    A --> D[ba projection]
    D --> E[split b + a]
    C --> F[GDN core]
    E --> F
    F --> G[状态读取/更新<br/>conv_state + ssm_state]
    G --> H[core_attn_out]
    C --> I[z gate]
    H --> J[gated RMSNorm<br/>core_attn_out 与 z 结合]
    I --> J
    J --> K[out_proj<br/>回到隐藏宽度]
    K --> L[GDN 输出]
```

具体数据示意：

```text
hidden_states [T,H]
  |-- qkvz projection -> mixed_qkv + z
  |-- ba projection   -> b + a

mixed_qkv + b + a 进入 GDN core：
  Prefill:  多 token chunk 更新，产出 final_state
  Decode:   新 token recurrent update，更新 conv_state / ssm_state

core_attn_out + z -> gated norm -> out_proj -> [T,H]
```

### 贯穿示例

```text
Prefill A B C D:
  GDN 把 A/B/C/D 的 q/k/v 和 gating 参数按 chunk 处理，写入 recurrent state。

Decode E:
  GDN 不需要像 Full Attention 那样对 A/B/C/D 做完整 QK^T softmax；
  它用 E 的新投影和已经保存的 state 更新当前输出，并继续更新 state。
```

### 常见误解

- 误解：GDN 就是 Full Attention 的近似写法。  
  正解：GDN 的核心是 gated delta/recurrent state；内部 KKT 计算不等同于 Full Attention 的 `QK^T -> softmax`。
- 误解：GDN 不保存历史。  
  正解：它保存的是 `conv_state` / `ssm_state` 这样的 recurrent state，不是 Full Attention 风格的 KV Cache。
- 误解：`linear_attention` 意味着没有门控。  
  正解：Qwen3.5 的 GDN 明确有 qkvz、ba、gated norm 等门控相关路径。

<details>
<summary>进阶：Prefill chunk 的 FLA 内核链</summary>

```mermaid
flowchart LR
    A[q k v g beta] --> B[chunk_local_cumsum]
    B --> C[chunk_scaled_dot_kkt_fwd]
    C --> D[solve_tril<br/>下三角求解]
    D --> E[recompute_w_u_fwd]
    E --> F[chunk_gated_delta_rule_fwd_h<br/>更新 recurrent state]
    F --> G[chunk_fwd_o]
    G --> H[o + final_state]
```

注意：`solve_tril` 是 lower-triangular solve，不是 Cholesky。`chunk_scaled_dot_kkt_fwd` 是 GDN chunk delta rule 内部矩阵计算，不要把它讲成 Full Attention 的普通 `K x K^T` 或 `QK^T softmax`。

</details>

学完本节应能回答：

1. GDN 和 Full Attention 复用历史信息的方式有什么不同？
2. GDN 的 qkvz projection 和 ba projection 分别产出什么类型的信息？
3. 为什么不能把 GDN 内部 KKT 直接说成 Full Attention？

源码验真：

- Qwen3.5 的 GDN override 先做 `in_proj_qkvz` 得到 `mixed_qkv + z`，再做 `in_proj_ba` 得到 `b + a`。
- GDN core 通过 `torch.ops.vllm.gdn_attention_core(...)` 执行，随后 `RMSNormGated(core_attn_out, z)` 和 `out_proj` 回到隐藏宽度。
- 基类 GDN 路径中，Prefill 使用 causal conv + `chunk_gated_delta_rule`，Decode 使用 recurrent update 或 packed recurrent decode fast path。
- FLA chunk 文件中 `chunk_gated_delta_rule_fwd` 的顺序包含 `chunk_local_cumsum`、`chunk_scaled_dot_kkt_fwd`、`solve_tril`、`recompute_w_u_fwd`、state update 和输出计算。

---

## 7. MLP：上下文交流之后，每个 token 还要独立加工

### 它是什么

MLP 是每个 decoder layer 后半段的前馈网络。它不让 token 之间互相看，而是对每个 token 自己的 hidden vector 做非线性变换。

### 为什么需要

Attention/GDN 解决"我该从上下文拿什么信息"；MLP 解决"拿到信息后，我如何重新组合特征"。没有 MLP，模型会缺少强非线性表达能力。

### 输入/输出

| 输入 | 输出 |
|---|---|
| `hidden_states [T,H]` | `hidden_states [T,H]` |

中间会先扩到 intermediate size，再通过 down projection 回到 `H`。本文不把 intermediate size 写成未经核验的精确常数。

### 流程图

```mermaid
flowchart LR
    A["hidden_states [T,H]"] --> B["gate/up fused GEMM<br/>一次线性层产出 gate 和 up"]
    B --> C[拆成 gate 与 up]
    C --> D[SiLU(gate)]
    D --> E["逐元素乘<br/>SiLU(gate) × up"]
    E --> F["down projection<br/>投影回 H"]
    F --> G["MLP output [T,H]"]
```

ASCII 兜底图：

```text
每一行 token hidden vector 独立通过 MLP：

x [H]
  |
  v
gate_up_proj:  x -> [gate, up]
  |
  v
SiLU(gate) * up
  |
  v
down_proj: intermediate -> H
```

### 贯穿示例

Prefill 中 `A B C D` 四行 hidden_states 会各自通过同一个 MLP 权重；Decode 中 `E` 这一行也通过同一个 MLP。MLP 不直接读 KV Cache 或 GDN state，它加工的是 Attention/GDN 已经输出的当前 token 表示。

### 常见误解

- 误解：MLP 是多 token 混合模块。  
  正解：token 间混合主要由 Attention/GDN 完成；MLP 对每行 token 独立应用同一套权重。
- 误解：`gate_up_proj` 是两个完全分开的线性层。  
  正解：当前实现是 fused projection，一次 GEMM 产出 gate 和 up 两部分。
- 误解：SiLU 后只是普通加法。  
  正解：核心是 `SiLU(gate) * up` 的逐元素乘。

学完本节应能回答：

1. 为什么 Attention/GDN 后还需要 MLP？
2. MLP 的 gate 和 up 是怎样产生的？
3. MLP 会直接读取历史 KV Cache 吗？

源码验真：

- 当前 Qwen3.5 dense MLP 使用 `Qwen2MoeMLP` 作为 `Qwen3NextMLP`。
- MLP forward 是 `gate_up_proj -> SiluAndMul -> down_proj`。
- `gate_up_proj` 是 fused GEMM；`down_proj` 把中间表示投影回隐藏宽度。

---

## 8. 从 hidden_states 到词表分数：final norm、lm_head、logits

### 先看一个问题

Decoder Layers 跑完 64 层之后，模型交出一个 `[T, 5120]` 的 hidden_states。**这里的 `T` 不是固定常量，而是"本次执行里有多少个 token 行"**——Prefill 处理 4 个 prompt token 时 `T=4`，本竞赛单请求 Decode 每步只处理一个新 token 时 `T=1`。

但现在我需要的不是 5120 维的"隐藏语义"，而是"下一个 token 是词表里第几个"。词表有十几万个 token，怎么从 5120 维变成十几万维的分数？

### lm_head：从隐藏空间到词表空间的投影

答案：**再做一次矩阵乘法**。这个矩阵叫 lm_head，它做的事可以拆成两步来理解：

**第一步 —— 先忘掉公式，用人话说 lm_head 在做什么：**

模型在训练时读了几万亿字，已经"记住"了：当 hidden_states 呈现某种模式时，下一个字最可能是"猫"；呈现另一种模式时，最可能是"的"。lm_head 就是一个大表，里面存着"每种 hidden 模式 → 每个词表候选该打多少分"的对应关系。

**第二步 —— 用数学看这张大表：**

lm_head 本质上是一个 `[5120, V]` 的矩阵。每做一次乘法，就是拿当前的 hidden 向量（5120 个数）去和这个矩阵的 V 列分别做内积，得到 V 个分数：

```text
hidden_states         权重矩阵 W            logits
[T, 5120]        ×     [5120, V]      =     [T, V]

   ↑                      ↑                    ↑
 Prefill 时 T=4      这个 W 就是          每个 token 行
 Decode 时 T=1        lm_head             得到 V 个分数
```

### 这个乘法对应代码里的谁

上面讲的 `[T,5120] × [5120,V]` 这个矩阵乘法，在整个流程里由两个东西配合完成：

| 步骤 | 做什么 | 对应代码 |
|------|--------|----------|
| ① 做乘法 | `hidden_states × [5120,V]` | `self.lm_head`：一个装着 `[5120,V]` 权重矩阵的 Python 模块 |
| ② 调度 | 什么时候调 lm_head、传什么进去 | `self.logits_processor` |

> **lm_head 到底指什么？** 代码里的 `self.lm_head` 是一个 Python 对象（`ParallelLMHead` 类型），它肚子里存着那个 `[5120, V]` 的权重矩阵。日常说"过一下 lm_head"就指 `hidden_states × 这个矩阵`。**它既可以指那个矩阵本身，也可以指那次乘法操作**——口语里不严格区分。

用一张图串起来。数据从左流到右，每过一个框形状变一次：

```mermaid
flowchart LR
    IN(["Model 输出的<br/>hidden_states [T,5120]"]) --> LM["Step ① lm_head<br/>做矩阵乘法:<br/>[T,5120] × [5120,V]<br/>= [T,V]"]
    LM --> LP["Step ② LogitsProcessor<br/>调度 lm_head<br/>产出 logits"]
    LP --> OUT(["logits [T, V]<br/>（之后交给采样选 token）"])
```

> Model 主体（embedding → 64 层 → final norm）怎么产出 hidden_states 的，在第 0-7 节已经详细讲过了，这里聚焦"最后怎么变成词表分数"。

### 用一个具体例子走一遍

假设词表只有 5 个 token（实际有十几万，这里缩小来理解）：

```text
Prefill A B C D 之后，Model 主体输出:
  hidden_states = [4, 5120] 的矩阵

我只关心最后一个位置 D 去预测 E:
  取 D 这一行: shape [1, 5120]
  送进 lm_head: [1, 5120] × [5120, 5] = [1, 5]

logits 可能是:
  词表第 0 个:  2.3
  词表第 1 个: -1.1
  词表第 2 个:  8.1    ← 最高，模型最倾向这个
  词表第 3 个:  5.2
  词表第 4 个: -0.3

但这还不等于最终 token！采样/贪心选择才从这些分数中挑一个。
```

### 两个具体数字来巩固

把贯穿示例的两个阶段分别填进去：

| 阶段 | Model 主体输出 | 送进 lm_head 的行 | lm_head 输出 |
|---|---|---|---|
| Prefill A B C D | 约 `[4,5120]` | 取最后一行（D）`[1,5120]` | `[1,V]`，用来预测 E |
| Decode E | 约 `[1,5120]` | 取这一行 `[1,5120]` | `[1,V]`，用来预测 F |

### 为什么只用最后一个 token 的 hidden_states？

上面这张表很容易引出一个疑问：**Prefill 明明 A、B、C、D 四个 token 都被算了 Q/K/V，为什么预测 E 的时候只看 D 的 hidden_states，不用 A、B、C 的？**

答案藏在 Attention 机制里。回顾第 5 节讲的 Full Attention：

```
计算 D 的输出时：
  Q_D（D 自己的 query）被拿去和 K_A、K_B、K_C、K_D 四个 key 做注意力分数
  → 加权求和 V_A、V_B、V_C、V_D
  → 得到 D 的输出向量
```

关键在这里：**D 的 hidden_states 不是"只关于 D 自己"的向量。** 因为 D 通过 Attention 机制"看过了"A、B、C 的所有 K 和 V，所以 D 的输出里**已经融合了整个 prompt 的语义信息**。

打个比方：

```
┌──────────┬──────────────────────────────────────┐
│          │  每个 token 的 hidden_states 里         │
│          │  "装着"的东西                          │
├──────────┼──────────────────────────────────────┤
│   A      │  只看到自己（前面没有其他 token）       │
│          │  → 信息量少：只编码了"A 本身"           │
├──────────┼──────────────────────────────────────┤
│   B      │  看到了 A + B                          │
│          │  → 信息中等：编码了"A→B 的局部模式"     │
├──────────┼──────────────────────────────────────┤
│   C      │  看到了 A + B + C                      │
│          │  → 信息更丰富                          │
├──────────┼──────────────────────────────────────┤
│   D      │  看到了 A + B + C + D                  │
│          │  → 信息最全：编码了整个 prompt 语义     │
│          │     "A B C D 这个完整句子在讲什么"      │
└──────────┴──────────────────────────────────────┘
```

**所以用 D 就够了——因为它已经"替前面三个把话说完了"。** 这就是为什么预测 E 只需要取 `[4,5120]` 里最后一行。

### Decode 阶段呢？每次真的只输入上一个 token 吗？

**是的，每次只输入一个 token。** 但能这样做的前提是 **KV Cache**。

```
Decode E 这一步:
  输入: 只有 E 自己的 token ID（1 个），不是 A B C D E 五个
  Q、K、V: 只算 E 的 Q、K、V
  Attention: E 的 Q 去 attend 所有缓存的 K/V（A、B、C、D、E 各一份）
  → E 的输出 hidden_states 同样融合了全部上文
  → 送 lm_head 预测 F
```

KV Cache 把前面每个 token 的 K 和 V **保存下来**，所以：
- Prefill 一次性计算 A B C D 的 K/V 并**存入缓存**
- 之后每步 Decode 只算新 token 的 Q/K/V，Q 去读缓存里的所有 K/V
- 不用把旧 token 重新算一遍

这就是为什么 Decode 每步输入是 `[1, H]` 而不是 `[T, H]`——KV Cache 替它"记住了历史"。

### final norm 的作用

在 lm_head 做矩阵乘法之前，还有一步 **final RMSNorm**。它的作用很简单：64 层逐层计算下来，hidden_states 里的数值可能累积出"大小不均衡"——有的维度特别大、有的特别小。final RMSNorm 就是最后做一次归一化，让数值稳定在一个合理范围内，免得后面的 lm_head 矩阵乘法因为数值跨度太大而出问题。

```mermaid
flowchart LR
    A[最后一层 hidden_states] --> B[Final RMSNorm]
    B --> C[选择需要预测的位置<br/>vLLM 常不必用所有行]
    C --> D[lm_head<br/>H -> V]
    D --> E[LogitsProcessor]
    E --> F[logits<br/>未归一化词表分数]
    F --> G[下游采样/贪心<br/>才得到 token]
```

具体数据示意：

```text
Prefill A B C D 后：
  final hidden_states 可能有 4 行 [4,H]
  但生成第一个新 token 时，通常只需要 D 这个最后位置的 hidden 去算 logits
  logits shape: [1,V]

Decode E 后：
  final hidden_states 通常 1 行 [1,H]
  用 E 这一行预测下一个 token F
  logits shape: [1,V]
```

### 常见误解

- 误解：`forward()` 已经返回 logits。  
  正解：本模型外壳的 `forward()` 返回 hidden states，`compute_logits()` 才计算 logits。
- 误解：lm_head 已经选出了最终 token。  
  正解：lm_head 只是做了一个 `[5120, V]` 的矩阵乘法，得到分数；采样/贪心选择还在后面。
- 误解：Prefill 的四行 hidden_states 都会去算 logits。  
  正解：通常只有需要预测新 token 的那个位置（比如 D）去算。
- 误解：logits 是概率。  
  正解：logits 是未归一化分数；softmax 后才像概率分布。
- 误解：final norm 可有可无。  
  正解：64 层计算后 hidden_states 里可能有大有小，不做 final norm 就直接乘 lm_head 会不稳定。

学完本节应能回答：

1. lm_head 做的矩阵乘法形状是什么？
2. logits 里的最高分为什么还不等于最终 token？
3. final norm 在 lm_head 前做什么？
4. 为什么 Decode 每步输入是 `[1,H]` 而不是把全部历史重新算一遍？

源码验真：

- `Qwen3_5ForCausalLMBase` 持有 `self.model`、`self.lm_head`、`self.logits_processor`。
- `forward()` 调用内部 model 后返回 hidden states；模型主体最后一段执行 final RMSNorm。
- `compute_logits()` 调用 logits processor，并把 lm_head 作为打分投影传入。
- `lm_head` 是 `ParallelLMHead` 或 tied embedding，作用是把隐藏宽度映射到词表大小。

---

## 9. 把全部课程串起来：4 -> 5 token 的完整旅程

### 它是什么

现在把前面所有模块放回一条数据流里：`A B C D` 做 Prefill，得到预测 `E` 的 logits；选出 `E` 后，Decode 再处理位置 4，得到预测下一个 token 的 logits。

### 为什么需要

单独理解每个模块还不够。真正推理时，所有模块按固定顺序协作，且 Prefill/Decode 共享模型但复用不同历史状态。

### 输入/输出

| 阶段 | 输入 | 关键状态 | 输出 |
|---|---|---|---|
| Prefill | `input_ids=[A,B,C,D]`, `positions=[0,1,2,3]` | 写 KV Cache / GDN state | 预测 `E` 的 logits |
| Decode | `input_ids=[E]`, `positions=[4]` | 读旧状态并写新状态 | 预测第 6 个 token 的 logits |

### 流程图

```mermaid
flowchart TB
    A[Prefill: A B C D] --> B["input_ids [4] + positions [0,1,2,3]"]
    B --> C["Embedding -> hidden_states [4,H]"]
    C --> D[Decoder Layers x N]
    D --> E{每层路由}
    E -->|Full Attention| F["Q/K RoPE + causal attention<br/>写/读 KV Cache"]
    E -->|GDN| G["qkvz/ba + recurrent core<br/>写 GDN state"]
    F --> H[MLP]
    G --> H
    H --> D
    D --> I[Final norm + lm_head]
    I --> J[logits: 预测 E]
    J --> K[下游选择出 E]
    K --> L[Decode: E at position 4]
    L --> M["Embedding -> hidden_states [1,H]"]
    M --> N[同一批 Decoder Layers<br/>读 KV Cache / GDN state]
    N --> O[Final norm + lm_head]
    O --> P[logits: 预测第 6 个 token]
```

ASCII 兜底图：

```text
Prefill A B C D:
  ids [4] -> embedding [4,H]
          -> layers:
                Full Attention: 建/读 KV Cache
                GDN: 建/更新 conv_state, ssm_state
                MLP: 每行独立加工
          -> final norm -> lm_head -> logits for E

Decode E:
  id [1], position [4] -> embedding [1,H]
          -> same layers:
                Full Attention: 新 Q 读取 A-D 的 K/V cache
                GDN: 新输入读取/更新 recurrent state
                MLP: 加工 E 这一行
          -> final norm -> lm_head -> logits for token 6
```

### 常见误解

- 误解：Prefill 输出的 logits 就是 prompt 最后一个 token。  
  正解：logits 是用来预测 prompt 后面的第一个新 token。
- 误解：Decode 输入的是"要预测的未知 token"。  
  正解：Decode 输入的是上一步已经选出的 token，用它预测再下一个 token。
- 误解：Full Attention 和 GDN 的历史状态是同一种缓存。  
  正解：Full Attention 主要是 KV Cache；GDN 是 conv/SSM recurrent state。

学完本节应能回答：

1. Prefill 的 `A B C D` 之后，logits 用来预测谁？
2. Decode 输入 `E` 时，positions 为什么是 `[4]`？
3. Full Attention 和 GDN 在 Decode 中分别复用什么历史信息？

源码验真：

- 模型 forward 的顺序是 embedding、逐层循环、final norm。
- 每层中 Full Attention 或 GDN 之后都会进入 MLP。
- Full Attention 的 positions 通过 RoPE 进入 Q/K；GDN 的核心路径使用 qkvz/ba 投影、custom op、gated norm、out proj。

---

## 10. 初学者术语表

| 术语 | 一句话解释 | 本文中最重要的边界 |
|---|---|---|
| token ID | tokenizer 给文本片段分配的整数 | 不是 position。 |
| position | token 在自己序列里的位置编号 | 不是显存地址、数组下标或全局请求编号。 |
| embedding | token ID 到向量的查表 | 输出进入 hidden_states。 |
| hidden_states | 每个 token 当前的隐藏表示 | 不是 logits，不是 KV Cache。 |
| RMSNorm | 用均方根尺度稳定向量数值 | residual 可能与它融合处理。 |
| Full Attention | query 看历史 key/value 的上下文模块 | RoPE 作用于 Q/K；Decode 复用 KV Cache。 |
| RoPE | 旋转位置编码 | 不改 token ID，而是旋转 Q/K。 |
| GDN | Gated Delta Net 状态化路径 | 内部 KKT 不等同 Full Attention。 |
| MLP | 每个 token 独立的非线性加工 | `gate_up_proj -> SiLU*up -> down_proj`。 |
| lm_head | 隐藏宽度到词表大小的投影 | 不负责最终采样。 |
| logits | 词表候选的未归一化分数 | 不是概率，也不是最终 token。 |
| KV Cache | Full Attention 复用历史 K/V 的缓存 | 不等于保存所有 hidden_states。 |
| GDN state | GDN 复用历史的 recurrent state | 主要包括 conv_state / ssm_state。 |

---

## 11. 最后复盘：必须保持精确的说法

- `positions` 是请求内部序列位置编号：Prefill 示例 `[0,1,2,3]`，第一次 Decode 通常 `[4]`。
- `positions` 不是 token ID、不是显存地址、不是 packed tensor 的物理行号、不是全局请求编号。
- Full Attention 中 positions 送入 RoPE，并作用在 Q/K 上。
- `hidden_states` 主干形状可理解为 `[T,H]`；当前部署观察 `H=5120`，但不要把它写成所有模型的通用常量。
- Qwen3.5 的层类型由 `config.layer_types` 决定；`64/16/48` 是配置证据，不是源码硬编码永真事实。
- Decoder Layer 中 residual 可能由 RMSNorm 调用融合处理，不要断言残差相加永远是单独 kernel。
- Full Attention 图里的核心数学是 `QK^T -> mask -> softmax -> P V`，Decode 复用 KV Cache。
- GDN 不是普通 Full Attention；它走 qkvz/ba 投影、GDN core/state update、gated norm、out proj。
- `solve_tril` 是 lower-triangular solve，不是 Cholesky。
- GDN chunk KKT 不等同于 Full Attention 的 `QK^T -> softmax`。
- MLP 是 `gate/up fused GEMM -> SiLU -> 逐元素乘 -> down projection`。
- final norm 和 lm_head 之后得到 logits；logits 是未归一化分数，不等于最终 token。
- vLLM 常只对需要预测的位置计算/保留 logits，不要声称所有 logits 行都会直接用于生成。

综合自测：

1. 用一句话区分 `input_ids`、`positions`、`hidden_states`、`logits`。
2. 画出 Prefill `A B C D` 到 Decode `E` 的状态复用关系。
3. 解释为什么 GDN 不能被讲成"简化版 Full Attention"。
4. 解释为什么 lm_head 之后还需要采样/贪心选择。
