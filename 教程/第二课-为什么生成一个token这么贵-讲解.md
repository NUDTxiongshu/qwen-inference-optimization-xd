# 第二课：为什么生成一个 token 这么贵？——Transformer、Attention 与 KV Cache 入门

适合对象：已经理解第一课中的 token、tokenizer、token ID、embedding、logits、自回归生成等概念，但还不理解 Transformer、Attention、KV Cache 的计算机专业本科生。

本课目标：从“生成下一个 token”这件事出发，理解为什么 embedding 本身不够，为什么需要 Decoder-only Transformer，Self-Attention 和 MLP/FFN 在做什么，为什么上下文越长越贵，以及 KV Cache 如何影响 TTFT、TPOT、output tokens/s 和 P99。

---

## 目录

- [1. 第一课回顾：从文本到下一个 token](#1-第一课回顾从文本到下一个-token)
- [2. 这一课要回答的问题：为什么生成一个 token 这么贵](#2-这一课要回答的问题为什么生成一个-token-这么贵)
- [3. 为什么 embedding alone 不够](#3-为什么-embedding-alone-不够)
- [4. 为什么需要 Transformer](#4-为什么需要-transformer)
- [5. Decoder-only Transformer 是什么](#5-decoder-only-transformer-是什么)
- [6. Transformer Block：Self-Attention 加 MLP](#6-transformer-blockself-attention-加-mlp)
- [7. Attention 为什么存在：token 要回看上下文](#7-attention-为什么存在token-要回看上下文)
- [8. Causal Attention：只能看过去不能看未来](#8-causal-attention只能看过去不能看未来)
- [9. Q、K、V：查询、匹配与取内容](#9-qkv查询匹配与取内容)
- [10. 具体例子：它 指的是 书](#10-具体例子它-指的是-书)
- [11. Attention 为什么会随着上下文变贵](#11-attention-为什么会随着上下文变贵)
- [12. MLP/FFN 在做什么，为什么也贵](#12-mlpffn-在做什么为什么也贵)
- [13. 为什么生成一个 token 要跑完所有 Transformer Blocks](#13-为什么生成一个-token-要跑完所有-transformer-blocks)
- [14. Prefill 与 Decode：同一个模型，两种推理阶段](#14-prefill-与-decode同一个模型两种推理阶段)
- [15. 连续例子：从 prompt 到 KV Cache 再到逐 token 生成](#15-连续例子从-prompt-到-kv-cache-再到逐-token-生成)
- [16. KV Cache：存什么，省什么，为什么耗内存](#16-kv-cache存什么省什么为什么耗内存)
- [17. 长上下文为什么会拖慢 TTFT、TPOT 和带宽](#17-长上下文为什么会拖慢-ttfttpot-和带宽)
- [18. 和先导杯 Qwen3.5-27B 推理优化指标的关系](#18-和先导杯-qwen35-27b-推理优化指标的关系)
- [19. 常见误区](#19-常见误区)
- [20. 自测题](#20-自测题)
- [21. 本课小结](#21-本课小结)
- [22. 下一课预告](#22-下一课预告)

---

## 1. 第一课回顾：从文本到下一个 token

第一课已经建立了一个最基本的链路：大模型不是直接“读懂文字”，而是把文字一步步转换成可以参与神经网络计算的数字。

```text
用户输入文本
    |
    v
Tokenizer 切分
    |
    v
tokens
    |
    v
token IDs
    |
    v
embedding 向量
    |
    v
模型计算
    |
    v
logits
    |
    v
概率分布
    |
    v
选择下一个 token
    |
    v
把新 token 拼回上下文，继续预测下一个 token
```

也就是说，大模型生成回答时，本质上是在反复执行：

> 根据当前已经看到的上下文，预测下一个 token。

例如输入：

```text
我喜欢
```

模型可能给出下一个 token 的 logits，再经过 softmax 变成概率：

| 候选 token | 概率示意 |
|---|---:|
| `猫` | 0.32 |
| `狗` | 0.21 |
| `吃` | 0.08 |
| `学习` | 0.05 |

如果使用 temperature=0 或近似贪心选择，模型会选概率最高的 token，例如 `猫`。然后上下文变成：

```text
我喜欢猫
```

再继续预测下一个 token。

> **重点提示**
>
> 第一课解释的是“大模型生成文字的外层流程”。第二课要进入模型内部，解释为什么从 embedding 到 logits 中间要经过非常多计算。

---

## 2. 这一课要回答的问题：为什么生成一个 token 这么贵

表面上看，生成一个 token 好像只是“选一个词”。但对大模型来说，生成一个 token 通常意味着：

- 把当前 token 的向量送入多层 Transformer Block。
- 每一层都做 Self-Attention。
- 每一层都做 MLP/FFN。
- 每一步都要访问大量模型参数。
- 每一步都要读取或更新 KV Cache。
- 最后还要计算 logits，从词表里选下一个 token。

可以粗略理解为：

```text
生成 1 个 token
    |
    +--> 不是只查一次表
    |
    +--> 而是让这个 token 经过整座 Decoder-only Transformer
    |
    +--> 每层都要做矩阵乘法、Attention、缓存读写
    |
    +--> 最后才得到下一个 token 的概率分布
```

> **类比盒子：不是问一个人，而是开完整评审会**
>
> 生成一个 token 不像查字典那样简单。它更像把当前问题交给一个由很多专家组成的评审委员会：每一层 Transformer Block 都会重新处理一次上下文信息，最后才投票决定下一个 token。

---

## 3. 为什么 embedding alone 不够

embedding 是 token ID 对应的初始向量。它能让 token 从“整数编号”变成“可计算的语义坐标”。但是 embedding 本身有一个关键问题：

> 单个 token 的 embedding 不知道当前上下文。

例如 token `它` 的初始 embedding 只是一个固定向量。可是 `它` 在不同句子里可能指不同东西：

| 句子 | `它` 可能指什么 |
|---|---|
| `我买了一本书，它很有趣。` | 书 |
| `我养了一只猫，它很黏人。` | 猫 |
| `服务器负载很高，它需要扩容。` | 服务器 |
| `这个函数返回列表，它可能为空。` | 列表 |

如果只看 `它` 这个 token 自己，模型无法知道它指的是书、猫、服务器还是列表。

```text
只看单个 token:

它  --> embedding(它)  --> 固定向量

问题：这个固定向量没有告诉模型“它”在这句话里到底指谁。
```

真正需要的是上下文相关表示：

```text
我 买 了 一 本 书 ， 它 很 有趣 。
                    |
                    v
               这里的“它”应当和“书”建立关系
```

> **重点提示**
>
> embedding 是“初始表示”，不是“最终理解”。Transformer 的重要作用之一，就是把每个 token 的表示改造成“结合上下文后的表示”。

---

## 4. 为什么需要 Transformer

Transformer 的核心价值是：让每个 token 在计算自己的新表示时，能够参考上下文里的其他 token。

对大语言模型来说，很多任务都必须依赖上下文：

- 代词指代：`它` 指的是谁？
- 代码补全：当前变量名来自前面哪一行？
- 长问题回答：用户前面限定了哪些条件？
- 数学推理：前面算出的中间结果是什么？
- 多轮对话：上一轮用户到底要求了什么？

如果没有 Transformer，模型很难把“当前 token”和“前面相关 token”连接起来。

```text
普通 embedding 视角:

token A  token B  token C  token D
  |        |        |        |
  v        v        v        v
固定向量  固定向量  固定向量  固定向量

Transformer 视角:

token A  token B  token C  token D
   \       |       /        |
    \      |      /         |
     v     v     v          v
  每个 token 都能根据上下文更新自己的表示
```

> **类比盒子：一句话里的每个词都要“开会”**
>
> embedding 像每个词的身份证，只说明“我是谁”。Transformer 像让句子里的词开会：每个词都能听一听前面相关词的信息，再决定自己在当前语境下应该表达什么。

---

## 5. Decoder-only Transformer 是什么

大语言模型常见的一类结构叫 Decoder-only Transformer。它特别适合做自回归生成：根据已经出现的 token，预测下一个 token。

高层结构可以粗略看成：

```text
token IDs
   |
   v
embedding
   |
   v
+---------------------+
| Transformer Block 1 |
+---------------------+
   |
   v
+---------------------+
| Transformer Block 2 |
+---------------------+
   |
   v
        ...
   |
   v
+---------------------+
| Transformer Block N |
+---------------------+
   |
   v
logits
   |
   v
下一个 token
```

这里的 `N` 代表很多层，但本课不会编造某个模型的精确层数。你只需要理解：大模型通常是很多个 Transformer Block 堆叠起来的。

### 为什么叫 Decoder-only

Transformer 最早有 Encoder 和 Decoder 两部分。大语言模型用于生成时，常见结构只保留“面向生成”的 Decoder 部分，因此称为 Decoder-only。

| 结构 | 直觉用途 | 是否适合从左到右生成 |
|---|---|---:|
| Encoder | 理解整段输入 | 不直接负责逐 token 生成 |
| Decoder | 根据已有 token 生成后续 token | 适合 |
| Decoder-only | 专门堆叠生成用 Decoder Block | 非常适合 |

> **重点提示**
>
> 对本课程来说，Decoder-only 不需要理解成复杂架构名词。你可以先把它理解为：一个专门用于“看过去，预测下一个 token”的 Transformer 堆栈。

---

## 6. Transformer Block：Self-Attention 加 MLP

一个 Transformer Block 内部最重要的两部分是：

- Self-Attention：让当前 token 回看上下文，找到相关信息。
- MLP/FFN：对每个 token 的表示做更复杂的非线性加工。

还会有 residual connection 和 LayerNorm 等结构。初学阶段可以先这样理解：

- residual connection：给信息留一条“旁路”，避免每层把原信息完全覆盖。
- LayerNorm：让向量数值保持更稳定，帮助模型层层计算。

一个简化的 Transformer Block：

```text
输入向量
   |
   v
+------------------+
| Self-Attention   |  <-- 让 token 看上下文
+------------------+
   |
   v
+------------------+
| MLP / FFN        |  <-- 对每个 token 的表示做加工
+------------------+
   |
   v
输出向量
```

更接近真实的直觉图：

```text
输入 x
  |
  +--------------------------+
  |                          |
  v                          |
LayerNorm                    |
  |                          |
  v                          |
Self-Attention               |
  |                          |
  +----------> 加回原输入 ----+
  |
  v
再经过类似的 LayerNorm + MLP + residual
  |
  v
Block 输出
```

> **不要被名字吓到**
>
> Self-Attention 和 MLP 都是在做向量计算。真正昂贵的地方，是这些向量计算背后有大量矩阵乘法和大量参数访问。

---

## 7. Attention 为什么存在：token 要回看上下文

Attention 的核心问题是：

> 当前 token 生成或理解自己时，应该重点参考前面哪些 token？

例如：

```text
我把书放在桌子上，因为它很厚。
```

这里 `它` 更可能指 `书`，不是 `桌子`。模型需要从上下文里判断谁更相关。

再看代码例子：

```text
def add_user(user_list, user):
    user_list.append(user)
    return user_
```

当模型要补全 `user_` 后面的内容时，它应该回看前面出现过的 `user_list`，而不是随便生成一个变量名。

```text
当前 token 需要问：

我现在要生成/理解的东西，和前面哪些 token 有关系？

上下文 token:
[我] [把] [书] [放在] [桌子] [上] [因为] [它]
                         ^                   |
                         |                   |
                         +------ 可能相关 ---+
```

> **类比盒子：写作文时回看前文**
>
> 人写“它”的时候，也会回看前文判断“它”指什么。Attention 就像模型在每个位置上做一次“我应该重点看前面哪里”的判断。

---

## 8. Causal Attention：只能看过去不能看未来

大语言模型做生成时，不能偷看未来 token。因为生成时未来 token 还不存在。

例如要生成这句话：

```text
我 喜欢 猫 。
```

当模型正在预测 `猫` 时，它只能看到：

```text
我 喜欢
```

它不能看到后面的 `。`，更不能看到完整答案。

这叫 causal attention，也叫带因果 mask 的 attention。

```text
位置 i 能看到的位置：只能是自己和左边

          能否被看到
          我   喜欢   猫   。
我        Y    N     N    N
喜欢      Y    Y     N    N
猫        Y    Y     Y    N
。        Y    Y     Y    Y
```

换成更直观的图：

```text
token 1: 只能看 token 1
token 2: 能看 token 1, token 2
token 3: 能看 token 1, token 2, token 3
token 4: 能看 token 1, token 2, token 3, token 4
```

> **重点提示**
>
> Causal mask 不是为了让模型“更笨”，而是为了保证训练和推理时的规则一致：预测下一个 token 时，只能依赖已经出现的内容。

---

## 9. Q、K、V：查询、匹配与取内容

Attention 通常会把每个 token 的表示变成三种向量：

- Q：Query，表示“我现在想找什么信息”。
- K：Key，表示“我有什么特征，别人可以怎样匹配我”。
- V：Value，表示“如果别人关注我，我能提供什么内容”。

| 名称 | 英文 | 直觉含义 | 类比 |
|---|---|---|---|
| Q | Query | 我需要什么 | 搜索请求 |
| K | Key | 我如何被匹配 | 文档标签 |
| V | Value | 我真正提供的信息 | 文档内容 |

> **类比盒子：图书馆检索**
>
> 你要找一本关于“深度学习推理优化”的书，这个需求就是 Query。每本书的标题、关键词、分类号像 Key。书里面真正的内容像 Value。检索系统先用 Query 和 Key 匹配，再把匹配度高的书的内容取出来。

在模型里，Q/K/V 不是人工写的文字标签，而是由矩阵乘法算出来的向量。

```text
token 表示向量 x
   |
   +--> 乘 Wq 得到 Q
   |
   +--> 乘 Wk 得到 K
   |
   +--> 乘 Wv 得到 V
```

这里的 `Wq`、`Wk`、`Wv` 都是模型参数，也就是训练中学出来的矩阵。

### 矩阵乘法为什么重要

神经网络里大量计算都来自矩阵乘法。一个小例子：

```text
[2, 3] x [[1, 4],
          [2, 5]]

= [2*1 + 3*2, 2*4 + 3*5]
= [8, 23]
```

真实大模型中的向量和矩阵维度远大于这个例子，所以计算量也大得多。

---

## 10. 具体例子：它 指的是 书

我们用一个简化例子理解 Q/K/V。句子是：

```text
我 买 了 一 本 书 ， 它 很 有趣 。
```

当模型处理 `它` 时，需要判断 `它` 更应该参考前面的哪个 token。

### 第一步：为每个 token 生成 K 和 V

前面的 token 都会有自己的 Key 和 Value。这里用教学示意，不代表真实模型数值。

| token | Key 的直觉 | Value 的直觉 |
|---|---|---|
| `我` | 人物、主语 | 说话者/动作发出者信息 |
| `买` | 动作 | 购买动作信息 |
| `一` | 数量 | 数量信息 |
| `本` | 量词 | 书籍类物品线索 |
| `书` | 物品、书籍、可被代词指代 | 书的语义内容 |
| `，` | 标点 | 结构分隔信息 |

### 第二步：`它` 生成 Query

`它` 的 Query 可以直觉理解成：

```text
我现在是一个代词，我想找前面被我指代的对象。
```

于是 `它` 的 Q 会和前面 token 的 K 做匹配。

### 第三步：Q-K 匹配得到分数

下面是一个极简示意表：

| 当前 token | 被看的 token | Q-K 匹配分数示意 | 解释 |
|---|---|---:|---|
| `它` | `我` | 0.2 | 人称不太匹配 |
| `它` | `买` | 0.1 | 动作不是指代对象 |
| `它` | `一` | 0.0 | 数量词不重要 |
| `它` | `本` | 0.4 | 量词提供一点线索 |
| `它` | `书` | 2.6 | 很可能是被指代对象 |
| `它` | `，` | -0.3 | 标点一般不提供实体内容 |

分数越高，说明当前 token 越应该关注那个位置。

### 第四步：softmax 变成权重

Attention 不会只看一个 token，而是把分数变成一组权重。示意如下：

| 被看的 token | 匹配分数 | softmax 后权重示意 |
|---|---:|---:|
| `我` | 0.2 | 0.06 |
| `买` | 0.1 | 0.05 |
| `一` | 0.0 | 0.04 |
| `本` | 0.4 | 0.08 |
| `书` | 2.6 | 0.74 |
| `，` | -0.3 | 0.03 |

注意：这些数字是教学示意，目的是说明机制，不代表某个真实模型的内部数值。

### 第五步：按权重加权求和 V

Attention 的输出可以理解成：

```text
输出 = 0.06 * V(我)
     + 0.05 * V(买)
     + 0.04 * V(一)
     + 0.08 * V(本)
     + 0.74 * V(书)
     + 0.03 * V(，)
```

因为 `书` 的权重最大，所以 `它` 的新表示会强烈吸收 `书` 的信息。

```text
我   买   了   一   本   书   ，   它
                         ^        |
                         |        |
                         +--- 高权重关注

最终：它 的表示不再只是 embedding(它)，而是带上了“书”的上下文信息。
```

> **重点提示**
>
> Attention 不是简单地把所有上下文平均一下，而是根据 Q-K 匹配分数决定不同 token 的权重，再对 V 做加权求和。

---

## 11. Attention 为什么会随着上下文变贵

假设当前上下文有 `L` 个 token。Self-Attention 要让 token 之间计算相关性。

在 prefill 阶段，如果一次处理整个 prompt，很多位置都要和之前位置做匹配：

```text
第 1 个 token: 看 1 个位置
第 2 个 token: 看 2 个位置
第 3 个 token: 看 3 个位置
...
第 L 个 token: 看 L 个位置
```

总匹配量会随着上下文长度快速增长。

```text
上下文长度 L 增大
        |
        v
需要比较的 token 对更多
        |
        v
Attention 计算更重
        |
        v
prefill 更慢，TTFT 可能变大
```

在 decode 阶段，每次新生成一个 token 时，新 token 通常需要关注历史上下文中很多 token。即使有 KV Cache，当前 token 的 Q 仍然要和历史 K 做匹配，并读取对应 V。

| 上下文长度 | 新 token 要看的历史规模 | 直觉成本 |
|---:|---:|---|
| 1K | 约一千个历史 token | 较低 |
| 4K | 约四千个历史 token | 更高 |
| 16K | 约一万六千个历史 token | 明显更高 |
| 32K | 约三万二千个历史 token | 对计算和带宽压力很大 |

> **类比盒子：查聊天记录**
>
> 如果你只需要回看最近 10 条消息，很快。如果要在 3 万条聊天记录里找相关信息，即使你有索引，也要读取和比较更多内容。长上下文对模型也是类似压力。

---

## 12. MLP/FFN 在做什么，为什么也贵

Transformer Block 里的 MLP/FFN 通常对每个 token 的表示单独做加工。它不像 Attention 那样显式比较 token 之间的关系，但它会进行大量矩阵乘法。

可以先这样理解：

- Attention：负责“从上下文里取信息”。
- MLP/FFN：负责“对当前 token 的表示做进一步变换和推理”。

```text
Attention 输出的上下文相关表示
        |
        v
MLP / FFN
        |
        v
更适合下一层继续处理的表示
```

MLP/FFN 为什么贵？因为它通常包含大矩阵乘法：

```text
向量 x
  |
  v
乘一个大矩阵
  |
  v
非线性变换
  |
  v
再乘一个大矩阵
  |
  v
输出向量
```

即使只生成一个 token，这个 token 在每一层都要经过 MLP/FFN。层数越多、参数越大，计算越重。

> **重点提示**
>
> Attention 解释了“为什么上下文长度会影响成本”，MLP/FFN 解释了“为什么即使上下文不长，大模型每生成一个 token 也很贵”。

---

## 13. 为什么生成一个 token 要跑完所有 Transformer Blocks

生成下一个 token 时，模型需要最后一层输出的表示，然后把它转换成 logits。

因此不能只跑第一层，也不能随便跳过中间层。

```text
当前输入 token 表示
   |
   v
Block 1  提取低层模式和局部关系
   |
   v
Block 2  继续组合上下文信息
   |
   v
Block 3  形成更抽象表示
   |
   v
...
   |
   v
最后一层输出
   |
   v
logits
   |
   v
下一个 token
```

每一层都对最终 logits 有贡献。大模型的能力来自很多层和很多参数共同作用。

### 参数规模的粗略直觉

比赛中提到的 Qwen3.5-27B，`27B` 可以粗略理解为约 270 亿个参数。这里不要把它理解成精确运行时显存占用，只做数量级直觉：

```text
270 亿参数 x 每个参数约 2 bytes
≈ 540 亿 bytes
≈ 54 GB 量级的权重规模直觉
```

这只是对 BF16/FP16 权重大小的粗略概念，不等于实际推理时完整显存占用。真实推理还会涉及 KV Cache、运行时缓冲、框架开销、并行策略等。

> **不要误解**
>
> “生成一个 token”不是只新增一个数字。它要让当前状态经过整个模型，访问大量参数，做大量矩阵乘法，最后才得到 logits。

---

## 14. Prefill 与 Decode：同一个模型，两种推理阶段

大模型推理通常可以分成两个阶段：

- Prefill：处理用户已经给出的 prompt。
- Decode：一个 token 一个 token 地生成新内容。

```text
用户 prompt
    |
    v
Prefill 阶段：一次性处理 prompt tokens
    |
    +--> 得到第一个可生成位置的状态
    |
    +--> 建立 KV Cache
    |
    v
Decode 阶段：逐 token 生成
    |
    +--> 生成 token 1，更新 KV Cache
    +--> 生成 token 2，更新 KV Cache
    +--> 生成 token 3，更新 KV Cache
```

| 阶段 | 输入 | 输出 | 常见影响指标 |
|---|---|---|---|
| Prefill | 用户 prompt 的所有 token | 第一次生成所需状态和 KV Cache | TTFT |
| Decode | 上一步新生成的 token + 历史 KV Cache | 下一个 token | TPOT、output tokens/s |

### TTFT 和 TPOT 的直觉

- TTFT：Time To First Token，从请求发出到第一个输出 token 出现的时间。
- TPOT：Time Per Output Token，每生成一个输出 token 的平均时间。
- output tokens/s：每秒输出多少 token，通常和 TPOT 反向相关。

```text
请求开始
  |
  |<---------- TTFT ----------> 第一个 token 出现
                                  |
                                  |<- TPOT -> 第二个 token
                                              |<- TPOT -> 第三个 token
```

> **重点提示**
>
> Prefill 主要解释“为什么第一个 token 等很久”，Decode 主要解释“为什么后续 token 一个个慢慢吐出来”。

---

## 15. 连续例子：从 prompt 到 KV Cache 再到逐 token 生成

我们用一个连续例子串起整个流程。用户输入：

```text
我买了一本书，它
```

为了教学，假设 tokenizer 切成：

```text
[我] [买] [了] [一] [本] [书] [，] [它]
```

### 第一步：token 变成 token ID

```text
[我] [买] [了] [一] [本] [书] [，] [它]
 |    |    |    |    |    |    |    |
 v    v    v    v    v    v    v    v
1024 2088 33   90   501  7788 12   4096
```

这里的 ID 是教学示意。

### 第二步：token ID 变成 embedding

```text
1024 --> embedding(我)
2088 --> embedding(买)
33   --> embedding(了)
90   --> embedding(一)
501  --> embedding(本)
7788 --> embedding(书)
12   --> embedding(，)
4096 --> embedding(它)
```

### 第三步：Prefill 处理整个 prompt

Prefill 阶段会把这 8 个 token 一起送进 Transformer。

```text
8 个 prompt tokens
      |
      v
Transformer Block 1
      |
      v
Transformer Block 2
      |
      v
...
      |
      v
Transformer Block N
```

在每一层里，每个 token 都会产生 K 和 V，并写入 KV Cache。

```text
KV Cache after prefill:

Layer 1:
  K/V(我), K/V(买), K/V(了), K/V(一), K/V(本), K/V(书), K/V(，), K/V(它)

Layer 2:
  K/V(我), K/V(买), K/V(了), K/V(一), K/V(本), K/V(书), K/V(，), K/V(它)

...

Layer N:
  K/V(我), K/V(买), K/V(了), K/V(一), K/V(本), K/V(书), K/V(，), K/V(它)
```

### 第四步：模型生成第一个输出 token

模型根据最后位置 `它` 的最终表示得到 logits，选择下一个 token。例如生成：

```text
很
```

上下文变成：

```text
我买了一本书，它很
```

### 第五步：Decode 只输入新 token，但会读取历史 KV Cache

生成 `很` 之后，下一步 decode 不需要把前面 8 个 prompt token 的 K/V 全部重新算一遍。它会：

- 输入新 token `很`。
- 为 `很` 计算新的 Q/K/V。
- 用 `很` 的 Q 去匹配历史 KV Cache 中的 K。
- 读取相关 V。
- 生成下一个 token。
- 把 `很` 的 K/V 追加进 KV Cache。

```text
Decode step:

新 token: 很
   |
   v
计算 Q(很), K(很), V(很)
   |
   +--> Q(很) 读取历史 K/V Cache
   |
   +--> K(很), V(很) 追加到 KV Cache
   |
   v
得到 logits，生成下一个 token
```

如果下一个 token 是 `有趣`，上下文变成：

```text
我买了一本书，它很有趣
```

KV Cache 继续增长：

```text
原 prompt 8 个 token 的 K/V
    + 生成的 “很” 的 K/V
    + 生成的 “有趣” 的 K/V
    + 后续每个新 token 的 K/V
```

> **重点提示**
>
> Decode 阶段不是“不看历史”，而是“不重新计算历史 K/V”。历史信息通过 KV Cache 被反复读取。

---

## 16. KV Cache：存什么，省什么，为什么耗内存

KV Cache 存的是每一层里历史 token 的 Key 和 Value。

它不存 Query，原因是 Query 通常只和当前新 token 有关，每一步生成时重新计算当前 token 的 Q 即可。

```text
KV Cache 存储内容:

每一层 Layer
  每个历史 token
    Key 向量
    Value 向量
```

### KV Cache 省了什么

如果没有 KV Cache，每生成一个新 token，都可能需要把所有历史 token 重新跑一遍，重新计算它们在每层的 K 和 V。

```text
没有 KV Cache:

生成第 1 个 token: 计算 prompt 所有 K/V
生成第 2 个 token: 再计算 prompt + token1 的所有 K/V
生成第 3 个 token: 再计算 prompt + token1 + token2 的所有 K/V

大量重复计算
```

有 KV Cache：

```text
Prefill:
  一次性计算 prompt 的 K/V，并缓存

Decode 每一步:
  只计算新 token 的 K/V
  历史 token 的 K/V 直接从 cache 读取
```

### KV Cache 为什么耗内存

KV Cache 会随着这些因素增长：

- 请求数量越多，缓存越多。
- 上下文长度越长，缓存越多。
- 生成 token 越多，缓存越多。
- Transformer 层数越多，每层都要存 K/V。
- K/V 向量维度越大，每个 token 的缓存越大。

```text
KV Cache 大小直觉

≈ 请求数
  x 每个请求的 token 数
  x 层数
  x 每层 K/V 向量规模
  x 数据类型字节数
```

这不是精确公式，只是帮助理解 KV Cache 为什么会成为显存压力来源。

### KV Cache 和 HBM 带宽

GPU 上的大模型推理不仅受计算能力限制，也受显存读写带宽限制。HBM 可以理解成 GPU 的高带宽显存。

Decode 时每生成一个 token，都要读取大量历史 K/V。如果上下文很长或并发很多，HBM 读写压力就会变大。

```text
长上下文 / 高并发
       |
       v
KV Cache 更大
       |
       v
每步 decode 读写更多显存
       |
       v
带宽压力上升
       |
       v
TPOT 可能变大，output tokens/s 可能下降
```

### vLLM 和 PagedAttention 的直觉

vLLM 常被用于高吞吐大模型推理。它的 PagedAttention 可以初步理解成：像操作系统管理内存页一样管理 KV Cache，减少浪费，提高多请求场景下的缓存管理效率。

| 概念 | 初学者直觉 |
|---|---|
| KV Cache | 保存历史 token 的 K/V，避免重复计算 |
| PagedAttention | 像分页管理内存一样管理 KV Cache |
| 作用 | 提高显存利用率，帮助服务更多请求 |

> **不要误解**
>
> KV Cache 不是让生成变成免费。它减少历史 K/V 的重复计算，但仍然需要读取历史缓存、计算当前 token、更新缓存。

---

## 17. 长上下文为什么会拖慢 TTFT、TPOT 和带宽

长上下文对 prefill 和 decode 的影响不完全一样。

### 对 TTFT 的影响

TTFT 包含 prefill 时间。prompt 越长，prefill 要处理的 token 越多，Attention 和 MLP 计算也越多。

```text
prompt 变长
   |
   v
prefill 要处理更多 tokens
   |
   v
首次输出前等待更久
   |
   v
TTFT 上升
```

### 对 TPOT 的影响

Decode 阶段每生成一个 token，都要让新 token 看历史上下文。上下文越长，历史 K/V 越多，读取和 attention 匹配压力越大。

```text
历史上下文变长
   |
   v
每个新 token 要匹配和读取更多 K/V
   |
   v
每 token 生成耗时增加
   |
   v
TPOT 上升，output tokens/s 下降
```

### 4K、8K、16K、32K 的直觉差异

| 上下文长度 | Prefill 压力 | Decode 读取 KV Cache 压力 | 用户感受 |
|---:|---|---|---|
| 4K | 中等 | 中等 | 首 token 和后续输出通常较容易接受 |
| 8K | 更高 | 更高 | TTFT 可能更明显 |
| 16K | 高 | 高 | TPOT 和吞吐压力更明显 |
| 32K | 很高 | 很高 | 对显存、带宽、调度都更敏感 |

> **重点提示**
>
> 长上下文不是只让“输入变长”。它会同时影响首次响应时间、每 token 生成速度、显存占用和系统调度。

---

## 18. 和先导杯 Qwen3.5-27B 推理优化指标的关系

先导杯 Qwen3.5-27B 推理优化比赛关注的不是“模型会不会回答”，而是“如何更快、更稳、更高吞吐地回答”。本课概念直接对应比赛指标。

| 比赛指标 | 含义 | 和本课概念的关系 |
|---|---|---|
| TTFT | 第一个 token 出现前的等待时间 | 主要受 prefill、prompt 长度、调度、排队影响 |
| TPOT | 每个输出 token 的耗时 | 主要受 decode、KV Cache 读取、模型计算影响 |
| output tokens/s | 每秒输出 token 数 | 和 TPOT、并发、批处理效率相关 |
| P99 | 99% 请求的最差延迟边界 | 受长尾请求、长上下文、资源争用影响 |

### 为什么 Qwen3.5-27B 这种规模要重视推理优化

`27B` 粗略表示约 270 亿参数。参数越多：

- 权重读取压力更大。
- 矩阵乘法更重。
- 显存占用更高。
- 多请求并发时调度更难。

再叠加长上下文和 KV Cache，推理系统就不只是“跑一个模型”，而是要解决：

- 如何组织批处理。
- 如何管理 KV Cache。
- 如何减少显存碎片。
- 如何提高 GPU 利用率。
- 如何降低 TTFT 和 TPOT。
- 如何避免 P99 延迟过高。

```text
模型大
  + prompt 长
  + 输出长
  + 并发高
  + KV Cache 多
        |
        v
推理优化变成系统工程问题
```

> **类比盒子：餐厅出餐**
>
> TTFT 像顾客等第一道菜的时间。TPOT 像后续每道菜上菜间隔。output tokens/s 像厨房整体出餐速度。P99 像最倒霉的 1% 顾客等了多久。比赛优化的目标不是只让一个顾客快，而是让大量顾客都稳定地快。

---

## 19. 常见误区

### 误区一：embedding 已经包含全部语义，所以不需要 Transformer

不对。embedding 是 token 的初始向量，不知道当前上下文。`它` 在不同句子里指代不同对象，必须通过 Attention 等机制结合上下文。

### 误区二：Attention 就是把所有前文平均一下

不对。Attention 会通过 Q-K 匹配得到不同权重，再对 V 加权求和。相关 token 权重大，不相关 token 权重小。

### 误区三：有了 KV Cache，decode 就没有成本

不对。KV Cache 避免重复计算历史 K/V，但每步 decode 仍然要计算当前 token，通过 Attention 读取历史 K/V，并跑完整个模型。

### 误区四：长上下文只影响输入阶段

不对。长 prompt 会影响 prefill 和 TTFT；长历史上下文也会影响 decode 阶段的 KV Cache 读取压力，从而影响 TPOT。

### 误区五：生成一个 token 只是词表里选一个词

不对。词表选择是最后一步。在它之前，当前状态已经经过了所有 Transformer Blocks 的大量计算。

### 误区六：27B 的显存占用只等于参数大小

不对。参数大小只是权重规模直觉。真实推理还要考虑 KV Cache、运行时缓冲、并发请求、框架管理、并行策略等。

---

## 20. 自测题

### 题 1：为什么 `它` 的 embedding 本身不能决定它指代谁？

<details>
<summary>参考答案</summary>

因为 `它` 的 embedding 是一个初始固定表示，不包含当前句子的上下文。只有结合前面出现的 `书`、`猫`、`服务器` 等 token，模型才能判断 `它` 在当前语境中指代什么。

</details>

### 题 2：Self-Attention 主要解决什么问题？

<details>
<summary>参考答案</summary>

它解决“当前 token 应该关注上下文中哪些 token”的问题。通过 Q-K 匹配得到权重，再对 V 加权求和，让当前 token 的表示吸收相关上下文信息。

</details>

### 题 3：Causal Attention 为什么不能看未来 token？

<details>
<summary>参考答案</summary>

因为生成时未来 token 还没有生成。如果模型预测当前 token 时能看到未来 token，就相当于作弊，也会导致训练和推理规则不一致。

</details>

### 题 4：Q、K、V 分别可以怎样直观理解？

<details>
<summary>参考答案</summary>

Q 是“我想找什么”，K 是“我如何被匹配”，V 是“如果别人关注我，我能提供什么内容”。模型用 Q 和 K 算匹配分数，再用分数权重汇总 V。

</details>

### 题 5：Prefill 和 Decode 的主要区别是什么？

<details>
<summary>参考答案</summary>

Prefill 处理用户 prompt 的所有 token，并建立 KV Cache，主要影响 TTFT。Decode 逐 token 生成输出，每步读取历史 KV Cache 并追加新 token 的 K/V，主要影响 TPOT 和 output tokens/s。

</details>

### 题 6：KV Cache 省掉了什么，又带来了什么成本？

<details>
<summary>参考答案</summary>

KV Cache 省掉了对历史 token 的 K/V 重复计算。但它需要显存保存每层每个历史 token 的 K/V，并在 decode 时反复读取，长上下文和高并发会带来显存与带宽压力。

</details>

### 题 7：为什么长上下文会同时影响 TTFT 和 TPOT？

<details>
<summary>参考答案</summary>

长 prompt 会让 prefill 处理更多 token，因此 TTFT 可能变大。长历史上下文会让 decode 每步读取和匹配更多 K/V，因此 TPOT 可能变大，output tokens/s 可能下降。

</details>

### 题 8：为什么生成一个 token 要经过所有 Transformer Blocks？

<details>
<summary>参考答案</summary>

因为最终 logits 依赖最后一层的输出，而最后一层输出来自前面所有层的逐层加工。每层都对上下文表示、特征组合和最终预测有贡献。

</details>

---

## 21. 本课小结

本课可以压缩成一条主线：

```text
embedding 只是初始表示
        |
        v
token 的真实含义依赖上下文
        |
        v
Transformer 用多层 Block 处理上下文
        |
        v
Self-Attention 让 token 回看相关历史 token
        |
        v
MLP/FFN 继续加工每个 token 的表示
        |
        v
生成一个 token 要跑完整个模型
        |
        v
Prefill 建立 KV Cache，影响 TTFT
        |
        v
Decode 逐 token 读取和更新 KV Cache，影响 TPOT 和 output tokens/s
```

最重要的理解点：

- 大模型生成一个 token，不是简单查表，而是完整执行一次深层 Transformer 计算。
- Attention 让当前 token 能根据上下文选择重点关注的信息。
- Q/K/V 是 Attention 的核心机制：查询、匹配、取内容。
- Causal Attention 保证模型只能看当前和过去，不能偷看未来。
- MLP/FFN 也会带来大量矩阵乘法成本。
- KV Cache 能减少历史 K/V 的重复计算，但会消耗显存并带来带宽压力。
- 长上下文会增加 TTFT、TPOT 和系统调度难度。
- 先导杯推理优化指标本质上都和这些内部计算、缓存和调度有关。

---

## 22. 下一课预告

第三课：Prefill、Decode 与 KV Cache 深入理解——如何用 TTFT、TPOT、output tokens/s 定位瓶颈

下一课会继续沿着本课最后的内容往下讲：

- 如何更精确地区分 prefill 瓶颈和 decode 瓶颈。
- 为什么 TTFT 高不一定代表 TPOT 高。
- 为什么 output tokens/s 需要结合并发和批处理理解。
- KV Cache 管理为什么会影响 P99。
- 在先导杯推理优化中，如何用指标判断瓶颈大概在哪一段。
