# 逐段讲解

[English](walkthrough.md) | [中文](walkthrough.zh-CN.md)

这一页从头到尾过一遍 [nanoagentrl.py](../nanoagentrl.py)。代码里一眼能看懂的不重复，只讲代码背后的道理：少量公式，加上我们实测的数字。链接都直接指到对应的那一行。

## 1. 一个 episode 就是一串 token

模型读问题，写出一轮回复。回复里如果有工具调用，就去执行工具，把结果接在后面，模型继续写下一轮。哪一轮没有工具调用，那一轮就是最终答案，episode 到此结束，答对得 1 分，答错得 0 分。

对模型来说，这些全在同一条序列里：

```
tokens   问题    | 第 1 轮 | 工具输出  | 第 2 轮 | 工具输出  | 答案
mask     0 0 0 0   1 1 1    0 0 0 0 0   1 1 1    0 0 0 0 0   1 1 1
```

整条序列的概率是每个 token 的概率连乘。模型采样出来的 token 贡献的是策略 $\pi_\theta(x_t \mid x_{<t})$；工具输出的 token 贡献的是“工具会返回这段内容”的概率，它和 $\theta$ 无关。所以最大化期望奖励 $J(\theta) = E[R]$ 时，梯度里只剩下模型自己采样的 token：

$$\nabla J = E\Big[ (R - b) \sum_{t:\ \text{mask}_t = 1} \nabla \log \pi_\theta(x_t \mid x_{<t}) \Big]$$

$b$ 是 baseline，只要不依赖这个 episode 自己做了什么，取多少都不影响期望，只影响方差。

也就是说，把 prompt 和工具输出从 loss 里遮掉，是公式本来就要求的，算不上什么稳定训练的技巧。整个程序就在算这一个式子：采样 episode，打分，减 baseline，走一步梯度。

## 2. 环境

想训练自己的任务，要写的就是 [`Env`](../nanoagentrl.py#L103) 的一个子类：一个问题、一组工具、执行工具的 `call`、给答案打分的 `score`。[`def step`](../nanoagentrl.py#L127) 负责中间的衔接：在写完的一轮里找 `<tool_call>`，找不到，这一轮就当作答案。

[`def _run`](../nanoagentrl.py#L135) 把所有错误都变成文字：JSON 写坏了、工具名不存在、你的代码抛了异常。模型读到错误信息，可以再试一次。看懂报错并改对，本来就是要学的能力。

最小的例子是 [staff_env.py](../staff_env.py)，[另有一页](your-own-environment.zh-CN.md)专门讲它；最大的是 [sql_env.py](../sql_env.py)。

一道题完全由种子决定，随时可以原样重建；`split` 用来分开训练题和测试题。SQL 环境里两边用的是不同的表结构：除了 `id` 和 `name`，测试库的表名和列名在训练里一个都没出现过。

## 3. 文字只在两个地方变成 token

[`prompt_tokens`](../nanoagentrl.py#L163) 用模型自带的 chat template 渲染问题和工具说明。[`observation_tokens`](../nanoagentrl.py#L174) 生成两轮之间的那一段：上一轮的结尾、工具输出、下一轮的开头。

模型自己写的内容，采样时是哪些 id 就一直保留哪些 id，不会先解码成文字再编码回来。很多训练代码把对话存成 messages，更新时重新 tokenize 一遍，这样会出两个问题。[retokenize.py](../experiments/retokenize.py) 在 248 个 episode、14,964 个采样 token 上量过：

- 解码再编码，得不到原来的 id。750 轮里有 24 轮（3.2%）变了，因为模型切词的方式和 tokenizer 不总是一样。
- Qwen3 的 chat template 会改写历史。关掉思考时，每一轮开头都有一个空的 `<think></think>`，而模板只给最后一轮保留它。所以只要调用过工具，整段对话就和模型当时看到的不一样。

于是更新时算的 log-prob，属于一条模型从来没见过的序列：

| 训练序列的来源 | 和采样时 log-prob 的平均差 | 差超过 1 的 token |
|---|---|---|
| 采样时记下的 token（本仓库） | 0.009 | 0.00% |
| messages 重新过一遍 chat template | 0.749 | 7.18% |

剩下的 0.009 来自 bf16 的舍入：采样时带着 cache 一个一个算，更新时整条一起算。换成 float32，两边的差在 2e-5 以内（[test_rollout.py](../tests/test_rollout.py)）。

## 4. 注意力

权重、层结构和 tokenizer 都来自 transformers，注意力函数换成了自己的，因为原来的解码太慢。[`def attention`](../nanoagentrl.py#L196) 分两种情况。

**训练时**没有 mask。同一批序列在右边补齐，而因果注意力从不往右看，所以 padding 影响不到真正的 token。position id 每一行都是 0、1、2……，也不需要特殊处理。

**解码时**读的是一块固定大小的 cache，要用 mask 把还没写的格子遮住。Qwen3 有 16 个 query 头、8 个 key/value 头，每两个 query 头共用一个 key/value 头。常见写法是把 key 和 value 复制一份给每个 query 头。解码时每次只有一个新 token，反过来做更划算：把共用同一个头的两个 query 当成两个 query 位置，cache 原地读，不用复制。

| 解码一步，28 层注意力，32 行 | cache 里 400 个 token | 800 个 token |
|---|---|---|
| PyTorch 的 `enable_gqa=True` | 147 ms | 266 ms |
| 给每个 query 头复制 key 和 value | 46 ms | 65 ms |
| 本仓库 | 23 ms | 19 ms |

第一行这么慢，是因为 Windows 版 PyTorch 没有编译 flash attention。

## 5. LoRA

[`class LoRA`](../nanoagentrl.py#L220) 包住一个线性层：

$$y = W x + \tfrac{\alpha}{r}\, B A x$$

$W$ 是 bf16，冻住不动。$A$ 和 $B$ 的秩 $r = 8$，只训练它们：505 万个数，而整个模型有 5.96 亿个。有三个细节：

- **$B$ 从零开始**，所以训练的起点就是原模型，有测试检查。
- **$A$ 和 $B$ 用 float32。** 学习率是 1e-4，而 bf16 的有效位只有 8 个比特。0.05 这么大的权重，相邻两个可表示的数差 0.0002，加上 0.0001 会被直接舍掉。
- **$A$ 的初始大小决定了真正的步长。** 第一次梯度只到得了 $B$，而 $B$ 的变化对输出的影响和 $A$ 成正比。我们一开始用的是 $1/\sqrt{r} = 0.35$，走一步策略就废了（[踩过的坑](what-went-wrong.zh-CN.md)）。通常的取值是 $1/\sqrt{3 \cdot \text{输入维度}} = 0.018$。

[`merge_lora`](../nanoagentrl.py#L266) 把 $\tfrac{\alpha}{r} B A$ 加回 $W$，得到一个普通模型。`--export` 用的就是它，导出后任何推理引擎都能加载。

## 6. 采样

各个 episode 长短不一。这一行在调工具，那一行的 SQL 才写到一半，第三行已经答完了。[`def rollout`](../nanoagentrl.py#L369) 只用一条规则处理：**所有行一起往前走，每一步一格。** 到了某一格，如果这一行已经有 token（来自问题或工具输出），就用它；没有，就采样一个。

```
格子   0         1         2         3         4
       0123456789012345678901234567890123456789012345678
第 0 行 question.....sssss[tool output....]ssssE
第 1 行 a longer question...ssssssss[tool output]sssE
第 2 行 question...ssss[tool output of another size]ssssE      s 采样得到，E 一轮结束
```

好处有三个：

- 左边没有 padding，也就没有 padding mask，所有行的 position id 都一样。批量生成里常见的那些 bug，大多没有机会出现。
- 什么都不重复算。调完工具 cache 还在，接着喂工具输出就行。如果每轮都调用一次 `model.generate`，整段对话每轮都要重读。
- 代价是读和写一样慢，一步一个 token。不过如果所有行接下来至少 8 个 token 都已知（比如大家第一步都去看表结构），这一段会一次性送进模型。

system prompt 和工具说明每一行都相同，只算一遍再复制（[`same = [`](../nanoagentrl.py#L386)）。一半的行结束之后，它们占的 cache 会被丢掉（[`engine.keep(`](../nanoagentrl.py#L404)）。

[`def extend`](../nanoagentrl.py#L419) 往 episode 里加一个采样出来的 token。如果它是一轮的结束符，就运行环境，把工具输出的 token 接到列表后面。这时列表会比 cache 长，cache 在后面几步里追上来。

采样用的就是普通 softmax。加上 top-k 或 top-p，采样的分布就和 loss 里算 log-prob 的分布不是同一个了。

### 为什么要用 CUDA graph

cache 归 [`class Engine`](../nanoagentrl.py#L290) 管。这个模型解码一步要启动 2964 个很小的 GPU 程序（kernel），从 Python 里一个个启动，比它们真正运行还慢：

| 解码一步 | 逐个启动 | 录制后重放 |
|---|---|---|
| 1 行 | 233 ms | 13 ms |
| 16 行 | 249 ms | 17 ms |
| 64 行 | 250 ms | 24 ms |

CUDA graph 把这些启动录下来一次，之后整体重放。录制要求形状固定，所以每一步读的 cache 窗口都是 64 的倍数，还没写的格子用 mask 遮住。重放得到的 logits 和直接算逐位相同（[test_gpu.py](../tests/test_gpu.py)）。

## 7. advantage

baseline 取同一道题所有尝试的平均奖励（[`def advantages`](../nanoagentrl.py#L448)）：

$$A_i = R_i - \frac{1}{m}\sum_{j=1}^{m} R_j$$

8 次尝试的奖励是 1 0 0 0 0 0 0 0 时，做对的那次是 +0.875，其余每次 -0.125。只在同一道题内部比较，题目本身的难易就抵消掉了。这就是 GRPO 的核心。PPO 要另外训练一个网络来估计这个 baseline。

如果所有尝试得分都一样，advantage 全是 0，这道题什么也教不了，日志里记作 `dead_groups`。在我们的三次训练里，前 20 步这样的组占 61% 到 68%，最后 20 步占 93% 到 96%。 这样的题有两种，都很正常：一种每次都会，一种从来不会。后一种正是这类方法的边界：RL 能让好的行为出现得更多，但不能凭空造出从没出现过的行为。

原版 GRPO 还会除以组内标准差。这会放大那些几乎所有尝试结果都一致的题，[Dr. GRPO](https://arxiv.org/abs/2503.20783) 说明了它会引入偏差。我们默认不除，`--std_norm` 可以打开。

## 8. loss

[`def update`](../nanoagentrl.py#L491) 带着梯度重新算一遍采样 token 的 log-prob，然后最小化

$$L = -\frac{1}{N} \sum_t \min\big(\rho_t A,\ \text{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon)\, A\big),
\qquad \rho_t = \frac{\pi_\theta(x_t \mid x_{<t})}{\pi_{\text{old}}(x_t \mid x_{<t})}$$

**比值 $\rho$。** 每批数据的第一步更新，策略还是采样时的那个，$\rho_t = 1$，梯度就是 $-\frac{1}{N} \sum_t A \nabla \log \pi_\theta(x_t \mid x_{<t})$，和第 1 节的公式一模一样。日志里的 `ratio_err` 是 $|\rho_t - 1|$ 的平均值，第一步应该接近 0。如果不是，说明采样和更新在某个地方对不上。训练不收敛时，先看这个数。

**clip** 只有在同一批数据走好几步时才起作用（`--epochs 2`）：某个 token 的概率已经变了 20% 以上，就不再继续推它。

**按什么归一化。** $N$ 是这一步里所有采样 token 的总数。有三种做法，其中两种有问题：

- *除以 micro-batch 的 token 数。* 分批只是为了放得进显存。每一小批除以各自的 token 数，梯度就会随着怎么切分而变。有测试对比了很多小批和一个大批的梯度。
- *先在每个 episode 内求平均，再对 episode 平均。* 短 episode 里的一个 token 会比长的更重。Dr. GRPO 指出了后果：错误的回答越长，受的惩罚越轻，模型就会学着在答错时多说话。
- *除以整步的 token 数。* 每个采样出来的 token 权重相同。

**KL。** `--kl_coef` 惩罚偏离原模型。原模型不用另外存一份，把 LoRA 关掉就是。DAPO 去掉了这一项，我们默认也不用。

**显存。** 词表有 151,936 个词，float32 的 logits 每个位置就要 0.6 MB。[`def token_logps`](../nanoagentrl.py#L458) 只让采样 token 的位置过输出层，每 256 个一块，反向时重算。各层再用 gradient checkpointing，省下其余的部分。

| gradient checkpointing | 每次反向的 token 数 | 速度 | 显存峰值 |
|---|---|---|---|
| 开 | 4096（默认） | 3285 token/s | 1.84 GB |
| 开 | 16384 | 2867 token/s | 3.23 GB |
| 关 | 2048 | 3044 token/s | 5.13 GB |
| 关 | 4096 | | 显存不足 |

这些数字都来自 [bench.py](../experiments/bench.py)（[输出](../results/bench.txt)），测的时候 CPU 上还跑着别的程序。

## 9. 评测

[`def evaluate`](../nanoagentrl.py#L558) 用贪心解码做测试集的前 `eval_n` 道题，每次都是同样的题。[`def wilson`](../nanoagentrl.py#L551) 给出 95% 区间：128 道题时，大约是上下各 8 个百分点。所以在 128 道题上，60% 和 65% 完全可能是同一个水平。

每次评测会往 `samples.txt` 里写四段完整对话。一定要看：曲线不会告诉你，模型是不是找到了不做题也能拿分的办法。

## 10. 训练循环

[`def train`](../nanoagentrl.py#L647) 就是采样、更新、记日志，一直重复。每一步用到的随机数都由种子和步数算出来（[`torch.manual_seed(cfg.seed * 1_000_003 + step)`](../nanoagentrl.py#L673)），所以中断后接着跑，结果和一口气跑完相同，checkpoint 里只需要 LoRA 权重、优化器状态和步数。这一点在 CPU 上有测试。

在 GPU 上，第一步能完全重复，后面就不行了：kernel 舍入的顺序不同，某个采样 token 一变，两次训练就越走越远。快速上手的训练用同一个种子跑了两次，30 步时分别做对 128 道里的 128 道和 101 道，60 步时两次都全对（[第一次](../results/train-staff.txt)，[第二次](../results/train-staff-again.txt)）。

## 大规模训练有什么不同

这个程序采样时不更新，更新时不采样。只有一张卡，没有更好的安排。卡多的时候，采样和训练在不同机器上同时进行，新权重不断发给负责采样的那一边；某一行结束后立刻补上新的一行（continuous batching），而我们要等到一半的行都结束才缩小批次。loss、mask、advantage，以及关于 token 的那条规矩，都不变。
