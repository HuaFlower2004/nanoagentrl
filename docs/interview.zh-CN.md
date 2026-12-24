# 用这个仓库能答上来的 15 个面试题

[English](interview.md) | [中文](interview.zh-CN.md)

每道题的回答都指到具体的代码行，有实测数字的也一并给出。建议先自己答，再去看代码。

### 1. 多轮 episode 里，哪些 token 有梯度？为什么？

只有模型自己采样的 token。一个 episode 的概率是各个 token 概率的连乘，prompt 和工具输出那几项与参数无关，取对数求梯度时就没了。所以遮掉它们是策略梯度公式的要求，不是经验技巧。

代码：[`e.mask.append(1)`](../nanoagentrl.py#L422)，[`def loss_mask`](../nanoagentrl.py#L476)。实测：把工具输出也算进 loss，两次 60 步的训练从 73.4% 和 54.2% 变成 49.4% 和 1.0%。模型学会了自己写工具输出：编一个查询结果，再照着回答（[例子](../results/invented-tool-output.txt)）。

### 2. 为什么写完的一轮不能重新 tokenize？

更新时需要的是“当时采样的那条序列”的 log-prob。解码再编码不一定得到原来的 id；Qwen3 的 chat template 还会删掉前面几轮里空的 think 块。token 一变，算出来的就是另一条序列的 log-prob。

代码：[`def observation_tokens`](../nanoagentrl.py#L174) 只编码新增的部分。实测（[retokenize.py](../experiments/retokenize.py)）：248 个 episode 全都被模板改动过，log-prob 和采样时平均差 0.75；直接用记下的 token，只差 0.009。

### 3. 一个 batch 里每一行调用工具的时机都不同，怎么一起生成？

所有行一步一格同时往前走。到了某一格，这一行要么已经有 token（问题或工具输出），要么采样一个。谁也不用等谁；左边没有 padding，也就不需要 padding mask，所有行共用同一组 position id。

代码：[`def rollout`](../nanoagentrl.py#L369)，关键判断是 [`if not e.done and len(e.ids) == t:`](../nanoagentrl.py#L397)。测试：整批生成和逐个生成的 token 完全一致（[test_rollout.py](../tests/test_rollout.py)）。

### 4. 那 padding 出现在哪里？为什么不需要 attention mask？

出现在更新阶段。各个 episode 长度不同，在右边补齐。因果注意力只看左边，所以真正的 token 永远看不到 padding，padding 位置自己的输出也没人用。

代码：[`def attention`](../nanoagentrl.py#L196) 里 `mask is None` 的分支，以及 [`pad = lambda xs`](../nanoagentrl.py#L510)。

### 5. GRPO 的 advantage 是什么？为什么要按组算？

奖励减去同一道题所有尝试的平均奖励。组平均代替了 PPO 的 value 网络，用来估计这道题有多难。没有 baseline 的话，只要做对就全部加强，哪怕题目很简单；做错的又完全没有信号。

代码：[`def advantages`](../nanoagentrl.py#L448)。实测：我们的实验看不出差别。60 步之后，不用 baseline 的两个种子是 65.6% 和 59.8%，用的是 73.4% 和 54.2%，还不如种子之间的差距大。理论上它减小的是噪声，并不改变最优解。

### 6. 一组尝试的奖励全都一样，会怎样？

advantage 全是 0，没有梯度。代码里跳过它们的反向传播，但分母仍然算上它们的 token：有用的题少了，这一步的梯度就该小一些。在我们的训练里这才是常态：前 20 步占 61% 到 68%，最后 20 步占 93% 到 96%。

代码：[`live = [`](../nanoagentrl.py#L499)，日志里的 [`"dead_groups": dead`](../nanoagentrl.py#L545)。

### 7. loss 是按 token 归一化，还是按序列？

除以整步所有采样 token 的总数。按序列平均的话，短回答里的一个 token 会比长回答里的更重，又长又错的回答受罚更轻，模型就会学着写长。按 micro-batch 平均的话，梯度会随着怎么切分而变，而切分只是为了放进显存。

代码：[`loss = -gain.sum() / n_tokens`](../nanoagentrl.py#L523)。测试：很多小批累积的梯度等于一个大批的梯度（[test_update.py](../tests/test_update.py)）。

### 8. 概率比值和 clip 有什么用？

一批数据的第一步更新，比值就是 1，梯度等于最朴素的策略梯度。同一批数据用第二遍、第三遍时 clip 才起作用：概率已经变了 20% 以上的 token 不再继续推。这个比值也是最好的自检：如果第一步就不是 1，说明采样和更新在 token、位置、mask 或温度上有一处对不上。

代码：[`ratio = (logp - old_logp).exp()`](../nanoagentrl.py#L519)，日志里的 [`sums["ratio_err"]`](../nanoagentrl.py#L537)。实测：三次训练里 |ratio - 1| 的平均值在 0.005 到 0.009 之间，来自 bf16 的舍入。

### 9. 原版 GRPO 的 KL 惩罚需要吗？

它让策略不要离原模型太远。DAPO 去掉了它，这里默认也关着。想打开的话，参考模型不多占显存：把 LoRA 关掉，就是原模型。

代码：[`if cfg.kl_coef > 0:`](../nanoagentrl.py#L524)。

### 10. 自己写 LoRA，哪些细节最要紧？

$B$ 初始化为 0，训练才是从原模型出发。$A$、$B$ 用 float32，否则小的更新会被 bf16 舍掉。$A$ 的大小决定了 $B$ 变一点，输出变多少。

代码：[`class LoRA`](../nanoagentrl.py#L220)。实测：$A$ 大了 20 倍，走一步策略就废了（[踩过的坑](what-went-wrong.zh-CN.md)）。秩的影响没那么大：60 步之后，rank 2 的两个种子是 62.6% 和 64.0%，rank 8 是 73.4% 和 54.2%，分不出高下。

### 11. 学习率怎么定？

开长跑之前，先量一步更新会让策略变多少。在我们的一批数据上，学习率 1e-4 走一步，KL 是 0.003；3e-4 是 0.11；1e-3 是 0.55（[输出](../results/lr_probe.txt)），所以用 1e-4。梯度裁剪保护不了你：Adam 会除以梯度的大小，裁剪之后步子还是一样大。

代码：[lr_probe.py](../experiments/lr_probe.py)。

### 12. 显存主要花在哪里？

采样时是 cache：每行每个 token 要 112 KB，64 行、每行 704 个 token 就是 4.8 GB，另外权重占 1.1 GB。训练时是激活值：开着 gradient checkpointing，每次反向最多 4096 个 token，峰值 1.8 GB。再往下是 logits，每个位置 0.6 MB，所以只算采样 token 的位置（[输出](../results/bench.txt)）。

代码：[`def token_logps`](../nanoagentrl.py#L458)，[`set_per_process_memory_fraction`](../nanoagentrl.py#L633)。

### 13. 速度的瓶颈在哪里？

在启动 GPU 任务，不在计算本身。解码一步要启动 2964 个 kernel，从 Python 里逐个启动大约要 240 ms，1 行和 64 行都一样。用 CUDA graph 录一次再重放，1 行 13 ms，64 行 24 ms。

代码：[`def feed`](../nanoagentrl.py#L327)。实测：[bench.py](../experiments/bench.py)。

### 14. 如果模型一开始一道题都做不出来呢？

那 advantage 永远是 0，训练多久都没用。RL 需要第一次成功。我们就遇到了：只有一个 `sql` 工具时，没训练过的模型 500 道题只对 9 道；加上一个显示表结构的工具，变成 131 道，训练马上就能起步（[踩过的坑](what-went-wrong.zh-CN.md)）。

原本会一点的，也可能在训练中丢掉。“哪本书页数最多”这类题，没训练过的模型采样 512 次能碰对 20 次；我们有一个种子认准了一种错误答法，训练之后 512 次里一次都不对（[输出](../results/exploration.txt)）。

代码：[`class SQL`](../sql_env.py#L291) 的两个工具。

### 15. 怎么确认它是真的学会了，而不是钻了空子？

做了四件事。测试库来自另一批表结构，表名列名都换过。标准答案由 Python 算出，不是跑参考 SQL 得来的，有测试对比两者。固定答案和几种简单的捷径都在测试里拿去试过，这样抓到过一个漏洞。最后，读完整的对话。三个训练好的模型一共做对 1132 道测试题，答案全都出现在最后一次查询的结果里（[统计](../results/behavior.txt)）。

代码：[`def score`](../sql_env.py#L467)，[test_sql_env.py](../tests/test_sql_env.py)。

### 最后，可以反问的一题

“这个差距比噪声大吗？”128 道题的成功率，95% 区间大约是上下 8 个百分点（[`def wilson`](../nanoagentrl.py#L551)），换个种子又是另一条曲线。我们的三个种子，代码和设置完全一样，最后是 82.6%、62.8% 和 81.0%。
