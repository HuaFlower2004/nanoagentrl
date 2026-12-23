# nanoagentrl

[English](README.md) | 中文

用强化学习教一个小模型使用工具。一个读得完的文件，一块 8 GB 显存的笔记本显卡，一个晚上。

![测试题正确率随训练时间的变化](docs/assets/learning-curve.png)

模型拿到一个从没见过的 SQLite 数据库和一个问题，手里有两个工具：`schema` 显示表结构，`sql` 执行查询。它先看表，写查询，读结果或报错，
不对就再试，最后给出答案。

训练前，Qwen3-0.6B 在 500 道测试题里做对 26.2%；在笔记本 RTX 4060 上做 {{MINUTES}} 分钟强化学习之后，做对 {{TRAINED}}（三个种子的平均）。
测试用的数据库来自训练时没出现过的几类表结构，除了 `id` 和 `name`，表名和列名没有一个相同。

{{HERO_TRANSCRIPT_ZH}}

[每种题型各一段完整对话](results/transcripts.md)，包括训练后仍然做错的。

## 快速上手

```bash
git clone https://github.com/HuaFlower2004/nanoagentrl && cd nanoagentrl
pip install -e .
python nanoagentrl.py --smoke
```

这一步不需要显卡，也不下载任何东西：一个随机初始化的小模型，用训练 Qwen3 的同一份代码，大约半分钟学会一个玩具任务。

有 8 GB 显存的 NVIDIA 显卡，就可以训练真正的模型。第一次运行会下载 1.5 GB 权重：

```bash
python nanoagentrl.py --steps 30          # 5 分钟：学会把两个工具串起来用
python nanoagentrl.py --env sql_env:SQL   # {{MINUTES}} 分钟：图里的那次训练
python nanoagentrl.py --eval_only --load runs/sql/last.pt
```

Windows 上 pip 装到的 torch 不带 CUDA，请先到 [pytorch.org](https://pytorch.org/get-started/locally/) 查好安装命令。

5 分钟的那次训练，问的是“Ada 的经理的经理在哪个房间？”这类问题。没训练过的模型会把所有查询一次发出去，那时它还不知道第二次该查谁，所以只会做
不涉及经理的题：128 道里对 35 道。30 步之后，它学会了一个人一个人往上查，128 道全对，而且测试用的人名在训练里从没出现过
（[输出](results/train-staff.txt)）。

如果只想要命令行工具，`pip install git+https://github.com/HuaFlower2004/nanoagentrl` 会装好 `nanoagentrl` 命令。不过这个仓库的
重点是那个文件本身。

## 文件里有什么

[nanoagentrl.py](nanoagentrl.py) 连注释一共 {{LINES}} 行，可以从头读到尾。依赖只有 torch，以及 transformers（只用它的权重、层和 tokenizer）。
背后没有 RL 库，没有 LoRA 库，也没有推理引擎。

| 行 | 部分 | 做什么 |
|---|---|---|
| [38-86](nanoagentrl.py#L38-L86) | Configuration | 所有设置，每一项同时也是命令行参数 |
| [89-157](nanoagentrl.py#L89-L157) | Environment | 你要继承的类：问题、工具、打分 |
| [160-190](nanoagentrl.py#L160-L190) | Chat format | 文字变成 token 的唯一两处 |
| [193-284](nanoagentrl.py#L193-L284) | Model | 注意力函数、LoRA、合并权重 |
| [287-447](nanoagentrl.py#L287-L447) | Rollout | KV cache，带工具的多轮批量采样 |
| [450-550](nanoagentrl.py#L450-L550) | Update | advantage、log-prob、loss、梯度更新 |
| [553-583](nanoagentrl.py#L553-L583) | Evaluation | 正确率和区间，保存对话 |
| [586-776](nanoagentrl.py#L586-L776) | Training loop | 日志、checkpoint、断点续跑、命令行 |

环境各自放在单独的文件里：快速上手用的 [staff_env.py](staff_env.py)，还有 [sql_env.py](sql_env.py) 和
[calculator.py](calculator.py)。自己写一个大约 30 行，[做法在这里](docs/your-own-environment.zh-CN.md)。

其余的看文档：

- [逐段讲解](docs/walkthrough.zh-CN.md)：按顺序讲完整个文件，带公式和我们的实测数字。
- [15 个面试题](docs/interview.zh-CN.md)：这个仓库能帮你答上来的问题，每题都指到具体代码行。
- [踩过的坑](docs/what-went-wrong.zh-CN.md)：做的过程中失败过哪些次，怎么找到原因，怎么解决。

## 原理

```
        问题                 8 道题，每道尝试 8 次
         |
   +--> 采样                 64 个 episode 一批，从第一个 token 到最后一个共用一份 KV cache。
   |     |                   调用了工具的行接着读结果，其他行继续往下写
   |    打分                 答对 1 分，答错 0 分
   |     |
   |   advantage             自己的得分减去同一道题 8 次尝试的平均分
   |     |
   +--- 更新                 提高较好的尝试里那些 token 的概率，降低其余的（GRPO）
```

容易写错的几处，以及它们在哪里：

- **采样时是哪些 token，训练时就用哪些。** 写完的一轮不会变成文字再重新 tokenize。对 Qwen3 来说，那样做会改动每一个
  episode（[实测](docs/walkthrough.zh-CN.md)）。只有新增的工具输出才需要编码：[`def observation_tokens`](nanoagentrl.py#L174)。
- **只有采样出来的 token 进 loss。** prompt 和工具输出不是模型写的：[`def loss_mask`](nanoagentrl.py#L481)。
- **所有行一步一格同时前进。** 到了某一格，要么已经有 token，要么采样一个。所以左边没有 padding，也没有哪一行要停下来等别的行读完工具
  输出：[`def rollout`](nanoagentrl.py#L374)。
- **baseline 按组算。** 只和同一道题的其他尝试比：[`def advantages`](nanoagentrl.py#L453)。
- **loss 除以整步的 token 数。** 这样为了省显存而切分批次，不会改变梯度：
  [`loss = -gain.sum() / n_tokens`](nanoagentrl.py#L528)。

这些性质都有测试，在 CPU 上用一个随机的两层模型就能跑：采样时和更新时的 log-prob 相等；整批采样和逐个采样得到相同的 token；梯度和最朴素的实现
一致；中断后接着跑，和一直没停的状态完全相同。

## 结果

这一页所有训练的命令都在 [experiments/run_all.sh](experiments/run_all.sh)，在笔记本 RTX 4060 上总共约 {{HOURS}} 小时。日志在
[results/](results)。

### 训练前后

{{RESULT_TABLE_ZH}}

{{RESULT_TEXT_ZH}}

![各题型的正确率](docs/assets/by-question.png)

### 消融实验

{{ABLATION_TABLE_ZH}}

{{ABLATION_TEXT_ZH}}

![消融实验](docs/assets/ablations.png)

### 时间和显存

{{BUDGET_ZH}}

## 硬件

{{HARDWARE_ZH}}

## 和其他项目比

要训练大模型，或者训练很多模型，请用表格最后一行那类框架。这个仓库是用来弄懂它们在做什么的。

| 项目 | 多轮工具调用 | 训练什么 | 自述的硬件 |
|---|---|---|---|
| nanoagentrl | 有 | Qwen3-0.6B 上的 LoRA，一个文件 | 一块 8 GB 笔记本显卡 |
| [minimind](https://github.com/jingyaogong/minimind) | 有，每次一个 episode | 自己的 64M 模型，从预训练一直到带奖励模型的 agent RL | 一块 RTX 3090 |
| [nanochat](https://github.com/karpathy/nanochat) | 生成过程中可以用计算器 | 从零训练自己的模型，再用 REINFORCE 做 GSM8K | 8 卡 H100 节点，或单卡等 8 倍时间 |
| [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero) | 无 | Qwen2.5-3B 做 countdown，不依赖 transformers | 48 GB，开 offload 可用 24 GB |
| [nano-aha-moment](https://github.com/McGill-NLP/nano-aha-moment) | 无 | 3B 模型全参数训练，做 countdown，一个 notebook | 80 GB |
| [simple_GRPO](https://github.com/lsdefine/simple_GRPO) | 无 | Qwen2.5-3B 和 7B 做 GSM8K，采样和训练分两个进程 | 两块显卡 |
| [Search-R1](https://github.com/PeterGriffinJin/Search-R1)、[RAGEN](https://github.com/RAGEN-AI/RAGEN)、[verl-agent](https://github.com/langfengQ/verl-agent) | 有 | 更大的模型，用于搜索引擎、游戏、网店 | verl-agent：两块 H100 训练 7B |

## 局限

- **题目是程序生成的。** 十种题型，十二类表结构。测试用的表结构是新的，题型不是。它不是通用的 text-to-SQL 模型，我们也没有在公开基准上测过。
{{LIMIT_MONTH_ZH}}
- **样本不大。** 主实验三个种子，消融实验一到两个。两个消融之间差几个百分点，属于噪声。
- **单卡、单进程、短 episode。** 采样和更新互相等待。一个 episode 默认最多 704 个 token；cache 的大小是行数乘长度，长上下文放不下。
- **只在 Qwen3-0.6B 上测过**，训练时关闭了思考。其他模型只要 transformers 支持、层的名字是常见的那几个、chat template 支持工具，应该也能用。
- **真正训练需要 NVIDIA 显卡。** 速度靠 CUDA graph。苹果和 AMD 的显卡没有测过。
- 奖励来自一个知道答案的程序。没有奖励模型，答案无法自动检查的任务用不了。

## 参与

最有用的是附带一个失败测试的 bug 报告，命令见 [CONTRIBUTING.md](CONTRIBUTING.md)。新功能应该让这个文件更短，或者更清楚。

MIT 许可证。Qwen3-0.6B 的权重采用 Apache-2.0，运行时从 Hugging Face 下载。
