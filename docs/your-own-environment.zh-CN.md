# 用自己的任务来训练

[English](your-own-environment.md) | [中文](your-own-environment.zh-CN.md)

一个环境就是一个类，包含三样东西：问题、工具、打分。下面这个是完整的，快速上手里训练的就是它（[staff_env.py](../staff_env.py)）。agent 要在一家公司里顺着“经理的经理”一层层往上查，一次只能查一个人：

```python
import random
import re

from nanoagentrl import Env, tool

NAMES = {
    "train": "Ada Bruno Carla Deniz Elif Farid Greta Hugo Ines Jonas".split(),
    "test": "Kaya Lena Milo Nadia Omar Petra Quentin Rosa Sven Tara".split(),
}


class Staff(Env):
    """Follow a chain of managers: what is the room of the manager of the manager of Ada?"""

    system = (
        "Answer the question about the staff of a company. First find out who the question is "
        "about: look up the manager of a person with the manager tool, if necessary several "
        "times. Then look up the room of this person with the room tool. At the end, reply with "
        "the room number only."
    )
    tools = [
        tool("manager", "Return the name of the manager of a person.", person="string"),
        tool("room", "Return the room number of a person.", person="string"),
    ]

    def __init__(self, seed, split="train"):
        rng = random.Random(f"staff/{split}/{seed}")
        names, rooms = rng.sample(NAMES[split], 10), rng.sample(range(100, 1000), 10)
        self.manager = {name: names[i - 1] for i, name in enumerate(names)}
        self.room = dict(zip(names, rooms))
        person, steps = rng.choice(names), rng.randint(0, 3)
        self.question = f"What is the room of {'the manager of ' * steps}{person}?"
        self.tag = f"managers={steps}"  # evaluation prints the success rate for every tag
        for _ in range(steps):
            person = self.manager[person]
        self.gold = str(self.room[person])

    def call(self, name, args):
        table = self.manager if name == "manager" else self.room
        return str(table[args["person"]])  # KeyError for a wrong name: the model gets to read it

    def score(self, answer):
        return float(re.findall(r"\d+", answer)[-1:] == [self.gold])
```

先看没训练过的模型表现如何，再训练，再看一次：

```bash
python nanoagentrl.py --eval_only --env staff_env:Staff
python nanoagentrl.py --env staff_env:Staff --steps 60
python nanoagentrl.py --eval_only --load runs/staff/last.pt
```

`--env` 的写法是 `模块:类名`。当前目录下的 `my_env.py`，写成 `--env my_env:MyClass`。

没训练过的模型只会做不涉及经理的题：500 道里对了 126 道，其余一道都没对。它会把两次查询一起发出去，那时还不知道第二次该查谁。训练之后 500 道全对，而且测试用的人名在训练里从没出现过。查三层的能力，是在学会查两层之后才出现的（[训练输出](../results/train-staff.txt)）：

| 步数 | 分钟 | 不涉及经理 | 1 层 | 2 层 | 3 层 |
|---|---|---|---|---|---|
| 0 | 0 | 35/35 | 0/34 | 0/32 | 0/27 |
| 10 | 1.8 | 35/35 | 34/34 | 24/32 | 1/27 |
| 20 | 3.6 | 35/35 | 34/34 | 32/32 | 19/27 |
| 30 | 5.2 | 35/35 | 34/34 | 32/32 | 27/27 |

用同一个种子再跑一次，查三层要到第 40 至 60 步之间才学会（[输出](../results/train-staff-again.txt)）。

## 开始训练之前

**读一读没训练过的模型写的对话。** `--eval_only` 会把全部对话写进 `eval.txt`。从里面能看出模型懂不懂这些工具，而训练能不能起步就看这一点。如果它一道题都做不出来，奖励全是 0，就没有东西可学。我们的第一版 SQL 工具就是这样（[踩过的坑](what-went-wrong.zh-CN.md)）。办法按顺序试：把工具改得更好用；把提示写清楚；在难题里掺一些简单题。

**自己先作弊试试。** 固定回答一个答案，是不是经常能对？某条记录的位置会不会泄露答案？模型把所有可能的答案都列出来，会不会算对？只要漏洞比正经解法更容易碰到，训练就一定会找到它。

**让测试集真的不一样。** `split` 取 `"train"` 或 `"test"`。如果两边出自同一个题池，分数只说明模型学会了这个题池里的技能。上面的例子把测试用的人名留在训练之外，[sql_env.py](../sql_env.py) 则把整套表结构都留在训练之外。

**工具输出尽量短。** 每个 token 都要占一格 cache，还要多走一步。整个 episode 的长度上限是 `max_len`。

## 奖励怎么给

`score` 可以返回任何数，日志里的 `solved` 统计奖励不小于 1 的 episode。先从“做对给 1，其余给 0”开始。给中间步骤发奖励（比如调用了工具就加分）要小心：这种分比做对题更容易拿，模型会专门去拿它。

`call` 里抛出的异常会变成工具输出，模型看得到，可以应对。`score` 和 `__init__` 里的异常会让程序停下来，因为那是 bug。
