# Train on your own task

[English](your-own-environment.md) | [中文](your-own-environment.zh-CN.md)

An environment is one class with three parts: a question, tools, and a grader. This is a complete one, and the
one that the quick start trains on ([staff_env.py](../staff_env.py)). The agent has to follow a chain of managers through a
company, one lookup at a time:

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

Look at the untrained model first, then train, then look again:

```bash
python nanoagentrl.py --eval_only --env staff_env:Staff
python nanoagentrl.py --env staff_env:Staff --steps 60
python nanoagentrl.py --eval_only --load runs/staff/last.pt
```

`--env` is `module:Class`. A file `my_env.py` in the current directory is `--env my_env:MyClass`.

The untrained model answers exactly the questions without a manager: 126 of 500, and not one of the others. It looks up both
facts at once, before it knows whom the second question is about. After training it solves all 500, with names that never
occurred in training. Chains of three appear only after chains of two work
([output of the run](../results/train-staff.txt)):

| step | minutes | no manager | 1 manager | 2 managers | 3 managers |
|---|---|---|---|---|---|
| 0 | 0 | 35/35 | 0/34 | 0/32 | 0/27 |
| 10 | 1.8 | 35/35 | 34/34 | 24/32 | 1/27 |
| 20 | 3.6 | 35/35 | 34/34 | 32/32 | 19/27 |
| 30 | 5.2 | 35/35 | 34/34 | 32/32 | 27/27 |

A second run with the same seed learned the chains of three later, between step 40 and step 60
([output](../results/train-staff-again.txt)).

## Before you train

**Read the transcripts of the untrained model.** `--eval_only` writes all of them to `eval.txt`. They show
whether the model understands the tools, and that decides whether training can start. If it never solves a task,
all rewards are 0 and there is nothing to learn from. We had this case with our first SQL tool
([what-went-wrong.md](what-went-wrong.md)). What helps, in this order: tools that are easier to use, a clearer
prompt, easier tasks mixed into the hard ones.

**Try to cheat.** Is a constant answer often right? Does the position of an entry give the answer away? What if the
model lists all possible answers? Training finds such a hole if it is easier to reach than the solution.

**Make the test split different.** `split` is `"train"` or `"test"`. If both draw from the same pool, the
score tells you that the model learned the skill on this pool. The example above keeps the names of the test out of training,
[sql_env.py](../sql_env.py) keeps whole database schemas out.

**Keep tool output short.** Every token of it takes a slot in the cache and a step of the rollout. `max_len` limits the
whole episode.

## Rewards

`score` may return any number, and `solved` in the log counts rewards of 1 or more. Start with 1 for solved and 0 for
everything else. A bonus for something on the way, such as calling a tool, is easier to get than the solution, and the
model will collect it for its own sake.

An exception in `call` becomes the tool output, so the model can react to it. An exception in `score` or in
`__init__` stops the program, because it is a bug.
