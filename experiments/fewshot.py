"""
The few-shot baseline: the untrained model sees solved examples before its question.

    python nanoagentrl.py --eval_only --env experiments.fewshot:Shots2 --max_len 1700 \\
        --rollout_batch 24 --eval_n 500 --out runs/fewshot2

The examples come from the training families. Each one shows the behaviour that solves the task:
read the schema, look at a few stored rows, query with the names and the format just seen, answer.
"""

from functools import cache

from sql_env import SQL


@cache
def solved_example(tag: str) -> list[dict]:
    """The conversation of an ideal agent on the first training task with this kind of question."""
    env = next(e for e in map(SQL, range(10**6)) if e.tag == tag)
    table = env.event_table if tag == "month" else env.table
    messages = [{"role": "user", "content": env.question}]
    for name, args in [
        ("schema", {}),
        ("sql", {"query": f"SELECT * FROM {table} LIMIT 2"}),
        ("sql", {"query": env.query}),
    ]:
        call = {"type": "function", "function": {"name": name, "arguments": args}}
        messages += [
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "content": env.call(name, args)},
        ]
    return [*messages, {"role": "assistant", "content": str(env.gold)}]


class Shots1(SQL):
    examples = ("count",)  # stored in upper, lower or title case

    def messages(self) -> list[dict]:
        system, question = super().messages()
        return [system, *(m for tag in self.examples for m in solved_example(tag)), question]


class Shots2(Shots1):
    examples = ("count", "month")  # and a date format


class Shots4(Shots1):
    examples = ("count", "month", "busiest", "missing")  # and a join, and NULL
