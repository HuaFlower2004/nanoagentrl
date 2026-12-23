"""
The few-shot baseline: the untrained model sees solved examples before its question.

    python nanoagentrl.py --eval_only --env experiments.fewshot:Text2 --max_len 1300 \\
        --rollout_batch 32 --eval_n 500 --out runs/text2

The examples come from the training families. Each one shows the behaviour that solves the task:
read the schema, look at a few stored rows, query with the names and the format just seen, answer.
`Shots1`, `Shots2` and `Shots4` put them into the conversation as earlier questions. `Text1`,
`Text2` and `Text4` write the same examples into the system prompt.
"""

import json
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


def as_text(message: dict) -> str:
    if "tool_calls" in message:
        return f"<tool_call>\n{json.dumps(message['tool_calls'][0]['function'])}\n</tool_call>"
    if message["role"] == "tool":
        return f"<tool_response>\n{message['content']}\n</tool_response>"
    return ("\nQuestion: " if message["role"] == "user" else "Answer: ") + message["content"]


class Shots1(SQL):
    examples = ("count",)  # stored in upper, lower or title case

    def messages(self) -> list[dict]:
        system, question = super().messages()
        return [system, *(m for tag in self.examples for m in solved_example(tag)), question]


class Shots2(Shots1):
    examples = ("count", "month")  # and a date format


class Shots4(Shots1):
    examples = ("count", "month", "busiest", "missing")  # and a join, and NULL


class Text1(Shots1):
    def messages(self) -> list[dict]:
        system, *examples, question = super().messages()
        solved = "\n".join(map(as_text, examples))
        content = f"{system['content']}\n\nSolved examples with other databases:\n{solved}"
        return [{"role": "system", "content": content}, question]


class Text2(Text1):
    examples = Shots2.examples


class Text4(Text1):
    examples = Shots4.examples
