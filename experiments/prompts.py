"""
How much does the wording of the system prompt change what the untrained model can do?

    python experiments/prompts.py            needs a GPU, about two minutes

All three prompts say the same thing. The first one is in use.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
import nanoagentrl as nano
from sql_env import SQL

PROMPTS = [
    SQL.system,
    "Answer the question about a SQLite database. Use the schema tool to see its tables, then the "
    "sql tool to compute the answer. Text and dates may be stored in another form than in the "
    "question. Reply with the answer only: one number or one name.",
    "You answer questions about a SQLite database with two tools. Call schema first: it shows the "
    "tables and their columns. Then call sql with a query that computes the answer. If the query "
    "fails, fix it and call sql again. At the end, reply with the answer only: one number or one "
    "name.",
]


def main() -> None:
    cfg = nano.Config(max_len=704, eval_n=200)
    model, tok, _ = nano.setup(cfg)
    for i, prompt in enumerate(PROMPTS):
        print(f"\nprompt {i + 1}: {prompt[:60]}...")
        _, episodes = nano.evaluate(model, tok, type("SQL", (SQL,), {"system": prompt}), cfg)
        silent = sum(e.turns == 1 for e in episodes)
        print(f"  answered without any tool call: {silent}/{len(episodes)}")


if __name__ == "__main__":
    main()
