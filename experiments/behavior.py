"""
Count what an agent does in the transcripts of an evaluation: queries, errors, date formats.

    python experiments/behavior.py runs/untrained/eval.txt runs/sql-seed0/eval.txt

"without a source" are solved tasks whose answer was not in the last tool output. A policy that had
found a way around the task would show up there.
"""

import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from transcripts import episodes, turns

from sql_env import DATE_FORMATS, SQL


def count(path: str) -> Counter:
    """How many episodes have a property, and as (property, "solved") how many of them succeed."""
    counts = Counter()
    for i, (solved, episode) in enumerate(episodes(path)):
        env, said = SQL(i, "test"), turns(episode)
        outputs = [text for role, text in said if role == "tool"]
        queries = re.findall(r'<tool_call>\s*\{"name": "sql".*?</tool_call>', episode, re.S)
        source = "\n".join(outputs).rpartition("\n")[2]  # the last row of the last output
        found = {
            "all": True,
            "one query": len(queries) == 1,
            "the same query twice": len(set(queries)) < len(queries),
            "an error on the way": any(text.startswith("Error") for text in outputs),
            "without a source": solved and env.score(source) != 1,
        }
        if env.tag == "month":
            found[env.date_format] = True
        counts["written"] += sum(len(text) for role, text in said if role == "assistant")
        for name, true in found.items():
            counts[name] += true
            counts[name, "solved"] += true and solved
    return counts


if __name__ == "__main__":
    labels = {n: n for n in ("one query", "the same query twice", "an error on the way")}
    for name, (stored, _) in DATE_FORMATS.items():
        labels[name] = "dates like " + stored.format(y=2024, m=3, d=17)
    for path in sys.argv[1:]:
        c = count(path)
        print(f"{Path(path).parent.name}: {c['all', 'solved']} of {c['all']} solved")
        for name, label in labels.items():
            print(f"  {label:22} {c[name]:4} episodes, {c[name, 'solved']} solved")
        print(f"  {'without a source':22} {c['without a source']:4} episodes")
        print(f"  {'length':22} {c['written'] // c['all']:4} characters per episode\n")
