"""
Put transcripts before and after training side by side.

    python experiments/transcripts.py runs/untrained/eval.txt runs/sql-seed0/eval.txt

Takes the first held-out task of every kind of question, so nobody has picked the good ones, and
the example of the README. Writes results/transcripts.md.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from sql_env import QUESTIONS, SQL

README_EXAMPLE = 308
HEAD = f"""# Transcripts before and after training

The first held-out task of every kind of question, played by the untrained model and by the model
after 200 steps (seed 0), both greedy. The last one, task {README_EXAMPLE}, is the example of the
README. We picked it because its first query fails. Lines with `>` are written by the model, the
indented ones come from the tools."""


def episodes(path: str) -> list[str]:
    text = Path(path).read_text(encoding="utf-8")
    return re.split(r"^===== .*\n", text, flags=re.M)[1:]


def turns(episode: str) -> list[tuple[str, str]]:
    """(speaker, text) without the special tokens."""
    found = []
    for role, body in re.findall(r"<\|im_start\|>(\w+)\n(.*?)(?=<\|im_start\|>|\Z)", episode, re.S):
        body = re.sub(r"<think>\s*</think>|<\|im_end\|>", "", body).strip()
        if "<tool_response>" in body:
            role, body = "tool", re.sub(r"</?tool_response>\n?", "", body).strip()
        found.append((role, body))
    return found


def show(episode: str) -> str:
    """The question is the headline, the schema is folded into one line per table."""
    lines = []
    for role, body in turns(episode)[1:]:
        for text in re.split(r"(<tool_call>.*?</tool_call>)", body, flags=re.S):
            call = re.fullmatch(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)
            if call:
                try:
                    args = json.loads(call[1])
                    text = " ".join([args["name"], *map(str, args["arguments"].values())])
                except (ValueError, KeyError, TypeError, AttributeError):
                    text = call[1]
            if text.strip():
                first = {"tool": "    ", "assistant": "> "}[role]
                lines += [first + text.strip().replace("\n", "\n    ")]
    return "\n".join(lines)


def main() -> None:
    before, after = map(episodes, sys.argv[1:3])
    out = [HEAD]
    tags = [SQL(i, "test").tag for i in range(len(before))]
    for i in [*map(tags.index, QUESTIONS), README_EXAMPLE]:
        env = SQL(i, "test")
        out += ["", f"## {env.question}", "", f"Task {i}, right answer: {env.gold}"]
        for name, played in (("Before", before), ("After", after)):
            answer = turns(played[i])[-1][1]
            verdict = "solved" if env.score(answer) == 1 else "not solved"
            out += ["", f"**{name}: {verdict}**", "", "```", show(played[i]), "```"]
    path = Path(__file__).parents[1] / "results" / "transcripts.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path.name}")


if __name__ == "__main__":
    main()
