"""
Put transcripts before and after training side by side, and look for answers without a source.

    python experiments/transcripts.py runs/untrained/eval.txt runs/sql-seed0/eval.txt

Takes the first held-out task of every kind of question, so nobody has picked the good ones.
Writes results/transcripts.md. Then counts the solved tasks in which the right answer was not in the
result of the last query: a policy that found a way around the task would show up there.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from sql_env import QUESTIONS, SQL

HEAD = """# Transcripts before and after training

The first held-out task of every kind of question, played by the untrained model and by the model
after 200 steps (seed 0), both greedy. Lines with `>` are written by the model, the indented ones
come from the tools."""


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


def without_source(played: list[str]) -> tuple[int, list[int]]:
    """Number of solved tasks, and those whose answer the last tool output does not contain."""
    solved, suspicious = 0, []
    for i, episode in enumerate(played):
        env, said = SQL(i, "test"), turns(episode)
        if env.score(said[-1][1]) == 1:
            solved += 1
            seen = [text for role, text in said if role == "tool"]
            if not seen or env.score(seen[-1].splitlines()[-1]) != 1:
                suspicious.append(i)
    return solved, suspicious


def main() -> None:
    before, after = map(episodes, sys.argv[1:3])
    out = [HEAD]
    for tag in QUESTIONS:
        i, env = next((i, e) for i in range(10**6) for e in [SQL(i, "test")] if e.tag == tag)
        out += ["", f"## {env.question}", "", f"Task {i}, right answer: {env.gold}"]
        for name, played in (("Before", before), ("After", after)):
            answer = turns(played[i])[-1][1]
            verdict = "solved" if env.score(answer) == 1 else "not solved"
            out += ["", f"**{name}: {verdict}**", "", "```", show(played[i]), "```"]
    path = Path(__file__).parents[1] / "results" / "transcripts.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path.name}")
    for name, played in (("before", before), ("after", after)):
        solved, suspicious = without_source(played)
        print(f"{name}: {solved} solved, {len(suspicious)} of them without a source: {suspicious}")


if __name__ == "__main__":
    main()
