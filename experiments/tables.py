"""
Print the tables of the README from the scores in results/.

    python experiments/tables.py

tests/test_docs.py checks that the README contains exactly these tables.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from nanoagentrl import wilson

RESULTS = Path(__file__).parents[1] / "results"
SEEDS = ("sql-seed0", "sql-seed1", "sql-seed2")
BASELINES = {
    "untrained": "untrained",
    "text1": "untrained, 1 solved example in the prompt",
    "text2": "untrained, 2 solved examples",
    "text4": "untrained, 4 solved examples",
    "thinking": "untrained, thinking switched on",
}
ABLATIONS = {
    "ab-reference": "reference: 8 questions x 8 attempts, rank 8",
    "ab-tools": "tool output counted in the loss",
    "ab-batch": "baseline is the mean of the whole batch",
    "ab-none": "no baseline",
    "ab-16x4": "16 questions x 4 attempts",
    "ab-4x16": "4 questions x 16 attempts",
    "ab-rank2": "LoRA rank 2",
    "ab-rank32": "LoRA rank 32",
}


def score(path: Path) -> tuple[int, int, dict[str, tuple[int, int]]]:
    """Solved, total and both per kind of question, from the last evaluation printed in a file."""
    text = path.read_text(encoding="utf-8")
    k, n = re.findall(r"held-out tasks solved: (\d+)/(\d+)", text)[-1]
    kinds = re.findall(r"([a-z]+) (\d+)/(\d+)", text.rsplit("held-out tasks solved", 1)[1])
    return int(k), int(n), {t: (int(a), int(b)) for t, a, b in kinds}


def ablation(name: str, results: Path = RESULTS) -> list[float]:
    """Success rate of every seed."""
    scores = [score(f)[:2] for f in sorted(results.glob(f"{name}-seed*.txt"))]
    return [k / n for k, n in scores]


def before_and_after(results: Path = RESULTS) -> str:
    rows = ["| Qwen3-0.6B | tasks | solved | 95% interval |", "|---|---|---|---|"]
    names = BASELINES | {s: f"**trained**, 200 steps, seed {s[-1]}" for s in SEEDS}
    for name, label in names.items():
        k, n, _ = score(results / f"{name}.txt")
        low, high = wilson(k, n)
        rows.append(f"| {label} | {n} | {k / n:.1%} | {low:.1%} to {high:.1%} |")
    return "\n".join(rows)


def ablations(results: Path = RESULTS) -> str:
    rows = ["| 60 steps, one change | solved | each seed |", "|---|---|---|"]
    for name, label in ABLATIONS.items():
        found = ablation(name, results)
        each = ", ".join(f"{p:.1%}" for p in found)
        rows.append(f"| {label} | {sum(found) / len(found):.1%} | {each} |")
    return "\n".join(rows)


if __name__ == "__main__":
    print(before_and_after() + "\n\n" + ablations())
