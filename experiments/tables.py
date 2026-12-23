"""
Print the tables of the README, in both languages, from the scores in results/.

    python experiments/tables.py

tests/test_docs.py checks that the READMEs contain exactly these tables.
"""
# ruff: noqa: RUF001 (Chinese punctuation)

import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from nanoagentrl import wilson

RESULTS = Path(__file__).parents[1] / "results"
SCORES = {  # file: label in English, in Chinese
    "untrained": ("untrained", "未训练"),
    "text1": ("untrained, 1 solved example in the prompt", "未训练，提示词里给 1 道例题"),
    "text2": ("untrained, 2 solved examples", "未训练，2 道例题"),
    "text4": ("untrained, 4 solved examples", "未训练，4 道例题"),
    "thinking": ("untrained, thinking switched on", "未训练，打开思考"),
    "sql-seed0": ("**trained**, seed 0", "**训练后**，种子 0"),
    "sql-seed1": ("**trained**, seed 1", "**训练后**，种子 1"),
    "sql-seed2": ("**trained**, seed 2", "**训练后**，种子 2"),
}
ABLATIONS = {
    "ab-reference": (
        "reference: 8 questions x 8 attempts, rank 8",
        "参照：8 道题 × 8 次尝试，rank 8",
    ),
    "ab-tools": ("tool output counted in the loss", "工具输出也算进 loss"),
    "ab-batch": ("baseline is the mean of the whole batch", "baseline 用整批的平均"),
    "ab-none": ("no baseline", "不用 baseline"),
    "ab-16x4": ("16 questions x 4 attempts", "16 道题 × 4 次尝试"),
    "ab-4x16": ("4 questions x 16 attempts", "4 道题 × 16 次尝试"),
    "ab-rank2": ("LoRA rank 2", "LoRA rank 2"),
    "ab-rank32": ("LoRA rank 32", "LoRA rank 32"),
}


def score(path: Path) -> tuple[int, int, dict[str, tuple[int, int]]]:
    """Solved, total and both per kind of question, from the last evaluation printed in a file."""
    text = path.read_text(encoding="utf-8")
    k, n = re.findall(r"held-out tasks solved: (\d+)/(\d+)", text)[-1]
    kinds = re.findall(r"([a-z]+) (\d+)/(\d+)", text.rsplit("held-out tasks solved", 1)[1])
    return int(k), int(n), {t: (int(a), int(b)) for t, a, b in kinds}


def headline(results: Path = RESULTS) -> list[str]:
    """The runs with different seeds that are averaged in the figures."""
    return sorted(f.stem for f in results.glob("sql-seed*.csv"))


def ablation(name: str, results: Path = RESULTS) -> dict[int, float]:
    """Success rate by seed."""
    scores = {int(f.stem[-1]): score(f) for f in results.glob(f"{name}-seed*.txt")}
    return {seed: k / n for seed, (k, n, _) in sorted(scores.items())}


def log(path: Path) -> list[dict]:
    """The rows of a run in order. If a resumed run repeats a step, the last row counts."""
    rows = {int(r["step"]): r for r in csv.DictReader(path.open(encoding="utf-8"))}
    return [rows[s] for s in sorted(rows)]


def by_step(path: Path) -> dict[int, dict[str, float]]:
    """Success rate for every kind of question at every evaluation of a training run."""
    text, found = path.read_text(encoding="utf-8"), {}
    for kinds, step in re.findall(r"held-out tasks solved: .*\n(.*)\nstep +(\d+)", text):
        parts = re.findall(r"([a-z]+) (\d+)/(\d+)", kinds)
        found[int(step)] = {kind: int(k) / int(n) for kind, k, n in parts}
    return found


def before_and_after(zh: bool = False, results: Path = RESULTS) -> str:
    head = ("tasks | solved | 95% interval", "题数 | 做对 | 95% 区间")[zh]
    rows = [f"| Qwen3-0.6B | {head} |", "|---|---|---|---|"]
    for name, label in SCORES.items():
        if not (results / f"{name}.txt").exists():
            continue
        k, n, _ = score(results / f"{name}.txt")
        low, high = wilson(k, n)
        between = (f"{low:.1%} to {high:.1%}", f"{low:.1%} 到 {high:.1%}")[zh]
        rows.append(f"| {label[zh]} | {n} | {k / n:.1%} | {between} |")
    return "\n".join(rows)


def ablations(zh: bool = False, results: Path = RESULTS) -> str:
    head = ("one change | seed 0 | seed 1 | seed 2", "只改一处 | 种子 0 | 种子 1 | 种子 2")[zh]
    rows = [f"| {head} |", "|---|---|---|---|"]
    for name, label in ABLATIONS.items():
        found = ablation(name, results)
        if not found:
            continue
        each = [f"{found[seed]:.1%}" if seed in found else "" for seed in range(3)]
        rows.append(f"| {label[zh]} | {' | '.join(each)} |")
    return "\n".join(rows)


def diagnostics(results: Path = RESULTS) -> str:
    """What the walkthrough says about dead groups, ratios, time and memory."""
    rows = [
        "| run | minutes | groups that agree, first 20 steps | last 20 steps | mean ratio error | "
        "rollout and update per step | peak memory |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in headline(results):
        steps = log(results / f"{name}.csv")
        train = [r for r in steps if r["reward"]]
        mean = lambda key, part: sum(float(r[key]) for r in part) / len(part)
        live = [r for r in train if float(r["dead_groups"]) < 1]
        rows.append(
            f"| {name} | {float(steps[-1]['minutes']):.1f} | "
            f"{mean('dead_groups', train[:20]):.0%} | {mean('dead_groups', train[-20:]):.0%} | "
            f"{mean('ratio_err', live):.4f} | "
            f"{mean('rollout_s', train):.1f} s + {mean('update_s', train):.1f} s | "
            f"{max(float(r['peak_gb']) for r in steps):.1f} GB |"
        )
    return "\n".join(rows)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for table in (before_and_after(), ablations(), before_and_after(True), ablations(True)):
        print(table + "\n")
    print(diagnostics())
