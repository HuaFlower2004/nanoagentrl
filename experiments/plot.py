"""
Draw the figures of the README from the logs in results/.

    pip install matplotlib
    python experiments/plot.py [results] [docs/assets]
"""

import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parents[1]))
from nanoagentrl import wilson

BLUE, PALE, INK, GRAY, GRID = "#257de0", "#9dc8f7", "#191919", "#666666", "#e7e7e7"
SEEDS = ("sql-seed0", "sql-seed1", "sql-seed2")
BASELINES = {  # file in results/: label at the line
    "untrained": "untrained",
    "fewshot2": "untrained, 2 solved examples in the prompt",
    "thinking": "untrained, thinking mode",
}
ABLATIONS = {
    "ab-reference": "reference: 8 questions x 8 attempts",
    "ab-tools": "tool output counted in the loss",
    "ab-batch": "one baseline for the whole batch",
    "ab-none": "no baseline",
    "ab-16x4": "16 questions x 4 attempts",
    "ab-4x16": "4 questions x 16 attempts",
    "ab-rank2": "LoRA rank 2 instead of 8",
    "ab-rank32": "LoRA rank 32",
}
QUESTIONS = {
    "rows": "How many books are there?",
    "maximum": "What is the highest number of pages of any book?",
    "count": "How many books have the genre poetry?",
    "average": "What is the average number of pages of all poetry books?",
    "largest": "Which book has the highest number of pages?",
    "missing": "How many books have no shelf on record?",
    "total": "What is the total late fee of all loans of the book Silent River?",
    "month": "How many loans took place in March 2024?",
    "never": "How many books have no loans at all?",
    "busiest": "Which book has the most loans?",
}


def curve(path: Path) -> list[tuple[float, float]]:
    """(minutes before the evaluation, success rate). If a resumed run repeats a step, the last row
    counts."""
    rows = {int(r["step"]): r for r in csv.DictReader(path.open(encoding="utf-8"))}
    done = [0.0, *(float(rows[s]["minutes"]) for s in sorted(rows))]
    return [
        (done[i], float(rows[s]["eval"])) for i, s in enumerate(sorted(rows)) if rows[s]["eval"]
    ]


def final(path: Path) -> tuple[int, int, dict[str, tuple[int, int]]]:
    """Solved, total and counts per question type, from the last evaluation printed in a file."""
    text = path.read_text(encoding="utf-8")
    k, n = re.findall(r"held-out tasks solved: (\d+)/(\d+)", text)[-1]
    types = re.findall(r"([a-z]+) (\d+)/(\d+)", text.rsplit("held-out tasks solved", 1)[1])
    return int(k), int(n), {t: (int(a), int(b)) for t, a, b in types}


def figure(width: float, height: float, title: str, subtitle: str):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK})
    fig, ax = plt.subplots(figsize=(width, height), dpi=200)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=GRAY)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter("{x:g}")
    fig.text(0.02, 0.965, title, fontsize=14, fontweight="bold", va="top")
    fig.text(0.02, 0.965 - 0.32 / height, subtitle, color=GRAY, va="top")
    return fig, ax


def learning_curve(results: Path, out: Path) -> None:
    curves = [curve(results / f"{s}.csv") for s in SEEDS if (results / f"{s}.csv").exists()]
    fig, ax = figure(
        9.5,
        4.9,
        "Qwen3-0.6B learns to query databases it has never seen",
        "Held-out tasks solved, against minutes of training on a laptop RTX 4060 with 8 GB",
    )
    for points in curves:
        ax.plot(*zip(*points), color=PALE, lw=1.5, zorder=2)
    n = min(map(len, curves))
    mean = [tuple(sum(c[i][k] for c in curves) / len(curves) for k in (0, 1)) for i in range(n)]
    ax.plot(*zip(*mean), color=BLUE, lw=2.5, zorder=3)
    x, y = mean[-1]
    ax.plot(x, y, "o", color=BLUE, ms=9, mec="white", mew=2, zorder=4)
    ax.annotate(f"{y:.0%}", (x, y), (10, 0), textcoords="offset points", va="center", fontsize=14)
    for name, label in BASELINES.items():
        if (results / f"{name}.txt").exists():
            k, total, _ = final(results / f"{name}.txt")
            ax.axhline(k / total, color=GRAY, lw=1.2, ls=(0, (4, 3)), zorder=1)
            ax.annotate(
                f"{label}  {k / total:.0%}",
                (x, k / total),
                (0, 4),
                textcoords="offset points",
                ha="right",
                color=GRAY,
                fontsize=9,
            )
    ax.set(xlim=(0, x * 1.08), ylim=(0, 1), xlabel="minutes")
    ax.xaxis.label.set_color(GRAY)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="y", color=GRID, lw=0.8)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.82, bottom=0.11)
    fig.savefig(out / "learning-curve.png")


def ablations(results: Path, out: Path) -> None:
    rows = []
    for name, label in ABLATIONS.items():
        files = sorted(results.glob(f"{name}*.txt"))
        if files:
            k, n = (sum(x) for x in zip(*(final(f)[:2] for f in files)))
            rows.append((label, k / n, *wilson(k, n), len(files)))
    head, *rest = rows
    rows = [head, *sorted(rest, key=lambda r: -r[1])]
    fig, ax = figure(
        9.5,
        1.3 + 0.42 * len(rows),
        "One change at a time, same number of episodes",
        "Held-out tasks solved after training, with 95% intervals",
    )
    for y, (_, p, low, high, seeds) in enumerate(rows):
        color = BLUE if y == 0 else GRAY
        ax.plot([low, high], [y, y], color=color, lw=2, solid_capstyle="round")
        ax.plot(p, y, "o", color=color, ms=8, mec="white", mew=1.5, zorder=3)
        ax.annotate(
            f"{p:.0%}" + (f"  ({seeds} seeds)" if seeds > 1 else ""),
            (high, y),
            (8, 0),
            textcoords="offset points",
            va="center",
        )
    ax.axvline(head[1], color=BLUE, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlim(0, 1)
    ax.grid(axis="x", color=GRID, lw=0.8)
    top = 1 - 0.8 / fig.get_figheight()
    fig.subplots_adjust(left=0.31, right=0.97, top=top, bottom=0.35 / fig.get_figheight())
    fig.savefig(out / "ablations.png")


def by_question(results: Path, out: Path) -> None:
    before = final(results / "untrained.txt")[2]
    after: dict[str, tuple[int, int]] = {}
    for f in (results / f"{s}.txt" for s in SEEDS):
        for tag, (k, n) in final(f)[2].items() if f.exists() else ():
            a, b = after.get(tag, (0, 0))
            after[tag] = a + k, b + n
    rate = lambda x: x[0] / x[1]
    tags = sorted(after, key=lambda t: -rate(after[t]))
    fig, ax = figure(
        9.5,
        1.3 + 0.38 * len(tags),
        "Which questions it learned to answer",
        "Held-out tasks solved before (gray) and after training (blue)",
    )
    for y, tag in enumerate(tags):
        x0, x1 = rate(before[tag]), rate(after[tag])
        ax.plot([x0, x1], [y, y], color=PALE, lw=2, zorder=1)
        ax.plot(x0, y, "o", color=GRAY, ms=8, mec="white", mew=1.5, zorder=2)
        ax.plot(x1, y, "o", color=BLUE, ms=9, mec="white", mew=1.5, zorder=3)
        for x, side in ((x0, -1), (x1, 1)) if x1 > x0 + 0.02 else ((x1, 1),):
            ax.annotate(
                f"{x:.0%}",
                (x, y),
                (9 * side, 0),
                textcoords="offset points",
                va="center",
                ha="left" if side > 0 else "right",
                color=GRAY if side < 0 else INK,
                fontsize=9,
            )
    ax.set_yticks(range(len(tags)), [QUESTIONS[t] for t in tags])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlim(-0.08, 1.08)
    ax.grid(axis="x", color=GRID, lw=0.8)
    top = 1 - 0.8 / fig.get_figheight()
    fig.subplots_adjust(left=0.44, right=0.97, top=top, bottom=0.35 / fig.get_figheight())
    fig.savefig(out / "by-question.png")


if __name__ == "__main__":
    root = Path(__file__).parents[1]
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "results"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "docs" / "assets"
    out.mkdir(parents=True, exist_ok=True)
    learning_curve(results, out)
    ablations(results, out)
    by_question(results, out)
    print(f"wrote learning-curve.png, ablations.png and by-question.png to {out}")
