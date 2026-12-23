"""
Draw the figures of the README from the logs in results/.

    pip install matplotlib
    python experiments/plot.py [results] [docs/assets]
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from tables import ABLATIONS, SEEDS, ablation, score

BLUE, PALE, INK, GRAY, GRID = "#257de0", "#9dc8f7", "#191919", "#666666", "#e7e7e7"
LINES = {
    "untrained": "untrained",
    "text1": "untrained, with a solved example in the prompt",
}
QUESTIONS = {
    "rows": "How many books are there?",
    "maximum": "What is the highest number of pages of any book?",
    "count": "How many books have the genre poetry?",
    "average": "What is the average number of pages of ...?",
    "largest": "Which book has the highest number of pages?",
    "missing": "How many books have no shelf on record?",
    "total": "What is the total late fee of all loans of ...?",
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


def figure(width: float, height: float, title: str, subtitle: str, left: float):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK})
    fig, ax = plt.subplots(figsize=(width, height), dpi=200)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=GRAY)
    ax.set_axisbelow(True)
    fig.text(0.02, 1 - 0.17 / height, title, fontsize=14, fontweight="bold", va="top")
    fig.text(0.02, 1 - 0.47 / height, subtitle, color=GRAY, va="top")
    fig.subplots_adjust(left=left, right=0.97, top=1 - 0.88 / height, bottom=0.4 / height)
    return fig, ax


percent = lambda x, _=None: f"{x:.0%}"


def note(ax, text: str, xy: tuple[float, float], offset: tuple[float, float], **style) -> None:
    ax.annotate(text, xy, offset, textcoords="offset points", **{"va": "center", **style})


def learning_curve(results: Path, out: Path) -> None:
    curves = [curve(results / f"{s}.csv") for s in SEEDS]
    fig, ax = figure(
        9.5,
        4.9,
        "Qwen3-0.6B learns to query databases it has never seen",
        "Held-out tasks solved, against minutes of training on a laptop RTX 4060 with 8 GB. "
        "Three seeds and their mean",
        left=0.065,
    )
    for points in curves:
        ax.plot(*zip(*points), color=PALE, lw=1.5, zorder=2)
    mean = [tuple(sum(p[k] for p in at) / len(at) for k in (0, 1)) for at in zip(*curves)]
    ax.plot(*zip(*mean), color=BLUE, lw=2.5, zorder=3)
    x, y = mean[-1]
    ax.plot(x, y, "o", color=BLUE, ms=9, mec="white", mew=2, zorder=4)
    note(ax, percent(y), (x, y), (10, 0), fontsize=14)
    for name, label in LINES.items():
        k, n, _ = score(results / f"{name}.txt")
        ax.axhline(k / n, color=GRAY, lw=1.2, ls=(0, (4, 3)), zorder=1)
        note(ax, f"{label}: {k / n:.0%}", (x, k / n), (0, 8), ha="right", color=GRAY, fontsize=9)
    ax.set(xlim=(0, x * 1.08), ylim=(0, 1))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g} min" if v else "0")
    ax.yaxis.set_major_formatter(percent)
    ax.grid(axis="y", color=GRID, lw=0.8)
    fig.savefig(out / "learning-curve.png")


def ablation_chart(results: Path, out: Path) -> None:
    rows = [(label, ablation(name, results)) for name, label in ABLATIONS.items()]
    mean = lambda found: sum(found) / len(found)
    rows = [rows[0], *sorted(rows[1:], key=lambda r: -mean(r[1]))]
    fig, ax = figure(
        9.5,
        1.4 + 0.42 * len(rows),
        "One change at a time, 60 training steps",
        "Held-out tasks solved (500 tasks). Small dots are single seeds, the band is the range of "
        "the reference",
        left=0.37,
    )
    ax.axvspan(min(rows[0][1]), max(rows[0][1]), color="#e9f2fd", lw=0, zorder=0)
    for y, (_, found) in enumerate(rows):
        color = BLUE if y == 0 else GRAY
        ax.plot(found, [y] * len(found), "o", color=color, ms=5, alpha=0.45, lw=0)
        ax.plot(mean(found), y, "o", color=color, ms=9, mec="white", mew=1.5, zorder=3)
        note(ax, percent(mean(found)), (max(found), y), (12, 0))
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(percent)
    ax.set_xlim(0, 1)
    ax.grid(axis="x", color=GRID, lw=0.8)
    fig.savefig(out / "ablations.png")


def by_question(results: Path, out: Path) -> None:
    before = score(results / "untrained.txt")[2]
    seeds = [score(results / f"{s}.txt")[2] for s in SEEDS]
    after = {t: tuple(sum(s[t][i] for s in seeds) for i in (0, 1)) for t in QUESTIONS}
    rate = lambda x: x[0] / x[1]
    tags = sorted(QUESTIONS, key=lambda t: -rate(after[t]))
    fig, ax = figure(
        9.5,
        1.4 + 0.38 * len(tags),
        "Which questions it learned to answer",
        "Held-out tasks solved before training (gray) and after it (blue, mean of three seeds)",
        left=0.4,
    )
    for y, tag in enumerate(tags):
        x0, x1 = rate(before[tag]), rate(after[tag])
        ax.plot([x0, x1], [y, y], color=PALE, lw=2, zorder=1)
        ax.plot(x0, y, "o", color=GRAY, ms=8, mec="white", mew=1.5, zorder=2)
        ax.plot(x1, y, "o", color=BLUE, ms=9, mec="white", mew=1.5, zorder=3)
        if abs(x1 - x0) > 0.02:
            side = -1 if x1 > x0 else 1
            note(ax, percent(x0), (x0, y), (9 * side, 0), ha=("right", "", "left")[side + 1],
                 color=GRAY, fontsize=9)  # fmt: skip
        note(ax, percent(x1), (max(x0, x1), y), (10, 0), fontsize=9)
    ax.set_yticks(range(len(tags)), [QUESTIONS[t] for t in tags])
    ax.tick_params(axis="y", labelcolor=INK, pad=18)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(percent)
    ax.set_xlim(-0.02, 1.06)
    ax.grid(axis="x", color=GRID, lw=0.8)
    fig.savefig(out / "by-question.png")


if __name__ == "__main__":
    root = Path(__file__).parents[1]
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "results"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "docs" / "assets"
    out.mkdir(parents=True, exist_ok=True)
    learning_curve(results, out)
    ablation_chart(results, out)
    by_question(results, out)
    print(f"wrote learning-curve.png, ablations.png and by-question.png to {out}")
