"""The docs point at lines of the code. After a change, `python tests/test_docs.py` moves them.

A link like [`rollout`](../nanoagentrl.py#L1) must lead to the line that defines `rollout`. If the
label is not a function or a class, it must be a piece of code that occurs in the line. A row like
`| [1-9](nanoagentrl.py#L1-L9) | Rollout |` must cover the section with this heading.
"""

import re
import sys
from dataclasses import fields
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
PAGES = sorted([*ROOT.glob("*.md"), *ROOT.glob("docs/*.md"), *ROOT.glob("results/*.md")])
CODE_LINK = re.compile(r"\[`([^`\n]+)`\]\(([\w./-]+\.py)#L(\d+)\)")
MAP_ROW = re.compile(r"\[(\d+)-(\d+)\]\(([\w./-]+\.py)#L\d+-L\d+\) \| ([^|]+?) \|")
LOCAL_LINK = re.compile(
    r"\]\((?!https?://|#|mailto:)([^)#\s]+)|(?:src|href)=\"(?!https?://|#)([^\"#]+)"
)


def find(label: str, path: Path, near: int) -> int | None:
    """The line that defines the label, or else the closest line that contains it."""
    lines = path.read_text(encoding="utf-8").splitlines()
    name = re.escape(label.removeprefix("def ").removeprefix("class "))
    hits = [i for i, x in enumerate(lines, 1) if re.match(rf"\s*(def|class) {name}\b", x)]
    hits = hits or [i for i, x in enumerate(lines, 1) if label in x]
    return min(hits, key=lambda i: abs(i - near)) if hits else None


def section(name: str, path: Path) -> tuple[int, int] | None:
    """First and last line of the part of a file under the heading `# ---- name`."""
    lines = path.read_text(encoding="utf-8").splitlines()
    heads = [i for i, x in enumerate(lines, 1) if x.startswith("# ---- ")]
    start = next((i for i in heads if lines[i - 1][7:].startswith(name)), None)
    if start is None:
        return None
    end = next((i for i in heads if i > start), len(lines) + 1) - 1
    while not lines[end - 1].strip():
        end -= 1
    return start, end


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_links_into_the_code_hit_the_right_line(page):
    text = page.read_text(encoding="utf-8")
    for label, target, line in CODE_LINK.findall(text):
        assert find(label, page.parent / target, int(line)) == int(line), (label, target, line)
    for start, end, target, name in MAP_ROW.findall(text):
        assert section(name, page.parent / target) == (int(start), int(end)), name


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_local_links_lead_to_files(page):
    for found in LOCAL_LINK.findall(page.read_text(encoding="utf-8")):
        target = found[0] or found[1]
        assert (page.parent / target).exists(), target


@pytest.mark.parametrize("page", ["your-own-environment.md", "your-own-environment.zh-CN.md"])
def test_the_example_in_the_docs_is_the_file_that_ran(page):
    text = (ROOT / "docs" / page).read_text(encoding="utf-8")
    code = (ROOT / "staff_env.py").read_text(encoding="utf-8")
    assert re.search(r"```python\n(.*?)```", text, re.S)[1] == code


@pytest.mark.parametrize("page", ["README.md", "README.zh-CN.md"])
def test_the_transcript_in_the_readme_is_real(page):
    squash = lambda text: re.sub(r"\s+", " ", text).strip()
    real = squash((ROOT / "results" / "transcripts.md").read_text(encoding="utf-8"))
    block = re.search(r"```\n(.*?)```", (ROOT / page).read_text(encoding="utf-8"), re.S)[1]
    said = [part for part in re.split(r"^\S.*\n", block, flags=re.M) if ">" in part]
    assert len(said) == 2
    assert all(squash(part) in real for part in said)


@pytest.mark.parametrize(("page", "zh"), [("README.md", False), ("README.zh-CN.md", True)])
def test_the_scores_in_the_readme_come_from_the_results(page, zh):
    from experiments import tables

    text = (ROOT / page).read_text(encoding="utf-8")
    assert tables.before_and_after(zh) in text
    assert tables.ablations(zh) in text
    scores = [tables.score(ROOT / "results" / f"{run}.txt")[:2] for run in tables.headline()]
    mean = sum(solved / n for solved, n in scores) / len(scores)
    assert f"{mean:.1%}" in text.split("```")[0]  # the sentence at the top


def runs() -> list[tuple[str, str, str]]:
    """Every run in run_all.sh: train or evaluate, its name, its options."""
    text = (ROOT / "experiments" / "run_all.sh").read_text(encoding="utf-8")
    return re.findall(r"^(train|evaluate) ([\w-]+) (.+)$", text.replace("\\\n", " "), re.M)


def test_run_all_can_be_run():
    from nanoagentrl import Config

    for _, name, options in runs():
        assert re.search(r"--(env|load|resume)\b", options), f"{name} relies on the default --env"
        assert set(re.findall(r"--(\w+)", options)) <= {f.name for f in fields(Config)}, name


def test_every_result_has_a_command():
    text = (ROOT / "experiments" / "run_all.sh").read_text(encoding="utf-8")
    scripts = re.search(r"for script in ([\w ]+);", text)[1].split()
    scripts += re.findall(r"experiments/(\w+)\.py", text)
    known = {(kind, name) for kind, name, _ in runs()}
    for file in (ROOT / "results").glob("*.*"):
        trained = file.suffix == ".csv" or file.name.startswith("train-")
        run = ("train" if trained else "evaluate", file.stem.removeprefix("train-"))
        written = file.name in text or file.stem in [*scripts, "README"]
        assert run in known or written, file.name


def fix() -> int:
    missing = 0
    for page in PAGES:

        def move(m: re.Match, page=page) -> str:
            nonlocal missing
            line = find(m[1], page.parent / m[2], int(m[3]))
            if line is None:
                missing += 1
                print(f"{page.name}: no line of {m[2]} contains {m[1]}")
            return f"[`{m[1]}`]({m[2]}#L{line or m[3]})"

        def cover(m: re.Match, page=page) -> str:
            nonlocal missing
            lines = section(m[4], page.parent / m[3])
            if lines is None:
                missing += 1
                print(f"{page.name}: {m[3]} has no section {m[4]}")
                return m[0]
            return f"[{lines[0]}-{lines[1]}]({m[3]}#L{lines[0]}-L{lines[1]}) | {m[4]} |"

        text = page.read_text(encoding="utf-8")
        text = MAP_ROW.sub(cover, CODE_LINK.sub(move, text))
        page.write_text(text, encoding="utf-8", newline="\n")
    return missing


if __name__ == "__main__":
    sys.exit(fix())
