"""The docs point at lines of the code. After a change, `python tests/test_docs.py` moves them.

A link like [`rollout`](../nanoagentrl.py#L1) must lead to the line that defines `rollout`. If the
label is not a function or a class, it must be a piece of code that occurs in the line. A row like
`| [1-9](nanoagentrl.py#L1-L9) | Rollout |` must cover the section with this heading.
"""

import re
import sys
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
