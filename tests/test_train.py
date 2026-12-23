"""The whole program: it learns, it resumes, and it fails with a readable message."""

import csv
from dataclasses import replace

import pytest
import torch
from transformers import AutoModelForCausalLM

import nanoagentrl as nano
import tiny


def rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def smoke(out, **changes):
    return replace(nano.SMOKE, out=str(out), **changes)


def test_smoke_run_learns(tmp_path):
    """From a random model to a solved toy task, through every part of the training loop."""
    nano.train(smoke(tmp_path))
    log = rows(tmp_path / "log.csv")
    assert float(log[0]["reward"]) < 0.1
    assert float(log[-2]["reward"]) > 0.9
    assert float(log[-1]["eval"]) > 0.9
    assert float(log[0]["turns"]) < 1 < 1.9 < float(log[-2]["turns"])
    assert "held-out, step 0" in (tmp_path / "samples.txt").read_text(encoding="utf-8")


def test_resuming_gives_the_same_state_as_never_stopping(tmp_path):
    common = {"groups": 2, "group_size": 4, "eval_n": 4, "eval_every": 100, "save_every": 1}
    nano.train(smoke(tmp_path / "whole", steps=6, **common))
    nano.train(smoke(tmp_path / "parts", steps=3, **common))
    nano.train(smoke(tmp_path / "parts", steps=6, resume=True, **common))
    whole, parts = (torch.load(tmp_path / d / "last.pt") for d in ("whole", "parts"))
    assert whole["step"] == parts["step"] == 6
    for a, b in zip(whole["lora"], parts["lora"], strict=True):
        assert torch.equal(a, b)
    for a, b in zip(whole["opt"]["state"].values(), parts["opt"]["state"].values(), strict=True):
        assert all(torch.equal(a[k], b[k]) for k in a)
    a, b = rows(tmp_path / "whole" / "log.csv"), rows(tmp_path / "parts" / "log.csv")
    b = [r for r in b if r["reward"]]  # the first part ends with an evaluation row
    assert [r["reward"] for r in a if r["reward"]] == [r["reward"] for r in b]


def test_every_group_gets_a_new_question_and_evaluation_gets_test_tasks(tmp_path, monkeypatch):
    built = []

    class Spy(tiny.Digits):
        def __init__(self, seed, split="train"):
            built.append((split, seed))
            super().__init__(seed, split)

    monkeypatch.setattr(tiny, "Digits", Spy)
    size = {"steps": 3, "groups": 4, "group_size": 5, "eval_n": 8, "eval_every": 3}
    for seed in (0, 1):
        nano.train(smoke(tmp_path / str(seed), seed=seed, **size))
    trained = [seed for split, seed in built if split == "train"]
    groups = [trained[i : i + 5] for i in range(0, len(trained), 5)]
    assert len(groups) == 2 * 3 * 4
    assert all(len(set(g)) == 1 for g in groups)
    assert len({g[0] for g in groups}) == len(groups)
    tested = [seed for split, seed in built if split == "test"]
    assert tested == 4 * list(range(8))  # two evaluations in each run, always the same tasks


def run(monkeypatch, *argv):
    monkeypatch.setattr("sys.argv", ["nanoagentrl", *map(str, argv)])
    nano.main()


def test_a_checkpoint_can_be_evaluated_and_exported(tmp_path, monkeypatch, capsys):
    nano.train(smoke(tmp_path, steps=12))
    trained = float(rows(tmp_path / "log.csv")[-1]["eval"])
    assert trained > 0.5
    capsys.readouterr()
    flags = ("--load", tmp_path / "last.pt", "--out", tmp_path / "eval")
    run(monkeypatch, *flags, "--eval_only", "--export", tmp_path / "merged")
    assert f"{round(trained * 64)}/64 = {trained:.1%}" in capsys.readouterr().out
    run(monkeypatch, *flags, "--eval_only", "--eval_n", "8")  # replaces the file of the last time
    transcripts = (tmp_path / "eval" / "eval.txt").read_text(encoding="utf-8")
    assert transcripts.count("=====") == 8

    # The exported directory is a plain checkpoint: load it without LoRA, compare with the original.
    merged = AutoModelForCausalLM.from_pretrained(tmp_path / "merged", dtype=torch.float32)
    model, _ = nano.load_model(nano.SMOKE, "cpu")
    ids = torch.arange(3, 43)[None]
    untrained = model(ids).logits
    nano.restore(tmp_path / "last.pt", nano.add_lora(model, nano.SMOKE))
    assert (merged(ids).logits - model(ids).logits).abs().max() < 1e-3
    assert (merged(ids).logits - untrained).abs().max() > 0.1


def test_a_finished_run_is_not_overwritten(tmp_path, monkeypatch):
    (tmp_path / "log.csv").write_text("step\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="already holds a run"):
        run(monkeypatch, "--model", "tiny", "--env", "tiny:Digits", "--out", tmp_path)
    assert (tmp_path / "log.csv").read_text(encoding="utf-8") == "step\n"


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--env", "Nope"], "Nope"),
        (["--env", "no_such_module:X"], "no_such_module"),
        (["--resume"], "last.pt"),
        (["--load", "missing.pt"], "missing.pt"),
        (["--max_len", "5"], "max_len"),
        (["--group_size", "0"], "group_size"),
        (["--eval_n", "0"], "eval_n"),
        (["--warmup", "0"], "warmup"),
        (["--lora_on", "typo"], "lora_on"),
        (["--baseline", "median"], "baseline"),
    ],
)
def test_mistakes_give_one_clear_sentence(tmp_path, monkeypatch, argv, message):
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, "--smoke", "--out", tmp_path / "数据 dir", *argv)
    assert message in str(error.value)
    assert "\n" not in str(error.value).strip()


@pytest.mark.parametrize(
    "error",
    [
        torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 86.00 MiB."),
        RuntimeError("CUDA error: out of memory\nSearch for `cudaErrorMemoryAllocation' in ..."),
    ],
)
def test_out_of_memory_says_how_to_go_on(monkeypatch, error):
    def full(cfg):
        raise error

    monkeypatch.setattr(nano, "train", full)
    with pytest.raises(SystemExit, match=r"out of GPU memory.*--rollout_batch.*--resume"):
        run(monkeypatch, "--smoke")


def test_wilson_interval():
    low, high = nano.wilson(50, 100)
    assert (round(low, 4), round(high, 4)) == (0.4038, 0.5962)
    assert nano.wilson(0, 100)[0] == pytest.approx(0, abs=1e-12)
    assert 0.03 < nano.wilson(0, 100)[1] < 0.04
    assert nano.wilson(100, 100)[1] == pytest.approx(1)


def test_a_file_that_is_no_checkpoint_is_reported(tmp_path, monkeypatch):
    bad = tmp_path / "bad.pt"
    for content in (b"", b"hello", b"PK"):
        bad.write_bytes(content)
        with pytest.raises(SystemExit, match=r"bad\.pt is not a checkpoint"):
            run(monkeypatch, "--eval_only", "--load", bad)


def test_a_checkpoint_with_other_lora_settings_is_reported(tmp_path, monkeypatch):
    nano.train(smoke(tmp_path, steps=1, eval_n=2))
    with pytest.raises(SystemExit, match="--rank"):
        run(monkeypatch, "--eval_only", "--load", tmp_path / "last.pt", "--rank", "3")


def test_a_bug_in_an_environment_keeps_its_traceback(tmp_path, monkeypatch):
    """Only mistakes on the command line are shortened. Hiding where a grader fails helps nobody."""
    from tiny import Digits

    monkeypatch.setattr(Digits, "step", lambda self, text: ([], float("not a number")))
    with pytest.raises(ValueError, match="not a number"):
        run(monkeypatch, "--smoke", "--out", tmp_path)
