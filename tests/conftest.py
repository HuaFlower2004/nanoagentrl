"""Everything here runs on CPU in float32 with a random two-layer model. No network, no GPU."""

import copy
import random

import pytest
import torch

import nanoagentrl as nano


class Chatty(nano.Env):
    """Any text is a move. Question and tool output lengths differ from row to row, so that rows
    finish prompts, call tools, resume and stop at different times."""

    def __init__(self, seed, split="train"):
        self.rng = random.Random(f"{split}/{seed}")
        self.question = self.words(1, 12)
        self.left = self.rng.randint(1, 3)

    def words(self, low, high):
        return " ".join(
            self.rng.choice(("digits", "again", "7 5", "user"))
            for _ in range(self.rng.randint(low, high))
        )

    def step(self, text):
        if self.left == 0:
            return [], self.rng.choice((0.0, 1.0))
        self.left -= 1
        return [self.words(1, 15) for _ in range(self.rng.randint(1, 2))], 0.0


@pytest.fixture
def cfg():
    return nano.Config(model="tiny", groups=4, group_size=4, max_len=220, max_turn_tokens=60)


@pytest.fixture(scope="session")
def played():
    """A random model whose LoRA layers already differ from the identity, as in the middle of a run,
    and 16 episodes it played. Built once; every test gets its own copy."""
    cfg = nano.Config(model="tiny", max_len=220, max_turn_tokens=60)
    model, tok = nano.load_model(cfg, "cpu")
    torch.manual_seed(0)
    params = nano.add_lora(model, cfg)
    with torch.no_grad():
        for p in params:
            p.add_(0.02 * torch.randn_like(p))
    torch.manual_seed(1)
    return model, tok, params, nano.rollout(model, tok, [Chatty(s) for s in range(16)], cfg)


@pytest.fixture
def tiny(played):
    model, tok, params, _ = played
    model, params = copy.deepcopy((model, params))  # together, so the copies stay the same tensors
    return model, tok, params


@pytest.fixture
def episodes(played):
    return copy.deepcopy(played[3])
