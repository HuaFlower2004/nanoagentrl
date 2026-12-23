"""The loss: what is in it, what is not, and that the gradient points where it should."""

import copy
import math

import pytest
import torch

import nanoagentrl as nano


def grads(model, params, episodes, cfg):
    """Gradients of one update without taking the step."""
    seen = {}

    class Spy(torch.optim.SGD):
        def step(self):
            seen["g"] = [p.grad.clone() for p in params]

    nano.update(model, Spy(params, lr=0.0), episodes, cfg)
    return seen.get("g")


@pytest.fixture
def no_clip(cfg):
    cfg.max_grad_norm = math.inf
    return cfg


def test_only_sampled_tokens_are_in_the_loss(tiny, episodes, no_clip):
    """Poison the recorded log-prob of every prompt and tool token: nothing may change."""
    model, _, params = tiny
    clean = grads(model, params, copy.deepcopy(episodes), no_clip)
    for e in episodes:
        e.logp = [lp if m else math.nan for lp, m in zip(e.logp, e.mask, strict=True)]
    for a, b in zip(clean, grads(model, params, episodes, no_clip), strict=True):
        assert torch.equal(a, b)


def test_tool_tokens_enter_the_loss_only_in_the_ablation(tiny, episodes, no_clip):
    model, _, params = tiny
    masked = grads(model, params, copy.deepcopy(episodes), no_clip)
    no_clip.train_on_tools = True
    unmasked = grads(model, params, episodes, no_clip)
    assert max((a - b).abs().max() for a, b in zip(masked, unmasked, strict=True)) > 1e-4


def test_padding_does_not_change_logprobs(tiny, episodes, cfg):
    """A short episode scores the same alone and next to the longest one."""
    model, _, _ = tiny
    short, *_, long = sorted(episodes, key=lambda e: len(e.ids))
    assert len(long.ids) > 2 * len(short.ids)
    alone, _ = nano.token_logps(model, [short], [short.mask], cfg)
    padded, _ = nano.token_logps(model, [short, long], [short.mask, long.mask], cfg)
    assert (alone - padded[: len(alone)]).abs().max() < 2e-5


@pytest.mark.parametrize("micro_tokens", [1, 700, 2000])
def test_accumulated_micro_batches_equal_one_big_batch(tiny, episodes, no_clip, micro_tokens):
    model, _, params = tiny
    no_clip.micro_tokens = 10**9
    whole = grads(model, params, copy.deepcopy(episodes), no_clip)
    no_clip.micro_tokens = micro_tokens
    parts = grads(model, params, episodes, no_clip)
    for a, b in zip(whole, parts, strict=True):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-4)


def test_micro_batches_keep_every_episode_and_the_size_limit(episodes):
    batches = nano.microbatches(episodes, 800)
    assert sorted(id(e) for b in batches for e in b) == sorted(id(e) for e in episodes)
    assert len(batches) > 1
    assert all(len(b) == 1 or len(b) * max(len(e.ids) for e in b) <= 800 for b in batches)


def test_groups_that_agree_teach_nothing(tiny, episodes, cfg):
    model, _, params = tiny
    before = [p.clone() for p in params]
    for n, e in enumerate(episodes):
        e.reward = float(n // cfg.group_size % 2)  # solved by all, solved by none, ...
    stats = nano.update(model, torch.optim.AdamW(params, lr=1.0, weight_decay=0.0), episodes, cfg)
    assert stats["dead_groups"] == 1.0
    assert all(torch.equal(a, b) for a, b in zip(before, params, strict=True))


def test_update_raises_good_episodes_and_lowers_bad_ones(tiny, episodes, cfg):
    model, _, params = tiny
    for n, e in enumerate(episodes):
        e.reward = float(n % cfg.group_size == 0)

    def score(e):
        return nano.token_logps(model, [e], [e.mask], cfg)[0].mean().item()

    before = [score(e) for e in episodes]
    cfg.lr = 1e-3
    nano.update(model, torch.optim.AdamW(params, lr=1e-3, weight_decay=0.0), episodes, cfg)
    change = [score(e) - b for e, b in zip(episodes, before, strict=True)]
    good, bad = change[:: cfg.group_size], [c for n, c in enumerate(change) if n % cfg.group_size]
    assert sum(good) / len(good) > 0 > sum(bad) / len(bad)


def test_clipping_stops_the_gradient_of_tokens_that_moved_too_far(tiny, episodes, no_clip):
    """Pretend all tokens were much less likely at rollout time: good ones have gained enough."""
    model, _, params = tiny
    for n, e in enumerate(episodes):
        e.reward = float(n % 4 == 0)
        e.logp = [lp - 1.0 for lp in e.logp]
    good = [e for e in episodes if e.reward]
    no_clip.baseline, no_clip.group_size = "none", 1
    assert max(g.abs().max() for g in grads(model, params, good, no_clip)) == 0
    no_clip.clip = 10.0
    assert max(g.abs().max() for g in grads(model, params, good, no_clip)) > 0


def test_first_ratio_is_one(tiny, episodes, cfg):
    """Before the first step the policy is the one that sampled, so new/old must be 1."""
    model, _, params = tiny
    stats = nano.update(model, torch.optim.SGD(params, lr=0.0), episodes, cfg)
    assert stats["ratio_err"] < 1e-5
    assert stats["clipped"] == 0


def test_kl_penalty_measures_the_distance_to_the_model_without_lora(tiny, episodes, cfg):
    model, _, params = tiny
    cfg.kl_coef = 1.0
    far = nano.update(model, torch.optim.SGD(params, lr=0.0), copy.deepcopy(episodes), cfg)["kl_ref"]
    with torch.no_grad():
        for p in params[1::2]:
            p.zero_()  # B = 0: LoRA does nothing
    near = nano.update(model, torch.optim.SGD(params, lr=0.0), episodes, cfg)["kl_ref"]
    assert far > 1e-3
    assert near == pytest.approx(0, abs=1e-6)


def test_advantages(cfg):
    rewards = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    grouped = nano.advantages(rewards, cfg)
    assert grouped.tolist() == [[0.75, -0.25, -0.25, -0.25], [0.0] * 4]
    cfg.std_norm = True
    normalized = nano.advantages(rewards, cfg)
    assert normalized[0].tolist() == pytest.approx([3**0.5] + [-(3**-0.5)] * 3, abs=1e-4)
    assert normalized[1].tolist() == [0.0] * 4
    cfg.baseline = "batch"
    assert nano.advantages(rewards, cfg)[1].tolist() == [0.375] * 4
    cfg.baseline = "none"
    assert torch.equal(nano.advantages(rewards, cfg), rewards)
