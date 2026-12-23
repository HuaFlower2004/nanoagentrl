"""The loss: what is in it, what is not, and that the gradient points where it should."""

import copy
import math

import pytest
import torch
from test_rollout import logps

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


def test_gradient_equals_a_naive_implementation(tiny, episodes, no_clip):
    """One episode at a time and token by token, straight from the formula in the walkthrough."""
    model, _, params = tiny
    size = no_clip.group_size
    for i, e in enumerate(episodes):
        e.reward = float(i < size or i % 3 == 0)  # all attempts of the first group are solved
    fast = grads(model, params, copy.deepcopy(episodes), no_clip)

    loss, n_tokens = 0.0, sum(sum(e.mask) for e in episodes)
    for i, e in enumerate(episodes):
        group = episodes[i // size * size :][:size]
        advantage = e.reward - sum(x.reward for x in group) / size
        logp = torch.log_softmax(model(torch.tensor([e.ids])).logits[0], dim=-1)
        for t in range(e.prompt, len(e.ids)):
            if e.mask[t]:
                ratio = (logp[t - 1, e.ids[t]] - e.logp[t]).exp()
                loss = loss - min(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage) / n_tokens
    model.zero_grad()
    loss.backward()
    for a, p in zip(fast, params, strict=True):
        assert torch.allclose(a, p.grad, atol=1e-6, rtol=1e-3)
    assert max(g.abs().max() for g in fast) > 1e-4


def test_only_sampled_tokens_are_in_the_loss(tiny, episodes, no_clip):
    """Poison the recorded log-prob of every prompt and tool token: nothing may change."""
    model, _, params = tiny
    clean = grads(model, params, copy.deepcopy(episodes), no_clip)
    for e in episodes:
        e.logp = [lp if m else 1e9 for lp, m in zip(e.logp, e.mask)]
    for a, b in zip(clean, grads(model, params, episodes, no_clip), strict=True):
        assert torch.equal(a, b)


def test_tool_tokens_enter_the_loss_only_in_the_ablation(tiny, episodes, no_clip):
    model, _, params = tiny
    masked = grads(model, params, copy.deepcopy(episodes), no_clip)
    no_clip.train_on_tools = True
    unmasked = grads(model, params, episodes, no_clip)
    assert max((a - b).abs().max() for a, b in zip(masked, unmasked, strict=True)) > 1e-4


def test_padding_does_not_change_logprobs(tiny, episodes):
    """A short episode scores the same alone and next to the longest one."""
    model, _, _ = tiny
    short, *_, long = sorted(episodes, key=lambda e: len(e.ids))
    assert len(long.ids) > 2 * len(short.ids)
    alone, _ = logps(model, [short])
    padded, _ = logps(model, [short, long])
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
        return logps(model, [e])[0].mean().item()

    before = [score(e) for e in episodes]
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


def test_logprobs_and_entropy_equal_those_of_the_plain_model(tiny):
    model = tiny[0]
    ids = torch.randint(3, 60, (3, 20))
    row, col = torch.tensor([0, 0, 1, 2]), torch.tensor([1, 19, 7, 12])
    logp, entropy = nano.token_logps(model, ids, row, col, temperature=0.7)
    plain = torch.distributions.Categorical(logits=model(ids).logits[row, col - 1] / 0.7)
    assert torch.allclose(logp, plain.log_prob(ids[row, col]), atol=1e-5)
    assert torch.allclose(entropy, plain.entropy(), atol=1e-5)


def test_a_long_gradient_is_shortened(tiny, episodes, cfg):
    model, _, params = tiny
    cfg.max_grad_norm = 1e-3
    length = torch.cat([g.flatten() for g in grads(model, params, episodes, cfg)]).norm()
    assert length == pytest.approx(1e-3, rel=1e-3)


def test_first_ratio_is_one(tiny, episodes, cfg):
    """Before the first step the policy is the one that sampled, so new/old must be 1."""
    model, _, params = tiny
    stats = nano.update(model, torch.optim.SGD(params, lr=0.0), episodes, cfg)
    assert stats["ratio_err"] < 1e-5
    assert stats["clipped"] == 0


def test_kl_penalty_pulls_back_to_the_model_without_lora(tiny, episodes, no_clip):
    model, _, params = tiny
    no_clip.kl_coef = 1.0
    for e in episodes:
        e.reward = 1.0  # all advantages are 0, only the penalty is left
    opt = torch.optim.Adam(params, lr=1e-3)
    distance = [
        nano.update(model, opt, copy.deepcopy(episodes), no_clip)["kl_ref"] for _ in range(6)
    ]
    assert distance[0] > 1e-3
    assert distance[-1] < 0.7 * distance[0]

    with torch.no_grad():
        for b in params[1::2]:
            b.zero_()  # now LoRA does nothing: no distance, and no pull in any direction
    still = torch.optim.SGD(params, lr=0.0)
    assert nano.update(model, still, copy.deepcopy(episodes), no_clip)["kl_ref"] < 1e-6
    assert all(g.abs().max() < 1e-6 for g in grads(model, params, episodes, no_clip))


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
