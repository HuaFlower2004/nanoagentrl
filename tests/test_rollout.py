"""The rollout: token bookkeeping, log-probs, and independence of the rows in a batch."""

import math

import pytest
import torch
from conftest import Chatty

import nanoagentrl as nano


def logps(model, episodes, temperature=1.0):
    """What the update computes for the sampled tokens of these episodes."""
    width = max(len(e.ids) for e in episodes)
    pad = lambda xs: torch.tensor([x + [0] * (width - len(x)) for x in xs], device=model.device)
    row, col = pad([e.mask for e in episodes]).nonzero(as_tuple=True)
    logp, _ = nano.token_logps(model, pad([e.ids for e in episodes]), row, col, temperature)
    then = torch.tensor([episodes[r].logp[c] for r, c in zip(row.tolist(), col.tolist())])
    return logp.cpu(), then


def turns_of(e):
    """Split an episode into runs of equal mask: [(mask, tokens), ...]."""
    runs = []
    for i, m in zip(e.ids, e.mask, strict=True):
        if not runs or runs[-1][0] != m or (m and runs[-1][1][-1] == EOS):
            runs.append((m, []))
        runs[-1][1].append(i)
    return runs


EOS = 2  # <|im_end|> in the tiny tokenizer


def test_the_scenario_is_hard_enough(episodes, tiny):
    """If rows did not differ in timing, the tests below would prove little."""
    assert tiny[1].eos_token_id == EOS
    assert len({len(e.ids) for e in episodes}) > 8
    assert len({e.turns for e in episodes}) >= 3
    first_tool_output = {e.ids.index(EOS, 40) for e in episodes if EOS in e.ids[40:]}
    assert len(first_tool_output) > 5


def test_rollout_logprobs_equal_training_logprobs(episodes, tiny):
    """Same weights, two code paths: one token at a time with a cache, whole sequences without."""
    model, _, _ = tiny
    logp, recorded = logps(model, episodes)
    assert len(recorded) > 500
    assert (logp - recorded).abs().max() < 2e-5


def test_only_sampled_tokens_have_a_logprob(episodes):
    for e in episodes:
        assert len(e.ids) == len(e.mask) == len(e.logp)
        assert [math.isnan(lp) for lp in e.logp] == [m == 0 for m in e.mask]


@pytest.mark.parametrize("temperature", [0.7, 1.3])
def test_logprobs_belong_to_the_distribution_we_sampled_from(tiny, cfg, temperature):
    model, tok, _ = tiny
    cfg.temperature = temperature
    episodes = nano.rollout(model, tok, [Chatty(s) for s in range(4)], cfg)
    logp, recorded = logps(model, episodes, temperature)
    assert (logp - recorded).abs().max() < 2e-5


def test_a_batch_plays_each_episode_as_if_it_were_alone(episodes, tiny, cfg, monkeypatch):
    """Replay episodes in a batch of one with the same sampled tokens: same ids, same log-probs."""
    model, tok, _ = tiny
    live = []

    class Watched(nano.Episode):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            live.append(self)

    monkeypatch.setattr(nano, "Episode", Watched)
    for seed, batched in enumerate(episodes[:8]):
        start = len(nano.prompt_tokens(tok, Chatty(seed), False))
        replay = lambda logp, greedy, ids=batched.ids: torch.tensor([ids[len(live[-1].ids) :][0]])
        monkeypatch.setattr(nano, "sample", replay)
        (alone,) = nano.rollout(model, tok, [Chatty(seed)], cfg)
        assert alone.ids == batched.ids
        assert alone.mask == batched.mask
        assert (alone.reward, alone.turns, alone.done) == (
            batched.reward,
            batched.turns,
            batched.done,
        )
        a, b = torch.tensor(alone.logp[start:]), torch.tensor(batched.logp[start:])
        assert (a - b).nan_to_num().abs().max() < 2e-5


def test_every_token_is_accounted_for(episodes, tiny, cfg):
    """An episode is prompt, sampled turn, tool output, sampled turn, ... and nothing else."""
    _, tok, _ = tiny
    for seed, e in enumerate(episodes):
        env = Chatty(seed)
        prompt = nano.prompt_tokens(tok, env, False)
        assert e.ids[: len(prompt)] == prompt
        assert not any(e.mask[: len(prompt)])
        expected = prompt[:]
        for m, tokens in turns_of(e):
            if m:
                expected += tokens
                if tokens[-1] == EOS:
                    observations, _ = env.step(tok.decode(tokens[:-1]))
                    if observations:
                        expected += nano.observation_tokens(tok, observations, False)
        assert expected[: len(e.ids)] == e.ids
        assert len(e.ids) == len(expected) or len(e.ids) == cfg.max_len


def test_decoding_and_encoding_a_turn_changes_its_tokens(episodes, tiny):
    """Why the token stream is never rebuilt from text. If this fails the other tests got weaker."""
    _, tok, _ = tiny
    turns = [tokens for e in episodes for m, tokens in turns_of(e) if m]
    changed = [t for t in turns if tok.encode(tok.decode(t), add_special_tokens=False) != t]
    assert len(changed) >= 3
    for t in changed:
        assert tok.decode(tok.encode(tok.decode(t), add_special_tokens=False)) == tok.decode(t)


def test_overlong_turn_ends_the_episode_without_reward(tiny, cfg):
    model, tok, _ = tiny
    cfg.max_turn_tokens = 3
    episodes = nano.rollout(model, tok, [Chatty(s) for s in range(8)], cfg)
    cut = [e for e in episodes if e.ids[-1] != EOS]
    assert cut
    assert all(e.done and e.reward == 0 and sum(e.mask[-3:]) == 3 for e in cut)


def test_max_turns_and_max_len_are_respected(tiny, cfg):
    model, tok, _ = tiny
    cfg.max_turns, cfg.max_len = 2, 120
    episodes = nano.rollout(model, tok, [Chatty(s) for s in range(16)], cfg)
    assert max(e.turns for e in episodes) == 2
    assert max(len(e.ids) for e in episodes) == 120


def test_tool_output_that_does_not_fit_ends_the_episode(tiny, cfg):
    class Endless(Chatty):
        def step(self, text):
            return ["again " * 500], 0.0

    model, tok, _ = tiny
    cfg.max_len = 120
    episodes = nano.rollout(model, tok, [Endless(s) for s in range(8)], cfg)
    cut = [e for e in episodes if e.turns]
    assert cut  # some rows did finish a turn and called the tool
    assert all(len(e.ids) == len(e.mask) == len(e.logp) == 120 for e in cut)
    assert all(e.done and e.reward == 0 and e.mask[-1] == 0 for e in cut)


def test_prompt_longer_than_max_len_is_reported(tiny, cfg):
    model, tok, _ = tiny
    cfg.max_len = 10
    with pytest.raises(ValueError, match="max_len"):
        nano.rollout(model, tok, [Chatty(0)], cfg)


def test_greedy_is_deterministic_and_play_splits_batches(tiny, cfg):
    model, tok, _ = tiny
    cfg.rollout_batch = 3
    envs = lambda: [Chatty(s) for s in range(7)]
    split = nano.play(model, tok, envs(), cfg, greedy=True)
    cfg.rollout_batch = 64
    whole = nano.play(model, tok, envs(), cfg, greedy=True)
    assert [e.ids for e in split] == [e.ids for e in whole]
