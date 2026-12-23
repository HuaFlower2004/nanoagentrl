"""Checks on the real model in bf16. Not part of the default run:

pytest -m gpu -s        needs a CUDA GPU with about 3 GB free and the Qwen3-0.6B weights
pytest -m network -s    needs the Qwen3-0.6B tokenizer
"""

import pytest
import torch
from test_rollout import logps

import nanoagentrl as nano

SQL = nano.load_env("sql_env:SQL")
CFG = nano.Config(max_len=704, rollout_batch=16)


@pytest.fixture(scope="module")
def qwen():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    model, tok, params = nano.setup(CFG)
    with torch.no_grad():  # LoRA layers away from the identity, as in the middle of a run
        torch.manual_seed(0)
        for b in params[1::2]:
            b.normal_(std=1e-3)
    return model, tok


@pytest.mark.gpu
def test_recorded_steps_equal_direct_steps(qwen):
    """A CUDA graph replays the same kernels, so the logits must be identical, not just close."""
    model, _ = qwen
    ids = torch.randint(1000, 5000, (4, 140), device="cuda")
    ids[:, :100] = ids[0, :100]
    recorded, direct = nano.Engine(model, 4, 192), nano.Engine(model, 4, 192)
    with torch.no_grad():
        recorded.feed(ids[:1, :100], 0)
        direct.feed(ids[:1, :100], 0)
        for t in range(100, 140):  # crosses from the window of 128 slots to the one of 192
            window = 128 if t < 128 else 192
            b = direct.forward(ids[:, t : t + 1], direct.slots[t : t + 1], window)
            assert torch.equal(recorded.feed(ids[:, t : t + 1], t), b)
    assert sorted(recorded.graphs) == [128, 192]


@pytest.mark.gpu
def test_bf16_rollout_and_training_logprobs_agree(qwen):
    """The stated tolerance: 0.02 nats on average, at most 3% of the tokens further off than 0.1."""
    model, tok = qwen
    torch.manual_seed(0)
    episodes = nano.rollout(model, tok, [SQL(s) for s in range(16)], CFG)
    gaps = []
    with torch.no_grad():
        for batch in nano.microbatches(episodes, 4096):
            now, then = logps(model, batch)
            gaps.append((now - then).abs())
    gap = torch.cat(gaps)
    print(
        f"\n{len(gap)} sampled tokens, |difference|: mean {gap.mean():.4f}, "
        f"median {gap.median():.4f}, max {gap.max():.2f}, {(gap > 0.1).float().mean():.1%} over 0.1"
    )
    assert gap.mean() < 0.02
    assert (gap > 0.1).float().mean() < 0.03


@pytest.mark.network
def test_tool_output_is_tokenized_as_in_a_full_conversation():
    """Encoding only the new part gives the tokens the whole conversation would have there."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CFG.model)
    env = SQL(0)
    prompt = nano.prompt_tokens(tok, env, thinking=False)
    turn = tok.encode(
        '<tool_call>\n{"name": "sql", "arguments": {"query": "SELECT 1"}}\n</tool_call>'
    )
    new = nano.observation_tokens(tok, ["name | sql\nbooks | CREATE TABLE ..."], thinking=False)
    pieces = prompt + turn + [tok.eos_token_id] + new
    assert tok.encode(tok.decode(pieces), add_special_tokens=False) == pieces
