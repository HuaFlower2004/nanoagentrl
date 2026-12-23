"""LoRA, the KV cache engine, and the chat format."""

from pathlib import Path

import pytest
import torch

import nanoagentrl as nano

IDS = torch.arange(3, 43).view(2, 20)


def test_fresh_lora_changes_nothing(cfg):
    model, _ = nano.load_model(cfg, "cpu")
    before = model(IDS).logits
    params = nano.add_lora(model, cfg)
    assert len(params) == 2 * 7 * model.config.num_hidden_layers
    assert torch.equal(model(IDS).logits, before)


def test_only_lora_is_trainable(tiny):
    model, _, params = tiny
    model(IDS).logits.sum().backward()
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert trainable == {id(p) for p in params}
    assert all(p.grad is not None for p in params)


def test_lora_off_is_the_untrained_model(tiny, cfg, monkeypatch):
    model, _, _ = tiny
    original, _ = nano.load_model(cfg, "cpu")
    monkeypatch.setattr(nano.LoRA, "enabled", False)
    assert torch.equal(model(IDS).logits, original(IDS).logits)
    monkeypatch.undo()
    assert not torch.allclose(model(IDS).logits, original(IDS).logits, atol=1e-2)


def test_merged_equals_unmerged(tiny):
    model, _, _ = tiny
    before = model(IDS).logits
    nano.merge_lora(model)
    assert not any(isinstance(m, nano.LoRA) for m in model.modules())
    assert (model(IDS).logits - before).abs().max() < 1e-4


@pytest.mark.parametrize("prefix", [1, 5, 63, 64])
def test_engine_equals_a_plain_forward_pass(tiny, prefix):
    """Around the window size of 64 too, where a new window starts."""
    model, _, _ = tiny
    ids = torch.randint(3, model.config.vocab_size, (3, 96))
    ids[:, :prefix] = ids[0, :prefix]
    engine = nano.Engine(model, 3, 96)
    with torch.no_grad():
        expected = model(ids).logits
        assert (engine.feed(ids[:1, :prefix], 0) - expected[:, prefix - 1]).abs().max() < 1e-4
        t = prefix
        for n in (1, 1, 2, 9, 1, 3):  # single tokens and chunks
            assert (engine.feed(ids[:, t : t + n], t) - expected[:, t + n - 1]).abs().max() < 1e-4
            t += n


def test_engine_keeps_the_right_rows(tiny):
    model, _, _ = tiny
    ids = torch.randint(3, model.config.vocab_size, (4, 12))
    ids[:, :4] = ids[0, :4]
    engine = nano.Engine(model, 4, 12)
    keep = torch.tensor([1, 3])
    with torch.no_grad():
        engine.feed(ids[:1, :4], 0)
        for t in range(4, 8):
            engine.feed(ids[:, t : t + 1], t)
        engine.keep(keep)
        for t in range(8, 12):
            logits = engine.feed(ids[keep, t : t + 1], t)
        assert (logits - model(ids[keep]).logits[:, -1]).abs().max() < 1e-4


# ---- chat format: the tiny tokenizer with the official Qwen3 template

ASK = {"role": "user", "content": "how many digits"}
CALL = {"role": "assistant", "content": '<tool_call>\n{"name": "f", "arguments": {}}\n</tool_call>'}
TOOL = [{"type": "function", "function": {"name": "f", "parameters": {}}}]


@pytest.fixture
def qwen_tok(cfg):
    _, tok = nano.load_model(cfg, "cpu")
    tok.chat_template = (Path(__file__).parent / "qwen3_chat_template.jinja").read_text(
        encoding="utf-8"
    )
    return tok


def render(tok, messages, **kw):
    return tok.apply_chat_template(
        messages, tools=TOOL, enable_thinking=False, tokenize=False, **kw
    )


def test_the_qwen3_template_rewrites_the_past(qwen_tok):
    """The reason for observation_tokens(): appending a tool result changes the text before it."""
    prompt = render(qwen_tok, [ASK], add_generation_prompt=True)
    sampled = prompt + CALL["content"] + "<|im_end|>\n"
    after = render(qwen_tok, [ASK, CALL, {"role": "tool", "content": "7"}])
    assert not after.startswith(sampled)
    assert after.startswith(sampled.replace("<think>\n\n</think>\n\n", ""))


@pytest.mark.parametrize(
    "observations", [["7"], ["no rows", "Error: x"], ["ASSISTANT_TEXT <|im_end|>"]]
)
def test_observation_tokens_write_what_the_template_writes(qwen_tok, observations, monkeypatch):
    seen = []
    monkeypatch.setattr(type(qwen_tok), "encode", lambda self, text, **kw: seen.append(text) or [])
    nano.observation_tokens(qwen_tok, observations, thinking=False)
    results = "".join(f"\n<tool_response>\n{o}\n</tool_response>" for o in observations)
    think = "<think>\n\n</think>\n\n"
    assert seen == [f"\n<|im_start|>user{results}<|im_end|>\n<|im_start|>assistant\n{think}"]
    full = render(
        qwen_tok,
        [ASK, CALL, *({"role": "tool", "content": o} for o in observations)],
        add_generation_prompt=True,
    )
    assert full.endswith(CALL["content"] + "<|im_end|>" + seen[0])


def test_the_first_step_of_lora_is_small():
    """An update of B changes the output in proportion to A. We once drew A with a standard
    deviation of 1/sqrt(rank), which is 20 times more, and one step ruined the policy."""
    torch.manual_seed(0)
    layer = nano.LoRA(torch.nn.Linear(1024, 1024, bias=False), rank=8, alpha=16.0)
    x = torch.randn(64, 1024)
    before = layer(x)
    before.square().sum().backward()
    torch.optim.AdamW([layer.A, layer.B], lr=1e-4).step()
    change = (layer(x) - before).abs().mean() / before.abs().mean()
    assert 1e-4 < change < 5e-3
