"""
nanoagentrl: train a small LLM to use tools with reinforcement learning, in one file.

    python nanoagentrl.py --smoke                                 CPU, tiny random model, under a minute
    python nanoagentrl.py                                         Qwen3-0.6B learns to use a calculator
    python nanoagentrl.py --env sql_env:SQL --out runs/sql        Qwen3-0.6B learns to explore a database
    python nanoagentrl.py --eval_only --load runs/sql/last.pt     success rate on held-out tasks

One training step:

    rollout     play `groups` questions, `group_size` times each, running tools when the model asks
    reward      grade the final message of every episode
    advantage   reward minus the mean reward of the same question
    update      raise the log-prob of tokens sampled in better-than-average episodes, lower the rest

The file reads top to bottom in that order.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import random
import re
import sys
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields, replace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------------------


@dataclass
class Config:
    env: str = "Calculator"  # a class in this file, or "module:Class"
    model: str = "Qwen/Qwen3-0.6B"  # "tiny" = random weights, no download
    out: str = "runs/calc"  # log.csv, samples.md and last.pt go here
    seed: int = 0
    # rollout
    groups: int = 16  # questions per step
    group_size: int = 4  # episodes per question; they share one baseline
    max_len: int = 640  # tokens per episode, prompt and tool output included
    max_turn_tokens: int = 160  # a longer turn ends the episode with reward 0
    max_turns: int = 8
    batch: int = 64  # episodes generated at once; the KV cache holds batch * max_len tokens
    temperature: float = 1.0
    thinking: bool = False  # let Qwen3 write a <think> block before each turn
    # LoRA
    rank: int = 8
    alpha: float = 16.0
    lora_on: str = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    # loss
    baseline: str = "group"  # group | batch | none
    std_norm: bool = False  # divide advantages by the group's std, as the original GRPO does
    epochs: int = 1  # optimizer steps per batch of episodes
    clip: float = 0.2  # PPO clip range of the probability ratio; it only matters when epochs > 1
    kl_coef: float = 0.0  # pull towards the untrained model, which is this model with LoRA off
    train_on_tools: bool = False  # ablation: do not mask tool output out of the loss
    # optimizer
    steps: int = 100
    lr: float = 3e-4
    warmup: int = 5
    max_grad_norm: float = 1.0
    micro_tokens: int = 4096  # padded tokens per forward/backward; lower it if you run out of memory
    # evaluation and bookkeeping
    eval_every: int = 20
    eval_n: int = 128
    save_every: int = 20
    load: str = ""  # start from (or evaluate) this checkpoint
    resume: bool = False  # continue the run in `out`
    eval_only: bool = False
    smoke: bool = False


# ---------------------------------------------------------------------------------------------------
# Environment: what you write to train on your own task
# ---------------------------------------------------------------------------------------------------


class Env:
    """One episode of one task. Subclasses set `question` and implement `call` and `score`."""

    system = ""
    tools: list[dict] = []  # JSON schemas; the chat template shows them to the model
    question = ""

    def __init__(self, seed: int, split: str = "train") -> None:
        """Build the task from the seed. The same (seed, split) must always give the same task."""

    def call(self, name: str, args: dict) -> str:
        """Run one tool call and return the text the model gets to read."""
        raise NotImplementedError

    def score(self, answer: str) -> float:
        """Grade the final message: 1.0 is solved, 0.0 is not."""
        raise NotImplementedError

    def messages(self) -> list[dict]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.question},
        ]

    def step(self, text: str) -> tuple[list[str], float]:
        """Take one finished model turn. Returns tool outputs to go on, or ([], reward) at the end."""
        calls = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S)
        if not calls:
            return [], self.score(text)
        return [self._run(c) for c in calls], 0.0

    def _run(self, call: str) -> str:
        # Every mistake comes back as text: reading an error and trying again is part of the skill.
        try:
            msg = json.loads(call)
            name, args = msg["name"], msg["arguments"]
        except (ValueError, KeyError, TypeError):
            return 'Error: a tool call must be JSON like {"name": ..., "arguments": {...}}'
        if name not in [t["function"]["name"] for t in self.tools] or not isinstance(args, dict):
            return f"Error: there is no tool {name!r}, or its arguments are not an object"
        try:
            return self.call(name, args)
        except Exception as e:
            return f"Error: {type(e).__name__}: {e}"[:200]


class Calculator(Env):
    """Nested arithmetic with a calculator that does one operation per call."""

    system = (
        "You compute the value of an arithmetic expression with a calculator that does one "
        "operation on two numbers per call. Call it once for every operation, in the right order, "
        "and use the results it returns in later calls. Then reply with the final number."
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "calc",
                "description": "Compute a op b.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "number"},
                        "op": {"type": "string", "enum": ["+", "-", "*"]},
                        "b": {"type": "number"},
                    },
                    "required": ["a", "op", "b"],
                },
            },
        }
    ]

    def __init__(self, seed: int, split: str = "train") -> None:
        rng = random.Random(f"calculator/{split}/{seed}")
        text, value = str(n := rng.randint(11, 99)), n
        for i in range(rng.randint(2, 4)):
            op, n = rng.choice("+-*"), rng.randint(11, 99)
            text = text if i == 0 else f"({text})"
            if rng.random() < 0.5:
                text, value = f"{text} {op} {n}", self.compute(value, op, n)
            else:
                text, value = f"{n} {op} {text}", self.compute(n, op, value)
        self.question, self.gold = f"What is {text}?", value

    @staticmethod
    def compute(a: float, op: str, b: float) -> float:
        return {"+": a + b, "-": a - b, "*": a * b}[op]

    def call(self, name: str, args: dict) -> str:
        a, b = float(args["a"]), float(args["b"])
        return f"{self.compute(a, args['op'], b):.12g}"

    def score(self, answer: str) -> float:
        numbers = re.findall(r"-?\d+(?:\.\d+)?", answer.replace(",", ""))
        return float(bool(numbers) and float(numbers[-1]) == self.gold)


class Digits(Env):
    """For --smoke. A random model cannot write JSON, so any text is a move and digits are the goal."""

    question = "digits"

    def __init__(self, seed: int, split: str = "train") -> None:
        self.turn, self.total = 0, 0.0

    def step(self, text: str) -> tuple[list[str], float]:
        self.turn += 1
        self.total += sum(c in "0123456789" for c in text) / max(len(text), 1)
        return (["again"], 0.0) if self.turn == 1 else ([], self.total / 2)


def load_env(name: str) -> type[Env]:
    """ "Class" from this file, or "module:Class" from a file in the current directory."""
    module, _, cls = name.rpartition(":")
    sys.path.insert(0, os.getcwd())
    found = getattr(importlib.import_module(module or "nanoagentrl"), cls, None)
    if found is None:
        raise ValueError(f"there is no environment {cls} in {module or 'nanoagentrl'}")
    return found


# ---------------------------------------------------------------------------------------------------
# Chat format: the only two places where text becomes tokens
# ---------------------------------------------------------------------------------------------------


def prompt_tokens(tok, env: Env, thinking: bool) -> list[int]:
    text = tok.apply_chat_template(
        env.messages(),
        tools=env.tools or None,
        add_generation_prompt=True,
        enable_thinking=thinking,
        tokenize=False,
    )
    return tok.encode(text, add_special_tokens=False)


def observation_tokens(tok, observations: list[str], thinking: bool) -> list[int]:
    """Tokens between the end-of-turn token the model sampled and the start of its next turn.

    We render a dummy conversation and keep what follows the assistant's text. The model's own turn is
    never rendered or re-encoded: decode + encode does not always give back the tokens that were
    sampled, and log-probs of other tokens are log-probs of another trajectory. Cutting right after a
    special token is safe because no merge crosses it.
    """
    mark = "ASSISTANT_TEXT"
    dummy = [{"role": "user", "content": "-"}, {"role": "assistant", "content": mark}]
    text = tok.apply_chat_template(
        dummy + [{"role": "tool", "content": o} for o in observations],
        add_generation_prompt=True,
        enable_thinking=thinking,
        tokenize=False,
    )
    return tok.encode(text.partition(mark)[2].removeprefix(tok.eos_token), add_special_tokens=False)


# ---------------------------------------------------------------------------------------------------
# Model: attention, KV cache, LoRA
# ---------------------------------------------------------------------------------------------------


def attention(module, q, k, v, mask, scaling, **_):
    """Grouped-query attention, once for training and once for decoding with a cache.

    In training there is no mask: causal attention over right-padded sequences needs none.
    When decoding, query heads that share a key/value head are treated as extra query positions, so the
    cache is read in place instead of being copied for every head. (PyTorch's own grouped-query path is
    7x slower where flash attention is not compiled in, as on Windows.)
    """
    B, H, T, D = q.shape
    share = H // k.shape[1]
    if mask is None:
        k, v = k.repeat_interleave(share, dim=1), v.repeat_interleave(share, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        q = q.reshape(B, H // share, share * T, D)
        scores = (q @ k.transpose(2, 3)).float() * scaling + mask.repeat(1, 1, share, 1)
        out = (torch.softmax(scores, dim=-1).to(v.dtype) @ v).reshape(B, H, T, D)
    return out.transpose(1, 2), None


# transformers builds no attention mask of its own for an implementation it does not know.
AttentionInterface.register("nano", attention)


class Engine:
    """Decodes a batch one token per row at a time and owns the KV cache.

    Slot t of the cache holds token t of every row. One step launches about 3000 small GPU kernels, and
    launching them takes longer than running them, so on CUDA the launches are recorded once (a CUDA
    graph) and replayed as a unit. A recording has fixed shapes, hence the step reads a window of the
    cache whose size is rounded up to a multiple of 64.
    """

    def __init__(self, model, batch: int, max_len: int) -> None:
        c, self.model, self.max_len = model.config, model, max_len
        head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        shape = (batch, c.num_key_value_heads, max_len, head_dim)
        zeros = lambda: torch.zeros(shape, dtype=model.dtype, device=model.device)
        self.cache = [(zeros(), zeros()) for _ in range(c.num_hidden_layers)]
        self.slots = torch.arange(max_len, device=model.device)
        self.graphs: dict = {}

    def update(self, k, v, layer: int, *_, **__):
        """Called by every attention layer: store new keys and values, return the visible ones."""
        K, V = self.cache[layer]
        K.index_copy_(2, self.pos, k.expand(len(K), -1, -1, -1))  # a single row fills the whole batch
        V.index_copy_(2, self.pos, v.expand(len(V), -1, -1, -1))
        return K[: len(k), :, : self.window], V[: len(v), :, : self.window]

    def get_seq_length(self, *_) -> int:
        return 0  # transformers asks, but we always pass explicit positions

    def forward(self, tokens, pos, window: int):
        """Feed `tokens` into slots `pos` of every row. Returns the logits after the last one."""
        self.pos, self.window = pos, window
        mask = torch.zeros(len(pos), window, device=pos.device)
        mask.masked_fill_(self.slots[:window] > pos[:, None], -math.inf)
        h = self.model.model(
            tokens,
            attention_mask=mask[None, None],
            position_ids=pos[None],
            past_key_values=self,
            use_cache=True,
        )
        return self.model.lm_head(h.last_hidden_state[:, -1]).float()

    def feed(self, tokens, t: int):
        """Feed the next tokens of every row, the first one into slot t."""
        n = tokens.shape[1]
        window = min(-(-(t + n) // 64) * 64, self.max_len)
        if n > 1 or self.model.device.type != "cuda":
            return self.forward(tokens, self.slots[t : t + n], window)
        if not self.graphs:
            self.tokens, self.t = tokens.clone(), self.slots[t : t + 1].clone()
        self.tokens.copy_(tokens)
        self.t.fill_(t)
        if window not in self.graphs:
            pool = next(iter(self.graphs.values()))[0].pool() if self.graphs else None
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                logits = self.forward(self.tokens, self.t, window)
            self.graphs[window] = graph, logits
        graph, logits = self.graphs[window]
        graph.replay()
        return logits

    def keep(self, rows) -> None:
        """Drop all other rows. Layer by layer, so that each old buffer is freed before the next copy."""
        self.graphs.clear()
        for i, (K, V) in enumerate(self.cache):
            self.cache[i] = K[rows], V[rows]


class LoRA(nn.Module):
    """W x + scale * B A x. W is frozen; A and B are float32 so small updates are not rounded away."""

    enabled = True  # shared by all layers; switching it off gives back the untrained model

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base, self.scale = base, alpha / rank
        where = {"device": base.weight.device, "dtype": torch.float32}
        # The scale of A multiplies the step size of B. With entries of 0.35 instead of 0.02 the first
        # optimizer step at lr 3e-4 was enough to destroy the policy (docs/what-went-wrong.md).
        self.A = nn.Parameter(torch.randn(rank, base.in_features, **where) / math.sqrt(3 * base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, **where))

    def forward(self, x):
        y = self.base(x)
        if not LoRA.enabled:
            return y
        return y + self.scale * F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))


@contextmanager
def lora_off():
    LoRA.enabled = False
    try:
        yield
    finally:
        LoRA.enabled = True


def add_lora(model, cfg: Config) -> list[nn.Parameter]:
    """Freeze the model, wrap the chosen linear layers, return the trainable parameters."""
    model.requires_grad_(False)
    targets = set(cfg.lora_on.split(","))
    params = []
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(parent, name, layer := LoRA(child, cfg.rank, cfg.alpha))
                params += [layer.A, layer.B]
    if not params:
        raise ValueError(f"no linear layer is called {cfg.lora_on!r} (--lora_on)")
    return params


@torch.no_grad()
def merge_lora(model) -> None:
    """Fold B A into W, so that the result is a plain checkpoint any inference engine can load."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRA):
                W = child.base.weight
                W.copy_((W.float() + child.scale * child.B @ child.A).to(W.dtype))
                setattr(parent, name, child.base)


def load_model(cfg: Config, device: str):
    if cfg.model == "tiny":
        model, tok = tiny_model()
    else:
        tok = AutoTokenizer.from_pretrained(cfg.model)
        model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.bfloat16)
    model.set_attn_implementation("nano")
    return model.to(device).eval(), tok


def tiny_model():
    """A random two-layer Qwen3 and a tokenizer trained on the spot: no network, used by --smoke and tests."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    template = (
        "{% for m in messages %}<|im_start|>{{ 'user' if m.role == 'tool' else m.role }}\n"
        "{{ m.content }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    corpus = ["0123456789 abcdefghijklmnopqrstuvwxyz\n", "system user assistant digits again " * 9]
    bpe.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=64, special_tokens=special))
    tok = PreTrainedTokenizerFast(
        tokenizer_object=bpe,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        chat_template=template,
    )
    config = Qwen3Config(
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        tie_word_embeddings=False,
        initializer_range=0.2,  # wide enough for LoRA to reach a peaked output distribution
    )
    torch.manual_seed(0)
    return Qwen3ForCausalLM(config), tok


# ---------------------------------------------------------------------------------------------------
# Rollout: many multi-turn episodes in one batch, one KV cache from first to last token
# ---------------------------------------------------------------------------------------------------


@dataclass
class Episode:
    env: Env
    queue: deque  # tokens we know but have not fed yet: the prompt, later tool output
    ids: list[int] = field(default_factory=list)  # every token, in the order the model saw it
    mask: list[int] = field(default_factory=list)  # 1 if the model sampled it, 0 if we wrote it
    logp: list[float] = field(default_factory=list)  # its log-prob at the time, nan if we wrote it
    turn: list[int] = field(default_factory=list)  # sampled tokens of the turn in progress
    turns: int = 0
    reward: float = 0.0
    advantage: float = 0.0
    done: bool = False


def sample(logp, greedy: bool):
    # No top-k or top-p: they would sample from another distribution than the one we take log-probs of.
    return logp.argmax(-1) if greedy else torch.multinomial(logp.exp(), 1)[:, 0]


@torch.no_grad()
def rollout(model, tok, envs: list[Env], cfg: Config, greedy: bool = False) -> list[Episode]:
    """Play one episode per env.

    Every step gives exactly one token to every row: the next one in the row's queue if there is any
    (the question, tool output), otherwise a sampled one. Rows call tools, read results and stop at
    different times without waiting for each other. Since they all stay the same length there is no
    padding, and position ids are the same for the whole batch.
    """
    prompts = [prompt_tokens(tok, e, cfg.thinking) for e in envs]
    prefix = os.path.commonprefix(prompts)  # system prompt and tool schemas, computed once for all
    t = len(prefix)
    if t >= cfg.max_len:
        raise ValueError(f"the prompt has {t} tokens and does not fit into max_len={cfg.max_len}")
    episodes = [
        Episode(e, deque(p[t:]), prefix[:], [0] * t, [math.nan] * t)
        for e, p in zip(envs, prompts, strict=True)
    ]
    rows, engine = episodes, Engine(model, len(envs), cfg.max_len)
    logits = engine.feed(torch.tensor([prefix], device=model.device), 0).expand(len(rows), -1)

    while True:
        logp = torch.log_softmax(logits / cfg.temperature, dim=-1)
        token = sample(logp, greedy)
        token_logp = logp.gather(1, token[:, None])[:, 0]
        next_tokens = [
            [0] if e.done else [append(e, i, lp, tok, cfg)]
            for e, i, lp in zip(rows, token.tolist(), token_logp.tolist(), strict=True)
        ]
        active = [n for n, e in enumerate(rows) if not e.done]
        if not active or t + 1 == cfg.max_len:
            return episodes
        # While all rows are reading (often the output of the same first tool call), read in one pass.
        known = min(min(len(rows[n].queue) for n in active), cfg.max_len - t - 2)
        if known >= 8:
            for e, tokens in zip(rows, next_tokens, strict=True):
                tokens += [0 if e.done else append(e, 0, 0.0, tok, cfg) for _ in range(known)]
        if len(active) <= len(rows) // 2:  # half of the batch is finished: stop computing it
            rows, next_tokens = [rows[n] for n in active], [next_tokens[n] for n in active]
            engine.keep(torch.tensor(active, device=model.device))
        logits = engine.feed(torch.tensor(next_tokens, device=model.device), t)
        t += len(next_tokens[0])


def append(e: Episode, sampled: int, logp: float, tok, cfg: Config) -> int:
    """Add the next token to an episode: a queued one if there is any, else the sampled one.

    If the sampled token ends the turn, the environment answers and its text goes into the queue.
    """
    if e.queue:
        e.ids.append(e.queue.popleft())
        e.mask.append(0)
        e.logp.append(math.nan)  # we wrote this token; its log-prob must never enter the loss
        return e.ids[-1]
    e.ids.append(sampled)
    e.mask.append(1)
    e.logp.append(logp)
    e.turn.append(sampled)
    if sampled == tok.eos_token_id:
        observations, e.reward = e.env.step(tok.decode(e.turn[:-1]))
        e.turn, e.turns = [], e.turns + 1
        e.done = not observations or e.turns == cfg.max_turns
        if not e.done:
            e.queue.extend(observation_tokens(tok, observations, cfg.thinking))
    elif len(e.turn) == cfg.max_turn_tokens:
        e.done = True
    return sampled


def play(model, tok, envs: list[Env], cfg: Config, greedy: bool = False) -> list[Episode]:
    """Rollout in batches that fit into memory."""
    chunks = [envs[i : i + cfg.batch] for i in range(0, len(envs), cfg.batch)]
    return [e for c in chunks for e in rollout(model, tok, c, cfg, greedy)]


# ---------------------------------------------------------------------------------------------------
# Update: advantages, loss, gradient step
# ---------------------------------------------------------------------------------------------------


def advantages(rewards: torch.Tensor, cfg: Config) -> torch.Tensor:
    """rewards has one row per question and one column per attempt."""
    if cfg.baseline == "none":
        return rewards
    if cfg.baseline == "batch":
        return rewards - rewards.mean()
    adv = rewards - rewards.mean(dim=1, keepdim=True)
    return adv / (rewards.std(dim=1, keepdim=True, correction=0) + 1e-6) if cfg.std_norm else adv


def token_logps(model, episodes: list[Episode], masks: list[list[int]], cfg: Config):
    """Log-probs and entropies of the masked-in tokens of whole episodes, computed without a cache.

    Padding goes on the right, where causal attention cannot see it from any real token. Only
    positions in the loss go through the output layer: with 151,936 tokens in the vocabulary its
    logits are the largest tensor in the program, so they are also recomputed in chunks on backward.
    """
    width = max(len(e.ids) for e in episodes)
    pad = lambda rows: torch.tensor([r + [0] * (width - len(r)) for r in rows], device=model.device)
    ids = pad([e.ids for e in episodes])
    row, col = pad(masks).nonzero(as_tuple=True)
    h = model.model(ids, use_cache=False).last_hidden_state[row, col - 1]  # token t is predicted at t-1

    def head(h, target):
        logp = torch.log_softmax(model.lm_head(h).float() / cfg.temperature, dim=-1)
        entropy = -(logp.exp() * logp).sum(-1).detach()
        return logp.gather(1, target[:, None])[:, 0], entropy

    chunks = zip(h.split(256), ids[row, col].split(256), strict=True)
    logp, entropy = zip(*[checkpoint(head, *c, use_reentrant=False) for c in chunks], strict=True)
    return torch.cat(logp), torch.cat(entropy)


def microbatches(episodes: list[Episode], max_tokens: int) -> list[list[Episode]]:
    """Group episodes of similar length so that rows * longest row stays under max_tokens."""
    batches: list[list[Episode]] = []
    for e in sorted(episodes, key=lambda e: len(e.ids), reverse=True):
        if not batches or (len(batches[-1]) + 1) * len(batches[-1][0].ids) > max_tokens:
            batches.append([])
        batches[-1].append(e)
    return batches


def update(model, opt, episodes: list[Episode], cfg: Config) -> dict[str, float]:
    device = model.device
    rewards = torch.tensor([e.reward for e in episodes]).view(-1, cfg.group_size)
    for e, a in zip(episodes, advantages(rewards, cfg).flatten().tolist(), strict=True):
        e.advantage = a
    # If all attempts at a question got the same reward, every advantage is 0 and so is the gradient.
    # Skipping those rows is free, but their tokens still count below: fewer informative questions
    # should mean a smaller step, not the same step from less evidence.
    live = [e for e in episodes if abs(e.advantage) > 1e-6 or cfg.kl_coef > 0]
    in_loss = lambda e: [int(p > 0) for p in range(len(e.ids))] if cfg.train_on_tools else e.mask
    n_tokens = sum(sum(e.mask) for e in episodes)
    stats = dict.fromkeys(("entropy", "ratio_err", "clipped", "kl_ref"), 0.0)
    n_live = max(sum(sum(e.mask) for e in live), 1)

    model.train()
    for epoch in range(cfg.epochs if live else 0):
        for batch in microbatches(live, cfg.micro_tokens):
            masks = [in_loss(e) for e in batch]
            logp, entropy = token_logps(model, batch, masks, cfg)
            pick = lambda f: torch.tensor(
                [x for e, m in zip(batch, masks) for x, keep in zip(f(e), m) if keep], device=device
            )
            old_logp = pick(lambda e: e.logp)
            if cfg.train_on_tools:  # tool tokens were not sampled; give them the ratio 1
                old_logp = torch.where(old_logp.isnan(), logp.detach(), old_logp)
            adv = pick(lambda e: [e.advantage] * len(e.ids))
            ratio = (logp - old_logp).exp()
            gain = torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv)
            # Divide by the token count of the whole step, not of this micro-batch: accumulated
            # gradients then equal one big batch, and every sampled token weighs the same.
            loss = -gain.sum() / n_tokens
            if cfg.kl_coef > 0:
                with torch.no_grad(), lora_off():
                    ref_logp, _ = token_logps(model, batch, masks, cfg)
                kl = (ref_logp - logp).exp() - (ref_logp - logp) - 1
                loss = loss + cfg.kl_coef * kl.sum() / n_tokens
                stats["kl_ref"] += kl.sum().item() / n_live / cfg.epochs
            loss.backward()
            stats["entropy"] += entropy.sum().item() / n_live / cfg.epochs
            if epoch == 0:
                stats["ratio_err"] += (ratio - 1).abs().sum().item() / n_live
            stats["clipped"] += ((ratio - 1).abs() > cfg.clip).sum().item() / n_live / cfg.epochs
        params = opt.param_groups[0]["params"]
        stats["grad_norm"] = nn.utils.clip_grad_norm_(params, cfg.max_grad_norm).item()
        opt.step()
        opt.zero_grad()
    model.eval()
    dead = (rewards.amax(1) == rewards.amin(1)).float().mean().item()
    return {"grad_norm": 0.0, **stats, "dead_groups": dead}


# ---------------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a success rate. Unlike p +- z*sqrt(p(1-p)/n) it behaves near 0 and 1."""
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / d, (mid + half) / d


def evaluate(model, tok, env_cls: type[Env], cfg: Config, split: str = "test"):
    """Greedy episodes on tasks 0..eval_n-1 of a split. Returns (success rate, low, high, episodes)."""
    episodes = play(model, tok, [env_cls(s, split) for s in range(cfg.eval_n)], cfg, greedy=True)
    solved = sum(e.reward >= 1 for e in episodes)
    return solved / cfg.eval_n, *wilson(solved, cfg.eval_n), episodes


def by_type(episodes: list[Episode]) -> str:
    """Success per question type, for environments that set `tag`."""
    groups: dict[str, list[bool]] = {}
    for e in episodes:
        groups.setdefault(getattr(e.env, "tag", "all"), []).append(e.reward >= 1)
    return "  ".join(f"{k} {sum(v)}/{len(v)}" for k, v in sorted(groups.items()))


def transcript(e: Episode, tok) -> str:
    """The episode as the model saw it, without the system prompt."""
    text = tok.decode(e.ids, skip_special_tokens=False)
    return f"[reward {e.reward:g}]\n" + text[text.index("<|im_start|>user") :]


# ---------------------------------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------------------------------


def save(path: str, params, opt, step: int, minutes: float, cfg: Config) -> None:
    state = {"lora": [p.detach().cpu() for p in params], "opt": opt.state_dict()}
    torch.save({**state, "step": step, "minutes": minutes, "config": asdict(cfg)}, path + ".tmp")
    os.replace(path + ".tmp", path)  # a killed run never leaves a half-written checkpoint


def restore(path: str, params, opt=None) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    with torch.no_grad():
        for p, saved in zip(params, ckpt["lora"], strict=True):
            p.copy_(saved)
    if opt is not None:
        opt.load_state_dict(ckpt["opt"])
    return ckpt


COLUMNS = (
    "step minutes eval eval_lo eval_hi reward solved turns tokens length entropy ratio_err clipped "
    "kl_ref grad_norm dead_groups rollout_s update_s peak_gb"
).split()


class Log:
    """A CSV file with one row per step. Resuming drops the rows after the checkpoint first."""

    def __init__(self, path: str, first_step: int) -> None:
        self.path, kept = path, []
        if first_step:
            with open(path, newline="", encoding="utf-8") as f:
                kept = [r for r in csv.DictReader(f) if int(r["step"]) < first_step]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, COLUMNS)
            w.writeheader()
            w.writerows(kept)

    def write(self, row: dict) -> None:
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            shown = {k: f"{v:.5g}" if isinstance(v, float) else v for k, v in row.items()}
            csv.DictWriter(f, COLUMNS).writerow(shown)


def train(cfg: Config) -> None:
    device = "cuda" if torch.cuda.is_available() and cfg.model != "tiny" else "cpu"
    if device == "cuda":
        # Windows pages an overfull GPU to system RAM and runs 10x slower instead of failing. Fail.
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(0.97 * free / total)
    env_cls = load_env(cfg.env)
    model, tok = load_model(cfg, device)
    torch.manual_seed(cfg.seed)
    params = add_lora(model, cfg)
    if device == "cuda":
        model.gradient_checkpointing_enable({"use_reentrant": False})
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    os.makedirs(cfg.out, exist_ok=True)
    last, first_step, minutes = os.path.join(cfg.out, "last.pt"), 0, 0.0
    if cfg.resume:
        ckpt = restore(last, params, opt)
        first_step, minutes = ckpt["step"], ckpt["minutes"]
    elif cfg.load:
        restore(cfg.load, params)
    n = sum(p.numel() for p in params)
    print(f"{cfg.model} on {device}, {n / 1e6:.2f}M trainable parameters, {cfg.env}, out={cfg.out}")

    if cfg.eval_only:
        rate, lo, hi, episodes = evaluate(model, tok, env_cls, cfg)
        print(f"solved {rate:.1%} of {cfg.eval_n} held-out tasks, 95% interval {lo:.1%} to {hi:.1%}")
        print(by_type(episodes))
        return

    log = Log(os.path.join(cfg.out, "log.csv"), first_step)
    clock = time.perf_counter() - minutes * 60
    for step in range(first_step, cfg.steps + 1):
        row: dict[str, float | str] = {"step": step}
        if step % cfg.eval_every == 0 or step == cfg.steps:
            row["eval"], row["eval_lo"], row["eval_hi"], episodes = evaluate(model, tok, env_cls, cfg)
            print(f"held-out after {step} steps: {row['eval']:.1%}   {by_type(episodes)}", flush=True)
            with open(os.path.join(cfg.out, "samples.txt"), "a", encoding="utf-8") as f:
                f.writelines(f"=== step {step}\n{transcript(e, tok)}\n\n" for e in episodes[:4])
        if step == cfg.steps:
            row["minutes"] = round((time.perf_counter() - clock) / 60, 3)
            log.write(row)
            break
        # Everything random in a step comes from (seed, step), so resuming needs no generator state.
        torch.manual_seed(cfg.seed * 1_000_003 + step)
        for group in opt.param_groups:
            group["lr"] = cfg.lr * min(1.0, (step + 1) / cfg.warmup)
        first = cfg.seed * 10_000_000 + step * cfg.groups
        envs = [env_cls(first + g) for g in range(cfg.groups) for _ in range(cfg.group_size)]
        t0 = time.perf_counter()
        episodes = play(model, tok, envs, cfg)
        t1 = time.perf_counter()
        stats = update(model, opt, episodes, cfg)
        t2 = time.perf_counter()

        k = len(episodes)
        row |= {
            "minutes": round((t2 - clock) / 60, 3),
            "reward": sum(e.reward for e in episodes) / k,
            "solved": sum(e.reward >= 1 for e in episodes) / k,
            "turns": sum(e.turns for e in episodes) / k,
            "tokens": sum(sum(e.mask) for e in episodes) / k,
            "length": sum(len(e.ids) for e in episodes) / k,
            **stats,
            "rollout_s": t1 - t0,
            "update_s": t2 - t1,
        }
        if device == "cuda":
            row["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
        log.write(row)
        shown = ("minutes", "eval", "reward", "turns", "tokens", "entropy", "grad_norm", "rollout_s", "update_s")
        print(f"step {step:4d}  " + "  ".join(f"{s} {row[s]:.3g}" for s in shown if s in row), flush=True)
        if (step + 1) % cfg.save_every == 0 or step + 1 == cfg.steps:
            save(last, params, opt, step + 1, (time.perf_counter() - clock) / 60, cfg)


SMOKE = Config(
    env="Digits",
    model="tiny",
    out="runs/smoke",
    groups=8,
    group_size=8,
    max_len=80,
    max_turn_tokens=24,
    steps=20,
    lr=0.01,
    eval_every=10,
    eval_n=64,
    smoke=True,
)


def parse_args(argv: list[str]) -> Config:
    def parse(defaults: Config) -> argparse.Namespace:
        p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
        for f in fields(Config):
            default = getattr(defaults, f.name)
            if f.type == "bool":
                p.add_argument(f"--{f.name}", action="store_true", default=default)
            else:
                kind = {"int": int, "float": float, "str": str}[f.type]
                p.add_argument(f"--{f.name}", type=kind, default=default)
        return p.parse_args(argv)

    args = parse(SMOKE if "--smoke" in argv else Config())
    path = os.path.join(args.out, "last.pt") if args.resume else args.load
    if path:  # a checkpoint knows its settings, so only the changes have to be typed again
        saved = torch.load(path, map_location="cpu", weights_only=True)["config"]
        args = parse(replace(Config(**saved), load="", resume=False, eval_only=False))
    if args.group_size < 1 or args.groups < 1 or args.batch < 1:
        raise ValueError("--groups, --group_size and --batch must be at least 1")
    if args.baseline not in ("group", "batch", "none"):
        raise ValueError(f"--baseline is group, batch or none, not {args.baseline!r}")
    return Config(**vars(args))


def main() -> None:
    try:
        train(parse_args(sys.argv[1:]))
    except KeyboardInterrupt:
        sys.exit("stopped. Continue from the last checkpoint with --resume and the same --out")
    except torch.cuda.OutOfMemoryError:
        sys.exit("out of GPU memory: lower --batch or --max_len (rollout) or --micro_tokens (update)")
    except (ValueError, OSError, ImportError) as e:
        sys.exit(f"error: {str(e).strip().splitlines()[0]}")


if __name__ == "__main__":
    from nanoagentrl import main  # as a module, so that environment files share these classes

    main()
