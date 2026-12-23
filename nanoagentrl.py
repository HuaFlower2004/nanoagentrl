"""
nanoagentrl: train a small LLM to use tools with reinforcement learning, in one file.

    python nanoagentrl.py --smoke                               CPU, tiny random model, under a minute
    python nanoagentrl.py                                       Qwen3-0.6B learns to use a calculator
    python nanoagentrl.py --env sql_env:SQL --out runs/sql      Qwen3-0.6B learns to explore a database
    python nanoagentrl.py --eval_only --load runs/sql/last.pt   success rate on held-out tasks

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
from dataclasses import asdict, dataclass, fields, replace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer

# ------------------------------------------------------------------------------------ configuration


@dataclass
class Config:
    env: str = "Calculator"  # a class in this file, or "module:Class"
    model: str = "Qwen/Qwen3-0.6B"  # "tiny" is a random model that needs no download
    out: str = "runs/calc"  # log.csv, samples.txt and last.pt go here
    seed: int = 0
    # rollout
    groups: int = 8  # questions per step
    group_size: int = 8  # attempts per question; they share one baseline
    rollout_batch: int = 64  # episodes generated at once; times max_len it sizes the KV cache
    max_len: int = 640  # tokens per episode, prompt and tool output included
    max_turn_tokens: int = 160  # a longer turn ends the episode without reward
    max_turns: int = 6
    temperature: float = 1.0
    thinking: bool = False  # let Qwen3 write a <think> block before every turn
    # LoRA
    rank: int = 8
    alpha: float = 16.0
    lora_on: str = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    # loss
    baseline: str = "group"  # group, batch or none
    std_norm: bool = False  # divide advantages by the std of the group, as the original GRPO does
    epochs: int = 1  # optimizer steps per batch of episodes
    clip: float = 0.2  # PPO clip range of the probability ratio; matters only if epochs > 1
    kl_coef: float = 0.0  # pull towards the untrained model, which is this model with LoRA off
    train_on_tools: bool = False  # ablation: treat tool output as if the model had written it
    # optimizer
    steps: int = 100
    lr: float = 1e-4
    warmup: int = 5
    max_grad_norm: float = 1.0
    micro_tokens: int = 4096  # padded tokens per backward pass; sizes the memory of the update
    # evaluation and bookkeeping
    eval_every: int = 20
    eval_n: int = 128
    save_every: int = 20
    load: str = ""  # start from, or evaluate, this checkpoint
    resume: bool = False  # continue the run in `out`
    eval_only: bool = False
    export: str = ""  # write the loaded model with LoRA merged to this directory
    smoke: bool = False


# -------------------------------------------------- environment: what you write to train on your task


def tool(name: str, description: str, **params: str) -> dict:
    """Describe a tool to the model: tool("sql", "Run a query.", query="string")."""
    schema = {
        "type": "object",
        "properties": {k: {"type": v} for k, v in params.items()},
        "required": list(params),
    }
    function = {"name": name, "description": description, "parameters": schema}
    return {"type": "function", "function": function}


class Env:
    """One episode of one task. Subclasses set `question` and implement `call` and `score`."""

    system = ""
    tools: list[dict] = []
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
            message = json.loads(call)
            name, args = message["name"], message["arguments"]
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
    tools = [tool("calc", "Compute a op b. op is +, - or *.", a="number", op="string", b="number")]

    def __init__(self, seed: int, split: str = "train") -> None:
        rng = random.Random(f"calculator/{split}/{seed}")
        value = rng.randint(11, 99)
        text = str(value)
        for i in range(rng.randint(1, 4)):
            op, n = rng.choice("+-*"), rng.randint(11, 99)
            text = f"({text})" if i else text
            if rng.random() < 0.5:
                text, value = f"{text} {op} {n}", self.compute(value, op, n)
            else:
                text, value = f"{n} {op} {text}", self.compute(n, op, value)
        self.question, self.gold = f"What is {text}?", value

    @staticmethod
    def compute(a: float, op: str, b: float) -> float:
        return {"+": a + b, "-": a - b, "*": a * b}[op]

    def call(self, name: str, args: dict) -> str:
        return f"{self.compute(float(args['a']), args['op'], float(args['b'])):.12g}"

    def score(self, answer: str) -> float:
        numbers = re.findall(r"-?\d+(?:\.\d+)?", answer.replace(",", ""))
        return float(bool(numbers) and float(numbers[-1]) == self.gold)


def load_env(name: str) -> type[Env]:
    """Find a class in this file, or "module:Class" in a file in the current directory."""
    module, _, cls = name.rpartition(":")
    sys.path.insert(0, os.getcwd())
    found = getattr(importlib.import_module(module or "nanoagentrl"), cls, None)
    if found is None:
        raise ValueError(f"there is no environment {cls} in {module or 'nanoagentrl'}")
    return found


# ---------------------------------------- chat format: the only two places where text becomes tokens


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


# ------------------------------------------------------------------------------------- model and LoRA


def attention(module, q, k, v, mask, scaling, **_):
    """Grouped-query attention, for training (no mask given) and for decoding with a cache.

    Training pads on the right, where causal attention never looks, so it needs no mask.
    Decoding treats query heads that share a key/value head as extra query positions, which reads the
    cache in place instead of copying it for every head. PyTorch's own grouped-query path is 7x slower
    where flash attention is not compiled in, as on Windows.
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


class LoRA(nn.Module):
    """W x + scale * B A x. W is frozen; A and B are float32 so small updates are not rounded away."""

    enabled = True  # shared by all layers; switching it off gives back the untrained model

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base, self.scale = base, alpha / rank
        like = {"device": base.weight.device, "dtype": torch.float32}
        # B starts at 0, so the first gradient reaches B only, and its effect is proportional to A.
        # With entries of 0.35 instead of 0.02 one step destroyed the policy (docs/what-went-wrong.md).
        std = 1 / math.sqrt(3 * base.in_features)
        self.A = nn.Parameter(torch.randn(rank, base.in_features, **like) * std)
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, **like))

    def forward(self, x):
        y = self.base(x)
        if LoRA.enabled:
            y = y + self.scale * F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))
        return y


def linears(model):
    """(parent, attribute name, layer) of every linear or LoRA layer."""
    for parent in list(model.modules()):
        if not isinstance(parent, LoRA):
            for name, child in list(parent.named_children()):
                if isinstance(child, (nn.Linear, LoRA)):
                    yield parent, name, child


def add_lora(model, cfg: Config) -> list[nn.Parameter]:
    """Freeze the model, wrap the chosen linear layers, return the trainable parameters."""
    model.requires_grad_(False)
    params = []
    for parent, name, layer in linears(model):
        if name in cfg.lora_on.split(","):
            lora = LoRA(layer, cfg.rank, cfg.alpha)
            setattr(parent, name, lora)
            params += [lora.A, lora.B]
    if not params:
        raise ValueError(f"the model has no linear layer called {cfg.lora_on} (--lora_on)")
    return params


@torch.no_grad()
def merge_lora(model) -> None:
    """Fold B A into W, which leaves a plain checkpoint that any inference engine can load."""
    for parent, name, layer in linears(model):
        if isinstance(layer, LoRA):
            W = layer.base.weight
            W.copy_((W.float() + layer.scale * layer.B @ layer.A).to(W.dtype))
            setattr(parent, name, layer.base)


def load_model(cfg: Config, device: str):
    if cfg.model == "tiny":
        from tiny import tiny_model

        model, tok = tiny_model()
    else:
        tok = AutoTokenizer.from_pretrained(cfg.model)
        model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.bfloat16)
    model.set_attn_implementation("nano")
    return model.to(device).eval(), tok


# --------------------- rollout: multi-turn episodes in one batch, one KV cache from start to end


class Engine:
    """Feeds tokens to the model and owns the KV cache. Slot t holds token t of every row.

    One decoding step launches about 3000 small GPU kernels, and launching them takes longer than
    running them. So on CUDA the launches are recorded once (a CUDA graph) and replayed as a unit. A
    recording has fixed shapes, hence a step reads a window of the cache whose size is a multiple of 64
    and masks the slots that are not written yet.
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
        K.index_copy_(2, self.pos, k.expand(len(K), -1, -1, -1))  # a single row goes to all rows
        V.index_copy_(2, self.pos, v.expand(len(V), -1, -1, -1))
        return K[: len(k), :, : self.window], V[: len(v), :, : self.window]

    def get_seq_length(self, *_) -> int:
        return 0  # transformers asks, but we always pass explicit positions

    def forward(self, tokens, pos, window: int):
        """Write tokens into slots `pos` and return the logits that follow the last one."""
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
        """Drop all other rows. Layer by layer, so each old buffer is freed before the next copy."""
        self.graphs.clear()
        for i, (K, V) in enumerate(self.cache):
            self.cache[i] = K[rows], V[rows]


@dataclass
class Episode:
    env: Env
    ids: list[int]  # every token in the order the model reads it; may run ahead of the cache
    mask: list[int]  # 1 if the model sampled the token, 0 if it comes from the prompt or a tool
    logp: list[float]  # log-prob when it was sampled, nan if it was not sampled
    prompt: int  # length of the prompt
    start: int  # where the current turn begins
    turns: int = 0
    reward: float = 0.0
    advantage: float = 0.0
    done: bool = False


@torch.no_grad()
def rollout(model, tok, envs: list[Env], cfg: Config, greedy: bool = False) -> list[Episode]:
    """Play one episode per env.

    All rows move through the cache in lock step. In slot t a row either has a token already, from its
    question or from a tool, or it samples one. So rows call tools, read results and stop at different
    times without waiting for each other, there is no padding, and the whole batch shares its position
    ids.
    """
    episodes = []
    for env in envs:
        ids = prompt_tokens(tok, env, cfg.thinking)
        n = len(ids)
        episodes.append(Episode(env, ids, [0] * n, [math.nan] * n, prompt=n, start=n))
    # The system prompt and the tool descriptions are the same in every row: compute them once.
    prefix = os.path.commonprefix([e.ids for e in episodes])
    longest = max(e.prompt for e in episodes)
    if longest >= cfg.max_len:
        raise ValueError(f"max_len={cfg.max_len} is too small for a prompt of {longest} tokens")
    rows, engine, t = episodes, Engine(model, len(envs), cfg.max_len), len(prefix)
    logits = engine.feed(torch.tensor([prefix], device=model.device), 0).expand(len(rows), -1)

    while True:
        logp = torch.log_softmax(logits / cfg.temperature, dim=-1)
        token = sample(logp, greedy)
        token_logp = logp.gather(1, token[:, None])[:, 0]
        for e, i, lp in zip(rows, token.tolist(), token_logp.tolist()):
            if not e.done and len(e.ids) == t:
                extend(e, i, lp, tok, cfg)
        active = [i for i, e in enumerate(rows) if not e.done]
        if not active:
            return episodes
        if len(active) <= len(rows) // 2:  # half of the batch is finished: stop computing it
            rows = [rows[i] for i in active]
            engine.keep(torch.tensor(active, device=model.device))
        # Rows often read the output of the same first tool call together. A long stretch that all
        # rows know goes through the model in one pass; a short one is cheaper as recorded steps.
        n = min(len(e.ids) for e in rows if not e.done) - t
        n = n if n >= 8 else 1
        tokens = [[0] * n if e.done else e.ids[t : t + n] for e in rows]
        logits = engine.feed(torch.tensor(tokens, device=model.device), t)
        t += n


def sample(logp, greedy: bool):
    # No top-k or top-p: they sample from another distribution than the one we take log-probs of.
    return logp.argmax(-1) if greedy else torch.multinomial(logp.exp(), 1)[:, 0]


def extend(e: Episode, token: int, logp: float, tok, cfg: Config) -> None:
    """Add a sampled token. If it ends the turn, the environment answers and its tokens follow."""
    e.ids.append(token)
    e.mask.append(1)
    e.logp.append(logp)
    if token == tok.eos_token_id:
        observations, e.reward = e.env.step(tok.decode(e.ids[e.start : -1]))
        e.turns += 1
        e.done = not observations or e.turns == cfg.max_turns
        if not e.done:
            new = observation_tokens(tok, observations, cfg.thinking)[: cfg.max_len - len(e.ids)]
            e.ids += new
            e.mask += [0] * len(new)
            e.logp += [math.nan] * len(new)
            e.start = len(e.ids)
    if len(e.ids) - e.start >= cfg.max_turn_tokens or len(e.ids) >= cfg.max_len:
        e.done = True


def play(model, tok, envs: list[Env], cfg: Config, greedy: bool = False) -> list[Episode]:
    """Rollout in batches that fit into memory."""
    size = cfg.rollout_batch
    batches = [envs[i : i + size] for i in range(0, len(envs), size)]
    return [e for b in batches for e in rollout(model, tok, b, cfg, greedy)]


# ------------------------------------------------------------- update: advantages, loss, gradient step


def advantages(rewards: torch.Tensor, cfg: Config) -> torch.Tensor:
    """rewards has one row per question and one column per attempt."""
    if cfg.baseline == "none":
        return rewards
    if cfg.baseline == "batch":
        return rewards - rewards.mean()
    adv = rewards - rewards.mean(dim=1, keepdim=True)
    return adv / (rewards.std(dim=1, keepdim=True, correction=0) + 1e-6) if cfg.std_norm else adv


def token_logps(model, ids, row, col, temperature: float):
    """Log-prob and entropy of the tokens at (row, col) of right-padded sequences, without a cache.

    Only these positions go through the output layer. With 151,936 tokens in the vocabulary the logits
    are the largest tensor in the program, so the backward pass recomputes them in chunks as well.
    """
    h = model.model(ids, use_cache=False).last_hidden_state[row, col - 1]  # t is predicted at t - 1

    def head(h, target):
        logp = torch.log_softmax(model.lm_head(h).float() / temperature, dim=-1)
        entropy = -(logp.exp() * logp).sum(-1).detach()
        return logp.gather(1, target[:, None])[:, 0], entropy

    chunks = zip(h.split(256), ids[row, col].split(256))
    logp, entropy = zip(*[checkpoint(head, *c, use_reentrant=False) for c in chunks])
    return torch.cat(logp), torch.cat(entropy)


def loss_mask(e: Episode, cfg: Config) -> list[int]:
    """Only tokens the model sampled. The ablation also takes the tool output."""
    return [int(i >= e.prompt) for i in range(len(e.ids))] if cfg.train_on_tools else e.mask


def microbatches(episodes: list[Episode], max_tokens: int) -> list[list[Episode]]:
    """Group episodes of similar length, longest first, so that rows * width stays under max_tokens."""
    batches: list[list[Episode]] = []
    for e in sorted(episodes, key=lambda e: -len(e.ids)):
        if not batches or (len(batches[-1]) + 1) * len(batches[-1][0].ids) > max_tokens:
            batches.append([])
        batches[-1].append(e)
    return batches


def update(model, opt, episodes: list[Episode], cfg: Config) -> dict[str, float]:
    """`epochs` optimizer steps on one batch of episodes. Returns statistics for the log."""
    rewards = torch.tensor([e.reward for e in episodes]).view(-1, cfg.group_size)
    for e, a in zip(episodes, advantages(rewards, cfg).flatten().tolist()):
        e.advantage = a
    # If all attempts at a question got the same reward their advantages are 0, and so is their
    # gradient. Skipping them is free. Their tokens still count in the denominator: fewer informative
    # questions should give a smaller gradient, not the same gradient from less evidence.
    live = [e for e in episodes if abs(e.advantage) > 1e-6 or cfg.kl_coef > 0]
    n_tokens = sum(sum(loss_mask(e, cfg)) for e in episodes)
    params = opt.param_groups[0]["params"]
    tensor = lambda x: torch.tensor(x, device=model.device)
    sums = dict.fromkeys(("n", "entropy", "ratio_err", "clipped", "kl_ref"), 0.0)
    grad_norm = 0.0

    model.train()  # turns gradient checkpointing on
    for _ in range(cfg.epochs if live else 0):
        for batch in microbatches(live, cfg.micro_tokens):
            width = len(batch[0].ids)
            pad = lambda xs: tensor([x + [0] * (width - len(x)) for x in xs])
            ids = pad([e.ids for e in batch])
            row, col = pad([loss_mask(e, cfg) for e in batch]).nonzero(as_tuple=True)
            logp, entropy = token_logps(model, ids, row, col, cfg.temperature)

            old_logp = pad([e.logp for e in batch])[row, col]
            if cfg.train_on_tools:  # tool tokens were not sampled: give them a ratio of 1
                old_logp = torch.where(old_logp.isnan(), logp.detach(), old_logp)
            adv = tensor([e.advantage for e in batch])[row]
            ratio = (logp - old_logp).exp()
            gain = torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv)
            # Divide by the tokens of the whole step, not of this micro-batch. The accumulated gradient
            # then equals that of one big batch, and every sampled token has the same weight.
            loss = -gain.sum() / n_tokens
            if cfg.kl_coef > 0:
                LoRA.enabled = False
                with torch.no_grad():
                    ref_logp, _ = token_logps(model, ids, row, col, cfg.temperature)
                LoRA.enabled = True
                kl = (ref_logp - logp).exp() - (ref_logp - logp) - 1
                loss = loss + cfg.kl_coef * kl.sum() / n_tokens
                sums["kl_ref"] += kl.sum().item()
            loss.backward()

            off = (ratio.detach() - 1).abs()
            sums["n"] += len(ratio)
            sums["entropy"] += entropy.sum().item()
            sums["ratio_err"] += off.sum().item()
            sums["clipped"] += (off > cfg.clip).sum().item()
        grad_norm = nn.utils.clip_grad_norm_(params, cfg.max_grad_norm).item()
        opt.step()
        opt.zero_grad()
    model.eval()
    n = sums.pop("n") or 1
    dead = (rewards.amax(1) == rewards.amin(1)).float().mean().item()
    return {k: v / n for k, v in sums.items()} | {"grad_norm": grad_norm, "dead_groups": dead}


# ----------------------------------------------------------------------------------------- evaluation


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a success rate. Unlike p +- z * sqrt(p(1-p)/n) it is sound near 0 and 1."""
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / d, (mid + half) / d


def evaluate(model, tok, env_cls: type[Env], cfg: Config) -> tuple[dict, list[Episode]]:
    """Greedy episodes on the first eval_n tasks of the test split, which training never sees."""
    episodes = play(model, tok, [env_cls(s, "test") for s in range(cfg.eval_n)], cfg, greedy=True)
    solved = sum(e.reward >= 1 for e in episodes)
    low, high = wilson(solved, cfg.eval_n)
    by_type: dict[str, list[bool]] = {}
    for e in episodes:
        by_type.setdefault(getattr(e.env, "tag", "all"), []).append(e.reward >= 1)
    types = "  ".join(f"{k} {sum(v)}/{len(v)}" for k, v in sorted(by_type.items()))
    print(f"held-out tasks solved: {solved}/{cfg.eval_n} = {solved / cfg.eval_n:.1%}, ", end="")
    print(f"95% interval {low:.1%} to {high:.1%}\n  {types}", flush=True)
    return {"eval": solved / cfg.eval_n, "eval_lo": low, "eval_hi": high}, episodes


def write_samples(path: str, title: str, episodes: list[Episode], tok) -> None:
    """Append transcripts. Read them: a curve cannot tell you that the reward is being gamed."""
    with open(path, "a", encoding="utf-8") as f:
        for e in episodes:
            text = tok.decode(e.ids)
            text = text[text.index("<|im_start|>user") :]
            f.write(f"===== {title}, reward {e.reward:g}\n{text}\n\n")


# -------------------------------------------------------------------------------------- training loop

COLUMNS = (
    "step minutes eval eval_lo eval_hi reward solved turns tokens length entropy ratio_err clipped "
    "kl_ref grad_norm dead_groups rollout_s update_s peak_gb"
).split()
SHOWN = "minutes reward turns tokens entropy grad_norm rollout_s update_s peak_gb".split()


def log_row(path: str, row: dict) -> None:
    """A resumed run repeats the steps after its last checkpoint; of equal steps the last row counts."""
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in row.items()})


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


def setup(cfg: Config):
    device = "cuda" if torch.cuda.is_available() and cfg.model != "tiny" else "cpu"
    if device == "cuda":
        # Windows moves an overfull GPU to system RAM and runs 10x slower instead of failing.
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(0.97 * free / total)
    model, tok = load_model(cfg, device)
    torch.manual_seed(cfg.seed)
    params = add_lora(model, cfg)
    if device == "cuda":
        model.gradient_checkpointing_enable({"use_reentrant": False})
    n = sum(p.numel() for p in params)
    print(f"{cfg.model} on {device}, {n / 1e6:.2f}M trainable parameters, environment {cfg.env}")
    return model, tok, params


def train(cfg: Config) -> None:
    env_cls = load_env(cfg.env)
    log, samples, last = (os.path.join(cfg.out, f) for f in ("log.csv", "samples.txt", "last.pt"))
    if os.path.exists(log) and not cfg.resume:
        if not cfg.smoke:
            raise ValueError(f"{cfg.out} already holds a run: add --resume or change --out")
        os.remove(log)
    model, tok, params = setup(cfg)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    first_step, minutes = 0, 0.0
    if cfg.resume:
        ckpt = restore(last, params, opt)
        first_step, minutes = ckpt["step"], ckpt["minutes"]
    elif cfg.load:
        restore(cfg.load, params)
    os.makedirs(cfg.out, exist_ok=True)
    clock = time.perf_counter() - minutes * 60

    for step in range(first_step, cfg.steps + 1):
        row: dict = {"step": step}
        if step % cfg.eval_every == 0 or step == cfg.steps:
            scores, episodes = evaluate(model, tok, env_cls, cfg)
            write_samples(samples, f"held-out, step {step}", episodes[:4], tok)
            row |= scores
        if step < cfg.steps:
            # Everything random in a step comes from (seed, step), so resuming needs no other state.
            torch.manual_seed(cfg.seed * 1_000_003 + step)
            for group in opt.param_groups:
                group["lr"] = cfg.lr * min(1.0, (step + 1) / cfg.warmup)
            task = cfg.seed * 10_000_000 + step * cfg.groups
            envs = [env_cls(task + g) for g in range(cfg.groups) for _ in range(cfg.group_size)]
            t0 = time.perf_counter()
            episodes = play(model, tok, envs, cfg)
            t1 = time.perf_counter()
            stats = update(model, opt, episodes, cfg)
            mean = lambda f: sum(f(e) for e in episodes) / len(episodes)
            row |= {
                "reward": mean(lambda e: e.reward),
                "solved": mean(lambda e: e.reward >= 1),
                "turns": mean(lambda e: e.turns),
                "tokens": mean(lambda e: sum(e.mask)),
                "length": mean(lambda e: len(e.ids)),
                **stats,
                "rollout_s": t1 - t0,
                "update_s": time.perf_counter() - t1,
            }
        if model.device.type == "cuda":
            row["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
        row["minutes"] = minutes = (time.perf_counter() - clock) / 60
        log_row(log, row)
        shown = [f"{k} {row[k]:.3g}" for k in SHOWN if k in row]
        print(f"step {step:4d}  " + "  ".join(shown), flush=True)
        if step < cfg.steps and ((step + 1) % cfg.save_every == 0 or step + 1 == cfg.steps):
            save(last, params, opt, step + 1, minutes, cfg)


SMOKE = Config(
    env="tiny:Digits", model="tiny", out="runs/smoke", max_len=80, max_turn_tokens=24, steps=20,
    lr=0.01, eval_every=10, eval_n=64, smoke=True,
)  # fmt: skip


def parse_args(argv: list[str]) -> Config:
    """Every field of Config is a flag."""

    def parse(defaults: Config) -> argparse.Namespace:
        p = argparse.ArgumentParser("nanoagentrl", description=__doc__)
        p.formatter_class = argparse.RawTextHelpFormatter
        for f in fields(Config):
            default = getattr(defaults, f.name)
            kind = {"action": "store_true"} if f.type == "bool" else {"type": type(default)}
            p.add_argument(f"--{f.name}", default=default, **kind)
        return p.parse_args(argv)

    args = parse(SMOKE if "--smoke" in argv else Config())
    path = os.path.join(args.out, "last.pt") if args.resume else args.load
    if path:  # a checkpoint knows its settings, so only changes have to be typed again
        saved = Config(**torch.load(path, map_location="cpu", weights_only=True)["config"])
        args = parse(replace(saved, load="", resume=False, eval_only=False, export=""))
    if min(args.groups, args.group_size, args.rollout_batch) < 1:
        raise ValueError("--groups, --group_size and --rollout_batch must be at least 1")
    if args.baseline not in ("group", "batch", "none"):
        raise ValueError(f"--baseline is group, batch or none, not {args.baseline}")
    return Config(**vars(args))


def main() -> None:
    try:
        cfg = parse_args(sys.argv[1:])
        if not (cfg.eval_only or cfg.export):
            return train(cfg)
        env_cls = load_env(cfg.env)
        model, tok, params = setup(cfg)
        if cfg.load:
            restore(cfg.load, params)
        if cfg.eval_only:
            _, episodes = evaluate(model, tok, env_cls, cfg)
            os.makedirs(cfg.out, exist_ok=True)
            path = os.path.join(cfg.out, "eval.txt")
            write_samples(path, f"held-out, {cfg.load or 'untrained'}", episodes, tok)
            print(f"all transcripts are in {path}")
        if cfg.export:
            merge_lora(model)
            model.save_pretrained(cfg.export)
            tok.save_pretrained(cfg.export)
            print(f"wrote a merged checkpoint to {cfg.export}")
    except KeyboardInterrupt:
        sys.exit("stopped. Continue from the last checkpoint with --resume and the same --out")
    except torch.cuda.OutOfMemoryError:
        sys.exit("out of GPU memory: lower --rollout_batch or --max_len, or --micro_tokens")
    except (ValueError, OSError, ImportError) as e:
        sys.exit(f"error: {str(e).strip().splitlines()[0]}")


if __name__ == "__main__":
    from nanoagentrl import main  # as a module, so that environment files share these classes

    main()
