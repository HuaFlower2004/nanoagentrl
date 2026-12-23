"""
How far does one optimizer step move the policy? Run this before a long run with new settings.

    python experiments/lr_probe.py            needs a GPU, about two minutes

Plays one batch of episodes, then takes the first steps on this same batch with several learning
rates, each time from the untrained model. KL is estimated on the tokens of the episodes.
"""

import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
import nanoagentrl as nano
from sql_env import SQL


@torch.no_grad()
def logps(model, episodes: list[nano.Episode]) -> torch.Tensor:
    found = []
    for batch in nano.microbatches(episodes, 4096):
        width = len(batch[0].ids)
        pad = lambda xs: torch.tensor([x + [0] * (width - len(x)) for x in xs], device="cuda")
        row, col = pad([e.mask for e in batch]).nonzero(as_tuple=True)
        found.append(nano.token_logps(model, pad([e.ids for e in batch]), row, col, 1.0)[0])
    return torch.cat(found)


def main() -> None:
    cfg = nano.Config(groups=16, max_len=704)
    model, tok, params = nano.setup(cfg)
    start = [p.detach().clone() for p in params]
    torch.manual_seed(1)
    episodes = nano.play(model, tok, [SQL(g) for g in range(16) for _ in range(8)], cfg)
    before = logps(model, episodes)
    for lr in (3e-5, 1e-4, 3e-4, 1e-3):
        with torch.no_grad():
            for p, p0 in zip(params, start):
                p.copy_(p0)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        line = []
        for _ in range(3):
            stats = nano.update(model, opt, episodes, replace(cfg, lr=lr))
            change = logps(model, episodes) - before
            line.append(f"{(change.exp() - 1 - change).mean().item():.4f}")
        print(
            f"lr {lr:.0e}  KL after 1, 2, 3 steps: {', '.join(line)}  "
            f"largest change of a log-prob {change.abs().max().item():.1f}  "
            f"gradient norm {stats['grad_norm']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
