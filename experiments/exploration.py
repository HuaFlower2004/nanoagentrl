"""
Can a policy still find the solution of a question by chance? If none of its attempts is right, all
rewards are equal, and training cannot teach it.

    python experiments/exploration.py runs/sql-seed0/last.pt runs/sql-seed1/last.pt

Samples 16 attempts at each of 32 training questions of two kinds, like training does, with the
untrained model and with every checkpoint. Needs a GPU, about three minutes for each of them.
"""

import sys
from itertools import count, islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
import torch

import nanoagentrl as nano
from sql_env import SQL

QUESTIONS, ATTEMPTS = 32, 16


def main() -> None:
    cfg = nano.Config(env="sql_env:SQL")
    model, tok, params = nano.setup(cfg)
    for path in ("", *sys.argv[1:]):
        if path:
            nano.restore(path, params)
        print(f"\n{path or 'untrained'}")
        torch.manual_seed(0)
        for kind in ("largest", "busiest"):
            # Seeds of tasks that no training run uses.
            seeds = islice((i for i in count(10**9) if SQL(i).tag == kind), QUESTIONS)
            envs = [SQL(i) for i in seeds for _ in range(ATTEMPTS)]
            rewards = torch.tensor([e.reward for e in nano.play(model, tok, envs, cfg)])
            hit = rewards.view(QUESTIONS, ATTEMPTS).any(1).sum()
            print(
                f"  {kind:8} {int(rewards.sum()):4} of {len(envs)} attempts solved, "
                f"{hit:2} of {QUESTIONS} questions at least once",
                flush=True,
            )


if __name__ == "__main__":
    main()
