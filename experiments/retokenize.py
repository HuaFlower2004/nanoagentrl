"""
What if we stored the episode as messages, and tokenized them again for training?

    python experiments/retokenize.py            needs a GPU, about a minute

Plays episodes with the real model. Then builds the training sequence twice: from the tokens as they
were sampled, which is what nanoagentrl.py does, and from the text of the conversation through the
chat template, which is what many trainers do. Counts the episodes where the two differ, and
compares the log-probs of the sampled tokens with the log-probs recorded during the rollout.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
import nanoagentrl as nano
from sql_env import SQL


def turns(e: nano.Episode) -> list[tuple[int, int]]:
    """(start, end) of every turn the model sampled."""
    edges = [i for i in range(1, len(e.ids) + 1) if [*e.mask, 0][i] != e.mask[i - 1]]
    return list(zip(edges[::2], edges[1::2]))


def from_messages(tok, e: nano.Episode) -> list[int]:
    """The conversation as text, rendered by the chat template and tokenized again."""
    messages = e.env.messages()
    ends = [end for _, end in turns(e)]
    starts = [start for start, _ in turns(e)]
    for i, (start, end) in enumerate(turns(e)):
        messages.append({"role": "assistant", "content": tok.decode(e.ids[start : end - 1])})
        if i + 1 < len(ends):
            between = tok.decode(e.ids[end : starts[i + 1]])
            for part in between.split("<tool_response>\n")[1:]:
                messages.append({"role": "tool", "content": part.split("\n</tool_response>")[0]})
    text = tok.apply_chat_template(
        messages, tools=e.env.tools, enable_thinking=False, tokenize=False
    ).removesuffix("\n")
    return tok.encode(text, add_special_tokens=False)


def find(needle: list[int], hay: list[int], start: int) -> int:
    n = len(needle)
    return next((i for i in range(start, len(hay) - n + 1) if hay[i : i + n] == needle), -1)


@torch.no_grad()
def logps(model, ids: list[int], cols: list[int]) -> torch.Tensor:
    ids, cols = (torch.tensor(x, device=model.device) for x in (ids, cols))
    logp, _ = nano.token_logps(model, ids[None], torch.zeros_like(cols), cols, 1.0)
    return logp.cpu()


def main() -> None:
    cfg = nano.Config(max_len=704)
    model, tok, _ = nano.setup(cfg)
    torch.manual_seed(0)
    episodes = nano.play(model, tok, [SQL(s) for s in range(256)], cfg)
    episodes = [e for e in episodes if e.done and e.ids[-1] == tok.eos_token_id]

    changed_text = changed_episode = lost_turns = n_turns = 0
    ours, theirs = [], []
    for e in episodes:
        for start, end in turns(e):
            n_turns += 1
            again = tok.encode(tok.decode(e.ids[start:end]), add_special_tokens=False)
            changed_text += again != e.ids[start:end]
        rendered = from_messages(tok, e)
        changed_episode += rendered != e.ids
        recorded = [e.logp[i] for i in range(len(e.ids)) if e.mask[i]]
        ours.append(logps(model, e.ids, [i for i in range(len(e.ids)) if e.mask[i]]))
        ours[-1] = (ours[-1] - torch.tensor(recorded)).abs()
        at = e.prompt - 8
        for start, end in turns(e):
            i = find(e.ids[start:end], rendered, at)
            if i < 0:
                lost_turns += 1
                continue
            at = i + end - start
            then = torch.tensor(e.logp[start:end])
            theirs.append((logps(model, rendered, list(range(i, at))) - then).abs())
    ours, theirs = torch.cat(ours), torch.cat(theirs)
    n = len(episodes)
    print(f"{n} finished episodes, {n_turns} sampled turns, {len(ours)} sampled tokens")
    print(f"turns that decode + encode changes: {changed_text} = {changed_text / n_turns:.2%}")
    print(f"episodes that the chat template changes: {changed_episode} = {changed_episode / n:.1%}")
    print(f"turns whose tokens are not in the rendered conversation: {lost_turns}")
    for name, d in (("sampled tokens", ours), ("rendered messages", theirs)):
        print(
            f"training on {name:17}  |log-prob - log-prob in the rollout|: mean {d.mean():.4f}, "
            f"over 0.1: {(d > 0.1).float().mean():.1%}, over 1: {(d > 1).float().mean():.2%}, "
            f"max {d.max():.1f}"
        )


if __name__ == "__main__":
    main()
