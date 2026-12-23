# nanoagentrl

English | [中文](README.zh-CN.md)

Train a small LLM to use tools with reinforcement learning. One readable file, one 8 GB laptop GPU, one evening.

![Held-out tasks solved against minutes of training](docs/assets/learning-curve.png)

The model gets a question about a SQLite database that it has never seen. It has two tools: `schema` shows the
tables, `sql` runs a query. It looks, writes a query, reads the result or the error, tries again, and answers.

Qwen3-0.6B solves 26.2% of 500 held-out tasks before training and {{TRAINED}} after {{MINUTES}} minutes of
reinforcement learning on a laptop RTX 4060 (mean of three seeds). The test databases come from schema families that
never occur in training: no table or column name is the same, except `id` and `name`.

{{HERO_TRANSCRIPT}}

[Transcripts for every kind of question](results/transcripts.md), including the ones it still gets wrong.

## Quick start

```bash
git clone https://github.com/HuaFlower2004/nanoagentrl && cd nanoagentrl
pip install -e .
python nanoagentrl.py --smoke
```

This needs no GPU and no download. A random tiny model learns a toy task in about half a minute, with the same code
that trains Qwen3.

With an NVIDIA GPU with 8 GB you can train the real model. The first run downloads 1.5 GB of weights:

```bash
python nanoagentrl.py --steps 30          # 5 minutes: learn to chain two tools
python nanoagentrl.py --env sql_env:SQL   # {{MINUTES}} minutes: the run in the figure
python nanoagentrl.py --eval_only --load runs/sql/last.pt
```

On Windows, pip installs a torch without CUDA. Get the right command from
[pytorch.org](https://pytorch.org/get-started/locally/) first.

The 5-minute run asks questions like "What is the room of the manager of the manager of Ada?". The untrained model
sends all lookups at once, before it knows whom the second one is about, and solves only the questions without a
manager: 35 of 128. After 30 steps it looks up one person after the other and solves 128 of 128, with names it has not
seen in training ([output](results/train-staff.txt)).

If you only want the command, `pip install git+https://github.com/HuaFlower2004/nanoagentrl` installs it as
`nanoagentrl`. But the point of this repo is the file.

## What is in the file

[nanoagentrl.py](nanoagentrl.py) has {{LINES}} lines including comments, and you can read it from top to bottom. It uses torch, and
transformers for the weights, the layers and the tokenizer. There is no RL library, no LoRA library and no inference
engine behind it.

| lines | section | what happens there |
|---|---|---|
| [38-86](nanoagentrl.py#L38-L86) | Configuration | every setting; each one is also a command line flag |
| [89-157](nanoagentrl.py#L89-L157) | Environment | the class you subclass: a question, tools, a grader |
| [160-190](nanoagentrl.py#L160-L190) | Chat format | the only two places where text becomes tokens |
| [193-284](nanoagentrl.py#L193-L284) | Model | the attention function, LoRA, merging |
| [287-447](nanoagentrl.py#L287-L447) | Rollout | the KV cache, batched multi-turn episodes with tools |
| [450-550](nanoagentrl.py#L450-L550) | Update | advantages, log-probs, the loss, the gradient step |
| [553-583](nanoagentrl.py#L553-L583) | Evaluation | success rate with its interval, transcripts |
| [586-770](nanoagentrl.py#L586-L770) | Training loop | logging, checkpoints, resuming, the command line |

Environments live in their own files: [staff_env.py](staff_env.py) for the quick start, [sql_env.py](sql_env.py), and
[calculator.py](calculator.py). Your own takes about 30 lines, [here is how](docs/your-own-environment.md).

The docs explain the rest:

- [Walkthrough](docs/walkthrough.md): the file section by section, with the math and our measurements.
- [15 interview questions](docs/interview.md) that this repo lets you answer, each with the lines that do it.
- [What went wrong](docs/what-went-wrong.md): the failures on the way, how we found the reason, and what fixed them.

## How it works

```
        questions            8 questions, each attempted 8 times
            |
   +--> rollout              64 episodes in one batch, one KV cache from the first token to the last.
   |        |                Rows that call a tool go on with its output, the others keep writing
   |     reward              1 if the answer is right, 0 if not
   |        |
   |    advantage            reward minus the mean reward of the 8 attempts at the same question
   |        |
   +---- update              raise the log-probs of the tokens in better attempts, lower the others (GRPO)
```

The parts that are easy to get wrong, and where they are:

- **Train on the tokens that were sampled.** A finished turn is never turned into text and tokenized again. With Qwen3 that
  would change every episode ([measured](docs/walkthrough.md#3-text-becomes-tokens-in-two-places)). Only new tool output is encoded:
  [`def observation_tokens`](nanoagentrl.py#L174).
- **Only sampled tokens are in the loss.** The prompt and the tool output are not the model's work:
  [`def loss_mask`](nanoagentrl.py#L481).
- **All rows move in lock step.** In each slot of the cache a row has a known token or samples one. So there is no left padding, and no
  row waits while another one reads a tool result: [`def rollout`](nanoagentrl.py#L374).
- **The baseline is the group.** Only attempts at the same question are compared: [`def advantages`](nanoagentrl.py#L453).
- **The loss is divided by the tokens of the whole step**, so splitting the batch to save memory does not change the gradient:
  [`loss = -gain.sum() / n_tokens`](nanoagentrl.py#L528).

The tests check this on a CPU with a random two-layer model. Among other things: the log-probs of the rollout equal
those of the update, a batch gives the same tokens as single episodes, the gradient equals that of a naive
implementation, and a resumed run ends in the same state as one that never stopped.

## Results

[experiments/run_all.sh](experiments/run_all.sh) has the command of every run on this page, about {{HOURS}} hours on a
laptop RTX 4060. The logs are in [results/](results).

### Before and after

{{RESULT_TABLE}}

{{RESULT_TEXT}}

![Success rate by kind of question](docs/assets/by-question.png)

### Ablations

{{ABLATION_TABLE}}

{{ABLATION_TEXT}}

![Ablations](docs/assets/ablations.png)

### Time and memory

{{BUDGET}}

## Hardware

{{HARDWARE}}

## Compared with other projects

If you want to train large models or many of them, use one of the frameworks at the end of the list. This repo is for
understanding what they do.

| project | multi-turn tool use | trains | stated hardware |
|---|---|---|---|
| nanoagentrl | yes | LoRA on Qwen3-0.6B, one file | one 8 GB laptop GPU |
| [minimind](https://github.com/jingyaogong/minimind) | yes, one episode at a time | its own 64M model through all stages, from pretraining to agent RL with a reward model | one RTX 3090 |
| [nanochat](https://github.com/karpathy/nanochat) | a calculator inside the generation | its own model from scratch, then REINFORCE on GSM8K | a node with 8 H100, or one GPU and 8 times the wait |
| [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero) | no | Qwen2.5-3B on a countdown game, without transformers | 48 GB, 24 GB with offloading |
| [nano-aha-moment](https://github.com/McGill-NLP/nano-aha-moment) | no | all weights of a 3B model on a countdown game, one notebook | 80 GB |
| [simple_GRPO](https://github.com/lsdefine/simple_GRPO) | no | Qwen2.5-3B and 7B on GSM8K, sampling and training in separate processes | two GPUs |
| [Search-R1](https://github.com/PeterGriffinJin/Search-R1), [RAGEN](https://github.com/RAGEN-AI/RAGEN), [verl-agent](https://github.com/langfengQ/verl-agent) | yes | larger models on search engines, games and web shops | verl-agent: 7B on two H100 |

## Limitations

- **The tasks are generated.** Ten kinds of questions, twelve families of schemas. The test families are new to the
  model, the kinds of questions are not. This is no general text-to-SQL model, and we did not test it on a public
  benchmark.
{{LIMIT_MONTH}}
- **Small samples.** Three seeds for the headline, one or two for the ablations. A few points between two ablations are
  noise.
- **One GPU, one process, short episodes.** Sampling waits for training and the other way round. An episode has at most
  704 tokens by default. The cache grows with rows times length, so long contexts do not fit.
- **Tested with Qwen3-0.6B only**, with thinking switched off during training. Other models may work if transformers has
  them, their layers have the usual names and their chat template knows tools.
- **NVIDIA only** for real training. The speed depends on CUDA graphs. Apple and AMD GPUs are not measured.
- The reward is a program that knows the answer. There is no reward model, and no task without a checkable answer.

## Contributing

Bug reports with a failing test are the most useful thing. [CONTRIBUTING.md](CONTRIBUTING.md) has the commands. New features should
make the file shorter or clearer.

MIT license. The weights of Qwen3-0.6B are Apache-2.0 and are downloaded from Hugging Face.
