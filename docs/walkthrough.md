# Walkthrough

[English](walkthrough.md) | [中文](walkthrough.zh-CN.md)

This page goes through [nanoagentrl.py](../nanoagentrl.py) from top to bottom. It explains the ideas
that the code alone does not show, with a little math and with the numbers we measured. Links lead
to the exact line.

## 1. An episode is one sequence of tokens

The model reads a question and writes a turn. If the turn contains a tool call, the tool runs, its
output is added to the text, and the model writes the next turn. A turn without a tool call is the
answer. It ends the episode and gets a reward: 1 if it is right, 0 if not.

For the model all of this is one sequence:

```
tokens   question | turn 1 | tool output | turn 2 | tool output | answer
mask     0 0 0 0    1 1 1    0 0 0 0 0     1 1 1    0 0 0 0 0     1 1 1
```

The probability of an episode is a product with one factor per token. A sampled token contributes
the policy, $\pi_\theta(x_t \mid x_{<t})$. A token of a tool output contributes the probability that
the tool returns it, and that does not depend on $\theta$. So when we maximize the expected reward
$J(\theta) = E[R]$, only the sampled tokens appear in the gradient:

$$\nabla J = E\Big[ (R - b) \sum_{t:\ \text{mask}_t = 1} \nabla \log \pi_\theta(x_t \mid x_{<t}) \Big]$$

$b$ is a baseline, any number that does not depend on what this episode did. It leaves the
expectation unchanged and reduces the noise.

The whole program computes this one formula: roll out episodes, grade them, subtract a baseline,
take a gradient step.

## 2. The environment

[`Env`](../nanoagentrl.py#L103) is what you write for your own task: a question, a list of tools,
`call` to run a tool and `score` to grade the answer.
[`def step`](../nanoagentrl.py#L127) sits in between. It looks for `<tool_call>` blocks in a finished
turn. If there are none, the turn is the answer.

[`def _run`](../nanoagentrl.py#L135) turns every mistake into text: broken JSON, an unknown tool, an
exception in your code. The model reads the error and can try again. That is part of what it learns.

The smallest example is [staff_env.py](../staff_env.py), which has [its own page](your-own-environment.md). The largest
is [sql_env.py](../sql_env.py).

The seed decides everything about a task, so any task can be built again, and `split` separates
training tasks from test tasks. In the SQL environment the two splits use different schema families:
no table and no column of a test database occurs in training, except `id` and `name`.

## 3. Text becomes tokens in two places

[`prompt_tokens`](../nanoagentrl.py#L163) renders the question and the tool descriptions with the chat
template of the model. [`observation_tokens`](../nanoagentrl.py#L174) produces what comes between two
turns: the end of the assistant message, the tool output, and the start of the next turn.

The turns of the model itself never become text and tokens again. We keep the ids that were sampled.
Many trainers store the conversation as messages and tokenize it again for the update. Two things go
wrong then, and [retokenize.py](../experiments/retokenize.py) measures them on 248 episodes with
14,964 sampled tokens:

- Decoding and encoding is not the identity. 24 of 750 turns (3.2%) came back with other ids,
  because the model does not always split a word the way the tokenizer does.
- The chat template of Qwen3 rewrites history. With thinking switched off, every turn starts with
  an empty `<think></think>` block, and the template removes it from all turns but the last. This
  changes every episode that has a tool call.

The update then computes log-probs for a sequence that the model never saw:

| the training sequence comes from | mean difference to the log-prob in the rollout | tokens that differ by more than 1 |
|---|---|---|
| the recorded tokens (this repo) | 0.009 | 0.00% |
| the messages, through the chat template | 0.749 | 7.18% |

The 0.009 is the rounding of bf16: the rollout computes one token at a time with a cache, the update
computes whole sequences. In float32 the two agree to 2e-5
([test_rollout.py](../tests/test_rollout.py)).

## 4. Attention

transformers provides the weights, the layers and the tokenizer. We replace the attention function,
because decoding was too slow without that. [`def attention`](../nanoagentrl.py#L196) has two cases.

**Training** gets no mask. Sequences in a batch are padded on the right, and causal attention never
looks to the right, so the padding cannot influence a real token. Position ids are 0, 1, 2, ... for
every row, also without a mask.

**Decoding** reads a cache with fixed slots, and gets a mask that hides the slots that are not
written yet. Qwen3 has 16 query heads and 8 key/value heads, so two query heads share one key/value
head. The usual implementation copies keys and values for every query head. For a single new token we
do it the other way round: two query heads look at one key/value head as if they were two query
positions, and the cache is read in place.

| attention of all 28 layers for one decoding step, 32 rows | 400 tokens in the cache | 800 tokens |
|---|---|---|
| PyTorch with `enable_gqa=True` | 147 ms | 266 ms |
| keys and values copied for every query head | 46 ms | 65 ms |
| this repo | 23 ms | 19 ms |

The first row is that slow because the Windows build of PyTorch has no flash attention.

## 5. LoRA

[`class LoRA`](../nanoagentrl.py#L220) wraps a linear layer:

$$y = W x + \tfrac{\alpha}{r}\, B A x$$

$W$ stays frozen in bf16. $A$ and $B$ have rank $r = 8$ and are the only things we train: 5.05
million numbers instead of 596 million. Three details matter:

- **$B$ starts at zero**, so training starts exactly at the original model. A test checks it.
- **$A$ and $B$ are float32.** The learning rate is 1e-4, and bf16 has 8 significant bits. A weight
  of 0.05 has neighbors that are 0.0002 away, so an update of 0.0001 would be rounded away.
- **The size of $A$ at the start sets the real learning rate.** The first gradient reaches only $B$,
  and what an update of $B$ does to the output is proportional to $A$. We first used entries of size
  $1/\sqrt{r} = 0.35$. One step with them destroyed the policy
  ([what-went-wrong.md](what-went-wrong.md)). The usual size is $1/\sqrt{3 \cdot \text{inputs}} = 0.018$.

[`merge_lora`](../nanoagentrl.py#L266) adds $\tfrac{\alpha}{r} B A$ to $W$ and gives back a normal
model. `--export` uses it, so that you can serve the result with any engine.

## 6. The rollout

Episodes differ in length. One calls a tool while the next is in the middle of a query and a third
is already finished. [`def rollout`](../nanoagentrl.py#L369) handles this with one rule: **all rows move
through the cache in lock step, one slot per step.** In every slot a row has either a known token,
from its question or from a tool, or it samples one.

```
slot   0         1         2         3         4
       0123456789012345678901234567890123456789012345678
row 0  question.....sssss[tool output....]ssssE
row 1  a longer question...ssssssss[tool output]sssE
row 2  question...ssss[tool output of another size]ssssE          s sampled, E end of turn
```

This has three consequences:

- There is no padding on the left, so there is no padding mask, and all rows have the same position
  ids. Most of the usual bugs of batched generation cannot happen.
- Nothing is computed twice. After a tool call the cache stays, and the row goes on with the tokens of
  the tool output. A loop around `model.generate` would read the whole conversation again for
  every turn.
- Reading is as slow as writing, one token per step. If all rows know the next 8 tokens or more, for
  example the schema they all asked for first, these tokens go through the model in one pass.

The system prompt and the tool descriptions are the same in all rows. They are computed once and
copied ([`same = [`](../nanoagentrl.py#L386)). When half of the rows are done, their cache is dropped
([`engine.keep(`](../nanoagentrl.py#L404)).

[`def extend`](../nanoagentrl.py#L419) adds a sampled token. If it is the end-of-turn token, the
environment runs, and the tokens of the tool output go into the list of the episode. The list may
then be ahead of the cache, which catches up in the next steps.

We sample from the plain softmax. Top-k and top-p would sample from a different distribution than
the one whose log-prob enters the loss.

### Why there is a CUDA graph

[`class Engine`](../nanoagentrl.py#L290) owns the cache. A decoding step of this model starts 2964
small GPU programs (kernels). Starting them from Python takes longer than running them:

| one decoding step | started one by one | recorded and replayed |
|---|---|---|
| 1 row | 233 ms | 13 ms |
| 16 rows | 249 ms | 17 ms |
| 64 rows | 250 ms | 24 ms |

A CUDA graph records the launches once and replays them as one unit. The recording needs fixed
shapes. So a step always reads a window of the cache whose size is a multiple of 64, and a mask hides the
slots that are not written yet. The logits are the same bit for bit
([test_gpu.py](../tests/test_gpu.py)).

## 7. The advantage

The baseline for an episode is the mean reward of all attempts at the same question
([`def advantages`](../nanoagentrl.py#L448)):

$$A_i = R_i - \frac{1}{m}\sum_{j=1}^{m} R_j$$

With 8 attempts and rewards 1 0 0 0 0 0 0 0 the good attempt gets +0.875 and the others get -0.125
each. How hard a question is cancels out, because only attempts at the same question are compared.
This is the core of GRPO. PPO would train a second network to estimate the baseline.

If all attempts get the same reward, all advantages are 0 and the question teaches nothing. These are
the `dead_groups` in the log. In our three
runs they are 61% to 68% of all groups in the first 20 steps and 93% to 96% in the last 20. There are two kinds, and both are normal: questions that
the model always solves and questions that it never solves. The second kind is the limit of this
method. RL makes good behavior more frequent. It cannot start from a behavior that never occurs.

The original GRPO also divides by the standard deviation of the group. This gives more weight to
questions where nearly all attempts agree, and [Dr. GRPO](https://arxiv.org/abs/2503.20783) shows
that it adds a bias. We leave it out. `--std_norm` turns it on.

## 8. The loss

[`def update`](../nanoagentrl.py#L491) computes the log-probs of the sampled tokens again, this time
with gradients, and minimizes

$$L = -\frac{1}{N} \sum_t \min\big(\rho_t A,\ \text{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon)\, A\big),
\qquad \rho_t = \frac{\pi_\theta(x_t \mid x_{<t})}{\pi_{\text{old}}(x_t \mid x_{<t})}$$

**The ratio.** In the first gradient step the policy is still the one that sampled, so $\rho_t = 1$ and
the gradient is $-\frac{1}{N} \sum_t A \nabla \log \pi_\theta(x_t \mid x_{<t})$: exactly the formula from
section 1. `ratio_err` in the log is the mean of $|\rho_t - 1|$. It should be near zero in the first
epoch, and if it is not, the rollout and the update disagree about something. It is the first number
to look at when training fails.

**The clip** only matters if we reuse a batch for several optimizer steps (`--epochs 2`). Then it
stops tokens whose probability has already changed by more than 20%.

**The normalization.** $N$ is the number of sampled tokens in the whole step. There are three
choices, and two are wrong:

- *Tokens of the micro-batch.* The batch is split to fit into memory. If every part is divided by its
  own number of tokens, the gradient depends on how we split. A test compares the gradient of many
  small parts with that of one large batch.
- *Tokens of each episode, then the mean over episodes.* A token in a short episode then weighs more
  than a token in a long one. Dr. GRPO points out what this does: wrong answers are punished less if
  they are long, so the model learns to be long when it is wrong.
- *Tokens of the step.* Every sampled token has the same weight.

**KL.** `--kl_coef` adds a penalty for moving away from the original model. We get the original model
for free by switching LoRA off. DAPO leaves the penalty out, and so do we by default.

**Memory.** The vocabulary has 151,936 tokens, so logits in float32 take 0.6 MB per position.
[`def token_logps`](../nanoagentrl.py#L458) sends only the positions of sampled tokens through the output
layer, in chunks of 256, and recomputes each chunk in the backward pass. The rest of the memory is
saved by gradient checkpointing in the layers.

| gradient checkpointing | tokens per backward pass | speed | peak memory |
|---|---|---|---|
| on | 4096 (default) | 3285 tokens/s | 1.84 GB |
| on | 16384 | 2867 tokens/s | 3.23 GB |
| off | 2048 | 3044 tokens/s | 5.13 GB |
| off | 4096 | | out of memory |

All these numbers come from [bench.py](../experiments/bench.py) ([output](../results/bench.txt)), measured while other programs kept the
CPU busy.

## 9. Evaluation

[`def evaluate`](../nanoagentrl.py#L558) plays the first `eval_n` tasks of the test split with greedy
decoding. They are the same tasks every time. [`def wilson`](../nanoagentrl.py#L551) gives the 95%
interval: with 128 tasks it is about 8 points up and down. So 60% and 65% on 128 tasks may well be the
same model.

`samples.txt` gets four transcripts per evaluation. Read them. A curve cannot tell you that the model
found a way to get the reward without doing the task.

## 10. The training loop

[`def train`](../nanoagentrl.py#L647) repeats rollout, update, log. Everything random in a step is
derived from the seed and the number of the step ([`torch.manual_seed(cfg.seed * 1_000_003 + step)`](../nanoagentrl.py#L673)).
So a run that was stopped and resumed gives the same result as one that was not, and the checkpoint
only needs the LoRA weights, the optimizer state and the step. A test checks this on the CPU.

On the GPU the first step repeats exactly and the next ones do not. Kernels round in a different order, one sampled token
changes, and the runs drift apart. The quick start, run twice with the same seed, solved 128 and 101 of 128 tasks after 30 steps, and all
of them in both runs after 60 ([first](../results/train-staff.txt), [second](../results/train-staff-again.txt)).

## What a large trainer does differently

This program samples, waits, updates and waits again. With one GPU there is nothing better to do. With
many, sampling and training run at the same time on different machines, and new weights are sent to
the samplers. Rows that finish are replaced at once by new ones (continuous batching), where we keep
computing until half of the batch is done. The loss, the mask, the advantage and the rule about
tokens stay the same.
