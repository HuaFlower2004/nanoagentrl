# 15 questions this repo lets you answer

[English](interview.md) | [中文](interview.zh-CN.md)

Each answer points at the lines that do it, and at a number we measured where there is one. Try to
answer first, then read the lines.

### 1. Which tokens of a multi-turn episode get a gradient, and why?

Only the tokens that the model sampled. The probability of an episode is a product over its tokens.
The factors of the prompt and of the tool output do not depend on the parameters, so they vanish from
the gradient of the log. Masking them is what the policy gradient says.

Code: [`e.mask.append(1)`](../nanoagentrl.py#L422), [`def loss_mask`](../nanoagentrl.py#L476).
Measured: with tool output in the loss, two runs of 60 steps ended at 49.4% and 1.0% instead of 73.4% and 54.2%. The
model learns to write the tool output itself: it invents a query result and answers from it
([example](../results/invented-tool-output.txt)).

### 2. Why must a finished turn never be tokenized again?

Because the update needs the log-probs of the sequence that was sampled. Decode and encode is not the
identity, and the chat template of Qwen3 drops the empty think block of earlier turns. Both change the
tokens, and the log-probs of other tokens belong to another episode.

Code: [`def observation_tokens`](../nanoagentrl.py#L174) encodes only what is new.
Measured ([retokenize.py](../experiments/retokenize.py)): the template changed 248 of 248 episodes. The
log-probs then differ from the rollout by 0.75 on average, instead of 0.009.

### 3. How do you generate a batch in which every row calls tools at a different time?

All rows move through the cache in lock step. In each slot a row has a known token (question, tool
output) or samples one. No row waits for another, and there is no padding on the left, so there is no
padding mask and all rows share the position ids.

Code: [`def rollout`](../nanoagentrl.py#L369), the decision is in
[`if not e.done and len(e.ids) == t:`](../nanoagentrl.py#L397).
Test: a batch gives the same tokens as each episode alone ([test_rollout.py](../tests/test_rollout.py)).

### 4. Then where does padding occur, and why is there no attention mask for it?

In the update. Finished episodes have different lengths and are padded on the right. Attention is
causal, a token only sees tokens to its left, so it never sees the padding. The outputs at the padding
positions are not used.

Code: [`def attention`](../nanoagentrl.py#L196), the case `mask is None`;
[`pad = lambda xs`](../nanoagentrl.py#L510).

### 5. What is the advantage in GRPO, and what does the group do?

The reward minus the mean reward of all attempts at the same question. The group replaces the value
network of PPO: it estimates how hard the question is. Without a baseline every solved episode pushes its
tokens up, also when the question was easy, and failed attempts give no signal.

Code: [`def advantages`](../nanoagentrl.py#L448). Measured: our runs do not show the
difference. Without a baseline two seeds reached 65.6% and 59.8% after 60 steps, with it 73.4% and 54.2%. That is less than
the distance between two seeds. The theory says less noise, not another optimum.

### 6. What happens to a group in which all attempts get the same reward?

All its advantages are 0, so it has no gradient. We skip its backward pass but count its tokens in the
denominator: fewer informative questions should give a smaller step. In our runs this is the normal
case: 61% to 68% of the groups in the first 20 steps, 93% to 96% in the last 20.

Code: [`live = [`](../nanoagentrl.py#L499), logged as [`"dead_groups": dead`](../nanoagentrl.py#L545).

### 7. Do you normalize the loss by tokens or by sequences?

By the number of sampled tokens in the whole step. Per sequence, a token in a short answer weighs more
than a token in a long one, so long wrong answers are punished less and the model learns to write them. Per
micro-batch, the gradient would depend on how the batch was cut to fit into memory.

Code: [`loss = -gain.sum() / n_tokens`](../nanoagentrl.py#L523). Test: the gradient of many
micro-batches equals the gradient of one batch ([test_update.py](../tests/test_update.py)).

### 8. What are the probability ratio and the clip good for?

In the first optimizer step on a batch the ratio is 1, and the gradient is the plain policy gradient. The
clip acts only when a batch is used again: it stops tokens whose probability has already changed by more
than 20%. The ratio is also the best test of the plumbing. If it is not 1 in the first step, the rollout
and the update disagree about tokens, positions, masks or temperature.

Code: [`ratio = (logp - old_logp).exp()`](../nanoagentrl.py#L519), logged as
[`sums["ratio_err"]`](../nanoagentrl.py#L537). Measured: the mean of |ratio - 1| is 0.005 to 0.009
in the three runs. That is the rounding of bf16.

### 9. Do you need the KL penalty of the original GRPO?

It keeps the policy near the original model. DAPO trains without it. Here it is off by default. If you
turn it on, the reference costs no memory: it is the same model with LoRA switched off.

Code: [`if cfg.kl_coef > 0:`](../nanoagentrl.py#L524).

### 10. Which details of LoRA matter?

$B$ starts at zero so that training starts at the original model. $A$ and $B$ are float32, because bf16
would round small updates away. The size of $A$ sets how much an update of $B$ changes the output.

Code: [`class LoRA`](../nanoagentrl.py#L220). Measured: with entries of $A$ 20 times too large, the policy
was dead after one step ([what-went-wrong.md](what-went-wrong.md)). The rank matters less: after 60 steps
two seeds with rank 2 reached 62.6% and 64.0%, with rank 8 73.4% and 54.2%, which is no clear difference.

### 11. How do you choose the learning rate?

Measure how far one step moves the policy before you start a long run. On our batch one step moves the policy by a KL of 0.003 with
a learning rate of 1e-4, by 0.11 with 3e-4 and by 0.55 with 1e-3 ([output](../results/lr_probe.txt)). We use 1e-4. Clipping the
gradient norm does not protect you: Adam divides by the size of the gradient, so a step has the same
size after clipping.

Code: [lr_probe.py](../experiments/lr_probe.py).

### 12. What limits the memory?

While sampling, the cache: 112 KB per token and row, so 4.8 GB for 64 rows of 704 tokens, next to 1.1 GB of weights. While
training, the activations: gradient checkpointing and at most 4096 tokens per backward pass keep the peak at 1.8 GB. The logits would
be next, with 0.6 MB per position, so only the sampled positions get them ([output](../results/bench.txt)).

Code: [`def token_logps`](../nanoagentrl.py#L458), [`set_per_process_memory_fraction`](../nanoagentrl.py#L633).

### 13. What limits the speed?

Starting GPU work, not doing it. One decoding step starts 2964 kernels. Started from Python one by one this takes about 240 ms, for 1
row as for 64. Recorded once as a CUDA graph and replayed, it takes 13 ms for 1 row and 24 ms for 64.

Code: [`def feed`](../nanoagentrl.py#L327). Measured: [bench.py](../experiments/bench.py).

### 14. What if the untrained model never solves a task?

Then every advantage is 0 and nothing is learned, however long you train. RL needs a first success. We had
this problem: with a single `sql` tool the untrained model solved 9 of 500 tasks. With a second tool that shows the
schema it solved 131, and training worked at once ([what-went-wrong.md](what-went-wrong.md)).

A run can also lose what it had. The untrained model solves "Which book has the highest number of pages?" in 20 of 512 sampled
attempts. One of our seeds settled on a wrong answer and solves it in 0 of 512 after training
([output](../results/exploration.txt)).

Code: the two tools of [`class SQL`](../sql_env.py#L291).

### 15. How do you know that the model learned the task and did not find a trick?

Four checks. The test databases come from other schema families, with other table and column names. The
answer key comes from Python, not from the reference query, and a test compares the two. Constant answers and
simple shortcuts are tried against the tasks in the tests; this is how we found a leak. And we read the
transcripts. In all 1132 test tasks that our three trained models solved, the
answer was in the output of the last query ([counts](../results/behavior.txt)).

Code: [`def score`](../sql_env.py#L467), [test_sql_env.py](../tests/test_sql_env.py).

### And the question to ask back

"Is that difference larger than the noise?" With 128 tasks a success rate has a 95% interval of about 8 points
up and down ([`def wilson`](../nanoagentrl.py#L551)), and another seed gives another curve. Our three seeds
ended at 82.6%, 62.8% and 81.0% with the same code and settings.
