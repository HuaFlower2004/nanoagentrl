# What went wrong

[English](what-went-wrong.md) | [中文](what-went-wrong.zh-CN.md)

Everything on this page happened while this repo was built. The logs of the failed runs are in
[results/pilots](../results/pilots), with the commit each one ran on.

## 1. One gradient step destroyed the policy

**Symptom.** In step 2 of the first real run a few episodes were solved, and the first gradient step was taken.
From step 3 on every reward was 0. The transcripts showed why: the model answered every question with `</think>`
and nothing else ([log](../results/pilots/1-dead-policy.csv)).

A run cannot recover from this. If all rewards are 0, all advantages are 0, and so is the gradient. `dead_groups` in the
log stayed at 1 until we stopped the run.

**First guess, wrong.** An exploding gradient. The gradient norm was 1.8 and was clipped to 1. But Adam divides by the
size of the gradient, so clipping hardly changes the step.

**Diagnosis.** Take steps on one fixed batch and measure how far the policy moves
([lr_probe.py](../experiments/lr_probe.py), [output](../results/lr_probe.txt)):

| learning rate | KL after 1 step | after 3 steps | largest change of a log-prob |
|---|---|---|---|
| 3e-5 | 0.0005 | 0.0015 | 1.2 |
| **1e-4** | 0.0032 | 0.0137 | 4.2 |
| 3e-4 | 0.1078 | 0.1126 | 15.8 |
| 1e-3 | 0.5492 | 0.5792 | 22.5 |

The run had used 5e-4, which is too much. The initialization made it worse. The first update of LoRA reaches only $B$, and
what $B$ does to the output is proportional to $A$. We had drawn $A$ with a standard deviation of $1/\sqrt{r} = 0.35$. The usual
value, $1/\sqrt{3 \cdot 1024} = 0.018$, is 20 times smaller. The table was made after the fix.

**Fix.** The usual initialization, and a learning rate of 1e-4. A [test](../tests/test_model.py) now measures the size of the
first step. (Commit 98eb29a.)

## 2. The model could not use the tool we gave it

**Symptom.** The untrained model solved 9 of 500 SQL tasks, and training on them went badly: in most steps not a single
episode was solved.

There was one tool, `sql`, and the system prompt said: always start with `SELECT name, sql FROM sqlite_master`. We tried
about ten wordings of the prompt and added easier questions.

**Diagnosis.** We should have read transcripts first. The model did query `sqlite_master`, but in 159 of the 500 episodes it took
that table for the data:

```
How many ships are there?
> sql SELECT COUNT(*) FROM sqlite_master
    3
> 3
```

**Fix.** A second tool, `schema`, that shows the tables. At the same time the tasks became a little harder (see 3). The model
now calls `schema` first in 500 of 500 episodes, queries a real table in 468, and solves 131 without any training. The
next run learned from the first step. (Commit 9148399.)

Before you change the algorithm, read twenty transcripts. An agent that never gets a reward learns nothing, and the interface of
the tools decides whether it ever does.

## 3. It learned to guess instead of looking

**Symptom.** With the single `sql` tool, one run went from 1.6% to 10.2% in 20 steps and then stood still
([log](../results/pilots/2-guessing.csv)). The transcripts showed the same query over and over:

```
> sql SELECT * FROM movies
    Error: no such table: movies
> sql SELECT * FROM movies WHERE age_rating = 'M'
    Error: no such table: movies
```

**Diagnosis.** In a third of our databases the table did have the obvious name. There, an attempt that guessed got the reward. An
attempt at the same question that looked at the schema first often got lost later and failed. So within a group looking was
worse than guessing, and the policy gradient did what it is supposed to do.

**Fix.** No table has the obvious name any more ([test](../tests/test_sql_env.py)). If a shortcut pays in some of your tasks, the
model takes it in all of them.

## 4. The wording of the prompt mattered more than any hyperparameter

Three system prompts that say the same thing, for the same untrained model on the same 200 held-out tasks
([prompts.py](../experiments/prompts.py), [output](../results/prompts.txt)):

| system prompt | solved | answered without any tool call |
|---|---|---|
| "... First look at its tables with the schema tool. Then write a query that computes the answer ..." | 49 of 200 | 0 |
| "... Use the schema tool to see its tables, then the sql tool to compute the answer ..." | 0 of 200 | 164 |
| "... Call schema first ... Then call sql with a query that computes the answer ..." | 6 of 200 | 53 |

So a baseline is only as good as its prompt. Solved examples in the prompt can also hurt. As earlier turns of the conversation they made
the model repeat the answer of the example: 37, 15 and 9 of 500 solved with 1, 2 and 4 examples. The same examples written into the system
prompt helped: 160, 165 and 98. The README compares against the best of these.

## 5. The GPU was mostly waiting

Four problems, in the order we found them ([bench.py](../experiments/bench.py), [output](../results/bench.txt)):

- **Windows moves an overfull GPU to system memory.** The first benchmark needed 7.3 GB. It did not fail, it printed nothing for three
  minutes. Now the program limits itself to the free memory and stops with a clear message.
- **Grouped-query attention took a slow path.** PyTorch has an option for it, `enable_gqa=True`. The Windows build has no flash attention
  and falls back to the plain math kernel: 265.8 ms for the attention of one decoding
  step with 800 tokens in the cache. Repeating the keys for every head takes 64.8 ms, our version 18.8 ms.
- **A decoding step took the same time for 1 row and for 64 rows.** The GPU was waiting for Python to start 2964 small kernels.
  Started one by one they took 233 ms for 1 row
  and 250 ms for 64 rows. Recorded once as a CUDA graph and replayed, they take 13 and 24 ms.
- **Shrinking the batch ran out of memory.** `[(K[rows], V[rows]) for K, V in cache]` keeps the old cache alive until the new one is complete.
  Now it is replaced layer by layer.

## 6. The environment gave an answer away

A pilot policy solved some questions like "which car has the most repairs?" without ever writing `GROUP BY`. That looked like a trick, so
we tried simple shortcuts against the tasks. One of them worked: to break ties we had appended extra events of the busiest car at the
end of the table, so the car of the last event was the right answer in 39% of the tasks.

The policy had not used this. It had found another correct query, `ORDER BY (SELECT COUNT(*) ...)`. The leak was real all the same. Ties are now
broken by taking events away from the others, and a [test](../tests/test_sql_env.py) tries the shortcuts. (Commit 1531ae5.)

## 7. Four times the episodes per step made it slower

With 8 questions per step, most groups teach nothing, because all 8 attempts get the same reward: 66% of the groups in the first 20 steps of a
pilot run, 95% in the last 20. So we tried 32 questions per step ([log](../results/pilots/4-large-batch.csv)).

After 7.6 minutes that run had taken 9 steps. Its last evaluation, after 5 steps, stood at 32.8% (128 tasks). The run with 8 questions had taken 30
steps in the same time and stood at 65.1% (192 tasks). Adam takes steps of about the same length for a clean and for a noisy gradient, so
early in the training many small batches beat a few large ones. We stopped the large run there, so this says nothing about where it would have ended.

## 8. A plateau that was not the end

The same pilot run stood at 67% from step 40 to step 70 ([log](../results/pilots/3-plateau.csv),
[scores for every kind of question](../results/pilots/3-plateau.txt)). In all evaluations up to step 60 it had solved none of the 26 questions of two
kinds: "which has the most", which needs a join with a count, and "how many have none", which needs a subquery. We had already stopped it.

But the reward on the training tasks, where the policy samples, was still rising: 0.60 on average in steps 40 to 59, 0.73 in steps 60
to 79. So we resumed the run. Twenty steps after the plateau it solved 13 of 14 "how many have none" and 6 of 12 "which has the most", and the total was
at 78%. A greedy evaluation cannot show that a skill is about to appear. The sampled training reward can.

## 9. Out of memory on a GPU with free memory

**Symptom.** The first headline run stopped twice, in steps 80 and 102, with a CUDA out-of-memory error. A pilot with the same
settings had run for 200 steps, the peak was the same 6.4 GB as in every step before, and nvidia-smi showed more than 500 MB of
free GPU memory.

**Diagnosis.** It was not the GPU. Another program on the same laptop had used up the commit limit of Windows, which is RAM plus page
file: at the second stop 0.0 of 48.6 GB were left. And on Windows, GPU memory counts towards this limit. Putting 2 GB on the GPU
costs 2 GB of commit and no RAM ([commit.py](../experiments/commit.py), [output](../results/commit.txt)). Our training used 0.2 GB of RAM
at that moment, but 11 GB of commit. (Nobody looked at the first stop in time. The other program was already running then.)

**Fix.** We waited for the other program and continued with `--resume`. The second stop had printed a stack trace, because
recording a CUDA graph raises another kind of error than an allocation. Now both end with the same sentence, which says how to go on.

## 10. One seed stopped exploring

**Symptom.** Same code, same settings, another seed. Seed 0 ended at 82.6%, seed 1 at 62.8%. In the test there are 102 questions like
"Which book has the highest number of pages?" and "Which book has the most loans?". Seed 0 solves 80 of them, seed 1 none. (Seed 2, run
later, ended at 81.0% and solves 83.)

**Diagnosis.** We sampled 16 attempts at each of 32 training questions of both kinds, the way training does it
([exploration.py](../experiments/exploration.py), [output](../results/exploration.txt)):

| solved, of 512 attempts | "the highest ..." | "the most ..." |
|---|---|---|
| untrained | 20 | 3 |
| seed 0 after 200 steps | 497 | 507 |
| seed 1 after 200 steps | 0 | 0 |

Seed 1 answers with the number of pages, not with the book. The query for that, `SELECT MAX(pages)`, is right for another kind of question. All
8 attempts make the same mistake, all get 0, and equal rewards give no gradient. What a policy no longer tries, it cannot learn.

The log shows it early. The entropy of the sampled tokens was 0.23 for seed 0 and 0.09 for seed 1 in steps 20 to 39, and 0.18 and 0.06 in
steps 40 to 59. The untrained model finds the solution of "the most ..." in 3 of 512 attempts, so it is luck whether a run sees one before it settles.

Seed 1 also has a strange habit. It begins every one of the 500 test episodes with a query on a table that does not exist, reads the error, and
only then calls `schema`. That costs two turns. The reward does not count turns, so nothing speaks against it.

**Fix.** None. The README shows all seeds. The next thing to try would be more variety among the attempts: a higher temperature, a bonus for entropy, or
larger groups. We have not measured any of these.

## 11. Bugs that the tests caught

- The smoke test model did not learn. A random model with the usual initialization has a nearly flat output layer, and LoRA in front of a
  frozen flat output layer cannot sharpen it. Its weights are now ten times larger.
- Tool output that contained our own marker text was cut in two (`split` instead of `partition`).
- After a small rewrite, the last evaluation saved a checkpoint with a wrong step number, and a resumed run skipped one step. The test
  compares a run of six steps with a run of three plus three.
- "Five consecutive months" were five random months, because the random number was drawn inside the loop.
- Writing an example environment showed that a tool could not have a parameter called `name`.

We also broke 48 lines of the code on purpose, one at a time, to see whether a test fails. Eleven of these changes survived the first round. One of
them was the initialization from section 1. There are tests for all of them now.
