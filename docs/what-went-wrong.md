# What went wrong

Everything on this page happened while this repo was built. The logs of the failed runs are in
[results/pilots](../results/pilots), with the commit each one ran on.

## 1. One gradient step destroyed the policy

**Symptom.** In step 2 of the first real run a few episodes were solved, and the first gradient step was
taken. From step 3 on every reward was 0. The transcripts explained it: the model answered every
question with `</think>` and nothing else ([log](../results/pilots/1-dead-policy.csv)).

A run cannot recover from this. If all rewards are 0, all advantages are 0, and so is the gradient. The log
showed `dead_groups` = 1 until the end.

**First guess, wrong.** An exploding gradient. But the gradient norm was 1.8 and was clipped to 1. And Adam
divides by the size of the gradient, so clipping hardly changes the step.

**Diagnosis.** Take one step on a fixed batch and measure how far the policy moved:

{{LR_TABLE}}

The learning rate was 5e-4, already too high. The initialization made it worse. The first update of LoRA
changes only $B$, and its effect on the output is proportional to $A$. We had drawn $A$ with a standard deviation
of $1/\sqrt{r} = 0.35$. The usual value, $1/\sqrt{3 \cdot 1024} = 0.018$, is 20 times smaller.

**Fix.** The usual initialization, a learning rate of 1e-4, and
[lr_probe.py](../experiments/lr_probe.py), which takes two minutes and prints the table above. (Commit 98eb29a.)

## 2. The model could not use the tool we gave it

**Symptom.** The untrained model solved {{OLD_ENV}} of the SQL tasks. Two training runs hardly improved: most steps had
no solved episode at all.

At first there was one tool, `sql`, and the system prompt said: always start with `SELECT name, sql FROM
sqlite_master`. We tried five wordings of this prompt and more questions of the easy kinds.

**Diagnosis.** Reading transcripts, which we should have done first. The model did query `sqlite_master`. Then it
took that table for the data:

```
How many patients are there?
sql    SELECT COUNT(*) FROM sqlite_master;
       3
answer 3
```

Or it read the schema and explained that the question cannot be answered.

**Fix.** A second tool, `schema`, that shows the tables. Nothing else changed in the tasks. The model called it first
in 99% of the episodes and then wrote a query for a real table in 80%. It solved {{NEW_ENV}} before any training, and
training worked from the first step. (Commit 9148399.)

Before you change the algorithm, read twenty transcripts. An agent that never gets a reward learns nothing, and the
interface of the tools decides whether it ever does.

## 3. It learned to guess instead of looking

**Symptom.** With the single `sql` tool a run went from 1.6% to 10.2% in 20 steps and then stood still
([log](../results/pilots/2-guessing.csv)). The transcripts showed the same query over and over:

```
sql    SELECT * FROM movies
       Error: no such table: movies
sql    SELECT * FROM movies WHERE age_rating = 'M'
       Error: no such table: movies
```

**Diagnosis.** In a third of our databases the table did have the obvious name. An attempt that guessed got the reward
there. An attempt at the same question that looked at the schema first often got lost later and failed. So
within a group, looking was worse than guessing, and the policy gradient did what it is supposed to do.

**Fix.** No table has the obvious name any more ([test](../tests/test_sql_env.py)). If a shortcut pays in some of your
tasks, the model will take it in all of them.

## 4. The wording of the prompt mattered more than any hyperparameter

Three system prompts that say the same thing, for the same untrained model
([prompts.py](../experiments/prompts.py)):

{{PROMPT_TABLE}}

With the second and the third the model mostly answered without any tool call. So a baseline is only as good as its prompt. The
untrained number in our README belongs to the best prompt we found, and training uses the same one.

## 5. The GPU was mostly waiting

Four problems, found in this order:

- **Windows moves an overfull GPU to system memory.** The first benchmark needed 7.3 GB. It did not fail, it printed nothing
  for three minutes. Now the program limits itself to the free memory and stops with a clear message.
- **Grouped-query attention took a slow path.** PyTorch has an option for it, `enable_gqa=True`, but the Windows build has no
  flash attention and falls back to the plain math kernel. {{GQA_TEXT}}
- **A decoding step took the same time for 1 row and for 64 rows.** The GPU was waiting for Python to start about 3000 small
  kernels. {{GRAPH_TEXT}}
- **Shrinking the batch ran out of memory.** `[(K[rows], V[rows]) for K, V in cache]` keeps the old cache alive until the
  new one is complete. Now it replaces layer by layer.

## 6. The environment gave an answer away

A pilot policy solved some questions like "which car has the most repairs?" without ever writing `GROUP BY`. That looked like a
trick, so we tried simple shortcuts against the tasks. One of them worked: to break ties we had appended extra events of the busiest
car at the end of the table, so the car of the last event was the right answer in 39% of the tasks.

The policy had not used this. It had found another correct query, `ORDER BY (SELECT COUNT(*) ...)`. The leak was real all the
same. Ties are now broken by taking events away from the others, and a test tries the shortcuts.

## 7. Four times the episodes per step, four times slower

With 8 questions per step, 40% to 100% of the groups teach nothing, because all attempts agree. So we tried 32 questions per step
([log](../results/pilots/4-large-batch.csv)). A step then takes four times as long, and it did not learn four times as much:
{{BATCH_TEXT}} Adam takes steps of about the same length for a clean and for a noisy gradient, so early in the
training many small batches beat a few large ones.

## 8. A plateau that was not the end

Our pilot run stood at 67% from step 40 to step 70. Two kinds of questions had never been solved in the evaluation: "which has the
most", which needs a grouped join, and "how many have none", which needs a subquery. We almost stopped there.

Sampling the policy 256 times on each kind showed that they were solved in {{RARE_TEXT}} of the attempts. That is enough for the
gradient. {{PLATEAU_TEXT}}

## 9. Bugs that the tests caught

- The tests played the smoke test model, and it did not learn. A random model with the usual initialization has a nearly flat output
  layer, and LoRA with a frozen output layer cannot sharpen it. Its weights are now ten times larger.
- Tool output that contained our own marker text was cut in two (`split` instead of `partition`).
- After a small rewrite, the last evaluation saved a checkpoint with a wrong step number, and a resumed run skipped one step.
  The test compares a run of six steps with a run of three plus three.
- "Five consecutive months" were five random months, because the random number was drawn inside the loop.
