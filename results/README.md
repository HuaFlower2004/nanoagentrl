# Results

Raw logs behind the numbers in the docs. [experiments/run_all.sh](../experiments/run_all.sh) made them, with the code of
commit c33df40, torch 2.10.0 (CUDA 12.8), transformers 5.4.0 and Python 3.13 on Windows 11, on an RTX 4060 Laptop GPU
with 8 GB (80 W).

| file | what it is |
|---|---|
| `sql-seed0.csv` ... `sql-seed2.csv` | the runs in the learning curve, one row per step |
| `sql-seed0.txt` ... `sql-seed2.txt` | their final score on 500 held-out tasks |
| `untrained.txt`, `fewshot1.txt`, `fewshot2.txt`, `fewshot4.txt`, `thinking.txt` | baselines of the untrained model on the same tasks |
| `ab-*.csv`, `ab-*.txt` | ablations, 60 steps each. `ab-reference-*` are the runs above after 60 steps |
| `calculator*`, `find*` | the quick start and the example of [your-own-environment.md](../docs/your-own-environment.md) |
| `bench.txt`, `lr_probe.txt`, `prompts.txt`, `retokenize.txt` | output of the scripts with these names in [experiments/](../experiments) |
| [`transcripts.md`](transcripts.md) | whole episodes before and after training, one task for every kind of question |

Columns of the csv files: `minutes` counts everything after the model is loaded, also the evaluations. `eval` is the success
rate on 128 held-out tasks with its 95% interval. `reward`, `solved`, `turns`, `tokens` (sampled) and `length` are means
over the 64 training episodes of the step. `dead_groups` is the share of questions where all attempts got the same reward.
`ratio_err` is the mean of |ratio - 1| before the update. If a run was resumed, some steps appear twice and the last row
counts.

## Pilots

Runs from the time when things did not work yet. [what-went-wrong.md](../docs/what-went-wrong.md) explains them. To repeat one,
check out its commit; some options had other names then.

| file | commit | command |
|---|---|---|
| `pilots/1-dead-policy.csv` | 7a59f33 | `python nanoagentrl.py --env sql_env:SQL --groups 6 --group_size 8 --batch 48 --max_len 768 --lr 5e-4 --steps 120 --eval_every 20 --eval_n 96 --save_every 20` |
| `pilots/2-guessing.csv` | 6a3c936 | `python nanoagentrl.py --env sql_env:SQL --max_len 704 --steps 240` |
| `pilots/3-plateau.csv` | 9148399, after step 60 1531ae5 | `python nanoagentrl.py --env sql_env:SQL --max_len 704 --steps 200 --eval_every 10 --eval_n 192` |
| `pilots/4-large-batch.csv` | 1531ae5 | `python nanoagentrl.py --env sql_env:SQL --max_len 704 --groups 32 --steps 100 --eval_every 5 --save_every 10` |
| (untrained model with one tool) | be353c1 | `python nanoagentrl.py --eval_only --env sql_env:SQL --max_len 704 --eval_n 500` |
