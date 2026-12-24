# Results

Raw logs behind the numbers in the docs. [experiments/run_all.sh](../experiments/run_all.sh) made them, with the code of
commit c33df40, torch 2.10.0 (CUDA 12.8), transformers 5.4.0 and Python 3.13 on Windows 11, on an RTX 4060 Laptop GPU
with 8 GB (80 W). Two files were written later and copied into that version for their runs: `staff_env.py` and the `Text`
classes of `experiments/fewshot.py`. In that version the calculator was the default environment. The later changes of
`nanoagentrl.py` are error messages, names and comments. Checked at the end: the first three steps of `sql-seed0` with the
current code give the same evaluation and the same mean rewards.

| file | what it is |
|---|---|
| `sql-seed0.csv` ... `sql-seed2.csv` | the runs in the learning curve, one row per step |
| `sql-seed0.txt` ... `sql-seed2.txt` | their final score on 500 held-out tasks |
| `untrained.txt`, `text*.txt`, `fewshot*.txt`, `thinking.txt` | the untrained model on the same tasks: as it is, with 1, 2 or 4 solved examples in the system prompt, with the same examples as earlier turns, with thinking switched on |
| `ab-*.csv`, `ab-*.txt` | ablations, 60 steps each. `ab-reference-*` are the runs above after 60 steps |
| `staff*` | the quick start. `staff-again` is a second run with the same seed and the final code. Explained in [your-own-environment.md](../docs/your-own-environment.md) |
| `calculator*` | 40 steps on [calculator.py](../calculator.py) |
| `small-gpu.csv` | 4 steps with 32 rows at once instead of 64, to measure the memory |
| `train-*.txt` | what the training runs printed, with the score for every kind of question |
| `bench.txt`, `commit.txt`, `exploration.txt`, `lr_probe.txt`, `prompts.txt`, `retokenize.txt` | output of the scripts with these names in [experiments/](../experiments) |
| [`transcripts.md`](transcripts.md) | whole episodes before and after training, one task for every kind of question |
| `invented-tool-output.txt` | four test episodes of `ab-tools-seed1`, which was trained on tool output and now makes it up |
| `behavior.txt` | how often the model repeats a query, reads an error, handles a date format, counted in all transcripts |

Columns of the csv files: `minutes` counts everything after the model is loaded, also the evaluations. `eval` is the success
rate on 128 held-out tasks with its 95% interval. `reward`, `solved`, `turns`, `tokens` (sampled) and `length` are means
over the 64 training episodes of the step. `dead_groups` is the share of questions where all attempts got the same reward.
`ratio_err` is the mean of |ratio - 1| before the update. `peak_gb` is what PyTorch allocated on the GPU.

Two numbers about memory come from other tools, read during `sql-seed0`. `nvidia-smi` showed 6.9 GB more than without the
run. That includes the CUDA context and unused parts of allocated blocks. `(Get-Process -Id ...).PeakPagedMemorySize64` in
PowerShell gave 11.2 GB, the share of RAM plus page file that Windows had set aside for the process.

## Resumed runs

The three `sql-seed*` runs were stopped after step 60, scored on 500 tasks as the reference for the ablations, and then
continued with `--resume` to step 200. Seed 0 also stopped by itself in steps 80 and 102, because the page file of Windows was
full ([what-went-wrong.md](../docs/what-went-wrong.md)). A reboot cut `ab-16x4-seed1` off in step 10; it has no checkpoint that
early, so it was started again from the beginning. `staff-again` was stopped after step 30 on purpose. No other run was interrupted. A resumed run repeats the steps
after its last checkpoint, so some steps appear twice in the csv files, and the last row counts.

Stopping does not change a run. Everything random in a step comes from the seed and the number of the step, and a test
compares the two cases on the CPU down to the last bit. On the GPU `pilots/3-plateau.csv` shows it: that run was killed in
step 64 and continued from its checkpoint of step 60. Steps 60 to 63 are there twice, with the same rewards (0.547, 0.750,
0.656, 0.484). The other columns differ slightly after the first of these steps, because kernels on the GPU do not always
round in the same order. Over more steps such differences grow. Two runs with the same command and seed are therefore not
the same run on a GPU: compare `staff.csv` and `staff-again.csv`.

## Pilots

Runs from the time when things did not work yet. [what-went-wrong.md](../docs/what-went-wrong.md) explains them. To repeat one,
check out its commit; some options had other names then.

| file | commit | command |
|---|---|---|
| `pilots/1-dead-policy.csv` | 7a59f33 | `python nanoagentrl.py --env sql_env:SQL --groups 6 --group_size 8 --batch 48 --max_len 768 --lr 5e-4 --steps 120 --eval_every 20 --eval_n 96 --save_every 20` |
| `pilots/2-guessing.csv` | 6a3c936 | `python nanoagentrl.py --env sql_env:SQL --max_len 704 --steps 240` |
| `pilots/3-plateau.csv`, `.txt` | 9148399, after step 60 1531ae5 | `python nanoagentrl.py --env sql_env:SQL --max_len 704 --steps 200 --eval_every 10 --eval_n 192` |
| `pilots/4-large-batch.csv` | 1531ae5 | `python nanoagentrl.py --env sql_env:SQL --max_len 704 --groups 32 --steps 100 --eval_every 5 --save_every 10` |
| (untrained model with one tool) | be353c1 | `python nanoagentrl.py --eval_only --env sql_env:SQL --max_len 704 --eval_n 500` |
