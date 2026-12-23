#!/usr/bin/env bash
# Every run behind the numbers in the README, in order. About five hours on a laptop RTX 4060.
# Logs and scores go to results/, checkpoints and transcripts to runs/.
set -euo pipefail
cd "$(dirname "$0")/.."

train() { # name, options
  local name=$1
  shift
  [[ " $* " == *" --resume "* ]] || : > "results/train-$name.txt"
  python nanoagentrl.py --out "runs/$name" "$@" | tee -a "results/train-$name.txt"
  cp "runs/$name/log.csv" "results/$name.csv"
}
evaluate() { # name, options
  local name=$1
  shift
  python nanoagentrl.py --eval_only --eval_n 500 --out "runs/$name" "$@" | tee "results/$name.txt"
}

# The untrained model: as it is, with solved examples in the prompt, and allowed to think
evaluate untrained --env sql_env:SQL
evaluate fewshot1 --env experiments.fewshot:Shots1 --max_len 1000 --rollout_batch 40
evaluate fewshot2 --env experiments.fewshot:Shots2 --max_len 1300 --rollout_batch 32
evaluate fewshot4 --env experiments.fewshot:Shots4 --max_len 1800 --rollout_batch 24
evaluate text1 --env experiments.fewshot:Text1 --max_len 1000 --rollout_batch 40
evaluate text2 --env experiments.fewshot:Text2 --max_len 1300 --rollout_batch 32
evaluate text4 --env experiments.fewshot:Text4 --max_len 1800 --rollout_batch 24
evaluate thinking --env sql_env:SQL --thinking --max_turn_tokens 1200 --max_len 3000 \
  --rollout_batch 14 --eval_n 200

# The headline: three seeds. The pause at step 60 is the reference for the ablations
train sql-seed0 --env sql_env:SQL --seed 0 --steps 60
evaluate ab-reference-seed0 --load runs/sql-seed0/last.pt
train sql-seed0 --resume --steps 200
evaluate sql-seed0 --load runs/sql-seed0/last.pt
train sql-seed1 --env sql_env:SQL --seed 1 --steps 60
evaluate ab-reference-seed1 --load runs/sql-seed1/last.pt
train sql-seed1 --resume --steps 200
evaluate sql-seed1 --load runs/sql-seed1/last.pt
train sql-seed2 --env sql_env:SQL --seed 2 --steps 60
evaluate ab-reference-seed2 --load runs/sql-seed2/last.pt
train sql-seed2 --resume --steps 200
evaluate sql-seed2 --load runs/sql-seed2/last.pt

# Ablations: 60 steps, one change each
train ab-tools-seed0 --env sql_env:SQL --seed 0 --steps 60 --eval_every 60 --train_on_tools
evaluate ab-tools-seed0 --load runs/ab-tools-seed0/last.pt
train ab-none-seed0 --env sql_env:SQL --seed 0 --steps 60 --eval_every 60 --baseline none
evaluate ab-none-seed0 --load runs/ab-none-seed0/last.pt
train ab-batch-seed0 --env sql_env:SQL --seed 0 --steps 60 --eval_every 60 --baseline batch
evaluate ab-batch-seed0 --load runs/ab-batch-seed0/last.pt
train ab-16x4-seed0 --env sql_env:SQL --seed 0 --steps 60 --eval_every 60 --groups 16 --group_size 4
evaluate ab-16x4-seed0 --load runs/ab-16x4-seed0/last.pt
train ab-4x16-seed0 --env sql_env:SQL --seed 0 --steps 60 --eval_every 60 --groups 4 --group_size 16
evaluate ab-4x16-seed0 --load runs/ab-4x16-seed0/last.pt
train ab-rank2-seed0 --env sql_env:SQL --seed 0 --steps 60 --eval_every 60 --rank 2 --alpha 4
evaluate ab-rank2-seed0 --load runs/ab-rank2-seed0/last.pt
train ab-rank32-seed0 --env sql_env:SQL --seed 0 --steps 60 --eval_every 60 --rank 32 --alpha 64
evaluate ab-rank32-seed0 --load runs/ab-rank32-seed0/last.pt

# Seed 1 of the ablations that change the gradient
train ab-tools-seed1 --env sql_env:SQL --seed 1 --steps 60 --eval_every 60 --train_on_tools
evaluate ab-tools-seed1 --load runs/ab-tools-seed1/last.pt
train ab-none-seed1 --env sql_env:SQL --seed 1 --steps 60 --eval_every 60 --baseline none
evaluate ab-none-seed1 --load runs/ab-none-seed1/last.pt
train ab-batch-seed1 --env sql_env:SQL --seed 1 --steps 60 --eval_every 60 --baseline batch
evaluate ab-batch-seed1 --load runs/ab-batch-seed1/last.pt

# The quick start, and the example of docs/your-own-environment.md
evaluate calculator-untrained --env calculator:Calculator
train calculator --env calculator:Calculator --steps 40
evaluate calculator --load runs/calculator/last.pt
evaluate staff-untrained --env staff_env:Staff
train staff --env staff_env:Staff --steps 60
evaluate staff --load runs/staff/last.pt

# The memory with half of the rows, for a GPU with 6 GB
train small-gpu --env sql_env:SQL --rollout_batch 32 --steps 4 --eval_n 32

# Measurements that the docs quote
for script in retokenize bench lr_probe prompts; do
  python experiments/$script.py | tee results/$script.txt
done
[[ $(uname) == MINGW* ]] && python experiments/commit.py | tee results/commit.txt

# What the README shows
python experiments/transcripts.py runs/untrained/eval.txt runs/sql-seed0/eval.txt
python experiments/behavior.py runs/{untrained,text2,sql-seed0,sql-seed1,sql-seed2}/eval.txt \
  | tee results/behavior.txt
python experiments/plot.py
python experiments/tables.py
