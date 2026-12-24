# Contributing

```bash
uv venv && uv pip install -e ".[dev]"      # or: python -m venv .venv && pip install -e ".[dev]"
pytest                                     # CPU, no network, one to two minutes
ruff check . && ruff format .
python nanoagentrl.py --smoke              # the whole training loop on a tiny random model
```

With a GPU:

```bash
pytest -m gpu -s                           # checks on Qwen3-0.6B in bf16
pytest -m network                          # checks on the real tokenizer
python experiments/bench.py                # speed and memory
```

What helps most:

- A bug report with a test that fails.
- A sentence in the code or the docs that you had to read twice.
- Results on hardware we do not have. Please send the `log.csv` and the command.

`nanoagentrl.py` should stay readable in one sitting. A change that adds lines has to explain what a reader learns from
them. New environments belong in their own file. After a change to the code run `python tests/test_docs.py`, which moves the
line numbers in the docs.

Numbers in the docs come from [experiments/run_all.sh](experiments/run_all.sh) and are never typed in from memory. If a
change affects the training, run the affected part again and commit the new logs.
