"""
Where the time and the memory go. Needs a CUDA GPU with 8 GB; takes about four minutes.

    python experiments/bench.py
"""

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parents[1]))
import nanoagentrl as nano


def clock(fn, n: int) -> float:
    """Milliseconds per call, after one call to warm up."""
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000


def attention(batch: int = 32, heads: int = 16, kv_heads: int = 8, dim: int = 128) -> None:
    print(f"\nattention of one decoding step in 28 layers, {batch} rows")
    for length in (400, 800):
        like = {"device": "cuda", "dtype": torch.bfloat16}
        q = torch.randn(batch, heads, 1, dim, **like)
        k, v = (torch.randn(batch, kv_heads, length, dim, **like) for _ in range(2))
        mask = torch.zeros(1, 1, 1, length, device="cuda")
        twice = lambda x: x.repeat_interleave(2, dim=1)
        ways = {
            "enable_gqa=True": lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=True),
            "repeated keys": lambda: F.scaled_dot_product_attention(q, twice(k), twice(v)),
            "this repo": lambda: nano.attention(None, q, k, v, mask, dim**-0.5),
        }
        times = {name: 28 * clock(fn, 40) for name, fn in ways.items()}
        print(f"  {length} tokens  " + "  ".join(f"{k} {v:.1f} ms" for k, v in times.items()))


@torch.no_grad()
def decoding(model, steps: int = 60) -> None:
    print("\none decoding step of Qwen3-0.6B with 300 to 360 tokens in the cache")
    engine = nano.Engine(model, 1, 384)
    with torch.profiler.profile() as profile:
        engine.forward(torch.ones(1, 1, dtype=torch.long, device="cuda"), engine.slots[:1], 384)
    launches = ("cudaLaunchKernel", "cuLaunchKernel")
    print(f"  starts {sum(e.count for e in profile.key_averages() if e.key in launches)} kernels")
    for batch in (1, 16, 64):
        ids = torch.randint(1000, 5000, (batch, 300 + steps), device="cuda")
        ids[:, :300] = ids[0, :300].clone()
        line = []
        for recorded in (False, True):
            engine = nano.Engine(model, batch, 384)
            engine.feed(ids[:1, :300], 0)
            if recorded:  # the first replay of each window includes its recording
                engine.feed(ids[:, 300:301], 300)
                engine.feed(ids[:, 300:301], 320)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for t in range(300, 300 + steps):
                token = ids[:, t : t + 1]
                if recorded:
                    engine.feed(token, t)
                else:
                    engine.forward(token, engine.slots[t : t + 1], 384)
            torch.cuda.synchronize()
            line.append((time.perf_counter() - t0) / steps * 1000)
            del engine
            torch.cuda.empty_cache()
        print(f"  {batch:2} rows  launched one by one {line[0]:.0f} ms  recorded {line[1]:.0f} ms")


def training(model, length: int = 400) -> None:
    print(f"\nforward and backward pass of the update, sequences of {length} tokens")
    for checkpointing, budgets in ((True, (4096, 8192, 16384)), (False, (2048, 4096))):
        if not checkpointing:
            model.gradient_checkpointing_disable()
        model.train()
        for budget in budgets:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            rows = budget // length
            ids = torch.randint(1000, 5000, (rows, length), device="cuda")
            col = torch.arange(length - 60, length, device="cuda").repeat(rows)  # 60 sampled tokens
            row = torch.arange(rows, device="cuda").repeat_interleave(60)
            step = lambda: nano.token_logps(model, ids, row, col, 1.0)[0].sum().backward()
            name = f"  checkpointing {'on ' if checkpointing else 'off'}  {budget:5} tokens at once"
            try:
                ms = clock(step, 4)
            except torch.cuda.OutOfMemoryError:
                print(f"{name}  out of memory")
                continue
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(f"{name}  {rows * length / ms * 1000:.0f} tokens/s  peak {peak:.2f} GB")
    model.eval()


def main() -> None:
    cfg = nano.Config()
    print(f"torch {torch.__version__}, {torch.cuda.get_device_name()}")
    attention()
    model, _, params = nano.setup(cfg)
    gb = lambda n: n / 2**30
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    lora = sum(p.numel() * p.element_size() for p in params)
    c = model.config
    slot = 2 * c.num_hidden_layers * c.num_key_value_heads * c.head_dim * 2
    print("\nmemory")
    print(f"  weights {gb(weights - lora):.2f} GB, LoRA {gb(lora):.3f} GB, twice that for Adam")
    print(
        f"  cache {slot / 1024:.0f} KB per token: {gb(slot * 64 * 704):.2f} GB for 64 rows of 704"
    )
    decoding(model)
    training(model)


if __name__ == "__main__":
    main()
