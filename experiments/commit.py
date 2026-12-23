"""
Does GPU memory use up the commit limit of Windows, which is RAM plus page file? Windows only.

    python experiments/commit.py
"""

import ctypes
from ctypes import wintypes

import torch


class Counters(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
        (name, ctypes.c_size_t)
        for name in ("peak_ram", "ram", "q1", "q2", "q3", "q4", "commit", "peak_commit")
    ]


def show(what: str) -> None:
    ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    process = wintypes.HANDLE(ctypes.windll.kernel32.GetCurrentProcess())
    c = Counters(size=ctypes.sizeof(Counters))
    ctypes.windll.psapi.GetProcessMemoryInfo(process, ctypes.byref(c), c.size)
    print(f"{what:32}  RAM {c.ram / 2**30:4.2f} GB   commit {c.commit / 2**30:4.2f} GB")


if __name__ == "__main__":
    x = torch.zeros(1, device="cuda")
    show("CUDA started")
    x = torch.zeros(2 * 2**30, dtype=torch.uint8, device="cuda")
    show("with 2 GB on the GPU")
    del x
    torch.cuda.empty_cache()
    show("after freeing them")
