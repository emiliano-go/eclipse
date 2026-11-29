"""Independent count of distinct 8-grams, to check the index-pressure number.

bench_recall_long reports distinct_keys from torch.unique(model.pack_keys(...)),
which is the quantity the capacity claim leans on. This counts the same thing
from raw bytes with numpy, so a mistake in pack_keys or in the stream assembly
shows up as a disagreement instead of as a plausible-looking number.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402


def docs(path, need, cycle):
    ds = TargetDataset(path, seq_len=1024)
    out, i = [], 0
    while len(out) < need:
        j = i % len(ds)
        out.extend(torch.as_tensor(ds[j][0]).tolist())
        i += 1
        if not cycle and i > len(ds):
            break
    return np.asarray(out[:need])


def distinct8(a):
    a = np.asarray(a)
    if a.size < 8:
        return 0
    win = np.lib.stride_tricks.sliding_window_view(a, 8)
    flat = np.ascontiguousarray(win).reshape(-1, 8).copy()
    flat = flat.view(np.dtype((np.void, flat.itemsize * 8))).ravel()
    return int(np.unique(flat).size)


for name, path, cycle in [
    ("val-full cycling 4 MiB", "/data/ornith-byte/targets/val-full", True),
    ("train-full 4 MiB", "/data/ornith-byte/targets/train-full", False),
    ("val-full all 557 KB", "/data/ornith-byte/targets/val-full", False),
]:
    raw = docs(path, 4194304, cycle)
    n = len(raw)
    print(f"{name}: bytes {n} distinct_8grams {distinct8(raw)} "
          f"ratio {n / max(1, distinct8(raw)):.2f}", flush=True)
