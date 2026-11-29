"""Is the cost O(T) or O(T^2)? Memory and time vs sequence length.

If doubling T quadruples memory, the model materialises a T x T tensor to
implement a 192-byte window, and the fix is worth more than any width
change: batch size is bounded by that tensor, and batch is the only route
to throughput.
"""
import json
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from v6 import Loom6  # noqa: E402
from runv4 import ARMS  # noqa: E402

dev = "cuda"
B = 8


def one(T, arm="base", d=128, fwd_bwd=True):
    torch.manual_seed(0)
    m = Loom6(d=d, layers=8, heads=max(1, d // 32), **ARMS[arm]).to(dev)
    ids = torch.randint(1, 256, (B, T), device=dev)
    ids_cpu = ids.cpu()
    # warm
    lg = m(ids, ids_cpu=ids_cpu)
    if isinstance(lg, tuple):
        lg = lg[0]
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    lg = m(ids, ids_cpu=ids_cpu)
    if isinstance(lg, tuple):
        lg = lg[0]
    if fwd_bwd:
        loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(), ids[:, 1:].reshape(-1))
        loss.backward()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    peak = torch.cuda.max_memory_allocated() / 1e6
    del m, ids, lg
    torch.cuda.empty_cache()
    return ms, peak


def main():
    prev = None
    for T in (256, 512, 1024, 2048):
        try:
            ms, peak = one(T)
            rec = {"T": T, "ms": round(ms, 1), "peak_mb": round(peak),
                   "ms_per_kb": round(ms / (B * T / 1024), 2),
                   "mb_per_kb": round(peak / (B * T / 1024), 2)}
            if prev:
                rec["x_time"] = round(ms / prev[0], 2)
                rec["x_mem"] = round(peak / prev[1], 2)
            print(json.dumps(rec), flush=True)
            prev = (ms, peak)
        except RuntimeError as e:
            print(json.dumps({"T": T, "error": str(e)[:80]}), flush=True)
            torch.cuda.empty_cache()
    print(json.dumps({"stage": "done"}), flush=True)


if __name__ == "__main__":
    main()
