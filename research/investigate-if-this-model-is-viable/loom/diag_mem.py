"""Where the memory and the time actually go at 8x1024 on a 3.1M model.

A 3.1M model with 8K positions, d=128, window=128 should not need 3.7 GB
nor 715 ms. This isolates the organ (which arm), the phase (forward vs
backward), and the largest single allocations.
"""
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from v6 import Loom6  # noqa: E402
from runv4 import ARMS  # noqa: E402

dev = "cuda"


def peak_for(d, arm, B=8, T=1024, backward=True):
    torch.manual_seed(0)
    m = Loom6(d=d, layers=8, heads=max(1, d // 32), **ARMS[arm]).to(dev)
    ids = torch.randint(1, 256, (B, T), device=dev)
    ids_cpu = ids.cpu()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    lg = m(ids, ids_cpu=ids_cpu)
    if isinstance(lg, tuple):
        lg = lg[0]
    fwd_only = torch.cuda.max_memory_allocated() / 1e6
    if backward:
        loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(), ids[:, 1:].reshape(-1))
        torch.cuda.reset_peak_memory_stats()
        lg2 = m(ids, ids_cpu=ids_cpu)
        if isinstance(lg2, tuple):
            lg2 = lg2[0]
        loss2 = F.cross_entropy(lg2[:, :-1].reshape(-1, 260).float(), ids[:, 1:].reshape(-1))
        loss2.backward()
        total = torch.cuda.max_memory_allocated() / 1e6
    else:
        total = fwd_only
    del m, ids, lg
    torch.cuda.empty_cache()
    return fwd_only, total


def main():
    for arm in ("base", "bank", "idxr", "full"):
        for d in (128, 192):
            try:
                f, t = peak_for(d, arm)
                print(json.dumps({"arm": arm, "d": d, "fwd_mb": round(f),
                                  "fwd_bwd_mb": round(t)}), flush=True)
            except RuntimeError as e:
                print(json.dumps({"arm": arm, "d": d, "error": str(e)[:90]}), flush=True)
                torch.cuda.empty_cache()
    print(json.dumps({"stage": "done"}), flush=True)


if __name__ == "__main__":
    main()
