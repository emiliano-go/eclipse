"""Does the query-block size change the math or only the launch count?

The band mask anchors rows to TILE=64, so a query block of 1024 rows
should reproduce sixteen 64-row segments exactly while issuing sixteen
times fewer kernels. If the logits match and the wall clock drops, the
training loop has been leaving most of the GPU idle for no reason.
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
B, T = 8, 1024


def build(tile, arm="base", d=128):
    torch.manual_seed(0)
    return Loom6(d=d, layers=8, heads=4, tile=tile, **ARMS[arm]).to(dev)


def run(m, ids, backward=True):
    ids_cpu = ids.cpu()
    lg = m(ids, ids_cpu=ids_cpu)
    if isinstance(lg, tuple):
        lg = lg[0]
    if backward:
        loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(), ids[:, 1:].reshape(-1))
        loss.backward()
    return lg


def main():
    ids = torch.randint(1, 256, (B, T), device=dev)
    ref = None
    prev = None
    for tile in (64, 128, 256, 512, 1024):
        try:
            m = build(tile)
            nparam = sum(p.numel() for p in m.parameters())
            run(m, ids, backward=False)  # warm
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            lg = run(m, ids, backward=True)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
            peak = torch.cuda.max_memory_allocated() / 1e6
            if ref is None:
                ref = lg.detach().float().clone()
            diff = float((lg.detach().float() - ref).abs().max())
            rec = dict(tile=tile, params=nparam, ms=round(ms, 1), peak_mb=round(peak),
                       max_abs_logit_diff=f"{diff:.2e}",
                       bytes_per_s=round(B * T / (ms / 1000)),
                       x_vs_64=round(prev[0] / ms, 1) if prev else 1.0)
            print(json.dumps(rec), flush=True)
            prev = (ms, peak)
            del m, lg
            torch.cuda.empty_cache()
        except RuntimeError as e:
            print(json.dumps({"tile": tile, "error": str(e)[:90]}), flush=True)
            torch.cuda.empty_cache()
    print(json.dumps({"stage": "done"}), flush=True)


if __name__ == "__main__":
    main()
