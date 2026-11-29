"""What the nine hours actually buy, after the query-block fix.

Full organ arm (what runv6 trains), two widths, batch scan bounded by
8 GB. Reports bytes/s and the bytes seen in nine hours, plus the ratio
to the lengths Chinchilla-shaped budgets imply.
"""
import json
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from v6 import Loom6, PersistentIndex  # noqa: E402
from runv4 import ARMS  # noqa: E402

dev = "cuda"
T = 1024
FULL = ARMS["full"]


def step_ms(m, ids, idx, reps=3):
    ids_cpu = ids.cpu()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-5)
    def one():
        lg = m(ids, ids_cpu=ids_cpu, persistent_index=idx)
        if isinstance(lg, tuple):
            lg = lg[0]
        loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(), ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    one()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        one()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000 / reps


def main():
    for d in (128, 192):
        for tile in (64, 1024):
            for B in (8, 16, 32):
                torch.manual_seed(0)
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    m = Loom6(d=d, layers=8, heads=max(1, d // 32), tile=tile, **FULL).to(dev)
                    nparam = sum(p.numel() for p in m.parameters())
                    ids = torch.randint(1, 256, (B, T), device=dev)
                    idx = PersistentIndex(table_bits=18, d=d, device=dev)
                    ms = step_ms(m, ids, idx)
                    peak = torch.cuda.max_memory_allocated() / 1e6
                    bps = B * T / (ms / 1000)
                    print(json.dumps(dict(d=d, tile=tile, batch=B, params=nparam,
                                          ms=round(ms, 1), peak_mb=round(peak),
                                          bytes_per_s=round(bps),
                                          gb_in_9h=round(bps * 9 * 3600 / 1e9, 2),
                                          bytes_per_param_9h=round(bps * 9 * 3600 / nparam))),
                          flush=True)
                    del m, ids, idx
                    torch.cuda.empty_cache()
                except RuntimeError as e:
                    print(json.dumps(dict(d=d, tile=tile, batch=B,
                                          error=str(e)[:70])), flush=True)
                    torch.cuda.empty_cache()
    print(json.dumps({"stage": "done"}), flush=True)


if __name__ == "__main__":
    main()
