"""Throughput and VRAM at three widths, model-only vs with the persistent index.

The 3.1M training loop measured 800 ms/step at 8x1024 bytes. A 3.1M
forward+backward at that batch is ~150 GFLOP, which is ~10 ms of FP32.
The question is where the other 790 ms goes, and whether a wider model is
even affordable inside nine hours. Both are measured here, not estimated.

Reports per (width, batch): parameters, step ms without the index, step ms
with it, peak VRAM, bytes/s, and the bytes seen in nine hours.
"""
import json
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from v6 import Loom6, PersistentIndex  # noqa: E402

dev = "cuda"
# the arm runv6 trains: every organ on
FULL = dict(levels=4, gdn2=True, use_index=True, exact_every=4, moe=True, zp=True)


def build(d, layers=8):
    heads = max(1, d // 32)
    m = Loom6(d=d, layers=layers, heads=heads, **FULL).to(dev)
    return m


def timeit(model, ids, index, reps=4, warmup=2):
    ids_cpu = ids.cpu()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    for _ in range(warmup):
        lg = model(ids, ids_cpu=ids_cpu, persistent_index=index)
        if isinstance(lg, tuple):
            lg = lg[0]
        loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(), ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        lg = model(ids, ids_cpu=ids_cpu, persistent_index=index)
        if isinstance(lg, tuple):
            lg = lg[0]
        loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(), ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / reps


def main():
    torch.manual_seed(0)
    out = []
    for d in (128, 192, 256):
        for B in (8, 32):
            ids = torch.randint(1, 256, (B, 1024), device=dev)
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                m = build(d)
                nparam = sum(p.numel() for p in m.parameters())
                ms_plain = timeit(m, ids, None)
                peak_plain = torch.cuda.max_memory_allocated() / 1e6
                idx = PersistentIndex(table_bits=18, d=d, device=dev)
                ms_idx = timeit(m, ids, idx)
                peak_idx = torch.cuda.max_memory_allocated() / 1e6
                bps = B * 1024 / (ms_idx / 1000.0)
                rec = dict(d=d, heads=B and max(1, d // 32), params=nparam,
                           batch=B, ms_plain=round(ms_plain, 1),
                           ms_index=round(ms_idx, 1),
                           index_share=round(100 * (ms_idx - ms_plain) / ms_idx, 1),
                           peak_mb_plain=round(peak_plain, 0),
                           peak_mb_index=round(peak_idx, 0),
                           bytes_per_s=round(bps, 0),
                           gb_in_9h=round(bps * 9 * 3600 / 1e9, 2),
                           bytes_per_param_in_9h=round(bps * 9 * 3600 / nparam, 0))
                print(json.dumps(rec), flush=True)
                out.append(rec)
                del m, idx, ids
                torch.cuda.empty_cache()
            except RuntimeError as e:
                print(json.dumps({"d": d, "batch": B, "error": str(e)[:120]}), flush=True)
                torch.cuda.empty_cache()
    print(json.dumps({"stage": "done", "arms": len(out)}), flush=True)


if __name__ == "__main__":
    main()
