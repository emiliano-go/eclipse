"""Profile one runwide.py training step at a given width.

The nine-hour run is the binding constraint on how much language the model
ever sees, so bytes/second is the objective that matters. This reproduces a
single optimize step of runwide.py at the same config and splits the wall
time into CUDA kernel time versus host-side launch time, so the next fix is
chosen from measurement instead of from the shape of the code.

    python prof_step.py --d 256 --layers 8 --tile 1024 --batch 4 --accum 8

Reports: wall seconds per step, CUDA time and CPU time per top-level region,
and the top kernels. Bounded to a handful of steps on purpose: it runs beside
a live trainer, under a 1.5 GiB allocation cap.
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v6 import Loom6, PersistentIndex  # noqa: E402
from runv4 import ARMS, plant_random_repeats  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--repeat_frac", type=float, default=0.3)
    ap.add_argument("--prof_steps", type=int, default=2)
    ap.add_argument("--mem_gib", type=float, default=1.5)
    a = ap.parse_args()

    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(a.mem_gib / 8.0, 0)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    heads = max(1, a.d // 32)
    model = Loom6(d=a.d, layers=a.layers, heads=heads, tile=a.tile, **ARMS["full"]).to(dev)
    pidx = PersistentIndex(table_bits=18, d=a.d, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    model.train()

    times = {"ids_cpu": 0.0, "h2d": 0.0, "fwd": 0.0, "loss": 0.0, "bwd": 0.0, "opt": 0.0}

    def one_step():
        mark = time.time()
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            docs = rng.integers(0, len(tr), a.batch)
            ids = torch.stack([torch.as_tensor(tr[int(i)][0])[:1024] for i in docs])
            ids = plant_random_repeats(ids, rng, a.repeat_frac)
            ids_cpu = ids.cpu()
            times["ids_cpu"] += time.time() - mark
            mark = time.time()
            ids = ids.to(dev)
            times["h2d"] += time.time() - mark
            mark = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(ids, ids_cpu=ids_cpu, persistent_index=pidx)
            times["fwd"] += time.time() - mark
            mark = time.time()
            lg, bank_reads = out if isinstance(out, tuple) else (out, [])
            ce = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(), ids[:, 1:].reshape(-1))
            loss = ce / a.accum
            if bank_reads:
                loss = loss + 0.1 * model.predictive_coding_loss(bank_reads) / a.accum
            times["loss"] += time.time() - mark
            mark = time.time()
            loss.backward()
            times["bwd"] += time.time() - mark
            mark = time.time()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        times["opt"] += time.time() - mark

    for _ in range(2):
        one_step()
    torch.cuda.synchronize()

    for k in times:
        times[k] = 0.0
    t0 = time.time()
    one_step()
    wall = time.time() - t0
    torch.cuda.synchronize()
    step_clean = time.time() - t0

    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=False) as prof:
        one_step()
    torch.cuda.synchronize()

    bps = a.batch * 1024 * a.accum
    ev = prof.key_averages()
    rows = sorted(ev, key=lambda e: e.device_time_total, reverse=True)[:12]
    ktop = [{"name": e.key[:60], "cuda_ms": round(e.device_time_total / 1000, 1),
             "calls": e.count} for e in rows]
    crows = sorted(ev, key=lambda e: e.self_cpu_time_total, reverse=True)[:12]
    ctop = [{"name": e.key[:60], "cpu_ms": round(e.self_cpu_time_total / 1000, 1),
             "calls": e.count} for e in crows]
    tot_cuda = sum(e.device_time_total for e in ev) / 1000
    tot_cpu = sum(e.self_cpu_time_total for e in ev) / 1000

    print(json.dumps({"config": vars(a), "params": sum(p.numel() for p in model.parameters()),
                      "wall_s": round(wall, 3), "sync_s": round(step_clean, 3),
                      "kb_per_s": round(bps / wall / 1000, 1),
                      "breakdown_ms": {k: round(v * 1000, 1) for k, v in times.items()},
                      "sum_cuda_ms": round(tot_cuda, 1), "sum_cpu_ms": round(tot_cpu, 1),
                      "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
                      "top_cuda": ktop, "top_cpu": ctop}, indent=1))


if __name__ == "__main__":
    main()
