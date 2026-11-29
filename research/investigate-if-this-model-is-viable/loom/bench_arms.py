"""Cost accounting: what each organ charges per step, at the width we train.

The run is clock-bound, so every organ has to justify its share of the step
in bytes/second, not in principle. This builds the same model at d=256 and
switches one organ off at a time, timing a real optimize step for each.
Flags come straight from Loom2.__init__ (levels, branch, gdn2, use_index,
exact_every, moe, zp), so nothing here is a different model class.

    python bench_arms.py --d 256 --layers 8 --tile 1024

Output is seconds per step, KB/s, parameter count, and the multiplier a
config would buy over the full arm. A faster config is only interesting
if what it drops is worth less than the extra bytes it trains on.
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

FULL = dict(ARMS["full"])

CONFIGS = [
    ("full",            {}),
    ("no_moe",          {"moe": False}),
    ("no_slow",         {"levels": 0}),
    ("slow_1level",     {"levels": 1}),
    ("no_index",        {"use_index": False}),
    ("no_bank",         {"exact_every": 0}),
    ("no_zp",           {"zp": False}),
    ("no_gdn2",         {"gdn2": False}),
    ("lean_nomoe",      {"moe": False, "levels": 0, "use_index": False,
                         "exact_every": 0, "zp": False}),
    ("lean_keepmoe",    {"levels": 0, "use_index": False, "exact_every": 0,
                         "zp": False}),
]


def measure(a, tr, rng, kw, steps=2):
    torch.manual_seed(0)
    heads = max(1, a.d // 32)
    arm = dict(FULL)
    arm.update(kw)
    model = Loom6(d=a.d, layers=a.layers, heads=heads, tile=a.tile, **arm).to("cuda")
    nparam = sum(p.numel() for p in model.parameters())
    pidx = PersistentIndex(table_bits=18, d=a.d, device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    model.train()

    def one_step():
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            docs = rng.integers(0, len(tr), a.batch)
            ids = torch.stack([torch.as_tensor(tr[int(i)][0])[:1024] for i in docs])
            ids = plant_random_repeats(ids, rng, a.repeat_frac)
            ids_cpu = ids.cpu().to("cuda").cpu()
            ids = ids.to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(ids, ids_cpu=ids_cpu, persistent_index=pidx)
                lg, bank_reads = out if isinstance(out, tuple) else (out, [])
                ce = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(),
                                     ids[:, 1:].reshape(-1))
                loss = ce / a.accum
                if bank_reads:
                    loss = loss + 0.1 * model.predictive_coding_loss(bank_reads) / a.accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    one_step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(steps):
        one_step()
    torch.cuda.synchronize()
    per = (time.time() - t0) / steps
    bps = a.batch * 1024 * a.accum / per
    peak = torch.cuda.max_memory_allocated() / 2 ** 20
    del model, opt, pidx
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return {"s_per_step": round(per, 3), "kb_per_s": round(bps / 1000, 1),
            "params_m": round(nparam / 1e6, 2), "peak_mib": round(peak)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--repeat_frac", type=float, default=0.3)
    ap.add_argument("--mem_gib", type=float, default=3.2)
    a = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(a.mem_gib / 8.0, 0)
    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    rng = np.random.default_rng(0)

    rows = []
    base = None
    for name, kw in CONFIGS:
        rec = measure(a, tr, rng, kw)
        rec["config"] = name
        if base is None:
            base = rec["s_per_step"]
            rec["speedup"] = 1.0
        else:
            rec["speedup"] = round(base / rec["s_per_step"], 2)
        rows.append(rec)
        print(json.dumps(rec), flush=True)
    for r in rows:
        r["gb_per_9h"] = round(r["kb_per_s"] * 3600 * 9 / 1e6, 2)
    print(json.dumps({"table": rows}, indent=1))


if __name__ == "__main__":
    main()
