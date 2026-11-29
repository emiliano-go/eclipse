"""Sweep batch geometry at fixed bytes per step, and find the utilisation wall.

At d=256/B=4/accum=8 the step moves 32,768 bytes in 0.92 s, which is about
2.6 TFLOP/s on a card that does far more: the matmuls are skinny (four 1024
token rows against a 256-wide model), so the GPU spends its time on small
kernels. Two scheduling knobs raise the arithmetic intensity without
changing the model:

  * fewer, larger micro-steps (batch x accum), and
  * longer documents, which cost almost nothing here because the attention
    is banded (window + sinks + tile), not quadratic in T.

Attention is O(T * window), so a 4,096-byte document does four times the
linear-layer work per kernel launch for roughly the same attention work.

    python bench_stepgeo.py --arm lean

Each point keeps bytes per step constant at --bytes so the KB/s numbers are
directly comparable; the peak allocation is reported so the wall is visible.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v6 import Loom6, PersistentIndex  # noqa: E402
from v2 import SharedPool  # noqa: E402
from runv4 import ARMS, plant_random_repeats  # noqa: E402
from runwide import ARM_OVERRIDES  # noqa: E402
from textshards import PlainDataset  # noqa: E402


def open_ds(path, seq_len):
    fmt = json.loads((Path(path) / "manifest.json").read_text()).get("format", "")
    cls = PlainDataset if fmt == "plain-symbols-v1" else TargetDataset
    return cls(path, seq_len=seq_len)


DEFAULT_SWEEP = [
    (4, 8, 1024),
    (8, 4, 1024),
    (16, 2, 1024),
    (4, 4, 2048),
    (8, 2, 2048),
    (2, 4, 4096),
    (4, 2, 4096),
    (32, 1, 1024),
    (8, 1, 4096),
]


def build(a, arm):
    torch.manual_seed(0)
    heads = max(1, a.d // 32)
    ov = dict(ARMS["full"])
    ov.update(ARM_OVERRIDES[arm])
    model = Loom6(d=a.d, layers=a.layers, heads=heads, tile=a.tile, **ov).to("cuda")
    if arm == "smallmoe":
        model.pool = SharedPool(a.d, a.layers, experts=2, hidden=2 * a.d).to("cuda")
    model.train()
    return model


def measure(a, arm, trs, batch, accum, seq_len, steps=2):
    model = build(a, arm)
    pidx = PersistentIndex(table_bits=18, d=a.d, device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    tr = trs[seq_len]
    rng = np.random.default_rng(0)

    def one_step():
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            docs = rng.integers(0, len(tr), batch)
            ids = torch.stack([torch.as_tensor(tr[int(i)][0])[:seq_len] for i in docs])
            ids = plant_random_repeats(ids, rng, a.repeat_frac)
            ids_cpu = ids.cpu()
            ids = ids.to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(ids, ids_cpu=ids_cpu, persistent_index=pidx)
                lg = out[0] if isinstance(out, tuple) else out
                ce = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(),
                                     ids[:, 1:].reshape(-1))
            (ce / accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    rec = {"batch": batch, "accum": accum, "seq_len": seq_len,
           "bytes_per_step": batch * accum * seq_len}
    try:
        one_step()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(steps):
            one_step()
        torch.cuda.synchronize()
        per = (time.time() - t0) / steps
        bps = batch * accum * seq_len / per
        rec.update({"s_per_step": round(per, 3), "kb_per_s": round(bps / 1000, 1),
                    "peak_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20),
                    "gflop_per_s": round(6 * sum(p.numel() for p in model.parameters())
                                         * bps / 1e9, 0)})
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    del model, opt, pidx
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--arm", default="lean", choices=sorted(ARM_OVERRIDES))
    ap.add_argument("--repeat_frac", type=float, default=0.3)
    ap.add_argument("--mem_gib", type=float, default=7.2)
    ap.add_argument("--sweep", default="")
    ap.add_argument("--data_dir", default="/data/ornith-byte/plain/ts-train")
    a = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(a.mem_gib / 8.0, 0)
    sweep = DEFAULT_SWEEP
    if a.sweep:
        sweep = [tuple(int(x) for x in spec.split("x")) for spec in a.sweep.split(",")]

    trs = {}
    for _, _, sl in sweep:
        if sl not in trs:
            trs[sl] = open_ds(a.data_dir, sl)

    rows = []
    best = 0.0
    for batch, accum, seq_len in sweep:
        rec = measure(a, a.arm, trs, batch, accum, seq_len)
        rec["arm"] = a.arm
        if rec.get("kb_per_s"):
            best = max(best, rec["kb_per_s"])
            rec["x_over_B4A8"] = round(rec["kb_per_s"] / 35.7, 2)
        rows.append(rec)
        print(json.dumps(rec), flush=True)
    print(json.dumps({"arm": a.arm, "best_kb_per_s": best, "table": rows}, indent=1))


if __name__ == "__main__":
    main()
