"""Width-parameterised training run on the fixed loop.

runv6 hardcodes d=128 and the default tile=64, which issues sixteen kernel
launches per 1024-byte document and leaves the GPU idle: measured 11.3 KB/s
against 49.3 KB/s for the same math at tile=1024 (logits agree to 5.3e-05).
The band mask anchors rows to TILE=64 and the index store keeps one summary
per TILE, so the wider query block is a scheduling choice, not a different
model.

Gradient accumulation raises the effective batch without raising activation
memory, which is the binding constraint: 16x1024 already overflows 8 GB.

Nine hours at d=192 is ~0.98 GB of bytes, 142 bytes/parameter, near the
compute-optimal ratio for English. At d=128 the same nine hours are 516
bytes/parameter, data-rich and capacity-bound, so the wider model is the
better use of a fixed clock (bench_train_rate.py).
"""
import argparse
import json
import math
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

dev = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--steps", type=int, default=10 ** 9)
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--pc_weight", type=float, default=0.1)
    ap.add_argument("--repeat_frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/data/ornith-byte/loom9_d192.pt")
    ap.add_argument("--log", default=None)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)

    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)

    heads = max(1, a.d // 32)
    model = Loom6(d=a.d, layers=a.layers, heads=heads, tile=a.tile, **ARMS["full"]).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    pidx = PersistentIndex(table_bits=18, d=a.d, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)

    def emit(rec):
        line = json.dumps(rec)
        print(line, flush=True)
        if a.log:
            with open(a.log, "a") as f:
                f.write(line + "\n")

    emit({"stage": "init", "d": a.d, "heads": heads, "layers": a.layers,
          "params": nparam, "tile": a.tile, "batch": a.batch, "accum": a.accum,
          "effective_bytes_per_step": a.batch * 1024 * a.accum,
          "lr": a.lr, "steps_budget": a.steps, "minutes_budget": a.minutes})

    def eval_ce(n=8):
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for i in range(n):
                ids = torch.as_tensor(va[i % len(va)][0])[None].to(dev)
                lg = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx.clone())
                if isinstance(lg, tuple):
                    lg = lg[0]
                tot += float(F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(),
                                             ids[:, 1:].reshape(-1)))
        model.train()
        return tot / n

    t0 = time.time()
    deadline = t0 + a.minutes * 60
    best = float("inf")
    st = 0
    model.train()
    while st < a.steps and time.time() < deadline:
        for g in opt.param_groups:
            lr = a.lr * min(1.0, (st + 1) / a.warmup)
            frac = min(1.0, (time.time() - t0) / (a.minutes * 60))
            g["lr"] = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        opt.zero_grad(set_to_none=True)
        ce_acc = 0.0
        for _ in range(a.accum):
            docs = rng.integers(0, len(tr), a.batch)
            ids = torch.stack([torch.as_tensor(tr[int(i)][0])[:1024] for i in docs])
            ids = plant_random_repeats(ids, rng, a.repeat_frac).to(dev)
            ids_cpu = ids.cpu()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(ids, ids_cpu=ids_cpu, persistent_index=pidx)
                lg, bank_reads = out if isinstance(out, tuple) else (out, [])
                ce = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(),
                                     ids[:, 1:].reshape(-1))
                loss = ce / a.accum
                if bank_reads:
                    try:
                        loss = loss + a.pc_weight * model.predictive_coding_loss(bank_reads) / a.accum
                    except Exception:
                        pass
            loss.backward()
            ce_acc += float(ce)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        st += 1
        if st % 50 == 0:
            el = time.time() - t0
            emit({"stage": "train", "step": st, "ce": round(ce_acc / a.accum, 4),
                  "elapsed_s": round(el), "kb_per_s": round(st * a.batch * 1024 * a.accum / el / 1000, 1),
                  "mb_seen": round(st * a.batch * 1024 * a.accum / 1e6, 1)})
        if st % a.eval_every == 0:
            ce_v = eval_ce()
            emit({"stage": "eval", "step": st, "val_ce": round(ce_v, 4),
                  "elapsed_s": round(time.time() - t0)})
            if ce_v < best:
                best = ce_v
                torch.save({"model": model.state_dict(), "arm": "v9_wide",
                            "d": a.d, "layers": a.layers, "heads": heads, "tile": a.tile,
                            "steps": st, "val_ce": ce_v}, a.out)
            torch.save({"model": model.state_dict(), "arm": "v9_wide", "d": a.d,
                        "layers": a.layers, "heads": heads, "tile": a.tile,
                        "steps": st, "val_ce": ce_v}, a.out.replace(".pt", "_last.pt"))
    ce_v = eval_ce()
    emit({"stage": "final", "step": st, "val_ce": round(ce_v, 4),
          "best": round(best, 4), "elapsed_s": round(time.time() - t0),
          "mb_seen": round(st * a.batch * 1024 * a.accum / 1e6, 1),
          "bytes_per_param": round(st * a.batch * 1024 * a.accum / nparam)})
    torch.save({"model": model.state_dict(), "arm": "v9_wide", "d": a.d,
                "layers": a.layers, "heads": heads, "tile": a.tile,
                "steps": st, "val_ce": ce_v}, a.out)


if __name__ == "__main__":
    main()
