"""LOOM v1 harness: train a config, then measure the context-scaling curve.

The monotonicity protocol: one fixed 64k stream; for each context length L the
model sees prefix = S[:L-1024] followed by the SAME final 1024 target bytes.
CE on those fixed targets as L grows isolates the pure effect of context —
the target text never changes. The uniform-random control must stay flat.

Prints one JSON line per stage, unbuffered.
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
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable")
from byte_agent.shards import TargetDataset  # noqa: E402
from loom.model import Loom, EntropyModel, segment  # noqa: E402

TRIGRAM = "/data/ornith-byte/psam_trigram.npy"


def build_stream(ds, total):
    buf, i, n = [], 0, 0
    while n < total:
        s = torch.as_tensor(ds[i % len(ds)][0])
        buf.append(s)
        n += s.shape[0]
        i += 1
    return torch.cat(buf)[:total]


def forward_ce(model, ent, ids, tail=1024):
    patches = segment(ent.entropy(ids))
    t0 = time.time()
    torch.cuda.synchronize()
    lg = model(ids, patches)
    torch.cuda.synchronize()
    dt = time.time() - t0
    T = ids.shape[0]
    lo = max(T - tail, 1)          # first target position (never 0)
    preds = lg[lo - 1:T - 1]
    targets = ids[lo:T]
    ce = float(F.cross_entropy(preds.reshape(-1, 260), targets.reshape(-1)))
    return ce, dt * 1000.0 / T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=["window", "flat", "hierarchy"], required=True)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--stream", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    ent = EntropyModel(TRIGRAM)
    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)

    if a.config == "window":
        model = Loom(d=a.d, layers=a.layers, use_memory=False).to(dev)
    elif a.config == "flat":
        model = Loom(d=a.d, layers=a.layers, use_memory=True, levels=1, branch=1).to(dev)
    else:
        model = Loom(d=a.d, layers=a.layers, use_memory=True, levels=4, branch=4).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(json.dumps({"config": a.config, "stage": "init", "params": n_params}), flush=True)

    slow_params = list(model.slow.parameters()) if model.slow is not None else []
    fast_params = [p for p in model.parameters() if all(p is not q for q in slow_params)]
    opt = torch.optim.AdamW(
        [{"params": fast_params, "lr": a.lr},
         {"params": slow_params, "lr": a.lr * 0.3}],
        weight_decay=0.01)
    t0 = time.time()
    for st in range(a.steps):
        base = (st * 2048) % (len(tr) * 1024 - a.stream - 1)
        ids = build_stream(tr, base + a.stream)[base:base + a.stream].to(dev)
        patches = segment(ent.entropy(ids))
        lg = model(ids, patches)
        loss = F.cross_entropy(lg[:-1].reshape(-1, 260), ids[1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if st % 100 == 0:
            print(f"  [{a.config}] step {st} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
    print(json.dumps({"config": a.config, "stage": "train_done",
                       "final_loss": round(float(loss), 4),
                       "ms_per_step": round((time.time() - t0) * 1000 / a.steps, 1)}), flush=True)

    model.eval()
    with torch.no_grad():
        # standard val CE at 1k for comparability with earlier models
        ces = []
        for i in range(8):
            ids = torch.as_tensor(va[i][0]).to(dev)
            ce, _ = forward_ce(model, ent, ids, tail=1024)
            ces.append(ce)
        print(json.dumps({"config": a.config, "stage": "val", "val_ce_1k": round(float(np.mean(ces)), 4)}),
              flush=True)

        # the monotonicity protocol: fixed target, growing prefix
        full = build_stream(va, 65536).to(dev)
        target = full[-1024:]
        lengths = [1024, 4096, 16384, 65536]
        for L in lengths:
            ids = torch.cat([full[:L - 1024], target])
            torch.cuda.reset_peak_memory_stats()
            ce, ms = forward_ce(model, ent, ids, tail=1024)
            peak = torch.cuda.max_memory_allocated() / 2 ** 20
            print(json.dumps({"config": a.config, "stage": "curve", "L": L,
                              "ce_fixed_target": round(ce, 4),
                              "ms_per_tok": round(ms, 4),
                              "peak_mib": round(peak, 1)}), flush=True)

        # uniform-random control: must stay flat
        g = torch.Generator().manual_seed(7)
        rnd = torch.randint(0, 256, (65536,), generator=g).to(dev)
        rtarget = rnd[-1024:]
        for L in [1024, 16384, 65536]:
            ids = torch.cat([rnd[:L - 1024], rtarget])
            ce, ms = forward_ce(model, ent, ids, tail=1024)
            print(json.dumps({"config": a.config, "stage": "random_control", "L": L,
                              "ce_fixed_target": round(ce, 4)}), flush=True)
    torch.save({"model": model.state_dict(), "config": a.config},
               f"/data/ornith-byte/loom_{a.config}.pt")
    print(json.dumps({"config": a.config, "stage": "done"}), flush=True)


if __name__ == "__main__":
    main()
