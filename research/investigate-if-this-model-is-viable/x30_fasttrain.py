"""X30 -- does the 4.5x speedup change what the model learns?

Same 12-layer model, data, seed and steps; only the execution config differs:

  fp32      dense SDPA in float32          (the previous default)
  fast      dense SDPA + compile + bf16    (the measured 4.5x configuration)

Compares validation CE and wall-clock. A speedup that changes the loss is not a
speedup, it is a different experiment.
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "experiments")
from byte_agent.shards import TargetDataset  # noqa: E402
from x29_speed import LM  # noqa: E402


def batch(ds, idx, dev):
    S, N = [], []
    for i in idx:
        s, t, n, d = ds[int(i)]
        S.append(torch.as_tensor(s)); N.append(torch.as_tensor(n))
    return torch.stack(S).to(dev), torch.stack(N).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fp32", "fast"], default="fast")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0); rng = np.random.default_rng(0)
    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=a.seq)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=a.seq)
    model = LM("dense" if a.mode == "fast" else "dense").to(dev)
    if a.mode == "fast":
        model = torch.compile(model, mode="reduce-overhead")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    t0 = time.time()
    for step in range(a.steps):
        X, Y = batch(tr, rng.integers(0, len(tr), a.batch), dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(a.mode == "fast")):
            lg = model(X)
            loss = F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 200 == 0:
            print(f"  [{a.mode}] step {step} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    ces = []
    with torch.no_grad():
        for i in range(0, 32, a.batch):
            X, Y = batch(va, range(i, i + a.batch), dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(a.mode == "fast")):
                lg = model(X)
            ces.append(float(F.cross_entropy(lg.float().reshape(-1, 260), Y.reshape(-1))))
    print(json.dumps({"mode": a.mode, "steps": a.steps, "val_ce": round(float(np.mean(ces)), 4),
                      "secs": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
