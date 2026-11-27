"""X20 -- real-text validation of the tiled window.

Trains the same model on native byte symbols from targets/train-full with
(a) dense causal attention and (b) tiled windowed attention, then compares
held-out cross-entropy on val-full. This is the check that the tiling is not
just good at a synthetic recall task.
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
import x19_tiled as X  # noqa: E402


def windows(ds, idx, dev):
    S, N = [], []
    for i in idx:
        s, t, n, d = ds[int(i)]
        S.append(torch.as_tensor(s)); N.append(torch.as_tensor(n))
    return torch.stack(S).to(dev), torch.stack(N).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "tiled"], required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--save", default="")
    ap.add_argument("--resume", default="")
    a = ap.parse_args()
    X.SEQ = a.seq
    dev = "cuda"
    torch.manual_seed(0); rng = np.random.default_rng(0)
    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=a.seq)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=a.seq)
    model = X.LM(a.mode).to(dev)
    import byte_agent.model as BM
    for blk in model.blocks:
        blk.attn.rope = BM.RoPE(blk.attn.head_dim, a.seq, 10_000.0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
    t0 = time.time()
    for step in range(a.steps):
        X_, Y_ = windows(tr, rng.integers(0, len(tr), a.batch), dev)
        lg = model(X_)
        loss = F.cross_entropy(lg.reshape(-1, 260), Y_.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if a.save and step and step % 500 == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict()}, a.save)
        if step % 250 == 0:
            print(f"  [{a.mode}] step {step:4d} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    ces = []
    with torch.no_grad():
        for i in range(0, min(64, len(va)), a.batch):
            X_, Y_ = windows(va, range(i, min(i + a.batch, len(va))), dev)
            lg = model(X_)
            ces.append(float(F.cross_entropy(lg.reshape(-1, 260), Y_.reshape(-1))))
    ce = float(np.mean(ces))
    print(json.dumps({"mode": a.mode, "seq": a.seq, "steps": a.steps,
                      "val_ce": round(ce, 4), "bpb": round(ce / 0.6931, 4),
                      "secs": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
