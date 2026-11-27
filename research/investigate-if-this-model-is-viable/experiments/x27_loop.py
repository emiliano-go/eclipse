"""X27 -- the GLM-5.4 trick at our scale: loop the middle blocks twice.

Four of the twelve windowed blocks execute twice with shared weights (+1 window
of KV, zero new parameters). Following GLM-5.4, each looped layer gets a
per-pass gate that scales how much of the candidate update is written into the
residual: the first pass writes conservatively, the second opens up, because
naive looping blows up activation norms.

Baseline for comparison: the same 12-layer windowed model, 2,500 steps, 1.0127 CE.
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "experiments")
from byte_agent.model import RMSNorm, SwiGLU  # noqa: E402
from byte_agent.shards import TargetDataset  # noqa: E402
from x24_headlocal import HeadLocalAttn  # noqa: E402

D, LAYERS, FFN = 256, 12, 1024
LOOP_START, LOOP_END = 4, 8          # layers [4,8) run twice


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = RMSNorm(D), RMSNorm(D)
        self.attn = HeadLocalAttn(0)     # all-window, matches the baseline
        self.mlp = SwiGLU(type("C", (), {"d_model": D, "ffn_hidden": FFN})())

    def delta(self, x):
        return self.attn(self.n1(x)) + self.mlp(self.n2(x))

    def forward(self, x):
        return x + self.delta(x)


class LoopLM(nn.Module):
    def __init__(self, n_passes, layers=12):
        super().__init__()
        self.n_passes = n_passes
        self.emb = nn.Embedding(260, D)
        self.blocks = nn.ModuleList([Block() for _ in range(layers)])
        self.norm = RMSNorm(D)
        # per-pass write gates on the looped span, GLM-style: first pass small
        self.gates = nn.Parameter(torch.tensor(
            [[-2.0, 2.0] for _ in range(LOOP_END - LOOP_START)]))

    def forward(self, ids):
        x = self.emb(ids)
        for i, blk in enumerate(self.blocks):
            if self.n_passes == 2 and LOOP_START <= i < LOOP_END:
                for p in range(2):
                    g = torch.sigmoid(self.gates[i - LOOP_START, p])
                    x = x + g * blk.delta(x)
            else:
                x = x + blk.delta(x)
        return F.linear(self.norm(x), self.emb.weight)


def windows(ds, idx, dev):
    S, N = [], []
    for i in idx:
        s, t, n, d = ds[int(i)]
        S.append(torch.as_tensor(s)); N.append(torch.as_tensor(n))
    return torch.stack(S).to(dev), torch.stack(N).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", type=int, default=2, choices=[1, 2])
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--loop-start", type=int, default=4)
    ap.add_argument("--loop-end", type=int, default=8)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0); rng = np.random.default_rng(0)
    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=a.seq)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=a.seq)
    global LOOP_START, LOOP_END
    LOOP_START, LOOP_END = a.loop_start, a.loop_end
    model = LoopLM(a.passes, a.layers).to(dev)
    import byte_agent.model as BM
    for blk in model.blocks:
        blk.attn.rope = BM.RoPE(blk.attn.head_dim, a.seq, 10_000.0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    t0 = time.time()
    for step in range(a.steps):
        X, Y = windows(tr, rng.integers(0, len(tr), a.batch), dev)
        lg = model(X)
        loss = F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if a.save and step and step % 500 == 0:
            torch.save({"model": model.state_dict()}, a.save)
        if step % 250 == 0:
            print(f"  [passes={a.passes}] step {step:4d} loss {loss.item():.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    ces = []
    with torch.no_grad():
        for i in range(0, min(64, len(va)), a.batch):
            X, Y = windows(va, range(i, min(i + a.batch, len(va))), dev)
            lg = model(X)
            ces.append(float(F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1))))
    ce = float(np.mean(ces))
    gates = torch.sigmoid(model.gates).tolist()
    print(json.dumps({"passes": a.passes, "layers": a.layers, "loop": [a.loop_start, a.loop_end], "val_ce": round(ce, 4),
                      "bpb": round(ce / 0.6931, 4),
                      "gates": [[round(g, 3) for g in row] for row in gates],
                      "params": sum(p.numel() for p in model.parameters()),
                      "secs": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
