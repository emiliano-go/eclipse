"""X22 -- does depth-addressing help once the stack is deep?

12-layer windowed stack on real byte text, with and without DCA-style
depth mixing: each block reads a learned softmax-weighted combination of every
earlier block's output instead of only the running residual sum.

At 6 layers this lost (+0.024 CE, section 16). Depth dilution grows with L, so
if the mechanism is real it should show here.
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
from x19_tiled import TiledAttn  # noqa: E402

D, LAYERS, FFN = 256, 12, 1024


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = RMSNorm(D), RMSNorm(D)
        self.attn = TiledAttn("tiled")
        self.mlp = SwiGLU(type("C", (), {"d_model": D, "ffn_hidden": FFN})())

    def forward(self, x):
        return x + self.attn(self.n1(x)) + self.mlp(self.n2(x))


class DepthLM(nn.Module):
    def __init__(self, dca):
        super().__init__()
        self.dca = dca
        self.emb = nn.Embedding(260, D)
        self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        if dca:
            self.alpha = nn.Parameter(torch.zeros(LAYERS, LAYERS + 1))
            with torch.no_grad():
                for L in range(LAYERS):
                    self.alpha[L, L] = 4.0          # start ~ residual behaviour
        self.norm = RMSNorm(D)

    def forward(self, ids):
        x = self.emb(ids)
        outs = [x]
        for L, blk in enumerate(self.blocks):
            if self.dca:
                w = torch.softmax(self.alpha[L, :len(outs)], dim=0)
                inp = sum(w[k] * outs[k] for k in range(len(outs)))
            else:
                inp = outs[-1]
            x = blk(inp)
            outs.append(x)
        return F.linear(self.norm(outs[-1]), self.emb.weight)


def windows(ds, idx, dev):
    S, N = [], []
    for i in idx:
        s, t, n, d = ds[int(i)]
        S.append(torch.as_tensor(s)); N.append(torch.as_tensor(n))
    return torch.stack(S).to(dev), torch.stack(N).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dca", action="store_true")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--save", default="")
    ap.add_argument("--resume", default="")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0); rng = np.random.default_rng(0)
    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=a.seq)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=a.seq)
    model = DepthLM(a.dca).to(dev)
    import byte_agent.model as BM
    for blk in model.blocks:
        blk.attn.rope = BM.RoPE(blk.attn.head_dim, a.seq, 10_000.0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
    t0 = time.time()
    for step in range(a.steps):
        X, Y = windows(tr, rng.integers(0, len(tr), a.batch), dev)
        lg = model(X)
        loss = F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if a.save and step and step % 500 == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict()}, a.save)
        if step % 250 == 0:
            tag = "dca" if a.dca else "plain"
            print(f"  [{tag}] step {step:4d} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    ces = []
    with torch.no_grad():
        for i in range(0, min(64, len(va)), a.batch):
            X, Y = windows(va, range(i, min(i + a.batch, len(va))), dev)
            lg = model(X)
            ces.append(float(F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1))))
    ce = float(np.mean(ces))
    print(json.dumps({"dca": a.dca, "layers": LAYERS, "steps": a.steps,
                      "val_ce": round(ce, 4), "bpb": round(ce / 0.6931, 4),
                      "params": sum(p.numel() for p in model.parameters()),
                      "secs": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
