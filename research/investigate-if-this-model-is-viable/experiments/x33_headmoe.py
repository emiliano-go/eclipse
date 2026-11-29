"""X33 -- four ways to give the heads their own specialists.

  baseline   dense FFN, all four heads always on           (1.0127 reference)
  headmoe    each head owns a bank of 4 experts (top-1)    -- option A
  headroute  router picks 2 of 4 heads per token           -- option B/C
  pairroute  one router over 16 (head, expert) pairs       -- option D

Active feed-forward width is held at the baseline 1024 in every arm; only how it
is partitioned changes. This is the comparison the cross-reference report asks
for: heads as a routing axis, experts as a routing axis, and both at once.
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
from byte_agent.model import RMSNorm, RoPE, SwiGLU  # noqa: E402
from byte_agent.shards import TargetDataset  # noqa: E402
from x24_headlocal import windowed  # noqa: E402

D, LAYERS, HEADS, FFN = 256, 12, 4, 1024
HD = D // HEADS
N_EXP = 4                 # experts per head (headmoe) or per layer (pairroute)
EXP_H = FFN // HEADS      # 256, so 4 heads x 1 expert = 1024 active


class HeadAttn(nn.Module):
    """Per-head outputs kept separate, because the FFN now depends on the head."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.ModuleList([nn.Linear(HD, D, bias=False) for _ in range(HEADS)])
        self.q_norm, self.k_norm = RMSNorm(HD), RMSNorm(HD)
        self.rope = RoPE(HD, 4096, 10_000.0)

    def forward(self, x):
        b, seq, _ = x.shape
        pos = torch.arange(seq, device=x.device)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.rope(self.q_norm(q.view(b, seq, HEADS, HD).transpose(1, 2)), pos)
        k = self.rope(self.k_norm(k.view(b, seq, HEADS, HD).transpose(1, 2)), pos)
        v = v.view(b, seq, HEADS, HD).transpose(1, 2)
        y = windowed(q, k, v, 64)                       # (b, H, seq, hd)
        return [self.out[h](y[:, h]) for h in range(HEADS)]


class Expert(nn.Module):
    def __init__(self, hidden=EXP_H):
        super().__init__()
        self.w1 = nn.Linear(D, 2 * hidden, bias=False)
        self.w2 = nn.Linear(hidden, D, bias=False)

    def forward(self, x):
        h = self.w1(x)
        return self.w2(F.silu(h[..., :EXP_H]) * h[..., EXP_H:])


class HeadMoE(nn.Module):
    """A: each head owns a bank of experts; its own output picks one."""

    def __init__(self):
        super().__init__()
        self.banks = nn.ModuleList([nn.ModuleList([Expert() for _ in range(N_EXP)])
                                    for _ in range(HEADS)])
        self.gates = nn.ModuleList([nn.Linear(D, N_EXP, bias=False) for _ in range(HEADS)])

    def forward(self, heads):
        out = 0.0
        for h, o in enumerate(heads):
            g = torch.softmax(self.gates[h](o), dim=-1)     # (b, seq, E)
            top1 = g.argmax(-1)                             # (b, seq)
            contrib = 0.0
            for e in range(N_EXP):
                mask = (top1 == e).float().unsqueeze(-1)
                contrib = contrib + mask * g[..., e:e + 1] * self.banks[h][e](o)
            out = out + o + contrib
        return out


class HeadRoute(nn.Module):
    """B/C: heads are the experts; the router chooses which heads compute."""

    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(D, HEADS, bias=False)
        self.ffn = SwiGLU(type("C", (), {"d_model": D, "ffn_hidden": FFN})())
        self.aux = 0.0

    def forward(self, heads, x):
        g = torch.softmax(self.gate(x), dim=-1)           # (b, seq, H)
        topv, topi = g.topk(2, dim=-1)
        topv = topv / topv.sum(-1, keepdim=True)
        out = 0.0
        for h in range(HEADS):
            w = (topv * (topi == h)).sum(-1, keepdim=True)
            out = out + w * heads[h]
        frac = torch.zeros(HEADS, device=x.device).scatter_add_(
            0, topi.reshape(-1), torch.ones_like(topi, dtype=torch.float).reshape(-1))
        self.aux = HEADS * ((frac / topi.numel()) * g.mean(0)).sum()
        return out + self.ffn(x)


class PairRoute(nn.Module):
    """D: one router over (head, expert) pairs; the expert is chosen per head."""

    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList([Expert() for _ in range(N_EXP)])
        self.hgate = nn.Linear(D, HEADS, bias=False)
        self.egate = nn.Linear(D, N_EXP, bias=False)
        self.aux = 0.0

    def forward(self, heads, x):
        hs = torch.softmax(self.hgate(x), dim=-1)          # (b, seq, H)
        es = torch.softmax(self.egate(x), dim=-1)          # (b, seq, E)
        pair = hs.unsqueeze(-1) * es.unsqueeze(-2)         # (b, seq, H, E) additive in log space
        flat = pair.reshape(*pair.shape[:-2], HEADS * N_EXP)
        topv, topi = flat.topk(HEADS, dim=-1)              # H pairs active = 1024 width
        topv = topv / topv.sum(-1, keepdim=True)
        out = 0.0
        for h in range(HEADS):
            out = out + heads[h]
        for e in range(N_EXP):
            sel = (topi // N_EXP == e)
            if not sel.any():
                continue
            w = (topv * sel).sum(-1, keepdim=True)
            out = out + w * self.experts[e](x)
        self.aux = 0.0
        return out


class Block(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.n1, self.n2 = RMSNorm(D), RMSNorm(D)
        self.attn = HeadAttn()
        if mode == "baseline":
            self.ffn = SwiGLU(type("C", (), {"d_model": D, "ffn_hidden": FFN})())
        elif mode == "headmoe":
            self.ffn = HeadMoE()
        elif mode == "headroute":
            self.ffn = HeadRoute()
        else:
            self.ffn = PairRoute()

    def forward(self, x):
        heads = self.attn(self.n1(x))
        if self.mode == "baseline":
            return x + sum(heads) + self.ffn(self.n2(x))
        if self.mode == "headmoe":
            return x + self.ffn(heads)
        return x + self.ffn(heads, self.n2(x))


class LM(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.emb = nn.Embedding(260, D)
        self.blocks = nn.ModuleList([Block(mode) for _ in range(LAYERS)])
        self.norm = RMSNorm(D)
        self.aux = 0.0

    def forward(self, ids):
        x = self.emb(ids)
        aux = 0.0
        for blk in self.blocks:
            x = blk(x)
            if hasattr(blk.ffn, "aux"):
                aux = aux + blk.ffn.aux
        self.aux = aux / LAYERS
        return F.linear(self.norm(x), self.emb.weight)


def batch(ds, idx, dev, seq):
    S, N = [], []
    for i in idx:
        s, t, n, d = ds[int(i)]
        S.append(torch.as_tensor(s)); N.append(torch.as_tensor(n))
    return torch.stack(S).to(dev), torch.stack(N).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "headmoe", "headroute", "pairroute"], default="headmoe")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--aux", type=float, default=0.01)
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0); rng = np.random.default_rng(0)
    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=a.seq)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=a.seq)
    model = LM(a.mode).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    print(json.dumps({"mode": a.mode, "params": sum(p.numel() for p in model.parameters())}), flush=True)
    t0 = time.time()
    for step in range(a.steps):
        X, Y = batch(tr, rng.integers(0, len(tr), a.batch), dev, a.seq)
        lg = model(X)
        loss = F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1)) + a.aux * model.aux
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0:
            print(f"  [{a.mode}] step {step:4d} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    ces = []
    with torch.no_grad():
        for i in range(0, 32, a.batch):
            X, Y = batch(va, range(i, i + a.batch), dev, a.seq)
            lg = model(X)
            ces.append(float(F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1))))
    print(json.dumps({"mode": a.mode, "steps": a.steps,
                      "val_ce": round(float(np.mean(ces)), 4),
                      "bpb": round(float(np.mean(ces)) / 0.6931, 4),
                      "params": sum(p.numel() for p in model.parameters()),
                      "secs": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
