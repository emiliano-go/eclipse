"""X32 -- the two-dimensional router: one softmax over (skip, expert) slots.

X16 in the cross-reference report: MoE routes across width (which expert), and
hyper-connections route across depth (which layer). This unifies them by adding a
"skip" slot to each layer's router, so a single softmax decides, per token and
per layer, whether to compute an expert or pass through.

  --skip off : plain top-2 MoE, every token computes exactly two experts
  --skip on  : top-2 over [skip, expert_0 ... expert_E-1]; skip means identity

Same weights, same expert count, same steps. The only difference is that the
router's choice set now spans depth and width at once.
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

D, LAYERS, FFN = 256, 12, 1024
N_EXPERTS, TOP_K, EXP_HIDDEN = 4, 2, FFN // 2


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.hd, self.n_heads = D // 4, 4
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.hd), RMSNorm(self.hd)
        self.rope = RoPE(self.hd, 4096, 10_000.0)

    def forward(self, x):
        b, seq, _ = x.shape
        pos = torch.arange(seq, device=x.device)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.rope(self.q_norm(q.view(b, seq, self.n_heads, self.hd).transpose(1, 2)), pos)
        k = self.rope(self.k_norm(k.view(b, seq, self.n_heads, self.hd).transpose(1, 2)), pos)
        v = v.view(b, seq, self.n_heads, self.hd).transpose(1, 2)
        y = windowed(q, k, v, 64)
        return self.out(y.transpose(1, 2).reshape(b, seq, -1))


class Router(nn.Module):
    """One softmax over skip + experts; skip makes the decision two-dimensional."""

    def __init__(self, skip):
        super().__init__()
        self.skip = skip
        n_slots = N_EXPERTS + (1 if skip else 0)
        self.gate = nn.Linear(D, n_slots, bias=False)
        # choosing an expert: slots 0..E-1; skip is the last slot
        self.w1 = nn.Parameter(torch.randn(N_EXPERTS, D, 2 * EXP_HIDDEN) * 0.02)
        self.w2 = nn.Parameter(torch.randn(N_EXPERTS, EXP_HIDDEN, D) * 0.02)
        self.aux = 0.0
        self.skip_rate = 0.0

    def forward(self, x):
        b, seq, _ = x.shape
        flat = x.reshape(-1, D)
        probs = torch.softmax(self.gate(flat), dim=-1)
        topv, topi = probs.topk(TOP_K, dim=-1)
        topv = topv / topv.sum(-1, keepdim=True)
        out = torch.zeros_like(flat)
        skipped = torch.zeros(flat.shape[0], dtype=torch.bool, device=x.device)
        for e in range(N_EXPERTS):
            sel = topi == e
            if not sel.any():
                continue
            rows = sel.any(-1).nonzero(as_tuple=True)[0]
            w = (topv * sel).sum(-1)[rows].unsqueeze(-1)
            h = flat[rows] @ self.w1[e]
            h = F.silu(h[:, :EXP_HIDDEN]) * h[:, EXP_HIDDEN:]
            out.index_add_(0, rows, (h @ self.w2[e]) * w)
        if self.skip:
            skip_pos = N_EXPERTS
            skipped = (topi == skip_pos).any(-1)
            # tokens that chose skip get no expert contribution at all
            out[skipped] = 0.0
        # load balance over non-skip slots
        counts = torch.zeros(N_EXPERTS + (1 if self.skip else 0), device=x.device)
        counts.scatter_add_(0, topi.reshape(-1), torch.ones_like(topi, dtype=torch.float).reshape(-1))
        counts = counts / topi.numel()
        self.aux = (N_EXPERTS + (1 if self.skip else 0)) * (counts * probs.mean(0)).sum()
        self.skip_rate = float(skipped.float().mean()) if self.skip else 0.0
        return out.reshape(b, seq, D)


class Block(nn.Module):
    def __init__(self, skip):
        super().__init__()
        self.n1, self.n2 = RMSNorm(D), RMSNorm(D)
        self.attn = Attn()
        self.mlp = Router(skip)

    def forward(self, x):
        return x + self.attn(self.n1(x)) + self.mlp(self.n2(x))


class LM(nn.Module):
    def __init__(self, skip):
        super().__init__()
        self.emb = nn.Embedding(260, D)
        self.blocks = nn.ModuleList([Block(skip) for _ in range(LAYERS)])
        self.norm = RMSNorm(D)
        self.skip_rate = 0.0

    def forward(self, ids):
        x = self.emb(ids)
        aux = 0.0
        for blk in self.blocks:
            x = blk(x)
            aux = aux + blk.mlp.aux
        self.aux = aux / LAYERS
        self.skip_rate = float(np.mean([b.mlp.skip_rate for b in self.blocks]))
        return F.linear(self.norm(x), self.emb.weight)


def batch(ds, idx, dev, seq):
    S, N = [], []
    for i in idx:
        s, t, n, d = ds[int(i)]
        S.append(torch.as_tensor(s)); N.append(torch.as_tensor(n))
    return torch.stack(S).to(dev), torch.stack(N).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", choices=["on", "off"], default="on")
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
    model = LM(a.skip == "on").to(dev)
    for blk in model.blocks:
        blk.attn.rope = RoPE(blk.attn.hd, a.seq, 10_000.0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    print(json.dumps({"skip": a.skip, "params": sum(p.numel() for p in model.parameters())}), flush=True)
    t0 = time.time()
    for step in range(a.steps):
        X, Y = batch(tr, rng.integers(0, len(tr), a.batch), dev, a.seq)
        lg = model(X)
        loss = F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1)) + a.aux * model.aux
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0:
            print(f"  [{a.skip}] step {step:4d} loss {loss.item():.4f} "
                  f"skip {model.skip_rate:.2f} ({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    ces = []
    with torch.no_grad():
        for i in range(0, 32, a.batch):
            X, Y = batch(va, range(i, i + a.batch), dev, a.seq)
            lg = model(X)
            ces.append(float(F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1))))
    print(json.dumps({"skip": a.skip, "steps": a.steps,
                      "val_ce": round(float(np.mean(ces)), 4),
                      "bpb": round(float(np.mean(ces)) / 0.6931, 4),
                      "skip_rate": round(model.skip_rate, 3),
                      "params": sum(p.numel() for p in model.parameters()),
                      "secs": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
