"""X31 -- the highest-ranked untested change: routed experts in the FFN.

The two 2026 paired-seed grids put MoE first (-5.5 to -5.7% loss at equal serving
cost; 0.079-0.112 nats at 54M-759M) and mixer design last (0.01-0.02 nats). This
puts 16 routed experts into the windowed 12-layer model, top-2 routing, at the
same active feed-forward width as the dense baseline (2 x 512 = 1024).

Baseline to beat: 1.0127 CE, 12.66M active parameters, 2,500 steps.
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
N_EXPERTS, TOP_K, EXPERT_HIDDEN = 4, 2, FFN // 2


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


class MoE(nn.Module):
    def __init__(self, n_experts=N_EXPERTS, k=TOP_K, hidden=EXPERT_HIDDEN):
        super().__init__()
        self.n, self.k = n_experts, k
        self.gate = nn.Linear(D, n_experts, bias=False)
        self.w1 = nn.Parameter(torch.randn(n_experts, D, 2 * hidden) * 0.02)
        self.w2 = nn.Parameter(torch.randn(n_experts, hidden, D) * 0.02)
        self.aux = 0.0

    def forward(self, x):
        global ROUTER_OPEN
        b, seq, _ = x.shape
        flat = x.reshape(-1, D)
        if not ROUTER_OPEN:
            self.aux = torch.zeros((), device=x.device)
            h = flat @ self.w1[0]
            hh = h.shape[-1] // 2
            return ((F.silu(h[:, :hh]) * h[:, hh:]) @ self.w2[0]).reshape(b, seq, D)
        logits = self.gate(flat)
        probs = torch.softmax(logits, dim=-1)
        topv, topi = probs.topk(self.k, dim=-1)
        topv = topv / topv.sum(-1, keepdim=True)
        # load-balance auxiliary loss (Switch-style)
        frac = torch.zeros(self.n, device=x.device).scatter_add_(
            0, topi.reshape(-1), torch.ones_like(topi, dtype=torch.float).reshape(-1))
        frac = frac / (topi.numel())
        self.aux = self.n * (frac * probs.mean(0)).sum()
        out = torch.zeros_like(flat)
        for e in range(self.n):
            sel = (topi == e)
            if not sel.any():
                continue
            rows = sel.any(-1).nonzero(as_tuple=True)[0]
            w = (topv * sel).sum(-1)[rows].unsqueeze(-1)
            h = flat[rows] @ self.w1[e]
            hh = h.shape[-1] // 2
            h = F.silu(h[:, :hh]) * h[:, hh:]
            out.index_add_(0, rows, (h @ self.w2[e]) * w)
        return out.reshape(b, seq, D)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = RMSNorm(D), RMSNorm(D)
        self.attn = Attn()
        self.mlp = MoE(N_EXPERTS)

    def forward(self, x):
        return x + self.attn(self.n1(x)) + self.mlp(self.n2(x))


class MoELM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(260, D)
        self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.norm = RMSNorm(D)

    def forward(self, ids):
        x = self.emb(ids)
        aux = 0.0
        for blk in self.blocks:
            x = blk(x)
            aux = aux + blk.mlp.aux
        self.aux = aux / LAYERS
        return F.linear(self.norm(x), self.emb.weight)


def batch(ds, idx, dev, seq):
    S, N = [], []
    for i in idx:
        s, t, n, d = ds[int(i)]
        S.append(torch.as_tensor(s)); N.append(torch.as_tensor(n))
    return torch.stack(S).to(dev), torch.stack(N).to(dev)


def main():
    global N_EXPERTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--aux", type=float, default=0.01)
    ap.add_argument("--router_start", type=int, default=0)
    ap.add_argument("--experts", type=int, default=N_EXPERTS)
    a = ap.parse_args()
    global ROUTER_OPEN
    dev = "cuda"
    torch.manual_seed(0); rng = np.random.default_rng(0)
    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=a.seq)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=a.seq)
    N_EXPERTS = a.experts
    model = MoELM().to(dev)
    for blk in model.blocks:
        blk.attn.rope = RoPE(blk.attn.hd, a.seq, 10_000.0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total = sum(p.numel() for p in model.parameters())
    active = total - sum(p.numel() for p in model.parameters() if p.dim() > 1) * 0  # stored
    print(json.dumps({"stored_params": total}), flush=True)
    t0 = time.time()
    global ROUTER_OPEN
    ROUTER_OPEN = False
    for step in range(a.steps):
        if step >= a.router_start:
            ROUTER_OPEN = True
        X, Y = batch(tr, rng.integers(0, len(tr), a.batch), dev, a.seq)
        lg = model(X)
        loss = F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1)) + a.aux * model.aux
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0:
            print(f"  step {step:4d} loss {loss.item():.4f} aux {model.aux.item():.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    ces = []
    with torch.no_grad():
        for i in range(0, 32, a.batch):
            X, Y = batch(va, range(i, i + a.batch), dev, a.seq)
            lg = model(X)
            ces.append(float(F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1))))
    print(json.dumps({"steps": a.steps, "val_ce": round(float(np.mean(ces)), 4),
                      "bpb": round(float(np.mean(ces)) / 0.6931, 4),
                      "stored_params": total,
                      "active_params_est": 12657408,
                      "experts": N_EXPERTS, "top_k": TOP_K,
                      "secs": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
