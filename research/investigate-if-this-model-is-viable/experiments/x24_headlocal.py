"""X24 -- head-local full attention (the November 2026 repair), at our scale.

2611.21917 finds the retrieval loss from block-sparse attention concentrates in a
few "blind" heads, and giving just those heads full attention recovers most of
it with no training. This applies the same structure to our windowed stack:
head 0 sees the whole prefix, heads 1..3 stay windowed.

Compared against the plain all-window 12-layer stack (0.9358 CE, section 29)
on the same data, steps and seed.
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

D, LAYERS, HEADS, FFN, WINDOW = 256, 12, 4, 1024, 64


def windowed(q, k, v, W):
    b, h, seq, hd = q.shape
    pad = (-seq) % W
    if pad:
        q = F.pad(q, (0, 0, 0, pad)); k = F.pad(k, (0, 0, 0, pad)); v = F.pad(v, (0, 0, 0, pad))
    n = q.shape[2]; nt = n // W
    qt = q.view(b, h, nt, W, hd); kt = k.view(b, h, nt, W, hd); vt = v.view(b, h, nt, W, hd)
    kprev = torch.cat([torch.zeros_like(kt[:, :, :1]), kt[:, :, :-1]], dim=2)
    vprev = torch.cat([torch.zeros_like(vt[:, :, :1]), vt[:, :, :-1]], dim=2)
    kk = torch.cat([kprev, kt], dim=3); vv = torch.cat([vprev, vt], dim=3)
    qi = torch.arange(W, device=q.device)[:, None]
    ki = torch.arange(2 * W, device=q.device)[None, :]
    mask = ki <= (qi + W)
    y = F.scaled_dot_product_attention(qt, kk, vv, attn_mask=mask[None, None])
    return y.reshape(b, h, n, hd)[:, :, :seq]


class HeadLocalAttn(nn.Module):
    def __init__(self, full_heads):
        super().__init__()
        self.full_heads = full_heads        # e.g. 1 -> head 0 is global
        self.n_heads, self.head_dim = HEADS, D // HEADS
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        self.rope = RoPE(self.head_dim, 4096, 10_000.0)

    def forward(self, x):
        b, seq, _ = x.shape
        pos = torch.arange(seq, device=x.device)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        hs, hd = self.n_heads, self.head_dim
        q = self.rope(self.q_norm(q.view(b, seq, hs, hd).transpose(1, 2)), pos)
        k = self.rope(self.k_norm(k.view(b, seq, hs, hd).transpose(1, 2)), pos)
        v = v.view(b, seq, hs, hd).transpose(1, 2)
        y = windowed(q, k, v, WINDOW)
        if self.full_heads:
            nf = self.full_heads
            yg = F.scaled_dot_product_attention(q[:, :nf], k[:, :nf], v[:, :nf], is_causal=True)
            y = torch.cat([yg, y[:, self.full_heads:]], dim=1)
        return self.out(y.transpose(1, 2).reshape(b, seq, -1))


class Block(nn.Module):
    def __init__(self, full_heads):
        super().__init__()
        self.n1, self.n2 = RMSNorm(D), RMSNorm(D)
        self.attn = HeadLocalAttn(full_heads)
        self.mlp = SwiGLU(type("C", (), {"d_model": D, "ffn_hidden": FFN})())

    def forward(self, x):
        return x + self.attn(self.n1(x)) + self.mlp(self.n2(x))


class LM(nn.Module):
    def __init__(self, full_heads):
        super().__init__()
        self.emb = nn.Embedding(260, D)
        self.blocks = nn.ModuleList([Block(full_heads) for _ in range(LAYERS)])
        self.norm = RMSNorm(D)

    def forward(self, ids):
        x = self.emb(ids)
        for blk in self.blocks:
            x = blk(x)
        return F.linear(self.norm(x), self.emb.weight)


def windows(ds, idx, dev):
    S, N = [], []
    for i in idx:
        s, t, n, d = ds[int(i)]
        S.append(torch.as_tensor(s)); N.append(torch.as_tensor(n))
    return torch.stack(S).to(dev), torch.stack(N).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-heads", type=int, default=1)
    ap.add_argument("--steps", type=int, default=2500)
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
    model = LM(a.full_heads).to(dev)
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
            print(f"  [full={a.full_heads}] step {step:4d} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    ces = []
    with torch.no_grad():
        for i in range(0, min(64, len(va)), a.batch):
            X, Y = windows(va, range(i, min(i + a.batch, len(va))), dev)
            lg = model(X)
            ces.append(float(F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1))))
    ce = float(np.mean(ces))
    print(json.dumps({"full_heads": a.full_heads, "steps": a.steps, "seq": a.seq,
                      "val_ce": round(ce, 4), "bpb": round(ce / 0.6931, 4),
                      "params": sum(p.numel() for p in model.parameters()),
                      "secs": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
