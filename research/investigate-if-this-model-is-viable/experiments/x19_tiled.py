"""X19 -- windowed attention built from the same fused kernel, by tiling.

flex_attention was slower than dense SDPA because its Triton kernel is generic.
This implementation keeps SDPA (the fast kernel) and gets the window by cutting
the sequence into tiles: each query tile attends to its own keys plus the
previous tile, with a causal mask over that 2W span. Masked tiles are never
computed, so cost is O(n * 2W) instead of O(n^2), and every matmul is still
served by the fused kernel.

Modes: full (reference), tiled (window only), tiled+knn (window + cosine
retrieval over the top-B keys outside the window).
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
from byte_agent.model import RMSNorm, RoPE, SwiGLU  # noqa: E402

sys.path.insert(0, "experiments")
from x14_sparsekv import make_batch  # noqa: E402

SEQ = 512
D, LAYERS, HEADS, FFN = 256, 6, 4, 1024
WINDOW, TOPB = 64, 24


def windowed(q, k, v, W):
    """q,k,v: (b,h,seq,hd). Each tile of W queries sees 2W keys (own + previous)."""
    b, h, seq, hd = q.shape
    pad = (-seq) % W
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
    n = q.shape[2]
    nt = n // W
    qt = q.view(b, h, nt, W, hd)
    kt = k.view(b, h, nt, W, hd)
    vt = v.view(b, h, nt, W, hd)
    # keys for tile i: previous tile + own tile -> (b,h,nt,2W,hd)
    kprev = torch.cat([torch.zeros_like(kt[:, :, :1]), kt[:, :, :-1]], dim=2)
    vprev = torch.cat([torch.zeros_like(vt[:, :, :1]), vt[:, :, :-1]], dim=2)
    kk = torch.cat([kprev, kt], dim=3)
    vv = torch.cat([vprev, vt], dim=3)
    qidx = torch.arange(W, device=q.device)[:, None]
    kidx = torch.arange(2 * W, device=q.device)[None, :]
    # position of key j inside the 2W window: j - W (so own tile starts at 0)
    mask = kidx <= (qidx + W)
    mask = mask & (kidx >= 0)
    y = F.scaled_dot_product_attention(qt, kk, vv, attn_mask=mask[None, None])
    y = y.reshape(b, h, n, hd)
    return y[:, :, :seq]


class TiledAttn(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.n_heads, self.head_dim = HEADS, D // HEADS
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        self.rope = RoPE(self.head_dim, SEQ, 10_000.0)

    def retrieve(self, q, k, v):
        b, h, seq, hd = q.shape
        sc = q @ k.transpose(-1, -2)
        i = torch.arange(seq, device=q.device)[:, None]
        j = torch.arange(seq, device=q.device)[None, :]
        ok = (j < i) & (j < (i - WINDOW + 1))
        sc = sc.masked_fill(~ok, -1e9)
        top = sc.topk(min(TOPB, seq), dim=-1).indices
        w = torch.softmax(sc.gather(-1, top), dim=-1).unsqueeze(-1)
        vs = torch.gather(v.unsqueeze(2).expand(-1, -1, seq, -1, -1), 3,
                          top.unsqueeze(-1).expand(-1, -1, -1, -1, hd))
        return (w * vs).sum(3)

    def forward(self, x):
        b, seq, _ = x.shape
        pos = torch.arange(seq, device=x.device)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        hs, hd = self.n_heads, self.head_dim
        q = self.rope(self.q_norm(q.view(b, seq, hs, hd).transpose(1, 2)), pos)
        k = self.rope(self.k_norm(k.view(b, seq, hs, hd).transpose(1, 2)), pos)
        v = v.view(b, seq, hs, hd).transpose(1, 2)
        if self.mode == "full":
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = windowed(q, k, v, WINDOW)
            if self.mode == "tiledknn":
                y = y + self.retrieve(q, k, v)
        return self.out(y.transpose(1, 2).reshape(b, seq, -1))


class Block(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.n1, self.n2 = RMSNorm(D), RMSNorm(D)
        self.attn = TiledAttn(mode)
        self.mlp = SwiGLU(type("C", (), {"d_model": D, "ffn_hidden": FFN})())

    def forward(self, x):
        return x + self.attn(self.n1(x)) + self.mlp(self.n2(x))


class LM(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.emb = nn.Embedding(260, D)
        self.blocks = nn.ModuleList([Block(mode) for _ in range(LAYERS)])
        self.norm = RMSNorm(D)

    def forward(self, ids):
        x = self.emb(ids)
        for blk in self.blocks:
            x = blk(x)
        return F.linear(self.norm(x), self.emb.weight)


def acc(logits, X, A):
    pred = logits.argmax(-1)
    cor = tot = 0
    for b, ans in enumerate(A):
        for p in ans:
            cor += int(pred[b, p - 1] == X[b, p]); tot += 1
    return cor / max(tot, 1)


def main():
    global SEQ
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "tiled", "tiledknn"], required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--save", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--seq", type=int, default=SEQ)
    a = ap.parse_args()
    SEQ = a.seq
    dev = "cuda"
    torch.manual_seed(0); rng = np.random.default_rng(0)
    model = LM(a.mode).to(dev)
    import byte_agent.model as BM
    for blk in model.blocks:
        blk.attn.rope = BM.RoPE(blk.attn.head_dim, SEQ, 10_000.0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
    if a.bench:
        x = torch.randint(0, 256, (a.batch, SEQ), device=dev)
        y = torch.randint(0, 256, (a.batch, SEQ), device=dev)
        for _ in range(4):
            lg = model(x); l = F.cross_entropy(lg.reshape(-1, 260), y.reshape(-1))
            opt.zero_grad(); l.backward(); opt.step()
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(12):
            lg = model(x); l = F.cross_entropy(lg.reshape(-1, 260), y.reshape(-1))
            opt.zero_grad(); l.backward(); opt.step()
        torch.cuda.synchronize()
        print(json.dumps({"mode": a.mode, "tok_s": round(12 * a.batch * SEQ / (time.time() - t0)),
                          "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20)}))
        return
    t0 = time.time()
    for step in range(a.steps):
        X, Y, _, P = make_batch(rng, a.batch)
        X, Y = X.to(dev), Y.to(dev)
        lg = model(X)
        loss = F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
        if a.save and step and step % 500 == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict()}, a.save)
        if step % 250 == 0:
            print(f"  [{a.mode}] step {step:4d} loss {loss.item():.3f} ({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    accs = []
    with torch.no_grad():
        for _ in range(10):
            X, Y, A, P = make_batch(np.random.default_rng(999), 16)
            X = X.to(dev)
            accs.append(acc(model(X), X, A))
    print(json.dumps({"mode": a.mode, "steps": a.steps, "acc": round(float(np.mean(accs)), 3),
                      "params": sum(p.numel() for p in model.parameters()),
                      "secs": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
