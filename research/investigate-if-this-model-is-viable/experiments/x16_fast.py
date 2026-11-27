"""X16 -- the same architecture with the two efficiency fixes.

  * windowed attention via flex_attention, which skips masked blocks instead of
    computing a full matrix and discarding it
  * chunked retrieval: query/key scores are computed in blocks and only a
    running top-B is kept, so no (b, heads, seq, seq) tensor is ever built

Modes: local (window only), knn (window + retrieval), full (dense reference)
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

from torch.nn.attention.flex_attention import flex_attention, create_block_mask  # noqa: E402

SEQ = 512
D, LAYERS, HEADS, FFN, WINDOW = 256, 6, 4, 1024, 64
TOPB, CHUNK = 24, 256


def window_mask(seq, window):
    def mod(b, h, q, kv):
        return (kv <= q) & (kv >= q - window + 1)
    bs = int(__import__("os").environ.get("FLEX_BS", "128"))
    if bs < 128:
        return create_block_mask(mod, B=None, H=None, Q_LEN=seq, KV_LEN=seq, device="cuda", BLOCK_SIZE=(bs, bs))
    return create_block_mask(mod, B=None, H=None, Q_LEN=seq, KV_LEN=seq, device="cuda")


class FastAttn(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.n_heads, self.head_dim = HEADS, D // HEADS
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        self.rope = RoPE(self.head_dim, SEQ, 10_000.0)
        self.block_mask = None

    def retrieve(self, q, k, v):
        b, h, seq, hd = q.shape
        best_s = None
        best_i = None
        for start in range(0, seq, CHUNK):
            kb = k[:, :, start:start + CHUNK]
            s = q @ kb.transpose(-1, -2)
            i = torch.arange(start, start + kb.shape[2], device=q.device)[None, None, None, :]
            qs = torch.arange(seq, device=q.device)[None, None, :, None]
            ok = (i < qs) & (i < qs - WINDOW + 1)
            s = s.masked_fill(~ok, -1e9)
            if best_s is None:
                best_s, best_i = s, i.expand_as(s).contiguous()
            else:
                cat_s = torch.cat([best_s, s], dim=-1)
                cat_i = torch.cat([best_i, i.expand_as(s)], dim=-1)
                keep = cat_s.topk(min(TOPB, cat_s.shape[-1]), dim=-1).indices
                best_s = cat_s.gather(-1, keep)
                best_i = cat_i.gather(-1, keep)
        w = torch.softmax(best_s, dim=-1).unsqueeze(-1)
        v_exp = v.unsqueeze(2).expand(-1, -1, seq, -1, -1)
        v_sel = torch.gather(v_exp, 3, best_i.unsqueeze(-1).expand(-1, -1, -1, -1, hd))
        return (w * v_sel).sum(3)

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
            if self.block_mask is None:
                self.block_mask = window_mask(seq, WINDOW)
            y = flex_attention(q, k, v, block_mask=self.block_mask)
        if self.mode == "knn":
            y = y + self.retrieve(q, k, v)
        return self.out(y.transpose(1, 2).reshape(b, seq, -1))


class Block(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.n1, self.n2 = RMSNorm(D), RMSNorm(D)
        self.attn = FastAttn(mode)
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "local", "knn"], required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--topb", type=int, default=24)
    ap.add_argument("--save", default="")
    ap.add_argument("--resume", default="")
    a = ap.parse_args()
    global TOPB
    TOPB = a.topb
    dev = "cuda"
    torch.manual_seed(0); rng = np.random.default_rng(0)
    model = LM(a.mode).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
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
    secs = time.time() - t0
    model.eval()
    accs = []
    with torch.no_grad():
        for _ in range(10):
            X, Y, A, P = make_batch(np.random.default_rng(999), 16)
            X = X.to(dev)
            accs.append(acc(model(X), X, A))
    print(json.dumps({"mode": a.mode, "steps": a.steps, "acc": round(float(np.mean(accs)), 3),
                      "params": sum(p.numel() for p in model.parameters()),
                      "secs": round(secs, 1)}))


if __name__ == "__main__":
    main()
