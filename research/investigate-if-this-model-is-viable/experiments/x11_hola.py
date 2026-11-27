"""X11 -- memory with HOLA's two design choices, from scratch, on the recall task.

Changes against x9 (which plateaued at 25%):
  1. WRITE BY SURPRISE: pass 1 runs without memory and records each position's
     own next-symbol NLL; the cache keeps the top-B most surprising positions
     outside the attention window, instead of the first 64 tokens.
  2. SHARP READ: a separate cross-attention with RMSNorm-gamma on the cache
     keys, so the read is near-argmax instead of a soft average.

Task (identical to x9): 16 key:value pairs in the first 64 bytes, 256 bytes of
filler, then 12 queries "K?" answered by the prefix value. Window = 128.

Run: python experiments/x11_hola.py --steps 3000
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

SEQ, PREFIX, FILLER, WINDOW = 512, 64, 256, 128
N_PAIRS, N_Q = 16, 12
D, LAYERS, HEADS, FFN = 256, 6, 4, 1024
CACHE_B, CACHE_LAYERS = 64, (2, 3, 4)
LETTERS = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = b"0123456789"


def make_doc(rng):
    keys = rng.choice(26, N_PAIRS, replace=False)
    vals = rng.integers(0, 10, N_PAIRS)
    prefix = b"".join(bytes([LETTERS[k], 58, DIGITS[v], 59]) for k, v in zip(keys, vals))
    filler = np.frombuffer(LETTERS, np.uint8)[rng.integers(0, 26, FILLER)].tobytes()
    qs = rng.choice(N_PAIRS, N_Q, replace=False)
    body, ans = bytearray(), []
    pos = PREFIX + FILLER
    for i in qs:
        body += bytes([LETTERS[keys[i]], 63]); pos += 2
        ans.append(pos)
        body += bytes([DIGITS[vals[i]]]); pos += 1
    return prefix + filler + bytes(body), ans


def make_batch(rng, n):
    X, Y, A = [], [], []
    for _ in range(n):
        doc, ans = make_doc(rng)
        buf = np.full(SEQ, 46, dtype=np.int64)
        buf[:len(doc)] = np.frombuffer(doc, np.uint8)
        tgt = np.full(SEQ, -100, dtype=np.int64); tgt[:-1] = buf[1:]
        X.append(buf); Y.append(tgt); A.append(ans)
    return torch.tensor(np.stack(X)), torch.tensor(np.stack(Y)), A


class LocalAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_heads, self.head_dim = HEADS, D // HEADS
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        self.rope = RoPE(self.head_dim, SEQ, 10_000.0)

    def forward(self, x, positions):
        b, seq, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        hs, hd = self.n_heads, self.head_dim
        q = self.rope(self.q_norm(q.view(b, seq, hs, hd).transpose(1, 2)), positions)
        k = self.rope(self.k_norm(k.view(b, seq, hs, hd).transpose(1, 2)), positions)
        v = v.view(b, seq, hs, hd).transpose(1, 2)
        i = torch.arange(seq, device=x.device)[:, None]
        j = torch.arange(seq, device=x.device)[None, :]
        mask = (j <= i) & (j >= (i - (WINDOW - 1)))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None])
        return self.out(y.transpose(1, 2).reshape(b, seq, -1))


class CacheRead(nn.Module):
    """Separate cross-attention over a bounded exact cache, sharpened by RMSNorm-gamma."""

    def __init__(self):
        super().__init__()
        self.n_heads, self.head_dim = HEADS, D // HEADS
        self.q = nn.Linear(D, D, bias=False)
        self.k = nn.Linear(D, D, bias=False)
        self.v = nn.Linear(D, D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.gamma = nn.Parameter(torch.ones(self.head_dim))   # decoupled read scale

    def forward(self, x, cache_k, cache_v, cache_pos, positions):
        b, seq, _ = x.shape
        hs, hd = self.n_heads, self.head_dim
        q = self.q_norm(self.q(x).view(b, seq, hs, hd).transpose(1, 2))
        k = self.k(cache_k).view(b, -1, hs, hd) * self.gamma   # sharpening on the cache path only
        k = k.transpose(1, 2)
        v = self.v(cache_v).view(b, -1, hs, hd).transpose(1, 2)
        mask = (cache_pos[:, None, :] < positions[None, :, None])[:, None]  # (b,1,seq,B)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(y.transpose(1, 2).reshape(b, seq, -1))


class Block(nn.Module):
    def __init__(self, use_cache):
        super().__init__()
        self.n1, self.n2, self.n3 = RMSNorm(D), RMSNorm(D), RMSNorm(D)
        self.attn = LocalAttn()
        self.mlp = SwiGLU(type("C", (), {"d_model": D, "ffn_hidden": FFN})())
        self.cache = CacheRead() if use_cache else None

    def forward(self, x, pos, cache=None):
        x = x + self.attn(self.n1(x), pos)
        if self.cache is not None and cache is not None:
            ck, cv, cpos = cache
            x = x + self.cache(self.n3(x), ck, cv, cpos, pos)
        return x + self.mlp(self.n2(x))


class HolaLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(260, D)
        self.blocks = nn.ModuleList([Block(L in CACHE_LAYERS) for L in range(LAYERS)])
        self.norm = RMSNorm(D)

    def forward(self, ids, cache=None):
        x = self.emb(ids)
        pos = torch.arange(ids.shape[1], device=ids.device)
        for blk in self.blocks:
            x = blk(x, pos, cache)
        return F.linear(self.norm(x), self.emb.weight)


def build_cache(model, ids, surprise, budget=None):
    """Top-budget positions by surprise, excluding the last WINDOW positions."""
    b, seq = ids.shape
    budget = CACHE_B if budget is None else budget
    h = model.emb(ids).detach()
    allowed = torch.arange(seq, device=ids.device)[None, :] < (seq - WINDOW)
    s = surprise.detach().masked_fill(~allowed, -1e9)
    idx = s.topk(min(budget, seq), dim=-1).indices            # (b, budget)
    idx, _ = idx.sort(dim=-1)
    bidx = torch.arange(b, device=ids.device)[:, None].expand_as(idx)
    ck = h[bidx, idx]                                  # (b, budget, D)
    return ck, ck, idx


def acc(logits, X, A):
    pred = logits.argmax(-1)
    cor = tot = 0
    for b, ans in enumerate(A):
        for p in ans:
            cor += int(pred[b, p - 1] == X[b, p]); tot += 1
    return cor / max(tot, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    model = HolaLM().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    t0 = time.time()
    for step in range(a.steps):
        X, Y, _ = make_batch(rng, 8)
        X, Y = X.to(dev), Y.to(dev)
        with torch.no_grad():
            lg1 = model(X)
            nll = F.cross_entropy(lg1.reshape(-1, 260), Y.reshape(-1), ignore_index=-100,
                                  reduction="none").view(X.shape)
        cache = build_cache(model, X, nll)
        logits = model(X, cache)
        loss = F.cross_entropy(logits.reshape(-1, 260), Y.reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0:
            print(f"  step {step:4d} loss {loss.item():.3f} ({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    accs = []
    with torch.no_grad():
        for _ in range(20):
            X, Y, A = make_batch(np.random.default_rng(1234), 16)
            X, Y = X.to(dev), Y.to(dev)
            lg1 = model(X)
            nll = F.cross_entropy(lg1.reshape(-1, 260), Y.reshape(-1), ignore_index=-100,
                                  reduction="none").view(X.shape)
            cache = build_cache(model, X, nll)
            accs.append(acc(model(X, cache), X, A))
    print(json.dumps({"steps": a.steps, "budget": a.budget, "acc": round(float(np.mean(accs)), 3),
                      "params": sum(p.numel() for p in model.parameters()),
                      "secs": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
