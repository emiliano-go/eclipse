"""X26 -- incremental decoding with a KV cache: does the window actually save memory?

Two decoders, identical weights-shape and layer count:
  full    KV cache grows with every token           (standard transformer)
  window  KV cache is a ring buffer of 2W entries   (our architecture)

Measured per context length: KV cache bytes, peak CUDA memory, and decode
tokens/second in steady state (last 256 tokens).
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

D, LAYERS, HEADS, FFN = 256, 12, 4, 1024
WINDOW = 64


class CachedAttn(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.n_heads, self.head_dim = HEADS, D // HEADS
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        self.rope = RoPE(self.head_dim, 131072, 10_000.0)

    def forward(self, x, pos, cache):
        b, seq, _ = x.shape
        hs, hd = self.n_heads, self.head_dim
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.rope(self.q_norm(q.view(b, seq, hs, hd).transpose(1, 2)), pos)
        k = self.rope(self.k_norm(k.view(b, seq, hs, hd).transpose(1, 2)), pos)
        v = v.view(b, seq, hs, hd).transpose(1, 2)
        cache.append((k, v))
        if self.mode == "window":
            while sum(c[0].shape[2] for c in cache) > 2 * WINDOW:
                cache.pop(0)
        kk = torch.cat([c[0] for c in cache], dim=2)
        vv = torch.cat([c[1] for c in cache], dim=2)
        y = F.scaled_dot_product_attention(q, kk, vv)
        return self.out(y.transpose(1, 2).reshape(b, seq, -1))


class Block(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.n1, self.n2 = RMSNorm(D), RMSNorm(D)
        self.attn = CachedAttn(mode)
        self.mlp = SwiGLU(type("C", (), {"d_model": D, "ffn_hidden": FFN})())

    def forward(self, x, pos, cache):
        return x + self.attn(self.n1(x), pos, cache) + self.mlp(self.n2(x))


class Decoder(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.emb = nn.Embedding(260, D)
        self.blocks = nn.ModuleList([Block(mode) for _ in range(LAYERS)])
        self.norm = RMSNorm(D)
        self.caches = [[] for _ in range(LAYERS)]

    def reset(self):
        self.caches = [[] for _ in range(LAYERS)]

    def step(self, tok, pos):
        x = self.emb(tok)
        for blk, cache in zip(self.blocks, self.caches):
            x = blk(x, pos, cache)
        return F.linear(self.norm(x), self.emb.weight)

    def cache_bytes(self):
        n = 0
        for c in self.caches:
            for k, v in c:
                n += k.numel() * k.element_size() + v.numel() * v.element_size()
        return n


def run(mode, ctx, decode_steps=128, batch=1):
    dev = "cuda"
    torch.manual_seed(0)
    m = Decoder(mode).to(dev).eval()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        for i in range(ctx):
            tok = torch.full((batch, 1), i % 250, device=dev)
            m.step(tok, torch.tensor([i], device=dev))
        prefill_s = time.time() - t0
        t1 = time.time()
        for i in range(decode_steps):
            tok = torch.full((batch, 1), (i * 7) % 250, device=dev)
            m.step(tok, torch.tensor([ctx + i], device=dev))
        torch.cuda.synchronize()
        decode_s = time.time() - t1
    return {
        "mode": mode, "ctx": ctx,
        "kv_bytes": m.cache_bytes(),
        "kv_mib": round(m.cache_bytes() / 2**20, 2),
        "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "decode_tok_s": round(decode_steps * batch / decode_s, 1),
        "prefill_tok_s": round(ctx * batch / prefill_s, 1),
        "batch": batch,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, nargs="+", default=[8192, 32768])
    ap.add_argument("--modes", nargs="+", default=["full", "window"])
    ap.add_argument("--batch", type=int, default=1)
    a = ap.parse_args()
    out = []
    for ctx in a.ctx:
        for mode in a.modes:
            try:
                out.append(run(mode, ctx, batch=a.batch))
            except RuntimeError as e:
                out.append({"mode": mode, "ctx": ctx, "error": str(e)[:60]})
            torch.cuda.empty_cache()
    for r in out:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
