"""LOOM v1 — patch-by-patch carried state. No unbounded intermediates anywhere.

Invariants enforced by this file:
  1. every attention call sees at most (sinks + window + patch) keys — never a
     tensor whose size grows with stream length;
  2. persistent state is the bounded window KV (<= `window` entries per layer),
     the constant level matrices, and the current read vector;
  3. no T x T mask is ever constructed.

The slow path runs once per entropy patch: read (all levels, before write),
then a delta-rule write to the level whose cadence fires (branch^l patches).
The read is injected into the residual of every following patch.
"""
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from byte_agent.model import RMSNorm, SwiGLU  # noqa: E402


class OnFlyRoPE(nn.Module):
    def __init__(self, head_dim, theta=10_000.0):
        super().__init__()
        inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv", inv)

    def forward(self, x, pos):
        freqs = torch.outer(pos.float(), self.inv.to(x.device))
        cos = freqs.cos().to(x.dtype)[None, None]
        sin = freqs.sin().to(x.dtype)[None, None]
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class EntropyModel:
    """Byte trigram model; its per-position entropy drives segmentation."""

    def __init__(self, path: str, vocab: int = 260):
        import numpy as np
        counts = np.load(path).astype(np.float64) + 1.0
        self.counts, self.vocab = counts, vocab

    def entropy(self, ids: torch.Tensor) -> torch.Tensor:
        import numpy as np
        a = ids[:-2].long().clamp(0, self.vocab - 1).cpu().numpy()
        b = ids[1:-1].long().clamp(0, self.vocab - 1).cpu().numpy()
        c = self.counts[a, b]
        c = c / c.sum(-1, keepdims=True)
        ent = -(c * np.log(c + 1e-12)).sum(-1)
        ent = torch.as_tensor(ent, dtype=torch.float32, device=ids.device)
        return F.pad(ent, (2, 0), value=float(ent.mean()) if ent.numel() else 0.0)


def segment(ent: torch.Tensor, min_len=4, max_len=48, hi=1.0):
    """Cut a patch where next-byte entropy rises above a rolling baseline."""
    T = ent.shape[0]
    patches, start = [], 0
    if T == 0:
        return patches
    roll = float(ent[0])
    for t in range(1, T):
        roll = 0.95 * roll + 0.05 * float(ent[t])
        if ((t - start) >= min_len and float(ent[t]) > roll * hi + 0.5) or (t - start) >= max_len:
            patches.append((start, t))
            start = t
    if start < T:
        patches.append((start, T))
    return patches


class LoomBlock(nn.Module):
    """Fast clock: sinks + bounded window + this patch, own softmax."""

    def __init__(self, d, heads, window, sinks=4, hidden=None):
        super().__init__()
        self.h, self.hd = heads, d // heads
        self.window, self.sinks = window, sinks
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.hd), RMSNorm(self.hd)
        self.rope = OnFlyRoPE(self.hd)
        self.sink_k = nn.Parameter(torch.randn(heads, sinks, self.hd) * 0.02)
        self.sink_v = nn.Parameter(torch.randn(heads, sinks, self.hd) * 0.02)
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.mlp = SwiGLU(type("C", (), {"d_model": d, "ffn_hidden": hidden or 4 * d})())

    def forward(self, x, pos, wk_buf, wv_buf):
        B, T, _ = x.shape
        H, hd, S = self.h, self.hd, self.sinks
        q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
        q = self.rope(self.q_norm(q.view(B, T, H, hd).transpose(1, 2)), pos)
        k = self.rope(self.k_norm(k.view(B, T, H, hd).transpose(1, 2)), pos)
        v = v.view(B, T, H, hd).transpose(1, 2)
        # sinks are (H, S, hd): broadcast over batch
        sk = self.sink_k.unsqueeze(0).expand(B, H, S, hd)
        sv = self.sink_v.unsqueeze(0).expand(B, H, S, hd)
        if wk_buf is not None:
            keys = torch.cat([sk, wk_buf, k], dim=2)
            vals = torch.cat([sv, wv_buf, v], dim=2)
        else:
            keys = torch.cat([sk, k], dim=2)
            vals = torch.cat([sv, v], dim=2)
        idx = torch.arange(T, device=x.device)
        causal = idx[None, :] <= idx[:, None]
        fixed = torch.ones(T, keys.shape[2] - T, dtype=torch.bool, device=x.device)
        mask = torch.cat([fixed, causal], dim=1)
        y = F.scaled_dot_product_attention(q, keys, vals, attn_mask=mask[None, None])
        x = x + self.out(y.transpose(1, 2).reshape(B, T, -1))
        x = x + self.mlp(self.n2(x))
        return x, k, v


class SlowPath(nn.Module):
    """Delta-rule level hierarchy: read all levels, write the cadence level."""

    def __init__(self, d, levels=4, branch=4):
        super().__init__()
        self.levels, self.branch = levels, branch
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.read_proj = nn.Linear(d, d, bias=False)
        init = torch.tensor([1.0, 0.5, 0.25, 0.125][:levels])
        self.gates = nn.Parameter(init)

    def level_for(self, patch_idx):
        for lvl in range(self.levels - 1, 0, -1):
            if (patch_idx + 1) % (self.branch ** lvl) == 0:
                return lvl
        return 0

    def fresh_mems(self, d, dev, dtype):
        return [torch.zeros(d, d, device=dev, dtype=dtype) for _ in range(self.levels)]

    def step(self, z, mems, patch_idx):
        q = self.wq(z)
        read = torch.zeros_like(q)
        for l in range(self.levels):
            read = read + self.gates[l] * (mems[l] @ q)
        lvl = self.level_for(patch_idx)
        k = self.wk(z)
        v = torch.tanh(self.wv(z))          # bounded values: the verified Join A rule
        kh = k / (k.norm() + 1e-6)          # normalized key: writes stay bounded
        M = mems[lvl]
        mems[lvl] = M + torch.outer(v - M @ kh, kh)
        return torch.tanh(self.read_proj(read))   # bounded feedback into the residual


class Loom(nn.Module):
    def __init__(self, vocab=260, d=128, layers=4, heads=4, window=128, sinks=4,
                 levels=4, branch=4, use_memory=True):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([LoomBlock(d, heads, window, sinks) for _ in range(layers)])
        self.slow = SlowPath(d, levels, branch) if use_memory else None
        self.norm = RMSNorm(d)
        self.window = window
        self.d = d

    def forward(self, ids, patches):
        dev = ids.device
        read_vec = torch.zeros(self.d, device=dev)
        mems = self.slow.fresh_mems(self.d, dev, self.emb.weight.dtype) if self.slow else None
        wbufs = [(None, None)] * len(self.blocks)
        outs = []
        for pi, (a, b) in enumerate(patches):
            x = self.emb(ids[a:b][None])          # (1, t, d)
            if self.slow is not None:
                x = x + read_vec
            pos = torch.arange(a, b, device=dev)
            newkv = []
            for li, blk in enumerate(self.blocks):
                wk_buf, wv_buf = wbufs[li]
                x, k, v = blk(x, pos, wk_buf, wv_buf)
                newkv.append((k, v))
            for li, (k, v) in enumerate(newkv):
                wk_buf, wv_buf = wbufs[li]
                wk = torch.cat([wk_buf, k], dim=2) if wk_buf is not None else k
                wv = torch.cat([wv_buf, v], dim=2) if wv_buf is not None else v
                if wk.shape[2] > self.window:
                    wk, wv = wk[:, :, -self.window:], wv[:, :, -self.window:]
                wbufs[li] = (wk, wv)
            outs.append(x)
            if self.slow is not None:
                z = x[0].mean(0)
                read_vec = self.slow.step(z, mems, pi)
        h = torch.cat(outs, dim=1)[0]
        return F.linear(self.norm(h), self.emb.weight)
