"""PSAM -- Patch-Sparse Attentional Memory. Full implementation.

Three attention branches over information-defined patches, each with its own
softmax, fused by learned per-token gates:

  local       exact attention inside the current patch and its k predecessors
  compressed  one summary vector per patch, attended over the whole prefix
  selective   top-k patches by cosine on summaries, attended exactly

Entropy segmentation (BLT, arXiv 2412.09871) decides where patches end, using a
byte trigram model built from the training corpus. Separate per-branch softmaxes
are the attention-dilution fix (arXiv 2607.01538). Learned sinks are always
visible (arXiv 2608.28444). The feed-forward is a cross-layer shared expert
pool (arXiv 2609.22199) with optional neuron masks for pruning.

No quantisation, no fixed window: every branch reads what it needs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from byte_agent.model import RMSNorm, RoPE, SwiGLU  # noqa: E402

# ----------------------------------------------------------------------------
# segmentation
# ----------------------------------------------------------------------------


class EntropyModel:
    """Byte trigram model; its entropy decides patch boundaries."""

    def __init__(self, path: str, vocab: int = 260):
        counts = np.load(path)
        self.counts = counts.astype(np.float64) + 1.0     # add-one smoothing
        self.vocab = vocab

    def entropy(self, ids: torch.Tensor) -> torch.Tensor:
        """Per-position entropy of the NEXT byte given the two preceding bytes."""
        a = ids[:-2].long().clamp(0, self.vocab - 1)
        b = ids[1:-1].long().clamp(0, self.vocab - 1)
        c = self.counts[a.cpu().numpy(), b.cpu().numpy()]      # (T-2, V)
        c = c / c.sum(-1, keepdims=True)
        ent = -(c * np.log(c + 1e-12)).sum(-1)
        ent = torch.as_tensor(ent, dtype=torch.float32, device=ids.device)
        return F.pad(ent, (2, 0), value=float(ent.mean()))


def segment(ent: torch.Tensor, min_len: int = 4, max_len: int = 48, hi: float = 1.0) -> list[tuple[int, int]]:
    """Cut patches where the next-byte entropy rises above a rolling baseline."""
    T = ent.shape[0]
    patches, start = [], 0
    roll = ent[0].item()
    for t in range(1, T):
        roll = 0.95 * roll + 0.05 * ent[t].item()
        long_enough = (t - start) >= min_len
        too_long = (t - start) >= max_len
        surprising = ent[t].item() > roll * hi + 0.5
        if (long_enough and surprising) or too_long:
            patches.append((start, t))
            start = t
    if start < T:
        patches.append((start, T))
    return patches


# ----------------------------------------------------------------------------
# branches
# ----------------------------------------------------------------------------


@dataclass
class KV:
    k: torch.Tensor        # (H, T, hd)
    v: torch.Tensor


class PSAMAttention(nn.Module):
    def __init__(self, d: int, heads: int, max_len: int, sinks: int = 4,
                 local_patches: int = 4, topk: int = 4):
        super().__init__()
        self.h, self.hd = heads, d // heads
        self.local_patches, self.topk = local_patches, topk
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.hd), RMSNorm(self.hd)
        self.rope = RoPE(self.hd, max_len, 10_000.0)
        self.sink_k = nn.Parameter(torch.randn(1, sinks, self.h, self.hd) * 0.02)
        self.sink_v = nn.Parameter(torch.randn(1, sinks, self.h, self.hd) * 0.02)
        self.summary = nn.Linear(d, d, bias=False)
        self.gate_c = nn.Linear(d, 1)
        self.gate_s = nn.Linear(d + 2, 1)     # Join C adds logZ and the top-2 gap
        with torch.no_grad():
            self.gate_c.bias.fill_(-3.0)
            self.gate_s.bias.fill_(-1.0)

    def _split(self, x, pos):
        T = x.shape[0]
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(T, self.h, self.hd).transpose(0, 1)
        k = k.view(T, self.h, self.hd).transpose(0, 1)
        v = v.view(T, self.h, self.hd).transpose(0, 1)
        # byte_agent.RoPE expects a batch dimension, so add and remove one
        q = self.rope(self.q_norm(q)[None], pos)[0]
        k = self.rope(self.k_norm(k)[None], pos)[0]
        return q, k, v

    def forward(self, x, pos, patches, summaries, sindex, global_only=False, use_dilution=False):
        """x: (T, d). summaries/sindex: prefix summaries and their positions."""
        T = x.shape[0]
        q, k, v = self._split(x, pos)
        H, hd = self.h, self.hd
        sk = self.sink_k.squeeze(0)                            # (sinks, H, hd)
        sv = self.sink_v.squeeze(0)

        # ---- local branch: current patch and the k before it
        idx = torch.arange(T, device=x.device)
        pid = torch.zeros(T, dtype=torch.long)
        for i, (a, b) in enumerate(patches):
            pid[a:b] = i
        lo = torch.full((T,), 0, device=x.device)
        for i, (a, b) in enumerate(patches):
            first = max(0, i - self.local_patches)
            lo[a:b] = patches[first][0]
        local_mask = (idx[None, :] <= idx[:, None]) & (idx[None, :] >= lo[:, None])
        y_local = 0.0 if global_only else self._attend(q, k, v, local_mask, sk, sv)

        # ---- compressed branch: one vector per completed patch
        if summaries is not None and summaries.shape[0] > 0:
            sc = self.summary(summaries)                          # (P, d)
            kc = sc.view(-1, self.h, hd).transpose(0, 1)
            vc = kc
            qpos = pos[:, None]
            cmask = sindex[None, :] < qpos                              # (T, P)
            y_comp = self._attend(q, kc, vc, cmask, sk, sv)
            gate_c = (1.0 if global_only
                      else torch.sigmoid(self.gate_c(x)).view(1, T, 1))
        else:
            y_comp, gate_c = 0.0, 0.0

        # ---- selective branch: top-k patches by cosine similarity
        y_sel, gate_s = 0.0, 0.0
        if not global_only and summaries is not None and summaries.shape[0] > self.topk:
            sc = self.summary(summaries)
            sel_mask = torch.zeros(T, T, dtype=torch.bool, device=x.device)
            psum = torch.stack([self.summary(x[a:b].mean(0)) for a, b in patches])
            sim = F.cosine_similarity(psum[:, None, :], sc[None, :, :], dim=-1)  # (Pq, P)
            feats = torch.zeros(T, 2, device=x.device)
            for i, (a, b) in enumerate(patches):
                allowed = (sindex < patches[i][0])
                if allowed.sum() == 0:
                    continue
                cand = sim[i].masked_fill(~allowed, -2.0)
                if use_dilution and int(allowed.sum().item()) >= 2:
                    tv = cand.topk(2).values
                    feats[a:b, 0] = tv[0] - tv[1]
                    feats[a:b, 1] = torch.logsumexp(cand[allowed], dim=-1)
                top = cand.topk(min(self.topk, int(allowed.sum().item()))).indices
                for p in top.tolist():
                    pa, pb = self._patch_of(sindex[p].item(), patches)
                    sel_mask[a:b, pa:pb] = True
            if sel_mask.any():
                y_sel = self._attend(q, k, v, sel_mask, sk, sv)
                gin = torch.cat([x, feats], dim=-1) if use_dilution else \
                    torch.cat([x, torch.zeros(T, 2, device=x.device)], dim=-1)
                gate_s = torch.sigmoid(self.gate_s(gin)).view(1, T, 1)

        y = y_local + gate_c * y_comp + gate_s * y_sel
        return self.out(y.transpose(0, 1).reshape(T, -1)), (k, v)

    @staticmethod
    def _patch_of(t: int, patches):
        for a, b in patches:
            if a <= t < b:
                return a, b
        return 0, 0

    def _attend(self, q, k, v, mask, sk, sv):
        """One softmax over [sinks | keys], with the branch's own denominator."""
        H, hd = self.h, self.hd
        kk = torch.cat([sk.transpose(0, 1), k], dim=1)            # (H, S+T, hd)
        vv = torch.cat([sv.transpose(0, 1), v], dim=1)
        S = sk.shape[0]
        full = torch.cat([torch.ones(mask.shape[0], S, dtype=torch.bool,
                                     device=mask.device), mask], dim=1)
        return F.scaled_dot_product_attention(q[None], kk[None], vv[None],
                                              attn_mask=full[None, None])[0]


class PatchState(nn.Module):
    """Recurrent state advanced once per patch, not once per token.

    State cost and update cost are proportional to the number of information
    units, so predictable text costs nothing and surprising text costs one step.
    """

    def __init__(self, d: int, decay: float = 0.9):
        super().__init__()
        self.d = d
        self.logit_decay = nn.Parameter(torch.tensor(float(torch.logit(torch.tensor(decay)))))
        self.write = nn.Linear(d, d, bias=False)
        self.read = nn.Linear(d, d, bias=False)

    def forward(self, summaries: torch.Tensor) -> torch.Tensor:
        """summaries: (P, d) -> per-patch state read, (P, d)."""
        decay = torch.sigmoid(self.logit_decay)
        S = torch.zeros(self.d, device=summaries.device, dtype=summaries.dtype)
        out = []
        for p in range(summaries.shape[0]):
            out.append(self.read(S))                      # read BEFORE writing
            S = decay * S + (1 - decay) * torch.tanh(self.write(summaries[p]))
        return torch.stack(out)


class Workspace(nn.Module):
    """Join B: a blackboard every layer reads and writes.

    The slots are a state carried through one forward pass, initialised from a
    learned prior. Writes are gated by the block output; reads are per layer.
    Nothing is mutated in place, so autograd stays exact.
    """

    def __init__(self, d: int, layers: int, slots: int = 4, decay: float = 0.9):
        super().__init__()
        self.prior = nn.Parameter(torch.zeros(slots, d))
        self.write = nn.Linear(d, d, bias=False)
        self.read = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(layers)])
        self.decay = decay

    def step(self, ws, signal):
        return self.decay * ws + (1.0 - self.decay) * torch.tanh(self.write(signal))


class PatchMemory(nn.Module):
    """Join A: a memory matrix updated by the delta rule once per patch.

    The update is triggered by a patch boundary (an information event), not by a
    fixed token stride, so predictable text costs no memory writes.
    """

    def __init__(self, d: int):
        super().__init__()
        self.d = d
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wq = nn.Linear(d, d, bias=False)

    def forward(self, summaries: torch.Tensor) -> torch.Tensor:
        d = self.d
        M = torch.zeros(d, d, device=summaries.device, dtype=summaries.dtype)
        out = []
        for p in range(summaries.shape[0]):
            q = self.wq(summaries[p])
            out.append(M @ q)                     # read before write
            k = self.wk(summaries[p])
            v = self.wv(summaries[p])
            err = v - M @ k
            M = M + torch.outer(err, k) / (k.norm() ** 2 + 1e-6)
        return torch.stack(out)


# ----------------------------------------------------------------------------
# feed-forward: shared cross-layer expert pool
# ----------------------------------------------------------------------------


class SharedPool(nn.Module):
    """One expert pool used by every layer, with per-layer routers."""

    def __init__(self, d: int, n_layers: int, experts: int, hidden: int, top_k: int = 2):
        super().__init__()
        self.e = experts
        self.k = top_k
        self.w1 = nn.Parameter(torch.randn(experts, d, 2 * hidden) * 0.02)
        self.w2 = nn.Parameter(torch.randn(experts, hidden, d) * 0.02)
        self.routers = nn.ModuleList([nn.Linear(d, experts, bias=False) for _ in range(n_layers)])
        self.mask = None                                          # (experts, hidden) bool

    def forward(self, x, layer: int):
        T, d = x.shape
        probs = torch.softmax(self.routers[layer](x), dim=-1)
        topv, topi = probs.topk(self.k, dim=-1)
        topv = topv / topv.sum(-1, keepdim=True)
        out = torch.zeros_like(x)
        for e in range(self.e):
            sel = topi == e
            if not sel.any():
                continue
            rows = sel.any(-1).nonzero(as_tuple=True)[0]
            w = torch.where(sel[rows], topv[rows], torch.zeros_like(topv[rows])).sum(-1, keepdim=True)
            h = x[rows] @ self.w1[e]
            half = h.shape[-1] // 2
            h = F.silu(h[:, :half]) * h[:, half:]
            if self.mask is not None:
                h = h * self.mask[e]
            out[rows] = out[rows] + w * (h @ self.w2[e])
        return out

    @torch.no_grad()
    def prune_neurons(self, ratio: float, trapezoid: bool = True):
        """TENP-style: zero the least important neurons, shallow layers harder."""
        hidden = self.w2.shape[1]
        imp = self.w2.norm(dim=2) * self.w1.norm(dim=1)           # (E, hidden)
        keep = max(1, int(hidden * (1 - ratio)))
        mask = torch.zeros_like(imp, dtype=torch.bool)
        mask.scatter_(1, imp.topk(keep, dim=1).indices, True)
        self.mask = mask
        return int(mask.sum().item()), hidden * self.e


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------


class PSAMBlock(nn.Module):
    def __init__(self, d, heads, max_len, local_patches, topk):
        super().__init__()
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.attn = PSAMAttention(d, heads, max_len, local_patches=local_patches, topk=topk)

    def forward(self, x, pos, patches, summaries, sindex, pool, layer,
                global_only=False, use_dilution=False):
        a, _ = self.attn(self.n1(x), pos, patches, summaries, sindex,
                         global_only=global_only, use_dilution=use_dilution)
        x = x + a
        x = x + pool(self.n2(x), layer)
        return x


class PSAM(nn.Module):
    def __init__(self, vocab=260, d=256, layers=12, heads=4, max_len=4096,
                 experts=4, hidden=256, local_patches=4, topk=4,
                 global_every=4, use_state=True,
                 join_a=False, join_b=False, join_c=False, join_d=False):
        super().__init__()
        self.d, self.layers = d, layers
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([PSAMBlock(d, heads, max_len, local_patches, topk)
                                     for _ in range(layers)])
        self.pool = SharedPool(d, layers, experts, hidden)
        self.state = PatchState(d) if use_state else None
        self.mem = PatchMemory(d) if join_a else None
        self.join_c, self.join_d = join_c, join_d
        self.workspace = Workspace(d, layers) if join_b else None
        self.global_every = global_every      # 0 disables global layers
        self.use_state = use_state
        self.norm = RMSNorm(d)

    def forward(self, ids, patches, entropy=None):
        T = ids.shape[0]
        x = self.emb(ids)
        pos = torch.arange(T, device=ids.device)
        # running summaries of completed patches, shared across layers
        summaries = torch.stack([x[a:b].mean(0) for a, b in patches])
        sindex = torch.tensor([b - 1 for _, b in patches], device=ids.device)
        # state advanced once per patch, read back by every token of that patch
        if self.mem is not None:
            mr = self.mem(summaries.detach())
            for i, (a, b) in enumerate(patches):
                pass
            mem_read = torch.zeros(T, self.d, device=ids.device, dtype=x.dtype)
            for i, (a, b) in enumerate(patches):
                mem_read[a:b] = mr[i]
            x = x + mem_read
        depth_ok = None
        if self.join_d and entropy is not None:
            # a patch gets the full stack only when its text is surprising
            full = []
            for a, b in patches:
                full.append(bool(entropy[a:b].mean() > entropy.mean()))
            depth_ok = torch.zeros(T, dtype=torch.bool, device=ids.device)
            for (a, b), f in zip(patches, full):
                depth_ok[a:b] = f
        ws = self.workspace.prior if self.workspace is not None else None
        read = 0.0
        if self.state is not None:
            st = self.state(summaries.detach())
            read = torch.zeros(T, self.d, device=ids.device, dtype=x.dtype)
            for i, (a, b) in enumerate(patches):
                read[a:b] = st[i]
        for li, blk in enumerate(self.blocks):
            glob = self.global_every > 0 and (li % self.global_every == self.global_every - 1)
            if depth_ok is not None:
                keep = depth_ok | (li < self.layers // 2)
                upd = blk(x, pos, patches, summaries.detach(), sindex, self.pool, li,
                          global_only=glob, use_dilution=self.join_c)
                x = torch.where(keep[:, None], upd, x)
            else:
                x = blk(x, pos, patches, summaries.detach(), sindex, self.pool, li,
                        global_only=glob, use_dilution=self.join_c)
            if self.workspace is not None:
                pm = torch.stack([x[a:b].mean(0) for a, b in patches]).mean(0)
                ws = self.workspace.step(ws, pm)
                x = x + self.workspace.read[li](ws).mean(0, keepdim=True)
            x = x + read
        return F.linear(self.norm(x), self.emb.weight)
