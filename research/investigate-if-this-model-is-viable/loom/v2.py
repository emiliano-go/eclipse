"""LOOM v2 — the consolidated nine-component assembly (report §13).

Built for the grid: every component behind a flag, tested individually and in
full. Two hard lessons from v1 are baked in:
  - batched random-doc training (v1's single-pass sliding starved consolidation:
    measured 8.0 CE on its own step-0 stream);
  - a tiled fast path (x19-proven kernels) so the full grid runs in hours, with
    the slow path at 64-byte tile boundaries — an honest quantization of the
    entropy patch clock, recorded as such.

Components: [1] window+sinks fast path, [2] tile-quantized slow clock,
[3] 4-level memory hierarchy (scalar or GDN-2 channel gates),
[4] episodic exact index over tile bytes, [5] minimal-global exact layers
(attend all past summaries), [6] shared MoE pool, [7] cross-layer z_p.
No T x T mask, no unbounded denominator, tanh-saturated slow path.
"""
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from byte_agent.model import RMSNorm, SwiGLU  # noqa: E402

TILE = 64   # the reference tile. Mask rows anchor to it, so a query block
            # wider than one tile has to reproduce what that many separate
            # TILE-wide tiles would have computed.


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
    """Byte trigram entropy, used for segmentation diagnostics and level stats."""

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


def segment_tiles(T: int, tile: int = 64):
    return [(a, min(a + tile, T)) for a in range(0, T, tile)]


class SharedPool(nn.Module):
    """[6] one expert pool shared by every layer, aux-free top-k routing."""

    def __init__(self, d, n_layers, experts=4, hidden=None, top_k=2):
        super().__init__()
        h = hidden or 4 * d
        self.e, self.k = experts, top_k
        self.w1 = nn.Parameter(torch.randn(experts, d, 2 * h) * 0.02)
        self.w2 = nn.Parameter(torch.randn(experts, h, d) * 0.02)
        self.routers = nn.ModuleList([nn.Linear(d, experts, bias=False) for _ in range(n_layers)])

    def forward(self, x, layer):
        # v2 pool: all experts computed, top-k weights masked (dense compute,
        # sparse routing semantics). The gather-based routed version saved ~7 GB
        # of autograd state per forward through advanced-indexing puts and
        # produced NaN gradients under checkpointing; this form has neither.
        # Routing stays fp32 (Switch practice); experts run in ambient dtype.
        B, T, d = x.shape
        with torch.autocast("cuda", enabled=False):
            xf = x.float()
            probs = torch.softmax(self.routers[layer](xf), dim=-1)
            topv, topi = probs.topk(self.k, dim=-1)
            topv = (topv / topv.sum(-1, keepdim=True)).to(x.dtype)
        out = torch.zeros_like(x)
        for e in range(self.e):
            w_e = (topv * (topi == e).to(topv.dtype)).sum(-1, keepdim=True)
            if not (topi == e).any():
                continue
            hh = x @ self.w1[e]
            half = hh.shape[-1] // 2
            act = F.silu(hh[..., :half]) * hh[..., half:]
            out = out + w_e * (act @ self.w2[e])
        return out


class LoomBlock(nn.Module):
    """[1] window+sinks; [5] optionally attends all past tile summaries."""

    def __init__(self, d, heads, window, sinks=4, hidden=None, exact=False):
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
        self.exact = exact
        if exact:
            self.sq = nn.Linear(d, d, bias=False)
            self.sg = nn.Linear(d, 1)

    _mask_cache = {}

    def _attn_mask(self, T, K, device):
        """Visibility mask cached by (T, K, device, sinks, window) — the same
        mask is rebuilt 8 layers x 16 tiles = 128 times per forward without it.

        At T == TILE this is the original rule: every sink, every carried key,
        then causal within the tile. At T > TILE (a supertile) the triangle is
        no longer the whole story, because rows keep their TILE anchoring: the
        query at row i sits in tile a = TILE*floor(i/TILE) and saw, at that
        point of the reference forward, the window [a - window, i]. The carried
        buffer is exactly the previous `window` keys, so the same bound covers
        carried and in-block keys alike; only the sinks are unconditional.
        Dropping the bound on the carried region silently exposes up to `window`
        bytes too far back and costs about half a nat of cross entropy, so it is
        not a simplification that can be made quietly.
        """
        key = (T, K, str(device), self.sinks, self.window)
        m = type(self)._mask_cache.get(key)
        if m is None:
            j = torch.arange(K, device=device)
            if T <= TILE:
                idx = torch.arange(T, device=device)
                causal = idx[None, :] <= idx[:, None]
                fixed = torch.ones(T, K - T, dtype=torch.bool, device=device)
                m = torch.cat([fixed, causal], dim=1)
            else:
                i = torch.arange(T, device=device)
                q = j - (K - T)                     # carried at [-bw, -1]
                anchor = TILE * (i // TILE)
                m = ((q[None, :] <= i[:, None])
                     & (q[None, :] >= anchor[:, None] - self.window))
                m = m | (j < self.sinks)[None, :]
            m = m[None, None]
            type(self)._mask_cache[key] = m
        return m

    def forward(self, x, pos, wk_buf, wv_buf, bank=None, pool=None, layer=0):
        B, T, _ = x.shape
        H, hd, S = self.h, self.hd, self.sinks
        q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
        q = self.rope(self.q_norm(q.view(B, T, H, hd).transpose(1, 2)), pos)
        k = self.rope(self.k_norm(k.view(B, T, H, hd).transpose(1, 2)), pos)
        v = v.view(B, T, H, hd).transpose(1, 2)
        sk = self.sink_k.unsqueeze(0).expand(B, H, S, hd)
        sv = self.sink_v.unsqueeze(0).expand(B, H, S, hd)
        if wk_buf is not None:
            keys = torch.cat([sk, wk_buf, k], dim=2)
            vals = torch.cat([sv, wv_buf, v], dim=2)
        else:
            keys = torch.cat([sk, k], dim=2)
            vals = torch.cat([sv, v], dim=2)
        mask = self._attn_mask(T, keys.shape[2], x.device)
        y = F.scaled_dot_product_attention(q, keys, vals, attn_mask=mask)
        x = x + self.out(y.transpose(1, 2).reshape(B, T, -1))
        if self.exact and bank is not None and bank.shape[1] > 0:
            qs = self.sq(x)                                    # (B, T, d)
            att = torch.softmax(qs @ bank.transpose(1, 2), dim=-1)
            x = x + torch.sigmoid(self.sg(x)) * (att @ bank)
        if pool is not None:
            x = x + pool(x, layer)
        else:
            x = x + self.mlp(self.n2(x))
        return x, k, v


class SlowPath(nn.Module):
    """[3] level hierarchy; scalar or GDN-2 channel-wise erase/write gates."""

    def __init__(self, d, levels=4, branch=4, gdn2=False):
        super().__init__()
        self.levels, self.branch, self.d, self.gdn2 = levels, branch, d, gdn2
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.read_proj = nn.Linear(d, d, bias=False)
        self.gates = nn.Parameter(torch.tensor([1.0, 0.5, 0.25, 0.125][:levels]))
        if gdn2:
            self.erase_g = nn.Linear(d, d)
            self.write_g = nn.Linear(d, d)

    def fresh_mems(self, B, dev, dtype):
        # a LIST of independent tensors: list-element reassignment is
        # autograd-clean; tensor-index assignment would be an illegal in-place write
        return [torch.zeros(B, self.d, self.d, device=dev, dtype=dtype)
                for _ in range(self.levels)]

    def level_for(self, tile_idx):
        for lvl in range(self.levels - 1, 0, -1):
            if (tile_idx + 1) % (self.branch ** lvl) == 0:
                return lvl
        return 0

    def step(self, z, mems, tile_idx):
        # z: (B, d); mems: (levels, B, d, d)
        q = self.wq(z)
        read = torch.zeros_like(q)
        for l in range(self.levels):
            read = read + self.gates[l] * torch.einsum("bij,bj->bi", mems[l], q)
        lvl = self.level_for(tile_idx)
        k = self.wk(z)
        v = torch.tanh(self.wv(z))
        kh = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        M = mems[lvl]
        mk = torch.einsum("bij,bj->bi", M, kh)
        upd = torch.einsum("bi,bj->bij", v - mk, kh)
        if self.gdn2:
            b_g = torch.sigmoid(self.erase_g(z))
            w_g = torch.sigmoid(self.write_g(z))
            mems[lvl] = b_g[:, :, None] * M + w_g[:, :, None] * upd
        else:
            mems[lvl] = M + upd
        return torch.tanh(self.read_proj(read))


class Loom2(nn.Module):
    def __init__(self, vocab=260, d=128, layers=8, heads=4, window=128, sinks=4,
                 levels=4, branch=4, gdn2=False, use_index=False,
                 exact_every=0, moe=False, zp=False, tile=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([
            LoomBlock(d, heads, window, sinks,
                      exact=(exact_every > 0 and (li % exact_every == exact_every - 1)))
            for li in range(layers)])
        self.pool = SharedPool(d, layers) if moe else None
        self.slow = SlowPath(d, levels, branch, gdn2) if levels > 0 else None
        self.use_index = use_index
        self.idx_proj = nn.Linear(d, d, bias=False) if use_index else None
        self.idx_gate = nn.Linear(d, 1) if use_index else None
        self.zp_w = nn.Parameter(torch.zeros(layers)) if zp else None
        self.norm = RMSNorm(d)
        self.d, self.tile, self.layers = d, tile, layers

    def forward(self, ids, ids_cpu=None, ent=None):
        B, T = ids.shape
        dev = ids.device
        read_vec = torch.zeros(B, self.d, device=dev)
        mems = self.slow.fresh_mems(B, dev, self.emb.weight.dtype) if self.slow else None
        index = [dict() for _ in range(B)] if self.use_index else None
        bank = None
        wbufs = [(None, None)] * len(self.blocks)
        outs = []
        tiles = segment_tiles(T, self.tile)
        for ti, (t0, t1) in enumerate(tiles):
            x = self.emb(ids[:, t0:t1])
            if self.slow is not None:
                x = x + read_vec[:, None, :]
            if self.use_index:
                idx_add = torch.zeros_like(x)
                for b in range(B):
                    key = tuple(ids_cpu[b, t0:t1].tolist()) if ids_cpu is not None else None
                    if key is not None and key in index[b]:
                        z_prev = index[b][key]
                        gate = torch.sigmoid(self.idx_gate(z_prev)).mean()
                        idx_add[b] = (torch.tanh(self.idx_proj(z_prev)) * gate)[None, :]
                x = x + idx_add
            pos = torch.arange(t0, t1, device=dev)
            hs = []
            newkv = []
            for li, blk in enumerate(self.blocks):
                x, k, v = blk(x, pos, wbufs[li][0], wbufs[li][1],
                              bank=bank, pool=self.pool, layer=li)
                hs.append(x)
                newkv.append((k, v))
            for li, (k, v) in enumerate(newkv):
                wk_buf, wv_buf = wbufs[li]
                wk = torch.cat([wk_buf, k], dim=2) if wk_buf is not None else k
                wv = torch.cat([wv_buf, v], dim=2) if wv_buf is not None else v
                if wk.shape[2] > 128:
                    wk, wv = wk[:, :, -128:], wv[:, :, -128:]
                wbufs[li] = (wk, wv)
            outs.append(x)
            if (self.slow is not None or self.pool is not None
                    or self.zp_w is not None or self.use_index):
                if self.zp_w is not None:
                    w = torch.softmax(self.zp_w, dim=0)
                    z = sum(w[l] * hs[l].mean(dim=1) for l in range(self.layers))
                else:
                    z = x.mean(dim=1)
                # every persisted memory content is bounded: the bank, the index
                # and the slow path all feed back into the residual stream, and an
                # unbounded loop there is the NaN mechanism we already met once
                z = torch.tanh(z)
            else:
                z = None
            if z is not None:
                bank = z[:, None, :] if bank is None else torch.cat([bank, z[:, None, :]], dim=1)
            if self.slow is not None:
                read_vec = self.slow.step(z, mems, ti)
            if self.use_index and ids_cpu is not None and z is not None:
                for b in range(B):
                    key = tuple(ids_cpu[b, t0:t1].tolist())
                    # detached snapshot: the index persists across steps, so it
                    # must never hold autograd history (that was the 7 GB leak)
                    index[b][key] = z[b].detach()
        h = torch.cat(outs, dim=1)
        return F.linear(self.norm(h), self.emb.weight)
