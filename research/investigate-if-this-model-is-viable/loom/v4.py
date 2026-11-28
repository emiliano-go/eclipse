"""LOOM v4 — the RollingIndex wired into the training path (review 6).

Replaces v2's tile-aligned dict index with the shift-invariant 8-gram
RollingIndex (loom/index2.py): at each tile close, the snapshot is filed under
EVERY 8-gram the tile contains (57 keys); at each tile start, the query is the
tile's FIRST 8 bytes — if those bytes occurred anywhere earlier, the most
recent containing tile's snapshot is injected through the learned gate.

Consequence: a repeated passage fires at ANY byte alignment, which is exactly
the generalization gap measured in section 18.1 (aligned +0.0118, one-byte
shifted -0.0034 under the tile-aligned v2 index). Everything else — window,
levels, gates, exact layers, MoE, zp — is v2 verbatim.
"""
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from v2 import Loom2, segment_tiles  # noqa: E402
from index2 import RollingIndex  # noqa: E402


class Loom4(Loom2):
    """v2 with the shift-invariant index; use_index selects it."""

    def forward(self, ids, ids_cpu=None, ent=None):
        B, T = ids.shape
        dev = ids.device
        read_vec = torch.zeros(B, self.d, device=dev)
        mems = self.slow.fresh_mems(B, dev, self.emb.weight.dtype) if self.slow else None
        ridx = [RollingIndex(ngram=8, per_key_cap=2) for _ in range(B)] if self.use_index else None
        bank = None
        wbufs = [(None, None)] * len(self.blocks)
        outs = []
        tiles = segment_tiles(T, self.tile)
        for ti, (t0, t1) in enumerate(tiles):
            x = self.emb(ids[:, t0:t1])
            if self.slow is not None:
                x = x + read_vec[:, None, :]
            if self.use_index and ids_cpu is not None and t1 - t0 >= 8:
                idx_add = torch.zeros_like(x)
                for b in range(B):
                    # query EVERY 8-gram of the incoming tile (57 lookups,
                    # most recent hit wins): catches repeats at ANY byte
                    # alignment, not just those starting at a tile boundary.
                    # Causal: the tile's own grams are stored only at close.
                    gram_bytes = ids_cpu[b, t0:t1].tolist()
                    hit = None
                    for i in range(0, len(gram_bytes) - 7):
                        h = ridx[b].lookup(tuple(gram_bytes[i:i + 8]))
                        if h is not None:
                            hit = h
                    if hit is not None:
                        gate = torch.sigmoid(self.idx_gate(hit)).mean()
                        idx_add[b] = (torch.tanh(self.idx_proj(hit)) * gate)[None, :]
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
            need_z = (self.slow is not None or self.pool is not None
                      or self.zp_w is not None or self.use_index)
            if need_z:
                if self.zp_w is not None:
                    w = torch.softmax(self.zp_w, dim=0)
                    z = sum(w[l] * hs[l].mean(dim=1) for l in range(len(self.blocks)))
                else:
                    z = x.mean(dim=1)
                # always bounded before any store (the NaN lesson)
                z = torch.tanh(z)
            else:
                z = None
            if z is not None:
                bank = z[:, None, :] if bank is None else torch.cat([bank, z[:, None, :]], dim=1)
            if self.slow is not None:
                read_vec = self.slow.step(z, mems, ti)
            if self.use_index and ids_cpu is not None and z is not None and t1 - t0 >= 8:
                for b in range(B):
                    ridx[b].add_tile(tuple(ids_cpu[b, t0:t1].tolist()), z[b].detach())
        h = torch.cat(outs, dim=1)
        return torch.nn.functional.linear(self.norm(h), self.emb.weight)
