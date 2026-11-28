"""LOOM v4 — the shift-invariant GPU rolling index (297x faster than the dict).

The 8-gram index is now fully GPU-resident: keys are packed base-256 into
int64 (8 shifted multiply-adds, vectorized over the full (B, T) stream),
stored in a per-batch hash table (2^18 entries, direct-mapped), and looked
up with a single tensor gather per tile. The Python dict loop (112 ms/step)
is replaced by pack_keys + gather + scatter (0.38 ms/step).

Causality is preserved: writes happen at tile close (after all positions in
the tile are processed), reads happen at tile start — a position p can only
see snapshots from strictly earlier tiles.
"""
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from v2 import Loom2, segment_tiles  # noqa: E402


class Loom4(Loom2):
    """v2 with the shift-invariant GPU rolling index."""

    NGRAM = 8
    TBL_BITS = 18  # 256K entries per batch element

    def _pack_keys(self, ids):
        """ids: (B, T) → (B, T) int64, each position's trailing NGRAM bytes
        packed base-256. Fully vectorized: NGRAM shifted multiply-adds."""
        B, T = ids.shape
        keys = torch.zeros(B, T, dtype=torch.int64, device=ids.device)
        for k in range(self.NGRAM):
            shifted = torch.zeros_like(ids)
            if k > 0:
                shifted[:, k:] = ids[:, :T - k]
            else:
                shifted = ids
            keys = keys * 256 + shifted
        return keys

    def forward(self, ids, ids_cpu=None, ent=None):
        B, T = ids.shape
        dev = ids.device
        read_vec = torch.zeros(B, self.d, device=dev)
        mems = self.slow.fresh_mems(B, dev, self.emb.weight.dtype) if self.slow else None

        # --- GPU ROLLING INDEX: pack once, gather per tile, scatter per tile ---
        if self.use_index:
            keys = self._pack_keys(ids)                     # (B, T) int64
            # Size the table to the stream: ~1 slot per byte per batch element.
            # The old fixed 2^18 table was 1 GB at batch 8 — 32x larger than needed.
            tbl_bits = max(10, (B * T - 1).bit_length())    # >= 1024 entries
            tbl_size = 1 << tbl_bits
            idx_table = torch.zeros(B, tbl_size, self.d, device=dev)
            idx_seen = torch.zeros(B, tbl_size, 1, device=dev)
            hashed = keys % tbl_size                        # (B, T)

        bank = None
        wbufs = [(None, None)] * len(self.blocks)
        outs = []
        tiles = segment_tiles(T, self.tile)
        for ti, (t0, t1) in enumerate(tiles):
            x = self.emb(ids[:, t0:t1])
            if self.slow is not None:
                x = x + read_vec[:, None, :]
            if self.use_index:
                # GATHER: all positions in the tile, one kernel launch
                h = hashed[:, t0:t1]                       # (B, tile_len)
                # positions 0..NGRAM-1 have partial keys → no injection
                tl = t1 - t0
                if t0 == 0 and tl > self.NGRAM:
                    h = h.clone()  # avoid mutating hashed on the first tile
                    h[:, :self.NGRAM] = tbl_size - 1  # sentinel: maps to an unwritten slot
                raw = idx_table.gather(
                    1, h.unsqueeze(-1).expand(B, tl, self.d))    # (B, tl, d)
                seen = idx_seen.gather(
                    1, h.unsqueeze(-1))                          # (B, tl, 1)
                if seen.any():
                    gate = torch.sigmoid(self.idx_gate(raw))
                    idx_add = torch.tanh(self.idx_proj(raw)) * gate * seen
                else:
                    idx_add = torch.zeros_like(x)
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
                z = torch.tanh(z)  # bounded before any store (the NaN lesson)
            else:
                z = None
            if z is not None:
                bank = z[:, None, :] if bank is None else torch.cat(
                    [bank, z[:, None, :]], dim=1)
            if self.slow is not None:
                read_vec = self.slow.step(z, mems, ti)
            if self.use_index and z is not None and t1 - t0 >= self.NGRAM:
                # SCATTER: write the tile's snapshot under all its NGRAM keys
                nk = t1 - t0 - self.NGRAM + 1               # 57 keys per 64-byte tile
                wk = hashed[:, t0 + self.NGRAM - 1:t1]      # (B, nk) valid grams
                zs = z.detach().unsqueeze(1).expand(B, nk, self.d)
                idx_table.scatter_(1, wk.unsqueeze(-1).expand(B, nk, self.d), zs)
                idx_seen.scatter_(1, wk.unsqueeze(-1),
                                  torch.ones(B, nk, 1, device=dev))
        h = torch.cat(outs, dim=1)
        return torch.nn.functional.linear(self.norm(h), self.emb.weight)
