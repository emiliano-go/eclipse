"""Per-byte decode over the keys the model actually attends to.

Loom6.forward re-runs every tile of the prefix on every call, so decoding one
byte at context L costs a forward over all L positions: measured 8.42 ms per
byte at 512 bytes against 9.15 us per byte for bulk prefill.

What a position may look at is bounded, and _attn_mask already says how: every
sink, then the band [64*floor(i/64) - 128, i] where i is the row inside the
1024-byte block. The band is at most 193 keys whatever the context length, so
a stepper that carries those keys and feeds one byte at a time does the same
arithmetic as a full prefill without redoing it.

bench_cached.py compares every position up to 1500 bytes, across the 1024-byte
block boundary, before any timing is quoted.

Not carried: the slow path and the persistent index. The lean checkpoint has
neither (levels 0, use_index False); a checkpoint with them would also need
their per-block reads and writes replayed here.
"""
import torch

KEEP = 200  # window 128 + band 64 + the new byte, rounded up


class Stepper:
    def __init__(self, model, window: int = 128, band: int = 64):
        self.m = model
        self.dev = next(model.parameters()).device
        self.tile = int(getattr(model, "tile", 1024))
        self.window, self.band = window, band
        self.t = 0
        self.k = [None] * len(model.blocks)
        self.v = [None] * len(model.blocks)
        self.k0 = 0  # absolute position of the oldest carried key

    def visible_from(self) -> int:
        """Oldest absolute position the next byte may attend to."""
        t = self.t
        t_off = (t // self.tile) * self.tile
        anchor = t_off + self.band * ((t - t_off) // self.band)
        return anchor - self.window

    @torch.no_grad()
    def byte(self, ids: torch.Tensor) -> torch.Tensor:
        """ids (1, k) int64 -> logits (1, k, vocab) for the new positions."""
        m = self.m
        lo = self.visible_from()
        cut = 0 if self.k[0] is None else max(0, lo - self.k0)
        x = m.emb(ids)
        pos = torch.arange(self.t, self.t + ids.shape[1], device=self.dev)
        new = []
        for li, blk in enumerate(m.blocks):
            if self.k[li] is None or cut >= self.k[li].shape[2]:
                wk = wv = None
            else:
                wk, wv = self.k[li][:, :, cut:], self.v[li][:, :, cut:]
            x, kk, vv = blk(x, pos, wk, wv)
            new.append((kk, vv))
        if self.k[0] is None:
            self.k0 = self.t
        for li, (kk, vv) in enumerate(new):
            if self.k[li] is None:
                self.k[li], self.v[li] = kk, vv
            else:
                self.k[li] = torch.cat([self.k[li], kk], dim=2)
                self.v[li] = torch.cat([self.v[li], vv], dim=2)
        n = self.k[0].shape[2]
        if n > KEEP:
            drop = n - KEEP
            for li in range(len(self.k)):
                self.k[li], self.v[li] = self.k[li][:, :, drop:], self.v[li][:, :, drop:]
            self.k0 += drop
        self.t += ids.shape[1]
        return torch.nn.functional.linear(m.norm(x), m.emb.weight)
