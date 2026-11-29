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

Compiled repeats the same arithmetic through torch.compile, which folds the
roughly 120 python-level operations per call into one graph: 18.4 us per byte
against 103 for Stepper fed 64 bytes at a time. bench_cached.py checks both
against a full prefill before quoting either.
"""
import torch

KEEP = 200  # window 128 + band 64 + the new byte, rounded up


def visible_from(t: int, tile: int, window: int, band: int) -> int:
    """Oldest absolute position the byte at t may attend to."""
    t_off = (t // tile) * tile
    anchor = t_off + band * ((t - t_off) // band)
    return anchor - window


def band_end(t: int, tile: int, band: int) -> int:
    """First position whose anchor differs from the byte at t's anchor."""
    t_off = (t // tile) * tile
    return min(t_off + tile, t_off + band * ((t - t_off) // band + 1))


def _step(ids, kb, vb, pos, model):
    """ids (1,n), kb/vb (L,1,H,m,D) or None, pos (n,) -> logits, new k, new v.

    Stateless, so torch traces it once and the buffers stay with the caller.
    """
    x = model.emb(ids)
    ks, vs = [], []
    for li, blk in enumerate(model.blocks):
        x, k, v = blk(x, pos,
                      None if kb is None else kb[li],
                      None if vb is None else vb[li])
        ks.append(k)
        vs.append(v)
    logits = torch.nn.functional.linear(model.norm(x), model.emb.weight)
    return logits, torch.stack(ks), torch.stack(vs)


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
        return visible_from(self.t, self.tile, self.window, self.band)

    def band_end(self) -> int:
        """First absolute position whose anchor differs from the next byte's.

        _attn_mask anchors every row to its own 64-byte group, so rows in one
        call must share a group or the rows after the first look further back
        than they should. That caps a block call at 64 bytes.
        """
        return band_end(self.t, self.tile, self.band)

    def chunk(self, ids: torch.Tensor) -> torch.Tensor:
        """ids (1, n) -> logits (1, n, vocab), split at band edges."""
        out, i = [], 0
        while i < ids.shape[1]:
            j = min(ids.shape[1], i + self.band_end() - self.t)
            out.append(self.byte(ids[:, i:j]))
            i = j
        return out[0] if len(out) == 1 else torch.cat(out, dim=1)

    @torch.no_grad()
    def byte(self, ids: torch.Tensor) -> torch.Tensor:
        """ids (1, k) int64 -> logits (1, k, vocab) for the new positions.

        k must fit inside one band; use chunk() rather than calling this with a
        longer run, because the rows after the first would see too far back.
        """
        m = self.m
        if self.t + ids.shape[1] > self.band_end():
            raise ValueError(
                f"{ids.shape[1]} bytes from {self.t} crosses the band edge at "
                f"{self.band_end()}; call chunk() instead")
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


class Compiled(Stepper):
    """The arithmetic of Stepper, traced into one graph per call.

    Stepper stays the reference so the comparison is not the compiled path
    checking itself. The buffers are stacked into a single tensor because torch
    traces one argument better than eight.

    Decode only: the graph captures the weights it was traced with, so a
    training step invalidates it. Keep the run width constant, 64 bytes:
    dynamo holds one graph per carried width, and a mixed-size stream spends
    its recompile limit and falls back to eager for the rest of the process.
    """

    def __init__(self, model, window: int = 128, band: int = 64, mode: str = "default"):
        super().__init__(model, window, band)
        self.k = self.v = None           # stacked (layers, 1, heads, keys, dim)
        try:
            self.fn = torch.compile(_step, mode=mode, dynamic=True, fullgraph=False)
        except Exception:
            self.fn = _step

    @torch.no_grad()
    def byte(self, ids: torch.Tensor) -> torch.Tensor:
        if self.t + ids.shape[1] > self.band_end():
            raise ValueError(
                f"{ids.shape[1]} bytes from {self.t} crosses the band edge at "
                f"{self.band_end()}; call chunk() instead")
        # The carried slice must be exactly what the byte may see: _attn_mask
        # marks every carried key visible for calls of 64 rows or fewer, so a
        # wider slice would be attended to.
        #
        # Once the buffer is full, cut = lo - k0 advances with t and the slice
        # keeps one width (129 keys for 64-byte runs), so dynamo holds a single
        # graph. During the first KEEP bytes the width does vary, and letting
        # dynamo see that burns its recompile limit and drops the whole process
        # back to eager, so the ramp stays eager on purpose.
        steady = self.k is not None and self.k.shape[3] >= KEEP
        fn = self.fn if steady else _step
        kb = vb = None
        if self.k is not None:
            cut = max(0, self.visible_from() - self.k0)
            if cut < self.k.shape[3]:
                kb, vb = self.k[:, :, :, cut:], self.v[:, :, :, cut:]
        pos = torch.arange(self.t, self.t + ids.shape[1], device=self.dev)
        logits, nk, nv = fn(ids, kb, vb, pos, self.m)
        self._carry(nk, nv)
        self.t += ids.shape[1]
        return logits

    def _carry(self, nk: torch.Tensor, nv: torch.Tensor) -> None:
        if self.k is None:
            self.k, self.v, self.k0 = nk, nv, self.t
        else:
            self.k = torch.cat([self.k, nk], dim=3)
            self.v = torch.cat([self.v, nv], dim=3)
        drop = max(0, self.k.shape[3] - KEEP)
        if drop:
            self.k = self.k[:, :, :, drop:].contiguous()
            self.v = self.v[:, :, :, drop:].contiguous()
            self.k0 += drop
