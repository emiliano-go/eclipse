"""Stateful prefill + byte-at-a-time decode for Loom2 (review item A).

New file by design: the grid is executing v2.py right now, so nothing in it is
edited. This module reuses v2's blocks and slow path verbatim, wrapped in an
explicit state object with two entry points:

  prefill(model, ids, state)  -- tiles of 64 over a prefix
  decode_step(model, byte, state) -- one byte, T=1 tile

Decode semantics notes (honest quantizations, matched to prefill):
  - the slow path, bank and index fire every 64th byte (the tile boundary),
    with z pooled over the tile's per-layer means — identical to prefill;
  - the index read happens at tile CLOSE on the completed tile's bytes and
    injects into the next tile: this reproduces prefill's "snapshot of what
    followed the same 64 bytes" semantics under generation.
"""
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")


class DecState:
    def __init__(self, model, dev):
        d = model.d
        self.wbufs = [(None, None)] * len(model.blocks)
        self.mems = model.slow.fresh_mems(1, dev, torch.float32) if model.slow else None
        self.bank = None                     # (1, n_tiles, d) or None
        self.index = dict() if model.use_index else None
        self.read_vec = torch.zeros(1, d, device=dev)
        self.idx_hold = torch.zeros(1, 1, d, device=dev)
        self.pos = 0
        self.tiles = 0
        self.byte_count = 0                  # within the current tile
        self.zacc = [torch.zeros(d, device=dev) for _ in range(len(model.blocks))]
        self.tile_cpu = []                   # bytes of the current tile (for the index)


def _tile_forward(model, ids_tile, state, key=None):
    """One tile of shape (1, T) through the blocks. Returns per-layer hiddens."""
    x = model.emb(ids_tile)
    if model.slow is not None:
        x = x + state.read_vec[:, None, :] + state.idx_hold
    pos = torch.arange(state.pos, state.pos + ids_tile.shape[1], device=ids_tile.device)
    newkv = []
    hs = []
    for li, blk in enumerate(model.blocks):
        summ = state.bank if (blk.exact and state.bank is not None) else None
        x, k, v = blk(x, pos, state.wbufs[li][0], state.wbufs[li][1],
                      bank=summ, pool=model.pool, layer=li)
        hs.append(x)
        newkv.append((k, v))
    for li, (k, v) in enumerate(newkv):
        wk_buf, wv_buf = state.wbufs[li]
        wk = torch.cat([wk_buf, k], dim=2) if wk_buf is not None else k
        wv = torch.cat([wv_buf, v], dim=2) if wv_buf is not None else v
        if wk.shape[2] > 128:
            wk, wv = wk[:, :, -128:], wv[:, :, -128:]
        state.wbufs[li] = (wk, wv)
    state.pos += ids_tile.shape[1]
    return x, hs


def _close_tile(model, state):
    """Fire the slow path, bank and index on the accumulated 64-byte tile."""
    if state.byte_count == 0:
        return
    T = state.byte_count
    if model.zp_w is not None:
        w = torch.softmax(model.zp_w, dim=0)
        z = sum(w[l] * (state.zacc[l] / T) for l in range(len(model.blocks)))
    else:
        z = state.zacc[-1] / T
    z = torch.tanh(z)[None]
    if model.use_index and state.index is not None:
        key = tuple(state.tile_cpu)
        if key in state.index:               # read: snapshot of what followed
            z_prev = state.index[key]
            gate = torch.sigmoid(model.idx_gate(z_prev)).mean()
            state.idx_hold = (torch.tanh(model.idx_proj(z_prev)) * gate)[None, None, :]
        else:
            state.idx_hold = torch.zeros_like(state.idx_hold)
        state.index[key] = z[0].detach()     # write: detached snapshot
    state.bank = z[:, None, :] if state.bank is None else torch.cat([state.bank, z[:, None, :]], dim=1)
    if model.slow is not None:
        state.read_vec = model.slow.step(z, state.mems, state.tiles)
    state.tiles += 1
    state.byte_count = 0
    state.tile_cpu = []
    state.zacc = [torch.zeros_like(z0) for z0 in state.zacc]


def flush(model, state):
    """Close a partial tile (review 2, concern 2): a prompt ending mid-tile
    leaves its last bytes in the window but unfiled. Flush files them into the
    bank, index and memory so decode starts with everything consumed."""
    _close_tile(model, state)


def prefill(model, ids, state):
    """ids: (1, T) long on device. Tiles of 64; returns logits (1, T, vocab)."""
    outs = []
    T = ids.shape[1]
    ids_cpu = ids[0].cpu().tolist()
    for t0 in range(0, T, 64):
        t1 = min(t0 + 64, T)
        x, hs = _tile_forward(model, ids[:, t0:t1], state)
        outs.append(x)
        n = t1 - t0
        for l in range(len(model.blocks)):
            state.zacc[l] = state.zacc[l] + hs[l][0].mean(0) * n
        state.byte_count += n
        state.tile_cpu.extend(ids_cpu[t0:t1])
        if state.byte_count == 64:
            _close_tile(model, state)
    h = torch.cat(outs, dim=1)
    return F.linear(model.norm(h), model.emb.weight)


def decode_step(model, byte, state):
    """One byte: (1,1) long tensor. Returns logits (1, 1, vocab)."""
    x, hs = _tile_forward(model, byte, state)
    for l in range(len(model.blocks)):
        state.zacc[l] = state.zacc[l] + hs[l][0].mean(0)
    state.byte_count += 1
    state.tile_cpu.append(int(byte[0, 0].item()))
    if state.byte_count == 64:
        _close_tile(model, state)
    return F.linear(model.norm(x), model.emb.weight)
