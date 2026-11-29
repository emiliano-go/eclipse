"""LOOM v6 — persistent cross-stream index + predictive-coding loss + sleep.

Three changes over v5, each from a measured diagnosis:

1. PERSISTENT CROSS-STREAM INDEX (the far-retrieval fix, from the gate
   diagnostic: the READ content is OOD at 4K because training never
   retrieved from that far back). The index table persists across training
   steps; retrieval events are synthesized at log-uniform[64, 8192]
   distances with >=30% beyond 2048 (Memorizing Transformers 2203.08913's
   recipe: distance-blind reads exercised at far distances).

2. PREDICTIVE-CODING LOSS (from the neuroscience research: 2604.03263
   improves delayed-recall 14.396 -> 12.031 with a k-step-ahead prediction
   head). The bank's readout gets graded on predicting k tiles ahead,
   forcing it to carry information forward.

3. SLEEP LOOP (from Sleep-time Compute 2605.26099: N offline recurrent
   passes converting bank content into delta-rule fast weights, then the
   bank is compressed). The delta-rule levels ARE the persistent fast
   weights; the sleep pass replays bank entries into them.
"""
import math
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from v5 import Loom5  # noqa: E402
from v2 import TILE   # noqa: E402


class PersistentIndex:
    """Cross-stream index: the table persists across training steps.

    Snapshots survive stream boundaries; a training stream's reads hit
    content stored in earlier streams (the far-retrieval regime).
    """

    def __init__(self, table_bits=18, d=128, device="cuda"):
        self.size = 1 << table_bits
        self.d = d
        self.device = device
        self.table = torch.zeros(self.size, d, device=device)
        self.seen = torch.zeros(self.size, 1, device=device)
        # fingerprint of the key that last wrote each slot (-1 = empty);
        # a retrieve only counts if the fingerprint matches, so two
        # 8-grams colliding on the same slot cannot read each other.
        self.fp = torch.full((self.size,), -1, dtype=torch.long, device=device)
        self.age = torch.zeros(self.size, dtype=torch.long, device=device)
        self.tick = 0
        self.read_only = False

    def clone(self):
        """Deep copy — eval passes a clone so evaluation stores never
        pollute the live index (findings F2/F3 of the adversarial audit)."""
        other = PersistentIndex(table_bits=int(math.log2(self.size)), d=self.d,
                                device=self.device)
        other.table = self.table.clone()
        other.seen = self.seen.clone()
        other.fp = self.fp.clone()
        other.age = self.age.clone()
        other.tick = self.tick
        other.read_only = self.read_only
        return other

    def store(self, keys, snapshots):
        """keys: (n,) int64; snapshots: (n, d) — scatter, latest-wins.

        Duplicate slots WITHIN one call must resolve to the LAST writer for
        all three tensors together: three independent scatters over
        duplicate indices let fp record key K while table holds a different
        same-call writer's snapshot (audit F1 — the fingerprint defense
        defeated by call-internal collisions). Dedupe first.
        """
        if self.read_only:
            return
        idx = keys % self.size
        order = torch.argsort(idx, stable=True)
        idx_s = idx[order]
        keep = torch.ones_like(idx_s, dtype=torch.bool)
        keep[:-1] = idx_s[:-1] != idx_s[1:]  # last occurrence per slot
        f_idx = idx_s[keep]
        self.table[f_idx] = snapshots[order][keep].detach()
        self.seen[f_idx] = 1.0
        self.fp[f_idx] = keys[order][keep]
        self.age[f_idx] = self.tick
        self.tick += 1

    def retrieve(self, keys):
        """keys: (n,) -> (values (n,d), hit (n,1)).

        hit is 1 only when the slot was written by THIS key (fingerprint
        match); a slot overwritten by a different colliding 8-gram reads as
        empty rather than returning the wrong snapshot.
        """
        idx = keys % self.size
        hit = (self.seen[idx].squeeze(-1) > 0) & (self.fp[idx] == keys)
        return self.table[idx], hit.float().unsqueeze(-1)


def sample_far_distances(rng, n, d_min=64, d_max=8192, far_min=2048, far_frac=0.35):
    """A mix that GUARANTEES far_frac of distances land above far_min: the
    far fraction is drawn log-uniform from [far_min, d_max]; the rest from
    [d_min, far_min). This makes >= 30% beyond 2048 structural, not
    an accident of the log-uniform's tails."""
    n_far = max(1, int(n * far_frac))
    n_near = n - n_far
    far = np.exp(rng.uniform(math.log(far_min), math.log(d_max), n_far))
    near = np.exp(rng.uniform(math.log(d_min), math.log(far_min), n_near)) if n_near else np.array([])
    all_d = np.concatenate([far, near])
    rng.shuffle(all_d)
    return all_d.astype(int)


class Loom6(Loom5):
    """v5 + persistent index + predictive-coding loss + sleep."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.k_ahead = 4
        self.pc_head = nn.Linear(self.d, self.d, bias=False)

    def pack_keys(self, ids):
        """(B,T) -> (B,T) int64: trailing 8-gram, base-261 over (id+1).

        The vocab has 260 symbols (raw bytes + EOT etc.), so plain base-256
        folding is non-injective (ids >= 256 alias). Folding (id+1) in base
        261 keeps distinct 8-grams distinct up to int64 wraparound; the
        stored fingerprint then rejects the ~0 remaining collisions.
        """
        B, T = ids.shape
        keys = torch.zeros(B, T, dtype=torch.int64, device=ids.device)
        for k in range(8):
            shifted = torch.zeros_like(ids)
            shifted[:, k:] = ids[:, :T - k] if k > 0 else ids
            keys = keys * 261 + (shifted + 1)
        # sentinel for the 7 stream-head partial keys: a -1 key can never
        # fingerprint-match a stored key (stores only receive positions >= 7),
        # so the aliasing of audit F5 is blocked at the index level itself.
        keys[:, :min(7, T)] = -1
        return keys

    def forward(self, ids, ids_cpu=None, ent=None, persistent_index=None,
                sink=None, state=None, state_out=None, keys=None):
        """sink=(t0, t1, logits_tile) scores a tile and releases it, for
        prefill long enough that retaining every logit would not fit.

        state= continues an earlier call and state_out= captures what the next
        call needs, so a long prefill can be scanned in windows instead of
        held as one tensor. A window is NOT a stream head: its first positions
        have real 8-grams reaching back into the previous window, so the caller
        passes keys= (built from the bytes before the window) and pack_keys is
        not used -- otherwise the boundary would be scored with -1 sentinels.
        """
        B, T = ids.shape
        dev = ids.device
        st = state or {}
        t_off = int(st.get("t", 0))
        if t_off % self.tile:
            raise ValueError(f"state is not tile-aligned: t={t_off} tile={self.tile}")
        read_vec = st.get("read_vec")
        if read_vec is None:
            read_vec = torch.zeros(B, self.d, device=dev)
        mems = st.get("mems")
        if mems is None and self.slow is not None:
            mems = self.slow.fresh_mems(B, dev, self.emb.weight.dtype)
        if keys is None and self.use_index and persistent_index is not None:
            keys = self.pack_keys(ids)

        g = ({n: self.gates.value(n) for n in self.gates.names}
             if hasattr(self, "gates") else {})
        zero = torch.tensor(0.0, device=dev)
        one = torch.tensor(1.0, device=dev)
        bank = st.get("bank")
        bank_reads = []
        wbufs = st.get("wbufs") or [(None, None)] * len(self.blocks)
        tile_base = t_off // self.tile
        outs = []
        tiles = [(a, min(a + self.tile, T)) for a in range(0, T, self.tile)]
        for ti, (t0, t1) in enumerate(tiles):
            x = self.emb(ids[:, t0:t1])
            if self.slow is not None:
                # gated: an organ the model can switch off has to appear in the
                # graph, otherwise its gate is decoration (see probe_gategrad)
                x = x + g.get("slow", one) * read_vec[:, None, :]
            if self.use_index and persistent_index is not None:
                h = keys[:, t0:t1].reshape(-1)
                raw, seen = persistent_index.retrieve(h)
                raw = raw.view(B, t1 - t0, self.d)
                seen = seen.view(B, t1 - t0, 1)
                if t_off + t0 == 0 and t1 >= 7:
                    # stream-head positions 0..6 have partial (zero-padded)
                    # keys whose most-significant byte IS the current byte —
                    # they alias any stored 8-gram ending in it (audit F5).
                    seen[:, :7] = 0.0
                gate = torch.sigmoid(self.idx_gate(raw))
                g_idx = g.get("index", torch.tensor(1.0, device=dev))
                idx_add = g_idx * torch.tanh(self.idx_proj(raw)) * gate * seen
                x = x + idx_add
            pos = torch.arange(t0, t1, device=dev) + t_off
            # n_passes > 1 is inference-time "thinking": the same block stack is
            # applied again to the same hidden state with the same window KV, so
            # each byte costs more serial compute and no parameter is added.
            # Default 1 leaves every existing run bit-identical.
            npass = int(getattr(self, "n_passes", 1))
            for _pass in range(npass):
                hs = []
                newkv = []
                for li, blk in enumerate(self.blocks):
                    x, k, v = blk(x, pos, wbufs[li][0], wbufs[li][1],
                                  bank=bank, pool=self.pool, layer=li,
                                  g_bank=g.get("bank", zero), g_moe=g.get("moe", zero))
                    hs.append(x)
                    newkv.append((k, v))
            for li, (k, v) in enumerate(newkv):
                wk_buf, wv_buf = wbufs[li]
                wk = torch.cat([wk_buf, k], dim=2) if wk_buf is not None else k
                wv = torch.cat([wv_buf, v], dim=2) if wv_buf is not None else v
                if wk.shape[2] > 128:
                    wk, wv = wk[:, :, -128:], wv[:, :, -128:]
                wbufs[li] = (wk, wv)
            if sink is None:
                outs.append(x)
            else:
                sink(t0, t1, torch.nn.functional.linear(self.norm(x), self.emb.weight))
            need_z = (self.slow is not None or self.pool is not None
                      or self.zp_w is not None or self.use_index)
            if need_z:
                if self.zp_w is not None:
                    # z = (1-g) * last layer + g * the learned cross-layer
                    # mixture, so gate 1 reproduces the ungated path exactly
                    # and gate 0 reduces the read to the final layer alone.
                    w = torch.softmax(self.zp_w, dim=0)
                    z_mix = sum(w[l] * hs[l].mean(dim=1)
                                for l in range(len(self.blocks)))
                    z_last = (hs[-1].mean(dim=1) if hs else x.mean(dim=1))
                    g_zp = g.get("zp", one)
                    z = (1.0 - g_zp) * z_last + g_zp * z_mix
                else:
                    z = x.mean(dim=1)
                z = torch.tanh(z)
            else:
                z = None
            if z is not None:
                bank = z[:, None, :] if bank is None else torch.cat(
                    [bank, z[:, None, :]], dim=1)
                bank_reads.append(z)
            if self.slow is not None:
                read_vec = self.slow.step(z, mems, tile_base + ti)
            if self.use_index and persistent_index is not None and z is not None and t1 - t0 >= 8:
                # The index keys on the following 8-gram and stores one summary
                # per reference tile, so a block wider than TILE has to build
                # one summary per TILE-wide stretch. Broadcasting the block
                # summary over every key would let a single vector stand for 8
                # or 64 different passages, which is a different index, not a
                # faster one. At TILE the branch below reproduces the old path
                # exactly, including its admission rule: a reference tile stores
                # positions 7..TILE-1 and skips its first seven, because those
                # seven are the ones whose leading context sits in the previous
                # tile.
                local = torch.arange(t1 - t0, device=dev)
                keep = (local % TILE) >= 7
                if (t1 - t0) % TILE == 0 and hs:
                    nsub = (t1 - t0) // TILE
                    sub = [hh.view(B, nsub, TILE, self.d).mean(dim=2) for hh in hs]
                    if self.zp_w is not None:
                        w = torch.softmax(self.zp_w, dim=0)
                        z_sub = sum(w[l] * sub[l] for l in range(len(sub)))
                    else:
                        z_sub = sub[-1]
                    zs = torch.tanh(z_sub)[:, (local // TILE)[keep]].reshape(-1, self.d)
                else:
                    nsel = int(keep.sum())
                    zs = z.detach().unsqueeze(1).expand(B, nsel, self.d).reshape(-1, self.d)
                wk = keys[:, t0:t1][:, keep]
                persistent_index.store(wk.reshape(-1), zs)

        if state_out is not None:
            # Everything the next window needs, detached: the KV window that
            # carries attention across the join, the bank, the slow-path
            # memory matrices and read vector, and the absolute position.
            state_out.update({
                "wbufs": [(None if k is None else k.detach(),
                           None if v is None else v.detach()) for k, v in wbufs],
                "bank": None if bank is None else bank.detach(),
                "read_vec": read_vec.detach(),
                "mems": None if mems is None else [m.detach() for m in mems],
                "tile_idx": tile_base + len(tiles),
                "t": t_off + T,
            })

        if sink is not None:
            # Long prefill scores each tile and drops it, so a multi-mebibyte
            # stream does not hold sequence x vocabulary activations at once.
            return None, bank_reads
        h = torch.cat(outs, dim=1)
        logits = torch.nn.functional.linear(self.norm(h), self.emb.weight)
        return logits, bank_reads

    def predictive_coding_loss(self, bank_reads):
        """k-step-ahead: from the bank read at tile t, predict the summary at
        tile t+k. Forces the bank readout to carry information forward."""
        if len(bank_reads) < self.k_ahead + 1:
            return torch.tensor(0.0, device=self.emb.weight.device)
        loss, count = 0.0, 0
        for t in range(len(bank_reads) - self.k_ahead):
            pred = self.pc_head(bank_reads[t])
            target = bank_reads[t + self.k_ahead].detach()
            loss = loss + torch.nn.functional.mse_loss(pred, target)
            count += 1
        return loss / max(1, count)

    def sleep_pass(self, bank_entries, mems, n_replay=32):
        """Offline consolidation: replay bank entries (newest-first) into the
        delta-rule state. The levels ARE the persistent fast weights."""
        if self.slow is None or not bank_entries or not mems:
            return {"replayed": 0}
        device = mems[0].device
        replayed = 0
        for i, entry in enumerate(reversed(bank_entries[-n_replay:])):
            z = entry.to(device)
            _ = self.slow.step(z, mems, replayed)
            replayed += 1
        return {"replayed": replayed, "levels": len(mems)}
