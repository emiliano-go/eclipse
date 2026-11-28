"""LOOM copy fix — content-preserving index + kNN-LM-style output mixing.

Diagnosis (readout_diag.py, clean ckpt loom8_v6_clean.pt):
  * the persistent index KEYS hit (56/57 on the far-copy query), but the
    stored VALUES are tanh means over 64 byte-embeddings — a linear probe
    z->phrase-bytes scores 0.0013 top-1 vs 0.0039 chance. The content is
    destroyed at storage time; no readout could ever copy it.
  * the residual at query positions does NOT contain the next phrase byte
    (probe 0.0039 = chance), and the output puts 4.8x BELOW-uniform
    probability on the target (argmax often the EOT id 256).

Fix, following the literature:
  * kNN-LM (arXiv 1911.00172) interpolates the LM distribution with a
    distribution formed from stored continuations of the matched n-gram —
    the copy bypasses the residual stream entirely.
  * Memorizing Transformers (2203.08913) gates retrieval with a learned
    scalar trained WITH the memory on; Zoology/Based (2312.04927,
    2402.18668) show recall needs a dedicated training incentive.

Mechanism (new file; v6.py untouched):
  ByteIndex      key = trailing 8-gram (v6.pack_keys), value = the byte id
                 that FOLLOWS the key position — content, not a summary.
  CopyGate       zero-init MLP on [base log-probs, stored-byte embedding,
                 hit flag] -> per-position gate g; g ~ sigmoid(-6) at init,
                 so step 0 is the clean model (the v5 identity-at-graft
                 lesson).
  mix_outputs     p = (1-g) p_model + g onehot(stored byte), at hit
                 positions only. Causal tile semantics match v6.forward:
                 retrieve at tile start, store at tile end.
"""
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")


class ByteIndex:
    """8-gram key -> following byte id. Same slot/fingerprint scheme as
    v6.PersistentIndex, so key collisions cannot read each other."""

    def __init__(self, table_bits=18, device="cuda"):
        self.size = 1 << table_bits
        self.device = device
        self.nb = torch.zeros(self.size, dtype=torch.long, device=device)
        self.fp = torch.full((self.size,), -1, dtype=torch.long, device=device)
        self.seen = torch.zeros(self.size, 1, device=device)

    def store(self, keys, next_bytes):
        """keys (n,), next_bytes (n,) — latest-wins, deduped (audit F1)."""
        idx = keys % self.size
        order = torch.argsort(idx, stable=True)
        idx_s = idx[order]
        keep = torch.ones_like(idx_s, dtype=torch.bool)
        keep[:-1] = idx_s[:-1] != idx_s[1:]
        f = idx_s[keep]
        self.nb[f] = next_bytes[order][keep]
        self.fp[f] = keys[order][keep]
        self.seen[f] = 1.0

    def retrieve(self, keys):
        idx = keys % self.size
        hit = (self.seen[idx].squeeze(-1) > 0) & (self.fp[idx] == keys)
        return self.nb[idx], hit.float().unsqueeze(-1)


def stream_hits(model, ids, bidx, tile=None):
    """Causal per-position (hit, stored_next_byte) for one forward.

    Mirrors v6.forward's tile timing: tile t's keys are retrieved at tile
    start (against stores from tiles < t and all earlier streams), then
    tile t's keys are stored at tile end.
    """
    tile = tile or model.tile
    B, T = ids.shape
    keys = model.pack_keys(ids)
    hits = torch.zeros(B, T, device=ids.device)
    nbs = torch.zeros(B, T, dtype=torch.long, device=ids.device)
    for t0 in range(0, T, tile):
        t1 = min(t0 + tile, T)
        nb, hit = bidx.retrieve(keys[:, t0:t1].reshape(-1))
        tl = t1 - t0
        hits[:, t0:t1] = hit.view(B, tl)
        nbs[:, t0:t1] = nb.view(B, tl)
        if t1 - t0 >= 8 and t1 < T + 1:
            wk = keys[:, t0 + 7:t1]                    # positions p in tile
            # next byte of p (p+1 <= T-1); last tile may include p = T-1
            p_hi = min(t1, T - 1)
            nbv = ids[:, t0 + 8:p_hi + 1].reshape(-1)  # ids[p+1] for p=t0+7..p_hi-1
            bidx.store(wk[:, : p_hi - (t0 + 7)].reshape(-1), nbv)
    return hits, nbs


class CopyGate(nn.Module):
    """Per-position learned gate for output mixing. Zero-init final layer,
    fixed -6 bias: g ~ 0.0025 at init => the model starts clean."""

    def __init__(self, d_emb=128, vocab=260, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vocab + d_emb + 1, hidden), nn.GELU(),
            nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, base_logprobs, nb_emb, hit):
        """base_logprobs (N,vocab), nb_emb (N,d), hit (N,1) -> g (N,1)."""
        x = torch.cat([base_logprobs, nb_emb, hit], dim=-1)
        return torch.sigmoid(self.net(x) - 6.0)


def mixed_log_probs(base_logits, targets_next, hit, g, targets=None, vocab=260):
    """EXACT log-space mixture, evaluated at `targets` (the true next bytes).

    p(t) = (1-gh) p_base(t) + gh [t == stored]; computed as
    log((1-gh) p_base(t)) (+) log(gh) when t == stored, so no epsilon ever
    floors tiny probabilities (a +1e-9 eps inside log() silently clamps
    p_target at e^-20.7 — fatal on batteries whose p_target underflows).
    """
    base_lp = F.log_softmax(base_logits.float(), dim=-1)
    g_eff = (g * hit).squeeze(-1)                    # (N,)
    lp = base_lp + torch.log1p(-g_eff)[:, None]       # base part everywhere
    if targets is None:
        return lp  # caller wants per-vocab log-probs (unused)
    lp_t = lp.gather(1, targets[:, None]).squeeze(1)
    match = (targets_next == targets) & (g_eff > 0)
    lp_t = torch.where(match,
                       torch.logaddexp(lp_t, torch.log(g_eff + 1e-45)),
                       lp_t)
    return lp_t


def farcopy_stream(model, va, phrase, put, at=4096, length=4300):
    """runv4.make_variant, device-agnostic clone (no import of runv4's dev)."""
    buf, i, n = [], 0, 0
    while n < length:
        buf.append(torch.as_tensor(va[i % len(va)][0]))
        n += buf[-1].shape[0]
        i += 1
    s = torch.cat(buf)[:length].clone()
    s[at:at + 64] = phrase
    if put:
        s[64:128] = phrase
    return s[None]
