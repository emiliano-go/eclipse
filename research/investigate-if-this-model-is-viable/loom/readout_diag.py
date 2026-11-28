"""Task 1: diagnose the copy/readout failure on the clean v6 checkpoint.

Questions, in order:
  (a) does the persistent index hit on the query span of the far-copy battery?
  (b) where does the output probability mass actually go on the phrase bytes?
  (c) is the retrieved snapshot (i) information-preserving at all (linear
      probe: tile-summary z -> phrase bytes), and (ii) present/decodable in
      the residual stream at the query positions (linear probe: h -> next
      phrase byte)?

This distinguishes 'storage destroys the content' from 'content arrives but
is never decoded' from 'content never arrives'.

Run: python readout_diag.py  (prints one JSON line per stage)
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v6 import Loom6, PersistentIndex  # noqa: E402
from runv4 import make_variant  # noqa: E402

dev = "cuda"
CKPT = "/data/ornith-byte/loom8_v6_clean.pt"


def load_model(ckpt):
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    kw = ck.get("arm_kw", dict(levels=4, gdn2=True, use_index=True,
                               exact_every=4, moe=True, zp=True))
    m = Loom6(d=128, layers=8, **kw).to(dev)
    m.load_state_dict(ck["model"], strict=False)
    if hasattr(m, "gates") and "gates" in ck:
        for n, v in ck["gates"].items():
            if n in m.gates.names:
                m.gates.open_(n, value=v)
    m.eval()
    return m, ck


class LogIndex:
    """Wraps a PersistentIndex, recording every retrieve/store the model makes.

    v6.forward calls retrieve(keys[:, t0:t1].reshape(-1)) once per tile
    (B=1) BEFORE that tile's stores run, so call i is tile i.
    """

    def __init__(self, inner):
        self.inner = inner
        self.retrievals = []   # (raw (n,d), seen (n,1)) per tile
        self.stores = []       # (keys (n,), snaps (n,d)) per tile

    def retrieve(self, keys):
        raw, seen = self.inner.retrieve(keys)
        self.retrievals.append((raw.detach().clone(), seen.detach().clone()))
        return raw, seen

    def store(self, keys, snaps):
        self.stores.append((keys.detach().clone(), snaps.detach().clone()))
        return self.inner.store(keys, snaps)


def forward_logged(model, ids, index_inner):
    log = LogIndex(index_inner)
    with torch.no_grad():
        lg, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=log)
    return lg, log


def tile_store_z(log, tile_i):
    """The snapshot stored by tile `tile_i` (all rows are the same z)."""
    ks, snaps = log.stores[tile_i]
    return snaps[0].float()


def recover_h(logits, W):
    """h_norm = LayerNorm(h); logits = h_norm @ W.T. Invert via pinv."""
    P = torch.linalg.pinv(W)  # (128, 260)
    h = logits.float() @ P.T
    err = (h @ W.T - logits.float()).abs().max().item()
    return h, err


def ridge_probe(X, y, n_classes=260, alpha=10.0):
    XtX = X.T @ X + alpha * torch.eye(X.shape[1], device=X.device)
    Y = F.one_hot(y, n_classes).float()
    return torch.linalg.solve(XtX, X.T @ Y)


def main():
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    model, ck = load_model(CKPT)
    W_emb = model.emb.weight.detach()
    g_idx = float(model.gates.value("index").item()) if hasattr(model, "gates") else 1.0
    print(json.dumps({"stage": "init", "tile": model.tile, "g_index": round(g_idx, 4)}),
          flush=True)

    ix = ck["index"]
    pidx = PersistentIndex(table_bits=18, d=128, device=dev)
    pidx.table = ix["table"].to(dev)
    pidx.seen = ix["seen"].to(dev)
    pidx.fp = ix["fp"].to(dev)
    pidx.age = ix["age"].to(dev)
    pidx.tick = int(ix.get("tick", 0))

    gp = torch.Generator().manual_seed(1234)
    phrase = torch.randint(1, 255, (64,), generator=gp)

    # ---------- (a)+(b): the aligned far-copy variant ----------
    s_aligned = make_variant(va, phrase, put=True)
    lg_a, log_a = forward_logged(model, s_aligned, pidx.clone())

    # query span 4096..4159 = tiles 64,65; retrieve call i == tile i
    hits_q = torch.zeros(64, dtype=torch.bool)
    for ti in (64, 65):
        raw, seen = log_a.retrievals[ti]
        t0 = ti * model.tile
        for p in range(raw.shape[0]):
            gpos = t0 + p
            if 4096 <= gpos < 4160:
                hits_q[gpos - 4096] = bool(seen[p, 0] > 0)
    print(json.dumps({"stage": "a_index_hits",
                      "query_span_hits": int(hits_q.sum()),
                      "first_hit_pos": int(4096 + hits_q.nonzero()[0, 0])
                      if hits_q.any() else -1}), flush=True)

    preds = lg_a[:, 4095:4159].reshape(64, 260).float()
    targets = phrase.to(dev)
    probs = F.softmax(preds, dim=-1)
    p_t = probs.gather(1, targets[:, None]).squeeze(1)
    argmx = probs.argmax(dim=-1)
    print(json.dumps({
        "stage": "b_logits", "mean_p_target": round(float(p_t.mean()), 6),
        "p_target_first8": [round(float(v), 5) for v in p_t[:8]],
        "argmax_first8": argmx[:8].tolist(),
        "targets_first8": targets[:8].tolist(),
        "top3_first_byte": probs[0].topk(3).indices.tolist(),
        "mean_p_target_pos8to64": round(float(p_t[8:].mean()), 6),
        "uniform_p": round(1 / 260, 6)}), flush=True)

    # ---------- (c-i): what the query actually retrieved ----------
    # value at query position 4103 (tile 64, offset 7) — the first position
    # whose trailing 8-gram equals a phrase 8-gram (the plant stored
    # keys at 71..127 -> tile-1 z = mean over the phrase's 64 bytes).
    raw64, seen64 = log_a.retrievals[64]
    z_plant = raw64[7].float()          # what the model received at 4103
    hit_4103 = bool(seen64[7, 0] > 0)
    # the same slot WITHOUT the plant: no_copy stream, tile-1 store
    s_nocopy = make_variant(va, phrase, put=False)
    lg_n, log_n = forward_logged(model, s_nocopy, pidx.clone())
    z_noplant = tile_store_z(log_n, 1)
    z_plant_stored = tile_store_z(log_a, 1)
    print(json.dumps({"stage": "c_snapshot",
                      "hit_at_4103": hit_4103,
                      "cos_z_plant_vs_noplant": round(float(F.cosine_similarity(
                          z_plant_stored[None], z_noplant[None])[0]), 4),
                      "norm_z_plant": round(float(z_plant_stored.norm()), 4),
                      "norm_z_noplant": round(float(z_noplant.norm()), 4)}),
          flush=True)

    # ---------- probe A: z -> phrase bytes (storage capacity) ----------
    zs, ys = [], []
    for i in range(40):
        ph = torch.randint(1, 255, (64,),
                           generator=torch.Generator().manual_seed(100 + i))
        buf, j, n = [], 0, 0
        while n < 512:
            buf.append(torch.as_tensor(va[j % len(va)][0]))
            n += buf[-1].shape[0]
            j += 1
        s = torch.cat(buf)[:512].clone()
        s[64:128] = ph
        s = s[None].to(dev)
        _, log_i = forward_logged(
            model, s, PersistentIndex(table_bits=18, d=128, device=dev))
        zs.append(tile_store_z(log_i, 1))   # phrase tile's stored summary
        ys.append(ph)
    Z = torch.stack(zs)
    Y = torch.stack(ys).to(dev)
    # per-byte-position ridge (a single 128->64*260 map cannot be rank-fit
    # from 28 samples; 64 independent probes answer the same question)
    preds_te = torch.zeros(12, 64, dtype=torch.long, device=dev)
    for j in range(64):
        Wj = ridge_probe(Z[:28], Y[:28, j])
        preds_te[:, j] = (Z[28:] @ Wj).argmax(-1)
    acc_a = float((preds_te == Y[28:]).float().mean())
    # extra: variance of z across different phrases (is z even phrase-dependent?)
    z_var = float(Z.std(dim=0).mean())
    print(json.dumps({"stage": "c_probeA_storage", "n_train": 28, "n_test": 12,
                      "top1_test": round(acc_a, 5),
                      "z_std_across_phrases": round(z_var, 5),
                      "chance": round(1 / 254, 5)}), flush=True)

    # ---------- probe B: h at query -> next phrase byte ----------
    Hs, Ys = [], []
    for i in range(16):
        ph = torch.randint(1, 255, (64,),
                           generator=torch.Generator().manual_seed(200 + i))
        s = make_variant(va, ph, put=True)
        with torch.no_grad():
            lg_i, _ = model(s, ids_cpu=s.cpu(), persistent_index=pidx.clone())
        # logits at position p predict ids[p+1]; the copy readout probe is
        # h(p) -> ids[p+1] (phrase byte NOT visible at p)
        h, err = recover_h(lg_i[:, 4095:4159], W_emb)
        Hs.append(h[0])
        Ys.append(ph.to(dev))
    H = torch.cat(Hs)
    Yc = torch.cat(Ys)
    Wb = ridge_probe(H[:768], Yc[:768])
    acc_b = float(((H[768:] @ Wb).argmax(-1) == Yc[768:]).float().mean())
    perm = torch.randperm(768, device=dev)
    Wsh = ridge_probe(H[:768], Yc[perm])
    acc_sh = float(((H[768:] @ Wsh).argmax(-1) == Yc[768:]).float().mean())
    print(json.dumps({"stage": "c_probeB_residual", "n_train": 768, "n_test": 256,
                      "pinv_recon_err": round(err, 5),
                      "top1_test": round(acc_b, 5),
                      "top1_shuffledtargets": round(acc_sh, 5)}), flush=True)

    # ---------- arrival: idx_add at query vs residual h ----------
    with torch.no_grad():
        gate = torch.sigmoid(model.idx_gate(z_plant[None]))
        add_q = g_idx * torch.tanh(model.idx_proj(z_plant[None])) * gate
    h_all, _ = recover_h(lg_a[:, :4300], W_emb)
    cos_add = float(F.cosine_similarity(add_q[0][None], h_all[0, 4103][None]))
    print(json.dumps({"stage": "c_arrival",
                      "cos_idxadd_vs_h_4103": round(cos_add, 4),
                      "norm_idxadd": round(float(add_q.norm()), 4),
                      "norm_h": round(float(h_all[0, 4103].norm()), 4)}),
          flush=True)

    print(json.dumps({"stage": "done"}), flush=True)


if __name__ == "__main__":
    main()
