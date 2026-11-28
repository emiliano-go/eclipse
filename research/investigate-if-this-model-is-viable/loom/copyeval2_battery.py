"""Clean-index battery for the STREAMING copy fix (copyfix2).

Mirrors copyeval_battery.py (index state EXACTLY as saved in
loom8_v6_clean.pt) and adds the two batteries the streaming timing was
built for:

  (a) MQAR-adjacent: 16-byte value at [64,80), repeat at d in
      {16, 24, 33} (all within tile [64,128)). Reports the adjacent CE
      gate-on vs the fresh-phrase FLOOR (same stream, but the repeat
      site holds a FRESH random 16-byte phrase). True lift =
      floor - adjacent; success = lift >= 8 nats.
  (b) far-copy 4K battery (aligned / shifted_1b / multi_3 / no_copy) —
      streaming must not disturb far copy (aligned ~3.3).
  (c) val CE gate on/off — must stay <= 0.4712 + 0.02.
  (d) causality gold test with the STREAMING index attached: two
      streams identical on [0,p], divergent after; the full mixed
      log-prob vectors on [0..p] must be bit-identical (fresh
      per-stream ByteIndex, pre-populated identical, prefix-keyed
      pre-population; shared index reported informationally).

Run: python copyeval2_battery.py
"""
import copy
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v6 import Loom6, PersistentIndex  # noqa: E402
from copyfix2 import (ByteIndex, CopyGate, stream_hits, mixed_log_probs,  # noqa: E402
                      mixed_lp_full, farcopy_stream, mqar_stream)
from runcopyfix2 import load_model  # noqa: E402

dev = "cuda"
CKPT = "/data/ornith-byte/loom8_v6_clean.pt"
GATE_CKPT = "/data/ornith-byte/loom8_copygate2.pt"


def main():
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    model, ck = load_model(CKPT)
    emb = model.emb.weight.detach()

    # index state EXACTLY as saved in the checkpoint (runv6's battery baseline)
    ix = ck["index"]
    zidx = PersistentIndex(table_bits=18, d=128, device=dev)
    zidx.table = ix["table"].to(dev)
    zidx.seen = ix["seen"].to(dev)
    zidx.fp = ix["fp"].to(dev)
    zidx.age = ix["age"].to(dev)
    zidx.tick = int(ix.get("tick", 0))

    gate = CopyGate(d_emb=128).to(dev)
    gate.load_state_dict(torch.load(GATE_CKPT, map_location=dev,
                                    weights_only=False)["gate"])
    gate.eval()

    def span_ce(ids, lo, hi, gate_mode="on", forced_g=None):
        """CE over targets ids[lo:hi]; returns (ce, g_at_hits, hit_frac)."""
        ids = ids.to(dev)
        with torch.no_grad():
            zi = zidx.clone()
            bi = ByteIndex(table_bits=18, device=dev)
            logits, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=zi)
            hits, nbs = stream_hits(model, ids, bi)
        lg = logits[:, lo - 1:hi - 1].reshape(-1, 260).float()
        tgt = ids[:, lo:hi].reshape(-1)
        h = hits[:, lo - 1:hi - 1].reshape(-1, 1)
        nb = nbs[:, lo - 1:hi - 1].reshape(-1)
        hf = float(h.mean())
        if gate_mode == "off":
            return float(F.cross_entropy(lg, tgt)), 0.0, hf
        base_lp = F.log_softmax(lg, dim=-1)
        g = (torch.full_like(h, forced_g) if forced_g is not None
             else gate(base_lp, emb[nb.clamp(0, 259)], h))
        lp_t = mixed_log_probs(lg, nb, h, g, targets=tgt)
        ce = float(-lp_t.mean())
        gh = float(g[h.squeeze(-1) > 0].mean()) if (h > 0).any() else 0.0
        return ce, gh, hf

    # ---------------- (a) MQAR-adjacent vs fresh-phrase floor ----------------
    gp = torch.Generator().manual_seed(1234)
    ph16 = torch.randint(1, 255, (16,), generator=gp)
    for d in (16, 24, 33):
        lo, hi = 64 + d, 64 + d + 16
        s_adj = mqar_stream(va, ph16, d).to(dev)
        ph_fresh = torch.randint(1, 255, (16,), generator=gp)
        s_flr = mqar_stream(va, ph16, d, fresh_phrase=ph_fresh).to(dev)
        ce_on, g_on, hf = span_ce(s_adj, lo, hi, "on")
        ce_off, _, _ = span_ce(s_adj, lo, hi, "off")
        ce_fl, g_fl, hf_fl = span_ce(s_flr, lo, hi, "on")
        print(json.dumps({"stage": "mqar_adjacent", "d": d,
                          "adjacent_gate_on": round(ce_on, 4),
                          "adjacent_gate_off": round(ce_off, 4),
                          "floor_gate_on": round(ce_fl, 4),
                          "true_lift": round(ce_fl - ce_on, 4),
                          "hit_frac_adjacent": round(hf, 4),
                          "hit_frac_floor": round(hf_fl, 4),
                          "g_at_hits_adjacent": round(g_on, 4)}), flush=True)

    # ---------------- (b) far battery at 4K ----------------
    phrase = torch.randint(1, 255, (64,), generator=gp)

    def variant(put, shift=0, n_occ=1):
        s = farcopy_stream(model, va, phrase, put)
        if put:
            for occ in range(n_occ):
                off = 64 + occ * 128 + shift
                s[0, off:off + 64] = phrase.to(s.device)
        return s

    for name, s in [("aligned", variant(True)),
                    ("shifted_1b", variant(True, shift=1)),
                    ("multi_3", variant(True, n_occ=3)),
                    ("no_copy", variant(False))]:
        for mode in ("off", "on"):
            ce, gh, _ = span_ce(s, 4096, 4160, mode)
            print(json.dumps({"stage": "far_4k", "variant": name,
                              "gate": mode, "ce_span": round(ce, 4),
                              "g_at_hits": round(gh, 4)}), flush=True)
    ce_f, _, _ = span_ce(variant(True), 4096, 4160, "on", forced_g=0.9)
    print(json.dumps({"stage": "far_4k_forced", "g": 0.9,
                      "ce_span": round(ce_f, 4)}), flush=True)

    # ---------------- (c) val CE ----------------
    for mode in ("off", "on"):
        ces = [span_ce(torch.as_tensor(va[i][0])[None], 1, 1024, mode)[0]
               for i in range(8)]
        print(json.dumps({"stage": "val", "gate": mode,
                          "val_ce_1k": round(float(np.mean(ces)), 4)}),
              flush=True)

    # ---------------- (d) causality gold test, streaming index attached ----
    causal_ok = causal_gold()
    print(json.dumps({"stage": "done"}), flush=True)
    return causal_ok


def causal_gold():
    """leakcheck_causal.py-style gold test on CPU with the streaming
    ByteIndex attached AND the gate's output mixing applied: two streams
    identical on [0,P], divergent after; the full mixed log-prob rows on
    [0..P] must be bit-identical."""
    P, T = 200, 256
    mcpu, _ = load_model(CKPT, dev="cpu")
    gcpu = CopyGate(d_emb=128).to("cpu")
    gcpu.load_state_dict(torch.load(GATE_CKPT, map_location="cpu",
                                    weights_only=False)["gate"])
    gcpu.eval()
    embc = mcpu.emb.weight.detach()

    torch.manual_seed(0)
    a = torch.randint(0, 256, (1, T))
    b = a.clone()
    b[0, P + 1:] = torch.randint(0, 256, (T - P - 1,))

    def mixed_prefix(ids, bidx):
        with torch.no_grad():
            zi = PersistentIndex(table_bits=10, d=mcpu.d, device="cpu")
            logits, _ = mcpu(ids, ids_cpu=ids, persistent_index=zi)
            hits, nbs = stream_hits(mcpu, ids, bidx)
        lg = logits.reshape(-1, 260)
        h = hits.reshape(-1, 1)
        nb = nbs.reshape(-1)
        with torch.no_grad():
            base_lp = F.log_softmax(lg, dim=-1)
            g = gcpu(base_lp, embc[nb.clamp(0, 259)], h)
            lp = mixed_lp_full(lg, nb, h, g)
        return lp.view(1, T, 260)[:, :P + 1]

    def prepop(src):
        """Store the 8-gram keys of `src` (positions >= 7 only, so no -1
        sentinel ever enters the table) with random byte values."""
        bi = ByteIndex(table_bits=10, device="cpu")
        k = mcpu.pack_keys(src)[:, 7:]
        bi.store(k.reshape(-1), torch.randint(0, 256, (k.numel(),)))
        return bi

    ok = True

    def cmp(tag, la, lb):
        nonlocal ok
        same = torch.equal(la, lb)
        md = (la - lb).abs().max().item()
        print(f"  {tag:34s} prefix bit-identical: {same}  max|diff|={md:.3e}")
        ok &= same

    # 1. fresh streaming ByteIndex per stream (per-stream copy)
    cmp("fresh bidx per stream",
        mixed_prefix(a, ByteIndex(table_bits=10, device="cpu")),
        mixed_prefix(b, ByteIndex(table_bits=10, device="cpu")))

    # 2. streaming index PRE-POPULATED, identical state for both streams.
    #    (deepcopy BEFORE either pass: each pass's own stores mutate its
    #    index, so copying after stream A's run would hand stream B an
    #    index already polluted by A's divergent-region stores.)
    seed = torch.randint(0, 256, (1, 64))
    ia = prepop(seed)
    ib = copy.deepcopy(ia)
    cmp("pre-populated identical", mixed_prefix(a, ia), mixed_prefix(b, ib))

    # 3. adversarial: pre-populated with entries keyed by the SHARED
    #    PREFIX's own 8-grams (positions >= 7 of a[:, :P+1])
    ipf = prepop(a[:, :P + 1])
    ipb = copy.deepcopy(ipf)
    cmp("prefix-keyed pre-population", mixed_prefix(a, ipf), mixed_prefix(b, ipb))

    # 4. shared streaming index across both passes (cross-stream by
    #    design) — reported, not required
    sh = prepop(seed)
    la, lb = mixed_prefix(a, sh), mixed_prefix(b, sh)
    print(f"  {'shared bidx (expected cross-stream diff)':34s} "
          f"prefix bit-identical: {torch.equal(la, lb)}")

    print("CAUSAL AUDIT:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
