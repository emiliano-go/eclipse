"""Clean-index A/B eval for the copy fix.

runcopyfix.py's battery reused the z-index AFTER its own 400 training steps
mutated it (v6.forward stores during training), so the no_copy base CE
shifted (14.60 vs runv6's 16.35). This script reloads the index state
exactly as saved in loom8_v6_clean.pt and re-measures everything against
the same baseline conditions as runv6's battery.

Run: python copyeval_battery.py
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
from copyfix import ByteIndex, CopyGate, stream_hits, mixed_log_probs, farcopy_stream  # noqa: E402
from runcopyfix import load_model  # noqa: E402

dev = "cuda"
CKPT = "/data/ornith-byte/loom8_v6_clean.pt"
GATE_CKPT = "/data/ornith-byte/loom8_copygate.pt"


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
        if gate_mode == "off":
            return float(F.cross_entropy(lg, tgt)), 0.0
        base_lp = F.log_softmax(lg, dim=-1)
        g = (torch.full_like(h, forced_g) if forced_g is not None
             else gate(base_lp, emb[nb.clamp(0, 259)], h))
        lp_t = mixed_log_probs(lg, nb, h, g, targets=tgt)
        ce = float(-lp_t.mean())
        gh = float(g[h.squeeze(-1) > 0].mean()) if (h > 0).any() else 0.0
        return ce, gh

    # val CE (8 docs, fresh ByteIndex per doc => within-doc copy only)
    for mode in ("off", "on"):
        ces = [span_ce(torch.as_tensor(va[i][0])[None], 1, 1024, mode)[0]
               for i in range(8)]
        print(json.dumps({"stage": "val", "gate": mode,
                          "val_ce_1k": round(float(np.mean(ces)), 4)}),
              flush=True)

    gp = torch.Generator().manual_seed(1234)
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
            ce, gh = span_ce(s, 4096, 4160, mode)
            print(json.dumps({"stage": "far_4k", "variant": name,
                              "gate": mode, "ce_span": round(ce, 4),
                              "g_at_hits": round(gh, 4)}), flush=True)
    ce_f, _ = span_ce(variant(True), 4096, 4160, "on", forced_g=0.9)
    print(json.dumps({"stage": "far_4k_forced", "g": 0.9,
                      "ce_span": round(ce_f, 4)}), flush=True)

    def close_stream(put):
        buf, i, n = [], 0, 0
        while n < 960:
            buf.append(torch.as_tensor(va[i % len(va)][0]))
            n += buf[-1].shape[0]
            i += 1
        s = torch.cat(buf)[:960].clone()
        s[512:576] = phrase
        if put:
            s[64:128] = phrase
        return s[None].to(dev)

    for name, put in [("aligned_close", True), ("no_copy_close", False)]:
        for mode in ("off", "on"):
            ce, gh = span_ce(close_stream(put), 512, 576, mode)
            print(json.dumps({"stage": "close_512", "variant": name,
                              "gate": mode, "ce_span": round(ce, 4),
                              "g_at_hits": round(gh, 4)}), flush=True)

    # MQAR-adjacent: 16-byte value repeated 16 bytes later (same tile)
    ph16 = torch.randint(1, 255, (16,), generator=gp)
    buf, i, n = [], 0, 0
    while n < 960:
        buf.append(torch.as_tensor(va[i % len(va)][0]))
        n += buf[-1].shape[0]
        i += 1
    s = torch.cat(buf)[:960].clone()
    s[64:80] = ph16
    s[80:96] = ph16
    s = s[None].to(dev)
    for mode in ("off", "on"):
        ce, gh = span_ce(s, 80, 96, mode)
        print(json.dumps({"stage": "mqar_adjacent", "gate": mode,
                          "ce_span": round(ce, 4), "g_at_hits": round(gh, 4)}),
              flush=True)
    print(json.dumps({"stage": "done"}), flush=True)


if __name__ == "__main__":
    main()
