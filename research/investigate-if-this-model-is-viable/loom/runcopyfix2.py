"""A/B run for the STREAMING copy fix: retrain the CopyGate from the clean
v6 ckpt with the sub-chunk index timing (copyfix2.stream_hits).

Base model FROZEN; only the gate MLP (~12.5K params) trains, so val CE
cannot drift and the A/B isolates the output-mixing mechanism.

Curriculum (mirrors runcopyfix.py, with a NEAR arm added):
  35% of streams get a fresh random phrase planted twice, repeat
        distance d LOG-UNIFORM in [16, 950-src] — log-spaced so BOTH
        near (16-64: within one 64B tile, the MQAR-adjacent regime the
        old tile-timing wrapper could never hit) and far get trained.
        Phrase length 16 when d < 64 (no overlap with the value), else 64.
        In-stream distances are capped by the 1024-token training window;
        the 15% cross-stream arm covers everything beyond it.
  15% get ONLY the query occurrence of the PREVIOUS step's phrase
        (cross-stream far: the stores live in the persistent ByteIndex);
  50% natural text (within-tile natural 8-gram repeats now ALSO hit —
        the gate must learn they are usually right too).

Run: python runcopyfix2.py --steps 400
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v6 import Loom6, PersistentIndex  # noqa: E402
from copyfix2 import ByteIndex, CopyGate, stream_hits, mixed_log_probs, farcopy_stream, mqar_stream  # noqa: E402

dev = "cuda"
CKPT = "/data/ornith-byte/loom8_v6_clean.pt"


def load_model(ckpt, dev=dev):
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
    for p in m.parameters():
        p.requires_grad_(False)
    return m, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    model, ck = load_model(CKPT)
    emb = model.emb.weight.detach()

    ix = ck["index"]
    zidx = PersistentIndex(table_bits=18, d=128, device=dev)
    zidx.table = ix["table"].to(dev)
    zidx.seen = ix["seen"].to(dev)
    zidx.fp = ix["fp"].to(dev)
    zidx.age = ix["age"].to(dev)
    zidx.tick = int(ix.get("tick", 0))

    bidx = ByteIndex(table_bits=18, device=dev)
    gate = CopyGate(d_emb=128).to(dev)
    opt = torch.optim.AdamW(gate.parameters(), lr=a.lr, weight_decay=0.01)
    print(json.dumps({"stage": "init", "gate_params":
                      sum(p.numel() for p in gate.parameters())}), flush=True)

    last_phrase = None
    t0 = time.time()
    for st in range(a.steps):
        docs = rng.integers(0, len(tr), a.batch)
        ids = torch.stack([torch.as_tensor(tr[int(i)][0])[:1024] for i in docs])
        r = rng.random()
        if r < 0.35:
            # near+far in-stream repeat: d log-uniform [16, 950-src]
            src = int(rng.integers(8, 64))
            d = int(np.exp(rng.uniform(np.log(16.0), np.log(950.0 - src))))
            plen = 16 if d < 64 else 64
            ph = torch.randint(1, 255, (plen,))
            ids[0][src:src + plen] = ph
            ids[0][src + d:src + d + plen] = ph
            last_phrase = ph
        elif r < 0.5 and last_phrase is not None:
            dst = int(rng.integers(8, 1024 - len(last_phrase)))
            ids[0][dst:dst + len(last_phrase)] = last_phrase  # cross-stream query
        ids = ids.to(dev)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=zidx)
        hits, nbs = stream_hits(model, ids, bidx)
        lg = logits[:, :-1]
        tgt = ids[:, 1:].reshape(-1)
        h = hits[:, :-1].reshape(-1, 1)
        nb = nbs[:, :-1].reshape(-1)
        base_lp = F.log_softmax(lg.reshape(-1, 260).float(), dim=-1)
        nb_e = emb[nb.clamp(0, 259)]
        g = gate(base_lp, nb_e, h)
        lp_mix = mixed_log_probs(lg.reshape(-1, 260), nb, h, g, targets=tgt)
        loss = -lp_mix.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
        opt.step()
        if st % 25 == 0:
            gh = float(g[h.squeeze(-1) > 0].mean()) if (h > 0).any() else 0.0
            print(json.dumps({"stage": "train", "step": st,
                              "loss": round(float(loss), 4),
                              "hit_frac": round(float(h.mean()), 4),
                              "g_at_hits": round(gh, 4),
                              "t": round(time.time() - t0)}), flush=True)

    # ---------------- EVAL (full battery lives in copyeval2_battery.py;
    # this inline pass just sanity-checks the fresh gate) ----------------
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
        if gate_mode == "off" or forced_g == 0.0:
            return float(F.cross_entropy(lg, tgt)), 0.0
        base_lp = F.log_softmax(lg, dim=-1)
        g = (torch.full_like(h, forced_g) if forced_g is not None
             else gate(base_lp, emb[nb.clamp(0, 259)], h))
        lp_t = mixed_log_probs(lg, nb, h, g, targets=tgt)
        ce = float(-lp_t.mean())
        gh = float(g[h.squeeze(-1) > 0].mean()) if (h > 0).any() else 0.0
        return ce, gh

    print(json.dumps({"stage": "train_done",
                      "ms_per_step": round((time.time() - t0) * 1000 / a.steps, 1)}),
          flush=True)

    # val CE: gate on vs off (fresh ByteIndex per doc => within-doc copy only)
    for mode in ("off", "on"):
        ces = []
        for i in range(8):
            ids = torch.as_tensor(va[i][0])[None].to(dev)
            ce, _ = span_ce(ids, 1, 1024, gate_mode=mode)
            ces.append(ce)
        print(json.dumps({"stage": "val", "gate": mode,
                          "val_ce_1k": round(float(np.mean(ces)), 4)}), flush=True)

    # far battery at 4K (sanity: streaming must not disturb far copy)
    gp = torch.Generator().manual_seed(1234)
    phrase = torch.randint(1, 255, (64,), generator=gp)
    for name, put in [("aligned", True), ("no_copy", False)]:
        ce_on, g_hit = span_ce(farcopy_stream(model, va, phrase, put), 4096, 4160, "on")
        print(json.dumps({"stage": "far_4k", "variant": name,
                          "ce_span_gate_on": round(ce_on, 4),
                          "g_at_hits": round(g_hit, 4)}), flush=True)

    # MQAR-adjacent inline: 16-byte value repeated d=16 later (same tile)
    ph16 = torch.randint(1, 255, (16,), generator=gp)
    s_adj = mqar_stream(va, ph16, 16).to(dev)
    ce_adj, g_adj = span_ce(s_adj, 80, 96, "on")
    ce_adj_off, _ = span_ce(s_adj, 80, 96, "off")
    print(json.dumps({"stage": "mqar_adjacent", "ce_gate_on": round(ce_adj, 4),
                      "ce_gate_off": round(ce_adj_off, 4),
                      "g_at_hits": round(g_adj, 4)}), flush=True)

    torch.save({"gate": gate.state_dict(), "steps": a.steps, "lr": a.lr},
               "/data/ornith-byte/loom8_copygate2.pt")
    print(json.dumps({"stage": "done"}), flush=True)


if __name__ == "__main__":
    main()
