"""Five-arm complementarity run — the project's decisive experiment (review 6).

Arms (all trained with the SAME randomized-offset curriculum and budget):
  base      window only
  bank      + summary bank (exact layers, no index)
  idxr      + RollingIndex (shift-invariant, no bank)
  bank_idxr + both
  full      both + levels/gates + MoE + zp

The curriculum plants verbatim repeats at RANDOM byte offsets (0-63), random
distances, 1-2 occurrences — so no alignment convention can be memorized
(review 6's requirement). Evaluation: aligned / 1-byte-shifted / 3-occurrence /
no-copy far variants + val CE, per arm; the wrapper then computes the
interaction effect  I = L_BI - L_B - L_I + L_0  per variant.

Usage: python loom/runv4.py --arm base   (one arm per invocation)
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
from v4 import Loom4  # noqa: E402
from runv2 import forward_ce  # noqa: E402

ARMS = {
    "base":      dict(levels=0, gdn2=False, use_index=False, exact_every=0, moe=False, zp=False),
    "bank":      dict(levels=0, gdn2=False, use_index=False, exact_every=4, moe=False, zp=False),
    "idxr":      dict(levels=0, gdn2=False, use_index=True,  exact_every=0, moe=False, zp=False),
    "bank_idxr": dict(levels=0, gdn2=False, use_index=True,  exact_every=4, moe=False, zp=False),
    "full":      dict(levels=4, gdn2=True,  use_index=True,  exact_every=4, moe=True,  zp=True),
}


def plant_random_repeats(ids, rng, frac, tile=64):
    """Random-offset (0-63) verbatim repeats — no alignment convention."""
    B, T = ids.shape
    for b in range(B):
        if rng.random() > frac:
            continue
        src = int(rng.integers(0, T // 2))
        n_occ = int(rng.integers(1, 3))
        for _ in range(n_occ):
            dst = int(rng.integers(src + 384, T - 64))
            ids[b, dst:dst + 64] = ids[b, src:src + 64]
    return ids


def make_variant(va, phrase, put, shift=0, n_occ=1, at=4096, length=4300):
    buf, i, n = [], 0, 0
    while n < length:
        buf.append(torch.as_tensor(va[i % len(va)][0]))
        n += buf[-1].shape[0]
        i += 1
    s = torch.cat(buf)[:length].clone()
    s[at:at + 64] = phrase
    if put:
        for occ in range(n_occ):
            off = 64 + occ * 128 + shift
            s[off:off + 64] = phrase
    return s[None].to(dev)


dev = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS.keys())
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--stream", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)

    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)

    model = Loom4(d=128, layers=8, **ARMS[a.arm]).to(dev)
    print(json.dumps({"arm": a.arm, "stage": "init",
                      "params": sum(p.numel() for p in model.parameters())}), flush=True)

    slow_params = list(model.slow.parameters()) if model.slow is not None else []
    slow_ids = list(map(id, slow_params))
    fast_params = [p for p in model.parameters() if id(p) not in slow_ids]
    opt = torch.optim.AdamW(
        [{"params": fast_params, "lr": a.lr},
         {"params": slow_params, "lr": a.lr * 0.3}],
        weight_decay=0.01)

    t0 = time.time()
    for st in range(a.steps):
        docs = rng.integers(0, len(tr), a.batch)
        ids = torch.stack([torch.as_tensor(tr[int(i)][0])[:a.stream] for i in docs])
        ids = plant_random_repeats(ids, rng, 0.3).to(dev)
        ids_cpu = ids.cpu()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(ids, ids_cpu=ids_cpu)
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(), ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if st % 200 == 0:
            print(f"  [{a.arm}] step {st} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
    print(json.dumps({"arm": a.arm, "stage": "train_done",
                      "ms_per_step": round((time.time() - t0) * 1000 / a.steps, 1)}), flush=True)

    model.eval()
    with torch.no_grad():
        ces = []
        for i in range(8):
            ids = torch.as_tensor(va[i][0])[None].to(dev)
            ce, _ = forward_ce(model, ids, tail=1024)
            ces.append(ce)
        print(json.dumps({"arm": a.arm, "stage": "val", "val_ce_1k": round(float(np.mean(ces)), 4)}),
              flush=True)

        gp = torch.Generator().manual_seed(1234)
        phrase = torch.randint(1, 255, (64,), generator=gp)
        for name, kwv in [("aligned", dict(put=True)),
                          ("shifted_1b", dict(put=True, shift=1)),
                          ("multi_3", dict(put=True, n_occ=3)),
                          ("no_copy", dict(put=False))]:
            s_var = make_variant(va, phrase, **kwv)
            # INDIRECT (tail): downstream influence on positions after the phrase
            ce_tail, _ = forward_ce(model, s_var, tail=64)
            # DIRECT (span): CE on the phrase span itself [4096, 4160)
            with torch.no_grad():
                lg = model(s_var, ids_cpu=s_var.cpu())
                preds = lg[:, 4095:4159].reshape(-1, 260).float()
                targets = s_var[:, 4096:4160].reshape(-1)
                ce_span = float(F.cross_entropy(preds, targets))
            print(json.dumps({"arm": a.arm, "stage": "far", "variant": name,
                              "ce_tail": round(ce_tail, 4),
                              "ce_span": round(ce_span, 4)}), flush=True)
    torch.save({"model": model.state_dict(), "arm": a.arm, "kw": ARMS[a.arm]},
               f"/data/ornith-byte/loom4_{a.arm}.pt")
    print(json.dumps({"arm": a.arm, "stage": "done"}), flush=True)


if __name__ == "__main__":
    main()
