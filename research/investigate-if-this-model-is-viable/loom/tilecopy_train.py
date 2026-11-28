"""In-window copy curriculum A/B from loom8_v6_clean.pt (base TRAINABLE).

Hypothesis under test: the adjacent-copy failure is an UNTRAINED induction
pathway (attention probe: mass on the source block is 0.90 but equals the
no-repeat control 0.897 — attention is positional, content-blind). If so,
planting near-distance repeats (16-64 bytes, inside one 128-byte window) in
~35% of training streams for a SHORT fine-tune should teach it.

Arm: --mode near  (the A/B; 35% adjacent repeats)
     --mode none  (control: same steps/lr, natural data only)

Curriculum (mirror runv4.plant_random_repeats, near-distance variant):
  35% of streams: a fresh random 16-byte phrase planted at src in
  [8, 900) and again at src+d, d ~ uniform{16..64}; plus a second pair in
  50% of those streams. Random byte offsets, no alignment convention.

Guard: val CE (8 docs, fresh empty index per doc) must not rise > 0.02
above the clean-ckpt baseline 0.5123.

Eval battery (identical before and after, seed-fixed):
  val_ce          8 val docs
  mqar_adjacent   16-byte phrase repeated at distance 16/24/33, CE over
                  the second occurrence (the failing 18.26 cell)
  far_4k          aligned + no_copy spans (regression check)
Attention probe rerun happens via tilecopy_diag.py --ckpt on the output.

Run: python tilecopy_train.py --mode near --steps 500
     python tilecopy_train.py --mode none --steps 500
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
from tilecopy_diag import load_trainable  # noqa: E402

dev = "cuda"
CKPT = "/data/ornith-byte/loom8_v6_clean.pt"


def plant_near_repeats(ids, rng, frac=0.35, lo=16, hi=64, L=16):
    """Near-distance verbatim repeats inside the 128-byte window.
    Returns (ids, mask): mask marks the SECOND occurrence's target bytes."""
    B, T = ids.shape
    mask = torch.zeros(B, T, dtype=torch.float32)
    for b in range(B):
        if rng.random() > frac:
            continue
        n_pairs = 1 + int(rng.random() < 0.5)
        for _ in range(n_pairs):
            ph = torch.randint(1, 255, (L,))
            src = int(rng.integers(8, T - hi - L - 1))
            d = int(rng.integers(lo, hi + 1))
            ids[b, src:src + L] = ph
            ids[b, src + d:src + d + L] = ph
            mask[b, src + d + 1:src + d + L + 1] = 1.0   # targets ids[t] t in span
    return ids, mask


def eval_battery(model, va, tag, seed=1234):
    """val CE, MQAR-adjacent (d=16/24/33), far-copy 4K. Empty persistent index
    per doc/stream: we measure the base model, not train-memory."""
    out = {"tag": tag}
    with torch.no_grad():
        ces = []
        for i in range(8):
            ids = torch.as_tensor(va[i][0])[None].to(dev)
            zi = PersistentIndex(table_bits=18, d=128, device=dev)
            lg, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=zi)
            ces.append(float(F.cross_entropy(
                lg[:, :-1].reshape(-1, 260).float(), ids[:, 1:].reshape(-1))))
        out["val_ce_1k"] = round(float(np.mean(ces)), 4)

        gp = torch.Generator().manual_seed(seed)
        # MQAR-adjacent: CE over the SECOND occurrence of a 16-byte phrase
        adj = {}
        for d in (16, 24, 33):
            ph = torch.randint(1, 255, (16,), generator=gp)
            buf, i, n = [], 0, 0
            while n < 960:
                buf.append(torch.as_tensor(va[i % len(va)][0]))
                n += buf[-1].shape[0]
                i += 1
            s = torch.cat(buf)[:960].clone()
            s[64:80] = ph
            s[64 + d:80 + d] = ph
            s = s[None].to(dev)
            zi = PersistentIndex(table_bits=18, d=128, device=dev)
            lg, _ = model(s, ids_cpu=s.cpu(), persistent_index=zi)
            lo, hi = 64 + d, 80 + d
            adj[d] = round(float(F.cross_entropy(
                lg[:, lo - 1:hi - 1].reshape(-1, 260).float(),
                s[:, lo:hi].reshape(-1))), 4)
        out["mqar_adjacent"] = adj

        # far-copy 4K regression (aligned + no_copy), 64-byte phrase
        ph = torch.randint(1, 255, (64,), generator=gp)
        for name, put in (("aligned", True), ("no_copy", False)):
            buf, i, n = [], 0, 0
            while n < 4300:
                buf.append(torch.as_tensor(va[i % len(va)][0]))
                n += buf[-1].shape[0]
                i += 1
            s = torch.cat(buf)[:4300].clone()
            s[4096:4160] = ph
            if put:
                s[64:128] = ph
            s = s[None].to(dev)
            zi = PersistentIndex(table_bits=18, d=128, device=dev)
            lg, _ = model(s, ids_cpu=s.cpu(), persistent_index=zi)
            out[f"far_4k_{name}"] = round(float(F.cross_entropy(
                lg[:, 4095:4159].reshape(-1, 260).float(),
                s[:, 4096:4160].reshape(-1))), 4)
    print(json.dumps(out), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("near", "none"), default="near")
    ap.add_argument("--frac", type=float, default=0.35)
    ap.add_argument("--copy_weight", type=float, default=1.0,
                    help="loss weight on the second-occurrence targets")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--pc_weight", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    model, ck = load_trainable(CKPT)
    base_val = 0.5123

    print(json.dumps({"stage": "baseline_eval", "mode": a.mode}), flush=True)
    eval_battery(model, va, f"before_{a.mode}")

    pidx = PersistentIndex(table_bits=18, d=128, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    t0 = time.time()
    for st in range(a.steps):
        docs = rng.integers(0, len(tr), a.batch)
        ids = torch.stack([torch.as_tensor(tr[int(i)][0])[:1024] for i in docs])
        rmask = None
        if a.mode == "near":
            ids, rmask = plant_near_repeats(ids, rng, frac=a.frac)
        ids = ids.to(dev)
        ids_cpu = ids.cpu()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, bank_reads = model(ids, ids_cpu=ids_cpu, persistent_index=pidx)
            if rmask is not None and a.copy_weight != 1.0:
                w = torch.ones_like(ids, dtype=torch.float32)
                w[rmask > 0] = a.copy_weight
                w = w[:, 1:].reshape(-1).to(dev)
                ce = (F.cross_entropy(logits[:, :-1].reshape(-1, 260).float(),
                                       ids[:, 1:].reshape(-1), reduction="none")
                      * w).sum() / w.sum()
            else:
                ce = F.cross_entropy(logits[:, :-1].reshape(-1, 260).float(),
                                     ids[:, 1:].reshape(-1))
            pc = model.predictive_coding_loss(bank_reads)
            loss = ce + a.pc_weight * pc
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if st % 50 == 0:
            print(json.dumps({"stage": "train", "step": st,
                              "ce": round(float(ce), 4),
                              "t": round(time.time() - t0)}), flush=True)
    print(json.dumps({"stage": "train_done",
                      "ms_per_step": round((time.time() - t0) * 1000 / a.steps, 1)}),
          flush=True)

    model.eval()
    after = eval_battery(model, va, f"after_{a.mode}")

    if after["val_ce_1k"] > base_val + 0.02:
        print(json.dumps({"stage": "GUARD_ABORT",
                          "val_ce": after["val_ce_1k"],
                          "limit": base_val + 0.02,
                          "note": "checkpoint NOT saved"}), flush=True)
        return

    if a.out:
        torch.save({"model": model.state_dict(), "arm": f"tilecopy_{a.mode}",
                    "arm_kw": ck.get("arm_kw"), "gates": ck.get("gates", {}),
                    "steps": a.steps, "lr": a.lr,
                    "index": {"table": pidx.table, "seen": pidx.seen,
                              "fp": pidx.fp, "age": pidx.age, "tick": pidx.tick}},
                   a.out)
        print(json.dumps({"stage": "saved", "path": a.out}), flush=True)
    print(json.dumps({"stage": "done"}), flush=True)


if __name__ == "__main__":
    main()
