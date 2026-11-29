"""The attribution grid: which organ actually earns the BPB gap?

Reviewer design (LOOM.md, the four-qualification critique): the headline
v6 number conflates previous training, organs, and extra optimization.
This runs the controlled ladder from the SAME start (loom5_graft.pt),
SAME data/batch/seed/steps for every arm — only the mechanism toggles:

  A plain    : continued training only (no pc, no index, no sleep)
  B pc       : A + predictive-coding loss (weight 0.1)
  C index    : A + persistent index (collision-proof v6 index)
  D nrem     : A + NREM consolidation every sleep_every (no guard, raw)
  D' nremgentle: A + NREM at the measured-neutral lr 1e-5
  E rem      : A + REM dream finetune every sleep_every (safe lr 3e-5)
  E' pcindex : A + pc + index, NO sleep (isolates organs from sleep)
  F full     : A + pc + index + REM + NREM (the v6 recipe)

All arms see IDENTICAL streams (same rng seed, same planted repeats) —
differences are mechanisms only. Eval per arm: val CE 1k, far-4K aligned
vs no_copy, 8-doc BPB. Same start checkpoint, same updates, honest
per-arm compute printed.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v6 import Loom6, PersistentIndex  # noqa: E402
from sleep import FullSleepCycle  # noqa: E402
from runv4 import plant_random_repeats  # noqa: E402
from bpb import compute_bpb  # noqa: E402

dev = "cuda"
ARMS = ["plain", "pc", "index", "nrem", "nremgentle", "rem", "pcindex", "full"]


def train_arm(arm, a, tr, va, rng_seed_state):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)

    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = Loom6(d=128, layers=8, **ck.get("arm_kw", dict(
        levels=4, gdn2=True, use_index=True, exact_every=4, moe=True, zp=True)))
    model = model.to(dev)
    graft_sd = ck["model"]
    model_sd = model.state_dict()
    loaded = {k: v for k, v in graft_sd.items() if k in model_sd}
    model.load_state_dict(loaded, strict=False)
    if "gates" in ck:
        for name, val in ck["gates"].items():
            if name in model.gates.names:
                model.gates.open_(name, value=val)

    use_pc = arm in ("pc", "pcindex", "full")
    use_idx = arm in ("index", "pcindex", "full")
    do_nrem = arm in ("nrem", "nremgentle", "full")
    do_rem = arm in ("rem", "full")
    lr_consolidate = 1e-5 if arm == "nremgentle" else a.lr_consolidate

    pidx = PersistentIndex(table_bits=18, d=128, device=dev) if use_idx else None
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)

    # identical streams for every arm: the SAME rng draws
    draws = [rng.integers(0, len(tr), a.batch) for _ in range(a.steps)]
    plant_r = np.random.default_rng(a.seed + 1)

    t0 = time.time()
    sleep_results = []
    for st in range(a.steps):
        ids = torch.stack([torch.as_tensor(tr[int(i)][0])[:1024] for i in draws[st]])
        ids = plant_random_repeats(ids, plant_r, 0.3).to(dev)
        ids_cpu = ids.cpu()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, bank_reads = model(ids, ids_cpu=ids_cpu, persistent_index=pidx)
            ce = F.cross_entropy(logits[:, :-1].reshape(-1, 260).float(),
                                 ids[:, 1:].reshape(-1))
            loss = ce
            if use_pc:
                pc = model.predictive_coding_loss(bank_reads)
                loss = ce + a.pc_weight * pc
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if st % 100 == 0:
            print(f"  [{arm}] step {st} ce {ce.item():.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        if st > 0 and st % a.sleep_every == 0 and bank_reads:
            sleeper = FullSleepCycle(model, lr_consolidate=lr_consolidate,
                                     lr_dream=a.rem_lr)
            if do_nrem:
                r = sleeper.stage1_consolidate(bank_reads, n_steps=a.n_consolidate_steps)
                sleep_results.append({"step": st, "kind": "nrem", "loss": r["loss"]})
            if do_rem:
                r = sleeper.stage2_dream(bank_reads, n_dreams=8, top_k=4)
                sleep_results.append({"step": st, "kind": "rem",
                                      "sel": r["selected"]})
    model.eval()
    with torch.no_grad():
        ces = []
        for i in range(8):
            ids = torch.as_tensor(va[i][0])[None].to(dev)
            lg, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx.clone() if pidx else None)
            preds = lg[:, -1024:-1].reshape(-1, 260).float()
            targets = ids[:, -1023:].reshape(-1)
            ces.append(float(F.cross_entropy(preds, targets)))
        val_ce = float(np.mean(ces))
        bpb, ce8, _ = compute_bpb(model, va, 8, 1024,
                                   persistent_index=pidx.clone() if pidx else None)
        # far-copy 4K
        gp = torch.Generator().manual_seed(1234)
        phrase = torch.randint(1, 255, (64,), generator=gp).to(dev)
        far = {}
        for name, put in [("aligned", True), ("no_copy", False)]:
            buf, i, n = [], 0, 0
            while n < 4300:
                buf.append(torch.as_tensor(va[i % len(va)][0]))
                n += buf[-1].shape[0]
                i += 1
            s = torch.cat(buf)[:4300].clone().to(dev)
            s[4096:4160] = phrase
            if put:
                s[64:128] = phrase
            lg, _ = model(s[None], ids_cpu=s[None].cpu(),
                          persistent_index=pidx.clone() if pidx else None)
            far[name] = float(F.cross_entropy(
                lg[:, 4095:4159].reshape(-1, 260).float(), s[4096:4160].reshape(-1)))
    rec = {"arm": arm, "val_ce_1k": round(val_ce, 4),
           "bpb_8doc": round(float(bpb), 4), "ce_8doc": round(float(ce8), 4),
           "far4k": {k: round(v, 4) for k, v in far.items()},
           "sleep_events": len(sleep_results),
           "sec": round(time.time() - t0, 1),
           "steps": a.steps}
    print(json.dumps(rec), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom5_graft.pt")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--pc_weight", type=float, default=0.1)
    ap.add_argument("--sleep_every", type=int, default=100)
    ap.add_argument("--n_consolidate_steps", type=int, default=4)
    ap.add_argument("--lr_consolidate", type=float, default=1e-3)
    ap.add_argument("--rem_lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", default="/data/ornith-byte/attribution_results.json")
    ap.add_argument("--skip_done", action="store_true",
                    help="resume: skip (arm, seed) pairs already in the JSONL log")
    a = ap.parse_args()

    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    print(json.dumps({"stage": "data", "train": len(tr), "val": len(va)}),
          flush=True)
    results = []
    jsonl = a.out + ".jsonl"
    done = {}
    if a.skip_done and os.path.exists(jsonl):
        for line in open(jsonl):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            done[(r["arm"], r.get("seed", a.seed))] = r
    for arm in a.arms.split(","):
        key = (arm, a.seed)
        if key in done:
            print(json.dumps({"stage": "skip_done", "arm": arm,
                              "seed": a.seed}), flush=True)
            results.append(done[key])
            continue
        rec = train_arm(arm, a, tr, va, None)
        results.append(rec)
        with open(jsonl, "a") as f:
            f.write(json.dumps({**rec, "seed": a.seed}) + chr(10))
            f.flush()
            os.fsync(f.fileno())
    summary = {"stage": "done", "steps": a.steps, "results": results}
    print(json.dumps(summary), flush=True)
    with open(a.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({"stage": "saved", "path": a.out}), flush=True)


if __name__ == "__main__":
    main()
