"""Does ITERATING train -> rehearse -> train beat uninterrupted training?

Three arms, one identical seeded data stream, held-out 32-doc CE after every
block (plus a block-0 baseline, so forgetting is visible).

  control     4 x 1200 wake steps, no consolidation
  interleaved 4 x 1200 wake steps, consolidation between blocks (3 rounds)
  once        4 x 1200 wake steps, then the SAME total consolidation budget
              (3 rounds worth) applied in one shot at the end

The third arm exists because the two-arm version cannot answer the question it
is named for: control-vs-interleaved only shows that consolidation helps at all.
interleaved-vs-once is the contrast that isolates iteration, and both spend
exactly 3 x rsteps x 12 tile-steps through the memory organ.

Consolidation is next-byte CE on the tiles the model currently predicts worst
out of its OWN training data, with only slow.* trainable.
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
from consolidate2 import consolidate, gate_stat  # noqa: E402
from v7 import Loom7  # noqa: E402

dev = "cuda"


def load_any(path):
    """Loom7 loader tolerant of a Loom5 checkpoint (no copy_gate / pc_head)."""
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = Loom7(d=128, layers=8, **ck["arm_kw"]).to(dev)
    missing, unexpected = m.load_state_dict(ck["model"], strict=False)
    bad = [k for k in missing if "copy_gate" not in k and "pc_head" not in k]
    if bad:
        raise RuntimeError("unexpected missing keys: " + str(bad[:5]))
    for n, v in ck.get("gates", {}).items():
        if n in m.gates.names:
            m.gates.open_(n, value=v)
    return m


def stream(tr, batch, seed):
    """Identical batch sequence for every arm: same seed, same order."""
    rng = np.random.default_rng(seed)
    while True:
        idx = rng.integers(0, len(tr), batch)
        yield torch.stack([torch.as_tensor(tr[int(i)][0])[:1024]
                           for i in idx]).to(dev)


@torch.no_grad()
def ce_docs(model, docs):
    out = []
    for ids in docs:
        lg, _ = model(ids, ids_cpu=ids.cpu())
        out.append(float(F.cross_entropy(lg[0, :-1].reshape(-1, 260).float(),
                                         ids[0, 1:].reshape(-1))))
    return np.asarray(out)


def surprise_tiles(model, tr, n_pool, seq_len, keep, seed):
    """Highest-CE tiles from train-full. Fresh pool each round (seeded)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tr), n_pool)
    scored = []
    with torch.no_grad():
        for i in idx:
            ids = torch.as_tensor(tr[int(i)][0])[:seq_len][None].to(dev)
            lg, _ = model(ids, ids_cpu=ids.cpu())
            ce = float(F.cross_entropy(lg[0, :-1].reshape(-1, 260).float(),
                                       ids[0, 1:].reshape(-1)))
            scored.append((ce, ids))
    scored.sort(key=lambda kv: -kv[0])
    return [x for _, x in scored[:keep]]


def rehearsal_round(model, tr, rsteps, rlr, seed):
    tiles = surprise_tiles(model, tr, 24, 512, 12, seed)
    model.train()
    res = consolidate(model, tiles, rsteps, rlr, 2.0, "ce")
    model.eval()
    if int(res.get("steps", 0)) == 0:
        raise RuntimeError("consolidation did nothing: slow path missing")
    return res


def wake(model, gen, steps, opt, tag):
    model.train()
    ces = []
    for s in range(steps):
        ids = next(gen)
        lg, _ = model(ids, ids_cpu=ids.cpu())
        loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(),
                               ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ces.append(float(loss.detach()))
        if s and s % 400 == 0:
            print(json.dumps({"stage": "wake", "arm": tag, "step": s,
                              "ce": round(sum(ces[-400:]) / 400, 4)}), flush=True)
    return float(np.mean(ces))


def run_arm(mode, ckpt, tr, val_docs, blocks, steps, lr, rsteps, rlr, seed):
    torch.manual_seed(seed)
    model = load_any(ckpt)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    gen = stream(tr, 8, seed)
    t0 = time.time()
    model.eval()
    traj = [ce_docs(model, val_docs)]
    print(json.dumps({"stage": "block", "arm": mode, "block": 0,
                      "ce": round(float(traj[0].mean()), 5), "sec": 0}), flush=True)

    for b in range(blocks):
        wake(model, gen, steps, opt, mode)
        model.eval()
        ce = ce_docs(model, val_docs)
        traj.append(ce)
        print(json.dumps({"stage": "block", "arm": mode, "block": b + 1,
                          "ce": round(float(ce.mean()), 5),
                          "sec": round(time.time() - t0)}), flush=True)
        if mode == "interleaved" and b < blocks - 1:
            rehearsal_round(model, tr, rsteps, rlr, seed + b)
            print(json.dumps({"stage": "rehearsed", "arm": mode,
                              "after_block": b + 1}), flush=True)

    if mode == "once":
        for r in range(blocks - 1):
            rehearsal_round(model, tr, rsteps, rlr, seed + r)
        ce = ce_docs(model, val_docs)
        traj.append(ce)
        print(json.dumps({"stage": "rehearsed", "arm": mode,
                          "ce_after": round(float(ce.mean()), 5),
                          "sec": round(time.time() - t0)}), flush=True)
    return np.asarray(traj)


def verdict(control, treat, label):
    d = treat[-1] - control[-1]
    g = gate_stat(np.asarray(control[-1]), np.asarray(treat[-1]))
    g["relative_tol"] = round(0.005 / max(float(np.asarray(control[-1]).mean()), 1e-9), 5)
    return {"contrast": label, **g}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom5_graft.pt")
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--val_docs", type=int, default=32)
    ap.add_argument("--rehearse_steps", type=int, default=4)
    ap.add_argument("--rehearse_lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arms", default="control,interleaved,once")
    a = ap.parse_args()

    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    docs = [torch.as_tensor(va[i][0])[None].to(dev) for i in range(a.val_docs)]

    out = {}
    for name in a.arms.split(","):
        out[name] = run_arm(name, a.ckpt, tr, docs, a.blocks, a.steps, a.lr,
                            a.rehearse_steps, a.rehearse_lr, a.seed)

    rows = {k: [round(float(x.mean()), 5) for x in v] for k, v in out.items()}
    verdicts = []
    if "control" in out and "interleaved" in out:
        verdicts.append(verdict(out["control"], out["interleaved"],
                                "interleaved_vs_control"))
    if "control" in out and "once" in out:
        verdicts.append(verdict(out["control"], out["once"], "once_vs_control"))
    if "interleaved" in out and "once" in out:
        verdicts.append(verdict(out["once"], out["interleaved"],
                                "interleaved_vs_once"))
    print(json.dumps({"stage": "trajectory", "ce_per_block_including_baseline": rows,
                      "verdicts": verdicts,
                      "blocks": a.blocks, "steps_per_block": a.steps,
                      "note": "equal wake compute; equal consolidation budget "
                              "between interleaved and once"}), flush=True)


if __name__ == "__main__":
    main()
