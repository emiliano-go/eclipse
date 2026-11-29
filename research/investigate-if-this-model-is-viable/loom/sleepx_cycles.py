"""Control vs rehearsal cycle: does interleaving consolidation into training help?

Equal wake compute, one identical seeded data stream shared by both arms, and a
held-out 32-doc evaluation after every block so the answer is a trajectory and
not a single end number.

The rehearsal arm is the cycle in question: train a block, then let the model
rehearse the bytes it predicts worst out of its own training data, taking
gradient steps through the memory interface only (slow.*), then train again.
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
from consolidate2 import consolidate, gate_stat, surprise_tiles  # noqa: E402
from v7 import Loom7  # noqa: E402

dev = "cuda"


def load_any(path):
    """Loom7 loader that tolerates a Loom5 checkpoint.

    loom5_graft.pt predates the v7 copy gate and the pc head, so those keys are
    missing. copy_gate is zero-initialised by design (a closed gate is the
    identity), and pc_head is unused by the wake loss, so strict=False is
    correct here rather than convenient.
    """
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = Loom7(d=128, layers=8, **ck["arm_kw"]).to(dev)
    missing, unexpected = m.load_state_dict(ck["model"], strict=False)
    bad = [k for k in missing if "copy_gate" not in k and "pc_head" not in k]
    if bad:
        raise RuntimeError("unexpected missing keys: " + str(bad[:5]))
    for n, v in ck.get("gates", {}).items():
        if n in m.gates.names:
            m.gates.open_(n, value=v)
    print(json.dumps({"stage": "load", "path": path,
                      "new_organ_keys": len(missing)}), flush=True)
    return m


def stream(tr, batch, seed):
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


def wake(model, gen, steps, opt, tag, every=400):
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
        ces.append(float(loss))
        if every and s and s % every == 0:
            print(json.dumps({"stage": "wake", "arm": tag, "step": s,
                              "ce": round(sum(ces[-every:]) / every, 4)}),
                  flush=True)
    return float(np.mean(ces))


def run_arm(name, ckpt, tr, val_docs, blocks, steps, lr, rehearse,
            rsteps, rlr, seed):
    model = load_any(ckpt)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    gen = stream(tr, 8, seed)
    traj = []
    t0 = time.time()
    for b in range(blocks):
        wake(model, gen, steps, opt, name)
        model.eval()
        ce = ce_docs(model, val_docs)
        traj.append(ce)
        print(json.dumps({"stage": "block", "arm": name, "block": b + 1,
                          "ce": round(float(ce.mean()), 5),
                          "sec": round(time.time() - t0)}), flush=True)
        if rehearse and b < blocks - 1:
            tiles = surprise_tiles(model, tr, 24, 512, 12)
            consolidate(model, tiles, rsteps, rlr, 2.0, "ce")
            model.eval()
            ce2 = ce_docs(model, val_docs)
            print(json.dumps({"stage": "rehearse", "arm": name,
                              "block": b + 1,
                              "ce_before": round(float(ce.mean()), 5),
                              "ce_after": round(float(ce2.mean()), 5),
                              "guard": gate_stat(ce, ce2)}), flush=True)
    return np.asarray(traj)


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
    ap.add_argument("--arms", default="control,rehearse")
    a = ap.parse_args()

    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    docs = [torch.as_tensor(va[i][0])[None].to(dev) for i in range(a.val_docs)]

    out = {}
    for name in a.arms.split(","):
        out[name] = run_arm(name, a.ckpt, tr, docs, a.blocks, a.steps, a.lr,
                            name == "rehearse", a.rehearse_steps,
                            a.rehearse_lr, a.seed)

    rows = {k: [round(float(x.mean()), 5) for x in v] for k, v in out.items()}
    verdict = None
    if "control" in out and "rehearse" in out:
        verdict = {**gate_stat(np.asarray(out["control"][-1]),
                               np.asarray(out["rehearse"][-1])),
                   "per_block_delta": [round(float(x), 5) for x in
                                       out["rehearse"] - out["control"]]}
    print(json.dumps({"stage": "trajectory", "ce_per_block": rows,
                      "verdict_rehearse_vs_control": verdict,
                      "blocks": a.blocks, "steps_per_block": a.steps}),
          flush=True)


if __name__ == "__main__":
    main()
