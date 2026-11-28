"""LOOM v3 — the curriculum arm: training streams that contain retrieval events.

Diagnosis this fixes (grid arm m4gi): the verbatim index is deterministic and
fires at eval, but its injection pathway is untrained — real text within a
1024-byte stream almost never contains a duplicate 64-byte tile, so the gate
and projection never received gradient from a retrieval event. The x39
notebook trained on the copy task and delivered far-delta +0.018 at 4k with
only 100 steps; this restores that curriculum at scale.

--repeat_frac: fraction of training streams that receive a verbatim 64-byte
repeat inserted at a random distance (>=384 bytes, tile-aligned). Everything
else — protocol, evals, costs — is identical to runv2, so curriculum arms
compare directly against the grid.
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
from v2 import Loom2  # noqa: E402
from runv2 import CONFIGS, build_stream, forward_ce  # noqa: E402


def plant_repeats(ids, rng, frac, tile=64):
    """Insert verbatim tile-aligned repeats into a fraction of streams."""
    B, T = ids.shape
    for b in range(B):
        if rng.random() > frac:
            continue
        src = int(rng.integers(0, (T // 2) // tile)) * tile
        dst_slots = [s for s in range((src + 384) // tile, (T - tile) // tile + 1)]
        if not dst_slots:
            continue
        dst = int(rng.choice(dst_slots)) * tile
        ids[b, dst:dst + tile] = ids[b, src:src + tile]
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=CONFIGS.keys())
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--stream", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--repeat_frac", type=float, default=0.3)
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)

    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)

    kw = CONFIGS[a.config]
    model = Loom2(d=a.d, layers=a.layers, **kw).to(dev)
    print(json.dumps({"config": a.config, "stage": "init",
                      "repeat_frac": a.repeat_frac,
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
        ids = plant_repeats(ids, rng, a.repeat_frac).to(dev)
        ids_cpu = ids.cpu()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(ids, ids_cpu=ids_cpu)
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(), ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if st % 100 == 0:
            print(f"  [{a.config}+cur] step {st} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
    print(json.dumps({"config": a.config, "stage": "train_done",
                      "final_loss": round(float(loss.detach()), 4),
                      "ms_per_step": round((time.time() - t0) * 1000 / a.steps, 1)}), flush=True)

    model.eval()
    with torch.no_grad():
        ces = []
        for i in range(8):
            ids = torch.as_tensor(va[i][0])[None].to(dev)
            ce, _ = forward_ce(model, ids, tail=1024)
            ces.append(ce)
        print(json.dumps({"config": a.config, "stage": "val", "val_ce_1k": round(float(np.mean(ces)), 4)}),
              flush=True)

        gp = torch.Generator().manual_seed(1234)
        phrase = torch.randint(1, 255, (64,), generator=gp)

        def build_far(put):
            buf, i, n = [], 0, 0
            while n < 4300:
                buf.append(torch.as_tensor(va[i % len(va)][0]))
                n += buf[-1].shape[0]
                i += 1
            s = torch.cat(buf)[:4300].clone()
            s[4096:4160] = phrase
            if put:
                s[64:128] = phrase
            return s[None].to(dev)

        far = {}
        for put in (True, False):
            ce, _ = forward_ce(model, build_far(put), tail=64)
            far[put] = ce
        print(json.dumps({"config": a.config, "stage": "far_copy", "L": 4096,
                          "with": round(far[True], 4), "without": round(far[False], 4),
                          "delta": round(far[False] - far[True], 4)}), flush=True)
    torch.save({"model": model.state_dict(), "config": a.config, "kw": kw,
                "curriculum": a.repeat_frac},
               f"/data/ornith-byte/loom3_{a.config}.pt")
    print(json.dumps({"config": a.config, "stage": "done"}), flush=True)


if __name__ == "__main__":
    main()
