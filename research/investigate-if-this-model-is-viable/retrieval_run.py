"""The organs' last chance: retrieval-curriculum training on the grafted model.

Loads the v5 graft checkpoint (val CE 0.5607, all five organs, identity-aligned),
continues training with planted verbatim repeats at random offsets (the same
curriculum as the five-arm run), then evaluates with the far-copy variants.

This is the experiment that decides whether the organs earn their place:
- if far-delta improves over the base-only control trained on the same
  curriculum, the organs contribute on a retrieval task
- if it stays at zero, they are removed

Runs in ~5 min (550 steps at ~330 ms/step + eval).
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
from v5 import Loom5  # noqa: E402
from runv4 import plant_random_repeats, make_variant  # noqa: E402
from runv2 import forward_ce  # noqa: E402

dev = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom5_graft.pt")
    ap.add_argument("--steps", type=int, default=550)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeat_frac", type=float, default=0.3)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)

    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)

    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = Loom5(d=128, layers=8, **ck["arm_kw"]).to(dev)
    model.load_state_dict(ck["model"])
    print(json.dumps({"stage": "init", "arm": ck.get("arm", "?"),
                      "gates": ck.get("gates", {}),
                      "params": sum(p.numel() for p in model.parameters())}), flush=True)

    # Load the base-only control for comparison (same budget, no organs)
    control_ckpt = "/data/ornith-byte/loom6_base_control_seed0.pt"
    control = Loom5(d=128, layers=8, **dict(levels=0, gdn2=False, use_index=False,
                                            exact_every=0, moe=False, zp=False)).to(dev)
    try:
        control.load_state_dict(torch.load(control_ckpt, map_location=dev)["model"])
        has_control = True
    except Exception:
        has_control = False
        print(json.dumps({"stage": "no_control_found"}), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    t0 = time.time()
    for st in range(a.steps):
        docs = rng.integers(0, len(tr), a.batch)
        ids = torch.stack([torch.as_tensor(tr[int(i)][0])[:1024] for i in docs])
        ids = plant_random_repeats(ids, rng, a.repeat_frac).to(dev)
        ids_cpu = ids.cpu()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(ids, ids_cpu=ids_cpu)
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(), ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if st % 100 == 0:
            print(f"  step {st} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
    print(json.dumps({"stage": "train_done",
                      "ms_per_step": round((time.time()-t0)*1000/a.steps, 1)}), flush=True)

    # Evaluate: val CE + far-copy variants
    model.eval()
    with torch.no_grad():
        ces = []
        for i in range(8):
            ids = torch.as_tensor(va[i][0])[None].to(dev)
            ce, _ = forward_ce(model, ids, tail=1024)
            ces.append(ce)
        val_ce = float(np.mean(ces))
        print(json.dumps({"stage": "val", "val_ce_1k": round(val_ce, 4)}), flush=True)

        gp = torch.Generator().manual_seed(1234)
        phrase = torch.randint(1, 255, (64,), generator=gp)
        for name, kwv in [("aligned", dict(put=True)),
                          ("shifted_1b", dict(put=True, shift=1)),
                          ("multi_3", dict(put=True, n_occ=3)),
                          ("no_copy", dict(put=False))]:
            s_var = make_variant(va, phrase, **kwv)
            # direct span CE on the phrase [4096, 4160)
            lg = model(s_var, ids_cpu=s_var.cpu())
            preds = lg[:, 4095:4159].reshape(-1, 260).float()
            targets = s_var[:, 4096:4160].reshape(-1)
            ce_span = float(F.cross_entropy(preds, targets))
            print(json.dumps({"stage": "far", "variant": name,
                              "ce_span": round(ce_span, 4)}), flush=True)

        # If the control exists, evaluate it on the same variants
        if has_control:
            control.eval()
            for name, kwv in [("aligned", dict(put=True)),
                              ("no_copy", dict(put=False))]:
                s_var = make_variant(va, phrase, **kwv)
                lg_c = control(s_var, ids_cpu=s_var.cpu())
                preds_c = lg_c[:, 4095:4159].reshape(-1, 260).float()
                ce_c = float(F.cross_entropy(preds_c, targets))
                print(json.dumps({"stage": "far_control", "variant": name,
                                  "ce_span": round(ce_c, 4)}), flush=True)

    torch.save({"model": model.state_dict(), "arm": "retrieval_curriculum",
                "base_ckpt": a.ckpt, "steps": a.steps,
                "repeat_frac": a.repeat_frac},
               "/data/ornith-byte/loom7_retrieval.pt")
    print(json.dumps({"stage": "done"}), flush=True)


if __name__ == "__main__":
    main()
