"""Floor check for the near-curriculum fine-tune: is the adjacent CE drop
COPY or just recalibration on random bytes?

Measures on the given ckpt, empty persistent index, seed-fixed:
  floor    CE over a FRESH 16-byte phrase occurring once (unguessable)
  adjacent CE over the SECOND occurrence of a 16-byte phrase at d=16/24/33
Copy lift = floor - adjacent (positive = real copy signal).
Run: python tilecopy_floor.py --ckpt /data/ornith-byte/loom8_tilecopy_near.pt
"""
import argparse
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v6 import PersistentIndex  # noqa: E402
from tilecopy_diag import load_trainable  # noqa: E402

dev = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--trials", type=int, default=8)
    a = ap.parse_args()
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    model, _ = load_trainable(a.ckpt)
    out = {"ckpt": a.ckpt, "trials": []}
    for t in range(a.trials):
        gp = torch.Generator().manual_seed(1234 + t)
        ph = torch.randint(1, 255, (16,), generator=gp)
        fresh = torch.randint(1, 255, (16,), generator=gp)
        buf, i, n = [], 0, 0
        while n < 960:
            buf.append(torch.as_tensor(va[(i + t) % len(va)][0]))
            n += buf[-1].shape[0]
            i += 1
        base = torch.cat(buf)[:960].clone()
        res = {}
        with torch.no_grad():
            # floor: one fresh phrase, scored over its own span
            s = base.clone()
            s[64:80] = fresh
            s = s[None].to(dev)
            zi = PersistentIndex(table_bits=18, d=128, device=dev)
            lg, _ = model(s, ids_cpu=s.cpu(), persistent_index=zi)
            res["floor"] = float(F.cross_entropy(
                lg[:, 63:79].reshape(-1, 260).float(), s[:, 64:80].reshape(-1)))
            # adjacent repeats
            for d in (16, 24, 33):
                s = base.clone()
                s[64:80] = ph
                s[64 + d:80 + d] = ph
                s = s[None].to(dev)
                zi = PersistentIndex(table_bits=18, d=128, device=dev)
                lg, _ = model(s, ids_cpu=s.cpu(), persistent_index=zi)
                res[f"adj_{d}"] = float(F.cross_entropy(
                    lg[:, 63 + d:79 + d].reshape(-1, 260).float(),
                    s[:, 64 + d:80 + d].reshape(-1)))
        out["trials"].append({k: round(v, 4) for k, v in res.items()})
        print(json.dumps(out["trials"][-1]), flush=True)

    import numpy as np
    keys = out["trials"][0].keys()
    means = {k: round(float(np.mean([t[k] for t in out["trials"]])), 4)
             for k in keys}
    means["lift_d16"] = round(means["floor"] - means["adj_16"], 4)
    means["lift_d24"] = round(means["floor"] - means["adj_24"], 4)
    means["lift_d33"] = round(means["floor"] - means["adj_33"], 4)
    out["mean"] = means
    print(json.dumps({"stage": "summary", **means}), flush=True)
    with open("tilecopy_floor_out.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
