"""shrink3 — the 4-unique-block point on the width-compensation curve.

shrink2 measured (matched total params, 300 steps, 2 seeds):
  6 unique (d=128) 2.549 | 3 unique (d=176) 2.661 | 2 unique (d=216) 2.802
The trend says 4 unique lands near zero tax. This adds:
  wide4: 4 distinct blocks x 2 applications, d=152, h=608 (under baseline,
  conservative), plus a fresh baseline replication seed pair for the curve.

Usage: accroresolv venv python shrink3.py [--steps 300] [--seeds 2]
"""
from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from shrink2 import TinyByteLMWide, count_params, run_arm  # noqa: E402

SHAPES3 = {
    "wide4": (4, 2, 152, 608),      # ~1.52M (under baseline, conservative)
    "baseline_rep": (6, 1, 128, 512),  # fresh baseline replication seeds
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()

    import shrink2
    old_shapes = shrink2.SHAPES
    results = []
    for mode, (nu, apps, d, h) in SHAPES3.items():
        shrink2.SHAPES = dict(old_shapes)
        shrink2.SHAPES[mode] = (nu, apps, d, h)
        for seed in range(a.seeds):
            # run_arm resolves shape via SHAPES at call time
            import numpy as np
            import torch
            import torch.nn.functional as F
            from byte_agent.shards import TargetDataset
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = TinyByteLMWide(nu, apps, d, h).to("cuda")
            n = count_params(model)
            tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
            va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
            # reuse shrink2's training loop via run_arm with patched SHAPES
            results.append(run_arm(mode, seed, a.steps, a.lr, 8, 1024, tr, va))
    shrink2.SHAPES = old_shapes
    print(json.dumps({"stage": "done", "steps": a.steps, "results": results}),
          flush=True)


if __name__ == "__main__":
    main()
