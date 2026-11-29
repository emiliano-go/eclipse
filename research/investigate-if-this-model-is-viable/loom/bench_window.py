"""Score checkpoints at several attention widths on the whole val set.

Why the whole set matters: runwide evaluates ``eval_n`` documents (default 8)
while ``val-full`` holds 544, and those 8 are much easier than the average --
the two runs below report val_ce 0.19/0.20 during training but average
0.52/0.57 over 544 documents.  The 8-document subset is fine for comparing two
runs (both see the same documents) and wrong for any absolute claim.

Why width must be scored both ways: a window is a property of training, not a
setting applied at inference.  The model trained at 128 and then scored at
1024 returns 1.1095 against 0.5712 at its own width, so a checkpoint can only
be judged at the width it was trained at.

Measured 29/11/26, same init (final_ts.pt, val_ce 0.4861), 20 min each,
window 1024 versus 128, n=544:

    trained 1024, scored 1024   0.5167 +- 0.0158
    trained  128, scored  128   0.5712 +- 0.0167
    trained 1024, scored  128   0.5846
    trained  128, scored 1024   1.1095

so the wider window buys 0.0545 nats/byte (9.5% relative, about 3.4 standard
errors) at equal clock, with the wider run also seeing 4.6% less data because
it trains 5% slower per step.  One seed, and the standard error is over
documents rather than runs.  This is next-byte prediction on held-out text,
which is local copying; it is not evidence of long-distance recall.

Usage:
    python bench_window.py --ckpt reach1024=/data/ornith-byte/runs/reach1024.pt \
        --ckpt control=/data/ornith-byte/runs/w128control.pt --windows 128,1024
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from textshards import PlainDataset      # noqa: E402
from v6 import Loom6                      # noqa: E402
from runwide import ARM_OVERRIDES         # noqa: E402

VAL = "/data/ornith-byte/targets/val-full"


def val_docs(seq_len: int):
    """The val set the runs actually read: manifest format decides the class."""
    fmt = json.loads((Path(VAL) / "manifest.json").read_text()).get("format", "")
    cls = PlainDataset if fmt == "plain-symbols-v1" else TargetDataset
    return cls(VAL, seq_len=seq_len)


def score(ckpt: str, window: int, va, seq_len: int):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = Loom6(d=256, layers=8, heads=8, tile=1024,
                  **ARM_OVERRIDES["lean"]).eval()
    model.load_state_dict(ck["model"], strict=True)
    for block in model.modules():
        if hasattr(block, "window"):
            block.window = window
    per = []
    with torch.no_grad():
        for i in range(len(va)):
            ids = torch.as_tensor(va[i][0])[None]
            lg = model(ids, ids_cpu=ids.cpu())
            lg = lg[0] if isinstance(lg, tuple) else lg
            per.append(float(F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(),
                                             ids[:, 1:].reshape(-1))))
    mean = sum(per) / len(per)
    var = sum((x - mean) ** 2 for x in per) / max(1, len(per) - 1)
    return mean, (var / len(per)) ** 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True,
                    help="NAME=PATH, repeatable")
    ap.add_argument("--windows", default="128,1024")
    ap.add_argument("--seq", type=int, default=1024)
    a = ap.parse_args()
    va = val_docs(a.seq)
    print(f"val docs: {len(va)}")
    for spec in a.ckpt:
        name, _, path = spec.partition("=")
        for window in (int(w) for w in a.windows.split(",")):
            mean, se = score(path, window, va, a.seq)
            print(f"{name:14s} trained/scored at {window:5d}: {mean:.4f} "
                  f"+- {se:.4f}")


if __name__ == "__main__":
    main()
