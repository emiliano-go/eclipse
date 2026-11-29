"""Held-out cross-entropy for a checkpoint over many windows.

runwide scores a handful of windows because it evaluates inside the training
loop. This scores as many as asked on whichever shard tree is given, in fp32,
so the final number for a run is not a slice of eight.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from textshards import PlainDataset  # noqa: E402
from byte_agent.shards import TargetDataset  # noqa: E402
from say import build  # noqa: E402


def open_ds(path: str, seq_len: int = 1024):
    fmt = json.loads((Path(path) / "manifest.json").read_text()).get("format", "")
    cls = PlainDataset if fmt == "plain-symbols-v1" else TargetDataset
    return cls(path, seq_len=seq_len)


@torch.no_grad()
def ce(model, ds, dev, n: int, stride: int = 1) -> tuple[float, int]:
    tot, used = 0.0, 0
    idx = np.linspace(0, len(ds) - 1, min(n * stride, len(ds)), dtype=int)[::stride][:n]
    for i in idx:
        ids = torch.as_tensor(ds[int(i)][0])[None].to(dev)
        out = model(ids, ids_cpu=ids.cpu())
        lg = out[0] if isinstance(out, tuple) else out
        tot += float(F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(),
                                     ids[:, 1:].reshape(-1)))
        used += 1
    return tot / max(1, used), used


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--data_dir", default="/data/ornith-byte/plain/val-ts")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--seq", type=int, default=1024)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = open_ds(a.data_dir, a.seq)
    print("val %s windows %d positions %d" % (a.data_dir, len(ds), ds.n_positions))
    for ckpt in a.ckpt:
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        model = build(ck, dev)
        v, used = ce(model, ds, dev, a.n)
        nparam = sum(p.numel() for p in model.parameters())
        print("%-46s params %9d steps %6s  val_ce %.4f over %d windows"
              % (Path(ckpt).name, nparam, ck.get("steps"), v, used))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
