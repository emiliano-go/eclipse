"""Is the organ set priced, or is it gated shut?

Loom5 registers one scalar per organ with alpha=0, so tanh(alpha)=0 and the
organ contributes exactly nothing until something calls open_(). runwide.py
never did, so every "full" arm measured so far paid the organ compute while
delivering ~0% of the organ output. This loads such a checkpoint and evaluates
the same windows twice: once with the gates where the optimizer left them, and
once forced open at inference. No training, no gradient, a few seconds.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v6 import Loom6  # noqa: E402
from v2 import SharedPool  # noqa: E402
from runv4 import ARMS  # noqa: E402


def build(ck: dict, dev: str) -> Loom6:
    d, heads = ck["d"], ck["heads"]
    kw = dict(ARMS["full"])
    kw.update(ck.get("overrides") or {})
    model = Loom6(d=d, layers=ck["layers"], heads=heads, tile=ck["tile"], **kw)
    if ck.get("smallmoe"):
        model.pool = SharedPool(d, ck["layers"], experts=2, hidden=2 * d)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    if missing or unexpected:
        print("load: missing %s unexpected %s" % (list(missing)[:6], list(unexpected)[:6]))
    return model.to(dev).eval()


@torch.no_grad()
def eval_ce(model, va, dev, n: int, start: int = 0) -> float:
    tot = 0.0
    for i in range(start, start + n):
        ids = torch.as_tensor(va[i % len(va)][0])[None].to(dev)
        out = model(ids, ids_cpu=ids.cpu())
        lg = out[0] if isinstance(out, tuple) else out
        tot += float(F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(),
                                     ids[:, 1:].reshape(-1)))
    return tot / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/ab_full.pt")
    ap.add_argument("--val_dir", default="/data/ornith-byte/targets/val-full")
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = build(ck, dev)
    print("ckpt %s steps %s params %d" % (a.ckpt, ck.get("steps"),
                                          sum(p.numel() for p in model.parameters())))
    if not hasattr(model, "gates"):
        print("no gates on this model")
        return
    print("gates as trained:", model.gates.values())
    va = TargetDataset(a.val_dir, seq_len=1024)
    print("windows available:", len(va))

    base = eval_ce(model, va, dev, a.n)
    print("closed   n=%d  val_ce %.4f" % (a.n, base))
    print("closed   n=8  val_ce %.4f (the number runwide reported)" % eval_ce(model, va, dev, 8))

    for name in model.gates.names:
        model.gates.open_(name)
    print("gates forced open:", model.gates.values())
    print("all open n=%d  val_ce %.4f" % (a.n, eval_ce(model, va, dev, a.n)))
    print("all open n=8  val_ce %.4f" % eval_ce(model, va, dev, 8))

    # one organ at a time, from the trained state, to see which one moves it
    for name in model.gates.names:
        model.gates.close_all()
        model.gates.open_(name)
        print("only %-6s open n=%d val_ce %.4f" % (name, a.n, eval_ce(model, va, dev, a.n)))


if __name__ == "__main__":
    main()
