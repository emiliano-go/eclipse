"""Sample bytes from a runwide checkpoint.

The checkpoint carries the shape it was built with (d, layers, heads, tile,
arm overrides, and whether the pool was swapped), so this rebuilds the exact
model instead of guessing. Generation re-runs the prefix per byte: at d=256 a
1024-wide forward is milliseconds, and that keeps the sampler identical to the
training path rather than depending on a separate incremental cache.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from v6 import Loom6, PersistentIndex  # noqa: E402
from v2 import SharedPool  # noqa: E402
from runv4 import ARMS  # noqa: E402

BOS = 257
EOT = 256


def build(ck: dict, dev: str) -> Loom6:
    d = ck["d"]
    over = ck.get("overrides")
    if over is None:
        over = {"full": {}, "lean": dict(levels=0, use_index=False, exact_every=0, zp=False,
                                         moe=False),
                "smallmoe": dict(levels=0, use_index=False, exact_every=0, zp=False)}[ck["arm"]]
    arm = dict(ARMS["full"])
    arm.update(over)
    model = Loom6(d=d, layers=ck["layers"], heads=ck["heads"], tile=ck["tile"], **arm)
    if ck.get("smallmoe"):
        model.pool = SharedPool(d, ck["layers"], experts=2, hidden=2 * d)
    model.load_state_dict(ck["model"])
    return model.to(dev).eval()


@torch.no_grad()
def generate(model, ids: torch.Tensor, n: int, temp: float, topk: int,
             gen: torch.Generator, dev: str) -> bytes:
    out = bytearray()
    for _ in range(n):
        lg = model(ids, ids_cpu=ids.cpu())[0][:, -1, :].float()
        if temp <= 0:
            nxt = int(lg.argmax(-1))
        else:
            lg = lg / temp
            if topk:
                v, _ = torch.topk(lg, topk)
                lg = lg.masked_fill(lg < v[:, [-1]], -float("inf"))
            p = F.softmax(lg, dim=-1)
            nxt = int(torch.multinomial(p, 1, generator=gen))
        if nxt == EOT:
            break
        out.append(max(0, min(255, nxt)))
        ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], dim=1)
    return bytes(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--topk", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=1)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = build(ck, dev)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    prompt = a.prompt.encode()
    ids = torch.tensor([[BOS] + list(prompt)], device=dev, dtype=torch.long)
    print("ckpt %s  d=%d L=%d steps=%s val_ce=%s"
          % (a.ckpt, ck["d"], ck["layers"], ck.get("steps"), ck.get("val_ce")))
    for r in range(a.reps):
        txt = generate(model, ids, a.n, a.temp, a.topk, gen, dev)
        print("\n=== sample %d (temp %.2f topk %d) ===" % (r + 1, a.temp, a.topk))
        print(prompt.decode(errors="replace") + txt.decode(errors="replace"))


if __name__ == "__main__":
    main()
