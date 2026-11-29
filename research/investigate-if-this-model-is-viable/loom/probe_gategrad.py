"""Which organ gates receive a learning signal in the actual training path.

``runwide`` trains ``Loom6`` with ``persistent_index=`` and no ``state``, at
``T = tile = 1024``, so every sample is a single tile.  That matters: the bank
and the slow read vector are written *after* the blocks run, so within one tile
they are still empty when the blocks consume them, and ``Loom6.forward`` adds
the slow read vector and the zp mixture without consulting their gates at all.
A gate that is never multiplied into the graph cannot learn, whatever curve it
is parameterised with.

The probe therefore reports, per gate: whether the parameter is in the autograd
graph, the raw gradient at a fully open gate, and how far 200 AdamW steps move
it compared with what decoupled weight decay alone would do.

Run: python loom/probe_gategrad.py [--steps 200] [--lr 1e-3]
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")

from v6 import Loom6, PersistentIndex, TILE  # noqa: E402
from runv4 import ARMS, plant_random_repeats  # noqa: E402
from runwide import ARM_OVERRIDES  # noqa: E402

CKPT = "/data/ornith-byte/runs/final_ts.pt"


def build(dev, d=256, layers=8, tile=1024):
    arm = dict(ARMS["full"])
    arm.update(ARM_OVERRIDES["full"])
    heads = max(1, d // 32)
    model = Loom6(d=d, layers=layers, heads=heads, tile=tile, **arm).to(dev)
    prev = torch.load(CKPT, map_location=dev, weights_only=False)
    missing, _ = model.load_state_dict(prev["model"], strict=False)
    print(f"[probe] loaded {CKPT}: base val_ce {prev.get('val_ce')}, "
          f"{len(missing)} organ keys at init, tile {tile}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--b", type=int, default=2)
    ap.add_argument("--t", type=int, default=1024,
                    help="sample length; > tile makes the cross-tile "
                         "state path reachable inside one sample")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = build(dev)
    names = list(model.gates.names)

    rng = np.random.default_rng(0)
    base = torch.randint(0, 256, (a.b, a.t), generator=torch.Generator().manual_seed(3))
    ids = plant_random_repeats(base, rng, 0.5).to(dev)
    pidx = PersistentIndex(table_bits=18, d=model.d, device=dev)

    model.close_gates()
    for n in names:
        model.gates.set_value(n, 1.0)

    def step_loss():
        out = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx)
        lg = out[0] if isinstance(out, tuple) else out
        return F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]).float(),
                               ids[:, 1:].reshape(-1))

    # first pass populates the index, second one retrieves from it
    step_loss().backward()
    model.zero_grad(set_to_none=True)
    loss = step_loss()
    loss.backward()

    print(f"[probe] loss {float(loss.detach()):.4f} on planted repeats "
          f"(index has hits), gates all at 1.0", flush=True)
    grads = {}
    for n in names:
        p = model.gates.get_parameter(n)
        grads[n] = None if p.grad is None else float(p.grad)
    for n in names:
        g = grads[n]
        if g is None:
            print(f"        {n:<7} NOT IN GRAPH -- Loom6.forward never "
                  f"multiplies this organ by its gate")
        else:
            print(f"        {n:<7} grad {g:+.6f}   (old tanh(3.8002) path "
                  f"would be {0.002 * g:+.9f})")

    # what AdamW actually does with these gradients, at the trainer's settings
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    start = {n: float(model.gates.get_parameter(n).detach()) for n in names}
    for _ in range(a.steps):
        opt.zero_grad(set_to_none=True)
        step_loss().backward()
        opt.step()
    end = {n: float(model.gates.get_parameter(n).detach()) for n in names}
    decay_only = 1.0 - (1.0 - a.lr * a.wd) ** a.steps
    print(f"[probe] after {a.steps} AdamW steps, lr {a.lr}, wd {a.wd}:", flush=True)
    for n in names:
        print(f"        {n:<7} {start[n]:.6f} -> {end[n]:.6f}  moved "
              f"{end[n] - start[n]:+.6f}   decay alone "
              f"{-start[n] * decay_only:+.6f}")


if __name__ == "__main__":
    main()
