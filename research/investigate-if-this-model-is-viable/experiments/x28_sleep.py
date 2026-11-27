"""X28 -- the smallest sleep cycle we can actually test.

Protocol per arm (both arms spend the same number of gradient steps):

  day 1   train on domain A
  night   replay A plus the model's own generated "notes"   (sleep arm only)
  day 2   train on domain B
  test    CE on A (did it forget?) and CE on B (did it learn?)

The control arm spends the night steps on fresh data instead, so the comparison
is sleep-vs-no-sleep at equal compute, not sleep-vs-nothing.

This is the scale where the sleep literature's central claim -- that replay plus
self-generated rehearsal protects earlier knowledge -- can actually be measured:
12.7M parameters, two domains, a few minutes.
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "experiments")
from byte_agent.shards import TargetDataset  # noqa: E402
from x27_loop import LoopLM  # noqa: E402

D, LAYERS = 256, 12


def batch(ds, idx, dev, seq=512):
    S, N = [], []
    for i in idx:
        s, t, n, d = ds[int(i) % len(ds)]
        S.append(torch.as_tensor(s)[:seq]); N.append(torch.as_tensor(n)[:seq])
    return torch.stack(S).to(dev), torch.stack(N).to(dev)


def ce_of(model, ds, dev, n=16):
    model.eval()
    vals = []
    with torch.no_grad():
        for i in range(0, min(n, len(ds)), 4):
            X, Y = batch(ds, range(i, min(i + 4, n)), dev)
            lg = model(X)
            vals.append(float(F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1))))
    model.train()
    return float(np.mean(vals))


def train_steps(model, opt, ds, steps, rng, dev, bs=8, seq=512):
    for _ in range(steps):
        X, Y = batch(ds, rng.integers(0, len(ds), bs), dev, seq)
        lg = model(X)
        loss = F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def generate_notes(model, prompt, dev, n_bytes=512):
    """The model writes its own pages: greedy sampling from a prompt."""
    model.eval()
    out = prompt.clone()
    with torch.no_grad():
        for _ in range(n_bytes):
            lg = model(out[:, -512:])
            nxt = lg[:, -1].argmax(-1, keepdim=True)
            out = torch.cat([out, nxt], dim=1)
    model.train()
    return out[:, prompt.shape[1]:]


def run(arm, steps_a, steps_n, steps_b, dev, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    A = TargetDataset("/data/ornith-byte/targets/train-1m", seq_len=512)
    B = TargetDataset("/data/ornith-byte/targets/test-1k-cpp", seq_len=512)
    model = LoopLM(1).to(dev)
    import byte_agent.model as BM
    for blk in model.blocks:
        blk.attn.rope = BM.RoPE(blk.attn.head_dim, 512, 10_000.0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    t0 = time.time()
    base_a, base_b = ce_of(model, A, dev), ce_of(model, B, dev)
    train_steps(model, opt, A, steps_a, rng, dev)
    a_after_a, b_after_a = ce_of(model, A, dev), ce_of(model, B, dev)
    # night
    night_ce = None
    if arm == "sleep":
        X, _ = batch(A, range(8), dev)
        notes = generate_notes(model, X, dev, n_bytes=512)
        # rehearse on own notes, then replay domain A
        for _ in range(steps_n // 2):
            lg = model(notes)
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260),
                                   notes[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        train_steps(model, opt, A, steps_n - steps_n // 2, rng, dev)
        night_ce = ce_of(model, A, dev)
    else:
        train_steps(model, opt, B, steps_n, rng, dev)
    train_steps(model, opt, B, steps_b, rng, dev)
    a_after_b, b_after_b = ce_of(model, A, dev), ce_of(model, B, dev)
    return {
        "arm": arm,
        "ce_A_start": round(base_a, 4), "ce_B_start": round(base_b, 4),
        "ce_A_after_A": round(a_after_a, 4), "ce_A_after_night": None if night_ce is None else round(night_ce, 4),
        "ce_A_after_B": round(a_after_b, 4),
        "forgetting_A": round(a_after_b - a_after_a, 4),
        "ce_B_after_B": round(b_after_b, 4),
        "secs": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["sleep", "nosleep"], default="sleep")
    ap.add_argument("--steps-a", type=int, default=400)
    ap.add_argument("--steps-n", type=int, default=200)
    ap.add_argument("--steps-b", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(json.dumps(run(a.arm, a.steps_a, a.steps_n, a.steps_b, "cuda", a.seed)))


if __name__ == "__main__":
    main()
