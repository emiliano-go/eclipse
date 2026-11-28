"""LOOM v2 grid — the assembly tested individually and in full.

Ten configs, one protocol for all: batch 8 x 1024-byte streams of randomly
sampled docs (corrected after the v1 single-pass starvation diagnosis),
bf16 autocast, 1200 steps. Evals: val CE, the fixed-target context-scaling
curve, the far-copy signature test, and the uniform-random control.

Prints one JSON line per stage, unbuffered.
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
from v2 import Loom2, EntropyModel  # noqa: E402

CONFIGS = {
    "base":      dict(levels=0, gdn2=False, use_index=False, exact_every=0, moe=False, zp=False),
    "mem4":      dict(levels=4, gdn2=False, use_index=False, exact_every=0, moe=False, zp=False),
    "mem4g":     dict(levels=4, gdn2=True,  use_index=False, exact_every=0, moe=False, zp=False),
    "m4gi":      dict(levels=4, gdn2=True,  use_index=True,  exact_every=0, moe=False, zp=False),
    "idx_only":  dict(levels=0, gdn2=False, use_index=True,  exact_every=4, moe=False, zp=False),
    "mem4g_e4":  dict(levels=4, gdn2=True,  use_index=False, exact_every=4, moe=False, zp=False),
    "full_e0":   dict(levels=4, gdn2=True,  use_index=True,  exact_every=0, moe=True,  zp=True),
    "full_e2":   dict(levels=4, gdn2=True,  use_index=True,  exact_every=2, moe=True,  zp=True),
    "full_e4":   dict(levels=4, gdn2=True,  use_index=True,  exact_every=4, moe=True,  zp=True),
    "full_e8":   dict(levels=4, gdn2=True,  use_index=True,  exact_every=8, moe=True,  zp=True),
}


def build_stream(ds, total):
    buf, i, n = [], 0, 0
    while n < total:
        s = torch.as_tensor(ds[i % len(ds)][0])
        buf.append(s)
        n += s.shape[0]
        i += 1
    return torch.cat(buf)[:total]


def forward_ce(model, ids, tail=1024):
    B, T = ids.shape
    t0 = time.time()
    torch.cuda.synchronize()
    lg = model(ids, ids_cpu=ids.cpu())
    torch.cuda.synchronize()
    dt = time.time() - t0
    lo = max(T - tail, 1)
    preds = lg[:, lo - 1:T - 1].reshape(-1, 260)
    targets = ids[:, lo:T].reshape(-1)
    ce = float(F.cross_entropy(preds.float(), targets))
    return ce, dt * 1000.0 / (B * T)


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
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)

    ent = EntropyModel("/data/ornith-byte/psam_trigram.npy")
    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)

    kw = CONFIGS[a.config]
    model = Loom2(d=a.d, layers=a.layers, **kw).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(json.dumps({"config": a.config, "stage": "init", "params": n_params, "kw": str(kw)}), flush=True)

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
        ids = torch.stack([torch.as_tensor(tr[int(i)][0])[:a.stream] for i in docs]).to(dev)
        ids_cpu = ids.cpu()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(ids, ids_cpu=ids_cpu)
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(), ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if st % 100 == 0:
            print(f"  [{a.config}] step {st} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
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

        full = build_stream(va, 16384 + 1024)[None].to(dev)
        target = full[:, -1024:]
        for L in [1024, 4096, 16384]:
            ids = torch.cat([full[:, :L - 1024], target], dim=1)
            torch.cuda.reset_peak_memory_stats()
            ce, ms = forward_ce(model, ids, tail=1024)
            peak = torch.cuda.max_memory_allocated() / 2 ** 20
            print(json.dumps({"config": a.config, "stage": "curve", "L": L,
                              "ce_fixed_target": round(ce, 4),
                              "ms_per_tok": round(ms, 4), "peak_mib": round(peak, 1)}), flush=True)

        g = torch.Generator().manual_seed(7)
        rnd = torch.randint(0, 256, (1, 16384 + 1024), generator=g).to(dev)
        rtarget = rnd[:, -1024:]
        for L in [1024, 16384]:
            ids = torch.cat([rnd[:, :L - 1024], rtarget], dim=1)
            ce, _ = forward_ce(model, ids, tail=1024)
            print(json.dumps({"config": a.config, "stage": "random_control", "L": L,
                              "ce_fixed_target": round(ce, 4)}), flush=True)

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
                              "with_copy": put, "ce": round(ce, 4)}), flush=True)
        print(json.dumps({"config": a.config, "stage": "far_delta",
                          "delta": round(far[False] - far[True], 4)}), flush=True)
    torch.save({"model": model.state_dict(), "config": a.config, "kw": kw},
               f"/data/ornith-byte/loom2_{a.config}.pt")
    print(json.dumps({"config": a.config, "stage": "done"}), flush=True)


if __name__ == "__main__":
    main()
