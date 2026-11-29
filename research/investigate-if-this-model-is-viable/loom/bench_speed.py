"""Latency of the byte model: prefill, decode, first byte.

Prefill is one forward pass over L bytes. Decode is one byte at a time against
a growing sequence, because this model has no KV cache: every decoded byte
re-reads the whole context, so decode cost grows with context length.

The 4-bit row is here to settle a question the size measurement cannot: the
weights get eight times smaller, so does it get faster? Rounding inside fp32
PyTorch changes nothing about the kernel, so if the row matches fp32, the win
is bytes and not time until an integer kernel exists.

Each row: label, context, ms, bytes per second.
"""
from __future__ import annotations

import argparse
import json
import time

import torch

import bench_qa as Q


def timed(fn, reps):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def round_(model, q):
    for m in model.modules():
        if isinstance(m, torch.nn.Linear) and m.weight is not None:
            w = m.weight.data
            scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / q
            w.copy_(torch.round(w / scale).clamp(-q, q) * scale)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/final_ts.pt")
    ap.add_argument("--lens", default="128,512,1024")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--decode", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    model = Q.load_any(a.ckpt)
    model.eval()
    base = {k: v.detach().clone() for k, v in model.state_dict().items()}
    res = []

    def run(label, model):
        for L in [int(x) for x in a.lens.split(",")]:
            ids = torch.randint(0, 256, (a.batch, L), device=Q.dev)
            cpu = ids.cpu()
            dt = timed(lambda: model(ids, ids_cpu=cpu, persistent_index=None),
                       a.reps)
            row = {"label": label, "phase": "prefill", "ctx": L, "ms": round(dt * 1e3, 2),
                   "bytes_s": round(a.batch * L / dt, 1)}
            res.append(row)
            print(json.dumps(row), flush=True)

        # decode: greedy bytes against a growing context, no cache
        ctx = torch.randint(0, 256, (1, a.ctx), device=Q.dev)
        cur = ctx

        def one_byte():
            nonlocal cur
            out = model(cur, ids_cpu=cur.cpu(), persistent_index=None)
            lg = out[0] if isinstance(out, tuple) else out
            nxt = lg[:, -1, :256].argmax(-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)

        dt = timed(lambda: [one_byte() for _ in range(1)], a.decode)
        row = {"label": label, "phase": "decode", "ctx": a.ctx,
               "ms_per_byte": round(dt * 1e3, 2),
               "bytes_s": round(1.0 / dt, 1)}
        res.append(row)
        print(json.dumps(row), flush=True)

    run("fp32", model)
    model.load_state_dict(base)
    round_(model, 7)
    run("4-bit-sim", model)
    model.load_state_dict(base)

    w = sum(p.numel() for p in model.parameters())
    row = {"stage": "params", "n": w, "fp32_mb": round(w * 4 / 2**20, 1),
           "int8_mb": round(w / 2**20, 1), "int4_mb": round(w * 0.5 / 2**20, 1)}
    res.append(row)
    print(json.dumps(row), flush=True)
    print(json.dumps({"stage": "gpu",
                      "peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)}),
          flush=True)

    if a.out:
        with open(a.out, "w") as f:
            json.dump({"ckpt": a.ckpt, "rows": res}, f, indent=1)


if __name__ == "__main__":
    main()
