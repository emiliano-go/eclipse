"""Does a 512-byte supertile reproduce the 64-byte model, and how fast is it?

Two stages, kept apart on purpose.

Stage A fixes everything except tensor shape: slow memory, expert pool, index
and bank are switched off, so what remains is embeddings, RoPE, the banded
attention, the MLP and the norm. If the larger tensor executes the same local
computation, the logits must agree to floating-point noise. This is the only
stage where exactness is even claimable, because every organ is causal in the
tile index and stage A removes them.

Stage B puts the organs back and coarsens only what cannot stay: the slow read
vector and the bank now advance once per 512 bytes instead of once per 64. That
is the one intentional behavioural change, and its cost in cross entropy is
reported separately rather than folded into a speed number.

The mask is the part that has to be right. v2.py:122 builds it as

    every sink  +  every carried key  +  causal within the tile

so the carried buffer is visible in full regardless of distance, and the window
therefore grows from 129 keys at a tile boundary to 192 at its last position.
A plain sliding 128 band would be a different model. The supertile mask below
reproduces the original rule exactly: all sinks, all carried, and in-block keys
from ``64*floor(i/64) - 128`` through ``i``.
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")

from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import load_model  # noqa: E402
import v2  # noqa: E402

CKPT = "/data/ornith-byte/loom8_v7.pt"
SUB = 64        # the original tile, which the mask aligns to
WIN = 128       # carried keys, = the window cap in v6.forward
SINKS = 4


def longest_document():
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    runs, cur = [], []
    for i in range(len(va)):
        row = torch.as_tensor(va[i][0]).tolist()
        if any(int(b) == 257 for b in row[1:]):
            cur.extend(int(b) for b in row)
            runs.append(cur)
            cur = []
        else:
            cur.extend(int(b) for b in row)
    if cur:
        runs.append(cur)
    runs.sort(key=len, reverse=True)
    return runs[0]


def band_mask(T, K, device, sinks=SINKS):
    """The original visibility rule, expressed over a T-wide query block.

    K = sinks + carried + T. Write q for a key's position relative to the start
    of the query block, so carried keys occupy [-bw, -1] and in-block keys
    [0, T-1]. The original applies exactly one rule to both: query i sees q in
    [64*floor(i/64) - 128, i]. Its carried buffer is the previous 128 keys and
    covers the low end of that range by construction, which is why the same
    bound is right for carried and in-block keys alike. Only the sinks are
    visible unconditionally.

    Applying the bound to the carried region is not optional: at byte 192 of a
    block the window starts at 64, and a buffer made unconditionally visible
    would wrongly expose 0..63 -- the error this function previously had.
    """
    fixed = K - T
    i = torch.arange(T, device=device)
    j = torch.arange(K, device=device)
    q = j - fixed                       # [-bw-sinks, T-1]; sinks come first
    a = SUB * (i // SUB)
    ok = (q[None, :] <= i[:, None]) & (q[None, :] >= (a[:, None] - WIN))
    vis = torch.where((j < sinks)[None, :], torch.ones_like(ok), ok)
    return vis[None, None]


_orig_mask = v2.LoomBlock._attn_mask


def patched_mask(self, T, K, device):
    if T <= SUB:
        return _orig_mask(self, T, K, device)
    key = ("band", T, K, str(device))
    m = type(self)._mask_cache.get(key)
    if m is None:
        m = band_mask(T, K, device, self.sinks)
        type(self)._mask_cache[key] = m
    return m


v2.LoomBlock._attn_mask = patched_mask


def ce_of(logits, ids):
    lp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    return float(-lp.gather(-1, ids[:, 1:].unsqueeze(-1)).mean())


def run(model, ids, pidx=None):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx)
    torch.cuda.synchronize()
    return logits, time.perf_counter() - t0, torch.cuda.max_memory_allocated() / 1e6


def restrict(model):
    """Strip every organ whose output depends on the tile index."""
    model.slow = None
    model.pool = None
    model.zp_w = None
    model.use_index = False
    for b in model.blocks:
        b.exact = False
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bytes", type=int, default=65536)
    ap.add_argument("--big", type=int, default=512)
    ap.add_argument("--stage_a", type=int, default=1024)
    args = ap.parse_args()

    doc = longest_document()
    print(f"doc {len(doc)} bytes", flush=True)
    model = load_model(CKPT)
    model.tile = SUB
    restrict(model)
    dev = next(model.parameters()).device

    out = {}

    # ---- Stage A: exact reproduction, organs off -------------------------
    nA = min(args.stage_a, len(doc))
    idsA = torch.tensor([doc[:nA]], dtype=torch.long, device=dev)
    model.tile = SUB
    la, ta, _ = run(model, idsA)
    model.tile = args.big
    lb, tb, _ = run(model, idsA)
    model.tile = SUB
    d = (la - lb).abs()
    out["stage_a"] = {
        "bytes": nA,
        "max_abs_diff": float(d.max()),
        "mean_abs_diff": float(d.mean()),
        "ce_64": round(ce_of(la, idsA), 6),
        "ce_512": round(ce_of(lb, idsA), 6),
        "sec_64": round(ta, 3),
        "sec_512": round(tb, 3),
        "exact": bool(float(d.max()) < 1e-3),
    }
    print(json.dumps(out["stage_a"]), flush=True)
    del la, lb, d
    torch.cuda.empty_cache()

    # ---- Stage B: organs on, slow+bank cadence coarsened ------------------
    # index stays off so that the store granularity is not a second variable;
    # it is measured separately in stage B2.
    del model
    torch.cuda.empty_cache()
    model = load_model(CKPT)
    model.use_index = False
    model.tile = SUB
    nB = min(args.bytes, (len(doc) // SUB) * SUB)
    idsB = torch.tensor([doc[:nB]], dtype=torch.long, device=dev)
    l64, t64, m64 = run(model, idsB)
    model.tile = args.big
    l512, t512, m512 = run(model, idsB)
    out["stage_b"] = {
        "bytes": nB,
        "ce_64": round(ce_of(l64, idsB), 6),
        "ce_512": round(ce_of(l512, idsB), 6),
        "d_ce": round(ce_of(l512, idsB) - ce_of(l64, idsB), 6),
        "sec_64": round(t64, 3),
        "sec_512": round(t512, 3),
        "speedup": round(t64 / t512, 2),
        "ms_per_byte_64": round(1000 * t64 / nB, 4),
        "ms_per_byte_512": round(1000 * t512 / nB, 4),
        "peak_mb_64": round(m64, 1),
        "peak_mb_512": round(m512, 1),
    }
    print(json.dumps(out["stage_b"]), flush=True)

    # projected long-context time at the measured rate
    if out["stage_b"]["ms_per_byte_512"] > 0:
        r = out["stage_b"]["ms_per_byte_512"]
        out["projection"] = {
            "1MiB_sec": round(1048576 * r / 1000, 1),
            "4MiB_sec": round(4194304 * r / 1000, 1),
        }
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
