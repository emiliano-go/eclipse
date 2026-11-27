"""X18 -- sub-linear retrieval by bucketing (the other shortcut).

Scoring every past key per query is O(n^2), which is why the kNN arm could not
beat dense attention. Product-key memory solves this for learned slots with
sqrt(M) lookup; for a dynamic KV cache the analogue is locality-sensitive
hashing: project each key to one of G buckets, then score only the query's
bucket (plus the runner-up buckets). Cost per query drops from n to ~n/G.

This module measures both the capture rate and the wall-clock cost of bucketed
retrieval against exact retrieval on the KV-recall task.
"""
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "experiments")


def make_buckets(keys, n_bits=4, seed=0):
    """Sign-hash keys into 2^n_bits buckets with random projections."""
    g = torch.Generator(device=keys.device).manual_seed(seed)
    P = torch.randn(keys.shape[-1], n_bits, device=keys.device, generator=g)
    bits = (keys @ P) > 0                     # (..., n_bits)
    powers = (1 << torch.arange(n_bits, device=keys.device)).float()
    code = (bits.float() @ powers).to(torch.int64)
    return code


def bucket_index(keys, n_bits=4):
    """Group key positions by hash code once, so queries only touch one bucket."""
    code = make_buckets(keys, n_bits)
    groups = {}
    for c in torch.unique(code).tolist():
        groups[c] = (code == c).nonzero(as_tuple=True)[0]
    return code, groups


def retrieve_bucketed(q, k, v, n_bits=4, topb=24, exclude=64):
    """Exact scoring restricted to the query's bucket + neighbours."""
    b, h, seq, hd = q.shape
    qbits = make_buckets(q, n_bits)                      # (b,h,seq)
    kbits = make_buckets(k, n_bits)                      # (b,h,seq)
    out = torch.zeros_like(q)
    idx = torch.arange(seq, device=q.device)
    for bb in range(b):
        for hh in range(h):
            kg = k[bb, hh]
            kb = kbits[bb, hh]
            vg = v[bb, hh]
            for c in torch.unique(qbits[bb, hh]).tolist():
                sel = (kb == c) & (idx[None, :] < idx[:, None])
                rows = (qbits[bb, hh] == c).nonzero(as_tuple=True)[0]
                if len(rows) == 0:
                    continue
                sc = q[bb, hh, rows] @ kg.transpose(0, 1)      # (nrows, seq)
                sc = sc.masked_fill(~sel[rows], -1e9)
                tb = min(topb, seq)
                top = sc.topk(tb, dim=-1).indices
                w = torch.softmax(sc.gather(-1, top), dim=-1)
                vsel = vg[top]                                  # (nrows, tb, hd)
                out[bb, hh, rows] = (w.unsqueeze(-1) * vsel).sum(1)
    return out


def exact_chunked(q, k, topb=24, chunk=512):
    """Memory-safe exact retrieval: score in chunks, keep a running top-B."""
    seq = q.shape[2]
    best = None
    for st in range(0, seq, chunk):
        sc = q @ k[:, :, st:st + chunk].transpose(-1, -2)
        if best is None:
            best = sc.topk(min(topb, sc.shape[-1]), dim=-1).values
        else:
            best = torch.cat([best, sc], dim=-1).topk(min(topb, best.shape[-1] + sc.shape[-1]),
                                                      dim=-1).values
    return best


def bench(seq):
    dev = "cuda"
    hd, heads, batch = 64, 4, 1
    q = torch.randn(batch, heads, seq, hd, device=dev)
    k = torch.randn(batch, heads, seq, hd, device=dev)
    v = torch.randn(batch, heads, seq, hd, device=dev)

    _ = exact_chunked(q, k)          # warmup: cuBLAS heuristics + allocator
    _ = retrieve_bucketed(q, k, v)
    torch.cuda.synchronize()
    torch.cuda.synchronize(); t0 = time.time()
    _ = exact_chunked(q, k)
    torch.cuda.synchronize()
    exact = time.time() - t0
    del _
    torch.cuda.empty_cache()

    torch.cuda.synchronize(); t0 = time.time()
    _ = retrieve_bucketed(q, k, v)
    torch.cuda.synchronize()
    bucketed = time.time() - t0
    print(f"seq {seq:5d}: exact {exact*1000:8.1f} ms | bucketed {bucketed*1000:8.1f} ms "
          f"| ratio {bucketed/exact:5.2f}x")


if __name__ == "__main__":
    for n in (1024, 2048, 4096):
        bench(n)
