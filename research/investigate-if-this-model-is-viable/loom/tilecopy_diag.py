"""Attention-probe diagnosis: does ANY head attend from query positions to
the source positions of an in-window 16-byte repeat?

Stream: val-text filler, a 16-byte random phrase planted twice at distance
16/24/33 (both occurrences inside the 128-byte window). At query row p (the
second occurrence), the byte needed to continue the copy sits at source
position p-d; an induction head puts mass exactly there.

Method: monkeypatch F.scaled_dot_product_attention for one forward of the
clean ckpt, capture (q, keys, vals, mask) per block/tile, recompute the
attention probabilities explicitly, map key columns back to absolute
positions (keys = [sinks | wbuf | current tile]), and report per (layer,
head): mean attention mass from copy rows onto (a) the 16-byte source block,
(b) the exact induction column p-16, (c) the sinks. Control: the same rows
on a no-repeat stream (second occurrence replaced by a DIFFERENT phrase).

Run: python tilecopy_diag.py [--ckpt /data/ornith-byte/loom8_v6_clean.pt]
"""
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v6 import Loom6, PersistentIndex  # noqa: E402

dev = "cuda"
SINKS = 4


def load_trainable(ckpt, kw_default=dict(levels=4, gdn2=True, use_index=True,
                                         exact_every=4, moe=True, zp=True)):
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    kw = ck.get("arm_kw") or kw_default
    m = Loom6(d=128, layers=8, **kw).to(dev)
    m.load_state_dict(ck["model"], strict=False)
    if hasattr(m, "gates") and "gates" in ck:
        for n, v in ck["gates"].items():
            if n in m.gates.names:
                m.gates.open_(n, value=v)
    m.eval()
    return m, ck


def make_probe_stream(va, phrase, d, other=None, src=64):
    """Repeat stream; if `other` given, the second occurrence is a different
    phrase (the no-repeat control)."""
    buf, i, n = [], 0, 0
    while n < 960:
        buf.append(torch.as_tensor(va[i % len(va)][0]))
        n += buf[-1].shape[0]
        i += 1
    s = torch.cat(buf)[:960].clone()
    s[src:src + 16] = phrase
    s[src + d:src + d + 16] = other if other is not None else phrase
    return s[None].to(dev)


def attn_probe(model, ids):
    """One forward with SDPA spied on; returns per-call (q, keys, mask)."""
    captured = []
    F_mod = torch.nn.functional
    orig = F_mod.scaled_dot_product_attention

    def spy(q, k, v, attn_mask=None, **kw):
        captured.append((q.detach(), k.detach(), attn_mask))
        return orig(q, k, v, attn_mask=attn_mask, **kw)

    zi = PersistentIndex(table_bits=18, d=128, device=dev)  # empty: probe the
    ids_cpu = ids.cpu()                                    # attention path only
    F_mod.scaled_dot_product_attention = spy
    try:
        with torch.no_grad():
            model(ids, ids_cpu=ids_cpu, persistent_index=zi)
    finally:
        F_mod.scaled_dot_product_attention = orig
    return captured


def mass_on_rows(captured, rows, layers, src_lo_fn, tile=64, heads=None):
    """Mean attention mass per (layer, head) from absolute query rows onto the
    key columns selected by src_lo_fn(p) -> (lo, hi) absolute-position range."""
    n_tiles = len(captured) // layers
    H = captured[0][0].shape[1]
    acc = np.zeros((layers, H))
    cnt = np.zeros((layers,))
    for ti in range(n_tiles):
        t0 = ti * tile
        for li in range(layers):
            q, keys, mask = captured[ti * layers + li]
            Tq = q.shape[2]
            K = keys.shape[2]
            probs = None
            for row in range(Tq):
                p = t0 + row
                if p not in rows:
                    continue
                if probs is None:
                    scores = (q.float() @ keys.float().transpose(-1, -2)) / (q.shape[-1] ** 0.5)
                    if mask is not None:
                        scores = scores.masked_fill(~mask, float("-inf"))
                    probs = torch.softmax(scores, dim=-1)      # (1,H,Tq,K)
                    W = K - SINKS - Tq
                    wstart = t0 - W if W > 0 else 0
                    cols = torch.tensor(
                        [-1] * SINKS + [wstart + j for j in range(max(0, W))]
                        + [t0 + j for j in range(Tq)], device=probs.device)
                lo, hi = src_lo_fn(p)
                m = (cols >= lo) & (cols <= hi)
                acc[li] += probs[0, :, row, m].sum(-1).float().cpu().numpy()
                cnt[li] += 1
    return acc / np.maximum(cnt, 1)[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom8_v6_clean.pt")
    a = ap.parse_args()
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    model, ck = load_trainable(a.ckpt)
    layers = len(model.blocks)

    gp = torch.Generator().manual_seed(1234)
    out = {"ckpt": a.ckpt, "trials": []}
    for d in (16, 24, 33):
        ph = torch.randint(1, 255, (16,), generator=gp)
        other = torch.randint(1, 255, (16,), generator=gp)
        q_rows = set(range(80 + d - 1, 95 + d - 1))   # rows predicting the copy

        s_rep = make_probe_stream(va, ph, d)
        cap_rep = attn_probe(model, s_rep)
        m_block = mass_on_rows(cap_rep, q_rows, layers,
                               lambda p, d=d: (p - d, p - 1))
        m_16 = mass_on_rows(cap_rep, q_rows, layers,
                            lambda p, d=d: (p - d, p - d))
        m_sink = mass_on_rows(cap_rep, q_rows, layers,
                               lambda p: (-2, -1))    # sink cols are labelled -1

        s_ctl = make_probe_stream(va, ph, d, other=other)
        cap_ctl = attn_probe(model, s_ctl)
        c_block = mass_on_rows(cap_ctl, q_rows, layers,
                               lambda p, d=d: (p - d, p - 1))

        out["trials"].append({
            "d": d,
            "mass_src_block": np.round(m_block, 4).tolist(),
            "mass_exact_col": np.round(m_16, 4).tolist(),
            "mass_sinks": np.round(m_sink, 4).tolist(),
            "control_mass_same_cols": np.round(c_block, 4).tolist(),
        })
        best = np.unravel_index(np.argmax(m_block), m_block.shape)
        print(json.dumps({
            "stage": "probe", "d": d,
            "max_src_block_mass_layer_head": [int(best[0]), int(best[1])],
            "max_val": round(float(m_block.max()), 4),
            "uniform_over_window": round(16 / 128, 4),
            "control_max": round(float(c_block.max()), 4),
        }), flush=True)

    # per-layer summary for the repeat case, averaged over trials
    blk = np.array([t["mass_src_block"] for t in out["trials"]])
    ctl = np.array([t["control_mass_same_cols"] for t in out["trials"]])
    print("\nper-layer mean mass on the 16-byte source block (repeat vs control):")
    for li in range(layers):
        print(f"  layer {li}: repeat {blk[:, li].mean():.4f}  "
              f"control {ctl[:, li].mean():.4f}")
    with open("tilecopy_diag_out.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"stage": "done"}), flush=True)


if __name__ == "__main__":
    main()
