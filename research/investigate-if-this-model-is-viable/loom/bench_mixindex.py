"""Does an external byte index lower held-out cross-entropy, with no retraining?

The index is a cue-to-next-byte table built from training text alone: a window
of width bytes folded into an integer, mapped to the byte that followed the last
occurrence of that cue. Nothing in it comes from the model and the model is
never trained against it, so any gain measured here is a gain a serving stack
could take by wrapping an already-trained checkpoint.

At each held-out position the mixture is p_mix = (1-g)*p_model + g*onehot(stored)
at a gate g, so cross-entropy needs three numbers per position: the model's
probability on the true byte, the model's probability on the stored byte, and
whether the stored byte is the true one. One forward pass produces all three.

The comparison that decides the architecture is a, the fraction of hits where the
stored byte is the true byte, against p_b, the probability the model already
gave that byte. Where a <= p_b no mixing weight helps, and the question becomes
where in the distribution the inequality flips, which the confidence deciles
answer: that is the region a trained gate would have to find.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from textshards import PlainDataset  # noqa: E402
from byte_agent.shards import TargetDataset  # noqa: E402
from say import build  # noqa: E402

GS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)


def open_ds(path: str, seq_len: int = 1024):
    fmt = json.loads((Path(path) / "manifest.json").read_text()).get("format", "")
    cls = PlainDataset if fmt == "plain-symbols-v1" else TargetDataset
    return cls(path, seq_len=seq_len)


def cues(arr: np.ndarray, width: int) -> np.ndarray:
    """Fold every width-byte window of arr into a uint64, one shift per byte."""
    n = len(arr) - width + 1
    out = np.zeros(n, dtype=np.uint64)
    a = arr.astype(np.uint64)
    for k in range(width):
        out <<= np.uint64(8)
        out |= a[k : k + n]
    return out


def build_index(path: str, width: int, limit_mb: float):
    raw = np.fromfile(path, dtype=np.uint8, count=int(limit_mb * 2 ** 20))
    keys = cues(raw, width)
    vals = raw[width:].astype(np.uint8)
    # The last cue has no next byte, so it comes off before the two arrays are
    # reversed: reversing different lengths pairs every cue with the value of
    # the cue before it, which stores each cue's own last byte.
    keys = keys[: len(vals)]
    uniq, first, counts = np.unique(keys[::-1], return_index=True,
                                    return_counts=True)
    stored = vals[::-1][first]
    return {"keys": uniq, "stored": stored, "count": counts,
            "index_bytes": int(limit_mb * 2 ** 20), "width": width,
            "n_cues": int(len(uniq))}


def lookup(idx, arr: np.ndarray, width: int):
    """Stored byte, hit mask and count indexed by the cue's end position."""
    n = len(arr)
    stored = np.full(n, -1, dtype=np.int16)
    count = np.zeros(n, dtype=np.int32)
    if n < width:
        return stored, np.zeros(n, dtype=bool), count
    keys = cues(arr, width)
    pos = np.clip(np.searchsorted(idx["keys"], keys), 0, len(idx["keys"]) - 1)
    hit = (idx["keys"][pos] == keys) & (idx["stored"][pos] != 255)
    # A cue containing a control symbol is not a byte cue, so it counts as a
    # miss rather than a forced prediction.
    span = np.lib.stride_tricks.sliding_window_view(arr, width)
    hit &= (span < 256).all(axis=1)
    stored[width - 1 :] = np.where(hit, idx["stored"][pos].astype(np.int16), -1)
    count[width - 1 :] = idx["count"][pos]
    return stored, hit, count


@torch.no_grad()
def collect(model, ds, dev, n: int, idx, width: int, timing: dict):
    out = {k: [] for k in ("p_true", "p_stored", "stored", "count", "nxt")}
    wins = np.linspace(0, len(ds) - 1, min(n, len(ds)), dtype=int)
    for wi in wins:
        arr = np.asarray(ds[int(wi)][0])
        t0 = time.perf_counter()
        st, _hit, ct = lookup(idx, arr, width)
        timing["lookup_s"] += time.perf_counter() - t0
        keep = len(arr) - 1
        # Position t predicts arr[t+1]; st[t] is the stored byte for that.
        st_here = st[:keep]
        ids = torch.as_tensor(arr)[None].to(dev)
        raw = model(ids, ids_cpu=ids.cpu())
        lg = raw[0] if isinstance(raw, tuple) else raw
        prob = F.softmax(lg[0, :keep].float(), dim=-1)
        tgt = torch.as_tensor(arr[1:]).to(dev)
        out["p_true"].append(prob.gather(1, tgt[:, None])[:, 0].cpu().numpy())
        key = torch.as_tensor(np.where(st_here >= 0, st_here, 0).astype(np.int64))[:, None].to(dev)
        ps = prob.gather(1, key)[:, 0].cpu().numpy()
        out["p_stored"].append(np.where(st_here >= 0, ps, 0.0))
        out["stored"].append(st_here)
        out["count"].append(ct[:keep])
        out["nxt"].append(np.asarray(arr, dtype=np.int64)[1:])
        timing["positions"] += keep
        del raw, lg, prob
    return {k: np.concatenate(v) for k, v in out.items()}


def ce_at(g: float, mask: np.ndarray, p_true: np.ndarray,
          correct: np.ndarray) -> float:
    """CE over all positions when a weight of g is given to the stored byte
    inside mask. Positions outside mask keep their model probability."""
    p = p_true.copy()
    take = mask & correct
    miss = mask & ~correct
    p[take] = (1 - g) * p[take] + g
    p[miss] = (1 - g) * p[miss]
    return float(-np.log(np.maximum(p, 1e-12)).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/final_ts.pt")
    ap.add_argument("--data_dir", default="/data/ornith-byte/plain/val-ts")
    ap.add_argument("--train_txt", default="/data/ornith-byte/text/tinystories_v2_train.txt")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--index_mb", type=float, default=8.0)
    ap.add_argument("--save", default="")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    idx = build_index(a.train_txt, a.width, a.index_mb)
    build_s = time.perf_counter() - t0
    print("index %s: %.1f MB, %d distinct %d-gram cues, built in %.1f s"
          % (Path(a.train_txt).name, a.index_mb, idx["n_cues"], a.width, build_s))

    ds = open_ds(a.data_dir)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = build(ck, dev)
    print("model %s params %d"
          % (Path(a.ckpt).name, sum(p.numel() for p in model.parameters())))
    timing = {"lookup_s": 0.0, "positions": 0}
    d = collect(model, ds, dev, a.n, idx, a.width, timing)
    if a.save:
        np.savez(a.save, **d)
        print("saved arrays to %s.npz" % a.save)

    p_true, nxt, stored = d["p_true"], d["nxt"], d["stored"]
    hit = stored >= 0
    correct = hit & (stored == nxt)
    base_ce = float(-np.log(np.maximum(p_true, 1e-12)).mean())
    acc = float(correct.sum() / max(1, hit.sum()))
    p_b = float(d["p_stored"][hit].mean())
    print("positions %d  hits %d (%.2f%%)  base CE %.4f  lookup %.3f ms/byte"
          % (len(p_true), hit.sum(), 100 * hit.mean(), base_ce,
             1000 * timing["lookup_s"] / max(1, timing["positions"])))
    print("stored byte is the true byte on %.2f%% of hits (a=%.4f); the model "
          "already gave that byte p_b=%.4f" % (100 * acc, acc, p_b))
    print("Bayes gate g* = max(0,(a-p_b)/(1-p_b)) = %.4f"
          % max(0.0, (acc - p_b) / (1.0 - p_b)))
    print()

    print("where the index is reliable, and how often the cue repeats")
    for lo, hi, name in ((1, 1, "cue seen once"), (2, 3, "cue seen 2-3"),
                         (4, 9, "cue seen 4-9"), (10, 10 ** 9, "cue seen 10+")):
        m = hit & (d["count"] >= lo) & (d["count"] <= hi)
        if m.sum() > 0:
            print("  %-14s %7d hits  a=%.4f  p_b=%.4f"
                  % (name, m.sum(), float(correct[m].sum() / max(1, m.sum())),
                     float(d["p_stored"][m].mean())))
    print()

    print("  gate      CE   delta vs base")
    best = (base_ce, 0.0)
    for g in (0.0,) + GS[1:] + (1.0,):
        ce = ce_at(g, hit, p_true, correct)
        print("  %4.2f  %7.4f  %+8.4f" % (g, ce, ce - base_ce))
        if ce < best[0]:
            best = (ce, g)
    print("  best constant gate %.2f gives CE %.4f (%.2f%% %s)"
          % (best[1], best[0], 100 * abs(1 - best[0] / base_ce),
             "lower" if best[0] < base_ce else "higher"))
    print()

    # Where would a gate that saw the model's own confidence put its weight? The
    # deciles are over hit positions only, sorted by the probability the model
    # gave the true byte, so the low deciles are the model's blind spots.
    print("  confidence decile over hits:  n   a      p_b    best g   delta")
    order = np.argsort(p_true[hit])
    idxs = np.nonzero(hit)[0][order]
    chunks = np.array_split(idxs, 10)
    oracle_delta = 0.0
    for i, ch in enumerate(chunks):
        m = np.zeros(len(p_true), dtype=bool)
        m[ch] = True
        sub_a = float(correct[ch].sum() / max(1, len(ch)))
        sub_pb = float(d["p_stored"][ch].mean())
        row = []
        for g in GS:
            row.append((ce_at(g, m, p_true, correct), g))
        ce_g, g_best = min(row)
        base_sub = ce_at(0.0, m, p_true, correct)
        print("  decile %2d %5d  %.3f  %.3f   %4.2f  %+8.4f"
              % (i + 1, len(ch), sub_a, sub_pb, g_best, ce_g - base_sub))
        # ce_at already returns the mean over all positions, so the difference
        # from the base is that decile's contribution to held-out CE as it
        # stands. Scaling it by the decile's share of the hits double-counts.
        oracle_delta += ce_g - base_sub
    print()
    print("a gate that knew the model's confidence per decile would move held-out "
          "CE by %+.4f nats/byte" % oracle_delta)


if __name__ == "__main__":
    main()
