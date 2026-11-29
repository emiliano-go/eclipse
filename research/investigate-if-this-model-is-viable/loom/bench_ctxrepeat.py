"""How much of a long document can an exact index read back out of itself?

A context window that is served by an exact cue table is limited by one number:
the fraction of positions whose last width bytes already occurred earlier in the
same document, and how far back that occurrence was. Where it holds, the byte is
retrievable by lookup with no model work at all, which is the claim that context
can be large without being expensive. Where it does not hold the index has
nothing to offer and the model has to know the answer on its own.

This builds the table from the first three quarters of a file and scores the last
quarter, so the measure is repetition across a boundary rather than a position
matching itself. Distance is reported because a match from three bytes back is
already inside the model's own attention window and buys nothing, while a match
from three megabytes back is what "long context" would have to mean.
"""
from __future__ import annotations

import argparse

import numpy as np

W = 8


def cues(arr: np.ndarray, width: int) -> np.ndarray:
    n = len(arr) - width + 1
    out = np.zeros(n, dtype=np.uint64)
    a = arr.astype(np.uint64)
    for k in range(width):
        out <<= np.uint64(8)
        out |= a[k : k + n]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", nargs="+", required=True)
    ap.add_argument("--mb", type=float, default=8.0)
    ap.add_argument("--width", type=int, default=W)
    a = ap.parse_args()
    w = a.width

    for path in a.file:
        raw = np.fromfile(path, dtype=np.uint8, count=int(a.mb * 2 ** 20))
        cut = int(len(raw) * 0.75)
        prefix, tail = raw[:cut], raw[cut:]
        keys = cues(prefix, w)
        vals = prefix[w:][: len(keys)]
        keys = keys[: len(vals)]
        # Last occurrence of each cue in the prefix, with the position it sat at.
        rev_k = keys[::-1]
        uniq, first, counts = np.unique(rev_k, return_index=True,
                                        return_counts=True)
        m = len(keys)
        stored = vals[::-1][first]
        at = m - 1 - first

        q = cues(tail, w)[: len(tail) - w]
        pos = np.clip(np.searchsorted(uniq, q), 0, len(uniq) - 1)
        hit = uniq[pos] == q
        hit &= (np.lib.stride_tricks.sliding_window_view(tail, w)[: len(q)] < 256).all(axis=1)
        if hit.sum() == 0:
            print("%s: no hits" % path)
            continue
        right = hit & (stored[pos] == tail[w:][: len(q)])
        acc = right.sum() / hit.sum()
        dist = (cut + np.arange(len(q)))[hit] - at[pos][hit]
        qpos = "%.2f%%" % (100 * hit.mean())
        print("%-46s %.1f MB  fires %.2f%%  correct on hits %.4f  "
              "distance median %.0f B, 90th %.0f B, max %.0f B"
              % (path.split("/")[-1], a.mb, 100 * hit.mean(), acc,
                 np.median(dist), np.percentile(dist, 90), dist.max()))
        # Whether accuracy holds up as the match gets further away is the whole
        # question: a window that decays with distance still pays for context.
        got = right[hit]
        for lo, hi, name in ((0, 4 * 1024, "under 4 KB"),
                             (4 * 1024, 64 * 1024, "4 KB to 64 KB"),
                             (64 * 1024, 1024 * 1024, "64 KB to 1 MB"),
                             (1024 * 1024, 1 << 62, "over 1 MB")):
            m = (dist >= lo) & (dist < hi)
            if m.sum() > 100:
                print("      %-16s %8d hits  correct %.4f"
                      % (name, m.sum(), float(got[m].mean())))

    # What the number means for one megabyte of context, which is the size the
    # project is aiming at: a position is recallable by lookup only when its cue
    # recurs, so the fraction above is the ceiling on that route.


if __name__ == "__main__":
    main()
