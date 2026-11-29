"""Does thinking help if thinking means reading more of the earlier document?

Looped depth failed outright: 0.3343 -> 5.2294 -> NaN -> 7.7498 nats, because the
checkpoint was trained for exactly one pass. So the untrained form of thinking
has to spend its compute on *evidence* rather than on depth.

The evidence is already in the index and is currently discarded. Each 8-gram cue
has a history of continuations; the copy gate only ever looks at the most recent
one. Consulting the whole history is exactly what Unlimiformer (2305.01625) does
with a kNN index over all prior positions, and what kNN-LM (Khandelwal 2020) does
with k neighbours. Here the cue is exact, so the "neighbours" are the other
occurrences of the same bytes -- which are, by construction, earlier pages.

Protocol note that matters: only ONE forward pass needs the GPU. The base
distribution at every position is captured with copy disabled, and every mixture
below is host arithmetic on that pass. K (how much history to consult) and the
mixing weight are fitted on the FIRST half of the stream and then reported on the
SECOND half. Fitting and evaluating on the same bytes would pick whichever K
looks best by accident, which is the mistake this whole session keeps finding.
"""
import argparse
import json
import sys
import time

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from bench_indexvalue import WINDOW, LastWriter, fold, prose  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402

KMAX = 8
G_GRID = [round(0.1 * i, 2) for i in range(1, 10)]


def history(stream, n=8, stop=None):
    """For each position: the continuations every past occurrence of this cue gave.

    Keyed exactly as the model keys (fold, int64 wrap). `stop` bounds the number
    of most recent occurrences kept, which is the "how much earlier evidence do
    we consult" knob.
    """
    hist = {}
    out = [None] * len(stream)
    for p in range(len(stream)):
        if p + 1 < n:
            continue
        key = fold(stream[p - n + 1:p + 1])
        prev = hist.get(key)
        if prev:
            out[p] = list(prev)
        if p + 1 < len(stream):
            lst = hist.setdefault(key, [])
            lst.append(stream[p + 1])
            if len(lst) > KMAX:
                del lst[0]
    return out


def vote(entries, k):
    """q(y) over the last k continuations of this cue, and the far-most distance."""
    tail = entries[-k:]
    counts = {}
    for b in tail:
        counts[b] = counts.get(b, 0) + 1
    tot = float(sum(counts.values()))
    return {b: c / tot for b, c in counts.items()}, tot


def ce_at(base_lp, target, q, g):
    """-log((1-g)p_base + g q) at the true byte, exact log space."""
    pb = float(torch.exp(base_lp[target]))
    p = (1.0 - g) * pb + g * q.get(target, 0.0)
    return -float(torch.log(torch.tensor(max(p, 1e-12))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=49152)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    stream = prose(a.total)
    hist = history(stream)
    have = [p for p in range(len(stream) - 1) if hist[p]]
    print(json.dumps({"stage": "setup", "bytes": len(stream),
                      "positions_with_history": len(have),
                      "share": round(len(have) / max(1, len(stream) - 1), 4),
                      "mean_occurrences": round(
                          sum(len(hist[p]) for p in have) / max(1, len(have)), 3)}),
          flush=True)

    # One pass, copy disabled: the base distribution the mixture starts from.
    model = load_model("/data/ornith-byte/loom8_v7.pt")
    loop = FastLoop(model, 1, use_graph=True)
    base = {}
    t0 = time.perf_counter()
    for p in range(len(stream) - 1):
        lp = loop.step([int(stream[p])], copy_on=False)
        if hist[p]:
            base[p] = lp[0].detach().to("cpu").clone()
    wall = time.perf_counter() - t0
    print(json.dumps({"stage": "base", "kept": len(base),
                      "ms_per_byte": round(wall * 1000 / len(stream), 3)}),
          flush=True)

    half = len(stream) // 2
    fit = [p for p in have if p < half]
    test = [p for p in have if p >= half]

    def mean_ce(ps, k, g):
        acc = 0.0
        for p in ps:
            q, _ = vote(hist[p], k)
            acc += ce_at(base[p], int(stream[p + 1]), q, g)
        return acc / max(1, len(ps))

    # Fit K and g on the first half only.
    best = None
    grid = []
    for k in (1, 2, 4, 8):
        for g in G_GRID:
            c = mean_ce(fit, k, g)
            grid.append({"k": k, "g": g, "fit_ce": round(c, 4)})
            if best is None or c < best[2]:
                best = (k, g, c)
    k_best, g_best, _ = best

    # Report on the untouched second half.
    rows = []
    for k in (1, 2, 4, 8):
        for g in (0.0, g_best):
            rows.append({"k": k, "g": g,
                         "test_ce": round(mean_ce(test, k, g), 4)})
    floor = mean_ce(test, 1, 0.0)
    single = mean_ce(test, 1, g_best)
    multi = mean_ce(test, k_best, g_best)

    result = {
        "stage": "vote",
        "bytes": len(stream),
        "fitted_on_first_half": {"k": k_best, "g": g_best},
        "test": {
            "copy_off_floor": round(floor, 4),
            "single_cue_best_g": round(single, 4),
            "multi_cue_best_k": round(multi, 4),
            "gain_from_extra_evidence": round(single - multi, 4),
        },
        "rows": rows,
        "reads": ("positive gain_from_extra_evidence means consulting the cue's "
                  "earlier occurrences beats trusting only the most recent one; "
                  "that is thinking bought with evidence instead of depth"),
    }
    print(json.dumps(result), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"result": result, "grid": grid}, f, indent=2)


if __name__ == "__main__":
    main()
