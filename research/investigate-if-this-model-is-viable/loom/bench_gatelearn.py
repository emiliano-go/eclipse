"""Learn the gate from reliability instead of fitting a constant.

Every gate we have measured was a constant, or one constant per bucket. But the
gate has a textbook optimum: g* = max(0, (a - p_b)/(1 - p_b)), where a is the
probability the stored byte is right and p_b is the base probability of that
byte. The measured a varies 0.80 to 0.996 with match structure, so a gate that
knows the structure should beat any constant.

So a is the thing to learn, not g. Fit a tiny logistic model from causal
features (backward extent, distance, how many occurrences, whether they agree)
to the observed correctness, on half the stream, then score the other half.

Nothing here needs a teacher, a distillation step or a graft: a is a supervised
label we can generate for free by streaming text, and the gate stays 5 numbers.
"""
import json
import math
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402
from retriever import SeedIndex, candidates  # noqa: E402

FAR = 192
MIN_BACK = 4


def longest_document():
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    runs, cur = [], []
    for i in range(len(va)):
        row = [int(b) for b in torch.as_tensor(va[i][0]).tolist()]
        cur.extend(row)
        if any(b == 257 for b in row[1:]):
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return max(runs, key=len)


def collect(stream, want):
    """Causal per-position record: does the best far occurrence predict right?"""
    idx = SeedIndex()
    recs = []
    for p in range(len(stream) - 1):
        if len(recs) < want:
            cs = candidates(stream, p, idx, far=FAR, hops=0, limit=256,
                            min_back=MIN_BACK)
            if cs:
                best = cs[0]
                q, h = best["q"], best["hop"]
                off = q + h + 1
                assert off <= p, "future reference"          # causality guard
                nxt = [stream[c["q"] + c["hop"] + 1] for c in cs
                       if c["q"] + c["hop"] + 1 <= p]
                recs.append({
                    "p": p,
                    "target": stream[p + 1],
                    "stored": stream[off],
                    "back": best["back"],
                    "dist": best["dist"],
                    "slots": len(nxt),
                    "agree": int(len(set(nxt)) == 1 and len(nxt) > 1),
                    "share": nxt.count(stream[off]) / len(nxt),
                })
        idx.add_at(stream, p)
    return recs


def featurise(recs):
    X = np.ones((len(recs), 5), dtype=np.float64)
    for i, r in enumerate(recs):
        X[i, 1] = math.log2(1 + r["back"])
        X[i, 2] = math.log10(1 + r["dist"])
        X[i, 3] = math.log2(1 + r["slots"])
        X[i, 4] = r["agree"]
    return X


def fit_logistic(X, y, steps=3000, lr=0.5):
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        z = X @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        w -= lr * (X.T @ (p - y)) / len(y)
    return w


def ce(g, lp_t, lp_st, correct):
    """Cross-entropy of the mixed distribution at the true byte."""
    if g <= 0.0:
        return -lp_t
    g = min(g, 0.98)
    if correct:
        return -float(np.logaddexp(math.log1p(-g) + lp_t, math.log(g)))
    return -(math.log1p(-g) + lp_t)


def main():
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 32768
    stream = longest_document()[:total]
    recs = collect(stream, 99999)
    model = load_model("/data/ornith-byte/loom8_v7.pt")

    by_pos = {r["p"]: r for r in recs}
    loop = FastLoop(model, 1, use_graph=True)
    for i in range(len(stream) - 1):
        lp = loop.step([int(stream[i])], copy_on=False)[0]
        r = by_pos.get(i)
        if r is not None:
            r["lp_t"] = float(lp[r["target"]])
            r["lp_s"] = float(lp[r["stored"]])
            r["p_b"] = math.exp(r["lp_s"])
    keep = [r for r in recs if "lp_t" in r]
    half = len(keep) // 2
    tr, te = keep[:half], keep[half:]

    W = featurise(tr)
    y = np.array([1.0 if r["stored"] == r["target"] else 0.0 for r in tr])
    w = fit_logistic(W, y)

    def a_of(r):
        x = np.array([1.0, math.log2(1 + r["back"]), math.log10(1 + r["dist"]),
                      math.log2(1 + r["slots"]), r["agree"]])
        return float(1.0 / (1.0 + math.exp(-float(x @ w))))

    base = float(np.mean([-r["lp_t"] for r in te]))
    share = len(keep) / len(stream)

    arms = {}
    for name, gfun in (
        ("g_const_0.90", lambda r: 0.90),
        ("g_bucket", lambda r: 0.25 if r["back"] < 16 else
                               (0.85 if r["back"] < 64 else 0.95)),
        ("g_bayes_learned_a", lambda r: max(0.0, (a_of(r) - r["p_b"]) /
                                            max(1e-9, 1.0 - r["p_b"]))),
    ):
        vals = [ce(gfun(r), r["lp_t"], r["lp_s"], r["stored"] == r["target"])
                for r in te]
        m = float(np.mean(vals))
        arms[name] = {"ce": round(m, 4), "gain": round(base - m, 4),
                      "contribution": round((base - m) * share, 5)}

    agree_a = float(np.mean([a_of(r) for r in te if r["stored"] == r["target"]]))
    split_a = float(np.mean([a_of(r) for r in te if r["stored"] != r["target"]]))
    print(json.dumps({
        "stage": "gate_learned",
        "positions": len(keep), "share_of_stream": round(share, 4),
        "ce_base": round(base, 4),
        "reliability_model": {"weights": [round(float(x), 3) for x in w],
                              "a_when_correct": round(agree_a, 3),
                              "a_when_wrong": round(split_a, 3),
                              "train_agree": round(float(np.mean(y)), 3),
                              "test_agree": round(float(np.mean(
                                  [1.0 if r["stored"] == r["target"] else 0.0
                                   for r in te])), 3)},
        "arms": arms,
    }, indent=2))


if __name__ == "__main__":
    main()
