"""One streaming pass, many retrieval questions.

The 4 KB plateau could be a policy artefact -- eviction, a single slot per cue,
an 8-byte cue -- or a property of the text. This separates them: one forward
pass with copy disabled, then every retrieval configuration is scored offline
against the same base distribution, so nothing but the retrieval changes.

Configurations: cue width 8 or 16; table 2^16, 2^20 or 2^22 slots; one or four
continuations per cue. Every one carries the backward-extent floor of 4 bytes,
which earlier runs showed to be worth more than all other features combined.

The gate is swept rather than fixed. A constant weight is miscalibrated by
band: where the base cross-entropy is already 0.28 the model is confident and
a 0.90 mixture actively hurts, which would make a capacity comparison read as
an artefact of the gate. Each band therefore reports both the gain at 0.90 and
the gain at its own best weight, and the best-weight figure is the ceiling of
what that configuration can retrieve -- fitted on the same rows, so it is
optimistic and is labelled as a ceiling rather than a result.

Block copying is measured on the largest configuration: how many consecutive
bytes a speculative decoder would accept before its first mismatch. That is a
throughput question, not a coverage question, and the output says so.

Usage:  python bench_sweep.py --total 131072 --out sweep.json
"""
import argparse
import json
import math
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402

RING = 192                      # the model's own reach; closer than this is not retrieval
MIN_BACK = 4                    # the precision floor
BACK_CAP = 16
G = 0.90                        # reference weight, also reported separately
GS = (0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.90, 0.95)
M64 = 1 << 64
MASK = M64 - 1

BANDS = ((192, 1024, "192-1K"), (1024, 4096, "1K-4K"),
         (4096, 16384, "4K-16K"), (16384, 1 << 30, "16K+"))

CONFIGS = [{"width": w, "slots_log2": c, "per_cue": s}
           for w in (8, 16)
           for c in (16, 20, 22)
           for s in (1, 4)]


def lae(a, b):
    """log(exp(a) + exp(b)) without overflow; math has no logaddexp."""
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = a if a > b else b
    return m + math.log1p(math.exp(-abs(a - b)))


def fold(seq):
    g = 0
    for b in seq:
        g = (g * 261 + (b + 1)) & MASK
    return g


def band_of(d):
    for lo, hi, name in BANDS:
        if lo <= d < hi:
            return name
    return None


def longest_document():
    """The longest BOS-delimited run: a real document, not a pile of files."""
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    runs, cur = [], []
    for i in range(len(va)):
        row = torch.as_tensor(va[i][0]).tolist()
        cur.extend(int(b) for b in row)
        if any(int(b) == 257 for b in row[1:]):
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    runs.sort(key=len, reverse=True)
    return runs[0]


class Tier:
    """slot = key mod 2**k, last write wins, up to `per` continuations per cue.

    Modelling eviction is the point: at 2**16 slots and 128 KiB of stream the
    load factor is 2, so the oldest entries -- exactly the distant ones -- are
    the ones overwritten.
    """

    def __init__(self, slots_log2, per):
        self.n = 1 << slots_log2
        self.per = per
        self.key = [None] * self.n
        self.pos = [None] * self.n

    def get(self, k):
        s = k % self.n
        return self.pos[s] if self.key[s] == k else None

    def add(self, k, p):
        s = k % self.n
        if self.key[s] != k:
            self.key[s] = k
            self.pos[s] = [p]
        else:
            lst = self.pos[s]
            lst.append(p)
            if len(lst) > self.per:
                del lst[0]


def base_rows(stream, model):
    """One pass, copy disabled: the base log-probs every config is scored on."""
    loop = FastLoop(model, 1, use_graph=True)
    rows = np.empty((len(stream) - 1, 260), dtype=np.float32)
    t0 = time.perf_counter()
    for i in range(len(stream) - 1):
        lp = loop.step([int(stream[i])], copy_on=False)
        rows[i] = lp[0].detach().float().cpu().numpy()
    return rows, time.perf_counter() - t0


def score(stream, rows, cfg, want_block=False):
    width, per = cfg["width"], cfg["per_cue"]
    idx = Tier(cfg["slots_log2"], per)
    n = len(stream)
    acc = {name: {"n": 0, "agree": 0, "ce_b": 0.0,
                  "ce_g": {g: 0.0 for g in GS}}
           for _, _, name in BANDS}
    hits = 0
    blocks = []
    log1p = {g: math.log1p(-g) for g in GS}
    logg = {g: math.log(g) for g in GS}

    for p in range(n - 1):
        if p + 1 >= width:
            key = fold(stream[p - width + 1:p + 1])
            occ = idx.get(key)
            if occ:
                q = None
                for cand in reversed(occ):
                    if p - cand >= RING:
                        q = cand
                        break
                if q is not None:
                    back = 0
                    while back < BACK_CAP and p - 1 - back >= 0 and q - 1 - back >= 0 \
                            and stream[p - 1 - back] == stream[q - 1 - back]:
                        back += 1
                    if back >= MIN_BACK:
                        band = band_of(p - q)
                        if band is not None:
                            tgt = stream[p + 1]
                            stored = stream[q + 1]
                            a = acc[band]
                            a["n"] += 1
                            hits += 1
                            lp_t = float(rows[p][tgt])
                            a["ce_b"] += -lp_t
                            if stored == tgt:
                                a["agree"] += 1
                                for g in GS:
                                    a["ce_g"][g] += -lae(log1p[g] + lp_t, logg[g])
                            else:
                                for g in GS:
                                    a["ce_g"][g] += -(log1p[g] + lp_t)
                            if want_block:
                                k = 0
                                while k < 64 and q + 1 + k < p \
                                        and stream[q + 1 + k] == stream[p + 1 + k]:
                                    k += 1
                                blocks.append(k)
            idx.add(key, p)

    out = {}
    total = 0.0
    for _, _, name in BANDS:
        a = acc[name]
        if not a["n"]:
            out[name] = {"n": 0}
            continue
        gains = {g: (a["ce_b"] - a["ce_g"][g]) / a["n"] for g in GS}
        bg = max(gains, key=gains.get)
        contrib = gains[bg] * a["n"] / (n - 1)
        total += contrib
        out[name] = {"n": a["n"], "share": round(a["n"] / (n - 1), 4),
                     "agree": round(a["agree"] / a["n"], 3),
                     "ce_base": round(a["ce_b"] / a["n"], 4),
                     "gain_g90": round(gains[G], 4),
                     "best_g": bg, "best_gain": round(gains[bg], 4),
                     "contrib_best": round(contrib, 5)}

    rec = {"cfg": cfg, "hit_share": round(hits / (n - 1), 4),
           "total_contrib_best": round(total, 5), "bands": out}
    if want_block:
        b = np.array(blocks) if blocks else np.zeros(1, dtype=np.int64)
        rec["block"] = {"n": int(b.size),
                        "mean_accept": round(float(b.mean()), 2),
                        "median_accept": int(np.median(b)),
                        "frac_ge_8": round(float((b >= 8).mean()), 3),
                        "frac_ge_16": round(float((b >= 16).mean()), 3),
                        "frac_ge_32": round(float((b >= 32).mean()), 3)}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=131072)
    ap.add_argument("--out", default=None)
    ap.add_argument("--rows", default=None, help="reuse a saved base pass")
    a = ap.parse_args()

    doc = longest_document()
    stream = doc[:a.total]
    print(json.dumps({"stage": "setup", "doc": len(doc), "stream": len(stream)}),
          flush=True)

    if a.rows:
        rows = np.load(a.rows)
        wall = 0.0
    else:
        model = load_model("/data/ornith-byte/loom8_v7.pt")
        rows, wall = base_rows(stream, model)
        if a.out:
            np.save(a.out.replace(".json", "_rows.npy"), rows)
    print(json.dumps({"stage": "base_pass", "rows": int(rows.shape[0]),
                      "seconds": round(wall, 1),
                      "ms_per_byte": round(wall * 1000 / max(1, rows.shape[0]), 3)}),
          flush=True)

    biggest = {"width": 16, "slots_log2": 22, "per_cue": 4}
    results = []
    for cfg in CONFIGS:
        t0 = time.perf_counter()
        rec = score(stream, rows, cfg, want_block=(cfg == biggest))
        rec["host_seconds"] = round(time.perf_counter() - t0, 1)
        results.append(rec)
        print(json.dumps({"stage": "cfg", **rec}), flush=True)

    best = max(results, key=lambda r: r["total_contrib_best"])
    far = {r["cfg"]["width"]: r["bands"].get("4K-16K", {}) for r in results
           if r["cfg"]["slots_log2"] == 22 and r["cfg"]["per_cue"] == 4}
    print(json.dumps({"stage": "summary",
                      "best": best["cfg"],
                      "best_contrib": best["total_contrib_best"],
                      "worst_contrib": min(r["total_contrib_best"] for r in results),
                      "far_band_at_max_capacity": far,
                      "block": next((r["block"] for r in results if "block" in r), None),
                      "reads": "if the 4 KB band dominates in every configuration, "
                               "the plateau is the text, not the table"}),
          flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
