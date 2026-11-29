"""Hand the internal memory the correct slot and ask what the read path can do with it.

bench_qa measured 0/32 for the model's own persistent index while the external
table scored 32/32, and probe_gategrad showed why nothing was learned: at
T = tile the cross-tile state is written after the last tile and read at the
next, so three of five organ gates never received a gradient. That leaves the
failure unattributed between two very different causes:

  addressing   the query never lands on the slot that holds the passage
  value        the slot does not hold the passage in a form any reader could
               decode, however it is addressed

This probe separates them by bypassing addressing. The index is filled by reading
a document through the model, the summary stored for the tile that contains a
planted fact is captured, and then retrieve() is replaced by a stub that returns
that exact summary with seen=1. The row given to the model holds only the
question, so the fact cannot come from the context.

Measured as a likelihood margin, not as generated digits. A first version of this
probe decoded greedily and every arm scored zero, including the arm that puts the
fact sentence directly in the window: the base checkpoint is a language model and
does not answer questions, so a zero from generation says nothing about memory.
Each arm therefore scores the true code against one distractor code as a
continuation of the window, and reports the fraction where the truth wins and the
mean log-probability margin.

Arms:

  near_context  the fact sentence is placed in the window. The truth must win, or
                the reader cannot use a passage it can see and no index result is
                interpretable.
  own           the real index and the real query. What bench_qa measured.
  bypass        the captured summary forced in with seen=1. Addressing removed.
  bypass_zero   a zero summary forced in with seen=1. Controls for the injection
                path: if bypass and bypass_zero agree, the value carried nothing.

What the value is, measured rather than assumed: store() is called once per
tile-sized stretch with TILE-7 rows that were verified identical, so one
mean-pooled hidden state stands for each 64-byte stretch and is broadcast to its
57 keys. The six digits are six of those 64 positions, about nine percent of the
vector's mass. A null result here says the value format is the defect and the fix
is per-position values, which is what a suffix array stores for free.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from loomloop_fast import load_model  # noqa: E402,F401
from v6 import PersistentIndex  # noqa: E402
from bench_reason import build, load_any  # noqa: E402

dev = "cuda"
# A chunk that is a multiple of the model's tile keeps the per-tile value path,
# which is the one a real prefill takes.
CHUNK = 4096


class Forced:
    """Stand-in index: every query returns the same summary, always a hit."""

    def __init__(self, vec: torch.Tensor):
        self.vec = vec
        self.d = vec.shape[-1]
        self.read_only = True

    def retrieve(self, keys):
        n = keys.shape[0]
        return self.vec.expand(n, self.d).contiguous(), torch.ones(
            n, 1, device=keys.device)

    def store(self, keys, snaps):
        return


def score(model, window: bytes, question: bytes, cands: list, pi,
          nbytes: int = 6) -> np.ndarray:
    """Teacher-forced log probability of each candidate after the question."""
    rows = [window + b" " + question + b" " + c for c in cands]
    L = max(len(r) for r in rows)
    buf = np.full((len(rows), L), 32, dtype=np.uint8)
    for i, r in enumerate(rows):
        buf[i, L - len(r):] = np.frombuffer(r, dtype=np.uint8)
    ids = torch.as_tensor(buf.astype(np.int64)).to(dev)
    with torch.no_grad():
        out = model(ids, ids_cpu=ids.cpu(), persistent_index=pi)
    lg = out[0] if isinstance(out, tuple) else out
    lp = torch.log_softmax(lg[:, -1 - nbytes:-1, :].float(), -1)
    pick = torch.as_tensor(np.array([[b for b in c] for c in cands])).to(lp.device)
    idx = torch.arange(len(cands), device=lp.device)
    tot = torch.zeros(len(cands), device=lp.device)
    for j in range(nbytes):
        tot += lp[idx, j, pick[:, j]]
    return tot.cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=128 * 1024)
    ap.add_argument("--facts", type=int, default=8)
    ap.add_argument("--digits", type=int, default=6)
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/final_ts.pt")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    doc, planted = build(a.total, a.facts, a.digits)
    model = load_any(a.ckpt)
    tile = int(getattr(model, "tile", 64))
    d = int(model.emb.weight.shape[1])
    pi = PersistentIndex(table_bits=18, d=d, device=dev)
    print(json.dumps({"stage": "doc", "bytes": len(doc), "facts": len(planted),
                      "tile": tile}), flush=True)

    # Fill one chunk per call and keep every summary the call stored, tagged with
    # the tile it belongs to.
    calls = []
    orig = pi.store

    def capture(keys, snaps):
        calls.append(snaps.detach().clone())
        orig(keys, snaps)

    pi.store = capture
    spans = []
    with torch.no_grad():
        for lo in range(0, len(doc) - CHUNK + 1, CHUNK):
            calls.clear()
            ids = torch.as_tensor(
                np.frombuffer(doc[lo:lo + CHUNK], dtype=np.uint8)[None].astype(np.int64)
            ).to(dev)
            model(ids, ids_cpu=ids.cpu(), persistent_index=pi)
            for ci, snaps in enumerate(calls):
                start = lo + ci * tile
                spans.append((start, start + tile, snaps))
    pi.store = orig

    def summary_at(at: int):
        for lo, hi, snaps in spans:
            j = at - lo
            if 0 <= j < hi - lo and j >= 7:
                return snaps[j - 7]
        return None

    # Whether the rows stored for one stretch differ at all: this is the value
    # format claim, measured rather than assumed.
    vf = {}
    if spans and spans[0][2].shape[0] > 1:
        s = spans[0][2]
        vf = {"rows_per_tile": int(s.shape[0]),
              "max_row_divergence": round(float((s - s[0]).abs().max()), 9),
              "note": "one mean per tile-sized stretch, broadcast to its keys"}
    print(json.dumps({"stage": "fill", "index_in_model": bool(spans),
                      "stored_calls": len(spans),
                      "captured": sum(1 for p in planted
                                      if summary_at(p["at"]) is not None),
                      "value_format": vf}), flush=True)

    all_codes = [p["code"] for p in planted]
    acc = {}
    for i, p in enumerate(planted):
        q = p["q"]
        distractor = all_codes[(i + 1) % len(all_codes)]
        cands = [p["code"], distractor]
        fact_s = (b"The station at %s logged calibration token %s when the "
                  b"survey closed.\n" % (p["name"], p["code"]))
        vec = summary_at(p["at"])
        arms = {
            "near_context": (fact_s, None),
            "own": (b"", pi),
        }
        if vec is not None:
            arms["bypass"] = (b"", Forced(vec))
            arms["bypass_zero"] = (b"", Forced(torch.zeros_like(vec)))
        for k, (win, idx) in arms.items():
            sc = score(model, win, q, cands, idx, a.digits)
            acc.setdefault(k, []).append((sc[0], float(sc[0] - sc[1])))

    for k, v in acc.items():
        prefs = sum(1 for s, _ in v if s > 0)
        print(json.dumps({"stage": "arm", "arm": k, "n": len(v),
                          "truth_preferred_frac": round(prefs / len(v), 4),
                          "mean_margin": round(float(np.mean([m for _, m in v])), 4),
                          "median_margin": round(float(np.median([m for _, m in v])), 4)}),
              flush=True)

    if a.out:
        with open(a.out, "w") as f:
            json.dump({"tile": tile, "value_format": vf,
                       "margins": {k: [m for _, m in v] for k, v in acc.items()}},
                      f, indent=2)


if __name__ == "__main__":
    main()
