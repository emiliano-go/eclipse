"""Exact-copy recall at length: does a byte stored D bytes back come back?

The 4 MiB benchmark proved LOOM can ingest and score a million tokens. It did
not prove that anything in that context can influence a later answer, because
the prefill discarded its state and this script's question needs a stream that
can be *asked* something.

So: one stream, several needles, one query each. A needle is 16 random
printable bytes whose 8-byte prefix occurs exactly once. Its key stores the 9th
byte. D bytes later the 8-byte prefix is repeated and the 9th byte is scored.
Distances are exact, not approximate: D = query_position - needle_key_position.

Three arms from ONE forward pass, because the base logits do not depend on the
index and the index does not depend on the logits:

  base    the parametric model alone. Its window is 192 bytes, so past that it
          has nothing to go on -- this is the "it is a sliding window" control.
  copy    base + ByteIndex + the trained CopyGate, at a given index capacity.
  hit     whether the index returned anything at all, which separates "the
          gate declined a correct retrieval" from "there was nothing to find".

Capacity is a variable on purpose. The serving default is 2^16 slots; a 4 MiB
stream writes ~4M keys, so at that size the default is 61 writers deep per slot
and the needle is gone before the query arrives. That is a property of the
table, not of the architecture, and it is measured rather than assumed.

The background is real val prose, cycled when the request exceeds the 557 KB
available. Cycling cannot manufacture a needle hit (the needle's 8-gram is
verified unique in the final stream), but it does mean the base arm is reading
familiar text.
"""
import argparse
import json
import math
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from copyfix2 import ByteIndex, mixed_lp_full  # noqa: E402
from loomloop_fast import load_model  # noqa: E402

dev = "cuda"
ALPHA = [b for b in range(33, 127) if b not in (34, 39, 92)]
SEP = b" and then the story goes on. "          # separator between queries


def background(va, total):
    """Real val bytes, concatenated, cycled only when the request exceeds them."""
    docs = [torch.as_tensor(va[i][0]).tolist() for i in range(len(va))]
    have = sum(len(d) for d in docs)
    out, i = [], 0
    while len(out) < total:
        out.extend(docs[i % len(docs)])
        i += 1
    return out[:total], have, -(-total // have)   # cycles over the available bytes


def align8(x):
    return (x + 7) // 8 * 8


def build(L, distances, va, seed, reps=1):
    """Stream with `reps` needle/query pairs per distance.

    One draw per distance cannot separate "the index kept it" from "the index
    kept it by luck": at 2^16 slots a 132 KB-old key survives about one time in
    seven, and a single hit there says nothing. Repeats turn it into a rate.

    The stream is a list of ints, not bytes: the dataset emits 256/257 (the
    end-of-text symbols the model was trained on) and folding those to 0 would
    put the stream off-distribution.
    """
    rng = random.Random(seed)
    bg, have, cycles = background(va, L)
    stream = list(bg)
    taken, needles = set(), []

    for D in sorted(distances):
        if D + 64 >= L:
            continue
        for _rep in range(reps):
            q = align8(len(stream) + 8)      # last byte of the query repeat
            need = q - 7 - len(stream)
            if need > 0:
                stream.extend((bg * (1 + need // len(bg)))[:need])
            hay = "".join(map(chr, stream))
            for _attempt in range(4000):
                n = bytes(rng.choice(ALPHA) for _ in range(16))
                if n not in taken and "".join(map(chr, n[:8])) not in hay:
                    break
            else:
                raise RuntimeError("could not build a unique needle")
            taken.add(n)
            p = q - 8 - D
            if p < 64:
                continue
            stream[p:p + 16] = list(n)
            stream[q - 7:q + 1] = list(n[:8])
            stream.extend(SEP)
            assert len(stream) == q + 1 + len(SEP), (len(stream), q)
            assert q % 8 == 0
            needles.append({"want_D": D, "q": q, "p": p, "needle": n,
                            "actual_D": q - (p + 8)})
    return stream, needles, have, cycles


def seg_store(bidx, keys, ids, lo, hi):
    """Store positions [max(lo,7), hi) in increasing order, one call.

    A byte can only be stored once ids[p+1] exists, and stream_hits never
    stores the last stream position. Ordering is preserved, and store() keeps
    the LAST writer per slot, so one call over a segment leaves the table in
    exactly the state a sub-chunk loop would have left it in.
    """
    hi = min(hi, ids.shape[1] - 1)
    p_lo = max(lo, 7)
    if hi <= p_lo:
        return
    bidx.store(keys[0, p_lo:hi], ids[0, p_lo + 1:hi + 1])


def index_pass(keys, ids, needles, bits):
    """Table state as of each query: stores strictly before it, then retrieve."""
    bidx = ByteIndex(table_bits=bits, device=dev)
    done = 0
    for rec in sorted(needles, key=lambda r: r["q"]):
        seg_store(bidx, keys, ids, done, rec["q"])
        done = rec["q"]
        nb, hit = bidx.retrieve(keys[0, rec["q"]:rec["q"] + 1])
        rec[f"nb@{bits}"] = int(nb[0])
        rec[f"hit@{bits}"] = float(hit[0, 0])
    seg_store(bidx, keys, ids, done, ids.shape[1] - 1)
    return bidx


def scan(model, ids, needles, w):
    """One windowed forward with carried state; keep only the query rows."""
    T = ids.shape[1]
    keys = model.pack_keys(ids) if model.use_index else None
    want = {rec["q"]: i for i, rec in enumerate(needles)}
    state, cap = {}, {}
    for x in range(0, T, w):
        kk = None if keys is None else keys[:, x:x + w]
        logits, _ = model(ids[:, x:x + w], keys=kk, state=state, state_out=state)
        for q, i in want.items():
            if x <= q < x + w:
                cap[i] = logits[0, q - x].float().clone()
        del logits
    return cap


def score(model, needles, cap, bits):
    rows = []
    for i, rec in enumerate(needles):
        logits = cap[i]
        tgt = rec["needle"][8]
        base_lp = F.log_softmax(logits, -1)
        p_base = math.exp(float(base_lp[tgt]))
        rank_base = int((base_lp > base_lp[tgt]).sum()) + 1
        out = {"D": rec["actual_D"], "target": tgt, "p_base": p_base,
               "rank_base": rank_base, "top1_base": bool(int(base_lp.argmax()) == tgt)}
        nb = rec.get(f"nb@{bits}", 0)
        hit = rec.get(f"hit@{bits}", 0.0)
        out["hit"] = bool(hit > 0)
        out["nb_correct"] = bool(hit > 0 and nb == tgt)
        if hit > 0:
            h = torch.tensor([[hit]], device=dev)
            g = model.copy_gate(base_lp[None], model.emb(torch.tensor([nb], device=dev)), h)
            lp = mixed_lp_full(logits[None], torch.tensor([nb], device=dev), h, g)[0]
            out["gate"] = round(float(g[0, 0]), 4)
        else:
            lp = base_lp
        p = math.exp(float(lp[tgt]))
        out["p_mix"] = p
        out["rank_mix"] = int((lp > lp[tgt]).sum()) + 1
        out["top1_mix"] = bool(int(lp.argmax()) == tgt)
        rows.append(out)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom8_v7.pt")
    ap.add_argument("--lengths", default="65536,262144,1048576,4194304")
    ap.add_argument("--distances", default="1536,4096,33792,132096,528384,2097152")
    ap.add_argument("--bits", default="16,20,22,23")
    ap.add_argument("--tile", type=int, default=2048)
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="/data/ornith-byte/targets/val-full",
                    help="train-full makes the background non-repeating, which "
                         "removes the cycling confound from the capacity column; "
                         "its cost is a memorising base arm, so read hit rates "
                         "from that run, not the base rank")
    a = ap.parse_args()

    va = TargetDataset(a.data, seq_len=1024)
    model = load_model(a.ckpt)
    model.tile = a.tile

    dists = [int(x) for x in a.distances.split(",")]
    bits = [int(x) for x in a.bits.split(",")]
    for L in [int(x) for x in a.lengths.split(",")]:
        stream, needles, have, cycles = build(L, dists, va, a.seed, a.reps)
        if not needles:
            print(json.dumps({"stage": "skip", "length": L}), flush=True)
            continue
        ids = torch.tensor([list(stream)], device=dev)
        T = ids.shape[1]
        pad = ids
        keys = model.pack_keys(pad) if model.use_index else None
        # The stream cycles 557 KB of val text, so a 4 MiB stream writes far
        # fewer DISTINCT keys than it has positions. Capacity pressure is
        # distinct keys per slot, not bytes per slot: reporting the count keeps
        # the capacity table honest, and it makes the measured cliff a lower
        # bound (a non-repeating 4 MiB would press harder).
        distinct = int(torch.unique(keys).numel()) if keys is not None else None
        # uniqueness of every cue in the FINAL stream: one occurrence at the
        # needle, one at the query. Anything else and a "hit" could be a
        # different passage's continuation.
        occ = {rec["actual_D"]:
               "".join(map(chr, stream)).count("".join(map(chr, rec["needle"][:8])))
               for rec in needles}

        with torch.no_grad():
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t0.record()
            cap = scan(model, ids, needles, a.window)
            t1.record()
            torch.cuda.synchronize()
            sec = t0.elapsed_time(t1) / 1000.0

            arms = {}
            for b in bits:
                for rec in needles:
                    rec.pop(f"nb@{b}", None)
                    rec.pop(f"hit@{b}", None)
                index_pass(keys, ids, needles, b)
                arms[b] = score(model, needles, cap, b)
            off = score(model, needles, cap, -1)

        def rates(rows):
            by = {}
            for r in rows:
                by.setdefault(r["D"], []).append(r)
            out = {}
            for D, rs in sorted(by.items()):
                n = len(rs)
                out[str(D)] = {
                    "n": n,
                    "hit_rate": round(sum(1 for r in rs if r["hit"]) / n, 3),
                    "nb_correct_rate": round(sum(1 for r in rs if r["nb_correct"]) / n, 3),
                    "top1_mix": round(sum(1 for r in rs if r["top1_mix"]) / n, 3),
                    "mean_p_mix": round(sum(r["p_mix"] for r in rs) / n, 4),
                    "mean_rank_mix": round(sum(r["rank_mix"] for r in rs) / n, 2),
                }
            return out

        print(json.dumps({
            "stage": "recall_at_length", "length": L, "stream": T,
            "available_bytes": have, "cycles": cycles,
            "prefill_sec": round(sec, 2),
            "ms_per_byte": round(1000 * sec / T, 4),
            "cue_occurrences": occ,
            "distinct_keys": distinct,
            "distances": [r["actual_D"] for r in needles],
            "base": [{k: off[i][k] for k in ("D", "p_base", "rank_base", "top1_base")}
                     for i in range(len(needles))],
            "arms": {str(b): arms[b] for b in bits},
            "rates": {str(b): rates(arms[b]) for b in bits},
        }), flush=True)


if __name__ == "__main__":
    main()
