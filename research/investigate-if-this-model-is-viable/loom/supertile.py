"""Does a wider query block reproduce the 64-byte reference, and what does it cost?

Three checks, kept apart because they answer different questions.

A. Exactness. Slow memory, pool, index and bank off, so what remains is
   embeddings, RoPE, banded attention, the MLP and the norm. If a wide block
   runs the same local computation, its logits must match the 64-byte arm to
   floating-point noise. This is the only place exactness is claimable, because
   every organ advances on the tile clock and A removes them.

B. Causality. Changing a byte must not move any earlier logit. A band mask that
   is wrong backwards would leak the future and flatter the loss, so this is
   checked at both block widths rather than assumed.

C. Cost and speed. Warmups first, then several runs with the tile order rotated
   inside every repetition, and medians reported. A single cold pair orders the
   two arms and lets allocation and kernel selection bias the ratio; a median of
   rotated matched pairs does not. The 64-byte arm is measured in this same run,
   never against a stored baseline.

The visibility rule lives in v2.LoomBlock._attn_mask, not here: a runner that
loads Loom7 and sets model.tile without importing this file gets the same mask.
"""
import argparse
import json
import statistics
import sys
import time

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")

from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import load_model  # noqa: E402
from v2 import TILE  # noqa: E402

CKPT = "/data/ornith-byte/loom8_v7.pt"
SUB = TILE      # the reference tile width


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


def ce_of(logits, ids):
    lp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    return float(-lp.gather(-1, ids[:, 1:].unsqueeze(-1)).mean())


def ce_terms(logits, ids):
    """Per-byte loss, so two arms can be compared as a paired difference.

    Two arms scoring the same bytes share almost all of their variance, so the
    standard error of the difference comes from the per-byte spread, not from
    the spread of two independent means. Without this a 1e-3 change cannot be
    separated from stream noise.
    """
    lp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    return -lp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1).squeeze(0)


def once(model, ids, pidx=None):
    """One forward, with its own peak-memory accounting."""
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


def sweep(model, ids, tiles, reps, warmup, consume=None, keep_first=False):
    """Every tile width in one pass, order rotated per repetition.

    Rotation removes the advantage of going first: whichever width leads has a
    cold allocator, whichever follows reuses blocks. Over an even number of
    repetitions each width leads half the time.

    `consume(tile, logits)` is called on a width's first measurement and the
    logits are then dropped. Holding every width's logits instead would add
    68 MB each to the peak and turn a measurement of the model into a
    measurement of this harness.
    """
    for t in tiles:
        model.tile = t
        for _ in range(warmup):
            with torch.no_grad():
                model(ids, ids_cpu=ids.cpu())
    torch.cuda.synchronize()
    times = {t: [] for t in tiles}
    peaks = {t: [] for t in tiles}
    kept = {}
    for r in range(reps):
        for t in tiles[r % len(tiles):] + tiles[:r % len(tiles)]:
            model.tile = t
            lg, dt, peak = once(model, ids)
            times[t].append(dt)
            peaks[t].append(peak)
            if consume is not None:
                consume(t, lg)
            elif keep_first and t not in kept:
                kept[t] = lg
            del lg
    return kept, times, peaks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bytes", type=int, default=65536)
    ap.add_argument("--tiles", default="64,256,512,1024")
    ap.add_argument("--stage_a", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--causal_bytes", type=int, default=1024)
    args = ap.parse_args()
    tiles = [int(t) for t in args.tiles.split(",")]

    doc = longest_document()
    print(f"doc {len(doc)} bytes; tiles {tiles}", flush=True)
    dev = torch.device("cuda")
    out = {"doc_bytes": len(doc), "tiles": tiles, "reps": args.reps}

    # ---- A: exactness against the 64-byte reference ----------------------
    nA = min(args.stage_a, len(doc))
    idsA = torch.tensor([doc[:nA]], dtype=torch.long, device=dev)
    model = restrict(load_model(CKPT))
    lgs, times, peaks = sweep(model, idsA, tiles, reps=1, warmup=0, keep_first=True)
    ref = lgs[SUB]
    ce_ref = ce_of(ref, idsA)
    out["exactness"] = {"bytes": nA, "ce_64": round(ce_ref, 6), "arms": {}}
    for t in tiles:
        if t == SUB:
            continue
        d = (ref - lgs[t]).abs()
        out["exactness"]["arms"][str(t)] = {
            "max_abs_diff": float(d.max()),
            "mean_abs_diff": float(d.mean()),
            "ce": round(ce_of(lgs[t], idsA), 6),
            "exact": bool(float(d.max()) < 1e-3),
            "sec": round(times[t][0], 3),
        }
    print(json.dumps(out["exactness"]), flush=True)
    del lgs, ref, model
    torch.cuda.empty_cache()

    # ---- B: causality, at every width -----------------------------------
    nQ = min(args.causal_bytes, len(doc))
    idsQ = torch.tensor([doc[:nQ]], dtype=torch.long, device=dev)
    model = restrict(load_model(CKPT))
    out["causality"] = {"bytes": nQ, "arms": {}}
    for t in tiles:
        if t == SUB or nQ % t:
            continue
        model.tile = t
        base, _, _ = once(model, idsQ)
        worst = 0.0
        for q in (255, 511, 767):
            if q >= nQ:
                continue
            alt = idsQ.clone()
            alt[0, q] = (int(alt[0, q]) + 1) % 256
            pert, _, _ = once(model, alt)
            worst = max(worst, float((base[:, :q] - pert[:, :q]).abs().max()))
        out["causality"]["arms"][str(t)] = {"max_prefix_diff": worst,
                                            "causal": bool(worst == 0.0)}
    print(json.dumps(out["causality"]), flush=True)
    del model
    torch.cuda.empty_cache()

    # ---- C: organs on, cost and speed -----------------------------------
    # index stays off: its store granularity is checked for exactness in
    # check_v6store.py, and mixing a changed index into a cadence measurement
    # would confound two effects.
    model = load_model(CKPT)
    model.use_index = False
    nB = min(args.bytes, (len(doc) // SUB) * SUB)
    idsB = torch.tensor([doc[:nB]], dtype=torch.long, device=dev)
    ce, terms = {}, {}

    def consume(t, lg):
        if t in ce:
            return
        ce[t] = ce_of(lg, idsB)
        terms[t] = ce_terms(lg, idsB)

    _, times, peaks = sweep(model, idsB, tiles, args.reps, args.warmup,
                            consume=consume)
    med = {t: statistics.median(times[t]) for t in tiles}
    out["cost"] = {"bytes": nB, "arms": {}}
    for t in tiles:
        d = (terms[t] - terms[SUB]).double()
        se = float(d.std(unbiased=True)) / (d.numel() ** 0.5)
        mean = float(d.mean())
        out["cost"]["arms"][str(t)] = {
            "ce": round(ce[t], 6),
            "sec_median": round(med[t], 3),
            "sec_all": [round(x, 3) for x in times[t]],
            "ms_per_byte": round(1000 * med[t] / nB, 4),
            "peak_mb": round(max(peaks[t]), 1),
            "speedup_vs_64": round(med[SUB] / med[t], 2),
            "d_ce_vs_64": round(ce[t] - ce[SUB], 6),
            "d_ce_paired": round(mean, 6),
            "d_ce_se": round(se, 6),
            "d_ce_t": round(mean / se, 2) if se > 0 else None,
        }
    print(json.dumps(out["cost"]), flush=True)

    out["projection"] = {}
    for t in tiles:
        r = 1000 * med[t] / nB
        out["projection"][str(t)] = {"1MiB_sec": round(1048576 * r / 1000, 1),
                                     "4MiB_sec": round(4194304 * r / 1000, 1),
                                     "4MiB_min": round(4194304 * r / 60000, 2)}
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
