"""Does causal span retrieval beat the shipped single-slot copy gate?

The previous attempt bucketed by match length walked forward from the query,
which already contains the answer, so its agreement numbers were circular and
its +1.044 nat bucket was an artefact. This measures only features that exist
before stream[p + 1] is predicted: distance, backward extent, occurrence count,
and agreement between occurrences.

Four arms, each adding one mechanism, fitted on the first half of the stream and
scored on the second:

  A  single most recent occurrence, one gate weight    -- shipped behaviour
  B  four slots, vote over their proposed bytes        -- multi-slot cues
  C  B with the gate fitted per backward-extent bucket -- length as confidence
  D  C with cues taken up to two bytes earlier         -- the hop

One forward pass with copy disabled gives the base distribution; every arm is
then arithmetic on that pass, so the whole comparison costs one GPU run.
"""

import argparse
import json
import math
import sys
import time

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402
from retriever import collect  # noqa: E402

FAR = 4096
G_GRID = [round(0.05 * i, 2) for i in range(1, 20)]


def _lae(a, b):
    """log(exp(a) + exp(b)) without overflow; math has no logaddexp."""
    m = a if a > b else b
    if m == -math.inf:
        return m
    return m + math.log1p(math.exp(-abs(a - b)))


def longest_document():
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    runs, cur = [], []
    for i in range(len(va)):
        row = torch.as_tensor(va[i][0]).tolist()
        has_bos = any(int(b) == 257 for b in row[1:])
        cur.extend(int(b) for b in row)
        if has_bos:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    runs.sort(key=len, reverse=True)
    return runs[0]


def bucket(back):
    if back < 8:
        return "4-8"
    if back < 16:
        return "8-16"
    if back < 32:
        return "16-32"
    if back < 64:
        return "32-64"
    if back < 128:
        return "64-128"
    return "128+"


def vote(cands):
    """Distribution over proposed bytes, plus the top byte."""
    counts = {}
    for c in cands:
        counts[c["next"]] = counts.get(c["next"], 0) + 1
    n = sum(counts.values())
    top = max(counts, key=counts.get)
    return {k: v / n for k, v in counts.items()}, top, counts[top] / n


def cons(use):
    """Do the occurrences agree with each other about the next byte?

    Consistency was the strongest reliability separator measured on this data
    (0.876 agreement against 0.784) and it costs one bit, but no gate here has
    ever been able to see it: a single hit has nothing to be consistent with.
    "single" marks positions holding one occurrence, where the feature is
    undefined rather than negative, so the fit can weight it separately.
    """
    if len(use) < 2:
        return "single"
    return "agree" if len({c["next"] for c in use}) == 1 else "split"


def ce_of(r, g, use):
    """Cross-entropy of one position under a mixture with weight g."""
    lp_t = r["lp_t"]
    if g <= 0.0 or not use:
        return -lp_t
    q, _, _ = vote(use)
    q_t = q.get(r["target"], 0.0)
    if q_t <= 0.0:
        return -(math.log1p(-g) + lp_t)
    return -_lae(math.log1p(-g) + lp_t, math.log(g) + math.log(q_t))


def fit_g(rows, key=None):
    """Best single weight on the fitted half, optionally per bucket."""
    groups = {}
    for r in rows:
        groups.setdefault(key(r) if key else "all", []).append(r)
    out = {}
    for k, group in groups.items():
        best, best_ce = 0.0, None
        for g in G_GRID:
            total = 0.0
            for r in group:
                total += ce_of(r, g, r["use"])
            ce = total / len(group)
            if best_ce is None or ce < best_ce:
                best, best_ce = g, ce
        out[k] = best
    return out


def evaluate(rows, gates, key=None, fallback=0.9):
    total = 0.0
    base = 0.0
    for r in rows:
        g = gates.get(key(r) if key else "all", fallback) if gates else 0.0
        total += ce_of(r, g, r["use"])
        base += -r["lp_t"]
    n = len(rows)
    return round(base / n, 4), round(total / n, 4), round((base - total) / n, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=65536)
    ap.add_argument("--hops", type=int, default=2)
    ap.add_argument("--far", type=int, default=FAR,
                    help="minimum distance; 192 applies the same machinery "
                         "to the band just past the model's own reach")
    a = ap.parse_args()

    doc = longest_document()
    stream = doc[:a.total]
    t0 = time.perf_counter()
    recs = collect(stream, far=a.far, hops=a.hops)
    host_s = time.perf_counter() - t0
    print(json.dumps({"stage": "collect", "doc": len(doc), "stream": len(stream),
                      "far": a.far,
                      "positions_with_candidates": len(recs),
                      "share": round(len(recs) / len(stream), 4),
                      "host_seconds": round(host_s, 1)}), flush=True)

    model = load_model("/data/ornith-byte/loom8_v7.pt")
    loop = FastLoop(model, 1, use_graph=True)
    by_pos = {r["p"]: r for r in recs}
    t0 = time.perf_counter()
    for i in range(len(stream) - 1):
        lp = loop.step([int(stream[i])], copy_on=False)
        r = by_pos.get(i)
        if r is not None:
            row = lp[0]
            r["lp_t"] = float(row[r["target"]])
            for c in r["cands"]:
                c["lp_next"] = float(row[c["next"]])
    gpu_s = time.perf_counter() - t0
    print(json.dumps({"stage": "forward", "ms_per_byte":
                      round(gpu_s * 1000 / len(stream), 3)}), flush=True)

    # causal agreement, by backward extent
    agree = {}
    for r in recs:
        b = bucket(r["cands"][0]["back"])
        agree.setdefault(b, []).append(1.0 if r["cands"][0]["next"] == r["target"] else 0.0)
    print(json.dumps({"stage": "causal_agreement",
                      "rows": {k: {"n": len(v), "share": round(len(v) / len(recs), 3),
                                   "agreement": round(sum(v) / len(v), 3)}
                               for k, v in sorted(agree.items())}}), flush=True)

    half = len(recs) // 2
    contrib = len(recs) / len(stream)
    arms = {}

    # A: single most recent occurrence, one weight
    for split, rows in (("fit", recs[:half]), ("test", recs[half:])):
        for r in rows:
            r["use"] = [r["cands"][-1]]
    gA = fit_g(recs[:half])
    base, mix, gain = evaluate(recs[half:], gA)
    arms["A_single_slot"] = {"g": gA["all"], "ce_base": base, "ce_mix": mix,
                             "gain": gain, "contribution": round(gain * contrib, 5)}

    # B: vote across four slots, one weight
    for r in recs:
        r["use"] = [c for c in r["cands"] if c["hop"] == 0]
        if not r["use"]:
            r["use"] = [r["cands"][0]]
    gB = fit_g(recs[:half])
    base, mix, gain = evaluate(recs[half:], gB)
    arms["B_four_slots"] = {"g": gB["all"], "ce_base": base, "ce_mix": mix,
                            "gain": gain, "contribution": round(gain * contrib, 5)}

    # C: vote plus a gate per backward-extent bucket
    gC = fit_g(recs[:half], key=lambda r: bucket(r["use"][0]["back"]))
    base, mix, gain = evaluate(recs[half:], gC,
                               key=lambda r: bucket(r["use"][0]["back"]))
    arms["C_length_gated"] = {"gates": gC, "ce_base": base, "ce_mix": mix,
                              "gain": gain, "contribution": round(gain * contrib, 5)}

    # D: all hops included
    for r in recs:
        r["use"] = r["cands"]
    gD = fit_g(recs[:half], key=lambda r: bucket(r["use"][0]["back"]))
    base, mix, gain = evaluate(recs[half:], gD,
                               key=lambda r: bucket(r["use"][0]["back"]))
    arms["D_with_hops"] = {"gates": gD, "ce_base": base, "ce_mix": mix,
                           "gain": gain, "contribution": round(gain * contrib, 5)}

    # E: length bucket plus whether the occurrences agree with each other
    for r in recs:
        r["use"] = [c for c in r["cands"] if c["hop"] == 0] or [r["cands"][0]]
    keyE = lambda r: (bucket(r["use"][0]["back"]), cons(r["use"]))
    gE = fit_g(recs[:half], key=keyE)
    base, mix, gain = evaluate(recs[half:], gE, key=keyE)
    arms["E_length_and_consistency"] = {
        "gates": {f"{b}/{c}": v for (b, c), v in gE.items()},
        "ce_base": base, "ce_mix": mix, "gain": gain,
        "contribution": round(gain * contrib, 5)}

    sep = {}
    for r in recs:
        u = [c for c in r["cands"] if c["hop"] == 0] or [r["cands"][0]]
        sep.setdefault((bucket(u[0]["back"]), cons(u)), []).append(
            (1.0 if u[0]["next"] == r["target"] else 0.0, len(u)))
    print(json.dumps({"stage": "consistency", "rows": {
        f"{b}/{c}": {"n": len(v),
                     "agreement": round(sum(x[0] for x in v) / len(v), 3),
                     "mean_slots": round(sum(x[1] for x in v) / len(v), 2)}
        for (b, c), v in sorted(sep.items())}}), flush=True)

    best = max(arms.items(), key=lambda kv: kv[1]["gain"])
    print(json.dumps({"stage": "arms", "arms": arms,
                      "best": best[0], "best_gain": best[1]["gain"],
                      "reads": "features are distance, backward extent, slot "
                               "count and agreement only; nothing reads past "
                               "the query, so these numbers are usable at "
                               "prediction time"}), flush=True)


if __name__ == "__main__":
    main()
