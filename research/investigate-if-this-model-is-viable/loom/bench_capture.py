"""Price the copy gate: how much is available, how much is captured, how much is damage.

cue_law.py established that on real prose a far (>=4 KB) exact repeat continues
identically with probability a ~ 0.82, so the optimal mixing weight is
g* = (a - p_b)/(1 - p_b) ~ 0.81. The attribution grid measured the index
contributing only 0.002 nats, which is nowhere near that.

This separates the gap into three numbers that have different fixes:

  ceiling   mean CE won on far hits that AGREE, with copy forced on
            -> large means the information is there and the gate ignores it
  damage    mean CE lost on far hits that DISAGREE, with copy forced on
            -> large means the gate is over-trusting and needs a width floor
  captured  what the trained gate actually won on far hits

If ceiling is large and damage is small, the fix is to give the gate the
reliability features (agreement a is measurable offline) and nothing else.
"""
import argparse
import json
import sys
import time

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")

from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402
from bench_indexvalue import LastWriter, fold, prose  # noqa: E402


def flags(s, far=4096, slots_log2=16):
    """Per position: does the model's real 8-gram cue hit a far entry, and does
    the stored continuation match what followed?

    Keyed through LastWriter rather than a plain dict. The model evicts
    last-write-wins, and far entries are the oldest, so they are the ones most
    likely to be gone; an unbounded dict would score hits the model never had
    and bias the ceiling in the index's favour. The cue width is 8 because that
    is the width the index stores -- a 16-byte cue corresponds to no table the
    model owns."""
    idx = LastWriter(slots_log2)
    out = [None] * len(s)
    for p in range(7, len(s) - 1):
        key = fold(s[p - 7:p + 1])
        prev = idx.get(key)
        nxt = s[p + 1]
        if prev is not None:
            d = p - prev[0]
            out[p] = {"far": d >= far, "agree": prev[1] == nxt, "d": d}
        idx.put(key, (p, nxt))
    return out


def run(stream, model, copy_on):
    loop = FastLoop(model, 1, use_graph=True)
    ce = [None] * len(stream)
    t0 = time.perf_counter()
    for i in range(len(stream)):
        lp = loop.step([int(stream[i])], copy_on=copy_on)
        if i + 1 < len(stream):
            ce[i] = float(-lp[0, int(stream[i + 1])])
    return ce, (time.perf_counter() - t0) * 1000 / len(stream)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=49152)
    a = ap.parse_args()

    s = prose(a.total)
    fl = flags(s)
    model = load_model("/data/ornith-byte/loom8_v7.pt")
    print(json.dumps({"stage": "setup", "bytes": len(s)}), flush=True)

    ce_on, ms_on = run(s, model, True)
    print(json.dumps({"stage": "arm", "arm": "copy_on",
                      "ce": mean(ce_on), "ms_per_byte": round(ms_on, 3)}), flush=True)
    ce_off, ms_off = run(s, model, False)
    print(json.dumps({"stage": "arm", "arm": "copy_off",
                      "ce": mean(ce_off), "ms_per_byte": round(ms_off, 3)}), flush=True)

    buckets = {"far_agree": [], "far_disagree": [], "near": [], "no_hit": []}
    for i, f in enumerate(fl):
        if ce_on[i] is None:
            continue
        if f is None:
            buckets["no_hit"].append(i)
        elif not f["far"]:
            buckets["near"].append(i)
        else:
            buckets["far_agree" if f["agree"] else "far_disagree"].append(i)

    stats = {}
    for k, idx in buckets.items():
        stats[k] = {"n": len(idx),
                    "share": round(len(idx) / max(1, sum(len(v) for v in buckets.values())), 4),
                    "ce_on": mean([ce_on[i] for i in idx]),
                    "ce_off": mean([ce_off[i] for i in idx])}

    def gain(k):
        if not stats[k]["n"] or stats[k]["ce_on"] is None:
            return None
        return round(stats[k]["ce_off"] - stats[k]["ce_on"], 4)

    print(json.dumps({
        "stage": "capture",
        "buckets": stats,
        "far_agree_ceiling": gain("far_agree"),
        "far_disagree_damage": gain("far_disagree"),
        "near_gain": gain("near"),
        "overall_ce_on": mean(ce_on),
        "overall_ce_off": mean(ce_off),
        "overall_gain": round((mean(ce_off) or 0) - (mean(ce_on) or 0), 4),
        "reads": "ceiling large + damage small means the fix is gate features, "
                 "not the index; damage large means a width floor comes first",
    }), flush=True)


if __name__ == "__main__":
    main()
