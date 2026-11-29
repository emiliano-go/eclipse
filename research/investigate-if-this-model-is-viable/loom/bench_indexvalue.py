"""Does the index earn its 0.45 ms/byte on REAL prose, not on needles?

Every recall number before this used needles: random 16-byte strings whose
8-gram occurs exactly once, so the hash has to match and the copy gate has to
fire. That measures the mechanism, not the value.

Two things this version measures that the first could not:

  distance buckets. A repeat four bytes back is already inside the model's own
  192-byte reach, so copying it proves nothing about long range; only repeats
  past the window are the index's job. Pooling the two dilutes the far gain by
  roughly the ratio of the populations, because most repeats are close.

  hits the model can actually see. The table has 2**slots_log2 slots and evicts
  last-write-wins, so an old far repeat is exactly the entry most likely to be
  gone. An unbounded dict is a different index with unbounded capacity: it
  counts hits that do not exist in the model, which favours the index.

Both arms carry a control. Where no hit exists the two must agree exactly,
because nothing differs but the copy path; a non-zero control means the arms
are not measuring what they claim.
"""
import argparse
import json
import sys
import time

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402

dev = "cuda"
WINDOW = 192          # the model's own reach: the ring is S + 192
FAR = 4096            # "far" in the sense the design question cares about
M64 = 1 << 64


def fold(symbols):
    """The model's 8-gram key: base-261 over (id+1), wrapped to signed int64.

    Same fold as pack_keys; the wrap matters because the model's slot is taken
    from the wrapped value, so an unwrapped Python int would index a different
    slot and report hits the model never had.
    """
    g = 0
    for b in symbols:
        g = g * 261 + (b + 1)
    g %= M64
    return g - M64 if g >= (1 << 63) else g


class LastWriter:
    """The model's index in miniature: slot = key mod n, last write wins."""

    def __init__(self, slots_log2):
        self.n = 1 << slots_log2
        self.key = [None] * self.n
        self.pos = [None] * self.n

    def get(self, k):
        s = k % self.n
        return self.pos[s] if self.key[s] == k else None

    def put(self, k, p):
        s = k % self.n
        self.key[s] = k
        self.pos[s] = p


def prose(total):
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    out = []
    i = 0
    while len(out) < total:
        row = torch.as_tensor(va[i % len(va)][0]).tolist()
        out.extend(int(b) for b in row)
        i += 1
    return out[:total]


def bucket_of(dist):
    if dist is None:
        return "novel"
    if dist < WINDOW:
        return "in_window"
    if dist < FAR:
        return "near"
    return "far"


def repeat_flags(stream, n=8, slots_log2=16):
    """(bucket, distance) per position, through the model's own table size."""
    idx = LastWriter(slots_log2)
    flags = []
    for p in range(len(stream)):
        if p + 1 < n:
            flags.append(("novel", 0))
            continue
        key = fold(stream[p - n + 1:p + 1])
        prev = idx.get(key)
        dist = None if prev is None else p - prev
        # The store happens only once the next byte has been seen, so a cue
        # ending at q is not usable until p >= q + 8. Without this guard the
        # emulation reports hits at distance 1..7 that the model cannot have,
        # and the no-hit control stops being exactly zero.
        if dist is not None and dist < 8:
            dist = None
        flags.append((bucket_of(dist), 0 if dist is None else dist))
        idx.put(key, p)
    return flags


def run(stream, model, copy_on, flags):
    loop = FastLoop(model, 1, use_graph=True)
    per = {}
    t0 = time.perf_counter()
    for i in range(len(stream)):
        lp = loop.step([int(stream[i])], copy_on=copy_on)
        if i + 1 < len(stream):
            per.setdefault(flags[i][0], []).append(
                float(-lp[0, int(stream[i + 1])]))
    wall = time.perf_counter() - t0
    return ({k: {"n": len(v), "ce": round(sum(v) / len(v), 4)}
             for k, v in per.items()},
            wall * 1000 / len(stream))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=65536)
    ap.add_argument("--slots_log2", type=int, default=16)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    stream = prose(a.total)
    flags = repeat_flags(stream, 8, a.slots_log2)
    model = load_model("/data/ornith-byte/loom8_v7.pt")

    counts = {}
    for b, _ in flags:
        counts[b] = counts.get(b, 0) + 1
    print(json.dumps({"stage": "setup", "bytes": len(stream),
                      "slots_log2": a.slots_log2,
                      "repeat_rate": round(1 - counts.get("novel", 0) / len(flags), 4),
                      "by_bucket": {k: round(v / len(flags), 4)
                                    for k, v in sorted(counts.items())}}),
          flush=True)

    on, ms_on = run(stream, model, True, flags)
    print(json.dumps({"stage": "arm", "arm": "copy_on", **on,
                      "ms_per_byte": round(ms_on, 3)}), flush=True)
    off, ms_off = run(stream, model, False, flags)
    print(json.dumps({"stage": "arm", "arm": "copy_off", **off,
                      "ms_per_byte": round(ms_off, 3)}), flush=True)

    gains = {b: round(off[b]["ce"] - on[b]["ce"], 4)
             for b in sorted(set(on) & set(off))}
    control = gains.get("novel")
    n_on = sum(on[b]["n"] for b in on)
    overall = round(sum(off[b]["ce"] * off[b]["n"] for b in off) / n_on
                    - sum(on[b]["ce"] * on[b]["n"] for b in on) / n_on, 5)
    result = {
        "stage": "index_value",
        "slots_log2": a.slots_log2,
        "ce_gain_by_bucket": gains,
        "overall_ce_gain": overall,
        "control_novel_gain": control,
        "control_ok": abs(control or 0.0) < 1e-6,
        "ms_per_byte_cost": round(ms_on - ms_off, 3),
        "reads": "in_window repeats are the model's own job, only far is the "
                 "index's; control_novel_gain must be 0 because the arms are "
                 "identical wherever no hit exists",
    }
    print(json.dumps(result), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"buckets": counts, "on": on, "off": off,
                       "result": result}, f, indent=2)


if __name__ == "__main__":
    main()
