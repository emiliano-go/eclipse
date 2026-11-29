"""Does the copy path emit a normalized distribution?

bench_capture reported mean cross-entropy of -0.1324 on far hits with copy on.
No normalized distribution can do that: -log p >= 0 always, so a negative mean
means p > 1 somewhere, which means the mixture leaks mass and every gain
measured through it is inflated.

This finds the first offending position and records what the mixture did there.
"""
import json
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from bench_indexvalue import prose  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402

TOL = 1e-4


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
    stream = prose(n)
    model = load_model("/data/ornith-byte/loom8_v7.pt")

    loop = FastLoop(model, 1, use_graph=True)
    worst_mass, worst_pos = 0.0, -1
    bad_mass, bad_neg = [], []
    for i in range(len(stream) - 1):
        lp = loop.step([int(stream[i])], copy_on=True)
        target = int(stream[i + 1])
        mass = float(lp.exp().sum())
        ce = -float(lp[0, target])
        hit = float(loop.hit_t[0, 0])
        if mass > worst_mass:
            worst_mass, worst_pos = mass, i
        if mass > 1 + TOL:
            bad_mass.append([i, round(mass, 6), hit, int(loop.nb_t[0]), target,
                             round(ce, 4)])
        if ce < -1e-6:
            bad_neg.append([i, round(ce, 6), round(mass, 6), hit,
                            int(loop.nb_t[0]), target])

    print(json.dumps({
        "stage": "copy_on",
        "bytes": len(stream),
        "worst_mass": round(worst_mass, 6),
        "worst_pos": worst_pos,
        "positions_mass_gt_1": len(bad_mass),
        "positions_negative_ce": len(bad_neg),
        "first_mass_violation": bad_mass[0] if bad_mass else None,
        "first_negative_ce": bad_neg[0] if bad_neg else None,
    }), flush=True)

    loop2 = FastLoop(model, 1, use_graph=True)
    worst_off, neg_off = 0.0, 0
    for i in range(len(stream) - 1):
        lp = loop2.step([int(stream[i])], copy_on=False)
        worst_off = max(worst_off, float(lp.exp().sum()))
        if -float(lp[0, int(stream[i + 1])]) < -1e-6:
            neg_off += 1
    print(json.dumps({"stage": "control_copy_off",
                      "worst_mass": round(worst_off, 6),
                      "positions_negative_ce": neg_off}), flush=True)


if __name__ == "__main__":
    main()
