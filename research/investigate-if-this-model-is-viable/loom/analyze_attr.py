"""Morning readout for the overnight attribution grid + shrink3.

Pairs seed0/seed1 results per arm, prints the attribution table with
per-arm mean and cross-seed spread, and the shrink curve (2/3/4/6 unique).

Usage: accroresolv venv python analyze_attr.py
"""
import json
import sys


def load(path):
    try:
        with open(path) as f:
            return json.load(f)["results"]
    except FileNotFoundError:
        return []


def main():
    s0 = {r["arm"]: r for r in load("/data/ornith-byte/attribution_seed0.json")}
    s1 = {r["arm"]: r for r in load("/data/ornith-byte/attribution_seed1.json")}
    order = ["plain", "pc", "index", "pcindex", "nremgentle", "nrem", "rem", "full"]
    print(f"{'arm':<12} {'val_ce(s0/s1)':<18} {'bpb(s0/s1)':<18} "
          f"{'far4k aligned-no_copy (s0)':<28} sleep_ev")
    for arm in order:
        r0, r1 = s0.get(arm), s1.get(arm)
        if not r0:
            continue
        v = f"{r0['val_ce_1k']:.4f}" + (f"/{r1['val_ce_1k']:.4f}" if r1 else "")
        b = f"{r0['bpb_8doc']:.4f}" + (f"/{r1['bpb_8doc']:.4f}" if r1 else "")
        f4 = (r0["far4k"]["aligned"] - r0["far4k"]["no_copy"])
        print(f"{arm:<12} {v:<18} {b:<18} {f4:<+28.4f} {r0['sleep_events']}")

    # shrink curve
    points = {}
    for path, label in [("/data/ornith-byte/attribution_seed0.json", None)]:
        pass
    try:
        with open("/data/ornith-byte/shrink_curve.json") as f:
            print("\nshrink curve (unique_blocks, val_ce mean):")
            for row in json.load(f):
                print(" ", row)
    except FileNotFoundError:
        print("\n(shrink_curve.json not built yet — run after shrink3 finishes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
