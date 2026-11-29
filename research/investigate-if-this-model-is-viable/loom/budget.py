"""How many bytes of document a 4 GB card can index, per index layout.

The design question is not "is the index small" but "how much text does it buy
on the card the assistant has to run on". Two terms matter and they differ by
two orders of magnitude, so the layout choice decides whether the answer is
"fifteen hundred pages" or "a bookshelf".

  hash table over fixed width cues: one entry per text position, holding the
  cue, the byte that followed it and the position. 8 + 1 + 4 bytes at an eight
  byte cue, 16 + 1 + 4 at sixteen, and the 64 MB measurement confirmed both
  figures against n * bytes_per_entry (832 MB and 1344 MB).

  compressed suffix array: a byte-oriented full text index. Infini-gram mini
  reports an FM index at 44% of the corpus (arXiv 2506.12229), so a corpus byte
  costs 0.44 index bytes and the cue width stops being a memory parameter at
  all, because the array supports any pattern length.

Everything here is arithmetic over measured or published constants; it runs in
no time and needs no card. Model bytes are parameters times bits per parameter,
because a byte vocabulary contributes 260 * d and not the bulk, and the organs'
fixed state was measured at 54.4 MiB for the 1B configuration.
"""
from __future__ import annotations

import argparse
import json

GIB = 2**30
MIB = 2**20


def human(n: float) -> str:
    for unit, scale in (("GiB", GIB), ("MiB", MIB), ("KiB", 2**10)):
        if n >= scale:
            return f"{n / scale:.1f} {unit}"
    return f"{n:.0f} B"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card_gib", type=float, default=4.0)
    ap.add_argument("--model_params", type=float, default=988.33e6)
    ap.add_argument("--state_mib", type=float, default=54.4)
    ap.add_argument("--reserve_gib", type=float, default=1.0,
                    help="driver, allocator slack and activations")
    a = ap.parse_args()

    layouts = {
        "hash8": 8 + 1 + 4,
        "hash16": 16 + 1 + 4,
        "hash24": 24 + 1 + 4,
        "hash32": 32 + 1 + 4,
        "fm44": 0.44,
    }
    out = {"stage": "budget", "card_gib": a.card_gib, "layouts": {}}
    for bits in (16, 8, 4):
        weights = a.model_params * bits / 8
        overhead = a.state_mib * MIB
        free = a.card_gib * GIB - weights - overhead - a.reserve_gib * GIB
        row = {"weights": human(weights), "fixed_state": human(overhead),
               "index_budget": human(free), "doc": {}}
        for name, per_pos in layouts.items():
            doc = free / per_pos
            row["doc"][name] = {"bytes_per_text_byte": per_pos,
                                "doc": human(doc),
                                "doc_mib": round(doc / MIB, 1),
                                "index_to_text": round(per_pos, 3)}
        out["layouts"][f"int{bits}"] = row
    out["ratio"] = {
        "hash16_over_fm": round(layouts["hash16"] / layouts["fm44"], 1),
        "hash8_over_fm": round(layouts["hash8"] / layouts["fm44"], 1),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
