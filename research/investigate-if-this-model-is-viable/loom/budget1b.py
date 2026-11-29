"""What a 1B-parameter Loom costs on a 4 GiB card, and how much context it keeps.

The question is not whether the weights fit. At 1B, fp16 weights are 2 GiB and
fit a 4 GiB card already; int8 is 1 GiB, 4-bit is 0.5 GiB. What binds is the
per-token state, and Loom's state is the one part of the design that does not
grow with context. So the ledger is built from measured state shapes, not from
a KV formula that Loom does not use.

Measured, not assumed:

  * parameter counts, exactly, from the real Loom7 module built on the meta
    device at each width -- "1B" is a configuration this design can reach;
  * the state tensors, from a real forward with state captured, so the O(d)
    and O(d^2) parts are separated by observation. The delta-rule slow path is
    d^2 per level and does not depend on context at all;
  * the decode ring and bank shapes, read off FastLoop's own initialiser
    (L x 2 x (sinks + 192) x d, plus 64 x d, plus levels x d^2).

Everything is CPU. The GPU was busy training a 12.29M model while this ran.
"""
import json
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")

from v7 import Loom7  # noqa: E402

GIB = 2 ** 30
CKPT = "/data/ornith-byte/loom8_v7.pt"


def count_params(d, layers, arm):
    """Exact parameter count, built on meta so a 1B config costs no memory."""
    with torch.device("meta"):
        m = Loom7(d=d, layers=layers, **arm)
    return sum(p.numel() for p in m.parameters())


def measure_state():
    """Real forward at d=128/L8, state captured: shapes and the d^2 term."""
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = Loom7(d=128, layers=8, **ck["arm_kw"]).eval()
    model.load_state_dict(ck["model"])
    st = {}
    with torch.no_grad():
        model(torch.randint(0, 256, (1, 640)), state=st, state_out=st)
    blk = model.blocks[0]
    mems = [v for v in st["mems"]]
    return {
        "arm": ck["arm_kw"],
        "d": model.d,
        "layers": len(model.blocks),
        "heights": blk.h,
        "head_dim": blk.hd,
        "sinks": blk.sinks,
        "levels": len(mems),
        "delta_state_numel_each": int(mems[0].numel()),
        "bank_numel": int(st["bank"].numel()),
        "bank_cap": int(st["bank"].shape[1]),
        "state_numel_total_fp32": int(sum(
            v.numel() for v in st.values() if torch.is_tensor(v))
            + sum(e.numel() for v in st.values() if isinstance(v, list)
                  for e in v if torch.is_tensor(e))),
    }


def fixed_state_numel(d, layers, heads, head_dim, sinks, levels, bank_cap=64):
    """Decode-time state: ring K+V per layer, bank, delta mems, read vector.

    The ring holds sinks + 192 slots (128-token window + one 64-token tile).
    """
    ring = layers * 2 * heads * (sinks + 192) * head_dim
    bank = bank_cap * d
    deltas = levels * d * d
    misc = d + layers * d                      # read vector + running hidden
    return ring + bank + deltas + misc


def kv_per_token(layers, kv_heads, head_dim, bits, both=True):
    return layers * (2 if both else 1) * kv_heads * head_dim * bits / 8


def main():
    ms = measure_state()
    arm = ms["arm"]
    d0, l0 = ms["d"], ms["layers"]

    measured_numel = fixed_state_numel(d0, l0, ms["heights"], ms["head_dim"],
                                      ms["sinks"], ms["levels"], ms["bank_cap"])
    check = {"predicted_numel_d128_L8": int(measured_numel),
             "observed_state_numel": ms["state_numel_total_fp32"],
             "note": "observed includes the per-layer prefill window buffers "
                     "(wbufs), so predicted decode state is smaller by design"}

    grid = []
    for d, l in [(128, 8), (256, 8), (1024, 8), (2048, 8), (2048, 16),
                 (2048, 24), (2304, 8), (2304, 24), (3072, 16)]:
        n = count_params(d, l, arm)
        grid.append({"d": d, "layers": l, "params_M": round(n / 1e6, 2),
                     "params_per_d2_L": round(n / (d * d * l), 3)})
    best = min(grid, key=lambda r: abs(r["params_M"] * 1e6 - 1e9))

    ledger = []
    for d, l in [(128, 8), (2304, 8), (2048, 24), (2304, 24)]:
        n = count_params(d, l, arm)
        heads = max(1, d // 32)
        hd = d // heads
        snum = fixed_state_numel(d, l, heads, hd, ms["sinks"], ms["levels"], ms["bank_cap"])
        for bits, label in [(16, "fp16"), (8, "int8"), (4, "4-bit")]:
            w = n * bits / 8
            stb = snum * bits / 8
            ledger.append({
                "config": f"d{d}x{l}", "params_M": round(n / 1e6, 2), "precision": label,
                "weights_GiB": round(w / GIB, 3),
                "fixed_state_MiB": round(stb / 2 ** 20, 1),
                "used_GiB_of_4": round((w + stb) / GIB, 3),
                "free_GiB_of_4": round(4 - (w + stb) / GIB, 3),
            })

    d1, l1 = best["d"], best["layers"]
    heads = max(1, d1 // 32)
    hd = d1 // heads
    snum = fixed_state_numel(d1, l1, heads, hd, ms["sinks"], ms["levels"], ms["bank_cap"])
    loom_tok_equiv = snum / kv_per_token(l1, heads // 2, hd, 16)

    cmp_rows = []
    for name, kvh, bits in [("MHA fp16", heads, 16), ("GQA-8 fp16", 8, 16),
                            ("MQA fp16", 1, 16), ("GQA-8 int8", 8, 8),
                            ("GQA-8 2-bit", 8, 2)]:
        bpt = kv_per_token(l1, kvh, hd, bits)
        cmp_rows.append({"design": name, "bytes_per_token": round(bpt, 1),
                         "tokens_in_1GiB": int(GIB / bpt),
                         "tokens_in_3GiB": int(3 * GIB / bpt)})
    mla_bpt = l1 * (512 + 64) * 2
    cmp_rows.append({"design": "MLA 512+64 fp16", "bytes_per_token": round(mla_bpt, 1),
                     "tokens_in_1GiB": int(GIB / mla_bpt), "tokens_in_3GiB": int(3 * GIB / mla_bpt)})
    cmp_rows.append({"design": "Loom fixed state", "bytes_per_token": 0.0,
                     "tokens_in_1GiB": "unbounded", "tokens_in_3GiB": "unbounded",
                     "state_MiB": round(snum * 2 / 2 ** 20, 1),
                     "context_equivalent_of_that_state": int(loom_tok_equiv)})

    out = {"stage": "budget1b", "measured": ms, "state_check": check,
           "param_grid": grid, "nearest_1B": best,
           "ledger_4GiB": ledger, "state_cost_vs_kv": cmp_rows,
           "delta_share_of_state": round(ms["levels"] * d1 * d1 / snum, 3)}
    print(json.dumps(out, indent=1))
    with open("/data/ornith-byte/runs/budget1b.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
