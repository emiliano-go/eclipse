"""Does a windowed scan with carried state equal the single-shot forward?

The 4 MiB prefill scores each tile and drops it (v6 sink path), so the KV
window, bank, slow-path state and read vector are gone afterwards. Nothing can
continue from that: no decode, no query, no later token. This checks the fix --
state_out= captures the join state and state= resumes from it -- at the level
that matters, the logits.

Two things could make a window boundary wrong, and both are checked:

  * the KV window: attention across the join needs the previous window's last
    128 post-RoPE keys, which is exactly what state_out carries;
  * the 8-gram keys: pack_keys blanks positions 0..6 because a stream head has
    no left context. A window boundary is not a head -- its first positions
    have real 8-grams reaching into the previous window -- so the scan passes
    keys= built from the 7 bytes before each window.

Equal logits at every window size means a long prefill is resumable and the
"4 MiB ingested" benchmark becomes a context that can be asked a question.
"""
import argparse
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import load_model  # noqa: E402

dev = "cuda"


def keys_for(model, ids, x, w):
    """8-gram keys for global positions [x, x+w) using the bytes before them.

    pack_keys blanks its first seven positions, so the window is padded on the
    left and the padding dropped. At x == 0 there is nothing to pad with and
    the blanked head is the real stream head.
    """
    lo = max(0, x - 8)
    pad = ids[:, lo:x + w]
    k = model.pack_keys(pad)
    return k[:, x - lo:]


def scan(model, ids, w, T):
    state = {}
    outs = []
    for x in range(0, T, w):
        window = ids[:, x:x + w]
        keys = keys_for(model, ids, x, w) if model.use_index else None
        logits, _ = model(window, keys=keys, state=state, state_out=state)
        outs.append(logits)
    return torch.cat(outs, dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom8_v7.pt")
    ap.add_argument("--bytes", type=int, default=8192)
    ap.add_argument("--windows", default="4096,2048,1024,512")
    a = ap.parse_args()

    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    buf, n = [], 0
    for i in range(len(va)):
        d = torch.as_tensor(va[i][0])
        buf.append(d)
        n += d.numel()
        if n >= a.bytes:
            break
    ids = torch.cat(buf)[:a.bytes][None].to(dev)
    T = ids.shape[1]

    model = load_model(a.ckpt)

    with torch.no_grad():
        ref, _ = model(ids)
        tgt = ids[0, 1:]
        ce_ref = float(F.cross_entropy(ref[0, :-1].float(), tgt))

    rows = []
    for w in [int(x) for x in a.windows.split(",")]:
        if w % model.tile or T % w:
            rows.append({"window": w, "skipped": f"needs multiple of {model.tile} dividing {T}"})
            continue
        with torch.no_grad():
            got = scan(model, ids, w, T)
            ce = float(F.cross_entropy(got[0, :-1].float(), tgt))
        rows.append({
            "window": w,
            "max_abs_diff": float(f"{(got - ref).abs().max():.3e}"),
            "ce": round(ce, 6),
            "ce_delta": float(f"{ce - ce_ref:.3e}"),
            "pass": bool((got - ref).abs().max() < 1e-4),
        })

    print(json.dumps({"stage": "state_parity", "bytes": T, "ckpt": a.ckpt,
                      "single_shot_ce": round(ce_ref, 6), "rows": rows,
                      "reads": "equal logits at every window size means a long "
                               "prefill can be resumed, scored later, or decoded from"},
                     indent=None), flush=True)


if __name__ == "__main__":
    main()
