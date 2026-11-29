"""How far can the weights be rounded before exact recall dies?

The compression literature reports aggregate metrics (perplexity, GLUE). This
project only cares about one fact recalled exactly, so this measures both at
once: bpb over the same bytes, and six-digit exact recall on the bench_qa
document. If the two curves disagree, the aggregate metric is hiding the tail.

Weights are rounded per output channel (symmetric, the shape real post-training
quantization uses) on every nn.Linear, in place. Embeddings are left alone and
so is the host index, so the arm understates total damage rather than
overstating it.

Each row: total bytes, bits, bpb, exact / first byte / mean digits right.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch

import bench_qa as Q

BITS = {"32": None, "8": 127, "6": 31, "5": 15, "4": 7, "3": 3, "2": 1}


def round_(model, q, pertensor=False):
    """Round every Linear weight to q steps, in place.

    Per channel is what real post-training quantization uses and is the
    optimistic case. Per tensor shares one scale across the whole matrix,
    which is harsher and is what a naive kernel does.
    """
    for m in model.modules():
        if isinstance(m, torch.nn.Linear) and m.weight is not None:
            w = m.weight.data
            if pertensor:
                scale = w.abs().amax().clamp_min(1e-12) / q
            else:
                scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / q
            w.copy_(torch.round(w / scale).clamp(-q, q) * scale)


def bpb(model, rows) -> float:
    ids = torch.as_tensor(rows.astype(np.int64)).to(Q.dev)
    with torch.no_grad():
        out = model(ids, ids_cpu=ids.cpu(), persistent_index=None)
    lg = out[0] if isinstance(out, tuple) else out
    lp = torch.log_softmax(lg[:, :-1].float(), -1)
    tgt = ids[:, 1:]
    return float(-lp.gather(-1, tgt[..., None]).mean().item() / math.log(2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--totals", default="131072,1048576")
    ap.add_argument("--facts", type=int, default=32)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--digits", type=int, default=6)
    ap.add_argument("--bpb_rows", type=int, default=8)
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/final_ts.pt")
    ap.add_argument("--bits", default=None,
                    help="comma list from 32,8,6,5,4,3,2; default all")
    ap.add_argument("--pertensor", action="store_true",
                    help="one scale per matrix instead of per output channel")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    wanted = list(BITS.items())
    if a.bits:
        keep = a.bits.split(",")
        wanted = [(k, v) for k, v in BITS.items() if k in keep]

    model = Q.load_any(a.ckpt)
    base = {k: v.detach().clone() for k, v in model.state_dict().items()}
    res = []

    for total in [int(x) for x in a.totals.split(",")]:
        doc, planted = Q.document(total, a.facts)
        rows, _ = Q.windows(doc, planted, a.seq)
        nrow = min(a.bpb_rows, len(doc) // a.seq)
        bring = np.frombuffer(doc[: nrow * a.seq], dtype=np.uint8).reshape(nrow, a.seq)
        print(json.dumps({"stage": "doc", "total": total, "facts": len(planted),
                          "bpb_rows": nrow}), flush=True)

        for name, q in wanted:
            model.load_state_dict(base)
            if q is not None:
                round_(model, q, a.pertensor)

            def step(r):
                lg = Q.base_step(model, r)
                if lg.shape[-1] > 256:  # keep the byte range, drop EOS/pad
                    lg = lg.clone()
                    lg[..., 256:] = -1e9
                return lg

            b = bpb(model, bring)
            ans = Q.run_arm(step, rows, a.digits,
                            lambda k, lg: (None, None))["answers"]
            s = Q.score(ans, planted)
            row = {"total": total, "bits": name, "pertensor": a.pertensor,
                   "bpb": round(b, 4), **s}
            res.append(row)
            print(json.dumps(row), flush=True)

    model.load_state_dict(base)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"ckpt": a.ckpt, "rows": res}, f, indent=1)
        print(json.dumps({"stage": "saved", "path": a.out}), flush=True)


if __name__ == "__main__":
    main()
