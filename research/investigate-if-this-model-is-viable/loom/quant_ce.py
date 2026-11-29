"""How many bits do Loom's weights need before the cross-entropy moves?

"Fits in 4 GB" is only interesting if the model is still the model after the
bytes come off. Published 4-bit numbers are for fp16-trained dense
transformers, and they do not transfer for free: a byte-level model has a 260
row embedding, a copy gate reading 260 base log-probabilities, and a
delta-rule slow path whose weights are read every token. So this measures the
actual curve on the actual checkpoint, on the actual validation bytes.

Method: round-trip quantisation in float32. Each weight tensor is rounded to
its grid and then dequantised back to float, so the forward pass is unchanged
and the only thing measured is the information lost to the grid. That isolates
precision from kernel behaviour, which is the question. Symmetric scales, one
scale per output channel for int8-style, one scale per group for 4-bit.

Three policies, because 4-bit is rarely applied to the whole model:

  all        every floating tensor, embedding and head included
  noembed    embeddings, head and gate kept at fp16
  mixed      the above plus the first and last block left at fp16

Everything reported is a measured cross-entropy on held-out bytes.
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

dev = "cuda" if torch.cuda.is_available() else "cpu"


def quantise(t, bits, group=None):
    """Symmetric round-trip to `bits`, one scale per group (or per row)."""
    if bits >= 16:
        return t
    qmax = 2 ** (bits - 1) - 1
    w = t.detach().float()
    flat = w.reshape(-1)
    if group:
        pad = (-flat.numel()) % group
        if pad:
            flat = torch.cat([flat, flat.new_zeros(pad)])
        g = flat.reshape(-1, group)
        scale = g.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
        q = torch.round(g / scale).clamp_(-qmax - 1, qmax) * scale
        q = q.reshape(-1)[:w.numel()].reshape(w.shape)
    else:
        rows = w.reshape(w.shape[0], -1)
        scale = rows.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
        q = (torch.round(rows / scale).clamp_(-qmax - 1, qmax) * scale).reshape(w.shape)
    return q.to(t.dtype)


def keep_fp16(name, policy, nblocks):
    if policy == "all":
        return False
    if "emb" in name or "head" in name or "gate" in name:
        return True
    if policy == "mixed":
        for tag in ("blocks.0.", f"blocks.{nblocks - 1}."):
            if tag in name:
                return True
    return False


@torch.no_grad()
def evaluate(model, docs):
    tot, n = 0.0, 0
    for ids in docs:
        logits, _ = model(ids.to(dev))
        tgt = ids.to(dev)[:, 1:]
        ce = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                             tgt.reshape(-1), reduction="sum")
        tot += float(ce)
        n += tgt.numel()
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom8_v7.pt")
    ap.add_argument("--docs", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--groups", default="32,128")
    ap.add_argument("--out", default="/data/ornith-byte/runs/quant_ce.json")
    a = ap.parse_args()

    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=a.seq)
    docs = []
    for i in range(min(a.docs, len(va))):
        d = torch.as_tensor(va[i][0])
        if d.shape[0] >= a.seq:
            docs.append(d[: a.seq][None])

    model = load_model(a.ckpt)
    nblocks = len(model.blocks)
    base = evaluate(model, docs)

    targets = [(n, p) for n, p in model.named_parameters()
               if p.dtype in (torch.float32, torch.float16, torch.bfloat16) and p.numel() > 1]
    rows = []
    backup = {n: p.detach().clone() for n, p in targets}
    flat = [(n, p.data) for n, p in targets]

    for bits in (8, 6, 4, 3, 2):
        for group in [None] + [int(g) for g in a.groups.split(",")]:
            if bits == 8 and group is not None:
                continue
            if bits > 4 and group is not None:
                continue
            for policy in ("all", "noembed", "mixed"):
                if policy != "all" and bits > 4:
                    continue
                for n, p in flat:
                    if group is not None and p.dim() < 2:
                        p.copy_(backup[n])
                    elif keep_fp16(n, policy, nblocks):
                        p.copy_(backup[n])
                    else:
                        p.copy_(quantise(backup[n], bits, group))
                ce = evaluate(model, docs)
                rows.append({"bits": bits, "group": group, "policy": policy,
                             "ce": round(ce, 5),
                             "delta": round(ce - base, 5),
                             "bits_per_param_est": bits if group is None
                             else round(bits * (1 + 1 / group) + 8 / group, 3)})
                print(json.dumps(rows[-1]), flush=True)
        for n, p in flat:
            p.copy_(backup[n])

    out = {"stage": "quant_ce", "ckpt": a.ckpt, "docs": len(docs), "seq": a.seq,
           "base_ce": round(base, 5), "rows": rows}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"stage": "done", "base_ce": round(base, 5),
                      "best_4bit": min([r for r in rows if r["bits"] == 4],
                                       key=lambda r: r["delta"])}, indent=1))


if __name__ == "__main__":
    main()
