"""X35 -- shrink the weights without quantisation: SVD rank sweep on a trained model.

Every 2-D weight matrix is replaced by its best rank-r approximation
(W ~= U_r S_r V_r^T) and the held-out loss is measured against the bytes
actually stored. No quantisation is involved: the factors are float32/bf16, the
compression is purely structural.

Reports, per rank fraction: stored bytes, compression ratio against the dense
checkpoint, and validation CE.
"""
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "experiments")
from byte_agent.shards import TargetDataset  # noqa: E402
from e0_trained_keys import load_model  # noqa: E402


def val_ce(model, n=8, seq=256):
    ds = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=seq)
    vals = []
    with torch.no_grad():
        for i in range(n):
            s, t, nxt, d = ds[i]
            x = torch.as_tensor(s)[None]
            y = torch.as_tensor(nxt)[None]
            lg = model(x)
            vals.append(float(F.cross_entropy(lg.reshape(-1, 260), y.reshape(-1))))
    return sum(vals) / len(vals)


def compress(model, frac):
    """Replace each 2-D weight with its rank-k SVD approximation, in place."""
    total = kept = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() != 2 or min(p.shape) < 8:
                continue
            w = p.data.float()
            m, n_ = w.shape
            k = max(1, int(min(m, n_) * frac))
            u, s, vh = torch.linalg.svd(w, full_matrices=False)
            approx = (u[:, :k] * s[:k]) @ vh[:k]
            p.data.copy_(approx.to(p.dtype))
            total += m * n_
            kept += k * (m + n_)
    return total, kept


def main():
    m = load_model()
    base = val_ce(m)
    dense_bytes = sum(p.numel() * p.element_size() for p in m.parameters())
    print(json.dumps({"arm": "dense", "ce": round(base, 4),
                      "params_m": round(sum(p.numel() for p in m.parameters()) / 1e6, 1),
                      "weight_mib": round(dense_bytes / 2**20, 1)}), flush=True)

    for frac in (0.75, 0.5, 0.35, 0.25):
        m = load_model()
        total, kept = compress(m, frac)
        ce = val_ce(m)
        fact_bytes = kept * 4          # factors stored in fp32
        print(json.dumps({"arm": f"svd_{frac}", "ce": round(ce, 4),
                          "delta_ce": round(ce - base, 4),
                          "factor_mib": round(fact_bytes / 2**20, 1),
                          "vs_dense_x": round(dense_bytes / fact_bytes, 2)}), flush=True)


if __name__ == "__main__":
    main()
