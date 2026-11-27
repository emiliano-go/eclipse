"""E0: are Plucker subspace keys discriminative on TRAINED hidden states?

Uses eclipse's trained 48M byte student (12 layers, d=576, 1024-byte context).
For a query position t, score every candidate slot i (distant: i < t-256) by
  geometry: |det(U^T V)|, U = span(z_{t-1}, z_t), V = span(z_{i-1}, z_i)
  cosine:   cos(z_t, z_i)
Labels: next-4-byte match (hard) and next-byte match (coarse).
Metric: AUC (P[score(true) > score(false)]) and top-1 precision.

Run: /data/ornith-byte/venv/bin/python experiments/e0_trained_keys.py
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from byte_agent.model import ByteLM, ModelConfig  # noqa: E402

CKPT = "/data/ornith-byte/runs/full-eot-ce-10/final.pt"
CORPUS = "/data/ornith-byte/corpus/val.txt"
N_BYTES = 16384
R = 64
N_QUERIES = 300
MIN_GAP = 256


def load_model():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = ByteLM(ModelConfig())
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def hidden_states(model, tokens, device, layers=(5, None)):
    """Return dict layer-> (N, d) residual states, stitched across 1024-chunks."""
    store = {k: [] for k in layers}

    def mk(key):
        def hook(mod, inp, out):
            x = out[0] if isinstance(out, tuple) else (inp[0] if inp else out)
            store[key].append(x.detach().float().cpu())
        return hook

    handles = []
    for key in layers:
        mod = model.norm if key is None else model.blocks[key]
        handles.append(mod.register_forward_hook(mk(key)))
    with torch.no_grad():
        for start in range(0, len(tokens) - 1024 + 1, 1024):
            chunk = tokens[start:start + 1024].unsqueeze(0).to(device)
            model(chunk)
    for h in handles:
        h.remove()
    return {k: torch.cat(v, dim=0).reshape(-1, v[0].shape[-1]).numpy() for k, v in store.items()}


def reduce_pca(z, r):
    z = z - z.mean(0, keepdims=True)
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    return u[:, :r] * s[:r]  # PCA scores


def reduce_random(z, r, seed=0):
    g = np.random.default_rng(seed).standard_normal((z.shape[1], r))
    g /= np.sqrt((g ** 2).sum(0, keepdims=True))
    return z @ g


def geometry_scores(zr, t, slots):
    """|det| between span(z_{t-1},z_t) and span(z_{i-1},z_i) for i in slots."""
    if t >= len(zr):
        return None
    u = zr[[t - 1, t]].T                      # r x 2
    v = np.stack([zr[slots - 1], zr[slots]], axis=-1)   # n x r x 2
    g = np.einsum("ri,nrj->nij", u, v)        # n x 2 x 2
    return np.abs(np.linalg.det(g))


def product_kernel(zr, t, slots):
    """Aligned-pair product: cos(z_t,z_i) * cos(z_{t-1},z_{i-1}) — |det| without cross terms."""
    a0, a1 = zr[t - 1], zr[t]
    b0, b1 = zr[slots - 1], zr[slots]
    c0 = (b0 @ a0) / (np.linalg.norm(b0, axis=1) * np.linalg.norm(a0) + 1e-9)
    c1 = (b1 @ a1) / (np.linalg.norm(b1, axis=1) * np.linalg.norm(a1) + 1e-9)
    return c0 * c1


def cosine_scores(z, t, slots):
    a = z[t]
    b = z[slots]
    return (b @ a) / (np.linalg.norm(b, axis=1) * np.linalg.norm(a) + 1e-9)


def auc(score, label):
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # rank-based AUC
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(score))
    return float((ranks[label].mean() - (len(pos) - 1) / 2) / len(neg))


def byte_keys(arr, k):
    """Vector of k-byte keys, key[i] for positions i with i+k <= len(arr)."""
    n = len(arr) - k + 1
    key = np.zeros(n, dtype=np.int64)
    for j in range(k):
        key = (key << 8) | arr[j:j + n].astype(np.int64)
    return key


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = open(CORPUS, "rb").read()[:N_BYTES]
    tokens = torch.tensor(list(data), dtype=torch.long)
    model = load_model().to(device)
    states = hidden_states(model, tokens, device)
    arr = np.frombuffer(data, dtype=np.uint8)
    rng = np.random.default_rng(0)

    print(f"device={device} bytes={len(data)} layers={list(states)}")
    for key in states:
        print(f"  layer {key}: {states[key].shape}")

    results = []
    for key, z in states.items():
        zr_pca = reduce_pca(z, R)
        zr_rnd = reduce_random(z, R)
        for name, zr in (("pca", zr_pca), ("random", zr_rnd)):
            for label_k in (1, 4):
                a_geo, a_cos, a_prod, top1, top1_cos, base, n_pairs = [], [], [], [], [], [], 0
                for _ in range(N_QUERIES):
                    t = int(rng.integers(MIN_GAP + 1, len(data) - 8))
                    slots = np.arange(0, t - MIN_GAP)
                    if len(slots) < 100:
                        continue
                    if len(slots) > 4096:
                        slots = np.sort(rng.choice(slots, 4096, replace=False))
                    keys = byte_keys(arr, label_k)
                    match = keys[slots] == keys[t]
                    if match.sum() == 0:
                        continue
                    sg = geometry_scores(zr, t, slots)
                    sc = cosine_scores(zr, t, slots)
                    sp = product_kernel(zr, t, slots)
                    a_geo.append(auc(sg, match))
                    a_cos.append(auc(sc, match))
                    a_prod.append(auc(sp, match))
                    top1.append(match[np.argmax(sg)])
                    top1_cos.append(match[np.argmax(sc)])
                    base.append(match.mean())
                    n_pairs += 1
                if not a_geo:
                    continue
                results.append(
                    dict(layer=str(key), reduce=name, label=f"next{label_k}",
                         auc_geom=float(np.nanmean(a_geo)),
                         auc_cos=float(np.nanmean(a_cos)),
                         top1_geom=float(np.mean(top1)),
                         top1_cos=float(np.mean(top1_cos)),
                         auc_prod=float(np.nanmean(a_prod)),
                         base_rate=float(np.mean(base)),
                         queries=n_pairs)
                )
    print("\nlayer reduce label  AUC_geom AUC_cos AUC_prod top1_geo top1_cos base  q")
    for r in results:
        print(f"{r['layer']:>5} {r['reduce']:>6} {r['label']:>7} "
              f"{r['auc_geom']:7.3f}  {r['auc_cos']:7.3f}  {r['auc_prod']:8.3f}  "
              f"{r['top1_geom']:8.3f} {r['top1_cos']:8.3f} {r['base_rate']:.3f} {r['queries']:>3}")
    json.dump(results, open("experiments/e0_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
