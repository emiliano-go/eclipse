"""E2: does the Plucker key behave differently on a real LLM's states?

Model: Qwen2.5-1.5B (28 layers, d=1536, token-level, fp16, single GPU).
States: layer 20 and the final layer, on ~32k tokens of text.
Split: reducer fitted on the FIRST half of the token stream; every query comes
from the SECOND half and may only retrieve slots in the FIRST half, so no query
can see its own neighbourhood and no fitting leaks into evaluation.

Scores (identical protocol to E0):
  cosine  = cos(z_t, z_i)
  plucker = |det(U^T V)|, U = orth(z_{t-1}, z_t), V = orth(z_{i-1}, z_i)
Labels: next-token id match and next-4-token id match.

Run: HF_HOME=/data/hf /data/ornith-byte/venv/bin/python experiments/e2_scale_key.py
"""
import sys

import numpy as np
import torch

MODEL = "/data/hf/qwen25-1.5b"
CORPUS = "/data/ornith-byte/corpus/val.txt"
CTX, N_CHUNKS = 2048, 16
LAYERS = (20, -1)
RS = (64, 256)
N_QUERIES = 150
MAX_SLOTS = 4096


def cos_np(zr, t, slots):
    return (zr[slots] @ zr[t]) / (np.linalg.norm(zr[slots], axis=1)
                                  * np.linalg.norm(zr[t]) + 1e-12)


def det_np(zr, t, slots):
    def ob(a, b):
        a = a / (np.linalg.norm(a) + 1e-12)
        w = b - (b @ a) * a
        return a, w / (np.linalg.norm(w) + 1e-12)
    qa, qb = ob(zr[t - 1], zr[t])
    U = np.stack([qa, qb], 1)
    A, B = zr[slots - 1], zr[slots]
    a1 = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    w = B - (B * a1).sum(1, keepdims=True) * a1
    a2 = w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-12)
    V = np.stack([a1, a2], -1)
    return np.abs(np.linalg.det(np.einsum("di,ndj->nij", U, V)))


def auc(score, label):
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(score))
    return float((ranks[label].mean() - (len(pos) - 1) / 2) / len(neg))


def keys_tok(ids, k):
    n = len(ids) - k + 1
    key = np.zeros(n, dtype=np.int64)
    for j in range(k):
        key = key * 200000 + ids[j:j + n]
    return key


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16).to("cuda").eval()
    print(f"d={model.config.hidden_size} layers={model.config.num_hidden_layers} "
          f"vocab={model.config.vocab_size}")

    text = open(CORPUS, encoding="utf-8", errors="ignore").read()
    ids = tok(text, return_tensors="np")["input_ids"][0][: CTX * N_CHUNKS]
    print(f"tokens: {len(ids)}")
    got = {k: [] for k in LAYERS}
    with torch.no_grad():
        for i in range(0, len(ids) - CTX, CTX):
            x = torch.tensor(ids[i:i + CTX], dtype=torch.long, device="cuda")[None]
            hs = model(x, output_hidden_states=True).hidden_states
            for k in LAYERS:
                got[k].append(hs[k][0].float().cpu())
    states = {k: torch.cat(v).numpy() for k, v in got.items()}
    print({k: v.shape for k, v in states.items()})

    n_states = states[LAYERS[0]].shape[0]
    split = n_states // 2
    print(f"fit on [0,{split}), queries in [{split},{n_states}), "
          f"slots restricted to [0,{split})")

    print("\nlayer  r    label   AUC_cos  AUC_det  top1_cos  top1_det  base")
    for k in LAYERS:
        Z = states[k]
        Zc = Z[:split] - Z[:split].mean(0, keepdims=True)
        _, _, vh = np.linalg.svd(Zc, full_matrices=False)
        for r in RS:
            P = vh[:r].T
            zr = (Z - Z[:split].mean(0, keepdims=True)) @ P
            for label_k in (1, 4):
                kk = keys_tok(ids, label_k)
                ac, ad, tc, td, base = [], [], [], [], []
                rng = np.random.default_rng(0)
                for _ in range(N_QUERIES):
                    t = int(rng.integers(split + 2, n_states - 8))
                    slots = np.arange(0, min(split, t - 2))
                    if len(slots) > MAX_SLOTS:
                        slots = np.sort(rng.choice(slots, MAX_SLOTS, replace=False))
                    m = kk[slots] == kk[t]
                    if m.sum() == 0:
                        continue
                    sc, sd = cos_np(zr, t, slots), det_np(zr, t, slots)
                    ac.append(auc(sc, m)); ad.append(auc(sd, m))
                    tc.append(m[np.argmax(sc)]); td.append(m[np.argmax(sd)])
                    base.append(m.mean())
                print(f"{k:>4} {r:4d}  next{label_k}  {np.nanmean(ac):.3f}    "
                      f"{np.nanmean(ad):.3f}    {np.mean(tc):.3f}    {np.mean(td):.3f}   "
                      f"{np.mean(base):.4f}")


if __name__ == "__main__":
    main()
