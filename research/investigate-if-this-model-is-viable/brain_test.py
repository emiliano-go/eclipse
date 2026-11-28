"""Brain-inspired memory theory test: surprise gating + sparse keys.

Three hypotheses from the neuroscience + AI literature:
  H1 (write-time gating, 2603.15994): storing only surprising tiles
     preserves retrieval of what matters while cutting memory writes.
  H2 (sparse pattern separation, 2509.01987): top-k key projection
     extends delta-rule capacity by decorrelating memories.
  H3 (combined): the surprise gate + sparse keys together give the best
     energy-vs-retrieval trade-off.

Runs on CPU in seconds, using the capacity.py delta-rule framework.
"""
import json
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")


def make_stream(n_surprising, n_predictable, pool_size, d, seed=0):
    """A stream of tiles: some surprising (unique random), some predictable
    (drawn from a small pool, so the 'model' already knows them)."""
    g = torch.Generator().manual_seed(seed)
    surprising = torch.randn(n_surprising, d, generator=g)
    surprising = surprising / surprising.norm(dim=-1, keepdim=True)
    pool = torch.randn(pool_size, d, generator=g)
    pool = pool / pool.norm(dim=-1, keepdim=True)
    predictable = pool[torch.randint(0, pool_size, (n_predictable,), generator=g)]
    # interleave: predictable tiles dominate early, surprising ones scattered
    order = torch.randperm(n_surprising + n_predictable, generator=g)
    keys = torch.cat([surprising, predictable])[order]
    vals = torch.tanh(torch.randn(n_surprising + n_predictable, d, generator=g) * 1.5)
    is_surprising = torch.zeros(n_surprising + n_predictable, dtype=torch.bool)
    is_surprising[:n_surprising] = True
    is_surprising = is_surprising[order]
    return keys, vals, is_surprising


def sparse_key(k, sparsity):
    """Top-k projection: keep only the sparsity fraction of dims with
    largest magnitude, zero the rest, renormalize."""
    if sparsity >= 1.0:
        return k / k.norm()
    n_keep = max(1, int(len(k) * sparsity))
    thresh = torch.topk(k.abs(), n_keep).values.min()
    mask = (k.abs() >= thresh).float()
    out = k * mask
    n = out.norm()
    return out / n if n > 0 else k / k.norm()


def run_memory(keys, vals, is_surprising, gate_mode, sparsity, d=128, distract=64):
    """Run a delta-rule memory with the given write policy and key sparsity.

    gate_mode: 'always' (write every tile), 'surprise' (write only surprising),
               'never' (baseline)
    Returns: (surprising_recall, predictable_recall, n_writes, total_tiles)
    """
    M = torch.zeros(d, d)
    pool = torch.randn(distract, d)
    pool = pool / pool.norm(dim=-1, keepdim=True)
    n_writes = 0
    for i in range(len(keys)):
        k_raw = keys[i]
        surprising = bool(is_surprising[i])
        if gate_mode == "surprise" and not surprising:
            continue  # skip predictable tiles
        if gate_mode == "never":
            continue
        k = sparse_key(k_raw, sparsity)
        # add distractor interference between writes
        if n_writes % 8 == 0 and n_writes > 0:
            dk = pool[n_writes % distract]
            M = M + torch.outer(torch.tanh(torch.randn(d) * 0.5) - M @ dk, dk)
        M = M + torch.outer(vals[i] - M @ k, k)
        n_writes += 1

    def recall(keys_subset, vals_subset, mask_subset):
        hits = []
        for i in range(len(keys_subset)):
            k = sparse_key(keys_subset[i], sparsity)
            err = (M @ k - vals_subset[i]).norm() / vals_subset[i].norm()
            hits.append(err.item() < 0.5)
        return sum(hits) / max(1, len(hits)) if len(hits) > 0 else 0.0

    sur_idx = is_surprising.nonzero().squeeze(-1)
    pred_idx = (~is_surprising).nonzero().squeeze(-1)
    sur_rec = recall(keys[sur_idx], vals[sur_idx], is_surprising[sur_idx]) if len(sur_idx) > 0 else 0.0
    pred_rec = recall(keys[pred_idx], vals[pred_idx], is_surprising[pred_idx]) if len(pred_idx) > 0 else 0.0
    return sur_rec, pred_rec, n_writes, len(keys)


def main():
    d = 128
    print("== H1: surprise-gated writes vs always-write vs never ==")
    print("(stream: 64 surprising + 192 predictable, pool=8, d=128, 64 distractors)")
    keys, vals, is_sur = make_stream(64, 192, 8, d, seed=42)
    for mode in ["always", "surprise", "never"]:
        for sparsity in [1.0]:
            sr, pr, nw, nt = run_memory(keys, vals, is_sur, mode, sparsity, d)
            print(json.dumps({
                "gate": mode, "sparsity": sparsity,
                "surprising_recall": round(sr, 3),
                "predictable_recall": round(pr, 3),
                "writes": nw, "total_tiles": nt,
                "energy_saved_pct": round(100 * (1 - nw / nt), 1)
            }))

    print("\n== H2: sparse keys extend capacity (always-write, no gate) ==")
    print("(stream: 256 all-surprising, d=128, 64 distractors)")
    for sparsity in [1.0, 0.5, 0.25, 0.125, 0.0625]:
        keys2, vals2, is_sur2 = make_stream(256, 0, 8, d, seed=99)
        sr, pr, nw, nt = run_memory(keys2, vals2, is_sur2, "always", sparsity, d)
        print(json.dumps({
            "sparsity": sparsity,
            "recall_256": round(sr, 3),
            "writes": nw
        }))

    print("\n== H3: combined — the brain's recipe (surprise gate + sparse keys) ==")
    print("(stream: 64 surprising + 192 predictable + 64 distractors)")
    keys3, vals3, is_sur3 = make_stream(64, 192, 8, d, seed=7)
    for mode in ["always", "surprise"]:
        for sparsity in [1.0, 0.25, 0.125]:
            sr, pr, nw, nt = run_memory(keys3, vals3, is_sur3, mode, sparsity, d)
            print(json.dumps({
                "gate": mode, "sparsity": sparsity,
                "surprising_recall": round(sr, 3),
                "writes": nw, "total": nt,
                "energy_saved_pct": round(100 * (1 - nw / nt), 1),
                "quality_per_write": round(sr / max(1, nw), 5)
            }))


if __name__ == "__main__":
    main()
