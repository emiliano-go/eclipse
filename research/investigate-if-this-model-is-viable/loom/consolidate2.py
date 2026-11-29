"""Aligned consolidation: distill the memory-on model into the memory-off one.

Why the old objective could not work
------------------------------------
sleep.py stage1_consolidate minimises F.mse_loss(read, z) where
read = slow.step(z, mems, i). So it trains read_proj to RECONSTRUCT the tile
summary z. But read is not an output: it is added to the input embedding of the
next tile. The term therefore teaches the model to inject a reconstruction of
its own summary into the residual stream, which is not a next-byte objective at
all. Measured consequence: read_proj.weight moved 41% toward echoing z and
held-out BPB ROSE (+0.153 at lr 1e-3, +0.0014 at 1e-5).

What consolidation should be
----------------------------
Knowledge seeding as the paper defines it: teacher = the model WITH long-range
memory available, student = the same weights WITHOUT it, and the student learns
to reproduce the teacher's next-byte distribution. That objective is aligned by
construction (it is a prediction objective), and it can only be satisfied by
making the memory interface carry predictive information. It is also the recipe
with repeated measured success for making an organ actually used: KL to the
dense arm with the backbone frozen (DeepSeek-V3.2 indexer warm-up).

If the organs carry nothing, teacher == student and KL is zero, so
consolidation becomes a no-op instead of a destroyer. That is the honest
failure mode we want.
"""
import argparse
import contextlib
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v7 import Loom7  # noqa: E402

dev = "cuda"


def load(path):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = Loom7(d=128, layers=8, **ck["arm_kw"]).to(dev)
    m.load_state_dict(ck["model"])
    for n, v in ck.get("gates", {}).items():
        if n in m.gates.names:
            m.gates.open_(n, value=v)
    return m


@contextlib.contextmanager
def memory_off(model):
    """Teacher/student split: same weights, long-range organs silenced."""
    saved = {n: model.gates.value(n) for n in model.gates.names}
    for n in model.gates.names:
        if "bank" in n:
            model.gates.open_(n, value=0.0)
    orig = model.slow.step if model.slow is not None else None
    if orig is not None:
        def _zero(z, mems, ti):
            return torch.zeros_like(orig(z, mems, ti))
        model.slow.step = _zero
    try:
        yield
    finally:
        for n, v in saved.items():
            model.gates.open_(n, value=v)
        if orig is not None:
            model.slow.step = orig


def logits(model, ids):
    """Grad-preserving by default: the student needs a graph, the teacher is
    wrapped in no_grad at its call sites."""
    lg, _ = model(ids, ids_cpu=ids.cpu())
    return lg.float()


def per_doc_ce(model, docs, n):
    out = []
    for i in range(n):
        ids = torch.as_tensor(docs[i][0])[None].to(dev)
        with torch.no_grad():
            lg = logits(model, ids)
        out.append(float(F.cross_entropy(lg[0, :-1].reshape(-1, 260),
                                        ids[0, 1:].reshape(-1))))
    return np.asarray(out)


def gate_stat(ce_before, ce_after, worst_tol=0.005, mean_tol=-0.005):
    """Verifier-resistant keep/discard on paired per-doc deltas."""
    d = ce_after - ce_before
    n = len(d)
    m = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("inf")
    lower1 = m - se
    return {"mean_delta": round(m, 5), "worst_doc": round(float(d.max()), 5),
            "lower1": round(lower1, 5),
            "keep": bool(lower1 < mean_tol and float(d.max()) <= worst_tol),
            "keep_any": bool(lower1 < 0.0 and float(d.max()) <= worst_tol)}


def surprise_tiles(model, tr, n_pool, seq_len, keep):
    """Dream about its OWN training data: pick the tiles it predicts worst."""
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(tr), n_pool)
    scored = []
    with torch.no_grad():
        for i in idx:
            ids = torch.as_tensor(tr[int(i)][0])[:seq_len][None].to(dev)
            lg = logits(model, ids)
            ce = float(F.cross_entropy(lg[0, :-1].reshape(-1, 260),
                                       ids[0, 1:].reshape(-1)))
            scored.append((ce, ids))
    scored.sort(key=lambda kv: -kv[0])
    return [x for _, x in scored[:keep]]


def consolidate(model, tiles, steps, lr, temp, objective="ce"):
    """Write only through the memory interface, on an aligned objective.

    objective="ce": plain next-byte CE on the rehearsed tiles with every other
    parameter frozen. This is rehearsal-as-consolidation: the model dreams about
    the bytes it predicts worst, and only the memory interface may change, so
    catastrophic forgetting is structurally impossible for the rest of the net.

    objective="kl": KL(memory-on || memory-off). Kept for comparison, but the
    ablation says the teacher's advantage is 0.013 nats and it lives in exactly
    the parameters being trained, so this is close to circular.
    """
    if model.slow is None or not tiles:
        return {"steps": 0, "kl_before": None, "kl_after": None}
    params = [p for p in model.slow.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    before = None
    for st in range(steps):
        tot, nb = 0.0, 0
        for ids in tiles:
            if objective == "kl":
                with torch.no_grad():
                    t_logits = logits(model, ids)
                with memory_off(model):
                    s_logits = logits(model, ids)
                t_lp = F.log_softmax(t_logits[:, :-1].reshape(-1, 260) / temp, -1)
                s_lp = F.log_softmax(s_logits[:, :-1].reshape(-1, 260) / temp, -1)
                loss = F.kl_div(s_lp, t_lp, log_target=True,
                                reduction="batchmean") * (temp ** 2)
            else:
                lg = logits(model, ids)
                loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(),
                                       ids[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot += float(loss)
            nb += 1
            if before is None:
                before = tot / nb
        print(json.dumps({"stage": "consolidate", "step": st,
                          "kl": round(tot / max(1, nb), 6)}), flush=True)
    return {"steps": steps, "kl_before": round(before or 0.0, 6),
            "kl_after": round(tot / max(1, nb), 6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom8_v7.pt")
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--pool", type=int, default=12)
    ap.add_argument("--keep", type=int, default=6)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--temp", type=float, default=2.0)
    ap.add_argument("--val_docs", type=int, default=32)
    ap.add_argument("--out", default="/data/ornith-byte/consolidate2.pt")
    ap.add_argument("--objective", default="ce", choices=["ce", "kl"])
    a = ap.parse_args()

    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    model = load(a.ckpt).eval()

    tiles = surprise_tiles(model, tr, a.pool, a.seq_len, a.keep)
    ce0 = per_doc_ce(model, va, a.val_docs)
    res = consolidate(model, tiles, a.steps, a.lr, a.temp, a.objective)
    ce1 = per_doc_ce(model, va, a.val_docs)
    guard = gate_stat(ce0, ce1)
    print(json.dumps({"stage": "result", "ckpt": a.ckpt, "lr": a.lr,
                      "steps": a.steps, "tiles": len(tiles),
                      "kl_before": res["kl_before"],
                      "kl_after": res["kl_after"],
                      "ce_before": round(float(ce0.mean()), 5),
                      "ce_after": round(float(ce1.mean()), 5),
                      "objective": a.objective, **guard}),
          flush=True)
    if guard["keep"]:
        torch.save({"model": model.state_dict()}, a.out)
        print(json.dumps({"stage": "saved", "path": a.out}), flush=True)


if __name__ == "__main__":
    main()

