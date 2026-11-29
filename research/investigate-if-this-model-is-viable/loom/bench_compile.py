"""Measure step throughput for candidate training configurations.

runwide.py at d=256 spends 1.47 s per 32 KiB step: 22.3 KB/s against a card
that should do the 844 GFLOP several times over. The profile puts the weight
on kernel count (26,537 launches per step) rather than on arithmetic, so the
candidates here are batching (fewer, larger launches) and torch.compile
(kernel fusion). Both are scheduling changes and this script measures only
bytes per second: it does not claim the compiled path is numerically the same
model.

    python bench_compile.py --variants eager,compile

Each variant warms up twice then times three steps. Run beside the live
trainer with --mem_gib low; run alone with a larger cap to test big batches.
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v6 import Loom6, PersistentIndex  # noqa: E402
from runv4 import ARMS, plant_random_repeats  # noqa: E402


def pool_branchless(pool_self, x, layer):
    """SharedPool.forward with the data-dependent skip removed.

    ``if not (topi == e).any(): continue`` is a host-side branch on tensor
    values: it cannot be captured by a graph, so it forces a graph break and
    it recompiles whenever the set of live experts changes. With 4,096 tokens
    per call every expert is live anyway, so the branch costs and saves
    nothing. This is the same arithmetic in the same order.
    """
    B, T, d = x.shape
    with torch.autocast("cuda", enabled=False):
        xf = x.float()
        probs = torch.softmax(pool_self.routers[layer](xf), dim=-1)
        topv, topi = probs.topk(pool_self.k, dim=-1)
        topv = (topv / topv.sum(-1, keepdim=True)).to(x.dtype)
    out = torch.zeros_like(x)
    for e in range(pool_self.e):
        w_e = (topv * (topi == e).to(topv.dtype)).sum(-1, keepdim=True)
        hh = x @ pool_self.w1[e]
        half = hh.shape[-1] // 2
        act = F.silu(hh[..., :half]) * hh[..., half:]
        out = out + w_e * (act @ pool_self.w2[e])
    return out


def build(a):
    torch.manual_seed(0)
    heads = max(1, a.d // 32)
    model = Loom6(d=a.d, layers=a.layers, heads=heads, tile=a.tile, **ARMS["full"]).to("cuda")
    pidx = PersistentIndex(table_bits=18, d=a.d, device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    return model, pidx, opt


def run_variant(a, tr, rng, name, compiled, branchless):
    if branchless:
        from v2 import SharedPool
        SharedPool.forward = pool_branchless
    model, pidx, opt = build(a)
    fwd = model
    if compiled:
        fwd = torch.compile(model, dynamic=False)
    model.train()

    def micro(ids_cpu, ids):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = fwd(ids, ids_cpu=ids_cpu, persistent_index=pidx)
            lg, bank_reads = out if isinstance(out, tuple) else (out, [])
            ce = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(), ids[:, 1:].reshape(-1))
            loss = ce / a.accum
            if bank_reads:
                loss = loss + 0.1 * model.predictive_coding_loss(bank_reads) / a.accum
        return loss, lg

    def one_step():
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            docs = rng.integers(0, len(tr), a.batch)
            ids = torch.stack([torch.as_tensor(tr[int(i)][0])[:1024] for i in docs])
            ids = plant_random_repeats(ids, rng, a.repeat_frac)
            ids_cpu = ids.cpu()
            ids = ids.to("cuda")
            loss, _lg = micro(ids_cpu, ids)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    try:
        t_warm = time.time()
        for _ in range(2):
            one_step()
        torch.cuda.synchronize()
        warm = time.time() - t_warm

        t0 = time.time()
        for _ in range(3):
            one_step()
        torch.cuda.synchronize()
        per = (time.time() - t0) / 3
        bps = a.batch * 1024 * a.accum / per
        rec = {"variant": name, "s_per_step": round(per, 3), "kb_per_s": round(bps / 1000, 1),
               "warm_s": round(warm, 1),
               "peak_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20, 0),
               "gb_per_hour": round(bps * 3600 / 1e9, 3)}
    except Exception as exc:  # a variant that cannot run is a result too
        rec = {"variant": name, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    del model, fwd, opt, pidx
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--repeat_frac", type=float, default=0.3)
    ap.add_argument("--mem_gib", type=float, default=3.2)
    ap.add_argument("--variants", default="eager,compile,compile_b8")
    a = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(a.mem_gib / 8.0, 0)
    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    rng = np.random.default_rng(0)
    out = []
    for spec in a.variants.split(","):
        spec = spec.strip()
        if not spec:
            continue
        compiled = spec.startswith("compile")
        branchless = "_nb" in spec
        if spec.endswith("_b8"):
            a.batch, a.accum = 8, 4
        elif spec.endswith("_b2"):
            a.batch, a.accum = 2, 16
        else:
            a.batch, a.accum = 4, 8
        rec = run_variant(a, tr, rng, spec, compiled, branchless)
        out.append(rec)
        print(json.dumps(rec), flush=True)
    print(json.dumps({"summary": out}, indent=1))


if __name__ == "__main__":
    main()
