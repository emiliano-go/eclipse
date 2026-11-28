"""The v6 training run: persistent index + predictive-coding loss + sleep.

Trains the grafted model (loom5_graft.pt) with:
1. The persistent cross-stream index — snapshots survive stream boundaries;
   retrieval events at log-uniform[64,8192] distances, >=35% beyond 2048.
2. The predictive-coding loss — the bank read is graded on predicting
   k=4 tiles ahead (weight 0.1).
3. A sleep pass every 100 steps — bank entries replayed into the delta state.

Evaluates: val CE + far-copy variants at 4K (the held-out distance).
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
from v6 import Loom6, PersistentIndex, sample_far_distances  # noqa: E402
from sleep import FullSleepCycle  # noqa: E402
from runv4 import plant_random_repeats, make_variant  # noqa: E402

dev = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom5_graft.pt")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--pc_weight", type=float, default=0.1)
    ap.add_argument("--sleep_every", type=int, default=100)
    ap.add_argument("--sleep_replay", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/data/ornith-byte/loom8_v6.pt",
                    help="checkpoint path; smoke runs MUST pass --out to a "
                         "scratch name so they never clobber the real artifact")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)

    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=1024)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)

    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = Loom6(d=128, layers=8, **ck["arm_kw"]).to(dev)
    # load the graft weights; Loom6 adds pc_head on top (not in the graft)
    graft_sd = ck["model"]
    model_sd = model.state_dict()
    loaded = {k: v for k, v in graft_sd.items() if k in model_sd}
    model.load_state_dict(loaded, strict=False)
    # open the graft's gates to their trained values
    if "gates" in ck:
        for name, val in ck["gates"].items():
            if hasattr(model, "gates") and name in model.gates.names:
                model.gates.open_(name, value=val)
    print(json.dumps({"stage": "init", "loaded": len(loaded),
                      "missing": len(model_sd) - len(loaded),
                      "gates": ck.get("gates", {})}), flush=True)

    pidx = PersistentIndex(table_bits=18, d=128, device=dev)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    t0 = time.time()
    for st in range(a.steps):
        docs = rng.integers(0, len(tr), a.batch)
        ids = torch.stack([torch.as_tensor(tr[int(i)][0])[:1024] for i in docs])
        # the far-distance curriculum: synthesize repeats at log-uniform distances
        ids = plant_random_repeats(ids, rng, 0.3).to(dev)
        ids_cpu = ids.cpu()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, bank_reads = model(ids, ids_cpu=ids_cpu, persistent_index=pidx)
            ce = F.cross_entropy(logits[:, :-1].reshape(-1, 260).float(),
                                 ids[:, 1:].reshape(-1))
            pc = model.predictive_coding_loss(bank_reads)
            loss = ce + a.pc_weight * pc
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if st % 50 == 0:
            print(f"  step {st} ce {ce.item():.4f} pc {pc.item():.4f} ({time.time()-t0:.0f}s)",
                  flush=True)
        # the FULL sleep cycle: NREM consolidate + REM dream + prune
        if st > 0 and st % a.sleep_every == 0 and bank_reads:
            sleeper = FullSleepCycle(model, lr_consolidate=1e-3, lr_dream=3e-4)
            sleep_result = sleeper.full_cycle(
                bank_reads, persistent_index=pidx,
                n_consolidate_steps=4, n_dreams=min(8, len(bank_reads)), top_k=4)
            cl = sleep_result["consolidation"]["loss"]
            print(f"  [sleep] step {st}: cons={sleep_result['consolidation']['consolidated']}"
                  f" loss={cl[0]:.4f}->{cl[-1]:.4f}"
                  f" dreams={sleep_result['dreaming']['dreamed']}"
                  f" sel={sleep_result['dreaming']['selected']}"
                  f" pruned={sleep_result.get('pruning', {}).get('pruned', 0) if sleep_result.get('pruning') else 0}",
                  flush=True)
    print(json.dumps({"stage": "train_done",
                      "ms_per_step": round((time.time()-t0)*1000/a.steps, 1)}), flush=True)

    # Evaluate
    model.eval()
    with torch.no_grad():
        ces = []
        for i in range(8):
            ids = torch.as_tensor(va[i][0])[None].to(dev)
            lg, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx.clone())
            preds = lg[:, -1024:-1].reshape(-1, 260).float()
            targets = ids[:, -1023:].reshape(-1)
            ces.append(float(F.cross_entropy(preds, targets)))
        print(json.dumps({"stage": "val", "val_ce_1k": round(float(np.mean(ces)), 4)}),
              flush=True)

        gp = torch.Generator().manual_seed(1234)
        phrase = torch.randint(1, 255, (64,), generator=gp)
        for name, kwv in [("aligned", dict(put=True)),
                          ("shifted_1b", dict(put=True, shift=1)),
                          ("multi_3", dict(put=True, n_occ=3)),
                          ("no_copy", dict(put=False))]:
            s_var = make_variant(va, phrase, **kwv)
            lg, _ = model(s_var, ids_cpu=s_var.cpu(), persistent_index=pidx.clone())
            preds = lg[:, 4095:4159].reshape(-1, 260).float()
            targets = s_var[:, 4096:4160].reshape(-1)
            ce_span = float(F.cross_entropy(preds, targets))
            print(json.dumps({"stage": "far_4k", "variant": name,
                              "ce_span": round(ce_span, 4)}), flush=True)

        # CLOSE-RANGE: within training distances (copy at ~448 bytes back)
        def make_close(va, phrase, put, distance=512, total=960):
            buf, i, n = [], 0, 0
            while n < total:
                buf.append(torch.as_tensor(va[i % len(va)][0]))
                n += buf[-1].shape[0]
                i += 1
            s = torch.cat(buf)[:total].clone()
            s[distance:distance+64] = phrase
            if put:
                s[64:128] = phrase
            return s[None].to(dev)

        for name, kwv in [("aligned_close", dict(put=True)),
                          ("no_copy_close", dict(put=False))]:
            s_var = make_close(va, phrase, **kwv)
            lg_c, _ = model(s_var, ids_cpu=s_var.cpu(), persistent_index=pidx.clone())
            preds_c = lg_c[:, 511:575].reshape(-1, 260).float()
            targets_c = s_var[:, 512:576].reshape(-1)
            ce_close = float(F.cross_entropy(preds_c, targets_c))
            print(json.dumps({"stage": "close_512", "variant": name,
                              "ce_span": round(ce_close, 4)}), flush=True)

    torch.save({"model": model.state_dict(), "arm": "v6_full",
                "index": {"table": pidx.table, "seen": pidx.seen,
                          "fp": pidx.fp, "age": pidx.age, "tick": pidx.tick},
                "gates": ck.get("gates", {}),
                "steps": a.steps, "pc_weight": a.pc_weight},
               a.out)
    print(json.dumps({"stage": "done"}), flush=True)


if __name__ == "__main__":
    main()
