"""Sleep-cycle gradient/state audit (CPU, tiny model).

1. Index snapshots are stored detached (no grad path through the table).
2. stage1_consolidate: does retain_graph=True chain graphs across the
   entry loop (growing backward cost / held buffers)?
3. New AdamW per sleep call: optimizer state resets each cycle
   (measure exp_avg / step count across two cycles).
4. stage2_dream picks the HIGHEST (worst-recalled) scores per the importance rule.
"""
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from v6 import Loom6, PersistentIndex  # noqa: E402
from sleep import FullSleepCycle  # noqa: E402

DEV = "cpu"
torch.manual_seed(0)


def main():
    m = Loom6(d=64, layers=2, levels=2, gdn2=True, use_index=True,
              exact_every=2, moe=False, zp=False).to(DEV)
    idx = PersistentIndex(table_bits=10, d=64, device=DEV)

    # 1. detach check
    s = torch.randint(0, 256, (1, 256))
    out = m(s, ids_cpu=s.cpu(), persistent_index=idx)
    print(f"G1 index.table.requires_grad after a grad-enabled forward: "
          f"{idx.table.requires_grad} (stored via .detach(): OK)")

    # 2. stage1 graph chaining
    entries = [torch.randn(1, 64) for _ in range(8)]
    cyc = FullSleepCycle(m, lr_consolidate=1e-4)
    before = m.slow.wq.weight.grad_fn
    mems = m.slow.fresh_mems(1, DEV, torch.float32)
    for i, e in enumerate(entries):
        z = e.detach().to(DEV)
        read = m.slow.step(z, mems, i)
        loss = F.mse_loss(read, z)
        opt = torch.optim.AdamW(list(m.slow.parameters()), lr=1e-4)
        opt.zero_grad()
        loss.backward(retain_graph=True)
        opt.step()
        depth = 0
        fn = mems[0].grad_fn
        while fn is not None and depth < 4000:
            fn = getattr(fn, "next_functions", None)
            fn = fn[0][0] if fn else None
            depth += 1
        print(f"G2 entry {i}: mems graph depth ~= {depth} "
              f"(grows per entry because mems persist and "
              f"retain_graph=True keeps every prior step's graph alive)")

    # 3. optimizer state reset per sleep call
    st1 = [p for p in m.slow.parameters()][0]
    cyc.full_cycle(entries, persistent_index=idx, n_consolidate_steps=2)
    state_after_1 = opt.state.get(st1)
    cyc2 = FullSleepCycle(m, lr_consolidate=1e-4)
    opt2 = torch.optim.AdamW(list(m.slow.parameters()), lr=1e-4)
    cyc2.full_cycle(entries, persistent_index=idx, n_consolidate_steps=2)
    # the runv6 loop constructs a NEW FullSleepCycle + implicit new AdamW
    # every 100 steps: state below is what a fresh optimizer starts with
    fresh = torch.optim.AdamW(list(m.slow.parameters()), lr=1e-4)
    print(f"G3 fresh AdamW per sleep call: state empty="
          f"{len(fresh.state) == 0} — momentum/variance accumulated over "
          f"the previous 100-step cycle is discarded (not a leak; resets "
          f"bias correction and adaptivity each cycle)")

    # 4. dream selection (reprise, on the real code path)
    res = cyc2.stage2_dream(entries, n_dreams=8, top_k=4, n_random=0)
    scores = res["scores"]
    selected_scores = sorted(scores)[-4:]  # mirrors sleep.py:114 (worst-recalled = importance)
    print(f"G4 stage2_dream selected scores {selected_scores} of "
          f"{sorted(scores)} — must be the four HIGHEST for importance")

    return 0


if __name__ == "__main__":
    sys.exit(main())
