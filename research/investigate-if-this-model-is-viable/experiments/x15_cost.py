"""X15 -- cost of full vs local vs kNN-cache at increasing sequence length."""
import json
import sys
import time

import torch

sys.path.insert(0, "experiments")
import x14_sparsekv as X


def run(mode, seq, steps=15, batch=8):
    X.KNNTB = 24
    dev = "cuda"
    m = X.LM(mode).to(dev)
    m.tokens = seq
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    # rebuild rope ranges for the requested length
    import byte_agent.model as BM
    for blk in m.blocks:
        blk.attn.rope = BM.RoPE(blk.attn.head_dim, seq, 10_000.0).to(dev)
    x = torch.randint(0, 256, (batch, seq), device=dev)
    y = torch.randint(0, 256, (batch, seq), device=dev)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        lg = m(x)
        loss = torch.nn.functional.cross_entropy(lg.reshape(-1, 260), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(steps):
        lg = m(x)
        loss = torch.nn.functional.cross_entropy(lg.reshape(-1, 260), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    return steps * batch * seq / dt, torch.cuda.max_memory_allocated() / 2**20


def main():
    out = []
    for seq in (512, 1024, 2048):
        for mode in ("full", "local", "knn"):
            try:
                tps, peak = run(mode, seq)
                out.append({"seq": seq, "mode": mode, "tok_s": round(tps, 1), "peak_mib": round(peak, 1)})
            except RuntimeError as e:
                out.append({"seq": seq, "mode": mode, "error": str(e)[:60]})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
