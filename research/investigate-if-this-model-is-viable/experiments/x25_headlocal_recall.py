"""X25 -- the head-local repair on the task it was designed for.

KV recall: needle keys/values planted 100-200 bytes outside a 64-byte window.
Window-only attention scores chance here (0.047 in section 25); full attention
scores 1.000. This asks whether giving ONE of four heads full attention is
enough, as 2611.21917 reports at 8B scale.

Arms: --full-heads 0 (all window) vs 1 (head 0 global), identical budget.
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "experiments")
from x14_sparsekv import make_batch  # noqa: E402
import x24_headlocal as X  # noqa: E402


def acc(logits, Xb, A):
    pred = logits.argmax(-1)
    cor = tot = 0
    for b, ans in enumerate(A):
        for p in ans:
            cor += int(pred[b, p - 1] == Xb[b, p]); tot += 1
    return cor / max(tot, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-heads", type=int, default=1)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--save", default="")
    ap.add_argument("--resume", default="")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0); rng = np.random.default_rng(0)
    model = X.LM(a.full_heads).to(dev)
    import byte_agent.model as BM
    for blk in model.blocks:
        blk.attn.rope = BM.RoPE(blk.attn.head_dim, a.seq, 10_000.0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
    t0 = time.time()
    for step in range(a.steps):
        Xb, Y, A, P = make_batch(rng, a.batch)
        Xb, Y = Xb.to(dev), Y.to(dev)
        lg = model(Xb)
        loss = F.cross_entropy(lg.reshape(-1, 260), Y.reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
        if a.save and step and step % 500 == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict()}, a.save)
        if step % 250 == 0:
            print(f"  [full={a.full_heads}] step {step:4d} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    accs = []
    with torch.no_grad():
        for _ in range(10):
            Xb, Y, A, P = make_batch(np.random.default_rng(999), 16)
            Xb = Xb.to(dev)
            accs.append(acc(model(Xb), Xb, A))
    print(json.dumps({"full_heads": a.full_heads, "steps": a.steps, "seq": a.seq,
                      "acc": round(float(np.mean(accs)), 3),
                      "params": sum(p.numel() for p in model.parameters()),
                      "secs": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
