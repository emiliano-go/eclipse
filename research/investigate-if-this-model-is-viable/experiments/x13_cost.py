"""X13 -- cost per token for the three arms: analytic FLOPs and measured speed.

Analytic (per token, per layer, d = D, H heads, W attention width):
  dense matmuls       2 * (4 d^2 + 3 d ffn)          [qkv, out, 3 ffn]
  attention scores    4 * d * W                      [QK^T and AV, 2 ops each]
  cache read          4 * d * B                      [separate cross-attention]
  cache write pass    +1x the whole forward when the cache is built by
                      surprise ranking (a second forward pass)

Measured: tokens/second for forward+backward at the training shape, and peak
CUDA memory, so the comparison is not purely analytic.
"""
import json
import sys
import time

import torch

sys.path.insert(0, "experiments")
from x12_needle import LM, D, LAYERS, FFN, WINDOW, CACHE_B, SEQ  # noqa: E402

BATCH = 8


def analytic(width, extra_pass):
    per_layer = 2 * (4 * D * D + 3 * D * FFN) + 4 * D * width
    total = LAYERS * per_layer
    if extra_pass:
        total *= 2
    return total


def measure(mode, steps=20):
    dev = "cuda"
    model = LM(mode).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randint(0, 256, (BATCH, SEQ), device=dev)
    y = torch.randint(0, 256, (BATCH, SEQ), device=dev)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):                       # warmup
        lg = model(x)
        loss = torch.nn.functional.cross_entropy(lg.reshape(-1, 260), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(steps):
        lg = model(x)
        loss = torch.nn.functional.cross_entropy(lg.reshape(-1, 260), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**20
    toks = steps * BATCH * SEQ
    return toks / dt, peak


def main():
    width = {"full": SEQ, "local": WINDOW, "cache": WINDOW}[sys.argv[1]]
    extra = sys.argv[1] == "cache"
    tps, peak = measure(sys.argv[1])
    print(json.dumps({"mode": sys.argv[1],
                      "flops_per_token": analytic(width, extra),
                      "tokens_per_s": round(tps, 1),
                      "peak_mib": round(peak, 1)}))


if __name__ == "__main__":
    main()
