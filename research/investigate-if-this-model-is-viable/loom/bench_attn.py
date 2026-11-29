import json, time, torch
import torch.nn.functional as F

dev = "cuda"
d, H, HD = 128, 4, 32
SINK, WIN = 4, 128
N = 8192
REPEATS = 2

def build(block):
    """q/k/v for one document of N positions, plus per-block views."""
    torch.manual_seed(0)
    q = torch.randn(1, H, N, HD, device=dev, dtype=torch.float32)
    k = torch.randn(1, H, N, HD, device=dev, dtype=torch.float32)
    v = torch.randn(1, H, N, HD, device=dev, dtype=torch.float32)
    return q, k, v

def banded_mask(block, start, carried):
    """Query i_local at global start+i sees sinks, carried beyond i_local, and block <= i_local."""
    i = torch.arange(block, device=dev).unsqueeze(1)          # (block,1)
    cols = carried + block
    m = torch.zeros(block, SINK + cols, dtype=torch.bool, device=dev)
    m[:, :SINK] = True                                        # sinks always visible
    jj = torch.arange(carried, device=dev).unsqueeze(0)       # (1,carried)
    m[:, SINK:SINK + carried] = jj > i                        # carried: within 128-window
    j = torch.arange(block, device=dev).unsqueeze(0)
    m[:, SINK + carried:] = j <= i                            # block: causal
    return m

def run(Qb, q, k, v):
    """Serial loop over N/Qb blocks, each block is one attention invocation."""
    q_, k_, v_ = q[0], k[0], v[0]                             # (H,N,HD)
    carried_k = torch.zeros(H, 128, HD, device=dev)
    carried_v = torch.zeros(H, 128, HD, device=dev)
    sink_k = torch.zeros(H, SINK, HD, device=dev)
    sink_v = torch.zeros(H, SINK, HD, device=dev)
    nblk = N // Qb
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for b in range(nblk):
        s = b * Qb
        qs = q_[:, s:s + Qb]
        ks = k_[:, s:s + Qb]
        vs = v_[:, s:s + Qb]
        # carried KV is the tail of the previous window (zeros before start)
        prev = max(0, s - 128)
        ck = k_[:, prev:s] if s > 0 else torch.zeros(H, 0, HD, device=dev)
        cv = v_[:, prev:s] if s > 0 else torch.zeros(H, 0, HD, device=dev)
        pad = 128 - ck.shape[1]
        if pad:
            ck = torch.cat([torch.zeros(H, pad, HD, device=dev), ck], 1)
            cv = torch.cat([torch.zeros(H, pad, HD, device=dev), cv], 1)
        K = torch.cat([sink_k, ck, ks], 1).unsqueeze(0)
        V = torch.cat([sink_v, cv, vs], 1).unsqueeze(0)
        m = banded_mask(Qb, s, 128).unsqueeze(0).unsqueeze(0)
        out = F.scaled_dot_product_attention(qs.unsqueeze(0), K, V, attn_mask=m)
        carried_k, carried_v = ck, cv
    torch.cuda.synchronize()
    return time.perf_counter() - t0

q, k, v = build(N)
res = []
for Qb in (64, 128, 256, 512):
    run(Qb, q, k, v)                                          # warmup
    ts = [run(Qb, q, k, v) for _ in range(REPEATS)]
    t = min(ts)
    # attention FLOPs actually issued: dense masked block x (sink+carried+block)
    issued = 2 * 2 * H * (N // Qb) * Qb * (SINK + 128 + Qb) * HD
    res.append({"block": Qb, "sec": round(t, 4),
                "pos_per_s": round(N / t, 1),
                "issued_tflops": round(issued / t / 1e12, 3),
                "x_vs_64": None})
base = res[0]["pos_per_s"]
for r in res:
    r["x_vs_64"] = round(r["pos_per_s"] / base, 2)
print(json.dumps({"positions": N, "heads": H, "head_dim": HD, "sink": SINK, "window": WIN,
                  "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
                  "sweep": res}, indent=1))
