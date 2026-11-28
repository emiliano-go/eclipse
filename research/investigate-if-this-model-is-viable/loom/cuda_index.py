#!/usr/bin/env python3
"""
Fused CUDA kernel for the LOOM rolling-index lookup + injection.

Replaces the per-step Python path:

    for each of B*T positions:
        key   = tuple(8 byte ids)              # Python tuple construction
        slot  = index_dict.get(key)            # dict lookup
        if slot is not None and seen[b, slot] > 0:
            raw   = idx_table[b, slot, :]                  # (d,)
            gate  = torch.sigmoid(gate_w.T @ raw)          # kernel launch
            val   = torch.tanh(proj_w @ raw)               # kernel launch
            emb[b, t, :] += val * gate * seen              # kernel launch
      -> ~512 dict lookups + ~200 launches per step, 112 ms

with ONE kernel launch per (batch, tile) pair that does
gather -> gate -> projection -> fused add in registers/shared memory.

Math (identical to the reference):

    slot = hashed[b, t] % tbl_size
    raw  = idx_table[b, slot, :]                    # (d,)
    seen = idx_seen[b, slot]
    if seen > 0:
        gate = sigmoid(dot(gate_w, raw))
        val  = tanh(proj_w @ raw)                   # (d,) = (d,d) @ (d,)
        out[b, t, :] = emb[b, t, :] + val * gate * seen
    else:
        out[b, t, :] = emb[b, t, :]

Kernel layout
-------------
* grid  = (T / TILE_T, B)  -> one thread block per (batch, tile) pair
* block = 128 threads = 4 warps
* Phase 0: cooperatively load the tile's hashes + seen flags into shared memory.
* Phase 1: cooperatively gather the tile's raw snapshots into shared memory
           (float4 vectorised, 4 positions per pass).  Positions with
           seen == 0 are skipped entirely -- the sparse fast path.
* Phase 2: warp w owns positions w, w+4, w+8, ... of the tile.  It computes
           the gate dot product with a warp butterfly reduction, then the
           (d,d) x (d,) projection as 128 warp-level dot products (lane l
           accumulates j = l, l+32, l+64, l+96 so every proj_w read is
           coalesced), staging each 32-wide result chunk through shared
           memory so the global write is coalesced too.

TILE_T was measured, not guessed: the kernel is latency-bound on a sparse
stream, so block count is the whole game (see --tile).  On an RTX 3070 with
B=8/T=1024 and 15% of positions live:
    TILE_T=64 -> 128 blocks : 0.364 ms
    TILE_T=32 -> 256 blocks : 0.225 ms
    TILE_T=16 -> 512 blocks : 0.161 ms
    TILE_T= 8 ->1024 blocks : 0.131 ms
    TILE_T= 4 ->2048 blocks : 0.106 ms   <- default
Dense worst case (every position live): 0.308 ms.

The floor for this structure is n_active * d * d * 4 bytes of proj_w re-reads
(~79 MB at 1229 live positions); batching several live positions per warp
against one proj_w read would cut that ~3x if it is ever needed.

Usage
-----
    python cuda_index.py                 # verify + benchmark (cuda backend)
    python cuda_index.py --backend triton
    python cuda_index.py --quick
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

import torch

# --------------------------------------------------------------------------- #
# problem shape
# --------------------------------------------------------------------------- #
D = 128            # model width
TILE_T = 4         # positions per thread block  (T / TILE_T blocks per batch)
THREADS = 128      # 4 warps

B_DEFAULT = 8
T_DEFAULT = 1024
TBL_SIZE = 1 << 18     # 262144 slots -- "large table"
N_UNIQUE = 1024        # ~1024 live keys in a stream


# --------------------------------------------------------------------------- #
# 1. CUDA kernel via torch.utils.cpp_extension.load_inline
# --------------------------------------------------------------------------- #
CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

#define D_DIM      128
#define N_THREADS  128
#define N_WARPS    (N_THREADS / 32)
#define TILE_POS   @TILE_POS@

__device__ __forceinline__ float warp_allsum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// One block per (batch, tile).
__global__ void __launch_bounds__(N_THREADS)
fused_index_inject_kernel(const float* __restrict__ idx_table,   // (B, TBL, d)
                          const int64_t* __restrict__ hashed,    // (B, T)
                          const float* __restrict__ idx_seen,    // (B, TBL)
                          const float* __restrict__ gate_w,      // (d, 1)
                          const float* __restrict__ proj_w,      // (d, d)
                          const float* __restrict__ emb,         // (B, T, d)
                          float* __restrict__ out,               // (B, T, d)
                          const int B, const int T, const int TBL)
{
    __shared__ float sraw[TILE_POS][D_DIM];     // 64 * 128 * 4 = 32 KB
    __shared__ int   sslot[TILE_POS];
    __shared__ float sseen[TILE_POS];
    __shared__ float svals[N_WARPS][32];        // projection staging

    const int b  = blockIdx.y;
    const int t0 = blockIdx.x * TILE_POS;

    const int    tid  = threadIdx.x;
    const int    warp = tid >> 5;
    const int    lane = tid & 31;

    const float* seen_row   = idx_seen + (size_t)b * TBL;
    const float* table_base = idx_table;

    // ---------------- Phase 0: hashes + seen flags ----------------
    for (int p = tid; p < TILE_POS; p += N_THREADS) {
        const int t = t0 + p;
        if (t >= T) { sslot[p] = -1; sseen[p] = 0.f; continue; }
        int64_t m = hashed[(size_t)b * T + t] % (int64_t)TBL;
        if (m < 0) m += TBL;                       // python-style positive modulo
        sslot[p] = (int)m;
        sseen[p] = seen_row[m];
    }
    __syncthreads();

    // ---------------- Phase 1: cooperative gather (float4) ----------------
    // 128 threads -> up to 4 positions per pass, one lane = one float4 (16 B).
    const int pos_per_pass = (TILE_POS < N_WARPS) ? TILE_POS : N_WARPS;
    for (int base = 0; base < TILE_POS; base += pos_per_pass) {
        const int p = base + warp;                 // position handled by this warp
        if (warp < pos_per_pass && p < TILE_POS && sseen[p] > 0.f && sslot[p] >= 0) {
            const float4* src = reinterpret_cast<const float4*>(
                table_base + ((size_t)b * TBL + (size_t)sslot[p]) * D_DIM);
            reinterpret_cast<float4*>(&sraw[p][0])[lane] = src[lane];
        }
    }
    __syncthreads();

    // ---------------- Phase 2: gate + projection + fused add ----------------
    // gate_w is (d, 1); it is a plain d-length vector.
    float gw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) gw[i] = gate_w[lane + 32 * i];

    for (int p = warp; p < TILE_POS; p += N_WARPS) {
        const int t = t0 + p;
        if (t >= T) continue;
        const size_t o_base = ((size_t)b * T + t) * D_DIM;
        const float sv = sseen[p];

        // sparse fast path: no prior write -> out row is a straight copy of emb
        if (sv <= 0.f || sslot[p] < 0) {
            reinterpret_cast<float4*>(out + o_base)[lane] =
                reinterpret_cast<const float4*>(emb + o_base)[lane];
            continue;
        }

        // raw vector: 4 components per lane, resident in registers
        float r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) r[i] = sraw[p][lane + 32 * i];

        // gate = sigmoid(dot(gate_w, raw))
        float g = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) g += gw[i] * r[i];
        g = warp_allsum(g);
        const float scale = (1.f / (1.f + __expf(-g))) * sv;

        // val = tanh(proj_w @ raw); tanh applied after the fused add scaling.
#pragma unroll
        for (int c = 0; c < D_DIM / 32; ++c) {
#pragma unroll
            for (int tt = 0; tt < 32; ++tt) {
                const int o = c * 32 + tt;
                float acc = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    acc += __ldg(proj_w + (size_t)o * D_DIM + lane + 32 * i) * r[i];
                acc = warp_allsum(acc);            // every lane now holds val[o]
                if (lane == 0) svals[warp][tt] = acc;
            }
            __syncwarp();
            const int o = c * 32 + lane;
            out[o_base + o] = emb[o_base + o] + tanhf(svals[warp][lane]) * scale;
            __syncwarp();
        }
    }
}

torch::Tensor fused_index_inject(torch::Tensor idx_table,
                                 torch::Tensor hashed,
                                 torch::Tensor idx_seen,
                                 torch::Tensor gate_w,
                                 torch::Tensor proj_w,
                                 torch::Tensor emb,
                                 int64_t tbl_size)
{
    TORCH_CHECK(idx_table.is_cuda(), "idx_table must be CUDA");
    TORCH_CHECK(idx_table.scalar_type() == torch::kFloat32, "idx_table must be float32");
    TORCH_CHECK(hashed.scalar_type() == torch::kInt64, "hashed must be int64");
    TORCH_CHECK(idx_seen.scalar_type() == torch::kFloat32, "idx_seen must be float32");
    TORCH_CHECK(gate_w.scalar_type() == torch::kFloat32, "gate_w must be float32");
    TORCH_CHECK(proj_w.scalar_type() == torch::kFloat32, "proj_w must be float32");
    TORCH_CHECK(emb.scalar_type() == torch::kFloat32, "emb must be float32");

    auto table = idx_table.contiguous();
    auto hs    = hashed.contiguous();
    auto seen  = idx_seen.contiguous();
    auto gwd   = gate_w.contiguous();
    auto pwd   = proj_w.contiguous();
    auto e     = emb.contiguous();

    const int B = (int)hs.size(0);
    const int T = (int)hs.size(1);
    const int TBL = (int)tbl_size;

    TORCH_CHECK((int)table.size(0) == B && (int)table.size(2) == D_DIM,
                "idx_table must be (B, tbl, 128)");
    TORCH_CHECK((int)table.size(1) >= TBL, "idx_table narrower than tbl_size");
    TORCH_CHECK((int)seen.size(0) == B && (int)seen.size(1) >= TBL,
                "idx_seen must be (B, tbl)");
    TORCH_CHECK(gwd.numel() == D_DIM, "gate_w must hold d floats");
    TORCH_CHECK(pwd.numel() == D_DIM * D_DIM, "proj_w must be (d, d)");

    auto out = torch::empty_like(e);
    dim3 grid((T + TILE_POS - 1) / TILE_POS, B, 1);
    auto stream = at::cuda::getCurrentCUDAStream();

    fused_index_inject_kernel<<<grid, N_THREADS, 0, stream>>>(
        table.data_ptr<float>(),
        (const int64_t*)hs.data_ptr<int64_t>(),
        seen.data_ptr<float>(),
        gwd.data_ptr<float>(),
        pwd.data_ptr<float>(),
        e.data_ptr<float>(),
        out.data_ptr<float>(),
        B, T, TBL);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

CPP_DECL = r"""
torch::Tensor fused_index_inject(torch::Tensor idx_table,
                                 torch::Tensor hashed,
                                 torch::Tensor idx_seen,
                                 torch::Tensor gate_w,
                                 torch::Tensor proj_w,
                                 torch::Tensor emb,
                                 int64_t tbl_size);
"""


def build_cuda_module(verbose: bool = False):
    """Compile (and cache) the CUDA extension. Raises on any failure."""
    from torch.utils.cpp_extension import load_inline

    cap = torch.cuda.get_device_capability(0)
    arch = f"arch=compute_{cap[0]}{cap[1]},code=sm_{cap[0]}{cap[1]}"
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{cap[0]}.{cap[1]}")

    src = CUDA_SRC.replace("@TILE_POS@", str(TILE_T))
    assert "@TILE_POS@" not in src

    return load_inline(
        name=f"loom_fused_index_t{TILE_T}",
        cpp_sources=CPP_DECL,
        cuda_sources=src,
        functions=["fused_index_inject"],
        extra_cuda_cflags=["-O3", "-gencode", arch, "--use_fast_math", "-std=c++17"],
        verbose=verbose,
    )


# --------------------------------------------------------------------------- #
# 2. Triton fallback
# --------------------------------------------------------------------------- #
def build_triton_fn():
    """Return a callable(idx_table, hashed, idx_seen, gate_w, proj_w, emb, tbl) -> tensor."""
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _kern(idx_table, hashed, idx_seen, gate_w, proj_w, emb, out,
              T, TBL,
              D: tl.constexpr, BLOCK_D: tl.constexpr):
        pid = tl.program_id(0)
        b = pid // T
        t = pid % T
        offs = tl.arange(0, BLOCK_D)
        h = tl.load(hashed + pid).to(tl.int64)
        slot = (h % TBL).to(tl.int32)
        sv = tl.load(idx_seen + b * TBL + slot)
        em = tl.load(emb + pid.to(tl.int64) * D + offs)
        if sv > 0.0:
            raw = tl.load(idx_table + (b * TBL + slot).to(tl.int64) * D + offs)
            g = tl.sum(tl.load(gate_w + offs) * raw)
            gate = 1.0 / (1.0 + tl.exp(-g))
            w = tl.load(proj_w + offs[:, None] * D + offs[None, :])
            val = libdevice.tanh(tl.sum(w * raw[None, :], axis=1))
            em = em + val * (gate * sv)
        tl.store(out + pid.to(tl.int64) * D + offs, em)

    def run(idx_table, hashed, idx_seen, gate_w, proj_w, emb, tbl_size):
        B, T = hashed.shape
        out = torch.empty_like(emb)
        grid = (B * T,)
        _kern[grid](idx_table, hashed, idx_seen, gate_w.reshape(-1).contiguous(),
                    proj_w.contiguous(), emb, out, T, tbl_size,
                    D=D, BLOCK_D=D, num_warps=4)
        return out

    return run


def build_triton_module():
    """Compatibility shim so both backends expose the same signature."""
    run = build_triton_fn()

    class _Mod:
        @staticmethod
        def fused_index_inject(*a):
            return run(*a)

    return _Mod


# --------------------------------------------------------------------------- #
# 3. References
# --------------------------------------------------------------------------- #
def reference_torch(idx_table, hashed, idx_seen, gate_w, proj_w, emb, tbl_size):
    """Vectorised torch reference -- same math, what the kernel must match."""
    B, T = hashed.shape
    slot = (hashed % tbl_size).long()
    bidx = torch.arange(B, device=hashed.device).view(B, 1).expand(B, T)

    raw = idx_table[bidx.reshape(-1), slot.reshape(-1), :].view(B, T, D)
    seen = idx_seen[bidx.reshape(-1), slot.reshape(-1)].view(B, T)

    g = (raw * gate_w.reshape(1, 1, D)).sum(-1)          # (B, T)
    gate = torch.sigmoid(g)
    val = torch.tanh(raw @ proj_w.t())                    # (B, T, d)

    scale = (gate * seen).unsqueeze(-1)
    active = (seen > 0).unsqueeze(-1)
    return emb + torch.where(active, val * scale, torch.zeros_like(val))


def reference_python_loop(idx_table, hashed, idx_seen, gate_w, proj_w, emb, tbl_size,
                          index_dict=None):
    """
    The slow path being replaced: per position build the 8-byte tuple key, look it
    up in a Python dict, and on a hit run three separate torch ops.
    """
    B, T = hashed.shape
    h_cpu = hashed.cpu()
    seen_cpu = idx_seen.cpu()
    out = emb.clone()

    if index_dict is None:
        index_dict = {}
        for h in torch.unique(h_cpu).tolist():
            index_dict[tuple(int(x) for x in h.to_bytes(8, "little", signed=False))] = \
                int(h % tbl_size)

    gw = gate_w.reshape(1, D)     # (1, d)
    touched = 0
    for b in range(B):
        for t in range(T):
            h = int(h_cpu[b, t])
            key = h.to_bytes(8, "little", signed=False)
            slot = index_dict.get(tuple(key))
            if slot is None:
                continue
            sv = float(seen_cpu[b, slot])
            if sv <= 0.0:
                continue
            raw = idx_table[b, slot]                      # (d,)
            gate = torch.sigmoid(gw @ raw)                # launch
            val = torch.tanh(proj_w @ raw)                # launch
            out[b, t] += val * gate.item() * sv           # launch
            touched += 1
    return out, touched


# --------------------------------------------------------------------------- #
# 4. Data generation
# --------------------------------------------------------------------------- #
def make_inputs(B=B_DEFAULT, T=T_DEFAULT, tbl_size=TBL_SIZE, n_unique=N_UNIQUE,
                hit_prob=0.15, seed=0, device="cuda"):
    """
    Sparse pattern: n_unique live keys modulate tbl_size = 2^18 slots; only
    hit_prob of the B*T positions reference a live key (the rest are unseen
    hashes that map to slots with seen == 0).
    """
    g = torch.Generator(device="cpu").manual_seed(seed)

    # live keys: distinct 63-bit values
    keys = torch.randint(0, 1 << 62, (n_unique,), generator=g, dtype=torch.int64)
    keys = torch.unique(keys)

    # per-position hashes: hit_prob pick a live key, else a fresh unseen hash
    Bt = B * T
    pick = torch.rand(Bt, generator=g)
    idx = torch.randint(0, keys.numel(), (Bt,), generator=g)
    fresh = torch.randint(0, 1 << 62, (Bt,), generator=g, dtype=torch.int64)
    hashed = torch.where(pick < hit_prob, keys[idx], fresh).view(B, T)

    idx_table = torch.randn(B, tbl_size, D, generator=g, dtype=torch.float32) * 0.5
    idx_seen = torch.zeros(B, tbl_size, dtype=torch.float32)

    # mark the slots that live keys land on
    slot = hashed % tbl_size
    bidx = torch.arange(B).view(B, 1).expand(B, T)
    live = pick.view(B, T) < hit_prob
    idx_seen[bidx[live], slot[live]] = 1.0

    gate_w = torch.randn(D, 1, generator=g, dtype=torch.float32) * (1.0 / D ** 0.5)
    proj_w = torch.randn(D, D, generator=g, dtype=torch.float32) * (1.0 / D ** 0.5)
    emb = torch.randn(B, T, D, generator=g, dtype=torch.float32)

    dev = torch.device(device)
    out = dict(
        idx_table=idx_table.to(dev),
        hashed=hashed.to(dev),
        idx_seen=idx_seen.to(dev),
        gate_w=gate_w.to(dev),
        proj_w=proj_w.to(dev),
        emb=emb.to(dev),
        tbl_size=tbl_size,
    )
    n_live = int(live.sum())
    out["_stats"] = dict(n_unique=int(keys.numel()), n_active=n_live,
                         total_positions=Bt)
    return out


# --------------------------------------------------------------------------- #
# 5. Timing / verification
# --------------------------------------------------------------------------- #
def timeit(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main():
    global TILE_T

    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["auto", "cuda", "triton"], default="auto")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--quick", action="store_true", help="skip the slow-path benchmark")
    ap.add_argument("--tile", type=int, default=TILE_T,
                    help="positions per thread block (4,8,16,32,64 -- see module docstring)")
    ap.add_argument("--verbose-build", action="store_true")
    args = ap.parse_args()
    TILE_T = args.tile

    if not torch.cuda.is_available():
        print("FATAL: CUDA not available -- cannot benchmark the GPU kernel.")
        return 2

    dev_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print("=" * 78)
    print("LOOM fused index kernel -- gather + gate + proj + add in one launch")
    print("=" * 78)
    print(f"torch {torch.__version__} (cuda {torch.version.cuda}) | "
          f"{dev_name} sm_{cap[0]}{cap[1]}")

    data = make_inputs()
    stats = data.pop("_stats")
    print(f"B={B_DEFAULT} T={T_DEFAULT} d={D} tbl={TBL_SIZE} "
          f"unique_keys={stats['n_unique']} active_positions={stats['n_active']}"
          f"/{stats['total_positions']} ({100*stats['n_active']/stats['total_positions']:.1f}%)")
    print(f"grid = {T_DEFAULT // TILE_T} tiles x {B_DEFAULT} batches = "
          f"{B_DEFAULT * (T_DEFAULT // TILE_T)} blocks, {THREADS} threads "
          f"({TILE_T} positions/block)")

    # ---- build the fused backend -------------------------------------------
    backend = args.backend
    module = None
    if backend in ("auto", "cuda"):
        try:
            print("\n[1/2] compiling CUDA extension via load_inline ...", flush=True)
            t0 = time.time()
            module = build_cuda_module(verbose=args.verbose_build)
            print(f"      compiled + loaded in {time.time()-t0:.1f}s")
            backend = "cuda"
        except Exception:
            print("      CUDA extension failed:")
            traceback.print_exc(limit=3)
            if backend == "cuda":
                return 1
            backend = "triton"

    if module is None:
        try:
            print("\n[1/2] building Triton fallback ...", flush=True)
            module = build_triton_module()
            backend = "triton"
            print("      Triton kernel ready")
        except Exception:
            print("      Triton fallback failed:")
            traceback.print_exc(limit=3)
            print("\nNEITHER backend works. Needed: nvcc matching torch's CUDA "
                  f"{torch.version.cuda}, or triton.")
            return 1

    fused = lambda: module.fused_index_inject(
        data["idx_table"], data["hashed"], data["idx_seen"],
        data["gate_w"], data["proj_w"], data["emb"], data["tbl_size"])

    # ---- correctness -------------------------------------------------------
    print(f"\n[2/2] verification against the vectorised torch reference")
    ref = reference_torch(**data)
    got = fused()
    torch.cuda.synchronize()
    assert got.shape == ref.shape, (got.shape, ref.shape)
    assert got.dtype == ref.dtype, (got.dtype, ref.dtype)

    diff = (got - ref).abs()
    max_abs = diff.max().item()
    denom = ref.abs().clamp_min(1e-6)
    max_rel = (diff / denom).max().item()
    active_mask = data["idx_seen"][
        torch.arange(B_DEFAULT, device="cuda").view(B_DEFAULT, 1).expand(B_DEFAULT, T_DEFAULT),
        (data["hashed"] % data["tbl_size"]).long()] > 0
    changed = (got[active_mask] - data["emb"][active_mask]).abs().sum().item()
    untouched_ok = torch.equal(got[~active_mask], data["emb"][~active_mask])

    tol = 2e-4
    ok = max_abs < tol and untouched_ok
    print(f"      max |kernel - ref|   = {max_abs:.3e}   (tol {tol:.0e})")
    print(f"      max relative error  = {max_rel:.3e}")
    print(f"      inactive positions  = untouched: {untouched_ok}")
    print(f"      injected mass (sum|out-emb| over active) = {changed:.3f}")
    print(f"      VERDICT: {'PASS' if ok else 'FAIL'}")
    if not ok:
        bad = (diff > tol).nonzero()
        print(f"      first mismatches: {bad[:5].tolist()}")
        return 1

    # ---- benchmark ---------------------------------------------------------
    print("\n" + "-" * 78)
    print("BENCHMARK")
    print("-" * 78)

    t_fused = timeit(fused, warmup=20, iters=args.iters)
    print(f"fused kernel ({backend:6s})        : {t_fused:8.3f} ms / step")

    # gather-only cost of the fused path's dominant traffic, for reference
    t_ref_torch = timeit(lambda: reference_torch(**data), warmup=10, iters=args.iters)
    print(f"vectorised torch reference      : {t_ref_torch:8.3f} ms / step")

    if not args.quick:
        d_cpu = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in data.items()}
        torch.cuda.synchronize()
        t0 = time.time()
        out_slow, touched = reference_python_loop(**d_cpu)
        t_slow = time.time() - t0
        cpu_diff = (out_slow - ref.cpu()).abs().max().item()
        print(f"python-loop reference (1 run)   : {t_slow*1000:8.3f} ms / step"
              f"   ({touched} hits, max|diff| vs gpu ref = {cpu_diff:.3e})")
        slow_ms = t_slow * 1000.0
    else:
        slow_ms = 112.0
        print(f"python-loop reference           : {slow_ms:8.3f} ms / step (assumed)")

    speedup = slow_ms / t_fused
    print("-" * 78)
    print(f"speedup vs python loop          : {speedup:8.1f}x")
    print(f"target < 1.000 ms               : {'MET' if t_fused < 1.0 else 'MISSED'} "
          f"({t_fused:.3f} ms)")

    # effective bandwidth sanity check
    n_active = stats["n_active"]
    bytes_moved = n_active * (D * 4 * 2 + D * D * 4 + D * 4) + B_DEFAULT * T_DEFAULT * D * 4 * 2
    bw = bytes_moved / (t_fused * 1e-3) / 1e9
    print(f"approx traffic {bytes_moved/1e6:.1f} MB -> {bw:.0f} GB/s effective")

    # ---- scaling check -----------------------------------------------------
    print("\nscaling (same kernel, larger T):")
    for TT in (1024, 2048, 4096):
        d2 = make_inputs(T=TT)
        d2.pop("_stats")
        t2 = timeit(lambda: module.fused_index_inject(
            d2["idx_table"], d2["hashed"], d2["idx_seen"],
            d2["gate_w"], d2["proj_w"], d2["emb"], d2["tbl_size"]), warmup=10, iters=20)
        print(f"  B=8 T={TT:5d}: {t2:7.3f} ms  ({t2/TT*1000:6.1f} us per 1k positions)")

    print("\nDONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
