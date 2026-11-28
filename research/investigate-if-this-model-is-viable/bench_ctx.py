"""Full-assembly context benchmark — review item A, exactly as specified.

For each context length: prefill throughput (separate), decode latency
mean/p50/p95 per byte and throughput, PEAK TOTAL memory, and the analytic
state breakdown (window / matrices / bank / index bytes per entry, dtype
labelled). Runs the full assembly and the window-only baseline side by side,
because the review's table demands both rows and forbids mixing them up.

  python loom/bench_ctx.py --full /data/ornith-byte/loom2_full_e4.pt \
                          --base /data/ornith-byte/loom2_base.pt \
                          --contexts 1024 4096 8192 16384 65536 262144 1048576
"""
import argparse
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from v2 import Loom2  # noqa: E402
from decode import DecState, prefill, decode_step, flush  # noqa: E402


def build_stream(ds, total, start_doc=0):
    buf, i, n = [], start_doc, 0
    while n < total:
        s = torch.as_tensor(ds[i % len(ds)][0])
        buf.append(s)
        n += s.shape[0]
        i += 1
    return torch.cat(buf)[:total]


def state_mib(model, tiles, d):
    """Analytic persistent-state bytes (dtype-labelled, review item C)."""
    L = len(model.blocks)
    fp32 = 4
    window = L * 2 * 128 * d * fp32
    mems = (model.slow.levels if model.slow else 0) * d * d * fp32
    bank = tiles * d * fp32                                  # fp32 summary
    index = tiles * (64 + d * fp32 + 64) if model.use_index else 0   # key + value + dict overhead
    return dict(window_mib=window / 2**20, mems_mib=mems / 2**20,
                bank_mib=bank / 2**20, index_mib=index / 2**20)


def bench_model(name, ck_path, contexts, gen, dev="cuda"):
    ck = torch.load(ck_path, map_location=dev)
    kw = ck["kw"]
    model = Loom2(d=128, layers=8, **kw).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    from byte_agent.shards import TargetDataset
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)

    rows = []
    for L in contexts:
        stream = build_stream(va, L, start_doc=3)[None].to(dev)
        torch.cuda.reset_peak_memory_stats()
        st = DecState(model, dev)
        t0 = time.time()
        torch.cuda.synchronize()
        with torch.no_grad():
            prefill(model, stream, st)
            flush(model, st)          # partial-tile flush (review 2, concern 2)
            torch.cuda.synchronize()
        pre_ms = (time.time() - t0) * 1000.0 / L

        # byte-at-a-time decode with per-byte CUDA events (no per-byte sync)
        events = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(gen)]
        cur = stream[0, -1].item()
        with torch.no_grad():
            for g in range(gen):
                events[g][0].record()
                lg = decode_step(model, torch.tensor([[cur]], device=dev), st)
                events[g][1].record()
                cur = int(lg[0, -1].argmax().item())
        torch.cuda.synchronize()
        per = sorted(e[0].elapsed_time(e[1]) for e in events)
        dec_ms = float(np.mean(per))
        p50 = float(np.percentile(per, 50))
        p95 = float(np.percentile(per, 95))
        peak = torch.cuda.max_memory_allocated() / 2**20
        sm = state_mib(model, st.tiles, model.d)
        row = {"model": name, "ctx": L,
               "prefill_ms_per_tok": round(pre_ms, 4),
               "prefill_tok_s": round(1000.0 / pre_ms, 1),
               "decode_ms_mean": round(dec_ms, 4),
               "decode_ms_p50": round(p50, 4), "decode_ms_p95": round(p95, 4),
               "decode_tok_s": round(1000.0 / dec_ms, 1),
               "peak_total_mib": round(peak, 1),
               "total_state_mib": round(sum(sm.values()), 2), **{k: round(v, 2) for k, v in sm.items()},
               "bytes_per_bank_entry": model.d * 4,
               "bytes_per_index_entry": 64 + model.d * 4 + 64 if model.use_index else 0}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", default="/data/ornith-byte/loom2_full_e4.pt")
    ap.add_argument("--base", default="/data/ornith-byte/loom2_base.pt")
    ap.add_argument("--contexts", nargs="+", type=int,
                    default=[1024, 4096, 8192, 16384, 65536, 262144, 1048576])
    ap.add_argument("--gen", type=int, default=256)
    a = ap.parse_args()
    print(json.dumps({"stage": "start", "full": a.full, "base": a.base}), flush=True)
    bench_model("full_assembly", a.full, a.contexts, a.gen)
    bench_model("window_only", a.base, a.contexts, a.gen)
    print(json.dumps({"stage": "done"}), flush=True)


if __name__ == "__main__":
    main()
