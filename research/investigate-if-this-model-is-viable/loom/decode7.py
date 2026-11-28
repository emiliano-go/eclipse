"""LOOM v7 writes: autoregressive generation with the copy gate LIVE.

The first demonstration of actual predictions (not teacher-forced CE):
given a 128-byte prompt from a held-out val doc, generate 256 bytes
greedily with the streaming ByteIndex + CopyGate active during decoding —
the index carries over across decode steps, so anything the model repeats
from the prompt (or from its own earlier output) can be written back
verbatim through the gate.

No KV cache (recomputes the prefix each step); fine for a demo at T~400.
Usage: accroresolv venv python decode7.py [--topk 0 (=greedy)]
"""
import argparse
import json
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v7 import Loom7  # noqa: E402
from copyfix2 import ByteIndex  # noqa: E402

dev = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom8_v7.pt")
    ap.add_argument("--prompt_doc", type=int, default=0)
    ap.add_argument("--prompt_len", type=int, default=128)
    ap.add_argument("--gen_len", type=int, default=256)
    ap.add_argument("--topk", type=int, default=0, help="0 = greedy")
    a = ap.parse_args()

    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = Loom7(d=128, layers=8, **ck["arm_kw"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    for n, v in ck.get("gates", {}).items():
        if n in model.gates.names:
            model.gates.open_(n, value=v)

    prompt = torch.as_tensor(va[a.prompt_doc][0])[:a.prompt_len].clone()
    ids = prompt.to(dev)
    bidx = ByteIndex(table_bits=16, device=dev)

    out = ids.tolist()
    hits_seen = 0
    with torch.no_grad():
        for _ in range(a.gen_len):
            lp, h = model.forward_mixed(ids[None], ids_cpu=ids,
                                        byte_index=bidx)
            last = lp[0, -1]
            if a.topk > 0:
                top = torch.topk(last, a.topk)
                probs = torch.softmax(top.values / 0.9, -1)
                nxt = top.indices[torch.multinomial(probs, 1)]
            else:
                nxt = last.argmax()
            hits_seen += int(h[0, -1]) if h is not None else 0
            out.append(int(nxt))
            ids = torch.tensor(out, dtype=torch.long, device=dev)

    def show(bs):
        return "".join(chr(b) if 32 <= b < 127 else f"[{b}]" for b in bs)

    print(json.dumps({"stage": "prompt", "text": show(out[:a.prompt_len])}))
    print(json.dumps({"stage": "generated", "len": a.gen_len,
                      "copy_gate_hits_at_prediction_positions": hits_seen,
                      "text": show(out[a.prompt_len:])}))
    # overlap stats: how many generated 8-grams appeared in the prompt?
    p8 = {tuple(out[i:i + 8]) for i in range(len(out) - a.gen_len - 7)}
    g8 = [tuple(out[i:i + 8]) for i in range(a.prompt_len, len(out) - 7)]
    n_overlap = sum(1 for g in g8 if g in p8)
    print(json.dumps({"stage": "stats",
                      "gen_8grams": len(g8),
                      "overlap_with_prompt": n_overlap,
                      "frac": round(n_overlap / max(1, len(g8)), 4)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
