"""Where does the per-byte loop stop agreeing with the batched forward?

check_decode.py shows a prefill-into-loop handoff that is close but not equal:
about 3.5e-03 in log-probability, the same at 128, 1024 and 4096 bank rows, so
it is not the bank cap dropping old rows and not a length effect. That leaves a
generic difference between the two implementations, which this measures
directly: the loop stepped from an empty state, with no adoption involved, and
every position compared against one batched forward over the same bytes.

Which position first diverges says which part is responsible. Equal at
position 0 but not at 100 points at the window; never equal points at the block
itself.
"""
import argparse
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from loomloop_fast import FastLoop, load_model  # noqa: E402

dev = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom8_v7.pt")
    ap.add_argument("--bytes", type=int, default=512)
    a = ap.parse_args()

    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    buf, n = [], 0
    for i in range(len(va)):
        d = torch.as_tensor(va[i][0])
        buf.append(d)
        n += d.numel()
        if n >= a.bytes:
            break
    ids = torch.cat(buf)[:a.bytes][None].to(dev)
    T = ids.shape[1]

    model = load_model(a.ckpt)
    with torch.no_grad():
        ref, _ = model(ids)
        ref = F.log_softmax(ref[0].float(), dim=-1)

    fl = FastLoop(model, 1)
    fl.reset()
    per = []
    with torch.no_grad():
        for t in range(T):
            # copy_on=False: the reference forward was called without an index,
            # so the loop's own ByteIndex must stay out of the comparison. Left
            # on, it fires on repeated 8-grams and the gate overrides the
            # batched prediction legitimately -- which reads as a large sporadic
            # mismatch and has nothing to do with the state handoff.
            lp = fl.step(int(ids[0, t]), copy_on=False)[0]
            per.append(float((lp - ref[t]).abs().max()))

    probe = [0, 1, 2, 7, 8, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, T - 1]
    worst = sorted(range(T), key=lambda i: -per[i])[:8]
    print(json.dumps({
        "stage": "loop_vs_batched",
        "bytes": T,
        "max_abs_diff": float(f"{max(per):.3e}"),
        "first_t_over_1e-5": next((i for i, v in enumerate(per) if v > 1e-5), None),
        "worst": {str(i): float(f"{per[i]:.3e}") for i in worst},
        "probes": {str(i): float(f"{per[i]:.3e}") for i in probe if i < T},
        "all_below_1e-5": bool(max(per) < 1e-5),
    }, indent=None), flush=True)


if __name__ == "__main__":
    main()
