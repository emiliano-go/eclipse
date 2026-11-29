"""Does per-byte cost plateau, and is the copy gate the part that grows?"""
import json
import sys
import time

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from byte_agent.shards import TargetDataset  # noqa: E402
from v7 import Loom7  # noqa: E402
from loomloop import LoomLoop  # noqa: E402

dev = "cuda"


def main():
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    ck = torch.load("/data/ornith-byte/loom8_v7.pt", map_location=dev,
                    weights_only=False)
    model = Loom7(d=128, layers=8, **ck["arm_kw"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    for n, v in ck.get("gates", {}).items():
        if n in model.gates.names:
            model.gates.open_(n, value=v)

    rows = []
    for ctx in (512, 2048, 8192, 16384, 32768):
        loop = LoomLoop(model)
        cnt = {"hits": 0, "n": 0}
        orig = loop.bidx.retrieve

        def spy(keys, orig=orig, cnt=cnt):
            nb, hit = orig(keys)
            cnt["n"] += 1
            cnt["hits"] += int(hit.sum())
            return nb, hit
        loop.bidx.retrieve = spy

        stream = []
        doc = 0
        while len(stream) < ctx + 128:
            stream.extend(torch.as_tensor(va[doc % len(va)][0]).tolist())
            doc += 1
        lp = None
        t0 = time.time()
        for b in stream[:ctx]:
            lp = loop.step(b)
        torch.cuda.synchronize()
        feed_ms = (time.time() - t0) * 1000 / ctx
        hit_rate = cnt["hits"] / max(1, cnt["n"])

        cnt["hits"] = cnt["n"] = 0
        t0 = time.time()
        for _ in range(64):
            nb = int(lp.argmax())
            lp = loop.step(nb)
        torch.cuda.synchronize()
        on_ms = (time.time() - t0) * 1000 / 64
        on_hits = cnt["hits"] / max(1, cnt["n"])

        t0 = time.time()
        for _ in range(64):
            nb = int(lp.argmax())
            lp = loop.step(nb, copy_on=False)
        torch.cuda.synchronize()
        off_ms = (time.time() - t0) * 1000 / 64

        rows.append({"ctx": ctx,
                     "feed_ms_per_byte": round(feed_ms, 2),
                     "gen_ms_gate_on": round(on_ms, 2),
                     "gen_ms_gate_off": round(off_ms, 2),
                     "hit_rate_feed": round(hit_rate, 4),
                     "hit_rate_gen": round(on_hits, 4)})
        print(json.dumps(rows[-1]), flush=True)
    print(json.dumps({"stage": "done", "rows": rows}), flush=True)


if __name__ == "__main__":
    main()
