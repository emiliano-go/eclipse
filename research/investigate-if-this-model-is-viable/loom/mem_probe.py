"""How does the reference forward's memory grow with sequence length?"""
import json
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from bench_paths import longest_document
from loomloop_fast import load_model

model = load_model("/data/ornith-byte/loom8_v7.pt")
doc = longest_document()
out = {}
for n in (4096, 8192, 16384):
    ids = torch.tensor([doc[:n]], dtype=torch.long, device="cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        logits, bank = model(ids, ids_cpu=ids.cpu(), persistent_index=None)
    out[n] = {"peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
              "logits_gb": round(logits.numel() * logits.element_size() / 1e9, 3),
              "tiles": len(bank) if bank is not None else None}
    del logits, bank
    torch.cuda.empty_cache()
print(json.dumps(out), flush=True)
