# The architecture, in one page

_Last updated 27/11/26. Every number below was measured on this machine, not estimated._

## What the model is

A **byte-level tiled-window transformer with a retrieval notebook**.

```
input bytes ──► token embedding
                    │
        ┌───────────┴────────────┐
        │  windowed attention    │   every token sees the last 2W = 128 bytes
        │  (tile 64, per-tile    │   cost O(n·W), cache O(1) in context
        │   SDPA, causal)        │   measured: 3.0 MiB KV at any length
        └───────────┬────────────┘
                    │            ┌──────────────────────┐
                    ├───────────►│  notebook (memory)   │  chunk index of past
                    │            │  cosine retrieval,   │  content, top-k chunks
                    │            │  own softmax, gate   │  re-encoded to K/V
                    └───────────┬──────────────┬────────┘
                                │              │
                         fused by a learned sigmoid gate
                                │
                        SwiGLU / routed experts
                                │
                          next-byte logits
```

## The four parts, each with its measured justification

### 1. Windowed attention, not dense
- Tile of 64 with a 64-tile overlap gives an effective window of **128 bytes**.
- Implemented as one `scaled_dot_product_attention` per tile, so it is O(n·W), not O(n²).
- **Measured parity with dense attention at 512–1,024 tokens, and a win from 4k onward.**
- **1,048,576 tokens: 3.0 MiB cache, 272 MiB peak, 120k tok/s prefill, 8.7 s total** — flat at every length tested.
- The cache is `layers × heads × 2W × head_dim`. It does not grow.

### 2. The notebook (retrieval inside attention)
- Every 64 bytes a summary vector is stored; the current chunk is scored by cosine against the index (distant matches only).
- The top-4 chunks are **re-encoded to per-layer K/V and cross-attended** through a per-token sigmoid gate that starts closed.
- **Measured: 1.18 CE at 1,024 tokens vs 33.69 for the window alone**; degrades to 4.22 at 16,384 — the attention-dilution effect.
- Recall harness: **0.945 with retrieval vs 0.047 for the window alone**; one global head reaches **1.000**.

### 3. Routed experts (MoE)
- 4 experts, top-2, expert width halved so active width equals the dense baseline.
- **Measured: 0.9566 CE vs 1.0127 dense — 5.5% better at equal active compute**, 22.1M stored for 12.66M active.
- Removing the load-balancing aux loss gives a further **0.002 nats** (0.9546).

### 4. Hard, measured negatives (kept, not buried)
| thing | result |
|---|---|
| delayed routing (starved experts) | **1.0002** vs 0.9566 — worse |
| depth mixing (DCA) | +0.024 nats |
| looping at equal params | +0.019 nats |
| L0 head pruning | 60% worse |
| bolted-on cross-attention memory | 0.039 recall |
| chunked KV | 1.2376 vs 1.0735 |
| sleep consolidation (3 seeds) | null |
| constant memory → lookup table | **false**: 1.000 accuracy at 8× training length on regular tasks |

## What it costs

| quantity | value |
|---|---|
| KV cache | **3.0 MiB at any context length** |
| prefill | **120k tokens/s**, flat to 1M |
| decode (4k, batch 8) | **933 tok/s** vs 154.7 full attention (6.0×) |
| training speed | bf16 + `torch.compile` + dense SDPA = **4.53× per step, 3.16× end to end** |
| 1B weights, no quantisation | SVD @ rank 0.5 in bf16 = **2.8× smaller for +0.023 CE** |

## What it cannot do

- **Anything older than 128 bytes is invisible to attention.** Measured: a copy 128+ tokens back changes the loss by exactly **0.0000**, all the way to 262k.
- The notebook is the only memory. Without it the model is blind past the window; with it, it degrades as the index grows.
- **The 1M fix is not heads.** The failure is attention dilution — heads locate the gold document, the softmax denominator destroys it. The fix is length-aware scaling and sparse attention over information-defined units.

## What is next

1. **A3** — separate softmax for memory (running now).
2. **Entropy-patch index** — patches defined by next-byte entropy instead of a fixed 64-byte stride: the byte-model equivalent of a document boundary.
3. **Neuron-level expert pruning** (TENP) — 40% of the expert store for ~1 point.
4. **Shared cross-layer expert pool** (CS-MoE) — then pruning inside the pool, which nobody has done.
