# The architecture, in one page

_Last updated 29/11/26. Every number marked MEASURED was produced on this machine.
ESTIMATED means arithmetic from a measured constant, not a run._

## What the model is

A **byte-level transformer with a bounded window and an exact retrieval notebook**.

```
input bytes ──► embedding
                   │
       ┌───────────┴────────────┐
       │  windowed attention    │  each position sees the last S + 192 bytes
       │  (ring buffer, sinks,  │  cost O(n·W), cache O(1) in context
       │   causal, one graph)   │  cap = S + 192  (loomloop_fast.py)
       └───────────┬────────────┘
                   │        ┌─────────────────────────────┐
                   ├───────►│  ByteIndex (notebook)       │  8-gram ─► next byte
                   │        │  exact hash, eval-retention │  no weights involved
                   │        │  read through a copy gate   │  O(1) per byte
                   └───────┬─────────────────────────────┘
                           │  learned sigmoid gate mixes
                           │  p = (1-g)·p_base + g·δ(stored)
                    SwiGLU / delta-rule slow path / deep read
                           │
                     next-byte logits
```

The notebook is the only long-range mechanism that reaches past the window.
It is **not** a learned memory: `pack_keys` is a pure base-261 fold of raw bytes,
so the index can be filled with no forward pass at all.

## The notebook, as measured

### Capacity and recall frontier
16,840-byte stream, 96 needles (32 per distance), seed 0. Recall is top-1 rank
of the needle's next byte. MEASURED.

| configuration | index size | 512 B | 4 KB | 12 KB | overall |
|---|---|---|---|---|---|
| direct 2^12, evict-oldest (`recent`) | 0.10 MB | 0.594 | 0.469 | 0.188 | 0.417 |
| direct 2^12, protect one-offs (`rare`) | 0.10 MB | 0.594 | 0.594 | **0.469** | 0.552 |
| packed 2^12 (12 B/slot) | 0.049 MB | 0.594 | 0.594 | 0.469 | 0.552 |
| packed 2^13, same bytes as direct | 0.098 MB | 0.781 | 0.719 | 0.594 | **0.698** |
| direct 2^16 (16× memory) | 1.64 MB | 0.875 | 0.906 | 0.812 | **0.865** |

Three conclusions, all measured:

1. **Retention beats recency.** `rare` (evict an incumbent only when it has
   repeated) is identical to `recent` at short range and **2.5× better at 12 KB**.
   `first` (never evict) is actively harmful: 0.333.
2. **Slot width is the cheap capacity lever.** Packing the payload to 12 bytes
   per slot reproduces the reference exactly at half the memory, and at equal
   memory it buys 2× the slots for **+0.146 recall**.
3. **Capacity still dominates retention.** 16× memory reaches 0.865 where the
   best policy reaches 0.552. At a load of ~0.26 keys per slot the index holds
   ~0.87; that is a memory purchase, not an algorithmic one.

### Associativity buys nothing
At equal total slots, 2-way buckets score 0.667 and 4-way 0.750, against 0.750
direct. k-way halves the bucket count, so the lost hash space cancels the extra
way. MEASURED. Do not spend memory on ways.

### What the cue statistics say about real text
65,536 bytes of held-out prose, symbols fed verbatim (EOT preserved). `a` is
P(the stored continuation equals the true next byte). MEASURED.

| cue | far (≥4 KB) hit share | `a` at far distance |
|---|---|---|
| exact 8 bytes | 9.2% | **0.822** |
| exact 8, past continuations agreed | 3.8% | **0.876** |
| exact 8, past continuations disagreed | 5.4% | **0.784** |
| exact 16 bytes | 6.7% | **0.912** |
| Hamming-1 near-match (16 B) | 100% | **0.247** |
| normalised (case/space collapsed) | — | 0.688 |

Three consequences:

1. **The notebook is worth using, but only where it is trustworthy.** Far exact
   repeats are ~9% of positions and right 82% of the time.
2. **Whether past continuations agreed is the strongest free reliability signal.**
   0.876 vs 0.784 at distance, 0.94 vs 0.36 close in. `last-write-wins` currently
   discards it; one bit per slot would keep it.
3. **Approximate matching is the wrong direction.** Hamming-1 fires on every
   position and is right 24.7% of the time; normalisation costs 17 points of
   precision. For a copy organ a confident wrong hit replaces a correct base
   prediction, so LSH, simhash and canonicalisation are all harmful here.
   The correct dial is **cue width and a width floor**, not fuzziness.

### The gate is the bottleneck, not the index
`copyfix2.py:131` builds the gate input as `cat([base_logprobs(260), nb_emb(128), hit(1)])`.
It has **no distance, no match width, no repeat count**, so it cannot express
"trust this at 88%" versus "trust this at 25%" even though both are measurable.

The optimal mixing weight is standard Bayes interpolation (Katz backoff / kNN-LM λ):

```
g* = max(0, (a - p_b) / (1 - p_b))
```

Only `a` is unknown, and `a` is an offline frequency computable in seconds with
no GPU (`cue_law.py`). At far distance `a = 0.822`, so `g* ≈ 0.81` when
`p_b = 0.05`. ESTIMATED ceiling from that weight: ~0.18 nats/byte, against the
0.002 nats the index currently contributes in the attribution grid.

## Cost

| quantity | value | status |
|---|---|---|
| per-byte feed, 1.6 MB index | **1.9 ms/byte** | MEASURED |
| per-byte feed, 105 MB index (2^22) | **4.45 ms/byte** | MEASURED |
| index cost alone | ~0.37–0.45 ms/byte | MEASURED |
| batched window-parallel prefill | **~25× (0.077 ms/byte)** | ESTIMATED |
| KV / state | constant in context length | MEASURED |

**The 105 MB index is slower than the model.** Above cache size every byte pays
a trip to HBM, which is a second reason to pack slots: same recall, half the
traffic.

**Prefill need not be serial.** `cap = S + 192` confines attention to a fixed
window, so any chunk of a stream can be unfolded into independent `(chunk, 193)`
windows and computed in one batched forward. `v7.py:51 forward_mixed` already
accepts `(B, T)`. The serial `step([byte])` loop is a harness property, not an
architectural one. The ~25× figure is arithmetic from 2·params·tokens at the
measured 15.5 TFLOPS; it has not been run.

## Hard, measured negatives (kept, not buried)

| thing | result |
|---|---|
| `first` retention (never evict) | 0.333 recall vs 0.552 for `rare` |
| k-way set associativity at equal slots | no gain (0.667 / 0.750 vs 0.750) |
| Hamming-1 near-match cue | `a = 0.247` — precision collapse |
| normalised cue (case/space collapsed) | `a = 0.688` vs 0.855 exact |
| delayed routing (starved experts) | 1.0002 vs 0.9566 CE |
| depth mixing (DCA) | +0.024 nats |
| looping at equal params | +0.019 nats |
| bolted-on cross-attention memory | 0.039 recall |
| chunked KV | 1.2376 vs 1.0735 |
| NREM consolidation (MSE-to-z), every lr | raises held-out BPB |
| 8-gram cue at 8 bytes instead of 16 | 0.822 vs 0.912 precision |

## Known measurement hazards

- **Token boundaries are EOT (symbol 256).** Mapping symbols ≥256 to a space
  fabricates a separator every ~4.5 bytes and drives the model to chance
  (5.79 nats ≈ log 260). Feed `TargetDataset` symbols verbatim. Two runs were
  invalidated by this on 29/11/26.
- **`bytes()` and `bytearray()` cannot hold 256.** Index keys must be tuples.
- **The host-side last-write-wins dict is not the model's index.** It is
  unbounded while the table is not, so host-flagged "far hits" include cues the
  model has already evicted, biasing any ceiling estimate low.

## Open questions, in the order they would change the design

1. Does the far-repeat ceiling survive once the gate is given `a`'s inputs?
   `bench_capture.py` prices ceiling and damage separately.
2. How much of the batched-prefill ~25× survives contact with the ring buffer's
   tile semantics? Unverified.
3. At 6 bytes per slot, does the packing gain hold, or does int8 counting break
   the `rare` eviction rule first?
