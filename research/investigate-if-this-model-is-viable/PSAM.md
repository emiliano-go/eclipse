# PSAM — Patch-Sparse Attentional Memory

_A design assembled from what this project measured and what the 2025-2026 literature says, with the unclaimed combination made explicit._

## The observation that motivates it

Every long-context design on the market makes the same mistake: **it decides how much to read using a ruler, not a meaning.**

- SWA reads a fixed last-128 window (blind beyond it — measured here: delta exactly 0.0000).
- NSA / DeepSeek-V4 compress and select at fixed token strides.
- RETRO retrieves fixed 64-token chunks, and at a million tokens its softmax denominator drowns the gold chunk (2607.01538).
- BLT already proved that **information arrives in patches, not tokens** (2412.09871) — but BLT only used patches to save compute, never to organise attention.

**No published model uses information-defined units as the unit of attention, compression and retrieval at once.** That is the gap PSAM fills.

## The model

```
bytes ──► entropy segmentation ──► patches (variable length)
                                     │
        ┌────────────────────────────┼───────────────────────────┐
        │  LOCAL (per patch)         │  COMPRESSED (one vector   │  SELECTIVE (top-k
        │  exact attention inside    │  per patch, HCA-style)    │  patches by cosine,
        │  the patch + k neighbours  │                           │  own softmax)
        └────────────┬───────────────┴─────────────┬─────────────┴──────────┘
                     │                             │
             each branch normalises its OWN softmax (no shared denominator)
                     │                             │
                     └──────────► gated fusion ◄───┘
                                     │
                          SwiGLU over a shared cross-layer expert pool
                                     │
                              next-byte logits
```

### 1. Entropy segmentation
A patch ends when the next-byte entropy crosses a threshold, or at a hard maximum. Predictable text produces long patches (cheap), surprising text short ones (expensive but precise). This is BLT's rule, reused for attention geometry instead of just compute.

### 2. Three branches, each with its own softmax
- **Local**: exact attention inside the current patch and its last *k* neighbours. Because patches are information-sized, this covers more text in easy regions and less in hard ones.
- **Compressed**: one summary vector per patch (HCA-like), attending over the whole prefix at patch granularity. Cost grows with patch count, not token count.
- **Selective**: top-k patches by cosine on summaries, cross-attended exactly. This is the notebook, but retrieval returns *information units*.

**Separate softmaxes are the dilution fix.** One shared denominator lets irrelevant keys eat the gold key's mass (2607.01538); three normalisations cannot.

### 3. Attention sinks
A handful of learned register vectors always visible to every query (2608.28444). Our own measurement — max sink mass **0.044** across 108 heads — is the missing ingredient that makes SWA strong.

### 4. Layer schedule
Alternate (2511.00819): local-dominant early layers, compressed-dominant middle, selective-dominant late. Never a fixed pattern for the whole stack.

### 5. Feed-forward
A **shared cross-layer expert pool** (CS-MoE, 2609.22199) with **trapezoidal neuron pruning** inside it (TENP, 2606.09885). This is the combination nobody has published, and it is where the storage reduction lives.

### 6. Training
Dense→hybrid priming, aux-free routing, Muon. All three are measured or production-verified.

## Why it should beat each counterpart

| counterpart | its weak point | PSAM's answer |
|---|---|---|
| SWA | blind past the window | three branches, two of them global |
| SWA + sinks | still blind | sinks are a component here, not the whole fix |
| linear attention (Mamba, GDN) | 2–10× worse on NIAH (2608.28444) | exact attention inside patches |
| NSA | fixed strides, shared denominator | patch strides, separate softmaxes |
| DeepSeek-V4 CSA+HCA | token-level compression at 1.6T scale | patch-level compression, information-ranked |
| RETRO | 64-token chunks, dilution | information units, per-branch normalisation |

## Falsifiable claims

- **N1** Patch-aligned sparse attention beats byte-aligned at equal KV bytes (predict: >0.1 nats at 16k).
- **N2** Separate softmaxes remove dilution: recall@1 at 16k improves without extra memory (A3 is testing the two-branch version now).
- **N3** Entropy patches compress better: at equal quality the compressed branch uses fewer slots on predictable text.
- **N4** The three-branch schedule reaches full-attention quality at ≤20% of its KV.

## Build order (cheapest falsifier first)

1. **Sinks** — one register, one bias, retrain 500 steps. Minutes.
2. **Patch segmentation** replacing fixed chunks in the notebook. Hours. Tests N1.
3. **Compressed branch** beside the selective one. Hours. Tests N3.
4. **Layer schedule** and **shared expert pool + pruning**. Days.

## Honest status

Nothing here is invented from nothing: every part is published, and the novelty is the **combination** — information-defined units used as the addressable unit of attention, compression and retrieval, with per-branch normalisation. The parts that are measured are labelled with numbers; the parts that are only argued are labelled as predictions.

## How to evaluate it properly

Four families, in increasing cost. Nothing is claimed until the first three pass.

**1. Matched perplexity (cheapest gate).** Bits-per-byte on held-out text, same tokenizer, same data order, same step count as the control. Report BPB, never raw CE across tokenizers (constraint H8 in the report). Control: the byte-aligned ablation, which is the same model with fixed 48-byte chunks — this isolates claim N1.

**2. Retrieval at distance.** Needle-in-a-Haystack and BABILong are the two suites the SWA comparison used (arXiv 2608.28444), so results are directly comparable to published SWA and linear-attention numbers. Distances: 1k, 16k, 256k, 1M. Metric: exact-match accuracy, plus Recall@1 on the lexical LIMIT benchmark, where the dilution paper reports 13.5% at a million tokens against 2.9% for dense retrieval (arXiv 2607.01538).

**3. Cost accounting at each length.** KV bytes, prefill tokens/s, peak memory. This is where PSAM is supposed to win and where most papers are silent: a quality number without its cost is not a result.

**4. Ablations, one at a time.** local only; local + compressed; local + selective; all three. Sinks on/off. Patch boundaries vs fixed strides. Each ablation must move one variable and keep the step count identical.

**Protocol discipline.** Same tokenizer, same data, same steps, paired seeds, three seeds for any claim above 0.02 nats, and every negative kept in the table. The report's rule applies unchanged: untested is recorded as untested, never as failed.

## Ablations (400 steps, seed 0 unless noted)

| configuration | val CE | delta vs patches |
|---|---|---|
| byte-aligned chunks (control) | 2.3589 | +0.126 |
| **entropy patches only** | **2.2333** | — |
| + global patch-reading layers | 2.1899 | −0.043 |
| + patch-rate recurrent state | 2.1899 | −0.043 |
| + both | 2.2190 (s0) / 2.1859 (s1) | ~−0.03, spread **0.033** |

**Patch alignment survives**: 0.126 nats against a 0.033 seed spread.
**The branch additions do not**: each buys 0.043 alone, together they show no additive gain, and the two seeds differ by more than the effect.
**A single-seed 2.1457 from an earlier run is recorded as seed luck**, not a result.

## Honest novelty statement

Most of PSAM is other people's work: the three gated branches are **NSA** (2502.11089), the entropy patching is **BLT** (2412.09871), the sinks are 2608.28444, the shared pool is **CS-MoE** (2609.22199), the neuron pruning is **TENP** (2606.09885). The unclaimed move is narrow: **attention, compression, retrieval and recurrence all addressed in information units**, with the recurrent state advancing once per patch. That is a composition with one new move, not a new architecture.

## Join verification (250 steps, 8 layers, d=192, 16 held-out docs)

Each join implemented fully and tested alone, then combined. Two defects were
found and fixed during verification: D was trained with gated depth but
evaluated with full depth (train/eval mismatch), and B originally mutated a
parameter in place, breaking autograd.

| join | seed 0 | seed 1 | verdict |
|---|---|---|---|
| baseline | 3.1247 | 3.0007 | own spread 0.124 |
| **A: patch-rate delta memory** | **3.0054** | **2.8439** | **wins both seeds: −0.119, −0.157** |
| B: read-write workspace | 3.1667 | — | +0.042, inside spread |
| C: dilution features | 3.1333 | — | +0.009, inside spread |
| D: entropy-gated depth | 3.1660* | — | +0.041 after the eval fix, inside spread |
| A+B+C+D | 3.1543 | — | +0.030, inside spread |

*D's first run (3.2272) was invalidated by the train/eval mismatch and is not
counted; the 3.1660 row is the corrected fair comparison.

**One join survived verification.** The patch-rate delta-rule memory improves
on the baseline on both paired seeds (−0.119 and −0.157), which is the paired
comparison this report treats as the minimum standard after the 2.1457
retraction. The other three joins, and the four-way combination, are inside
the baseline's own seed spread at this step count, so they are recorded as
**not distinguishable from zero**, not as failures.

**What A actually is:** a delta-rule memory matrix that is read and written
once per entropy patch, so its updates are triggered by information events
rather than by a token counter. It is the "state cost proportional to
information, not length" claim from HORIZON.md, and it is the only one of
the four joins with a measurable effect at this scale.
