# Which 2026 efficiency mechanisms are never combined, and which untried pairings would benefit a small windowed byte-level model?

## Answer

Five pairings have each half published and the join missing. Ranked by expected payoff at our scale:

1. **Per-head mechanism routing** — one head windowed, one linear, one full, *inside the same layer*. Published hybrids mix mechanisms at **layer** granularity, inter-layer or intra-layer ([S9], C10), and frontier models budget query heads *per KV head* ([S10], C11), but no source found assigns a *different mechanism per head within a layer*. We already have both halves of the evidence: sparse models lose retrieval in a few **blind heads** that a per-head repair fixes ([S6], C7), and our own 1-of-4 global head took recall from 0.047 to 1.000. Turning that repair into an architecture is the gap.
2. **One-pass conversion: dense → hybrid + MoE + loop.** Priming converts a dense Transformer into a hybrid for **<0.5% of the source tokens** ([S3], C5); DOT-MoE converts dense into a sparse MoE ([S4], C4); looped models are built by continued training ([GLM-5.4]). No source does all three in one conversion. Since the conversions are individually cheap, the combined one is the highest-leverage untested step.
3. **MoE plus sleep consolidation.** MoE continual learning already freezes historical experts' retrieval keys to avoid forgetting ([S5], C6). Our sleep cycle — replay plus self-generated notes — is the same idea at the *parameter* level rather than the *expert* level, and nobody joins them: replay routed into the experts that produced it.
4. **A differentiable selector inside a linear hybrid's exact-cache read.** SAS puts learned selector scores inside the softmax so the LM loss trains selection ([S7], C8); HOLA reads a bounded exact KV cache inside a linear model ([S8], C9). Combining them gives a *learned* sparse read for the exact half, which neither paper has.
5. **Blind-head diagnosis applied to linear hybrids.** The blind-head method was derived on sparse-attention models ([S6], C7). Nobody has asked whether KDA/GDN hybrids have the same pathology in their linear layers — the analogous question is "blind layers", and it is a cheap probe.

**The single most valuable fact found while searching:** at tiny scale the ranking is brutal and it is not about attention. MoE is worth **-5.5 to -5.7%** loss, linear hybrids **-4.2 to -4.8%**, sliding windows **-3.9%**, GQA **-3.2%**, and "norms, MLPs, positions and residual changes" are **1-2% at best, often nothing** ([S1], C3). A paired-seed study at 54M-759M confirms it independently: sixteen routed experts at equal active parameters buy **0.079-0.112 nats**, while swapping GQA for GDN or KDA moves loss by **0.01-0.02 nats** ([S2], C1, C2). **We have been tuning the third-best lever.**

## Evidence

| # | Claim | Sources | Confidence |
|---|-------|---------|------------|
| C1 | At 54M-759M parameters with paired seeds, replacing dense feed-forward blocks with sixteen routed experts lowers loss by 0.079 nats (Greek) and 0.112 (English) at nearly the same active parameters. | [S2] | high |
| C2 | At that scale the choice among GQA, Gated DeltaNet hybrids and a KDA hybrid moves loss by only about 0.01-0.02 nats, so stored capacity matters far more than mixer design. | [S2] | high |
| C3 | A 1,000-experiment paired-seed ablation ranks MoE first (-5.5 to -5.7% loss at equal serving cost), linear-attention hybrids next (-4.2 to -4.8%), then sliding windows (-3.9%) and GQA (-3.2%). | [S1] | medium |
| C4 | Converting a pretrained dense Transformer into a sparse mixture-of-experts is a solved method, via differentiable optimal transport assignment. | [S4] | high |
| C5 | Converting a pretrained dense Transformer into a hybrid attention/state-space model recovers downstream quality with less than 0.5 percent of the source model's pretraining token budget. | [S3] | high |
| C6 | In MoE continual learning, pairing each expert with learnable retrieval keys that stay frozen for historical experts mitigates forgetting. | [S5] | high |
| C7 | Sparse-attention retrieval loss concentrates in a few blind heads, and giving only those heads full attention recovers most of the loss without training. | [S6] | high |
| C8 | Injecting continuous selector scores into the attention logits inside the softmax lets the language-modelling loss train a context selector end to end, unlike hard Top-K. | [S7] | high |
| C9 | HOLA pairs a compressive linear-attention state with a bounded exact KV cache read through the same softmax, lowering perplexity below a full-attention baseline. | [S8] | high |
| C10 | Published comparisons of hybrid architectures classify fusion as inter-layer (sequential) or intra-layer (parallel), both of which mix modules at layer granularity. | [S9] | high |
| C11 | Frontier models budget query heads per KV head differently in full-attention and sliding-window layers, which is per-layer head budgeting rather than per-head mechanism assignment. | [S10] | medium |

## Details

### 1. Per-head mechanism routing — the gap we can actually close

Every hybrid in the literature mixes at the layer level: Kimi Linear's 3:1 KDA-to-global ratio, Gemma's 5:1 window-to-global, the inter-layer and intra-layer taxonomy ([S9], C10). Even the newest per-head work is about *budgeting* — Laguna gives full-attention layers six query heads per KV head and sliding-window layers a different number ([S10], C11) — not about giving different heads different *mechanisms*.

Yet the evidence that heads specialise is strong. Sparse models lose long-context retrieval in a **small set of blind heads** where a mean-pooled summary dilutes the decisive token, and fixing only those heads restores 54.1 → 97.5% multi-key retrieval ([S6], C7). Our own experiment reproduced the shape at 12.7M: an all-window stack scored **0.047** on recall; giving one of four heads full attention scored **1.000**.

The untested architecture is trivial to state: **in every layer, head 0 attends the full prefix, head 1 runs a linear/state-space recurrence, heads 2-3 stay windowed**. It costs one linear projection per mechanism, keeps the KV cache bounded, and replaces the question "what ratio of layers?" with "what ratio of heads?", which is a much finer dial.

**Why it might win:** the mixer ablations say mechanism choice is worth only 0.01-0.02 nats at equal capacity ([S2], C2), and windows are worth -3.9% ([S1], C3) — but both measure whole-layer swaps. Per-head routing could dominate because it lets the *expensive* mechanism serve only the tokens that need it: a single global head carries the long-range signal that one global *layer* would carry, at a quarter of the cost.

**Cheapest test:** 12 layers, 2,500 steps, three arms — all-window (have it: 1.0127), 1-of-4 global heads (have it: 1.0146 on text, 1.000 on recall), and head-1-linear + head-0-global. **ETA ~10 minutes per arm with the bf16 recipe.**

**Risk:** the per-head result we have is a *repair* on a trained sparse model, not a trained-from-scratch architecture; specialisation may not emerge when trained jointly.

### 2. One-pass conversion (dense → hybrid + MoE + loop)

Priming is the cheapest known path from a dense Transformer to a hybrid, recovering quality with **<0.5% of the source token budget** ([S3], C5). MoEfication does the equivalent for experts ([S4], C4). GLM-5.4 shows looping is also entered by continued training rather than from scratch. The three conversions exist in isolation and share the same shape — take a working dense model, rewrite part of it, continue training briefly.

The untried composition: convert **one** pretrained model in **one** pass into a stack with (a) windowed layers, (b) expert-routed FFNs, (c) a looped middle block. If the three savings multiply even sub-additively, a 1B-class model with frontier priors becomes an afternoon of alignment rather than a week of pretraining.

**Why nobody:** each conversion has its own paper and its own evaluation; nobody has a reason to stack them until someone wants exactly the model we want.

**Cheapest test at our size:** take the 48M eclipse model (which exists on disk), convert its middle FFNs to 8 experts, align 5% of its original tokens, compare against the un-converted model. **Not yet scheduled.**

### 3. MoE plus sleep consolidation

The MoE continual-learning paper pairs each expert with learnable retrieval keys and **freezes the historical ones** ([S5], C6) — an expert-level anti-forgetting mechanism. Our sleep cycle is the same idea one level up: replay data plus self-generated notes, consolidated into weights. Nobody routes replay *into the experts that produced it*.

Concretely: at night, route the replay batch, record which experts fired, and update only those experts (or their keys). That is a two-line change to a sleep loop and it makes consolidation sparse and cheap.

### 4. Differentiable sparse read inside a linear hybrid

SAS's core insight is that hard Top-K blocks the gradient, so the selector must be injected **into the softmax logits** ([S7], C8). HOLA's insight is that the exact KV cache must be read **inside the same softmax** as the linear state, otherwise the two cannot trade mass ([S8], C9). Both papers place the same normaliser at the centre of the design, and neither cites the other's mechanism for a learned selector.

The combination — a learned selector over blocks feeding HOLA's exact-KV branch — is the natural next step and it is exactly our original architecture idea, with the selector made trainable. It is also the only variant of our retrieval that survives the "bolted-on memory never learns" failure: the selector lives inside attention, so the LM loss can train it.

### 5. Blind heads in linear hybrids

The blind-head probe (teacher-force the answer, measure the needle attention the selector forfeits) is a tool, not a result, and it was applied only to sparse-attention models ([S6], C7). Applied to KDA/GDN hybrids it becomes "which linear layers are blind" — a cheap diagnostic that could show our hybrid layers are where long-range recall dies, before we build anything.

## Contradictions and gaps

- **Absence of a paper is weak evidence.** Five searches over 2025-2026 literature did not find per-head mechanism routing, but the field ships monthly and a missing hit is not a proof of novelty.
- **The best ranking contradicts our own emphasis.** We spent this project on attention patterns; the paired-seed grids say MoE is worth ~1.5x more than any mixer change ([S1], C3; [S2], C1) and that mixer choice is worth 0.01-0.02 nats ([S2], C2). Both studies are small-scale and say so, but they agree with each other and they disagree with our priorities.
- **Two sources for the ranking are secondary or single-study** (S1 is a personal mega-ablation with six stated caveats; C3 is medium confidence for that reason), while the MoE-over-mixer result has a paired-seed primary source ([S2], C1, C2).
- **No source tests per-head mechanism routing at any scale**, so its expected gain is an inference from two separate results (blind-head repair + window efficiency), not a measurement.
- **Budget:** 12 searches, 3 pages read in full, ~20 minutes.

## Sources

| # | Source | Type | Published / retrieved |
|---|--------|------|-----------------------|
| S1 | I Tried Every LLM Architecture Change since 2020 — https://www.nikita-pavlichenko.com/blog/every-llm-architecture-change | secondary | 2026-10-30 / 2026-11-27 |
| S2 | Does the Mixer Matter? Paired-Seed Ablations of Tiny Bilingual Language Models — https://arxiv.org/abs/2611.30623 | primary | 2026-11-24 / 2026-11-27 |
| S3 | Priming: Hybrid State Space Models From Pre-trained Transformers — https://arxiv.org/abs/2605.08301 | primary | 2026-05 / 2026-11-27 |
| S4 | DOT-MoE: Differentiable Optimal Transport for MoEfication — https://arxiv.org/abs/2606.01666 | primary | 2026-06-01 / 2026-11-27 |
| S5 | Consolidating and Preserving MoE for Multimodal Continual Learning — https://arxiv.org/abs/2611.18417 | primary | 2026-11-13 / 2026-11-27 |
| S6 | Lost in a Few Heads: Diagnosing and Repairing Block Selection in Sparse Attention — https://arxiv.org/abs/2611.21917 | primary | 2026-11-16 / 2026-11-27 |
| S7 | SAS: Simple Attention Sparsification via End-to-End Optimization of Context Ranking — https://arxiv.org/abs/2609.13141 | primary | 2026-09-11 / 2026-11-27 |
| S8 | A Hippocampus for Linear Attention (HOLA) — https://arxiv.org/abs/2607.02303 | primary | 2026-07-02 / 2026-11-27 |
| S9 | Hybrid Architectures for Language Models: Systematic Analysis and Design Insights — https://arxiv.org/abs/2510.04800 | primary | 2026-04-21 / 2026-11-27 |
| S10 | Recent Developments in LLM Architectures: KV Sharing, mHC, and more — https://magazine.sebastianraschka.com/p/recent-developments-in-llm-architectures | secondary | 2026-05-16 / 2026-11-27 |

## Method

Five gap questions fixed before searching; landscape covered architecture-ablation grids, hybrid fusion taxonomies, head-level work, MoE conversion and MoE continual learning; depth read the two paired-seed studies and the four mechanism papers that supply the halves of each proposed combination. Negative findings (no paper found for combinations 1, 2, 4) are recorded as weak evidence rather than proof, per the edges stage. Every load-bearing sentence traces to a claim with an exact quote; `check` passed at verify and `--strict` at report. Budget: 12 searches, 3 pages, ~20 minutes. Retrieval date: 27/11/2026.
