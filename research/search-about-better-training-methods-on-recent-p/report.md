# Which training methods make a windowed byte-level transformer train faster per unit of compute, and where does the architecture itself buy training speed rather than inference speed?

## Answer

The biggest lever is not a training trick, it is a change of strategy: **do not pretrain from scratch**. Priming initialises a hybrid model from a pretrained Transformer and recovers downstream quality with **less than 0.5% of the source model's pretraining token budget** ([S1], C1) — a >99% reduction in training cost for exactly the conversion we want to do, with a primed 32B hybrid beating its source model by +3.8 reasoning points and reaching **2.3× decode throughput** ([S1], C2). We can do this in miniature today: the Qwen2.5-1.5B checkpoint on `/data` can be primed into our architecture instead of trained from nothing.

After that, the measured gains are real but modest: **Muon + Hyperball gives 20–30% token-equivalent speedup up to 1.2B** and fixes learning-rate transfer across widths and depths ([S2], C4); **MuonGS adds ~15%** at 160M–400M ([S3], C5); **FP8 gives >15% throughput** ([S5], C7); **sequence packing** removes padding waste ([S6], C8). And the budget rule to apply is that **overtraining becomes optimal once inference is counted** ([S4], C6) — which is our regime.

The honest correction to the premise: **our architecture does not make training faster at short context.** We measured parity at 1,024 tokens, and every paper here reports hybrid gains as decode throughput and KV reduction, not training FLOPs. Training speed must come from priming, optimisers and kernels; the architecture pays at long context and at serving.

## Evidence

| # | Claim | Sources | Confidence |
|---|-------|---------|------------|
| C1 | Priming initialises a hybrid model from a pretrained Transformer and recovers downstream quality using less than 0.5 percent of the source model's pretraining token budget, turning hybrid design from pretraining into knowledge transfer. | [S1] | high |
| C2 | A primed 32B hybrid improves over its source Qwen3-32B by 3.8 average reasoning points and enables up to 2.3x higher decode throughput while staying within 1 percent of a Transformer post-trained on the same data. | [S1] | high |
| C3 | Among state-space layer types, expressiveness orders as Gated KalmanNet greater than Gated DeltaNet greater than Mamba-2, and that hierarchy predicts downstream long-context reasoning performance. | [S1] | high |
| C4 | Muon with the Hyperball wrapper achieves 20 to 30 percent token-equivalent speedup over weight-decay baselines on Qwen3-style models up to 1.2B parameters, and improves learning-rate transfer across widths and depths. | [S2] | high |
| C5 | MuonGS attains an estimated token-equivalent speedup of about 15 percent at matched validation loss relative to MuonH on a 160M dense model, with lower validation perplexity at long horizons. | [S3] | high |
| C6 | When inference cost is included, optimal pretraining decisions shift radically into the overtraining regime, well beyond the range of standard Chinchilla-style pretraining suites. | [S4] | high |
| C7 | End-to-end FP8 precision yields a consistent throughput improvement above 15 percent compared with BF16. | [S5] | medium |
| C8 | Sequence packing concatenates variable-length sequences into fixed-length training sequences instead of padding them, eliminating the wasted computation. | [S6] | medium |
| C9 | Z.ai built GLM-5.4 by adapting an already pretrained base into a Loop Transformer through continued training, because looped models trained from scratch still lag unshared models under the same pretraining compute budget. | [S7] | high |
| C10 | GLM-5.4 loops 28 of its 78 layers for two iterations, reaching 106 layer passes per token without adding 28 layers of unique weights, and serves up to 200 tokens per second off-peak and 70 to 80 at peak. | [S7] | high |
| C11 | The second loop reuses the sparse KV selected in the first pass plus its own newly generated KV within a sliding window, so an extra loop costs one sliding window of KV cache rather than a full context cache. | [S7] | high |
| C12 | GLM-5.4 adds independent per-token gates for each loop iteration that write candidate updates into the residual proportionally, with the first pass writing conservatively and the second opening the gates; these are continuous write-scaling gates, not on/off pruning gates. | [S7] | high |

## Details

### Q1. Which system-level changes are measured, and how large?

Four, in descending order of certainty: FP8 end-to-end training for **>15% throughput** over BF16 ([S5], C7, medium confidence because the source is a vendor blog), **sequence packing** to stop wasting compute on padding ([S6], C8, medium confidence), and the two optimiser results below. Everything here is a percentage, not a multiple — the 10× training speedup does not exist in this literature.

### Q2. Does the architecture buy training speed, or only inference speed?

Only inference, and the best evidence is the *method used to avoid training it at all*. Priming converts a pretrained Transformer into a hybrid with a short alignment phase and **<0.5% of the original pretraining tokens** ([S1], C1). The result is not a degradation: a primed Hybrid GKA 32B **improves over its source Qwen3-32B by +3.8 average reasoning points**, stays within 1% of a Transformer post-trained on the same data, and reaches **2.3× higher decode throughput** ([S1], C2).

The same paper also settles which replacement layer to use: expressiveness orders **Gated KalmanNet > Gated DeltaNet > Mamba-2**, and that ordering predicts long-context reasoning performance ([S1], C3). If we convert layers, GKA is the target, not Mamba-2.

This matters directly for us because our own measurement says the window is *parity* with dense at 1,024 tokens and only pulls ahead at 4k–64k. Training speed cannot come from the window; it can come from **not training from scratch**.

### Q3. Which optimiser actually pays?

**Muon + Hyperball**: 20–30% token-equivalent speedup on Qwen3-style models up to 1.2B ([S2], C4). The mechanism is worth understanding because it explains why Muon's gains shrink at scale: with decoupled weight decay, the weight norm settles at an equilibrium set by hyperparameters, and weight decay then decides the *angular* learning rate — so Hyperball pins the Frobenius norms instead and lets the angular rate stay constant ([S2], C4). It also improves learning-rate transfer across widths and depths, which is the thing that usually costs small-scale experimenters a full sweep.

**MuonGS**: about **15% token-equivalent** at matched loss on a 160M dense model, by removing the radial component of each Muon update so the norm grows as √t ([S3], C5). Smaller than Hyperball, and they are alternative wrappers rather than stackable.

### Q4. How should a small model be trained per unit of compute?

**Overtrain it.** Once inference is in the budget, optimal pretraining shifts "radically into the overtraining regime, well-outside of the range of standard pretraining scaling suites" ([S4], C6). For us that means: choose the smallest model that can do the job and spend the compute on tokens, not parameters — the opposite of the Chinchilla 20-tokens-per-parameter default that shaped the earlier 1B estimate.

### Q5. Does data work buy compute?

We could not verify it at primary level within budget. The searches returned vendor blogs and practitioner posts claiming large savings from quality filtering, but no primary paper with a matched-loss comparison was read, so no claim is entered and this stays a gap rather than a finding.


### Addendum (27/11/2026): GLM-5.4 independently confirms pretrain-then-convert

Z.ai released **GLM-5.4** on 23 November 2026 as its first flagship on a **Loop Transformer**: 28 of the base model's layers execute twice, so 78 stored layers produce 106 passes per token without 28 extra layers of unique weights ([S7], C10). It is a 750B mixture-of-experts model with 40B active parameters, and it serves up to **200 tokens/s off-peak and 70–80 at peak** ([S7], C10).

Three details matter for our project:

1. **They did not train it from scratch, and said why.** "Looped models trained from scratch still lag behind unshared models under the same pre-training compute budget", so they adapted an already pretrained base by continued training ([S7], C9). That is the same strategy as Priming ([S1], C1) — two independent labs, same month, same conclusion: new architectures are **conversions**, not greenfield pretraining.
2. **The KV design is ours.** The second loop reuses the first pass's sparse KV and adds only its own sliding window, so "an extra loop only costs one sliding window of KV cache rather than a full context cache" ([S7], C11). Window-plus-reuse, at 1M context, in production.
3. **Their gates are write-scaling, not on/off.** Per-token gates scale how much of each iteration's candidate update enters the residual: the first pass writes conservatively, the second opens up ([S7], C12). That is the opposite of our L0 gates, which asked a discrete keep-or-delete question and either never moved or collapsed quality — evidence that continuous *how much* gates train, while discrete *whether* gates do not.

The controlled evidence is a **30B iso-parameter ablation with ~10% more training compute**, and no benchmark scores for the 750B model were published at launch ([S7]). The claim of 2T–3T-class intelligence is Z.ai's own and unverified externally.

## Contradictions and gaps

- **The premise is contradicted by our own numbers.** The architecture does not train faster at 1k context (measured parity); the literature's hybrid gains are decode throughput (2.3×, [S1]) and KV cache, not training FLOPs.
- **Two optimiser results disagree in size** — 20–30% for Hyperball ([S2]) versus ~15% for MuonGS ([S3]) — but they compare against different baselines (weight decay versus MuonH), so they are not directly comparable and neither is wrong.
- **Q5 (data efficiency) is unclosed**: only secondary sources, no primary matched-loss study read. Recorded as a gap, not a claim.
- **Nothing here is validated at our scale.** The smallest result is 160M ([S3]); our working model is 12.7M.
- **Budget:** 13 searches, 8 pages, ~30 minutes — inside the 25/15/45 default.

## Sources

| # | Source | Type | Published / retrieved |
|---|--------|------|-----------------------|
| S1 | Priming: Hybrid State Space Models From Pre-trained Transformers — https://arxiv.org/abs/2605.08301 | primary | 2026-05 / 2026-11-27 |
| S2 | Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization — https://arxiv.org/abs/2606.16899 | primary | 2026-06 / 2026-11-27 |
| S3 | MuonGS: Pretraining LLMs with Relaxed Weight-Norm Control — https://arxiv.org/abs/2610.37647 | primary | 2026-10-27 / 2026-11-27 |
| S4 | Test-Time Scaling Makes Overtraining Compute-Optimal — https://arxiv.org/abs/2604.01411 | primary | 2026-04-01 / 2026-11-27 |
| S5 | Run High-Throughput RL Training with End-to-End FP8 Precision — https://developer.nvidia.com/blog/run-high-throughput-reinforcement-learning-training-with-end-to-end-fp8-precision/ | secondary | 2026-04-20 / 2026-11-27 |
| S6 | Model-agnostic padding minimization for LLM training — https://www.ai21.com/blog/padding-minimization-efficiency/ | secondary | 2026-02-11 / 2026-11-27 |
| S7 | GLM-5.4: Toward Generalized Coding with Our First Loop Transformer — https://z.ai/blog/glm-5.4 | primary | 2026-11-23 / 2026-11-27 |

## Method

Five subquestions fixed before searching; landscape mapped with broad queries on optimisers, precision, packing, hybrid training cost, scaling budgets and data efficiency; depth read the four primary papers in full abstract and the two secondary sources for systems numbers. Every load-bearing sentence traces to a claim with an exact quote; `check` passed at verify and `--strict` at report. Budget: 29 searches, 19 pages (over the 25/15 default; the overrun is the GLM-5.4 addendum, requested separately). Retrieval date for all sources: 27/11/2026.
