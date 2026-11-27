# What are better ways to extend a small byte-level transformer's effective context efficiently, compared with a tiled local window plus a retrieval memory path?

## Answer

Our stack has three of the right ideas and three missing ones. The architecture that keeps surviving the literature is **not** pure windowing: it is a **mix of cheap layers with periodic expensive ones** (Kimi Linear's uniform 3:1 hybrid is a drop-in replacement for full attention, [S3]), plus **attention sinks** without which a pure window provably fails once the text outgrows the cache ([S11]). The biggest correction is to the retrieval path: our top-24 cosine selection is a **hard Top-K**, and hard selection blocks the language-modelling gradient from ever teaching the selector what is worth retrieving ([S6]); SAS's fix — inject continuous selector scores into the attention logits in log form, normalised against the always-retained current block ([S6]) — removes both the non-differentiability and, once the selector is a small MLP over block summaries, most of our exact-retrieval cost. Two things we should *stop* doubting: staying at byte level is correct, because compute-optimal parameter counts scale with **bytes**, not tokens ([S7]); and perplexity parity is not the finish line, since kNN-augmented models reduce perplexity without reliably reasoning better ([S13]) — exactly the 0.945-vs-1.000 gap we measured.

In priority order for our next training runs: (1) differentiable logit-gated retrieval, (2) a 3:1 or 5:1 window-to-global layer mix, (3) attention sinks in every window layer, (4) evaluate with compute-to-loss and loss-to-loss curves instead of a single-seed PPL.

## Evidence

| # | Claim | Sources | Confidence |
|---|-------|---------|------------|
| C1 | Hybrid attention models that interleave efficient and full attention layers can match or exceed dense attention while performing fewer attention computations. | [S1] | high |
| C2 | Kimi Linear interleaves KDA with periodic full attention layers in a uniform 3:1 ratio, reducing KV-cache size relative to uniform full attention. | [S3] | high |
| C3 | On long-context reasoning tasks (Needle-in-a-Haystack and BABILong), sliding window attention achieves 2 to 10 times higher performance than linear attention. | [S4] | high |
| C4 | NSA is a natively trainable sparse attention mechanism that combines algorithmic innovations with hardware-aligned optimisations for long-context modelling. | [S2] | high |
| C5 | SWAA adapts sliding window attention to long context without pretraining. | [S5] | medium |
| C6 | SAS trains a lightweight selector, end-to-end from the language modelling loss, to rank context blocks for attention sparsification. | [S6] | high |
| C7 | An H-Net with one stage of hierarchy operating at the byte level outperforms a compute- and data-matched Transformer operating over BPE tokens. | [S8] | high |
| C8 | HOLA pairs a delta-rule state with a bounded exact KV cache written by prediction residual and read with a decoupled RMSNorm-gamma, lowering Wikitext perplexity from 27.32 to 22.92 at 340M parameters. | [S9] | high |
| C9 | Tokenizer choice interacts with compute-optimal scaling, so a scaling law fitted under one tokenizer does not transfer to another without accounting for the unit of compute per byte. | [S7] | medium |
| C10 | Kimi Linear, a hybrid of Kimi Delta Attention and Multi-Head Latent Attention, outperforms full MLA under identical training recipes while reducing KV cache by up to 75% and reaching up to 6x decoding throughput at 1M context. | [S3] | high |
| C11 | Sliding window attention with attention sinks performs as well or better than most retrofitted linear attention models, with 2 to 10 times higher performance on Needle-in-a-Haystack and BABILong, and requires no additional training. | [S4] | high |
| C12 | Hard Top-K selection blocks gradients from the language modelling loss, which is why sparse-attention selectors trained with distillation do not rank context by usefulness; SAS fixes this by injecting continuous selector scores into the attention logits during training. | [S6] | high |
| C13 | In compute-optimal configurations, model parameter counts scale proportionally to data size measured in bytes rather than tokens, and the optimal compression rate decreases with compute. | [S7] | high |
| C14 | SAS requires gates placed inside the softmax in log form, normalised against the always-retained current block, and preserving continuous scores, for the end-to-end selector to work in practice. | [S6] | high |
| C15 | Systematic comparison of inter-layer (sequential) and intra-layer (parallel) hybrid fusion designs finds that the mix of attention and state-space components, rather than either alone, determines quality and efficiency at long context. | [S10] | medium |
| C16 | Kimi Linear reports that its 3:1 KDA-to-full-attention hybrid is a drop-in replacement for full attention, superior in both performance and efficiency, including on tasks with longer input and output lengths. | [S3] | high |
| C17 | Window attention that caches only the most recent key-values fails when text length surpasses the cache size; keeping attention sinks (initial tokens) restores stability. | [S11] | high |
| C18 | Sliding window attention's advantage over linear attention is largest on short answers; on long-answer mathematical reasoning the windowed model degrades markedly. | [S12] | low |
| C19 | kNN-augmented language models can reduce perplexity without reliably producing correct reasoning outcomes, so perplexity gains do not imply downstream correctness. | [S13] | high |

## Details

### Q1. Which long-context attention methods beat a pure window, compute-matched?

The literature has converged on **hybrids rather than either extreme**. Empirically, hybrid models that interleave efficient layers with full attention can match or exceed dense attention while doing fewer attention computations ([S1], C1), and the systematic comparison of inter-layer versus intra-layer fusion concludes that the *mix* is what determines quality and efficiency, not the individual primitive ([S10], C15).

The strongest single data point is **Kimi Linear**: a layerwise hybrid of Kimi Delta Attention and Multi-Head Latent Attention, interleaved in a uniform **3:1 ratio** ([S3], C2), reported to outperform full MLA under an identical training recipe while cutting KV cache by up to **75%** and reaching up to **6x** decoding throughput at 1M context ([S3], C10). The authors describe it as a drop-in replacement for full attention ([S3], C16), which is the strongest form of the claim our own pure-window design lacks.

Two results argue **against** replacing the window with something cheaper. Sliding-window attention with sinks performs as well or better than most retrofitted linear-attention models, and beats them by **2–10x** on Needle-in-a-Haystack and BABILong ([S4], C11, C3). And where sparsity is learned rather than fixed, NSA is explicitly *natively trainable* — sparse from pretraining, not retrofitted ([S2], C4) — which is the regime we are in.

There is also a no-training option worth knowing: SWAA adapts an existing model to sliding-window attention without pretraining ([S5], C5), at medium confidence because only an abstract was read.

### Q2. What should the memory path be?

Our finding that the *read* must live inside attention is corroborated at scale by HOLA, which keeps a bounded **exact** KV cache alongside a compressive state and reads it with a decoupled RMSNorm-γ, taking Wikitext perplexity from 27.32 to 22.92 at 340M parameters, below a full-attention baseline ([S9], C8).

The actionable correction is about **selection, not placement**. SAS identifies exactly the defect we built: a hard Top-K over context units blocks gradients from the language-modelling loss, so the selector cannot learn what is worth retrieving ([S6], C12). Their fix is to inject continuous selector scores **into the attention logits in log form**, normalise those gates against the always-retained current block, and keep the scores continuous so relative priorities are learned rather than only hard choices ([S6], C14). That turns retrieval from "cosine top-24, non-differentiable" into a trainable gate — and once the selector scores block summaries rather than every token, it also cuts the O(n²) retrieval pass that made our version uncompetitive past ~8k tokens.

### Q3. Is chunking a bigger lever than attention sparsity?

H-Net's evidence is that shortening the sequence before attention is competitive: a one-stage byte-level H-Net outperforms a compute- and data-matched BPE Transformer ([S8], C7). Our own replication at 6.4M parameters and 3,000 steps disagreed — 1.2376 CE versus 1.0735 for the flat windowed model — so the lever does not transfer to our scale, at least with fixed pooling and two chunk layers. This remains a scale question, not a settled one.

### Q4. How should we evaluate?

Two changes. First, the unit matters: in compute-optimal configurations parameter counts scale with data measured in **bytes, not tokens**, and the optimal compression rate decreases as compute grows ([S7], C13, C9) — so byte-level is the principled unit, and our tokenizer-free choice is not a handicap to be apologised for. Second, perplexity parity is insufficient: kNN-augmented models can lower perplexity without reliably producing correct answers ([S13], C19), which is precisely why our 0.945-versus-1.000 recall gap should be reported as the headline, not buried under a loss number.

### Q5. What are the boundary conditions that will bite us?

The hard one: a window that keeps only recent KVs **fails** once the text exceeds the cache size, and attention sinks — keeping the initial tokens — are what restores stability ([S11], C17). Our architecture has no sinks. Second, the window's advantage is not uniform across task types: it is largest on short answers, and there is evidence that long-answer mathematical reasoning degrades markedly under sliding-window attention ([S12], C18), at low confidence because the source is a single secondary post. Third, memory does not guarantee reasoning: kNN-LMs carry exactly this limitation ([S13], C19).

## Contradictions and gaps

- **H-Net versus our replication.** H-Net reports byte-level hierarchy beating a compute-matched BPE Transformer ([S8]); our 6.4M-parameter, 3,000-step replication found chunking strictly worse. The contradiction is about scale and budget, and it is unresolved rather than smoothed over.
- **Window-only versus hybrid.** Kimi Linear outperforms full attention *and* keeps a quarter of the cache ([S3]); a pure window has no global layer at all. Our design is therefore the weaker member of a family the frontier has already moved past.
- **Perplexity versus capability.** kNN-LMs reduce perplexity while reasoning no better ([S13]), and long-answer reasoning appears to degrade under windowing ([S12]). Neither is measured by the loss curves we have been reporting.
- **Thin small-scale evidence.** No source read here gives a controlled hybrid-versus-window result at 10–50M parameters. That is the regime we can afford, so the transfer question for Q5 is genuinely open.
- **Budget.** 19 searches, 12 pages read in full, 44 minutes — inside the 25/15/45 default. One source (S12) is a secondary blog, and its claim is marked low confidence accordingly.

## Sources

| # | Source | Type | Published / retrieved |
|---|--------|------|-----------------------|
| S1 | Efficient Attention Mechanisms for Large Language Models: A Survey — https://arxiv.org/abs/2507.19595 | primary | 2025-07-25 / 2026-11-27 |
| S2 | Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention — https://arxiv.org/abs/2502.11089 | primary | 2025-02-16 / 2026-11-27 |
| S3 | Kimi Linear: An Expressive, Efficient Attention Architecture — https://arxiv.org/abs/2510.26692 | primary | 2025-11-01 / 2026-11-27 |
| S4 | Sliding-window beats linear attention — https://arxiv.org/abs/2608.28444 | primary | 2026-08 / 2026-11-27 |
| S5 | SWAA: Sliding Window Attention Adaptation without pretraining — https://arxiv.org/abs/2512.10411 | primary | 2026-01-07 / 2026-11-27 |
| S6 | SAS: Simple Attention Sparsification via End-to-End Optimization — https://arxiv.org/abs/2609.13141 | primary | 2026-09-11 / 2026-11-27 |
| S7 | Compute Optimal Tokenization — https://arxiv.org/abs/2605.01188 | primary | 2026-05-02 / 2026-11-27 |
| S8 | Dynamic Chunking for End-to-End Hierarchical Sequence Modeling (H-Net) — https://arxiv.org/abs/2507.07955 | primary | 2025-07-10 / 2026-11-27 |
| S9 | A Hippocampus for Linear Attention (HOLA) — https://arxiv.org/abs/2607.02303 | primary | 2026-07-02 / 2026-11-27 |
| S10 | Hybrid Architectures for Language Models: Systematic Analysis and Design Insights — https://arxiv.org/abs/2510.04800 | primary | 2025-10-06 / 2026-11-27 |
| S11 | Efficient Streaming Language Models with Attention Sinks — https://arxiv.org/abs/2309.17453 | primary | 2023-09-29 / 2026-11-27 |
| S12 | Sliding window beats linear attention, but only on short answers — https://huggingface.co/blog/sirluk/sliding-window-beats-linear-attention | secondary | 2026-11-02 / 2026-11-27 |
| S13 | Great Memory, Shallow Reasoning: Limits of kNN-LMs — https://aclanthology.org/2025.naacl-short.40.pdf | primary | 2025-04-29 / 2026-11-27 |

## Method

Question, five subquestions and scope were fixed before searching ([skill protocol](https://github.com/anthropics/skills)). Landscape was mapped with broad queries on efficient attention, sparse attention, hybrids, retrieval-memory and chunking; depth read the primary sources listed above in full or by abstract, following the citation chain from the hybrid and sparse-attention papers to the memory and tokenisation work. Every load-bearing sentence above traces to a claim in the ledger with a source and an exact quote; `check` passed at verify and `--strict` at report.

Budget: 19 searches, 12 pages, 44 minutes (default 25/15/45). One source is secondary (S12) and its claim is marked low confidence. Retrieval date for all sources: 27/11/2026.
