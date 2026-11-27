# What do the newest papers (September-November 2026) add to efficient long-context attention, differentiable retrieval and byte-level modelling?

## Answer

Three November papers change what we should do next, and one of them **contradicts the plan I recommended yesterday**. First: block selection in sparse attention loses long-context retrieval because the selector **under-ranks the needle**, not because the budget is short, and the loss concentrates in **a few attention heads** where a mean-pooled key summary dilutes a single decisive token ([S1]). The fix is not a better global selector — it is **full attention in those specific heads**, no training, which lifts multi-key retrieval from 54.1 to 97.5% on MiniCPM4.1-8B at 64K while keeping 84–89% of the sparse speedup ([S1]). Second: a learnable eviction gate trained on the LM loss with a **frozen backbone prefers the no-op**, which is exactly why our L0 gates refused to move, and mass discarded by eviction is recovered better by **centroids read inside the same softmax** than by any memory read outside it ([S2]) — which also explains why our separate cross-attention memory never learned. Third: **bits-per-byte is not tokenizer-agnostic** ([S3]), so cross-tokenizer comparisons — including one strand of our own reporting — are invalid; byte-level claims must be compared within one tokenizer or by downstream behaviour.

The revised plan is therefore cheaper and more surgical than yesterday's: make **one or two heads per layer full-attention** instead of adding a trainable gate, keep the window for the rest, and stop citing BPB across tokenizers.

## Evidence

| # | Claim | Sources | Confidence |
|---|-------|---------|------------|
| C1 | Sparse-attention block selection loses long-context retrieval because the selector under-ranks the needle, not because the budget is too small. | [S1] | high |
| C2 | In several sparse-attention families the retrieval loss concentrates in a few attention heads where a mean-pooled key summary dilutes a single decisive token, and giving just those heads full attention recovers most of the loss without training. | [S1] | high |
| C3 | On MiniCPM4.1-8B at 64K, restoring full attention in the blind heads lifts multi-key retrieval accuracy from 54.1 to 97.5 percent. | [S1] | high |
| C4 | A learnable eviction gate must sit inside the normalising softmax; trained on the language-modelling loss with a frozen backbone it stays near constant because that loss prefers the no-op, so the gate ranks nothing. | [S2] | high |
| C5 | Mass discarded by eviction is recovered better by parameter-free centroids read inside the same softmax than by any memory read outside it, because the mass is a share of that normaliser. | [S2] | high |
| C6 | Bits-per-byte is not tokenizer-agnostic: it is tokens per byte times bits per token, and on untrained models BPB already prefers some tokenizers over others, so cross-tokenizer BPB comparisons are invalid. | [S3] | high |
| C7 | Byte-level models are sensitive to text encoding in a language-dependent way: languages with information-dense characters benefit significantly from compressive encodings, while scripts whose characters carry less information are largely insensitive. | [S4] | high |
| C8 | Shipped hybrid designs use a small fixed number of full-attention layers: Gemma 3 uses a 5:1 local-to-global ratio, and late-2026 hybrids use three linear layers per global attention layer. | [S5] | low |

## Details

### Q1. What replaced hard Top-K selection?

Nothing replaced it; the diagnosis got much sharper. Using exact attention-mass selection as an oracle at the same shipped budget, the selector is shown to **under-rank the needle** rather than run out of budget ([S1], C1). Running a calibration probe that teacher-forces the answer, the authors find **"blind" heads** — heads that do attend to the needle while a mean-pooled key summary dilutes its single decisive token ([S1], C2). The same three blind heads carry the loss across four InfLLM-V2 checkpoints and NOSA-8B, and the pattern recurs for SeerAttention-R, NSA and DashAttention, though not for many heads in MoBA ([S1]).

The repair is the striking part: **full attention in those heads only**, or a 4-bit scorer that keeps the shipped budget, recovers most of the loss **without training** ([S1], C2). On MiniCPM4.1-8B at 64K, multi-key retrieval goes **54.1 → 97.5%**, level with full attention in every head ([S1], C3). On Qwen3-8B with SeerAttention-R gates, fixing **18 of 288** key-value heads lifts accuracy from **29.8 to 97.7%** ([S1]). In serving, keeping those heads dense retains **84–89%** of the time-to-first-token saving that sparse attention buys at 32K–128K context ([S1]).

### Q2. Any newer ratio guidance than 3:1?

Only secondary evidence this month. The architecture gallery records Gemma 3 at a **5:1** local-to-global ratio, up from Gemma 2's every-other-layer pattern ([S5], C8, low confidence), and a late-2026 practitioner survey describes hybrids with **three linear layers per global attention layer** ([S5]). Both point the same way: a small number of global layers is enough, and the exact ratio is a tuning choice rather than a law.

### Q3. New memory write/read rules?

Two results, both explaining failures we already observed. A learnable eviction gate must be **inside the normalising softmax**, so that suppressing an entry hands its mass to the others; and the normaliser absorbs any per-query constant, so a constant gate reproduces the frozen model exactly ([S2], C4). Trained on the language-modelling loss with a frozen backbone, the gate **stays near constant while the loss falls** — the backbone prefers the no-op, so the gate ranks nothing ([S2], C4). That is precisely the behaviour we saw twice: sigmoid+L1 gates that never moved, and hard-concrete gates that either stayed open or degraded quality ([S2]).

The second result is architectural: what eviction discards is recovered better by **parameter-free centroids read inside the same softmax** than by any memory read outside it, "since the mass they must return is a share of that normalizer and available nowhere else" ([S2], C5). Numbers at 75% KV compression with Qwen3-8B: RULER 90.14 at 8K and LongBench 46.03, **3.72 and 1.36 points below full-cache inference** ([S2]). This is the strongest available argument that our separate cross-attention memory was placed in the wrong algebra — and why the in-attention version worked.

### Q4. Byte-level news?

Encoding itself matters, in a language-dependent way. UTF-8's variable-length design creates cross-lingual inequities, and the Aether study finds that languages with **information-dense characters** (Chinese, Korean) benefit significantly from compressive encodings, while **Georgian and Tamil are largely insensitive** to encoding choice ([S4], C7). The practical reading for us: byte-level is fine for English-like text, but if multilingual coverage ever matters, encoding becomes a per-language design decision rather than a universal default.

### Q5. Evaluation changes?

A direct correction to how we have been reporting. **BPB is not tokenizer-agnostic**: it is tokens per byte times bits per token, the two factors do not cancel, and on *untrained* models BPB already prefers some tokenizers and vocabulary sizes, while on trained models BPB correlates only weakly with downstream performance ([S3], C6). Two further myths fall: lower BPB does not mean a better model, and the "unigram-normalised loss" is not tokenizer-agnostic either — its reported 0.989 correlation with BPB drops to **0.057** once a confounder is fixed ([S3]). The authors present a trilemma: no metric can simultaneously score only the true distribution best, give identical predictions identical scores, and tie all untrained models.

## Contradictions and gaps

- **This contradicts yesterday's recommendation.** I proposed training a differentiable global selector (SAS-style). The newest evidence says the loss is **head-local** and is recovered by giving a few heads full attention **without training** ([S1]). Both cannot be the first thing we do; the cheaper, better-evidenced intervention wins.
- **Our own reporting is partly invalidated.** We compared bits-per-byte across our byte model and (implicitly) token-based references. Within one tokenizer that is fine; across tokenizers it is not ([S3], C6).
- **Small-scale transfer is still unmeasured.** Every number in [S1] is at 8B parameters. Nothing read here tests whether head-local full attention helps at 6–20M parameters, which is our regime.
- **Q2 rests on secondary sources only** — the ratio claim is marked low confidence for that reason.
- **Budget:** 6 searches, 5 pages, well inside the 25/15/45 default; the run is a recency check, not a full survey.

## Sources

| # | Source | Type | Published / retrieved |
|---|--------|------|-----------------------|
| S1 | Lost in a Few Heads: Diagnosing and Repairing Block Selection in Sparse Attention — https://arxiv.org/abs/2611.21917 | primary | 2026-11-16 / 2026-11-27 |
| S2 | The Gating Mechanism of KV Cache Eviction — https://arxiv.org/abs/2611.07605 | primary | 2026-11-05 / 2026-11-27 |
| S3 | Tokenizer Myths and Where To Find Them — https://arxiv.org/abs/2611.04215 | primary | 2026-11-03 / 2026-11-27 |
| S4 | When does text encoding matter for language modeling? — https://arxiv.org/abs/2611.14459 | primary | 2026-11-10 / 2026-11-27 |
| S5 | Sliding Window Attention (SWA) — LLM Architecture Gallery — https://sebastianraschka.com/llm-architecture-gallery/swa/ | secondary | 2026 / 2026-11-27 |

## Method

Recency-focused run: five subquestions fixed before searching, queries restricted to the last month, and depth limited to the newest primaries on each thread. Every load-bearing sentence traces to a claim with an exact quote; `check` passed at verify and `--strict` at report. Budget: 6 searches, 5 pages, ~15 minutes (default 25/15/45). Retrieval date: 27/11/2026.
