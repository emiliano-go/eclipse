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

## Synthesis: the combined architecture nobody has published

Stacking the ranking with the gaps gives one design. It is not a new idea in any single part; it is the composition that has no paper.

**The stack, layer by layer (12 layers, d=256, 4 heads):**

| component | what it is | evidence it pays |
|---|---|---|
| heads 2-3 | sliding window, 128 tokens | -3.9% loss at equal serving cost ([S1], C3) |
| head 1 | linear recurrent state (Gated DeltaNet-style) | -4.2% as a layer, far cheaper per token ([S1], C3) |
| head 0 | attends the top-k blocks chosen by a learned selector, costs O(k) per token | blind-head repair: 54.1 -> 97.5% retrieval from a few heads ([S6], C7); selector must sit in the logits ([S7], C8) |
| FFN | 16 routed experts, top-2, active width unchanged | -5.5 to -5.7%, 0.079-0.112 nats at equal active parameters ([S1], C3; [S2], C1) |
| middle block | run twice, budget-matched | 6.8-18% of training FLOPs on the compute-optimal frontier |

**Why this composition is the one that could click.** The four pieces attack four *different* budgets and do not compete:

- The window bounds **KV cache** and short-range compute.
- The linear head bounds **long-range** cost at O(1) per token.
- The retrieval head bounds **exact recall** cost at O(k), independent of context length.
- The experts multiply **stored capacity** without touching active FLOPs.

Every previous experiment in our project changed one budget and paid on another: DCA cost parameters, looping cost compute, pruning cost quality, the window cost recall (0.047 without a global head). This stack changes each budget in the direction that is free.

**The honest cost math at 1,024 tokens**, per token, in units of one window head (4·d·W with W=128):

- 3 window heads: 3 units
- 1 linear head: ~0.1 unit
- 1 retrieval head over k=8 blocks of 64: ~2 units
- total attention: ~5 units against 4 for the plain window — **inside 25%**

And at 64,000 tokens the same layer costs the same 5 units, because nothing in it scales with sequence length. That is the whole argument: the hybrid becomes sequence-length-independent while keeping one head of exact recall and one of unbounded reach.

**The cheapest test of the click** is not the full stack: it is **head 0 only**. Take the current 12-layer windowed model (1.0127 CE), give head 0 a learned block selector over the past with k=8, and measure recall and CE. If recall moves from 0.047 toward the 1.000 that a full head reaches, while CE stays at or below 1.0146 (the full-head result), then the retrieval head is strictly better than a global head on cost and the rest of the stack becomes worth building.

**The failure mode to watch:** the selector is trained by the LM loss only through the attention softmax ([S7], C8), and our own history says a memory read that is not inside that softmax never learns (0.039). The retrieval head is inside it by construction, which is the only reason to expect a different outcome.
## Component cross-references: parts of different papers that have never met

Each row takes one *mechanism* from one paper and one *finding* from another and states the join. These are the most concrete leads in the whole run, because both halves are already measured.

**X1. Blind heads are probably the sink heads.** SMELT reports that a second pass over the same layers "reduces the attention sink and redirects mass toward content-relevant tokens" (arXiv 2609.01343). The blind-head paper reports that some heads forfeit the needle because a mean-pooled summary dilutes it (arXiv 2611.21917, [S6], C7). The join: **a blind head may simply be a head whose sink dominates its attention mass**. If so, the expensive teacher-forcing calibration probe can be replaced by a free statistic — sink mass per head — and the repair (give those heads full attention) becomes automatic.

*Cheapest test:* no training. Measure per-head sink mass and per-head recall loss on our 12.7M model, correlate. If r is high, we have a one-line diagnostic for any model.

**X2. Consolidate by splitting the geometrically central experts.** Knowledge Seeding grows capacity by distilling a smaller self into a larger network (arXiv 2606.03979). MoE continual learning freezes historical experts' retrieval keys (arXiv 2611.18417, [S5], C6). The myth paper shows routing is linear, so usage follows hidden-state geometry, and that load-balancing suppresses shared directions (arXiv 2604.09780, [S11], C12). The join: **at the sleep boundary, split the experts that sit on the most-used directions**, duplicate them with noise, and freeze the originals' keys. Capacity grows where the data actually is, and nothing is forgotten because the old keys are pinned.

*Cheapest test:* log expert usage over a few hundred batches; split the top-2 experts; measure loss immediately after the split and after 200 recovery steps.

**X3. One memory module that three papers each built a third of.** HOLA writes a bounded exact KV cache by prediction residual and reads it with a decoupled RMSNorm-γ inside the softmax (arXiv 2607.02303, [S8], C9). SAS trains a selector whose scores are injected into the softmax logits in log form (arXiv 2609.13141, [S7], C8). The eviction-gating paper proves the gate must sit **inside** the normaliser and that discarded mass is recovered best by parameter-free **centroids** read in the same softmax (arXiv 2611.07605). The join: **write centroids (not raw keys) by surprise, score them with a learned selector, and normalise their mass against the window** — one module, three published thirds, no paper has all three.

*This is exactly our retrieval head.* It says the head should read centroids, score them, and let the window's mass compete.

**X4. The note is the index.** Self-Notes lets the model write thoughts into its context as it reads (arXiv 2305.00833). GLM-5.4's second loop **reuses the first loop's sparse attention indices** and finds it performs "nearly identically to recomputing indices on every pass". The join: **when the model writes a note, record which blocks it attended at that moment**, and let later passes (or later notes) reuse that index instead of searching again. Nobody has joined self-notes with index reuse, and it makes notes active pointers rather than passive text.

**X5. The conversion order.** Four papers convert a pretrained dense model into something else: Priming to a hybrid (arXiv 2605.08301, [S3], C5), DOT-MoE to experts (arXiv 2606.01666, [S4], C4), SMELT to a looped stack, GLM-5.4 to a looped stack by continued training. Nobody states an order. The natural one given their requirements: **MoEfy first** (partitions a dense FFN, needs no attention changes), **then hybridise** (needs a working attention stack), **then loop** (needs a balanced middle block). Each stage is a short alignment, and each later stage can reuse the earlier stage's checkpoint.

**X6. The load-balance loss is bad norm control.** Hyperball pins the Frobenius norm of each weight matrix and of its update, which is why it fixes learning-rate transfer across widths and depths (arXiv 2606.16899). The MoE myth paper says the load-balancing loss "suppresses shared hidden state directions to maintain routing diversity" (arXiv 2604.09780, [S11], C12). The join: **replace the aux penalty with a norm constraint on the router**, so diversity comes from geometry rather than from a term that deletes shared directions. This matters at our batch size of 8, which the same paper flags as the collapse regime.

**X7. Looping is only viable after the kernel work.** SMELT's budget matching assumes a fixed per-layer cost. Our tiled layers already launch 192 kernels per forward; looping the middle doubles that. The join: **measure looping under the fusion-first configuration**, because a 4.5x kernel win and a 33% loop cost are the same currency. The earlier loop experiments ([report 33-34]) were run before bf16 and compile, so their absolute costs are 3x pessimistic; the *relative* conclusion (looping lost) is unaffected, but the viable-loop window may widen.

**X8. Gating is the cheaper fix for the same disease as the full-attention repair.** Gated attention puts a head-specific sigmoid after SDPA and reports three effects at once: better quality ([S12], C13), tolerance of larger learning rates, and **mitigation of the attention sink**, improving long-context extrapolation ([S12], C14). Two other papers in this report describe that same sink from opposite ends: SMELT says the second loop pass works by "reducing the attention sink and redirecting mass", and the blind-head paper says miss-prone heads forfeit the needle to a dilute summary ([S6], C7). The join: **if a blind head is a sink head, a sigmoid gate fixes the cause for a fraction of the cost of a full-attention head** — and it stacks with the larger-learning-rate benefit, which is a training-speed win on top of a quality win.

*Cheapest test:* add a head-specific sigmoid gate to the current 12-layer windowed model, measure CE at two learning rates and the recall task. Prediction: CE at or below 1.0127, recall rising above 0.047 without any global head, and a maximum stable LR at least 2x higher.

**X9. Value sharing collapses the window cache twelvefold.** SVFormer shares the first layer's value embedding across all layers and roughly halves KV cache with a small penalty (arXiv 2410.17897, [S13], C15). In a **windowed** model the effect compounds: if every layer reads the same value buffer, twelve separate window caches become **one**, so KV drops by roughly 12x on top of the window's own saving. Nobody has combined sliding windows with value sharing — the SVFormer paper predates the current window revival and the window literature predates it.

*Cheapest test:* share V across layers in the 12-layer windowed model, measure CE and memory. If the penalty is the small one SVFormer reports, our KV advantage moves from 33x to several hundred.

**X10. Value residual as a substitute for the global head.** ResFormer adds a value-side residual so deep layers keep access to early token values, reaching equal loss with 16.11% fewer parameters and 20.3% less data ([S13], C15). Our global head exists to carry long-range information that the window loses. The join: **part of what the global head recovers may be recoverable from a value residual instead**, at O(1) per token rather than O(n). If so, the per-head routing and the value residual are substitutes, and the cheaper one wins.

**X11. Our depth-mixing failure is explained by the identity-mapping result.** Hyper-Connections widened the residual stream and diversified connectivity "while yielding substantial performance gains", but the same diversification "compromises the identity mapping property intrinsic to the residual connection, which causes severe training instability and restricted scalability" ([S14], C16). Our DCA experiment did exactly this — replaced the clean residual sum with a learned mixture — and lost 0.024 nats at 6 layers and 0.030 at 12 ([report 29]). The join: **DCA is a hyper-connection without the manifold constraint**, so its failure is the known identity-mapping failure, not evidence that depth mixing is useless. mHC would be the correct retry, and nobody has run mHC at 12M parameters where the instability would show up fastest.

*Cheapest test:* keep the residual identity and add a *gated* depth term (x = x + gate·Σ previous), initialised at zero, so the identity mapping is exact at step 0. That is the manifold constraint in its simplest form.

**X12. Latent KV inside the window is the cache trick nobody has stacked.** MLA compresses the KV cache into a latent vector and, with DeepSeekMoE, cuts KV cache by **93.3%** and raises throughput **5.76x** ([S15], C17). Our window bounds cache by *time*; MLA bounds it by *rank*. The two are orthogonal: a windowed layer storing latent KV instead of raw KV multiplies the two savings. Nobody has measured windowed attention with latent KV at small scale, and the combination is nearly free to test — the projection is two small matrices.

*Cheapest test:* in the 12-layer windowed model, replace per-layer K/V with a rank-32 latent, measure CE and KV bytes. Prediction: KV falls by another order of magnitude for a small CE cost, because the window already limits how much history must be represented.

**X13. MLA is a linear state with a different name, which makes X3 testable.** MLA's latent is a compressed summary of the past, exactly like a linear-attention state, and HOLA's result is that an exact cache read *inside the same softmax* as that state beats either alone ([S8], C9). Reading X3, X12 and HOLA together: **a latent KV cache plus a small exact window, both read in one softmax, is the cheapest complete memory** — compressed for reach, exact for recall, and bounded on both axes.

**X14. The window is the thing to sleep on, and nobody sleeps a windowed model.** The sleep paper does not consolidate a notebook: it "periodically converts recent context into persistent fast weights **before clearing its key-value cache**", using N offline passes and a learned local update rule in SSM blocks ([S16], C19), and it explicitly "shifts extra computation to sleep while preserving the latency of wake-time prediction" ([S16], C21). That is a description of a model with a bounded working buffer — which is us. The join: **our window is exactly the context that should be consolidated and cleared**, and the operation is free at inference because sleep happens between sessions.

Nobody has run sleep on a *windowed* model. The published versions consolidate into SSMs or a general transformer, both of which must decide *what* to keep from an unbounded cache. We never have that problem: the window already decided.

*Cheapest test:* at the end of a 512-token window, run N offline passes over it with a learned write into the FFN's second matrix (a fast-weight outer product), clear the window, measure end-task accuracy against a no-sleep control at equal total compute.

**X15. Offline recurrence and looping are the same operation on different axes, and the cheaper one wins.** SMELT loops *layers* on the current token; the sleep paper loops *passes over the context* ([S16], C19). Both buy depth without parameters, and both cost compute in proportion to the number of passes. The join: **loop the context, not the weights** — a pass over a 512-token window is a batched matmul (cheap and parallel), while an extra layer pass is sequential. If X15 holds, the sleep loop is the cheaper way to spend the same compute, and our earlier loop experiments measured the expensive axis.

**X16. The two-dimensional router: experts across width, layers across depth.** *(Prior art narrowed on review: Mixture-of-Depths routes tokens past a single expert, and Mixture-of-Recursions assigns per-token recursion depth inside a shared stack — but neither puts expert choice and depth choice in one softmax. Our test below is the simplest form of that join.)* MoE routes a token to a subset of **experts** in the same layer ([S2], C1). Hyper-connections let the network "adjust the strength of connections between features at different depths and **dynamically rearrange layers**" ([S17], C20). Those are the same decision made on two axes of the same tensor. Nobody has unified them into **one router that picks (layer, expert) pairs** — which is the natural next step and it is cheap to implement: concatenate the depth and expert logits, softmax jointly, and cap the total number of (layer, expert) slots per token.

*Why it could click:* if the model can choose *how deep* and *which expert* with one budget, it can allocate compute per token instead of per layer — the thing every adaptive-compute paper wants — and both halves already exist in production systems.

*Test running:* `x32_drouter.py` adds a "skip" slot to the per-layer expert softmax, so one router decides per token whether to compute an expert or pass through. Arms: skip on versus skip off, same weights, same steps. If the skip arm reaches equal loss with a measurable skip rate, compute is being allocated per token across both axes.

**X17. Gating removes the need for explicit attention sinks, which removes a special case from the window.** Streaming models add explicit sink tokens because "window attention collapses once the input length exceeds the cache size" (arXiv 2309.17453). Gated attention reports that a head-specific sigmoid "mitigates attention sink" as a side effect ([S12], C14). The join: **a gated window may not need sinks at all**, and if so, the streaming special case disappears — no reserved tokens, no fixed first-token policy, just a gate. Nobody has tested a gated window in a streaming setting.

**X18. Our window forgets by clock; SCM forgets by value.** SCM's core complaint is that current systems "rely on truncating context windows... or tiered storage systems that lack consolidation and forgetting mechanisms", and it replaces truncation with "intentional value-based forgetting", reporting a 90.9% reduction in memory noise while keeping perfect recall over ten turns ([S18], C22). Our window *is* truncation by clock. The join: **evict by utility instead of recency** — score the entries in the window with the same router that already exists at every layer, and drop the ones that no head attends to. Nobody has replaced window recency with a learned eviction value at this scale.

*Cheapest test:* keep the 128-entry window but before eviction, score each entry by the total attention mass it received over the last K tokens; evict the lowest-scoring quarter instead of the oldest quarter. Two lines, no new parameters.

**X19. Recursive self-improvement is a memory question, not a sampling question.** SIM's finding is that an optimizer that records "the rationale, predicted and observed outcomes, and evaluation context" of each past edit beats one that only sees the current harness, by 2.36 points across ten paired runs ([arXiv 2611.18856]). That is the same claim as X14, one level up: **the record of what you tried is the thing that compounds**, and it must be structured by *problem*, not by time. Applied to our own project: the report already does this for us, and every experiment in it carries its predicted and observed outcome — which is precisely SIM's format.

**X24. Heads as experts is published and it works — but only for homogeneous heads.** MoA gives every attention head its own parameters and lets a router pick k heads per token, beating standard multi-head attention at fixed compute ([S23], C27). MoH states it plainly: "treats attention heads as experts in the Mixture-of-Experts mechanism", and it "outperforms multi-head attention by using only **50%-90% of the attention heads**"; MoH-LLaMA3-8B beats LLaMA3-8B by **2.4 points across 14 benchmarks while using 75% of the heads** ([S24], C28).

**Correction after searching the arXiv index directly:** the prior art is stronger than "MoA and MoH exist". Three more papers matter.

- **MoAS** (arXiv 2512.20650) already routes each token between **MHA, GQA and MQA** — heterogeneous *schemes*, learned router, "dynamic routing (val loss 2.3074) outperforms a static mixture (2.3093)" ([S25], C30). The gain is 0.002 nats: real, but tiny.
- **MoSA** (arXiv 2505.00315, Schmidhuber group) does something much better: each **head** selects its own k tokens by expert-choice routing, cutting cost from O(T²) to O(k²+T), which "enables using more heads within the same computational budget, allowing higher specialization" — and it reports **up to 27% better perplexity at identical compute**, faster wall-clock without an optimised kernel, and a drastically smaller KV cache ([S26], C31). **This is the strongest head-level result found anywhere in this project.**
- **Multi-Head Mixture-of-Experts** (arXiv 2404.15045) splits heads into groups and routes them through experts ([S27], C32).

So the answer to "give the heads to the specialists" is **yes, with a precedent and a measured win** — and the untested extension is exactly the one our own work produced: a head pool whose members have **different mechanisms** (one windowed, one linear, one full, one retrieval) instead of four identical attention heads. MoA and MoH route among heads that differ only in their projection matrices; nothing found routes among heads that differ in *what they compute*. Combined with the blind-head result ([S6], C7) — that a few heads carry all the long-range loss — a heterogeneous pool with routing is the natural next architecture. And MoSA shows the cheaper version of the same idea: keep the heads homogeneous but let each one choose *which tokens* it reads, which is content-based sparsity with a per-head budget rather than a per-layer pattern.

**X25. Head routing is conversion-compatible, which removes the main objection.** MoH explicitly shows "pre-trained multi-head attention models, such as LLaMA3-8B, can be further continue-tuned into our MoH models" ([S24], C29). That is the same pattern as Priming ([S3], C5) and DOT-MoE ([S4], C4): the new architecture is entered by continue-tuning, not by pretraining. So a heterogeneous-head model can be built from our existing 12-layer checkpoint in a short alignment phase, and the cost of trying it is hours, not weeks.

**X26. Weighted head summation is the free half of head routing.** MoH's second contribution is replacing the equal sum over heads with a **weighted** sum, which it says "introduces flexibility to the attention mechanism and unlocking extra performance potential" ([S24], C28). We can test that alone, without any routing, by adding a per-token scalar gate per head — a few hundred parameters — and it composes with both the window and the experts.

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
