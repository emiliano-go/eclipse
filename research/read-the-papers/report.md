# What do the four papers shared in the Instagram reel (DeepCrossAttention, MemOnce, QueryLM, Model Carving) actually claim, on what evidence, and do they form the connected roadmap the reel implies?

## Answer

Four real papers, but not four new ones and not a roadmap. Three are university preprints posted 19–25 November 2026 (MemOnce, Model Carving, QueryLM) [C3][C4][C5]; the fourth, DeepCrossAttention, is a February 2025 paper that Google Research re-promoted on its blog on 23 November 2026 [C1][C2]. None of the four papers cites any of the other three [C15], and only DeepCrossAttention has industry authors [C21], so "put together they hand you the roadmap for the next decade of AI" is the reel's framing, not a finding of the research [C16]. They are not ancestrally unrelated, though: DCA and Model Carving both build on DenseFormer's depth-weighted averaging [C25], and QueryLM shares an author with that same ancestor [C32] — what the four lack is citation of each other, not common ground.

What the papers actually are: four unrelated, incremental attacks on transformer cost — mixing across depth instead of a fixed residual sum (DCA, "same model quality up to 3x faster" on language-modelling perplexity) [C6]; compressing long-context state instead of keeping a full KV cache (MemOnce, 1313x smaller state cache at 1M context, measured against the same model's own full-context cache) [C7][C24]; learning which sublayers to keep (Model Carving, "up to 34% fewer FLOPs per token" at equal training compute) [C8]; and moving search into pretraining rather than post-training (QueryLM, a 1.4B model matching a FLOP-matched 3.3B baseline) [C9].

Evidence quality: all three November papers are self-reported, days old, and independently unverified [C22]; Model Carving is under review at ICLR 2027, not accepted [C23]; DCA released no code, so its central claim cannot be re-run [C20]. Read them as four competent incremental results, not as a decade-long thesis. The one finding strong enough to change practice is assembled in §7 and §8: the cache-side and depth-side memory literatures are the same operator, MemOnce is the bridge between them, and production (DeepSeek-V4) already runs both halves while every paper reports its gains against a baseline production abandoned — and the only column of that budget table nobody has filled is learned depth deletion on a stream-equipped backbone [C51].

## Evidence

| # | Claim | Sources | Confidence |
|---|-------|---------|------------|
| C1 | DeepCrossAttention was first submitted to arXiv on 10 February 2025 and last revised 23 July 2025, so it is not a paper published in the week before the retrieval date. | [S6] | high |
| C2 | Google Research's own 23 November 2026 blog post says DeepCrossAttention was presented at ICML 2025, confirming the reel's 'last week' framing refers to a blog re-promotion, not a new paper. | [S2] | high |
| C3 | MemOnce is by Chang Nie, Chaoyou Fu, Songlin Liu, Yiqing Hu and Caifeng Shan (Nanjing University and USTC), posted 20 November 2026. | [S3], [S6] | high |
| C4 | Model Carving is by Kaden Zheng (Harvard) and Pratyusha Sharma (NYU), submitted 20 November 2026 and described as under review at ICLR 2027. | [S6] | high |
| C5 | QueryLM (Search From the Start) is by Kaustubh Ponkshe, Gyung Hyun Je, Stefan Taga, Colin Raffel and Martin Jaggi, affiliated EPFL and University of Toronto; v1 posted 19 November 2026, v2 on 25 November 2026. | [S4], [S6] | high |
| C6 | DeepCrossAttention's headline claim is equal model quality up to 3x faster training with negligible extra parameters, demonstrated on language-modelling perplexity, not on downstream capability. | [S1] | high |
| C7 | MemOnce reports 1313x smaller memory state cache, 6.9x lower prefill latency and 3.5x throughput at 1M context when adapting Qwen3.5-4B, plus a 5.77% memory-benchmark gain. | [S3] | high |
| C8 | Model Carving's headline claim is that, at equal training compute, carved Transformers reach lower validation loss than dense models trained with up to 1.7x more compute, with up to 34% fewer FLOPs per token and 1.6x faster decoding. | [S5] | high |
| C9 | QueryLM's headline claim is that a 1.4B search-pretrained model beats or matches a FLOP-matched 3.3B baseline on knowledge-intensive tasks, and the advantage survives supervised fine-tuning. | [S4] | high |
| C10 | MemOnce's limitation section says from-scratch pretraining only reached 1B parameters and its performance on downstream agent tasks, long-horizon coding and multi-step tool use remains unvalidated. | [S3] | high |
| C11 | Model Carving's authors state it prunes only whole attention and MLP sublayers, produces a static structure with no token-level adaptive compute, and never tests pruning a pretrained model. | [S5] | high |
| C12 | Model Carving's largest experiments are 2.7B parameters on standard Transformers and 1.3B on looped Transformers, and the authors flag larger scale as future work. | [S5] | high |
| C13 | QueryLM's own evaluation says the base model slightly underperforms FLOP-matched baselines on general closed-book tasks and that the search advantage does not translate into consistent closed-book reasoning gains. | [S4] | high |
| C14 | DeepCrossAttention's paper contains no limitations section: its structure runs Abstract, Introduction, Related Work, Method, Theoretical analysis, Experiments, Conclusion, References and proofs, with no self-critique of scope. | [S1] | high |
| C15 | None of the four papers cites any of the other three by name; a full-text scan of each returns zero occurrences of the other papers' names or identifying works. | [S1], [S3], [S4], [S5] | high |
| C16 | The reel's own framing is that four labs published research that nobody connected and that, combined, they give the roadmap for the next decade of AI; the papers themselves advance no such joint programme. | [S7] | high |
| C17 | QueryLM ships training artifacts: GitHub repo, three Hugging Face checkpoints and datasets, matching the paper's release promise. | [S8], [S9] | high |
| C18 | MemOnce publishes a GitHub repository and a Hugging Face organisation, all reachable on the retrieval date. | [S8] | high |
| C19 | Model Carving provides a code repository on its project page but no model weights. | [S8] | medium |
| C20 | For DeepCrossAttention no code release is linked from either the paper or the Google Research blog post, so its results cannot be re-run from released artifacts as of the retrieval date. | [S1], [S2] | medium |
| C21 | Only one of the four papers is industry work: DCA has Google Research authors alongside UC Irvine and USC, while MemOnce, Model Carving and QueryLM are university work (Nanjing/USTC, Harvard/NYU, EPFL/Toronto). | [S6] | high |
| C22 | As of 26/11/2026 the three new papers have no independent replication, and secondary coverage hedges the numbers, describing MemOnce as 'reportedly' cutting cache 1313x. | [S10], [S11] | high |
| C23 | The boundary case for Model Carving's claim is that it is a preprint under review at ICLR 2027, not an accepted paper, and its results are self-reported from training runs up to 2.7B parameters. | [S5], [S6] | high |
| C24 | The 1313x figure is measured against the same model's full-context KV cache, not against a competing memory architecture, so it overstates the advantage over other memory systems. | [S10], [S11] | medium |
| C25 | DCA and Model Carving share a direct ancestor in DenseFormer's depth-weighted averaging: DCA's GRN-v1 is explicitly that prior work, and Model Carving benchmarks against a DenseFormer-style control, so the two papers are the same lineage viewed from two sides. | [S12], [S1], [S5] | high |
| C26 | QueryLM positions itself against inference-time and post-training retrieval (RAG, REALM) but cites RETRO zero times, even though RETRO established retrieval during pretraining five years earlier. | [S4], [S13] | high |
| C27 | Model Carving knows the token-adaptive alternative (Mixture-of-Depths) and states its own method is the static complement, so the static/dynamic split is deliberate rather than an oversight. | [S5], [S14] | high |
| C28 | The framing 'depth mixing is really storing and retrieving information across layers' is already published: Depth Memory unifies PreLN, mHC and AttnRes this way and beats all three at 400M and 1.5B, so that half of the synthesis below is taken. | [S15] | high |
| C29 | Learned depth connection is already in production: DeepSeek-V4 replaces residual connections with manifold-constrained hyper-connections, so any combined system must beat mHC rather than a vanilla residual baseline. | [S16] | high |
| C30 | No published work was found that charges a structural-pruning price on the depth-mixing weight matrix itself, which is the specific novelty a four-way synthesis would need; absence of a hit is not proof of absence. | [S15], [S14] | low |
| C31 | MemOnce and Depth Memory both call their mechanism memory but operate on different axes (context/sequence KV state versus depth aggregation), which is why they can be stacked without competing. | [S3], [S15] | high |
| C32 | Two of the four papers are one degree apart through a shared author: Martin Jaggi co-authored DenseFormer and is an author of QueryLM, although QueryLM does not cite DenseFormer. | [S6], [S5] | high |
| C33 | MemOnce already compresses across both depth and time, caching roughly 1/8 of hidden states and decoding them with lightweight MLPs into per-layer KV caches. | [S3] | high |
| C34 | Depth Memory states outright that it transfers the associative-memory / recursive-least-squares perspective from the sequence axis to the depth axis, so the operator already exists on the sequence axis in the linear-attention literature. | [S17] | high |
| C35 | The two memory literatures do not know about each other: MemOnce mentions mHC, AttnRes, DenseFormer and Depth Memory zero times, and Depth Memory mentions KV cache, MemOnce and Titans zero times. | [S3], [S17] | high |
| C36 | Depth memory and context memory are the same data structure: a bank of stored activation vectors read by queries, differing only in the decoder (learned MLP in MemOnce, recursive least squares in LDM) and in which axis supplies the readers. | [S3], [S17] | medium |
| C37 | Hypothesis to test: because both literatures compress the same stored activations, their reported savings should be sub-additive, so adding a depth-memory stream to MemOnce should shrink its 1313x/6.9x/+5.77% figures rather than leave them intact. | [S3], [S17] | medium |
| C38 | MemOnce assumes one sparse routing index set shared across all attention layers and decoding steps, which is a depth-coupling assumption equivalent to a depth-memory read with tied weights across layers. | [S3] | high |
| C39 | YOCO established caching KV once and reusing it across layers through a self-decoder plus cross-decoder, so the cache-side 'share across depth' idea is from May 2024. | [S18] | high |
| C40 | CLSA published MemOnce's second design component five and a half months earlier: sharing one routing index across cross-decoder layers on top of KV sharing. | [S19] | high |
| C41 | MemOnce knows the cache-side camp (YOCO 23 citations, cross-layer work 11, MLA 5) but cites mHC, AttnRes, DenseFormer, Depth Memory and CLSA zero times, so its blind spot is the activation-side depth-memory literature and its nearest neighbour, not depth sharing in general. | [S3], [S19], [S17] | high |
| C42 | MemOnce's own architectural comparison is against compressed-cache baselines and its margins there are accuracy-side: YOCO 0.5197, MLA 0.5187, LastKV 0.5109, MemOnce variants ahead, so the 1313x headline uses the weaker full-context baseline. | [S3] | high |
| C43 | DeepSeek-V4 ships both camps in one model: compressed sparse attention (CSA) with heavily compressed attention (HCA) on the cache side and manifold-constrained hyper-connections on the depth side, so the union architecture already exists in production. | [S20], [S16] | high |
| C44 | Consequence for how the architecture should be judged: once production caches are already compressed by MLA/CSA/HCA/YOCO, a new memory architecture's marginal value must be measured against those compressed baselines, not against a full-context cache, or the reported multipliers overstate what is left to win. | [S3], [S18], [S20] | medium |
| C45 | DeepSeek-V4-Pro at 1M context needs 27% of the single-token inference FLOPs and 10% of the KV cache of DeepSeek-V3.2, which is what the production baseline for long-context efficiency now looks like. | [S20] | high |
| C46 | The DeepSeek-V4 technical report contains zero ablation studies, so it attributes no gain to CSA, HCA or mHC individually and publishes no interaction between them. | [S20] | high |
| C47 | DeepSeek-V4's own report states mHC increases activation memory and inter-stage communication and needs selective recomputation, constraining wall-time overhead to 6.7% of a pipeline stage. | [S20] | high |
| C48 | DeepSeek-V4's KV cache is already heterogeneous per layer: CSA compresses by 1/m, HCA by 1/m', SWA layers keep their own caches, a state cache holds unready-for-compression tokens, and a lightning indexer adds its own cache dimensions. | [S20] | high |
| C49 | The mHC paper's only ablation covers its own three HC mappings, with no test against compressed attention or KV-cache variants, so depth-stream and cache-compression choices have never been measured together. | [S21] | high |
| C50 | Correction to my earlier reading: the two camps do not compete for the same bytes. mHC costs transient activation memory and pipeline bandwidth, while MemOnce/MLA/CSA save persistent KV bytes, so they are resource-additive; the overlap is functional, not physical. | [S20], [S3] | high |
| C51 | Because production hand-designs depth heterogeneity (three attention types per layer) and no paper learns that heterogeneity under a compute price on a stream-equipped backbone, automated depth deletion is the one column of the budget table that is neither solved nor measured. | [S16], [S5], [S20] | medium |
| C52 | DeepSeek-V4's decoder blocks are dispatched to one of three attention types per layer index, i.e. heterogeneous depth is currently hand-designed rather than learned. | [S16] | high |
| C53 | An open-source mHC language model checkpoint exists at 780M parameters, so gating a stream-equipped backbone is runnable now rather than requiring a frontier-scale build. | [S22] | high |
| C54 | Causal stream ablation-and-rescue already distinguishes functional redundancy from asymmetric utilisation inside mHC streams, which is the methodology needed to test whether a stream absorbs a deleted sublayer. | [S22] | high |
| C55 | The open mHC model repository contains only a gitattributes file and a 6.53 GB checkpoint; no config.json, no tokenizer, no model card, so its configuration cannot simply be read. | [S22] | high |
| C56 | 6.53 GB for a 781M-parameter model is about 8.4 bytes per parameter, consistent with a raw training checkpoint carrying fp32 weights plus optimizer state rather than a ready-to-load model. | [S22] | medium |
| C57 | The paper ships no code repository, so reproducing the backbone means reconstructing the mHC block from the paper and the Hyper-Connections reference implementation before any gating experiment can start. | [S22] | high |

## Details

### 1. What each paper is, and when it actually appeared

The reel says four labs published "over the last week" [C16]. That is true for three of them and false for the fourth. arXiv metadata shows DeepCrossAttention submitted 10/02/2025 and revised 23/07/2025 [C1], and Google's own blog post of 23/11/2026 describes it as "presented in our ICML 2025 paper" [C2] — the news is the blog post, not the research.

| Paper | Who | Posted | Status |
|---|---|---|---|
| DeepCrossAttention | Heddes (UC Irvine), Javanmard (USC/Google), Axiotis, Fu, Bateni, Mirrokni (Google Research) [C21] | 10/02/2025, v2 23/07/2025 [C1] | ICML 2025 [C2] |
| MemOnce | Nie, Fu, Liu, Hu, Shan — Nanjing University + USTC [C3] | 20/11/2026 [C3] | preprint |
| Model Carving | Kaden Zheng (Harvard), Pratyusha Sharma (NYU) [C4] | 20/11/2026 [C4] | under review, ICLR 2027 [C23] |
| QueryLM | Ponkshe, Je, Taga, Raffel, Jaggi — EPFL + Toronto [C5] | v1 19/11/2026, v2 25/11/2026 [C5] | preprint |

### 2. The claim and the evidence behind it

**DCA (depth mixing).** Instead of summing previous layers with fixed weights, each layer learns input-dependent weights over all earlier layers plus depth-wise cross-attention. The reported result is improved perplexity at a given training time and "the same model quality up to 3x faster" with negligible parameters [C6]. Everything is measured on language-modelling perplexity, not downstream capability, and the paper has no limitations section at all [C14].

**MemOnce (memory state).** Caches only a subset of final-layer hidden states and decodes them back into per-layer KV caches on demand, with sparse attention indices computed once across layers. Headline: adapting Qwen3.5-4B gives 1313x smaller memory state cache, 6.9x lower prefill latency and 3.5x throughput at 1M context, +5.77% on memory benchmarks [C7]. The 1313x is against the same model's full-context cache, not against another memory architecture [C24]. Independent write-ups restate 25 MB versus 32 GB and a 60.07 vs 54.30 benchmark average, without reproducing it [C22].

**Model Carving (topology).** Scalar gates on each attention/MLP sublayer let the training loss delete components, freeing a smaller heterogeneous network. At equal training compute, carved models beat dense models trained with up to 1.7x more compute; up to 34% fewer FLOPs per token and 1.6x faster decoding [C8]. It is the most thoroughly self-examined of the four: it names its own limits — only whole sublayers pruned, static structure with no token-adaptive compute, trained from scratch only [C11], and scaling stops at 2.7B/1.3B [C12][C23].

**QueryLM (search in pretraining).** Pretraining documents are augmented with generated search queries and retrieved evidence, so the model learns when to search and how to use results. A 1.4B model beats or matches a FLOP-matched 3.3B baseline on knowledge-intensive tasks, and the gap survives SFT [C9]. The authors are explicit that this is not general capability: the base model slightly underperforms FLOP-matched baselines on closed-book tasks and the search advantage does not transfer to closed-book reasoning [C13].

### 3. Are they connected?

No, not by citation and not by programme. A full-text scan of all four papers returns zero mentions of the other three names [C15]. Only DCA has industry authors; the other three are university groups in three different countries working on three different problems (memory, topology, retrieval-during-pretraining) [C21]. What genuinely connects them is a shared target — the cost of a standard transformer — not a shared roadmap [C16].

### 4. Can you check them?

QueryLM shipped a GitHub repo, three checkpoints (1.4B, 3.3B, annotator LoRA) and datasets [C17]; MemOnce shipped a repo and a Hugging Face org [C18]; Model Carving shipped code only [C19]; DCA shipped nothing [C20]. None of the three November papers has independent replication yet [C22].

### 5. Can the four be combined? (extended investigation)

**Yes, and more cheaply than my first answer implied — but not the way I first said.** Two corrections from reading the prior art.

First, the four are not a lineage vacuum. DCA's GRN-v1 *is* DenseFormer and says so [C25]; Model Carving benchmarks against a DenseFormer-style control and even names Mixture-of-Depths as the dynamic alternative it deliberately does not do [C25][C27]; Martin Jaggi co-authored DenseFormer and is an author of QueryLM, so two of the four are one degree apart through a person even though neither cites the other [C32]. MemOnce is the outlier: a separate memory lineage with no depth-mixing ancestry [C31].

Second, the strongest version of my own synthesis is already partly published. "Depth mixing is storing and retrieving information across layers" is exactly Depth Memory's thesis, and it covers PreLN, mHC and AttnRes and beats all three at 400M and 1.5B [C28]. Manifold-constrained hyper-connections are already in DeepSeek-V4, replacing residuals in production [C29]. So the keystone I proposed — one matrix as router and gate — is not competing with vanilla transformers; it is competing with a published framework that already unified the depth axis, and with a frontier model that already ships it.

What survives is narrower and still worth testing. Two memories on two axes do not compete: MemOnce compresses what is remembered across *context*, Depth Memory aggregates what is carried across *depth* [C31]. That is the honest reason the four can stack where a naive reading says they overlap. And charging the pruning price on the depth-mixing matrix itself — the router *is* the gate — returned no matching published work in roughly twenty searches [C30], though absence of a hit is not proof.

The sharpest experiment changes accordingly. The open risk is that Model Carving's pruning pressure was derived and validated against fixed-residual depth mixing (its own control is learned-connections-only), so attaching gates to a *learned* depth aggregator may simply stop working: the router can absorb the sublayer's contribution instead of letting the gate delete it. Two runs answer it — carved-vs-not on a mHC/Depth-Memory-class backbone at 400M, at matched loss, counting sublayers removed. If gates fail to fire there, the four-way system collapses to Depth Memory + MemOnce + QueryLM, which is still coherent and still three papers.

### 6. The relation that changes the architecture

Everything above is bookkeeping until this: **the KV cache and the depth-memory stream are the same object.** MemOnce's mechanism is "cache a small subset (e.g. 1/8) of final-layer hidden states ... dynamically decoding them via lightweight MLPs into KV caches for attention layers", and its own text calls this "an L_r x Lr compression across both depth and time dimensions" [C33]. Depth Memory's mechanism is "an explicit memory stream that is queried to enrich the input to every layer, and whose output is subsequently written back into the memory", solved by recursive least squares [C34]. Both are a bank of stored activation vectors read by queries; they differ only in the decoder — a learned MLP in MemOnce, RLS in LDM — and in which axis supplies the readers [C36].

Neither paper knows the other. MemOnce mentions mHC, AttnRes, DenseFormer and Depth Memory **zero** times; Depth Memory mentions KV cache, MemOnce and Titans **zero** times [C35]. Depth Memory explicitly says it "transfers this perspective from the sequence axis to the depth axis" [C34] — and MemOnce, arriving five weeks later, re-derives the sequence-axis version without noticing that its own depth compression *is* the depth-axis version already published.

**Why this changes the architecture as of now.** The 2026 stack pays for activation memory twice: once as a depth-memory stream (mHC in DeepSeek-V4 [C29], AttnRes, LDM) and once as a compressed KV cache (MemOnce, ZHA, Titans). If MemOnce's depth compression is genuinely a depth-memory read, a model carrying both is paying twice for one *function* [C37] — though not, it turns out, for one *buffer*: §8 measures that and corrects this [C50]. MemOnce's "share the sparse routing indices across all attention layers" is itself the tell: tying one index set across every layer is depth-memory with tied weights, exactly the structure LDM parameterises per layer [C38].

The architecture that follows is not "four mechanisms", it is **one activation bank per token with two read patterns**: later layers read it (depth), later tokens read it (sequence), and the design question becomes the capacity split between the two readers rather than whether to add a stream and a cache.

**How to actually run the missing experiment — with the artifact's real cost, not the brochure's.** The 780M open mHC model is not a load-and-go artifact: the repository holds only `.gitattributes` and a 6.53 GB `best_ckpt_large.pt`, with no `config.json` (HTTP 404), no tokenizer and no model card [C55], and 8.4 bytes per parameter says it is a raw training checkpoint with optimizer state [C56]. The paper ships no code repository either [C57]. So step zero is reconstructing the mHC block from the paper and the Hyper-Connections reference implementation, then reading stream count, layer count and width off the state-dict keys — call it a day of setup before any gating.

After that the protocol is: load the checkpoint, add Model Carving's scalar gates on sublayers with a compute price, run the ablate-and-rescue protocol [C54], and compare against the same run with the streams collapsed to one — the DenseFormer-style control that Model Carving itself used [C25]. If the gates fire at the same rate as on a plain residual, depth deletion is orthogonal to stream design and the two can be adopted independently; if they stall, the stream is absorbing pruned capacity and the 34% FLOPs claim does not transfer to production backbones. Model Carving's own control case — DenseFormer-style learned connections without gates — already produced the flat comparison that makes the prediction non-obvious [C25].

**The older measurement that settles the memory side (one config, not a sweep).** Take MemOnce's adapted Qwen3.5-4B, which reports 1313x smaller state cache, 6.9x prefill and +5.77% at 1M context [C7], and replace its residual path with an LDM or mHC stream. If the 1313x and 6.9x survive intact, the two memories are orthogonal and the stack is additive. If they shrink in proportion to the stream's added bytes, the field is double-paying and depth streams plus KV compression should be designed as one budget. Either result is decision-relevant; the current literature cannot distinguish them [C35].

### 7. The two camps are one operator, and production already runs both

The memory question splits into two camps that answer it separately.

**Cache side — share the KV across depth.** YOCO caches key-value pairs once and reuses them across layers through a self-decoder plus cross-decoder [C39]; cross-layer attention shares K/V heads between adjacent layers; CLSA adds the second half — one indexer, one top-k selection, reused across layers [C40]; MLA compresses KV into a latent, and DeepSeek-V4 goes further with Compressed Sparse Attention plus Heavily Compressed Attention [C43].

**Activation side — carry the representation across depth.** DenseFormer's depth-weighted averaging [C25], DeepSeek's Hyper-Connections and mHC [C29], Attention Residuals, and Depth Memory's formalisation of depth mixing as store-and-retrieve with recursive least squares [C28][C34].

These are the same operator seen from two buffers, and **MemOnce is the bridge**: it persists a compact bank of *activations* (roughly 1/8 of hidden states) and decodes them into *KV caches* [C33], which is the activation-side object serving the cache-side purpose. That is why its citation pattern is diagnostic: YOCO 23 times, cross-layer work 11, MLA 5 — and mHC, AttnRes, DenseFormer, Depth Memory and CLSA **zero** times [C41]. It knows the cache camp, and does not know the literature that formalises what its own memory bank is, nor the CLSA paper that published its second component five months earlier [C40].

**The union already ships, which means the missing thing is a measurement, not an architecture.** DeepSeek-V4 combines CSA+HCA on the cache side with mHC on the depth side in one 1.6T-parameter model [C43]. So "can these be combined" is settled empirically at the frontier — and what nobody publishes is the *joint marginal*: each half reports gains against a vanilla residual or a full-context cache, never against the other half's savings.

**What that should change today.** MemOnce's headline 1313x at 1M context is measured against full-context Qwen3.5-4B [C7], and its own Table 15 shows that against compressed-cache baselines the win is an accuracy-side margin — YOCO 0.5197, MLA 0.5187, raw final-layer KV reuse 0.5109, MemOnce ahead [C42]. Production no longer runs full-context caches: it runs MLA, CSA and HCA [C43]. So a new memory architecture's marginal value has to be reported against a compressed cache, or the multiplier describes a baseline that no longer exists [C44]. The same logic applies to the depth side: report a new stream against mHC, not against a plain residual [C29].

The architecture this points to is one activation bank per token, one indexer, two read patterns — later layers and later tokens — with a single capacity budget split between them. YOCO/CLSA supply the sharing, MemOnce supplies the compression and the MLP decode, LDM supplies the principled read/write rule. None of the four papers proposes that union, and neither does any paper I found; §7 is the closest thing to it, and it is assembled here rather than cited.

### 8. The budget table: what each mechanism spends, and the one column nobody has filled

The free check I set myself is settled: the DeepSeek-V4 report has **zero ablations** [C46]. It reports a system, not component attributions, so production publishes no CSA x mHC interaction because it publishes no interactions at all. The mHC paper's only ablation is over its own three hyper-connection mappings — absolute loss gaps 0.0, -0.022, -0.025, -0.027 — with no compressed-attention or KV-cache variant in the study [C49]. So the interaction remains unmeasured from both directions.

What the report *does* publish is the resource accounting, and it corrects my earlier framing [C50]:

| Mechanism | Buffer it touches | Grows with | Reported effect | Baseline it is measured against |
|---|---|---|---|---|
| mHC / DCA depth streams | **transient** activations + pipeline bandwidth | depth x stream count | quality at equal compute; costs activation memory, mitigated by recomputation, 6.7% wall-time overhead [C47] | a plain residual |
| Model Carving | compute + transient activations | depth | up to 34% fewer FLOPs/token, 1.6x faster decode [C8] | dense model given 1.7x compute |
| MLA / CSA / HCA | **persistent** KV bytes | context / compression factor | V4-Pro at 1M: 10% of V3.2's KV cache [C45] | DeepSeek-V3.2 |
| YOCO / CLA / CLSA | persistent KV bytes + indexer | context | cache once, index once [C39][C40] | full-context attention |
| MemOnce | persistent, activation-derived state | context / 1/8 sampling | 25 MB at 1M vs 32 GB full context [C7] | full-context Qwen3.5-4B |
| QueryLM | parameters, not memory | — | 1.4B matches FLOP-matched 3.3B on knowledge tasks [C9] | FLOP-matched 3.3B |

The correction matters: streams spend **transient** memory, caches save **persistent** memory [C50]. They are not double-paying for one physical resource, so the stack is resource-additive and there is no reason to choose between them — which is exactly why DeepSeek-V4 ships both. The overlap is *functional*: both carry information across depth, so a stream can make a sublayer's output redundant.

And that points at the unfilled column. DeepSeek-V4 already runs **heterogeneous depth by hand**: every decoder block is dispatched to one of three attention types by layer index [C52], and the cache layout is per-layer heterogeneous with its own state cache and indexer [C48]. Model Carving is the learned version of that decision — scalar gates that delete sublayers under a compute price [C8]. Nobody has gated a backbone that already carries an mHC/LDM stream [C51], and the reason that test is not a formality is the functional overlap: if the stream can carry what a pruned sublayer would have produced, the gates may stop firing, and the 34% becomes unreachable.

So the thesis that survives a full read of the primary sources is narrower and much more actionable than "the four papers connect": **production has already solved three columns of this table by hand — compressed cache, depth streams, heterogeneous layer types — and the missing fourth is learning the heterogeneity, which is the only column whose value depends on the other three.** That is the relation strong enough to change how the architecture is as of now: it says the next gain is not another memory mechanism, it is automated depth deletion on a stream-equipped, compressed-cache backbone, and that this specific combination has never been run.

## Contradictions and gaps

- **G1** (missing/closed): No independent replication or expert critique of MemOnce, Model Carving or QueryLM exists as of 26/11/2026; they are 6 days old and coverage is derivative. Closed as a confirmed absence after three contrarian searches.
- **G2** (missing/closed): DeepCrossAttention has no code release, so its 3x-faster claim cannot be re-run or independently checked. Closed as a confirmed absence.
- **G3** (contradicted/closed): The reel says all four labs published over the last week; DeepCrossAttention is a February 2025 paper presented at ICML 2025. Resolved in favour of the primary arXiv and Google sources.
- **Contradiction of record:** the reel's "nobody connected" premise is consistent with the papers (they do not cite each other) but its conclusion ("put together they hand you the roadmap") is not supported by anything in the four texts.
- **G4** (open): QueryLM does not cite RETRO, the canonical retrieval-at-pretraining paper, so its novelty claim is positioned against inference-time RAG rather than the five-year-old pretraining lineage [C26].
- **G8** (open): no ablation exists for CSA x mHC, or for gating on a stream-equipped backbone, so both the interaction and the missing column are unmeasured rather than refuted [C46][C49][C51].
- **G7** (open): the joint marginal of cache-side and depth-side memory has never been published, even though DeepSeek-V4 ships both — checking its ablation tables for a CSA x mHC interaction is the cheapest way to close this [C43][C44].
- **G6** (open): no published work combines depth-axis and sequence-axis associative memory into one bank — searches returned only Depth Memory itself, so the unification in §6 is my reading of two papers, not a citation [C36][C37].
- **G5** (open): whether gate-as-router is genuinely unpublished is unresolved — one search route found nothing, which is weak evidence [C30].
- **Not tested here:** whether the reported compute savings survive at frontier scale — all four papers top out between 1B and 4B parameters, so the decade-long claim is extrapolation.

## Sources

| # | Source | Type | Published / retrieved |
|---|--------|------|-----------------------|
| S1 | DeepCrossAttention: Supercharging Transformer Residual Connections — https://arxiv.org/abs/2502.06785 | primary | 2025-02-10 / 2026-11-26 |
| S2 | Supercharging transformer residual connections — https://research.google/blog/supercharging-transformer-residual-connections/ | primary | 2026-11-23 / 2026-11-26 |
| S3 | MemOnce: A Scalable Memory Architecture for Large Language Models — https://arxiv.org/abs/2611.27973 | primary | 2026-11-20 / 2026-11-26 |
| S4 | Search From the Start: Search-Native Pretraining for Language Models — https://arxiv.org/abs/2611.26809 | primary | 2026-11-25 / 2026-11-26 |
| S5 | Model Carving: Training Transformers That Optimize Their Own Topology — https://arxiv.org/abs/2611.27962 | primary | 2026-11-20 / 2026-11-26 |
| S6 | arXiv API metadata export for the four papers — https://export.arxiv.org/api/query?id_list=2502.06785,2611.27973,2611.26809,2611.27962 | primary | 2026-11-26 / 2026-11-26 |
| S7 | Instagram reel by @realrobertgutierrez (caption and keyword block) — https://www.instagram.com/reel/DgLmD-fK2kU/ | primary | 2026-11-25 / 2026-11-26 |
| S8 | QueryLM project page (plus MemOnce and Model Carving project pages, all HTTP 200 on 26/11/2026) — https://kaustubhp11.github.io/querylm/ | primary | — / 2026-11-26 |
| S9 | QueryLM released checkpoints and datasets on Hugging Face — https://huggingface.co/Kausp11/querylm-dclm-1.4b | primary | — / 2026-11-26 |
| S10 | MemOnce: Scalable LLM Memory With One KV Decode Per Query — https://explainx.ai/blog/memonce-scalable-llm-memory-architecture-2026 | secondary | 2026-11-24 / 2026-11-26 |
| S11 | MemOnce Cuts LLM Memory Cache 1313x at 1M Context Window — https://emergent.sh/news/memonce-cuts-llm-memory-cache-1313x-1m | secondary | 2026-11-23 / 2026-11-26 |
| S12 | DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging — https://arxiv.org/abs/2402.02622 | primary | 2024-02-04 / 2026-11-26 |
| S13 | Improving language models by retrieving from trillions of tokens (RETRO) — https://arxiv.org/abs/2112.04426 | primary | 2021-12-08 / 2026-11-26 |
| S14 | Mixture-of-Depths: Dynamically allocating compute in transformer-based language models — https://arxiv.org/abs/2404.02258 | primary | 2024-04-02 / 2026-11-26 |
| S15 | Depth Memory — https://arxiv.org/abs/2610.18809 | primary | 2026-10-13 / 2026-11-26 |
| S16 | DeepSeek-V4 model documentation (mHC residual replacement) — https://huggingface.co/docs/transformers/en/model_doc/deepseek_v4 | primary | 2026-05-02 / 2026-11-26 |
| S17 | Depth Memory full text (A.2 associative memories; LDM streams) — https://arxiv.org/html/2610.18809v1 | primary | 2026-10-13 / 2026-11-26 |
| S18 | You Only Cache Once: Decoder-Decoder Architectures for Language Models (YOCO) — https://arxiv.org/abs/2405.05254 | primary | 2024-05-08 / 2026-11-26 |
| S19 | You Only Index Once: Cross-Layer Sparse Attention with Shared Routing (CLSA) — https://arxiv.org/abs/2606.06467 | primary | 2026-06-04 / 2026-11-26 |
| S20 | DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence — https://huggingface.co/papers/2606.19348 | primary | 2026-06 / 2026-11-26 |
| S21 | mHC: Manifold-Constrained Hyper-Connections — https://arxiv.org/abs/2512.24880 | primary | 2025-12-31 / 2026-11-26 |
| S22 | Ablate and Rescue: A Causal Analysis of Residual Stream Hyper-Connections — https://arxiv.org/abs/2603.14833 | primary | 2026-03-16 / 2026-11-26 |

## Method

Staged run: brief → landscape (4 broad searches across depth-mixing, KV-cache, search-pretraining and topology) → plan (5 threads) → depth (all four arXiv HTML full texts downloaded and read, plus arXiv API metadata and three live project pages) → midpoint (coverage matrix) → edges (three contrarian searches; no critique found) → verify (`check` passed; C22 re-sourced to two independent secondaries) → report.

Queries: 32 · Pages: 35 · Minutes: 95 · Stage: redteam (extended five times). The run started at 12 searches / 15 pages, then added 8 and 5, then 4 and 4, then 5 and 5, then 2 and 4, then 1 and 2 to test whether the four-way synthesis already exists in prior art — it partly does (Depth Memory, mHC). Retrieval date 26/11/2026; all arXiv IDs and project pages resolved on that date.

### What would falsify this

If gate-as-router turns out to be published already [C30 is the weak link], the synthesis reduces to Depth Memory plus MemOnce plus QueryLM, and the four-paper framing dies completely. If gates fail to fire on a learned depth aggregator, the same collapse follows for a mechanistic reason rather than a bibliographic one.

If a later independent reproduction confirmed the 1313x/3x/34% numbers at 7B+ scale, the "incremental, unverified" verdict would weaken. If any of the four papers' later versions cited the others, the "no shared programme" conclusion would weaken. Neither exists as of 26/11/2026.
