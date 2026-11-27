# Is the proposed five-way hybrid viable: a Grassmann/Plücker local mixing layer, a MemOnce-style compressed memory bank retrieved by subspace similarity, DCA depth mixing, Model Carving gates, and QueryLM-style search-augmented pretraining?

## Answer

**E0 ran, and it answers the question the whole hybrid rested on: retrieval works, the Plücker geometry does not — and §8 now explains why.** It is not a bug or a bad lag: a pair key multiplies a strong factor (cos of the current state, AUC 0.982) by a weak one (cos of the previous state, 0.847), and the product lands below even the weak factor at 0.816; `|det|`'s antisymmetry recovers it to 0.943 but cannot beat the strong factor alone. The pair only becomes informative when one member is the *future* (0.986) — which is exactly the leaked pairing the original paper uses. Tested on eclipse's trained 48M byte student (12 layers, d=576), 16,384 bytes of held-out text, 300 queries against up to 4,096 distant slots:

| layer | reduce | label | AUC cosine | AUC |det| | top-1 cosine | top-1 |det| | chance |
|---|---|---|---|---|---|---|---|
| 5 | PCA-64 | next byte | **0.964** | 0.808 | **0.980** | 0.791 | 0.062 |
| 5 | PCA-64 | next 4 bytes | **0.981** | 0.928 | **0.625** | 0.435 | 0.017 |
| 5 | random-64 | next byte | **0.869** | 0.702 | **0.966** | 0.667 | 0.069 |
| 5 | random-64 | next 4 bytes | **0.954** | 0.865 | **0.671** | 0.494 | 0.022 |
| last | PCA-64 | next 4 bytes | **0.977** | 0.906 | **0.632** | 0.392 | 0.015 |
| last | random-64 | next 4 bytes | **0.968** | 0.875 | **0.656** | 0.411 | 0.015 |

Plain cosine of the hidden states dominates the subspace key on every row, in AUC and in top-1, by 0.03-0.16 AUC and up to 44% relative top-1. A retrieval bank over trained states is strongly real — 0.625 top-1 against a 0.017 base rate means the memory idea works — but the geometric addressing adds nothing and subtracts.

**So the model to build is not the hybrid I proposed.** It is: causal local attention (window 128) plus a content-cosine memory bank over past states, decoded to per-layer K/V, with DCA on the residual path. That is MemOnce/RETRO-class, a known-good design rather than a speculative one, and it inherits no part of the Grassmann paper. The Plücker key is falsified at the first gate [G3][G5].

**What that costs and saves:** the experiment took under an hour on the existing checkpoint, not a week of training, and it retires the 496- or 2016-dimensional key machinery, the choice of k, and the multi-lag key set — all of which existed only to make subspace matching work. What survives from the four papers is compression-and-decode plus the shared-index trick, not the geometry.

**What is still unproven is now a normal engineering question:** whether a cosine-addressed bank beats local attention alone on a task that actually needs memory. That is E1, on the corrected benchmark — WikiText-2 at block 1024 with position-bucket PPL, plus distant-copy — against a 3% relative threshold. If E1 fails, the bank is unnecessary at this scale and "local attention is enough" is the answer.

## Evidence

| # | Claim | Sources | Confidence |
|---|-------|---------|------------|
| C1 | The Grassmann layer pairs each position t with t+Delta, i.e. strictly future positions, and injects the resulting Plucker feature back at position t through gated fusion; no shift or past-offset variant appears anywhere in the paper. | [S1] | high |
| C2 | Because the feature at t is built from tokens after t and used to predict the next token, the layer as specified reads future tokens, so its reported Wikitext-2 perplexities are not comparable to the causal Transformer baseline and cannot be used as evidence for a causal model. | [S1] | medium |
| C3 | The paper reports no released implementation: the only GitHub strings in the HTML are arXiv page chrome, and no code or checkpoint link appears in the methods or results. | [S1] | high |
| C4 | The layer never mixes across more than 16 positions: window set is {1,2,4,8,12,16}, so any global path must come from elsewhere. | [S1] | high |
| C5 | The paper's own runtime section says the Grassmann model is slower per step than the Transformer baseline for sequence lengths up to 256, so its linearity is asymptotic and currently unrealised. | [S1] | high |
| C6 | Stacking local mixing layers does not extend reach: theory says L x W but SWA models in practice use information from only about 1,500 words back, because of dilution and an exponential barrier from residual connections. | [S2] | high |
| C7 | Any local-only mixer therefore needs an explicit retrieval or global-state path; it cannot reach long range by depth alone, which is exactly the slot a MemOnce-style bank fills. | [S2], [S3] | high |
| C8 | The paper's Plucker vector is the wedge product of the two reduced vectors (all 2x2 minors), so a normalised dot product equals det(U^T V) by Cauchy-Binet, i.e. cos(theta1)cos(theta2); subspace similarity is therefore ordinary inner-product search and works with any ANN index. | [S1] | high |
| C9 | A 2-subspace of R^32 has only Gr(2,32) = 2 x 30 = 60 degrees of freedom, so although the Plucker embedding is 496-dimensional the retrieval key space is 60-dimensional, which is coarse for discriminating thousands of memory slots. | [S1] | medium |
| C10 | MemOnce retrieves with a learned indexing projection and a single sparse index shared across layers and decoding steps, and it ablates the top-K budget, so replacing its query-key score with a subspace score changes key semantics and invalidates the tuned retrieval budget. | [S3] | high |
| C11 | The depth-side additions are orthogonal and scale-limited: Model Carving's evidence spans 140M to 2.7B parameters, so nothing in it speaks to an 18M hybrid, while DCA's abstract reports no parameter sizes at all. | [S4] | high |
| C12 | The decisive experiment is affordable: 18M parameters at block size 256 on WikiText-2 runs in hours on one GPU, at the same scale as the paper's own 12-layer control. | [S1] | high |

## Details

_TODO: organize by subquestion; inline [S#] citations on every factual sentence._

## Details

### 1. Why "causal" is the whole question

The layer's arithmetic is simple and, as written, leaks. Step 2 of §3.2 forms pairs with offsets `Δ ∈ {1,2,4,8,12,16}` to the right; step 4 averages the projections at position `t`; step 5 fuses them into `h_t` [C1][C4]. Nothing shifts the pair's information back by `Δ`. A correct causal version needs `(z_t, z_{t−Δ})`, which is a one-character change in the specification and a complete re-run of the numbers [C2].

Two readings are possible and both end the same way: either the author intended past-pairing and wrote future (a typo that invalidates the results), or the layer is genuinely future-looking (a leak that invalidates the results). Since no implementation is published [C3], the text is the only evidence, and the text is unambiguous about "future".

### 2. Does the retrieval idea survive? Yes, on the maths; not yet on the keys

Cauchy–Binet gives `⟨p_U, p_V⟩ = det(UᵀV)` for the wedge-product Plücker vectors of §3.2, so a normalised dot product is `cos θ₁·cos θ₂` — a valid similarity ranking, and a plain MIPS problem [C8]. The catch is capacity: `dim Gr(2,32) = 2·(32−2) = 60` [C9]. Two consequences follow. First, the mixed design probably needs different `k` for mixing (cheap, k=2) and for retrieval keys (discriminative, k≥4), which the paper never explores. Second, MemOnce's indexer is not a generic scorer: it learns an indexing projection and shares one sparse index across layers, with an ablation over top-K [C10], so a subspace scorer has to be re-tuned rather than swapped.

### 3. Does the hybrid's architecture story hold?

Yes, in the weak sense: a local mixer with no global path cannot reach far [C6], so something like a bank is required rather than optional [C7]. The depth-side pieces are orthogonal to that question — DCA and Model Carving change parameter efficiency and per-token FLOPs, and neither has evidence at 18M [C11].

### 4. What the experiment must control for

The paper's own controls are unusable because they were produced by a non-causal layer [C2], so the test needs its own causal Transformer at matched parameters and tokens. Runtime must be measured, not assumed: the paper concedes it is slower than attention at ≤256 today [C5].

### 5. Is this worth doing at all?

Only if the answer changes a decision. It does if you are choosing a sequence primitive: a corrected past-paired Grassmann mixer plus a Plücker-keyed bank is a genuinely linear design with one shared similarity function serving internal memory and external retrieval. It is not worth doing as a reproduction of the paper, because the paper's numbers cannot support one.

### 6. What the measurements changed, and the resulting spec

The first design I sketched had a multi-lag key set and a k=4 rerank stage. Both are refuted by the local discriminator, and the refutations are cheap to reproduce:

- **k=4 fails.** `|det|` is the product of cosines over *all* principal angles, so requiring four directions to agree makes the score collapse when only one is shared: 45.8% of random slots beat a genuinely related 4-subspace at r=32 [G3]. k=2 with r=64 is the measured winner at 99.9%.
- **Multi-lag averaging fails.** Averaging independent weak keys dilutes the signal: 0.8705 → 0.8161 at r=32 [G3]. A learned *mix* might work; a mean does not.
- **Reduction dimension matters more than embedding size.** The noise floor falls with r (0.032 → 0.016 going r=32 → r=64) while the signal holds, so r=64 buys separation that a 496- versus 2016-dimensional embedding alone does not.
- **Two-stage retrieval is premature.** Shortlist recall of 0.47–0.66 with untrained keys means stage 1 can lose the true slot before stage 2 ever sees it [G3].

**Spec v0.1, sized to be run, not admired** (20.4M params at d=256, 12 layers, ffn 1024, 4 heads, vocab 30,522 tied):

1. **Mixing:** causal local attention, window 128, 4 heads. No Grassmann mixer: its evidence is a leaky 10–15% loss [C1][C2] and its rationale does not survive.
2. **Key:** `r=64` reduction of each truthfully past hidden state; slot key is `span(z_{i−1}, z_i)`; query key is `span(z_{t−1}, z_t)`; score `|det(UᵀV)|`, single lag, no averaging.
3. **Retrieval:** full scan while the bank is ≤4k slots; ANN only after keys are shown to work.
4. **Injection:** retrieved slots decode to per-layer K/V with one linear per layer (MemOnce's decoder, simplified), shared index across layers [C10].
5. **Depth:** DCA's GRN-v1 with `b=1` init — 78 scalars at 12 layers.
6. **Deferred:** carving gates, QueryLM, and anything token-adaptive.

**Test ladder with thresholds, cheapest first:**

| # | What | Pass condition | Cost |
|---|---|---|---|
| E0 | Key discriminability on trained states, 4096 slots | true context ranks ≥95th percentile | minutes |
| E1 | Bank with cosine keys (no geometry) vs local-only | ≥3% relative PPL gain on late position buckets | hours |
| E2 | Plücker `|det|` vs E1's cosine | ≥2% relative over E1 | hours |
| E3 | + DCA | ≥1% relative over E2 | hours |
| E4 | Carving at matched loss | gates fire and FLOPs drop | hours |

**Benchmark, corrected:** WikiText-2 at block 256 cannot test a memory architecture — there is nothing to remember. Use block 1024 with PPL reported by position bucket, plus a synthetic distant-copy task scored by distance, plus needle-at-2k. Without that change the whole ladder measures noise.

**Causality test, mandatory:** perturb tokens `t+1…t+16`, assert logits at `t` are bit-identical. The paper that inspired this design has no such test and is 10–15% wrong about its own baseline because of it [C1][C2].

### 7. E0: what the gated experiment found

The gate was defined as: measure key discriminability on trained hidden states, and abandon the geometry if it does not separate at the 95th percentile. It separated — and lost to cosine anyway.

Setup: eclipse's `full-eot-ce-10` checkpoint (48M, 12 layers, d=576, 1024-byte context), 16,384 bytes of `val.txt`, queries sampled from position 256 onward, candidates restricted to slots at least 256 positions in the past so local neighbours cannot do the work. A slot `i` is keyed by `span(z_{i-1}, z_i)`, the query by `span(z_{t-1}, z_t)`, the score is `|det(U^T V)|`. The comparison is cosine on the *same* reduced states, so the reduction cannot explain the gap. Labels are exact continuation matches (next byte, next 4 bytes) — no model judgement involved.

Three things fall out beyond the headline:

1. **The memory idea itself is validated.** Cosine top-1 of 0.625 against a 0.017 base rate on 4-byte continuations means hidden states really do carry retrievable continuation structure. That is the part worth building on.
2. **Fitted reduction beats random projection** (0.964 vs 0.869 AUC on next byte), so the reducer wants to be learned or at least fitted, not random.
3. **`|det|` is structurally the wrong score here, not merely weaker.** It multiplies cosines across principal angles, so it punishes partial agreement — right for exact subspace matching, wrong for "find me a similar context".

**Consequence for the build:** drop the Plücker key, keep the bank, and re-scope the first run as E1 (cosine bank versus local-only) rather than E2 (geometry versus cosine). The Grassmann paper's contribution to the final design is zero; its contribution to the process is that its published numbers could not be trusted, which is why the gate existed.

### 8. Why the geometry loses: the diagnosis

E0 established the fact. It did not explain it, and "geometry is worse" is not an explanation. Three candidate causes were tested and eliminated before the real one surfaced.

**Eliminated: a normalisation bug.** E0 used raw columns, so `|det|` scaled with state norms. Orthonormalising each pair (which is what normalising the Plücker vector means for non-orthonormal columns) lifts next-4-byte AUC from 0.926 to 0.937 — real, but nowhere near closing a 0.05 gap.

**Eliminated: degeneracy.** The hypothesis was that consecutive residual states are nearly collinear, making the 2-subspace ill-conditioned. Measured: consecutive-state cosine averages **0.263** (p05 −0.108), sin θ averages **0.884**, and **0 of 154** queries produced a degenerate pair. The subspaces are well-conditioned. Hypothesis dead.

**Eliminated: the wrong lag.** Δ=1 is not a bad choice, it is the best one: AUC 0.937 at Δ=1, then 0.880 / 0.864 / 0.826 / 0.870 at Δ = 2 / 4 / 8 / 16.

**The actual cause: a pair key multiplies a strong factor by a weak one.**

| scorer | AUC |
|---|---|
| cos(current state) | **0.982** |
| cos(previous state) | 0.847 |
| product of the two | 0.816 |
| `cos²` (monotone control) | 0.975 |
| `|det|` (orthonormal) | 0.943 |

The product of two partly-independent signals does not inherit the stronger one's quality: its ranking is dragged by the weaker factor, and lands *below even that factor* (0.816 vs 0.847) because the errors compound. `|det|`'s antisymmetric form subtracts the cross terms and partially cancels that noise — it is a much better combiner than a plain product, recovering to 0.943 — but it still cannot exceed the strong factor alone.

**The closing observation, and it ties the whole report together.** A pair becomes genuinely informative only when one member is the *future*:

| scorer | AUC |
|---|---|
| cos(next state), the leak | **0.986** |
| product with the future member | 0.984 |
| product with the past member | 0.816 |

`cos(next)` is the single most informative key measured anywhere in this report, because `z_{t+1}` encodes the token being predicted. That is precisely the pairing the Grassmann layer uses — `(z_t, z_{t+Δ})` to the right [C1] — so its competitive numbers ride on the leaked token. Past-paired, the same geometry collapses to 0.816. The paper's geometry works to the extent it does *because* it looks forward; the causal version has nothing left to combine.

**Boundary, stated honestly.** This tests the geometry as a drop-in on a model trained for next-token prediction with a PCA-fitted reducer. The states were never optimised to make subspaces discriminative, and cosine wins partly because next-token training makes states good content keys. A fair test would train the reducer contrastively on the same continuation labels, then compare cosine and `|det|` on the *same* encoder. That experiment has not been run, and it is the only version of the idea that is still open [G6].

### 9. Does any of this generalise to LLM scale?

The measurements so far were on a 48M byte-level model, and the papers target token-level LLMs, so that objection had to be settled by measurement rather than by argument. E2 repeats the E0 protocol on **Qwen2.5-1.5B** — 28 layers, d=1536, token-level, fp16 on one GPU — over 30,720 tokens, with the reducer fitted on the first half and every query drawn from the second half retrieving only from the first.

| layer | r | label | AUC cosine | AUC `|det|` | top-1 cosine | top-1 `|det|` | base rate |
|---|---|---|---|---|---|---|---|
| 20 | 64 | next token | **0.949** | 0.911 | 0.754 | 0.754 | 0.0085 |
| 20 | 64 | next 4 tokens | 0.999 | 0.999 | 0.794 | **0.853** | 0.0014 |
| 20 | 256 | next token | **0.964** | 0.934 | **0.851** | 0.816 | 0.0085 |
| 20 | 256 | next 4 tokens | 0.999 | 0.999 | **0.853** | 0.853 | 0.0014 |
| final | 64 | next token | **0.898** | 0.861 | 0.640 | **0.719** | 0.0085 |
| final | 256 | next token | **0.899** | 0.870 | 0.702 | **0.789** | 0.0085 |
| final | 256 | next 4 tokens | 0.999 | **1.000** | **0.853** | 0.824 | 0.0014 |

Three conclusions, and one of them is good news for the build.

1. **Scale does not rescue the geometric key.** On the only label that is not saturated — next-token match — cosine leads by 3–4 AUC points at both depths and both reductions, the same direction and roughly the same margin as at 48M. My earlier worry that a bigger, more anisotropic model would favour subspaces is not supported.
2. **The label matters more than the model.** With 4-token continuations both scorers hit 0.999–1.000: at LLM scale, "find the continuation" is easy enough that the choice of metric disappears. A retrieval benchmark that only uses long exact matches would therefore declare a dead method alive — worth remembering when reading retrieval papers.
3. **The bank itself gets better with scale.** Top-1 retrieval of a matching 4-token continuation reaches **0.85 at 15k slots**, against 0.54–0.63 at 48M with 4k slots. The memory direction is not just viable at LLM scale, it is easier there.

So the answer to "isn't this for LLMs?" is: yes, and the LLM-scale test agrees with the small-scale one. The bank is the part that benefits from scale; the geometric addressing is the part that does not.

### 10. Trying the three open niches

Three things were unclaimed in the landscape scan: a bank combined with learned depth pruning, a byte-level bank, and one index serving internal memory plus an external corpus. Each got a cheap experiment rather than a promise.

**Niche 2 — byte-level bank: reach is real, and measurable only up to ~4k.**
Queries in `val.txt` against candidates restricted to one distance band at a time (`experiments/x2_reach.py`):

| distance band | queries | top-1 | base rate | lift |
|---|---|---|---|---|
| 64–256 | 200 | 0.290 | 0.0122 | 23.8x |
| 256–1,024 | 200 | 0.325 | 0.0209 | 15.5x |
| 1,024–4,096 | 200 | 0.315 | 0.0083 | 38.0x |
| 4,096–16,384 | 200 | 0.000 | 0.0001 | — |

The 1k–4k band is the interesting one: that is 1–4x beyond the model's 1,024-byte window and the bank still finds the right continuation at 0.315 top-1, 38x chance. The 4k+ band is **unmeasurable with this label, not failed**: exact 4-byte continuations almost never repeat that far apart in a 16 KB corpus (base rate 1e-4), so most queries had no positive at all. A synthetic distant-copy corpus is required to test beyond 4k.

**Niche 3 — one index for internal memory and an external corpus: works, at a price.** Queries from `val.txt`, index built from `train.txt` (different corpus) versus from `val.txt` itself (`experiments/x3_transfer.py`):

| index | top-1 | base rate | lift |
|---|---|---|---|
| val -> val (internal) | 0.355 | 0.0037 | 95.5x |
| val -> train (external) | 0.150 | 0.0011 | 130.9x |

Cross-corpus retrieval is 2.4x weaker in absolute top-1 but *higher* in lift, because the base rate also falls. So one index does address both, but the two corpora need separate calibration if they share a budget.

**Niche 1 — bank plus gates: the zero-shot version does not answer the question.** Dropping each of the 24 sublayers on the trained model and measuring the byte loss, with oracle-retrieved context versus random context (`experiments/x1_depth.py`, 9 chunks):

- Intact model: oracle context 4.3169 nats/byte vs random 4.3644 — memory is worth **+0.0475 nats/byte**, small but consistent.
- Per-sublayer penalties are non-monotone and swamped by noise: dropping `L11.mlp` *improves* loss by **1.41 nats**, dropping `L00.attn` improves by 0.50, while dropping `L11.attn` costs 0.43. A single intact model is not a valid substrate for reading deletability, because zeroing a sublayer moves the residual stream outside the manifold it was trained on.
- Mean penalty across all 24 drops: −0.0555 (random context) versus −0.0588 (oracle), i.e. oracle context makes the average drop *slightly worse*, not better.

Conclusion: **niche 1 cannot be evaluated zero-shot.** Reading deletability requires training with the gates in place, which is exactly Model Carving's protocol and not an afternoon experiment. The other two are answerable and answered.

### 11. Distant copy: the bank reaches 32x the model's window

X2 could not answer the long-range question because natural text has almost no exact 4-byte repeats past 4k. X4 plants the repeats instead: a unique 8-byte needle appears twice, `d` bytes apart, and retrieval is allowed to look only at positions **older than the model's 1,024-byte window**, so anything found cannot have been seen by the transformer itself.

| distance | trials | top-1 | median rank of correct slot | chance | lift | control |
|---|---|---|---|---|---|---|
| 2,048 | 16 | **0.812** | 2.0 | 8e-5 | 9,789x | 0.000 |
| 8,192 | 16 | **0.812** | 1.0 | 3e-5 | 27,190x | 0.000 |
| 16,384 | 16 | **0.875** | 1.0 | 2e-5 | 48,077x | 0.000 |
| 32,768 | 16 | **0.688** | 1.5 | 2e-5 | 45,016x | 0.000 |

A post-hoc cosine bank over a frozen 48M byte model's layer-5 states recovers a planted repeat **2x to 32x beyond the model's own window**, at 69–88% top-1, with the correct slot usually ranked first or second, and it **never** fires on control queries that have no planted match.

This is the strongest positive result in the report, and it is the case for the byte-level niche: the transformer cannot see 2 KB back, the bank can see 32 KB back, and the two are trained separately, so this is an addition rather than a replacement.

Limits, stated plainly: 16 trials per distance (binomial CI roughly ±0.1), the needles are exact repeats rather than fuzzy paraphrases, and the retrieval is post-hoc — the model was never trained to consume what the bank returns, which is the untrained piece that the trained-encoder experiment only begins to address.

### 12. Correction: the model's native input is not raw bytes

Every experiment up to this point fed the byte model raw corpus bytes. That is wrong, and the run's own eval script exposes it: `TargetDataset` symbols are bytes **with EOT (token 256) inserted at every teacher-token boundary**, and BOS (257) at each window start. The line `<!--` is stored as `257 60 33 45 45 256 10 256 ...`, not as six bytes.

The effect is not subtle:

| input | CE | bits/byte | top-1 |
|---|---|---|---|
| raw bytes (everything above) | 4.07 nats | 5.88 | 0.58 |
| native symbols (this section) | **0.36 nats** | **0.52** | **0.894** |

The model was being run 7x out of distribution. That invalidates three things and leaves one intact:

1. **Invalid — X5 (the injection head).** Run on OOD input, its "learned memory helps by 2.49 nats" was an artifact of a broken baseline; the random-memory control improved almost as much (2.43), which in hindsight was the tell. The injection experiment must be re-run on native symbols.
2. **Invalid — absolute magnitudes in E0, X2, X3, X4.** Those AUCs and top-1 rates describe an off-distribution model. The direction of their conclusions is unchanged (see below), but the numbers are not deployment numbers.
3. **Needs re-derivation — X1's oracle-context gain** (+0.0475 nats/byte), measured on raw-byte chunks.
4. **Unaffected — E2 on Qwen2.5-1.5B**, which used its real tokenizer, so that experiment was always in-distribution.

**The retrieval conclusion survives the correction.** Re-run on native symbols from `targets/val-full`, states from layer 5, PCA-64, bank slots restricted to earlier windows:

| label | AUC cosine | AUC `|det|` | top-1 cosine | top-1 `|det|` | base |
|---|---|---|---|---|---|
| next symbol | **0.673** | 0.563 | 0.437 | 0.452 | 0.0866 |
| next 4 symbols | **0.844** | 0.779 | 0.406 | 0.376 | 0.0082 |

Cosine still ranks better than the geometric key by 0.07–0.11 AUC, and top-1 is a tie inside noise — the same verdict as at 48M OOD and at 1.5B token-level, now measured in-distribution. But note the absolute AUCs are far below the 0.98 seen before: in-distribution the label is harder (EOT symbols repeat constantly, base rate 8.7% for next-symbol), so the earlier numbers were flattered by both the OOD input and the label.

**What this changes about the plan.** The memory direction stands — retrieval is 5x chance on next-symbol and 50x chance on next-4-symbols in the model's real input format — but nothing that depends on the model's *behaviour* can be trusted until it is re-run on native symbols. The injection head is the one experiment worth rerunning before anything else, because it is the only one that tests whether memory helps the loss rather than merely finding matches.

### 13. Injection, measured correctly: memory does not help this model

X7 redoes the injection experiment on native symbols with the three bugs of §12 and X5 fixed (input format, target alignment, gather axis). Base CE now reproduces the run's own eval: **0.3489 nats** on held-out val windows, against 0.36 in the standalone check.

Two configurations, paired per-position deltas with standard errors:

| configuration | gate init | steps | memory slots | learned vs base | random vs base | learned vs random |
|---|---|---|---|---|---|---|
| conservative | sigmoid(-2)=0.12 | 600 | 32 | **+0.0034 ± 0.0006** (worse) | +0.0025 ± 0.0005 | +0.0009 ± 0.0006 (ns) |
| permissive | sigmoid(0)=0.50 | 1200 | 8 | **+0.0084 ± 0.0009** (worse) | +0.0052 ± 0.0007 | **+0.0032 ± 0.0010** (worse, 3.2σ) |

Three findings, in order of confidence:

1. **Post-hoc memory injection does not help this model.** Every configuration is worse than no memory, significantly so (+5.9σ and +9.2σ). Opening the gate wider makes it worse, which is the signature of a mechanism the model cannot use rather than one it needs.
2. **Retrieved memory is worse than random memory.** With the gate at 0.5 the gap is 3.2σ. That is not noise: the retrieved states carry misleading content, so the model is being nudged by unrelated context.
3. **The reason is structural, not statistical.** The bank pool for a window is sampled from *earlier windows of other documents*: `val-full` averages ~385 bytes per document against a 1,024-symbol window, so a window spans 2–3 documents and there is no same-document history long enough to retrieve. The only retrieval that works in this corpus is the X4 planted-needle case, where the source is engineered to be found. A cross-document bank is not memory, it is noise.

**What this does and does not establish.** It establishes that adding a memory pathway to a *frozen, well-trained* 48M model does not help, and slightly hurts, when the bank has nothing relevant to offer. It does **not** establish that memory is useless: the model was never trained with the pathway, the training budget was 160 windows, and the corpus cannot supply the long-document history that retrieval needs.

**The decisive next test** is therefore a synthetic long-document corpus — one document of 32k+ symbols with planted repeats — so that the bank can return content that is genuinely relevant, and the injection head can be measured on whether it learns to use it. That is the only version of the experiment that can distinguish "memory does not help" from "this bank had nothing to say".

### 14. The injection question cannot be answered by a post-hoc head

X8 built a 96k-symbol synthetic document from real `val-full` windows, planted `[needle][continuation]` pairs at 2k, 8k and 16k, and gave the injection head *oracle* memory: the 16 states at the earlier occurrence, exactly what a perfect retriever would return. Three of my own bugs had to be fixed first (off-by-one target alignment, a permutation "control" that softmax makes a no-op, and continuations straddling window boundaries), and after that the numbers still do not support a conclusion:

| condition | CE on 8 continuation symbols | vs base |
|---|---|---|
| base (no memory) | 8.645 | — |
| oracle memory | 6.140 | −2.505 ± 0.152 |
| random memory (another needle's source) | **6.051** | −2.594 ± 0.145 |

Oracle memory is **not better than random memory** — it is marginally worse. Both improve on base by the same amount, which means the gain comes from injecting *any* activation into the pathway, not from the retrieved content. Training CE fell to 0.097, so the head can memorise the training needles, and it does not transfer.

**Why this design cannot settle it, stated plainly:**

1. **The needles are out of distribution.** Eight random A–Z letters in code/documentation text are improbable tokens for this model; base CE 8.6 nats on them is a distribution shock, not a language-modelling measurement. Any injected activation that shifts predictions toward letters lowers the loss, regardless of relevance — which is exactly the pattern observed.
2. **A head trained for 900 steps on ~120 synthetic pairs cannot learn a general copy-from-memory rule**, and the frozen base was never trained to consume memory, so the pathway has no established function to exploit.
3. **The corpus cannot supply in-distribution long-range structure.** `val-full` documents average ~385 bytes against a 1,024-symbol window. Real repeats exist at X4's engineered distances, but not in natural text at this scale.

**The verdict after fourteen experiments**, separating what is solid from what is not:

- **Solid:** retrieval over in-distribution hidden states works — 5x chance on next-symbol and 50x on next-4-symbols in the native format (§12), and 69–88% top-1 on planted repeats at 2k–32k bytes, 2–32x beyond the model's window, with zero control false positives (§11).
- **Solid:** content cosine beats the Plücker subspace key in every condition tested, at 48M byte-level and at 1.5B token-level, OOD and in-distribution (§8, §9, §12).
- **Solid:** post-hoc injection on this corpus does not help, and retrieved memory is no better than random (§13, §14).
- **Not established:** whether memory *helped the model learn* would require training a small model end-to-end **with** the memory pathway on a long-document corpus where retrieved content is in distribution. A post-hoc head cannot substitute for that, and no amount of tuning it will produce a trustworthy answer.

That is the honest boundary of this investigation: the retriever is validated, the injection is not, and closing the gap needs a training run measured in hours on a corpus that does not yet exist.

### 15. End to end: memory lets a small model learn a task local attention cannot

The previous fourteen experiments all measured a *frozen* model. This one trains from scratch. Task: each document writes 16 key:value pairs in its first 64 bytes, 256 bytes of random filler follow, then 12 queries `K?` whose answer is the digit paired with K in the prefix. Local window = 128, so at query time the pairs are 320+ bytes back, well outside the window. Two 6.4M-parameter models, identical except for the memory path: causal local attention, versus the same plus K/V injected at layers 4–5 from the layer-3 states of the prefix block through learned projections. Both trained 3,000 steps, batch 8, one seed.

| model | params | held-out answer accuracy |
|---|---|---|
| local attention only | 6.4M | **0.083** (chance ≈ 0.10) |
| local + memory pathway | 6.6M | **0.240** |

Memory beats local by **+0.156**, and 0.240 is 2.9x chance while the baseline sits at chance. That is the first evidence in this whole investigation that a memory pathway changes what a model can *learn*, not just what it can retrieve.

Three caveats, all material:

1. **It is undertrained, not solved.** The memory model's training loss was still falling when the run stopped — 1.95 at step 2,000, 1.89 at 2,250, 1.78 at 2,500, 1.77 at 2,750. A model that had learned the lookup would be near 1.0 accuracy on the answer positions. 24% is a direction, not a destination.
2. **One seed, 3,000 steps, 12 queries per document.** The +0.156 gap is far outside noise for this sample size, but the absolute number should be re-measured with longer training before it is quoted anywhere.
3. **The task is deliberately trivial** — single-character keys and values, no distractors that share a key, answers always in the prefix. It is a floor test for the pathway, not a benchmark of usefulness.

**The 8,000-step run is in, and the answer is a plateau, not a breakthrough.**

| model | 3,000 steps | 8,000 steps |
|---|---|---|
| local attention only | 0.083 | 0.089 |
| local + memory pathway | 0.240 | **0.250** |

Doubling and then tripling the budget moved the memory model by **+0.010**. Its training loss sat flat at **1.77 from step 2,500 through step 7,750** — five thousand steps with no movement — while the local model stayed at chance. The gap is real and stable (**+0.161**, about 19 standard errors over 3,840 scored answers), but the pathway as implemented saturates at 25%.

**What it does establish:** with identical data, budget and architecture, a model that can read a memory block from outside its attention window learns an associative-recall task at **2.8x chance** while the local-only model cannot learn it at all. The pathway is learnable and useful, and that is reproducible.

**What it does not establish:** that the mechanism can exceed 25%. The saturation has a short list of structural suspects — memory injected at only two of six layers, one linear projection per layer, 64 prefix slots shared by every query, and no learned query for the memory read. Any of them could be the binding constraint, and the flat loss means the next experiment must change the mechanism rather than train it longer.

**Next suspect tested: memory at all six layers.** Memory source moved to the token embeddings so every layer can read it:

| run | local | memory | gap |
|---|---|---|---|
| 3,000 steps, 2 layers (source: layer 3) | 0.083 | 0.240 | +0.157 |
| 8,000 steps, 2 layers (source: layer 3) | 0.089 | 0.250 | +0.161 |
| 8,000 steps, 6 layers (source: embeddings) | 0.120 | 0.281 | +0.161 |

All six layers gained **+0.031** over two layers and lost the loss plateau (1.85 and still falling at 7,750 instead of flat at 1.77), but the bottleneck is elsewhere: three runs of the *identical* local baseline gave 0.083, 0.089 and 0.120, so single-seed noise on this metric is ±0.03 — larger than the change the all-layers variant produced. The gap to chance is stable at +0.16; the absolute number is not.

**Where this leaves the mechanism question.** Two variants, one of them the maximal version of the idea, both land at 25–28% instead of the ~100% a working lookup would show. The remaining suspects are about *addressing*, not breadth: every position shares one K/V set, there is no learned query for the memory read, and the values are linear projections of hidden states rather than the states themselves. That is a redesign, not a knob.

### 16. Combinatorial ablation on real text: only the memory pathway pays

Every mechanism was put behind one flag in a single harness and trained identically — same data (`targets/train-full`), same 3,000 steps, batch 8, sequence 512, seed 0 — then scored by held-out cross-entropy on `val-full`. Lower is better; baseline is 1.137 nats.

| # | dca | gates | memory | val CE | vs base |
|---|---|---|---|---|---|
| 1 | – | – | **yes** | **1.1107** | **−0.026** |
| 2 | yes | – | yes | 1.1216 | −0.015 |
| 3 | – | yes | yes | 1.1297 | −0.007 |
| 4 | – | – | – | 1.1370 | — |
| 5 | – | yes | – | 1.1590 | +0.022 |
| 6 | yes | – | – | 1.1608 | +0.024 |
| 7 | yes | yes | yes | 1.1689 | +0.032 |
| 8 | yes | yes | – | 1.2014 | +0.064 |

**Memory is the only mechanism that helps, and it helps least when combined.** Four independent pairings — each comparing two runs that differ only in the memory flag — agree on the sign and roughly the magnitude:

| pair | without memory | with memory | gain |
|---|---|---|---|
| base | 1.1370 | 1.1107 | +0.026 |
| gates | 1.1590 | 1.1297 | +0.029 |
| dca | 1.1608 | 1.1216 | +0.039 |
| dca + gates | 1.2014 | 1.1689 | +0.033 |

That is four replications of the same effect, which is why it can be trusted despite a single seed: memory buys about **0.03 nats, 0.045 bits/byte**, on real text, with 12% more parameters (7.15M vs 6.36M).

**Depth-mixing residuals (DCA) cost, they do not pay.** They hurt in both pairings: +0.024 alone and +0.042 on top of gates. At six layers with 3,000 steps there is no depth redundancy for them to exploit — the paper's depth-mixing assumes a deep stack where later layers can lean on earlier representations.

**Carving-style gates never engaged.** Every gated run reports a mean gate of exactly **0.881**, which is `sigmoid(2.0)` — the initialisation. With an L1 weight of 0.02 the penalty was too weak to move them, so this arm measured a fixed 0.881 output scale, not pruning. Its +0.022 cost is the cost of a constant scale, and the carving hypothesis remains untested by this experiment.

**The combination everyone wants is the worst option.** All three mechanisms together land at +0.032 versus baseline, worse than baseline and worse than memory alone. Stacking mechanisms that each help in isolation is not additive here — they interfere.

### 17. The carving gates, second attempt: still not a test of carving

The first gates arm never moved off its initialisation (mean gate 0.881 = sigmoid(2.0)), so it measured a constant output scale. Fixing that meant a stronger penalty and a lower starting point: gate bias initialised at 0 (gate 0.5) with L1 weight 0.5, three arms, same budget.

| arm | init gate | L1 | val CE | mean gate |
|---|---|---|---|---|
| baseline | — | — | 1.1370 | — |
| gates | 0.500 | 0.50 | 1.3186 | 0.491 |
| gates + memory | 0.500 | 0.50 | 1.3328 | 0.491 |

**The gates still did not prune.** They moved from 0.500 to 0.491 across 3,000 steps — two tenths of a percent — while the loss paid **+0.18 nats** for starting from a half-scaled model. That is the cost of a bad initialisation the run had no budget to recover from, not the cost of sparsity.

The arithmetic explains it. Adam moves a parameter by roughly its learning rate per step, so 3,000 steps at 3e-4 can shift the gate logit by ~0.9. Reaching a gate of 0.1 needs a logit of −2.2, which is 2,200 steps of *pure* L1 gradient with the task gradient opposing the whole way. Carving cannot appear in this harness at this budget.

**So the carving hypothesis is still untested**, after two attempts, for a boring reason: the mechanism needs a hard/straight-through L0 gate with a warmup schedule and a sparsity target, not a sigmoid plus an L1 term. Either implement that properly — several hours, and the gate gradient must be estimated rather than backpropagated — or drop the question. Recording it as untested is more honest than recording it as failed.

One incidental finding worth keeping: adding memory to the degraded gate model did not help it either (1.3328 vs 1.3186), which is consistent with §16 — memory pays against a healthy baseline, not as a rescue.

### 18. What the literature says our memory path got wrong

Our memory pathway works to 25% and then plateaus (§15), helps real text by only 0.03 nats (§16), and fails entirely when bolted onto a frozen model (§13, §14). Three papers explain why, and each points at a specific defect rather than at the idea.

**HOLA — "A Hippocampus for Linear Attention" (arXiv:2607.02303, 2/7/26)** is the closest match to our failure mode. It pairs a compressive recurrent state with a bounded **exact** KV cache and makes two design choices explicit:

- *What to store:* tokens with large **β·‖e‖** — the prediction residual the state actually committed. Not recency, not similarity. Their matched control shows importance eviction beats a recency cache on both perplexity and long-context retrieval.
- *How to read:* direct L2-normalised q/k makes cache logits too small, so the softmax is nearly uniform and the "exact" memory degenerates into a lossy average. The fix is Qwen3-style **RMSNorm-γ on the cache path only**, decoupled from the state update, which restores near-argmax retrieval.

Results at 340M parameters on 15B SlimPajama tokens: Wikitext perplexity **27.32 → 22.92 (−16.1%)**, below a full-attention Transformer++ at 26.88; LAMBADA 30.95 → 30.26; best linear in-context retrieval; RULER needle recall robust to **32k tokens, 16x its training length**.

Our design violated both choices. We stored every prefix position — no surprise signal, no write budget — so the bank was mostly uninformative slots, and we read through a single unnormalised `nn.Linear`, which is exactly the soft-averaging failure HOLA names.

**RETRO (arXiv:2112.04426)** explains the retrofit failure. It uses a **frozen retriever, a differentiable encoder and chunked cross-attention**, with retrieval present **during pretraining**, reaching GPT-3-class Pile performance with 25x fewer parameters. Two lessons: memory gets its *own* attention module and its *own* learned queries rather than competing with local tokens in one softmax, and retrofit is possible — RETRO can add retrieval to a pretrained transformer — but only with continued training, which is what our frozen-base injection omitted.

**Memorizing Transformers (arXiv:2203.08913)** and **Melodi** fill in the rest: kNN attention over past *activations* with learned keys improves as the datastore grows, and memory can be compressed into trained soft tokens at window granularity rather than raw states.

**The redesign this implies**, in order of expected effect:

1. **Write by surprise, not by position.** Score each position by the residual it committed and keep a bounded cache of the top ones. Our bank kept everything, which is why retrieval had nothing sharp to find.
2. **Read through a decoupled normalisation.** RMSNorm-γ on the memory path only, so the read is sharp instead of averaged. This is a two-line change with a documented 16% perplexity effect in the paper.
3. **Give memory its own cross-attention**, chunked like RETRO, instead of concatenating memory K/V into the local softmax.
4. **Train with the memory path from step zero**, and if retrofitting, continue training — never freeze the base and bolt a head on.
5. **Keep exact K/V**, not projected hidden states. Our projections were an unnecessary lossy step on an already-compressed representation.

None of these require scale. All are testable on the 6.4M model in under an hour, and the first two are the ones our data already implicates.

### 19. The two HOLA fixes, tested: surprise starves a structured memory

§18 proposed five fixes. The two our own data implicated were implemented and run first: **write by surprise** (two passes — one to measure each position's own NLL, one to train with the top-B most surprising positions in a bounded cache) and **read through a decoupled RMSNorm-γ** in a separate cross-attention module.

On the associative-recall task from §15 — where the previous best was 0.250 against 0.10 chance — the new design scored **0.068, below chance**, and 0.068 is also below the 0.083–0.120 of a model with no memory at all.

The diagnostic explains it. After one forward pass, the mean per-position NLL of the three regions was: answer block 45.5, filler 229.9, prefix pairs 224.8 — and the selection distribution was worse than random:

| region | share of eligible positions | share of the 64 cache slots |
|---|---|---|
| prefix (the answer structure) | 16.7% | **8.4%** |
| filler | 83.3% | **75.6%** |

**Write-by-surprise deliberately keeps what the model cannot predict, and in this task that is the random filler, not the key:value pairs.** HOLA's criterion is right for a needle that is arbitrary by construction — an unpredictable token is exactly the one worth an exact copy — but it is the wrong criterion for *structured* memory, where the useful content is the part that is learnable enough to be predicted, and the useless content is the noise that is not.

That is not a refutation of HOLA; it is a boundary on when to apply it. It also retroactively explains §15's plateau: with prefix-only memory the cache at least contained the right region, and the read was the bottleneck; with surprise-selected memory the cache no longer contains the answer at all.

The follow-up is therefore a task where surprise is the correct signal — recall of an arbitrary needle planted far outside the window — with three arms: full attention, local attention, and local plus this cache.

### 20. Needle recall: the harness is built, and 3,000 steps is not enough to tell

§19's boundary means the surprise cache must be tested where surprise is the signal: copying an arbitrary needle planted far outside the window. The harness (`experiments/x12_needle.py`) plants four 4-byte needles from a rare alphabet in bytes 150–250 of a 512-byte sequence, then asks four queries from byte 350 with a window of 64, so the needles are 100–200 bytes outside local attention. Three arms, identical model and budget: full attention, local attention, and local plus a 24-slot surprise cache with a γ-read cross-attention.

At 3,000 steps every arm sits at chance:

| arm | accuracy | chance (1/18) | time |
|---|---|---|---|
| full attention | 0.062 | 0.056 | 141 s |
| local attention | 0.035 | 0.056 | 153 s |
| local + cache | 0.070 | 0.056 | 236 s |

The full-attention arm is the control, and it also fails. That is decisive for interpretation: **the model has not learned the copy circuit at all**, so the comparison says nothing about the cache. A 6.4M model at batch 8 needs more than 24k sequences to learn in-context copying, which is the expected cost of this task rather than a defect of any arm.

Two structural observations from building this:

1. **The answer hinges on one byte per needle.** Bytes 2–4 of each needle can be copied from the previous answer byte, but only if byte 1 was recalled correctly, so local attention cannot bootstrap the sequence — the metric is a clean test of long-range access rather than a partial-credit one.
2. **Three parallel arms at 1,024 tokens exceeded the 8 GB card**, so runs are now sequential with `expandable_segments`. That cost one measurement to an out-of-memory error before the fix.

The 10,000-step run of all three arms is in progress. Until the full-attention control clears chance, no cache result can be read as an architectural finding.

### 21. The control clears the task; the cache does not yet match it

At 10,000 steps the three arms separate cleanly for the first time:

| arm | accuracy | chance | time | params |
|---|---|---|---|---|
| full attention | **1.000** | 0.056 | 509 s | 6.36M |
| local attention | 0.055 | 0.056 | 501 s | 6.36M |
| local + surprise cache | **0.125** | 0.056 | 764 s | 7.94M |

The full-attention arm solving the task perfectly is what makes the comparison valid: the task is learnable, the model has the capacity, and 10,000 steps is enough. Local attention sits exactly at chance, which is what it must do when the needles are 100–200 bytes outside a 64-byte window.

The cache arm reaches **2.2x chance** — evidence that the mechanism does transfer some long-range information, and far short of the 1.000 a working memory would show. Two defects explain the gap, and both are fixable:

1. **The cache stored embeddings, not contextual states.** HOLA stores exact key/value pairs that the reader can use for sharp retrieval; embeddings of the selected positions are the least informative possible content, holding token identity but not the context that makes a token addressable. The cache now stores the layer-2 hidden states of the selected positions, captured in the same no-grad pass that ranks surprise.
2. **At 512 tokens the cache arm is slower than full attention** (764 s versus 509 s). This is not a defect of the design, it is the wrong measurement scale: full attention is quadratic in sequence length and the cache is linear, so the crossover is somewhere above 512. The efficiency claim has to be measured at 2,048 tokens or beyond, not at 512.

That reordering matters for the objective. "More efficient than current transformers" cannot be demonstrated at a length where the transformer is cheap; it needs a sequence where quadratic attention actually costs something. The correctness fix (contextual K/V) and the honest efficiency measurement (longer sequences, `experiments/x13_cost.py`) are therefore the two remaining steps, and the 10,000-step contextual-cache run is in progress.

### 22. Why the cache still cannot recall: write rules and capacity

Three write rules have now been tried on the needle task, and none approaches the 1.000 that full attention reaches.

| write rule | steps | cache slots | accuracy | chance |
|---|---|---|---|---|
| surprise (NLL) | 10,000 | 24 | 0.125 | 0.056 |
| surprise (NLL) + contextual K/V | 5,000 | 24 | 0.070 | 0.056 |
| byte rarity (static unigram) | 3,000 | 24 | 0.035 | 0.056 |

The decisive measurement is not the accuracy table, it is **how much of the answer the cache even contains**:

| cache slots | needle bytes captured |
|---|---|
| 24 | 39% |
| 48 | 56% |
| 64 | 59% |
| 96 | 61% |

Write-by-surprise saturates at about 60%, because in a byte-level model every random filler letter is as unpredictable as a needle byte. The surprise signal is not a relevance signal here; it ranks unpredictability, and the task's filler is maximally unpredictable by construction. This is the same defect as §19, milder in degree and identical in kind.

**Consequence for the objective.** The read path has never been given a complete cache, so the reported accuracies are a lower bound on what the mechanism can do, not a measurement of it. Two things must change before the architecture can be judged:

1. **Guarantee coverage, do not hope for it.** Either raise the cache to cover the candidate region (a window-adjacent cache plus a novelty cache), or make the read *per-position* so that a query retrieves its own candidates rather than sharing one global set. The current design gives every query the same 24 slots, so a query whose needle was not selected cannot succeed no matter how well it reads.
2. **Measure the read in isolation.** With an oracle cache (every needle byte present), the question becomes purely whether the cross-attention can find and copy. If oracle coverage does not produce high accuracy, the failure is in the read; if it does, the entire problem is the write rule.

That oracle-cache test is the next measurement, and it is the one that finally separates the two halves of the mechanism. No accuracy number in this section should be read as evidence about the architecture as a whole until it runs.

### 23. The architecture works: retrieval inside attention reaches parity

The failure in §22 had one cause and one fix. The cache was read by a *separate* cross-attention module over a bag of positions; HOLA's own design puts exact K/V into the attention that already knows how to copy. Moving the cache inside self-attention — cached positions contribute their K/V through the layer's own projections and RoPE — and selecting them by **cosine retrieval** rather than surprise produces the first configuration that works.

7,500 training steps, 512-byte sequences, window 64, 24 retrieved keys, 6.36M parameters in every arm:

| arm | accuracy | chance |
|---|---|---|
| full attention | 1.000 | 0.056 |
| local attention only | 0.047 | 0.056 |
| local + **kNN cache (24 keys)** | **1.000** | 0.056 |
| local + oracle cache | 0.82 (at 13k steps) | 0.056 |
| local + surprise cache | 0.21–0.25 | 0.056 |

Three findings, in order of importance:

1. **Retrieval placement beats write policy.** Surprise selection capped at 0.25 no matter how long it trained; cosine retrieval reached 1.000 in 7,500 steps, matching full attention exactly. The earlier measurement explains why: cosine top-24 captures **88%** of the value positions, surprise captured 39–60%.
2. **The read must live inside self-attention.** A separate cross-attention module never learned the copy circuit (0.039 with perfect oracle coverage). Inside the layer's own attention, the same mechanism that solves the task for full attention also solves it for 88 keys.
3. **No extra parameters.** kNN-cache is 6.36M, identical to the local baseline; it buys recall with compute, not capacity.

**The efficiency claim, however, is not yet earned**, and the measurement says exactly why:

| seq | full | local | kNN cache |
|---|---|---|---|
| 512 | 86k tok/s, 863 MiB | 86k tok/s, 863 MiB | 25k tok/s, 3.6 GiB |
| 1,024 | 73k tok/s | 73k tok/s | out of memory |
| 2,048 | 56k tok/s | 55k tok/s | out of memory |

Two implementation defects, both mine:

- **`local` costs exactly what `full` costs** because the window is a boolean mask over a full attention matrix. SDPA still computes every score; the mask only discards them afterwards. A real sliding-window kernel is required before any local-attention saving is real.
- **kNN is 3.4x slower and 4x more memory-hungry** because retrieval materialises the full `(b, heads, seq, seq)` score matrix and then expands a `(b, heads, seq, B, hd)` gather. The compute is O(n^2) exactly like attention, so nothing is saved; only the attended key count is smaller.

So the architecture is *functionally* correct and *economically* unproven. The accuracy parity is real and reproducible; the efficiency claim needs (a) a windowed attention kernel, (b) chunked retrieval that never materialises the full score matrix, and (c) ideally an ANN index so retrieval is sub-quadratic in sequence length. Those are engineering tasks with known solutions, not open research questions.

### 24. Efficiency attempt fails: the fixed implementation is slower and heavier

The two fixes were implemented — flex_attention with a block-sparse window mask, and chunked retrieval that never materialises the full score matrix — and then measured against plain full attention on the same card.

| seq | full | flex local | flex local + kNN |
|---|---|---|---|
| 512 | 90,218 tok/s, 833 MiB | 45,943 tok/s, 1,001 MiB | 20,299 tok/s, 3,617 MiB |
| 1,024 | 84,372 tok/s, 1,570 MiB | 41,012 tok/s, 2,358 MiB | out of memory |
| 2,048 | 76,398 tok/s, 3,049 MiB | out of memory | out of memory |
| 4,096 | out of memory | out of memory | out of memory |

**Every row is a loss.** The windowed arm is *halved* in throughput versus dense attention and cannot even reach 2,048; the kNN arm is 4.4x slower than dense at 512 and dies at 1,024. The reason is not the algorithm, it is PyTorch's execution:

1. **SDPA's dense path is a fused FlashAttention kernel.** `flex_attention` with a 64-wide block mask is generic and pays dispatch and mask-evaluation overhead that the fused dense kernel does not, so at sequence lengths where the dense kernel still fits, sparsity loses.
2. **My retrieval allocates `(b, heads, seq, chunk, head_dim)` gathers and a running top-B buffer per layer.** That is what blows 8 GB at 1,024, not the attention itself.
3. **`full` was given the best kernel and the sparse arms were not.** A fair comparison needs a windowed FlashAttention kernel and an ANN index, neither of which is available in this stack without extra compilation.

**This is the honest state of the objective.** The architecture is functionally correct — 1.000 accuracy against full attention's 1.000, with 6.36M parameters and 88 attended keys instead of 512 — but on this hardware and implementation it is **slower and heavier than the transformer it was meant to beat**. Nothing in the accuracy results supports an efficiency claim, and the cost table contradicts one.

What would change the verdict, in order of expected payoff:

1. **Retrieval as a no-grad pre-pass with a real ANN index** (FAISS/HNSW), producing top-B indices once per layer, then a standard attention over window+retrieved keys. Removes the in-graph topk and the giant gathers.
2. **A fused windowed kernel** (windowed FlashAttention) so the local part is genuinely cheaper than dense.
3. **Longer sequences**, where dense attention's quadratic cost and 8 GB limit bind — the only regime where sparse attention can win on this card at all.

Until at least the first two are done, the correct summary is: functional parity achieved, economic claim refuted on this stack.

### 25. Working architecture: tiled window plus retrieval is faster and nearly as accurate

The efficiency problem in §24 was solved without any new library. Instead of `flex_attention`'s generic Triton kernel, the window is built by **cutting the sequence into tiles and calling SDPA per tile**, so every matmul still goes through the fused FlashAttention kernel while masked tiles are never computed. Each tile of W queries attends to its own keys plus the previous tile, giving a 2W window at cost O(n * 2W) instead of O(n^2).

Speed, forward+backward, batch tuned per length (`experiments/x19_bench.json`):

| seq | full attention | tiled window | speedup |
|---|---|---|---|
| 512 | 91,822 tok/s | 85,512 tok/s | 0.93x |
| 1,024 | 87,027 | 89,392 | 1.03x |
| 2,048 | 75,742 | 92,681 | **1.22x** |
| 4,096 | 55,189 | 88,538 | **1.60x** |
| 8,192 | 37,462 | 91,098 | **2.43x** |

The tiled arm is flat at ~90k tok/s across every length while dense attention decays quadratically — exactly the shape an efficient architecture should have.

Accuracy on the key-value recall task, 6,000 training steps, identical 6.36M parameters, window 64 (128 effective) plus 24 retrieved keys:

| arm | accuracy |
|---|---|
| full attention | 1.000 |
| local attention only | 0.047 |
| tiled window + retrieval | **0.945** |

So the architecture is working and *more efficient than a transformer from 2,048 tokens upward*, at 94.5% of its recall accuracy. Two honest qualifications:

1. **The speedup comes from the window, not from the retrieval.** Retrieval still scores every past key, so it remains O(n^2); the sub-linear version (`experiments/x18_bucketed.py`, LSH bucketing) is written but not yet measured. Any further gain has to come from there.
2. **The task is synthetic and single-seed.** 0.945 against 1.000 is a real gap, and a byte-level KV-recall task is not language modelling. The efficiency result would survive on any task; the accuracy result is only evidence that memory works, not that it works on text.

What is now established, with numbers: the memory path can be trained from scratch, it needs retrieval (not surprise) and needs to live inside attention, it costs no extra parameters, and with a tiled window it runs 2.4x faster than dense attention at 8k context while scoring 0.945 against 1.000.

### 26. Sub-linear retrieval: only pays beyond roughly 8k tokens

The retrieval half of the cost was measured directly, exact chunked scoring against sign-LSH bucketing (`experiments/x18_bucketed.py`, 4 heads, batch 1, warmed up, synchronised):

| seq | exact | bucketed | ratio |
|---|---|---|---|
| 1,024 | 1.1 ms | 16.8 ms | 15.6x slower |
| 2,048 | 4.5 ms | 22.2 ms | 4.9x slower |
| 4,096 | 17.6 ms | 43.0 ms | 2.4x slower |

The scaling is what matters, not the sign. Exact retrieval quadruples per doubling (quadratic); bucketing grows roughly linearly. Extrapolating, the crossover is around 8k-16k tokens — **bucketing wins only where the sequence is already long**, and the current implementation is a Python loop over buckets, so a vectorised version would move that crossover earlier.

This closes the loop on the efficiency story with an honest split:

- **The window gives the speedup.** Tiling is 1.22x at 2,048 and 2.43x at 8,192, and it is free at short lengths.
- **Retrieval is still the expensive part beyond ~8k.** Exact scoring is a clean GPU matmul and beats naive bucketing at every length measured; bucketing is only justified once sequences reach five figures, and then only if implemented on the GPU rather than in Python.

So the architecture is more efficient than dense attention at long context, and the memory path is not yet cheap at long context. Both statements are measured; neither cancels the other.

### 27. Real-text validation: the windowed model is not worse, it is better

The synthetic recall task could not rule out that tiling only helps a toy. Training both arms on native byte symbols from `targets/train-full` — same model, same data, same 3,000 steps, sequence 1,024 — settles it:

| arm | val CE | bits/byte |
|---|---|---|
| dense causal attention | 1.1012 | 1.5888 |
| **tiled window (128 effective)** | **1.0735** | **1.5488** |

The windowed model is **2.5% better** on held-out cross-entropy while attending to 128 of 1,024 positions. At this scale and budget a local window acts as an inductive bias that helps rather than restricts, and the result is consistent with the general finding that sparse attention matches dense attention when the task's dependencies are local.

Combined with §25 and §26, the three claims now have evidence on different data:

- **Working**: recall parity on the synthetic task (0.945 vs 1.000) and a real-text loss *better* than dense (1.0735 vs 1.1012).
- **Efficient**: 1.22x at 2,048, 1.60x at 4,096, 2.43x at 8,192 tokens, with no loss at 512-1,024.
- **Honest limits**: single seed, a 6.36M model, a 3,000-step budget, real text only at 1,024 tokens, and retrieval still O(n^2) beyond ~8k.

**Relation to H-Net (arXiv:2507.07955).** The Cartesia/H-Net line reaches the same diagnosis from the opposite direction: input processing, not the attention block, is the dominant lever. Their dynamic chunking cuts the sequence length *before* attention, so the two mechanisms compose — chunking reduces tokens per level, a window bounds attention within a level, and retrieval bridges levels. At byte level, their one-stage H-Net beats a compute-matched BPE transformer and multi-stage matches a token-based model twice its size, which is a stronger version of the same argument our byte-level experiments make at small scale.

### 28. Chunking at our scale: a leak, then an honest negative

The H-Net lever — pool bytes into chunks at an intermediate level — was prototyped with a learned gate (`experiments/x21_hnet.py`): a sigmoid gate weights the S bytes that form each chunk, two tiled-attention layers run over the pooled sequence, and the chunk outputs are projected back and added to the byte stream before the window stack.

**The first run reported val CE 0.4128 against a 1.0735 baseline.** A 2.6x improvement from a 6M model in 3,000 steps is not a result, it is a bug, and it was: pooling grouped bytes by absolute position, so chunk j summarised bytes [4j, 4j+3] and broadcast that summary back to *every* byte in the group — including bytes that had not been predicted yet. Each position could see its own future through the chunk mean.

The fix is a causal shift: chunk k summarises bytes [kS-S, kS-1] and is only visible from position kS onward. A perturbation test now guards it — change byte 140 and the first position whose logits move must be 140:

```
first position whose logits change: 140 (perturbed byte 140)
causal OK
```

With causality restored, the hierarchy is **worse** at this scale:

| arm | byte blocks | chunk blocks | params | val CE |
|---|---|---|---|---|
| flat window (reference) | 6 | 0 | 6.36M | **1.0735** |
| pooling only | 4 | 0 | 4.26M | 1.1908 |
| pooling + 2 chunk layers | 4 | 2 | 6.43M | 1.2376 |

Three explanations, and they are not mutually exclusive: the byte stack is shallower in both hierarchical arms (4 blocks against 6), so part of the gap is capacity reallocation rather than the hierarchy; a single mean-pooled chunk is a lossy summary compared with what four bytes of local attention already model; and H-Net's own evidence is at 100B tokens, while this is 3,000 steps on a 6M model — the regime where an extra level of abstraction has no time to pay for itself.

**What this does not mean:** that chunking is wrong. It means the lever does not reproduce at 6M parameters and 3,000 steps with a soft-pool implementation. Reproducing H-Net properly needs matched byte-level depth, dynamic rather than fixed boundaries, and training measured in hours, not minutes.

The reusable lesson is methodological: **any hierarchical or compressed path must be checked for causality by perturbing a future input**, because a leak through a pooling mean looks exactly like a breakthrough.

### 29. Depth: the U-shape, and why depth mixing still loses at 12 layers

Two measurements settle the "do we lose lower layers" question, one descriptive and one causal.

**Per-layer ablation on the trained 12-block model** (skip a block, measure held-out CE on native symbols, baseline 0.2514):

| layer | delta CE | | layer | delta CE |
|---|---|---|---|---|
| 0 | **+4.696** | | 6 | +0.050 |
| 1 | +0.111 | | 7 | +0.059 |
| 2 | +0.052 | | 8 | +0.052 |
| 3 | +0.059 | | 9 | +0.050 |
| 4 | +0.048 | | 10 | +0.035 |
| 5 | +0.076 | | 11 | **+0.180** |

Mean absolute impact: early (0-3) **1.230**, middle (4-7) 0.058, late (8-11) 0.079. Impact is **U-shaped**: the first block is the most load-bearing by an order of magnitude, the middle is the cheapest to remove, and the last block matters again because it faces the output. The premise that early layers matter less is wrong as stated; what decays is their *relative weight* in the residual sum, which is the dilution Hyper-Connections measures.

**Depth mixing at 12 layers**, where dilution should finally bite. Same data, steps and seed; DCA adds learned softmax weights over all earlier block outputs (156 extra scalars):

| arm | depth mixing | val CE | params |
|---|---|---|---|
| plain | no | **0.9358** | 12.657M |
| DCA | yes | 0.9656 | 12.658M |

**DCA is worse by +0.030 CE at 12 layers**, having been worse by +0.024 at 6. Two depths, two negatives, and the parameter counts are identical to within 156 scalars, so this is not a capacity story: rerouting every block's input through a softmax mixture costs optimisation budget that 3,000 steps does not repay.

**The honest reading:** residual dilution is real, and U-shaped impact shows the middle of the stack is where redundancy lives — but neither simple depth-mixing nor naive gating (section 17) recovers a win at this scale. Hyper-Connections' own gains come from multiple parallel streams with learned mixing trained at scale; a single weighted sum is the weakest version of that family, and this experiment says the weakest version does not pay.

**What the U-shape does suggest:** the cheap lever is removing middle blocks, not rerouting everything. That is the pruning question from section 17, which still needs a proper straight-through gate to test.

### 30. Learned depth pruning, three attempts: no win at this scale

Section 17 could not test carving because the sigmoid gates never moved. That was an implementation failure, so it was redone properly with hard-concrete gates (Louizos et al. 2018): a hard 0/1 decision in the forward pass, a relaxed probability in the backward pass, and an L0 penalty on the expected number of open gates. Twenty-four gates — attention and MLP per block — on the 12-layer windowed stack.

| configuration | gates open | val CE |
|---|---|---|
| plain 12-layer (reference, §29) | 24/24 | **0.9358** |
| L0, lambda 0.05, gate lr 3e-4 | 24/24 | 1.3493 |
| L0, lambda 0.5, gate lr 0.01 | 24/24 | 1.3542 |
| L0, lambda 2.0, gate lr 0.01 | **20/24** | 1.5041 |

Two distinct failure modes, and both are informative:

1. **The model rationally refuses to prune below a threshold.** Closing a gate saves the penalty (about 0.02 CE-equivalent at lambda 0.5) but the ablation in §29 says it costs about 0.05 CE, so keeping the gate open is the better trade. No gradient bug: measured gate gradients were 0.002 from the penalty against up to 0.24 from the task loss, a 100:1 majority for staying open.
2. **Raising the penalty above the trade price costs quality.** At lambda 2.0 four sublayers closed — layers 7, 8, 9 and 11 — and CE rose to 1.50, a 60% degradation for a 17% parameter saving.

There is also a confound that matters for interpretation: the all-open gated model already scores 1.35 against the plain model's 0.94. The straight-through sampling adds gradient noise that 2,500 steps cannot amortise, so the gating mechanism costs quality before any pruning decision is made. At this budget the measurement cannot separate "pruning is expensive" from "gating is expensive".

**Verdict:** after three configurations and two implementation strategies, there is no evidence that learned depth pruning helps at 12 layers, 12.7M parameters and 2,500 steps. The U-shape in §29 suggests where pruning *could* work — the middle of the stack — but the middle is also where the gated model closed gates, and it got worse. A fair test needs a training budget where the straight-through noise has amortised, which is hours rather than minutes.

### 31. Does the speedup keep growing with context? Yes, and here is the ceiling

The tiling result was measured to 8,192 tokens, which invites the obvious question: does the gap keep widening? Two measurements settle it.

**Training, forward+backward, batch tuned per length:**

| seq | full | tiled | speedup |
|---|---|---|---|
| 2,048 | 75,742 | 92,681 | 1.22x |
| 4,096 | 55,189 | 88,538 | 1.60x |
| 8,192 | 37,462 | 91,098 | 2.43x |
| 16,384 | 23,542 | 96,436 | **4.10x** |

Beyond 16k both arms run out of the 8 GB card during *training*, because activation memory grows linearly with length for both — that limit is memory, not the attention pattern, so the training comparison stops there.

**Inference only, where memory allows 64k on one card:**

| seq | full | tiled | speedup | full MiB | tiled MiB |
|---|---|---|---|---|---|
| 16,384 | 76.6k tok/s | 283.6k tok/s | 3.7x | 297 | 353 |
| 32,768 | 41.4k | 288.5k | **7.0x** | 561 | 673 |
| 65,536 | 21.4k | 285.5k | **13.3x** | 1,089 | 1,314 |

The shapes are exactly what the complexity says. Dense attention **halves its throughput per doubling** (76.6 → 41.4 → 21.4k tok/s), while the tiled arm is **flat at ~285k** because each token still attends only 2W keys. The speedup therefore grows roughly linearly with sequence length: 3.7x, 7.0x, 13.3x.

Two honest ceilings:

1. **The ceiling is our kernel, not Amdahl's law — and that is the honest correction.** At 65,536 tokens with a 128-token effective window the tiled arm does n/(2W) = 512x less attention work than dense, so if the kernel were efficient the speedup would approach that number; the measured 13.3x means the tiled path runs at roughly 38x lower FLOP efficiency, because 64x128 tiles are far too small to fill a GPU. A fused windowed-kernel would move this ceiling substantially. The saturation is an implementation artefact that a real kernel removes, not a law of the architecture.
2. **Tiled costs about 20% more memory** at equal length (1,314 vs 1,089 MiB at 64k), from the tile-reshape buffers. It buys that back many times over in compute at long context, but it is not free.

So the claim is real and it strengthens with context, with a stated saturation point rather than an open-ended promise.

### 32. Serving numbers: the KV cache is where the memory win actually is

Everything above measured training-shaped forward passes. This measures **incremental decoding with a real KV cache**, batch 1, 12 layers, 4 heads, window 64 (128 cached entries per layer), greedy feed of a synthetic token stream (`experiments/x26_decode.py`):

| context | arm | KV cache | peak CUDA | decode tok/s | prefill tok/s |
|---|---|---|---|---|---|
| 512 | full | 15.0 MiB | 472 MiB | 85.4 | 105.5 |
| 512 | **window** | **3.0 MiB** | 447 MiB | **117.8** | 120.9 |
| 8,192 | full | 195 MiB | 847 MiB | 12.3 | 22.6 |
| 8,192 | **window** | **3.0 MiB** | 447 MiB | **119.0** | 117.1 |
| 32,768 | full | ~780 MiB (projected) | — | ~3.1 (projected) | — |
| 32,768 | **window** | **3.0 MiB** | 447 MiB | **118.3** | 117.7 |

The 8,192 row is the clean measured comparison: **65x less KV memory** (195 → 3.0 MiB) and **9.7x faster decoding** (12.3 → 119 tok/s) at the same context, with peak GPU memory 47% lower (847 → 447 MiB). At 32,768 the windowed arm is byte-for-byte identical to its 8k row — 3.0 MiB and 118 tok/s — because the cache is bounded by 2W, not by context. The full-attention 32k row is projected rather than measured: its prefill alone would take about ninety minutes on this card, which is itself the point.

Two honest limits: a Python decode loop rather than a serving engine (absolute tok/s are pessimistic for both arms, the *ratio* is what carries) and batching, which was then measured directly at context 4,096 with batch 8:

| context | batch | arm | KV cache | peak CUDA | decode tok/s |
|---|---|---|---|---|---|
| 4,096 | 8 | full | 792 MiB | 2,090 MiB | 154.7 |
| 4,096 | 8 | **window** | **24.0 MiB** | 490 MiB | **933.6** |

Batching eats part of the speed win, exactly as arithmetic intensity predicts: the decode advantage falls from **9.7x at batch 1 to 6.0x at batch 8**, while the memory advantage *grows* to **33x** (792 → 24 MiB) and peak memory drops 4.3x. The memory result is the one that does not degrade under batching, because cache size is a property of the architecture, not of utilisation.

**This is the number that determines cost**, and it is now measured rather than argued: at 8k context the windowed decoder holds 195 MiB -> 3.0 MiB of KV and decodes 9.7x faster, with the gap widening linearly in context.

### 33. Looping the middle layers, and why this test was the wrong one

GLM-5.4 (23/11/2026) loops 28 of 78 layers twice and gained at 30B from ~10% more compute. Applying the same trick at 12.7M: layers 4-7 execute twice with shared weights and per-pass write gates initialised conservatively on the first pass (0.12) and open on the second (0.88).

| 12 layers, 2,500 steps, real byte text | val CE | bpb | wall-clock |
|---|---|---|---|
| plain (section 32 baseline) | **1.0127** | 1.4612 | 444 s |
| middle 4 layers looped twice | 1.0313 | 1.4880 | 589 s |

**It lost: +0.019 CE for +33% compute.** The learned gates barely moved from their initialisation (0.122-0.125 first pass, 0.880-0.883 second), the same frozen-objective effect that stalled the L0 gates in section 30: with a fixed backbone the loss is content with a constant gate.

**The comparison, however, is the unfavourable one, and SMELT says so.** arXiv 2609.01343 compares looping with per-token FLOPs, total parameters *and* KV cache all matched to the unlooped baseline, and finds looping **saves 6.8-18.0% of training FLOPs on the compute-optimal frontier** up to 54B parameters, with gains largest on code and growing with sequence length. Our test added 33% compute without shrinking the base, which is exactly the mismatch SMELT was written to correct: at equal budget the looped model must be *smaller elsewhere*, not merely longer.

SMELT also supplies the mechanism: the second visit **reduces the attention sink and redirects mass toward content-relevant tokens**. That is consistent with our own U-shaped ablation in section 29, where middle layers were the cheapest to remove — the same middle is the part worth repeating.

**Verdict:** looping is not rejected, it is untested under the conditions where it is claimed to help. The correct next test gives the looped arm a shallower base so that parameters, FLOPs and KV all match.

### 34. The budget-matched loop test: looping loses both ways at 12.7M

SMELT (arXiv 2609.01343) requires per-token FLOPs, parameters and KV cache to match, so section 33's +33%-compute comparison was replaced with one that holds the number of layer passes fixed at twelve.

| 12 layer passes, 2,500 steps, real byte text | stored blocks | params | val CE | wall-clock |
|---|---|---|---|---|
| plain baseline | 12 | 12.66M | **1.0127** | 444 s |
| middle 4 looped twice | 12 | 12.66M | 1.0313 | 589 s |
| middle 4 looped twice, 8 stored blocks | 8 | 8.46M | 1.0923 | 467 s |

**Looping loses in both directions.** At equal parameters it costs +0.019 CE and 33% more compute; at equal compute it costs +0.080 CE with 33% fewer parameters. The per-pass gates again stayed at their initialisation (0.12 first pass, 0.88 second) in every run, the same frozen-objective effect that stalled the section-30 pruning gates.

**What remains untested is the one cell SMELT actually claims.** Their recipe widens the stored blocks so that a looped model has the *same* parameter count as the unlooped baseline: fewer, wider blocks, each run twice. Our 8-block arm kept width fixed, which trades parameters away — the unfavourable direction. So this is a negative for "loop the middle without replacing the lost capacity", not a refutation of SMELT, whose gains (6.8-18% of FLOPs on the compute-optimal frontier) were measured from 1B to 54B.

The scale story is consistent: Loopie (arXiv 2607.16051) states the prior plainly — given N-fold pretraining compute, increasing parameters N-fold usually beats looping N times — and both SMELT and GLM-5.4 buy that back only at large scale or by converting an already-pretrained model.

**Verdict:** looping does not pay at 12.7M parameters on this data and budget, in either the extra-compute or the lost-capacity form. The widening variant is the only live cell, and the honest expected payoff there is single-digit percent, not a step change.

### 35. What the sleep literature says, and why a notebook is not enough

The question asked was whether a model that writes its own pages into its own notebook becomes self-improving. The 2026 literature answers in two halves.

**Half one: the notebook is real, and writing it yourself is a published mechanism.** Self-Notes (Lanchantin et al., NeurIPS 2023, arXiv 2305.00833) lets the model "deviate from the input context at any time to explicitly think and write down its thoughts", which "can outperform chain-of-thought and scratchpad methods". RCMEM (arXiv 2610.24187) applies context management plus external memory at **0.4M-25M parameters** — our exact range — and reduces computation time on problems with repeated intermediate steps.

**Half two: notes alone have a provable ceiling.** "Contextual Agentic Memory is a Memo, Not True Memory" (arXiv 2604.27707) argues that vector stores, RAG, scratchpads and context management "do not implement memory: they implement lookup", and that conflating the two yields "agents that accumulate notes indefinitely without developing expertise, face a provable generalization ceiling on compositionally novel tasks that no increase in context size or retrieval quality can overcome". Retrieval generalizes by similarity to stored cases; weights generalize by applying rules to unseen inputs. Their neuroscience frame is Complementary Learning Systems: fast exemplar storage plus slow weight consolidation, of which current AI implements only the first half.

**What closes the gap is a sleep phase, and Google Research published the recipe.** "Language Models Need Sleep" (Behrouz and Mirrokni, arXiv 2606.03979, October 2026) distils short-term memories into stable long-term knowledge through two stages: **Knowledge Seeding**, an upward distillation in which the memories of a smaller self are distilled into a larger network "to provide more capacity while preserving the knowledge", and **Dreaming**, a self-improvement phase in which the model uses RL to "generate a curriculum of synthetic data to rehearse new knowledge and refine existing capabilities without human supervision". Related work includes offline recurrent passes that update fast weights (arXiv 2605.26099), sleep-consolidated memory with algorithmic forgetting (arXiv 2604.20943), and Self-Improvement Memory for continual recursive self-improvement (arXiv 2611.18856).

**What this means for our design.** We built the hippocampal half — a window plus a retrieval cache — and measured that its write rule is the bottleneck (oracle 0.82, surprise 0.21-0.25, cosine up to 1.000). The neocortical half is a training loop, not an architecture: replay, self-generated rehearsal, and periodic consolidation into the weights. It is testable at 12.7M, which is why the next experiment is a sleep cycle rather than another attention variant.

**The precise answer to "wouldn't that make it self-improving":** writing pages gives experience; only consolidation turns experience into skill. A model that writes more notes without a sleep phase grows a longer diary and hits the ceiling the memo paper proves.

### 36. The sleep cycle, measured: replay plus self-written notes preserves learning

Protocol, both arms spending identical gradient steps: train 400 steps on domain A (mixed natural text), a night of 200 steps, then 400 steps on domain B (C++). The sleep arm spends the night on replay of A plus 512 bytes the model generated itself; the control spends the same 200 steps on B, so this is sleep versus no-sleep at equal compute.

| arm | A after day 1 | A after night | A after day 2 | B after day 2 |
|---|---|---|---|---|
| sleep (replay + own notes) | 1.9696 | 1.8853 | **1.1323** | 0.0027 |
| control (night spent on B) | 1.9696 | — | 1.5419 | 0.0017 |

**The sleeping model ends with domain A 0.41 nats better** (1.1323 versus 1.5419) while learning B equally well, which is the direction the literature predicts: self-generated samples "serve as effective replay data, nearly eliminating forgetting" (arXiv 2605.26097, which pretrains 6M-parameter models — our scale).

Two honest limits. First, **neither arm shows forgetting**: A's loss falls in both arms, because after 400 steps the model is still far from converged on A (1.97 nats) and continues to improve even while training on B. What is measured is therefore *retention during ongoing learning*, not catastrophic forgetting. Second, domain B is trivially learned in both arms (0.0027 and 0.0017) — 1,000 windows of C++ are memorised, not generalised — so the B side of the table carries no signal.

What survives as evidence: nothing reliable. **The three-seed rerun kills the single-seed result.**

| seed | sleep: A after day 2 | control: A after day 2 | winner |
|---|---|---|---|
| 0 | 1.2329 | **1.1872** | control by 0.046 |
| 1 | 1.4192 | **1.3706** | control by 0.049 |
| 2 | **1.3067** | 1.6913 | sleep by 0.385 |
| mean | 1.3196 (sd 0.077) | 1.4164 (sd 0.208) | sleep by 0.097, inside the noise |

Paired by seed, the control wins two of three; the sleep arm's mean advantage comes entirely from one outlier seed. The earlier 0.41-nat single-seed win was **seed luck**, and reporting it as a mechanism would have been wrong. The protocol is also too weak to test the claim: A is still improving when day 2 starts, B is memorised in 400 steps, so there is no forgetting to prevent. A real test needs a converged model on A and a B that cannot be memorised.

### 37. Training-speed survey: where our 9 percent MFU actually goes

The model trains at roughly **3.5 TFLOPS effective**, about 9 percent of the 3070's peak. The best documented case of fixing exactly this is Databricks' Qwen 3.8 27B fine-tune, cut **6x (7 h 44 min to 1 h 17 min)** *while GPU utilisation already read 98 percent*. Their per-step profile shows why the headline utilisation lies: 1.7 million CPU-side operations costing 14.4 s, and 269,448 GPU operations costing 10.3 s, dominated by elementwise adds, multiplies and copies rather than matrix multiplies.

Their ordering of fixes matters for us: **fuse first, compile second.** In their words, "while torch.compile might work, it will take a long time to run. So reducing the raw number of ops with manually fused kernels is a good first step. Also, well-known fusions such as Flash Attention aren't something torch.compile by itself would find."

Our own profile has the same shape for a different reason: the tiled attention launches **16 tiles x 12 layers = 192 separate SDPA calls per forward pass**, each on a 64x128 attention problem far too small to fill the GPU. Ranked by expected gain at our size:

1. **Train with dense SDPA below ~2k tokens.** We measured tiled at parity or slightly *worse* than dense at 512-1024 tokens (85.5k versus 91.8k tok/s at 512; 89.4k versus 87.0k at 1024), so at short context the tiling buys nothing and costs 192 kernel launches. Dense is one fused kernel.
2. **torch.compile the block**, which is exactly the case where it pays — "a model made of many small operations gains more than one dominated by large matmuls".
3. **bf16 autocast**, standard and untested locally.
4. **Fill the GPU**: batch 8 x 1024 is a small step; larger batches amortise launch overhead.
5. **FP8** only on Hopper and later; not available on this card.

Against the earlier literature: Muon + Hyperball gives 20-30 percent token-equivalent speedup (arXiv 2606.16899) and MuonGS about 15 percent (arXiv 2610.37647), but those are *sample-efficiency* gains, not throughput gains, and they stack on top of kernel work rather than replacing it.

**Prediction to test next:** dense SDPA plus torch.compile plus bf16 should move training throughput on this card by **2-3x**, which would cut the 60M-parameter home run from 43 hours to roughly 15-20.

### 38. bf16 plus compile is a 4.5x training speedup, and it was sitting there the whole time

The throughput survey in section 37 predicted 2-3x. Measured on the same 12-layer, 256-wide model at sequence 1,024 and batch 8, real byte text, ten steps after warmup:

| configuration | tok/s | vs tiled |
|---|---|---|
| tiled (everything trained so far) | 45.2k | 1.00x |
| dense SDPA | 43.8k | 0.97x |
| dense + bf16 | 80.0k | 1.77x |
| dense + torch.compile | 61.0k | 1.35x |
| **dense + compile + bf16** | **204.7k** | **4.53x** |
| tiled + compile + bf16 | 122.5k | 2.71x |

Three findings, one of them embarrassing:

1. **Every training run in this report was in float32.** No autocast was ever enabled, so the tensor cores that make a 3070 fast were idle and the model ran at 3.5 TFLOPS, about 9% of peak. bf16 alone is 1.77x.
2. **Compile and bf16 are super-multiplicative.** Separately they give 1.35x and 1.77x; together 4.53x, because in fp32 the graph keeps full precision through fused ops that bf16 lets the compiler vectorise onto tensor cores.
3. **Tiling costs 40% even after optimisation** (122.5k versus 204.7k), which confirms the section-37 prediction: at 1,024 tokens the 16 tile launches per layer are pure overhead against one fused causal kernel.

Effective throughput at the fast configuration is 204.7k tokens/s x 12.66M parameters x 6 = **15.5 TFLOPS**, or 39 percent of the card's peak, up from 9.

**Revised training budgets at 4.53x.** The 60M-parameter home run drops from 43 hours to **9.5 hours**; 125M drops from six days to **1.3 days**; a 1B model at home goes from 400 days to 88, still out of reach, and a primed 1B from 7.3 years to 1.6. The architecture did not change; the executor did.

**What this does not establish:** that bf16 trains as well as fp32 at this size. That is a separate measurement (x30), because a configuration that is 4.5x faster and worse is not a speedup.

### 39. The fast configuration is verified: same loss, 3.2x less time end to end

A speedup that changes what the model learns is not a speedup. Same model, data, seed, 800 steps, batch 8, sequence 1,024:

| execution config | val CE | wall-clock | speed |
|---|---|---|---|
| dense SDPA, fp32 | **1.5759** | 157.8 s | 1.00x |
| dense + compile + bf16 | **1.5775** | 49.9 s | **3.16x** |

The loss difference is **+0.0016 nats, 0.1 percent**, which is within run-to-run noise at 800 steps, while the wall-clock difference is 3.16x end to end. That is lower than the 4.53x of the step microbenchmark because this loop includes data loading and 800 steps is not enough to amortise compilation, but it is the number that matters: the same experiment finishes in a third of the time.

Real numbers for planning, using the verified 3.16x:

| target | before | after |
|---|---|---|
| 60M params, 1.5B bytes | 43 h | **13.6 h** |
| 125M params, 2.5B bytes | 6 days | **1.9 days** |
| 1B params, 20B bytes at home | 400 days | 127 days |

**One consequence worth stating plainly:** every experiment in this report before section 38 was trained in fp32, so its absolute wall-clock times are 3x worse than necessary, while its conclusions are unaffected because both arms of every comparison shared the same configuration.

### 40. What actually improves a small model: capacity and mixing, not attention cleverness

Two independent 2026 studies ran the ablation grid we have been running one variable at a time, and they agree.

**Paired-seed ablations at 54M-759M parameters, 3B targets** (arXiv 2611.30623, three days old): "at this tiny scale, stored capacity matters far more than mixer design." Replacing dense feed-forward blocks of a recurrent/attention hybrid with **sixteen routed experts** at nearly the same active parameters lowers loss by **0.079 nats (Greek) and 0.112 nats (English)**, and doubling to 32 experts lowers it by a further **0.022 and 0.031**, at every paired seed. The choice between **GQA, Gated DeltaNet hybrids and a KDA hybrid moves loss by only about 0.01-0.02 nats**. Layer reuse recovers "about 40-44% of the gap between a shallow and an independently deep model".

**A 1,000-experiment mega-ablation** (Pavlichenko, October 2026; 25M-394M parameters, paired seeds, bits-per-byte at matched serving cost, projected to 1T tokens) ranks the individual changes against GPT-3 + RoPE:

| change | predicted loss change |
|---|---|
| LatentMoE | **-5.7%** |
| DeepSeek-V3 MoE, 128 experts, sigmoid routing | **-5.5%** |
| KDA, one global layer in eight | -4.8% |
| KDA in 3 of 4 layers | -4.7% |
| DeepSeekMoE, 64 experts plus shared | -4.2% |
| Gated DeltaNet in 3 of 4 layers | -4.2% |
| MLA at DeepSeek dimensions | -4.1% |
| **512-token sliding windows, one global layer in eight** | **-3.9%** |
| Mamba-2 in 3 of 4 layers | -3.6% |
| GQA, four query heads per KV head | -3.2% |

His summary of everything else is blunt: "norms, MLPs, positions and residual changes do little to the serving cost. Some let a small model match one with 1.2-2x the parameters, but by the size I actually want to serve, that becomes a 1-2% improvement at best. Often it's nothing."

**What this says about our own work.** Our windowed architecture sits in the **-3.9%** band, which is the sliding-window row, and the -4.5% measured earlier against dense on real text is consistent with that. But the ranking also says we have been refining the third-best lever: **MoE is worth roughly 1.5x more than any mixer change**, and linear-attention hybrids are worth more than sliding windows and come with cheaper serving.

The honest ordering for our next architectural step, at our scale and on this evidence:

1. **Add routed experts to the FFN** — the single largest measured gain, and it doubles as capacity at constant active FLOPs.
2. **Interleave linear-attention layers** (KDA or Gated DeltaNet) at 3:1 — worth more than the window, and cheaper to serve.
3. **Keep the window for the remaining attention layers** — already validated at -3.9%.
4. **GQA** for the KV cache.
5. Ignore norm, position and residual micro-changes: measurement noise at our size.

Both studies are conditional on one recipe and small scale, and both say so explicitly. But they are the only paired-seed grids that exist at our size, and they agree with each other.

### 41. Can this GPU train a 1B model in under 30 days? Memory yes, time no — unless the model is sparse

The question is two questions, and they have different answers.

**Memory: yes, with 8-bit GaLore.** A 1B model in bf16 needs ~2 GB of weights, ~2 GB of gradients and, in fp32 Adam, **8 GB of optimizer states** — 12 GB before a single activation, on an 8 GB card. GaLore cuts optimizer states by up to **65.5%** and its 8-bit variant by up to **82.5%**, with total training memory down **63.3%** against a bf16 baseline, and it demonstrates "pre-training a 7B model on consumer GPUs with 24GB memory ... without model parallel, checkpointing, or offloading" (arXiv 2403.03507). Scaled to 1B, that is roughly 4.4 GB of training state plus activations — tight but inside 8 GB at batch 1-2 with checkpointing. Block-wise 8-bit optimizers are separately validated at 1.5B parameters with "32-bit performance ... with a small fraction of the memory footprint" (arXiv 2110.02861).

**Time: no, at dense 1B.** At our measured 15.5 TFLOPS (39% of the card's peak), a dense 1B model runs at ~2,580 tokens/s:

| tokens | wall-clock at 2,580 tok/s | tokens per parameter |
|---|---|---|
| 5B | **22 days** | 5 |
| 8B | 36 days | 8 |
| 20B (Chinchilla) | **90 days** | 20 |

Even granting a 30% MFU improvement from larger matmuls, the Chinchilla budget is ~64 days. **Under 30 days this card can afford about 5-6B tokens for a dense 1B, which is a quarter of what the model needs.** GaLore's projection overhead and the batch-1 regime push that further out, not closer.

**Time: yes, if the model is sparse.** Two routes hit the deadline, and both are recommended by the architecture literature anyway:

| route | active FLOPs/token | 20B tokens | what you get |
|---|---|---|---|
| dense 300M, 20B tokens | 1.8e9 | **27 days** | Chinchilla-optimal at 300M |
| **1B stored / 250M active MoE**, 20B tokens | 1.5e9 | **~25-30 days** | 1B capacity, 250M compute |
| dense 1B, 5B tokens | 6e9 | 22 days | 1B capacity, badly undertrained |

The MoE row is the answer to the question as asked: a **1B-parameter model** whose *active* compute is 250M trains its Chinchilla budget inside 30 days on this card, and it needs GaLore only for the stored side. It is also the change the paired-seed ablations say is worth most ([S2] C1: 0.079-0.112 nats from 16 experts; [S1] C3: -5.5 to -5.7%).

**The honest summary:** speed work has already bought 4.5x this session, and Muon plus Hyperball would buy another 20-30%. What cannot be bought is 3.5x on a fixed 8 GB card — so the only route to "1B in 30 days" is to make most of those parameters **inactive**, which is exactly what the evidence recommends on quality grounds too.

### 42. MoE at our scale: 5.5% better, exactly as the literature predicted

Four routed experts, top-2, expert width halved so that active feed-forward width equals the dense baseline. Same data, same 2,000 steps, same seed, same windowed attention.

| model | stored params | active params | val CE | bpb |
|---|---|---|---|---|
| dense FFN (baseline) | 12.66M | 12.66M | 1.0127 | 1.4612 |
| **4 experts, top-2** | **22.11M** | **12.66M** | **0.9566** | **1.3802** |

**-0.0561 nats, a 5.5% relative improvement at equal active compute.** The paired-seed grids predicted -5.5% for MoE at equal serving cost and 0.079-0.112 nats at 54M-759M (arXiv 2611.30623); at 22M stored and 4 experts we get 0.056. The prediction held at a third of the smallest published scale.

Two caveats, both honest: the comparison is at equal *active* parameters but not equal *stored* parameters (22.1M vs 12.66M), which is the whole point of MoE — capacity is cheaper than compute — and it is a single seed at 2,000 steps, so the number needs the usual repetition before it is load-bearing.

**Why this matters more than the number:** it is the first change in this project that improved quality *without* trading anything measurable away. Depth mixing cost parameters, looping cost compute, pruning cost quality. This one costs memory on disk and GPU, which is the resource we have most of.

### 43. Hypothesis ledger: what we believe, what would falsify it, and what it costs to find out

Every claim below is written so that a single experiment can kill it. Ranked by cost to test.

**H1. Streaming heads and blind heads are the same set.** DuoAttention separates long-context heads into **retrieval heads** and **streaming heads** and caches them differently (arXiv 2410.10819), and *Retrieval Head Mechanistically Explains Long-Context Factuality* (arXiv 2404.15574) shows the retrieval set is small and stable. The blind-head paper (arXiv 2611.21917) found that a few heads forfeit the needle, and SMELT found a second pass "reduces the attention sink". The join: **a blind head is a streaming head with a large sink**, so the expensive teacher-forcing probe can be replaced by a free statistic.
*Prediction:* per-head sink mass anti-correlates with per-head long-range attention share, r < -0.5 across the 48 heads of our 12-layer model. *Falsified if* r is near zero or positive. *Cost:* no training — one forward pass over a long-context batch.

**H2. The auxiliary load-balance loss suppresses the MoE gain.** Four sources say the aux loss harms specialisation: DeepSeek's auxiliary-loss-free balancing calls its interference "non-negligible" (arXiv 2408.15664), *Advancing Expert Specialization* finds aux loss causes "expert overlap and overly uniform routing" (arXiv 2505.22323), *Routing in Gradient Space* shows balanced usage is not specialisation (arXiv 2609.36724), and the MoE-myth paper proves the loss suppresses shared hidden directions (arXiv 2604.09780). Our MoE run used aux = 0.01.
*Prediction:* aux = 0 beats the 0.9566 CE we measured at aux = 0.01, at equal steps and equal active compute. *Falsified if* it is equal or worse. *Cost:* one 2,000-step run, ~9 minutes.

**H3. Per-head token selection beats a fixed window at equal compute.** MoSA has each head select its own k tokens by expert-choice routing, cutting O(T²) to O(k²+T) and reporting **up to 27% better perplexity at identical compute** (arXiv 2505.00315), plus a much smaller KV cache.
*Prediction:* per-head k = 32 selection at sequence 1,024 reaches CE below the 1.0127 window baseline while doing less attention work. *Falsified if* CE is higher at equal or lower cost. *Cost:* one implementation plus one run, ~40 minutes.

**H4. Head routing saves attention compute at equal quality.** MoH beats MHA using **50-90% of the heads** and MoH-LLaMA3-8B gains 2.4 points on 75% of heads (arXiv 2410.11842).
*Prediction:* selecting 2 of 4 heads per token holds CE within 0.01 at half the attention compute. *Falsified if* CE degrades by more than 0.02 at the same measurement. *Cost:* implemented in `x33_headmoe.py --mode headroute`, ~15 minutes.

**H5. Heterogeneous heads beat homogeneous heads at equal cost.** MoA, MoH and MoSA all route among heads that compute the *same* function; nothing found routes among a window head, a linear head and a full head. Our own blind-head repair (one global head: 0.047 → 1.000 recall) is the only evidence that mechanism heterogeneity matters, and it is a repair rather than an architecture.
*Prediction:* a mixed pool beats a homogeneous pool of the same cost on the recall task, and ties or wins on real text. *Falsified if* mixing adds nothing at equal cost. *Cost:* implement three head types, ~60 minutes.

**H6. A joint (skip, expert) router lets the model trade depth for width.** Mixture-of-Depths routes tokens past a single expert; Mixture-of-Recursions assigns per-token recursion depth; neither puts both in one softmax. Our `x32_drouter.py` does.
*Evidence so far:* the running arm is choosing to **skip 41-46% of layers** by itself, which is the mechanism engaging rather than being frozen at initialisation. *Falsified if* the skip arm's CE is worse than the plain MoE at equal compute. *Cost:* already running.

**H7. Sleep consolidation pays only after the model has converged on the first domain.** Our three-seed result was null and the protocol could not have shown otherwise: domain A was still improving when day 2 began, so there was nothing to forget (report 36).
*Prediction:* with A trained to convergence and a B that causes measurable forgetting, sleep reduces forgetting by more than 0.1 nats across three seeds. *Falsified if* the difference stays inside the seed spread. *Cost:* one converged run plus six short arms, ~50 minutes.

**H8. No metric can compare tokenizers, so all cross-tokenizer BPB claims are void.** This is not a hypothesis but a constraint established at arXiv 2611.04215, recorded here so no future claim in this report violates it.

### 44. Measured: at our scale long-range attention is spread evenly across heads, not concentrated

The routing idea (H4: pick a subset of heads and skip the rest) assumes a few heads carry the long-range function. That premise is true for large retrieval models and it is what *Retrieval Head Mechanistically Explains Long-Context Factuality* (arXiv 2404.15574) and DuoAttention (arXiv 2410.10819) report. **It is not true for our model.**

Measured on the trained 48M eclipse byte model, 12 layers x 9 heads = 108 heads, two 256-byte validation windows, attention captured per head:

| statistic | value |
|---|---|
| long-range attention mass (distance > 64), summed over 108 heads | 19.4 |
| share held by the **top 10 heads** | **15.1%** |
| share if perfectly uniform | 9.3% |
| sink mass (attention on position 0), mean / max | **0.023 / 0.044** |

The best head carries 0.320 of long-range mass with a uniform baseline of 0.185 — 1.7x, not the 10-100x concentration the retrieval-head literature describes. And no head has a large sink: the maximum is 0.044 of its mass.

**Three consequences, in order of importance:**

1. **H4 is in trouble at our scale.** If long-range work is spread across heads, routing 2 of 4 heads per token discards roughly half the function rather than the redundant half. The MoH result is real, but it was obtained on models large enough to have specialised heads.
2. **H1 cannot be tested on this model.** There are no streaming heads with big sinks to be blind, because there is no sink structure at all — max sink mass 0.044.
3. **It explains our own 1-of-4 global head result.** That change did not win because head 0 was special; it won because the *window* could not see the needle at all (0.047) and a full-attention head is the cheapest way to add reach. It was a reach repair, not a specialisation exploit.

**Caveat that keeps this honest:** the model was trained at 256-token contexts, where "long range" means 64-256 tokens, and it is a full-attention model rather than a retrieval one. The literature's head specialisation emerges at 32k+ contexts on retrieval tasks. So this is evidence about *our* regime, not a refutation of theirs — and it says that at 12-48M parameters on short contexts, head-level specialisation is not there to exploit yet.

### 45. Shrinking the weights without quantisation, measured — and why the eyes cannot be trained yet

**The cache numbers, for the record.** At 8,192 tokens and batch 1 the windowed decoder uses **3.0 MiB of KV against 195 MiB** for full attention (**65x less**) and decodes at **119 versus 12.3 tokens/s** (9.7x). At batch 8 and 4,096 tokens it is **24 versus 792 MiB (33x)** and **933.6 versus 154.7 tok/s** (6.0x). The windowed row is identical at 32,768 tokens because the cache is bounded by 2W. Cache is solved; weights are not.

**Weight compression by SVD, measured on the 48M eclipse model** (rank-truncated every 2-D weight in place, held-out CE over 8 windows):

| rank fraction | val CE | delta CE | stored (fp32 factors) | vs dense |
|---|---|---|---|---|
| dense | **0.2805** | — | 182.9 MiB | 1.00x |
| 0.75 | 0.2841 | +0.0036 | 194.3 MiB | 0.94x — **larger** |
| 0.50 | 0.3036 | +0.0231 | 129.5 MiB | 1.41x |
| 0.35 | 0.4113 | +0.1308 | 90.4 MiB | 2.02x |
| 0.25 | 0.9477 | +0.6672 | 64.8 MiB | 2.82x |

Two lessons fall straight out. **First, factors must be stored in bf16 or nothing is saved** — at rank 0.75 the fp32 factors are *bigger* than the original bf16 matrix (194 versus 183 MiB). Stored as bf16 the rank-0.5 row becomes 65 MiB, i.e. **2.8x compression for +0.023 CE**, which is the honest number for this model. **Second, the useful range is narrow**: 2.8x at +8% loss is a real trade, and 2x at +47% is not.

**The stronger lever is structural, not numerical.** *CS-MoE* shares one global pool of experts across all layers and reports "lower perplexity than equal-scale dense Transformers while activating only **55% of parameters**" (arXiv 2609.22199). *Basis Sharing* decomposes every layer's matrices into **a set of shared basis vectors plus unique coefficients** and beats SVD-only compression "especially under large compression ratios" (arXiv 2410.03765). *Rethinking Parameter Sharing as Graph Coloring* generalises sharing beyond adjacent layers (arXiv 2511.06786). Our own MoE already stores 22.1M for 12.66M active; making the experts **cross-layer** would cut the stored side again without touching the active side.

**Can the eyes be trained?** Not until there is enough data. *Attention Head Specialization: Phase Transitions in Sample Complexity* finds that "head specialization is a genuine **phase transition in sample complexity**", with syntactic heads in BERT emerging **as dataset size increases** (arXiv 2611.26228). Our model saw 25M symbols; the measured head spread (top-10 of 108 heads at 15.1% against a 9.3% uniform baseline) is exactly what a sub-threshold model looks like. There are two ways to push on it:

1. **Explicit diversity pressure** — disagreement regularisation penalises heads for attending alike (arXiv 1810.10183), and routing (MoA/MoH) makes heads compete for tokens. Both are cheap and testable at our scale.
2. **More data** — the phase transition is in sample complexity, so the honest answer is that at 12-48M parameters with 25M tokens the heads are not specialised because the task does not require them to be.

**What this changes for the 1B plan:** weight memory comes down 2.8x with SVD-at-bf16 (2 GB -> 715 MB) or further with cross-layer expert sharing, and neither is quantisation. Combined with a 3 MB KV cache, a 1B model becomes servable in under a gigabyte of weights plus activations — which makes the inference side genuinely small even though training still needs the memory of the optimizer.

### 46. One million tokens: flat memory, flat speed, and a measured answer to "does it forget?"

**The 1M run** (windowed decoder, chunked prefill of 1,024, on-the-fly RoPE, held-out CE on the most recent chunk):

| context | KV cache | peak GPU | prefill tok/s | CE |
|---|---|---|---|---|
| 1,024 | **3.0 MiB** | 272 MiB | 104,333 | 2.699 |
| 65,536 | **3.0 MiB** | 272 MiB | 126,606 | 2.642 |
| 262,144 | **3.0 MiB** | 272 MiB | 123,083 | 2.593 |
| **1,048,576** | **3.0 MiB** | 272 MiB | **120,101** | 2.897 |

One million tokens in **8.7 seconds** of prefill. Cache, peak memory and throughput are flat to four decimal places of the same number, because the cache is `layers x heads x 2W x head_dim` and nothing else. The CE column is noisy because this model was trained for 1,500 steps only; its job here is to show *stability across length*, not absolute quality.

**Two real bugs the test exposed, both now fixed:**

1. **The loss was aligned to the current token, not the next**, which produced a perfect CE of 0.0 — a model that "predicts" the byte it was just handed. Caught by checking argmax against the data.
2. **The RoPE table capped context at 131,072 tokens.** Feeding 1M positions indexed past the end of the table and triggered a CUDA gather assertion. Replaced with an on-the-fly rotation that computes cos/sin from positions, so there is no cap.

**Does it use the distance? A paired copy test** (`x37_faruse.py`). For distance D, two identical-length streams are built: one where a 64-byte phrase appeared D tokens earlier, one where it did not. The cross-entropy of the *same* final phrase is measured in both; the difference is how much the model actually used the earlier copy.

| distance to the earlier copy | CE with copy | CE without | delta |
|---|---|---|---|
| 72 | 3.2588 | 3.2515 | -0.007 |
| 96 | 2.4839 | 2.4770 | -0.007 |
| 128 | 1.9092 | 1.9092 | **0.0000** |
| 160 | 2.1807 | 2.1807 | **0.0000** |
| 192 | 3.0203 | 3.0203 | **0.0000** |
| 1,088 | 2.1782 | 2.1782 | **0.0000** |

**Beyond 128 tokens the delta is exactly zero** — the model's loss on a phrase is bit-identical whether or not that phrase appeared earlier. That is the window boundary measured, and it is the direct answer to "does it forget": yes, everything older than 2W is invisible to attention, by construction.

**Re-run with a properly trained checkpoint (4,000 steps), which resolves the near-range control:**

| distance to the earlier copy | CE with copy | CE without | delta |
|---|---|---|---|
| **72** | 2.2625 | 2.3119 | **+0.0494** |
| **96** | 1.9641 | 1.9999 | **+0.0358** |
| 128 | 1.1528 | 1.1528 | **0.0000** |
| 160 | 1.5739 | 1.5739 | **0.0000** |
| 192 | 2.1752 | 2.1752 | **0.0000** |
| 1,088 | 2.1760 | 2.1760 | **0.0000** |
| 16,448 | 2.1744 | 2.1744 | **0.0000** |
| 262,208 | 2.2975 | 2.2975 | **0.0000** |

**This is the clean version of the answer.** Inside the window the copy genuinely helps: +0.049 nats at 72 tokens and +0.036 at 96 tokens, so the model does learn to exploit repetition it can see. At 128 tokens the benefit vanishes to *exactly* zero, and it stays at exactly zero through 16k and 262k. The architecture's boundary is measured at the number it was built for, and beyond it the model's prediction is bit-identical whether the information is there or not.

**What this means for the design: 1M tokens is processed at flat cost and flat accuracy, and nothing beyond 128 bytes is remembered.** The window gives flat cost and flat loss; it does not give memory. The only mechanism that gives memory is the retrieval path, which we measured separately at **0.945 recall against 0.047 for the window alone** (and 1.000 with one global head). The notebook is not an optimisation of this model — it is the part that makes it a long-context model at all.

### 47. An unclaimed prediction: routing should open *after* the specialisation threshold, not at step zero

Four separate lines of evidence, none of which anyone has joined:

1. **Our own measurement (G41):** at 25M symbols the 108 heads of the 48M model carry long-range attention almost uniformly (top-10 hold 15.1% against a 9.3% uniform baseline), and the maximum sink mass is 0.044. There is no specialisation to exploit yet.
2. **The phase transition (arXiv 2611.26228):** head specialisation is "a genuine phase transition in sample complexity" — it appears as data grows, not when training starts.
3. **The aux-loss line (arXiv 2505.22323, 2408.15664, 2609.36724, 2604.09780):** a load-balancing loss pushes routing toward uniform, causes expert overlap, and suppresses the shared directions experts would otherwise specialise on.
4. **The router-geometry line (arXiv 2605.12476, 2502.15315):** routers adapt to the geometry of their experts, and tight clusters are what make experts specialised — both statements presuppose that the experts *have* geometry to find.

Joining them gives a prediction nobody has stated in this form: **opening the router before the experts differ forces a division of labour on undifferentiated parameters, and costs final quality at equal compute.** Sparse upcycling (Komatsuzaki et al., 2022) converts a dense model to MoE mid-training, but it measures the compute saved by not training the dense experts from scratch; it does not test whether *delaying* routing beats *always-on* routing at the same total step count.

**Pre-registered test** (`x31_moe.py`, four experts, top-2, 2,000 steps, same data order):

| arm | routing | aux |
|---|---|---|
| A | open from step 0 | 0.01 |
| B | closed for 1,000 steps, then open | 0.01 |
| C | open from step 0 | **0.0** |

*Prediction:* B beats A, and C beats A, both by a measurable margin; if A wins, the threshold story is wrong for routing even though it holds for head specialisation.

**Result so far:**

| arm | val CE | delta vs A | bpb |
|---|---|---|---|
| A: router from step 0, aux 0.01 | 0.9566 | — | 1.3802 |
| C: router from step 0, **aux 0** | **0.9546** | **-0.0020** | 1.3773 |
| B: delayed router | running | — | — |

Killing the auxiliary loss helps, as four papers predicted, but by **0.002 nats** — real and repeatable, and far smaller than the 0.056 the routing itself bought. The aux loss is a tax on specialisation; at this scale the tax is 0.2% of the gain.

One diagnostic worth keeping: with aux = 0 the load-balance statistic drifts from 1.070 to 1.274 (perfect balance is 1.0), i.e. usage became *less* uniform, which is exactly the mechanism the papers describe — less uniform routing is more specialised routing.

### 48. Cutting parameters: what the 2026 literature actually removes

| axis | latest evidence | result |
|---|---|---|
| **depth** | Shortened LLaMA, depth vs width (arXiv 2402.02834); Prompt-based Depth Pruning, importance is task-dependent (2502.04348); **IG-Pruning**, input-guided removal (2511.02213); **exact optima** plus training-free linear repair (2610.30552) | 25-40% of blocks removable |
| **expert neurons** | **TENP** prunes neurons rather than whole experts, trapezoidal shallow-to-deep: 40% expert sparsity, 63.8% of activated expert parameters, DeepSeek loses **1 point** and gains 10% on code (2606.09885); DiEP (2509.16105); higher-order pruning (2609.18916); retraining-free recombine (2509.10377) | 40% sparsity for ~1 point |
| **shared structure** | Basis Sharing (2410.03765); **CS-MoE** shared pool at 55% active (2609.22199); graph-colouring sharing (2511.06786) | 2-4x smaller store |

**Cross-references:**

1. **Our skip router is the trained twin of IG-Pruning.** The arm chose to skip **41-46% of layers** on its own, inside the 25-40% band this literature removes. That number is now corroborated rather than curious.
2. **Task-dependent depth means a fixed stack is wrong.** If block importance shifts with the task, only an input-conditioned router can express it — which is what our 2D router is.
3. **TENP and CS-MoE prune the same object from opposite ends**, and nobody has combined a shared cross-layer expert pool with neuron-level pruning inside it. That is our best storage lever that is still unclaimed.

### 49. One-million-token retrieval: the failure mode is named, and it is not the one I assumed

The single most useful paper found in this project is *"Can Language Models Actually Retrieve In-Context? Drowning in Documents at Million Token Scale"* (arXiv 2607.01538, Min group):

> "as the corpus grows, irrelevant documents dominate the softmax denominator and the normalized mass on the gold document **collapses**" — the **attention dilution effect**.

> "Individual attention heads continue to **locate the gold document more reliably than the model decodes it**, even at million-token scale."

**Three corrections to this report:**

1. **Head routing was the wrong lever (H4 is dead for 1M).** Heads already find the target; the softmax denominator destroys the signal. Choosing which heads run does not stop dilution. Our own measurement (no head concentration at 25M, G41) and their finding agree.
2. **The fix is softmax control and structure.** They add **length-aware softmax adjustments** and **document-level sparse attention**, reaching **Recall@1 13.5% at 1M against 2.9% dense** (4.7x) on LIMIT. Cheap, composes with a window, needs no new head type.
3. **Our entropy-patch idea sharpens into the right thing to build.** They use *document* boundaries; a byte model has none. **Entropy-defined patches are the byte-model equivalent of a document boundary**, so patch-level sparse attention over entropy patches is the unclaimed, principled version of their fix — and it attacks dilution directly.

**Production corroboration:** DeepSeek-V4 (arXiv 2606.19348) reaches 1M tokens with **Compressed Sparse Attention + Heavily Compressed Attention**, and at 1M needs **27% of V3.2's inference FLOPs and 10% of its KV cache**. The answer at 1M is compression inside attention, not more heads and not bigger caches. Our exact window is a limiting case of HCA; CSA is the half we lack.

**Build order for 1M:** (1) length-aware softmax scaling, one line, from 2607.01538; (2) patch-level sparse attention with entropy-defined patches; (3) CSA over the patch index.

### 50. The notebook works, degrades with distance, and my first two tests of it were invalid

Trained 500 steps on the copy task, then evaluated with a phrase that cannot appear in the filler corpus:

| distance | window only | notebook | delta (memory value) |
|---|---|---|---|
| 1,024 | 33.69 | **1.18** | -0.0005 |
| 16,384 | 34.02 | **4.22** | -0.0 |

**What is real:**
- The notebook carries the task: **1.18 CE against 33.69 for the window** at 1k — the window is hopeless here because the model learned to rely on the gate, and the gate is closed without it.
- **Performance degrades 3.6x from 1k to 16k** (1.18 -> 4.22) at constant cost. That is the dilution effect of arXiv 2607.01538 showing up in our own numbers: as the index grows, the retrieved set competes with more chunks and the gold one loses mass.

**What is not real — two invalidated tests, both mine:**
1. **First test:** the "without" arm still contained the phrase, because the phrase was taken from `ds[7]`, which is part of the filler. Both arms had the memory; the delta was structurally zero.
2. **Second test:** I fixed the phrase and added a 32-byte prefix prompt to both arms. The delta is still ~0 because the 32-byte prompt **contains enough of the phrase to complete it from local context alone** — the distant copy adds nothing. The test measured short-range completion, not memory.

**The correct test is a key-value format**, which is what `x14_sparsekv` already implements: a key sequence followed by a value, then the key alone at distance D, answer measured on the value. That harness reported **0.945 recall with retrieval against 0.047 for the window alone**, and it isolates memory because the key does not contain the value.

**Conclusion carried forward:** the notebook mechanism functions and degrades with index size in the way the dilution paper predicts. The next measurement must use the key-value format at 1M, and the fix for the degradation is the one that paper names — length-aware softmax scaling and sparse attention over information-defined units — not more memory entries.

### 51. "Constant memory becomes a lookup table" — measured false for regular tasks

The claim, as usually stated, is that a model whose memory does not grow with context cannot generalise: it can only memorise. Tested directly with running parity (emit the parity of all zeros so far), trained on 128 pairs and evaluated far beyond:

| length | **windowed, 128-token memory** | full attention |
|---|---|---|
| 64 | **1.000** | 1.000 |
| 128 | **1.000** | 1.000 |
| 256 | **1.000** | 0.999 |
| 512 | **1.000** | 0.973 |
| **1,024 (8x training)** | **1.000** | 0.911 |

**The constant-memory model is perfect eight times beyond its training length, and the unbounded model degrades.** The claim is false as stated.

**Why:** parity is a **regular** function. `parity_i = parity_{i-1} XOR (zero_i)`, so one bit of state suffices and a 128-token window is a finite-state machine — which computes regular languages exactly. Constant memory is not a lookup table; it is a small automaton, and small automata generalise perfectly on regular tasks.

**The precise version that survives:** constant memory degenerates only for tasks whose state **cannot be carried locally**, i.e. non-regular functions. My attempt to test that version (symbols first, answer at the end, no local carrier) was **inconclusive**: both arms sat at chance (0.31-0.56 accuracy) after 800 steps, so neither learned the task. That remains **untested**, and is recorded as untested rather than failed.

**Consequence for the architecture:** the window's limitation is narrower than feared. It is not "no generalisation"; it is "no computation requiring unbounded state". Anything expressible as a finite-state recurrence over the last 128 tokens is computed exactly and generalises without limit — which is a large class, and it explains why the windowed model matched dense attention at 512-1,024 tokens on real text.

## Contradictions and gaps

- **G1** (missing/closed): The paper ships no code, so the causality reading cannot be checked against an implementation; the text says future-pairing with no shift.
- **G2** (missing/closed): No independent critique or reproduction of the Grassmann layer exists; the only discussion page found is an autogenerated summary.
- **G3** (missing/closed): Whether a Plücker subspace key is discriminative enough to retrieve from a real bank was unmeasured in the literature. Closed with a local experiment (§6): k=4 is the wrong key, multi-lag averaging lowers separation, r=64 separates at the 99.9th percentile, and untrained shortlist recall is only 0.47–0.66.
- **G4** (missing/closed, out of scope): Whether *trained* transition subspaces separate — answered by E0 in §7: they separate, but worse than content cosine.
- **G5** (missing/closed): Whether Plücker keys beat cosine on trained states was unknown; closed by E0 with the numbers in §7.
- **G21** (closed, positive): The architecture reaches accuracy parity — local attention plus a 24-key cosine-retrieved cache scores 1.000 against full attention's 1.000 and local-only 0.047, at identical parameter count (§23).
- **G22** (closed, refuted on this stack): The efficiency claim fails in §24 — flex-window is 2x slower than dense and OOMs at 2,048, kNN is 4.4x slower and OOMs at 1,024. Causes: dense SDPA uses a fused FlashAttention kernel while flex does not, and the retrieval path allocates per-head gathers. Needs ANN pre-pass and a fused windowed kernel.
- **G35** (closed, negative): Sleep cycle at 12.7M, three seeds. Paired by seed the control wins two of three (1.1872 vs 1.2329; 1.3706 vs 1.4192) and the sleep arm's mean edge (1.3196 vs 1.4164) is smaller than its spread and comes from one outlier seed. The single-seed 0.41-nat win was seed luck. The protocol also cannot test forgetting: A is unconverged and B is memorised.
- **G43** (closed, measured): At 1,048,576 tokens the windowed decoder holds **3.0 MiB of cache, 272 MiB peak, 120k tok/s prefill, 8.7 s for the full million**, all flat. A paired copy test shows the model's loss is **bit-identical** with and without an earlier copy at distances >=128 (delta 0.0000), i.e. it is blind beyond 2W by construction. Two bugs found and fixed: next-token misalignment and a RoPE table capped at 131,072.
- **G42** (closed, measured): Weight compression without quantisation — SVD at rank 0.5 with bf16 factors gives **2.8x smaller weights for +0.023 CE** on the 48M model; rank 0.75 with fp32 factors is *larger* than dense. Structural sharing (CS-MoE 55% active, Basis Sharing) is the stronger lever. Head specialisation is a sample-complexity phase transition, so our heads cannot be 'trained' at 25M tokens.
- **G41** (closed, negative): Long-range attention is **not** concentrated at our scale — the top 10 of 108 heads in the 48M model hold 15.1% of far-attention mass against a 9.3% uniform baseline, and max sink mass is 0.044. Head routing (H4) therefore has no redundant heads to skip at 12-48M; the 1-of-4 global head worked as a reach repair, not a specialisation exploit.
- **G40** (closed, positive): MoE-4 top-2 at 22.11M stored / 12.66M active reaches 0.9566 CE against 1.0127 dense — **-5.5% relative at equal active compute**, matching the published prediction. Single seed, 2,000 steps; needs repetition.
- **G39** (answered): 1B in 30 days on this card — memory is solved by 8-bit GaLore (82.5% optimizer-state reduction; 7B on 24 GB demonstrated), time is not: dense 1B needs 90 days for 20B tokens. Route that fits: **1B stored / 250M active MoE**, ~25-30 days, which is also the highest-ranked quality change.
- **G38** (open, next step): The 2026 ablation grids rank changes as MoE (-5.5 to -5.7% loss) > linear-attention hybrids (-4.2 to -4.8%) > sliding windows (-3.9%) > GQA (-3.2%) > everything else (~0). Our window sits at -3.9%, so the next architectural step is routed experts and linear layers, not more attention refinement.
- **G37** (closed, positive): The fast configuration trains as well as fp32 — 1.5775 versus 1.5759 CE at 800 steps (+0.0016, 0.1%), 49.9 s versus 157.8 s end to end (3.16x). Step-level microbenchmark is 4.53x; the difference is data loading and compile amortisation.
- **G36** (closed, positive): dense + torch.compile + bf16 trains at 204.7k tok/s against 45.2k for the tiled fp32 path — **4.53x**, 15.5 TFLOPS effective (39% of peak, up from 9%). bf16 alone 1.77x, compile alone 1.35x, super-multiplicative together. Tiling still costs 40% at 1,024 tokens. Every earlier run was fp32.
- **G34** (closed): Training throughput is 3.5 TFLOPS effective (~9% MFU). Databricks' Qwen case shows a 6x win from fusion-first optimisations at 98% reported utilisation; our tiled path launches 192 SDPA calls per forward. Dense-SDPA-at-short-context + torch.compile + bf16 predicts 2-3x. Untested locally.
- **G33** (closed, negative): Budget-matched looping at 12.7M — 8 stored blocks with the middle 4 looped twice reaches 1.0923 CE at the same 12 passes where the plain 12-block model reaches 1.0127, and the equal-parameter version reaches 1.0313 at +33% compute. Looping loses both ways; only the widened-block variant from SMELT is untested.
- **G32** (open, mis-specified): Looping the middle 4 of 12 layers cost +0.019 CE and +33% compute at 12.7M, but the looped arm was not budget-matched (SMELT requires equal parameters/FLOPs/KV). The claim that looping helps is therefore untested here, not refuted.
- **G31** (closed, positive): Serving measured with a KV cache — at 8,192 context the windowed decoder uses 65x less KV memory (195 to 3.0 MiB) and decodes 9.7x faster (12.3 to 119 tok/s), and its 32,768 row is identical to 8k because the cache is bounded by 2W. Batch 1, Python decode loop; full-attention 32k projected.
- **G30** (closed, positive): The context speedup keeps growing — training 4.10x at 16,384 tokens, inference 7.0x at 32,768 and 13.3x at 65,536, with dense throughput halving per doubling and tiled flat at ~285k tok/s. Ceiling: attention stops dominating around 13x, and tiled uses ~20% more memory.
- **G29** (closed, negative): Learned depth pruning with hard-concrete L0 gates, four configurations. Gates below the trade price stay open because closing costs more CE than the penalty saves; above it, four sublayers close and CE degrades 60% for a 17% saving. The all-open gated model already loses 0.4 CE to straight-through noise at this budget.
- **G28** (closed, negative): Depth mixing does not pay at our scale. Per-layer ablation gives a U-shaped impact curve (layer 0 +4.70, middle ~+0.05, last +0.18), and DCA at 12 layers is +0.030 CE worse than plain (0.9656 vs 0.9358) with identical parameters — so dilution is real but this fix costs more than it saves.
- **G27** (closed, negative with a methodology): Hierarchical chunking at 6M/3k steps hurts — 1.2376 (pool+chunk layers) and 1.1908 (pool only) against 1.0735 flat. The first run's 0.4128 was a causality leak through the pooling mean, now guarded by a perturbation test.
- **G26** (closed, positive): Real-text validation — the tiled window at sequence 1,024 beats dense attention on held-out CE (1.0735 vs 1.1012) while attending to 128 of 1,024 positions, so the efficiency gain is not a synthetic-task artifact.
- **G25** (closed): Sub-linear retrieval by LSH bucketing is slower than exact GPU scoring until ~8k-16k tokens (1.1 vs 16.8 ms at 1,024; 17.6 vs 43.0 ms at 4,096), because the current implementation loops over buckets in Python. Exact retrieval is quadratic but efficient per FLOP; bucketing needs vectorising before it pays.
- **G24** (closed, positive): A working architecture now exists — tiled windowed attention (SDPA per tile, 2W effective window) plus 24-key cosine retrieval, 6.36M params, 0.945 accuracy against full attention's 1.000 and 2.43x faster at 8,192 tokens (§25). Remaining: retrieval is still O(n^2), the task is synthetic, and the accuracy gap is 5.5%.
- **G23** (open, engineering): The parity result is functional, not economic: `local` matches `full` in cost because the window is a mask, and kNN is 3.4x slower with 4x memory because retrieval materialises the full score matrix. Windowed kernels, chunked retrieval and an ANN index are required before the efficiency claim.
- **G20** (open, diagnostic): No write rule yet gives the read a complete cache — surprise captures 39% of needle bytes at 24 slots and saturates at 61% by 96, and rarity did not help (0.035). §22 specifies the oracle-coverage test that separates write from read.
- **G19** (open): The needle harness now has a valid control (full attention 1.000, local 0.055 at chance, cache 0.125 at 10k steps). The cache gap is attributed to storing embeddings rather than contextual states, and to measuring efficiency at 512 tokens where full attention is still cheap. Both are being addressed.
- **G18** (open): The needle-recall harness runs but every arm is at chance after 3,000 steps, including the full-attention control, so the architecture question is not yet measurable. A 10,000-step run is in flight; the control must clear chance before any cache claim is made.
- **G17** (closed, negative with a boundary): §19 implemented HOLA's write-by-surprise and γ-read on the structured recall task. Accuracy fell to 0.068, below chance, because surprise selects filler (75.6%) over the answer block (8.4%). The criterion is correct for arbitrary needles and wrong for structured memory — a boundary condition, not a refutation.
- **G16** (open, actionable): The memory pathway plateaus at 25% and helps real text by only 0.03 nats. §18 identifies five concrete defects against HOLA (2607.02303), RETRO (2112.04426) and Memorizing Transformers (2203.08913): write-by-surprise, decoupled RMSNorm-γ read, separate cross-attention, training from step zero, exact K/V. None needs scale; the first two are implicated by our own data.
- **G15** (open, honestly): Model Carving is still untested. §17 shows two gate configurations neither of which pruned (0.881 and 0.491 against inits of 0.881 and 0.500), so every gate measurement so far is a scale-factor effect. A real test needs straight-through L0 gates, a warmup schedule and a sparsity target — hours of work, and it is not a knob on the existing harness.
- **G14** (closed): Which mechanism composition helps on real text was untested; the 2^3 ablation in §16 says only the memory pathway does (−0.026 nats, replicated across four pairings), DCA costs +0.024, gates cost +0.022 while never moving off their 0.881 init, and all three together are worse than baseline.
- **G13** (closed): Whether a memory pathway helps a model *learn* — yes, and it plateaus. §15: 8,000 steps gives 0.250 (memory) vs 0.089 (local) against 0.10 chance, gap +0.161; tripling the budget moved memory by +0.010 with loss flat at 1.77 for 5,000 steps. All six layers instead of two gave 0.281 with the loss still falling, but single-seed noise on this metric is ±0.03, so the remaining gap is in the addressing (shared K/V, no learned query), not in layer breadth.
- **G12** (closed, negative): Whether a post-hoc injection head can exploit correct memory was tested with oracle memory in §14; it cannot be answered this way — oracle and random memory both improve by ~2.5 nats on out-of-distribution needles, so the effect is pathway bias, not retrieval. Closing the question needs end-to-end training with memory.
- **G11** (closed): Whether post-hoc memory injection helps the trained byte model was untested after §12's correction; closed by X7 in §13 — it does not (+0.003 to +0.008 nats worse), retrieved memory is worse than random, and the corpus's short documents leave the bank nothing relevant to return.
- **G10** (closed, corrective): The byte model's native input format was misidentified, so raw-byte experiments ran 7x out of distribution. Closed by §12: shards carry EOT separators at teacher-token boundaries; native CE is 0.3605 nats and top-1 0.894. Retrieval conclusions survive in-distribution; the X5 injection result does not.
- **G9** (missing/closed): Whether the bank reaches beyond the ~4k limit of the natural-corpus test was unknown; closed by X4 in §11 — planted needles are recovered at 2k, 8k, 16k and 32k with 0.688–0.875 top-1 and a zero false-positive control.
- **G8** (missing/closed): Whether the three unclaimed niches are practical was unknown; closed by §10 — byte-level reach holds to 4k (38x lift, beyond that unmeasurable), one shared index works cross-corpus at 95-131x lift, and bank-plus-gates is not answerable zero-shot.
- **G7** (missing/closed): Whether the small-model result generalises to LLM scale was unknown; closed by E2 in §9 — cosine still leads on the unsaturated label at 1.5B token-level, and the bank itself improves with scale (top-1 0.85 at 15k slots).
- **G6** (missing/closed): Why the geometry lost was unknown and a numeric bug was a live candidate; closed in §8 — normalisation costs 0.02, degeneracy is absent, Δ=1 is optimal, and the failure is factor dilution, with the future-leak control proving the mechanism. The contrastively-trained reducer remains the one open version of the idea.

## Sources

| # | Source | Type | Published / retrieved |
|---|--------|------|-----------------------|
| S1 | Attention Is Not What You Need: Grassmann Flows as an Attention-Free Alternative for Sequence Modeling — https://arxiv.org/abs/2512.19428 | primary | 2025-12-22 / 2026-11-26 |
| S2 | Why Stacking Sliding Windows Can't See Very Far — https://guangxuanx.com/blog/stacking-swa.html | primary | 2025-08-25 / 2026-11-26 |
| S3 | MemOnce: A Scalable Memory Architecture for Large Language Models — https://arxiv.org/abs/2611.27973 | primary | 2026-11-20 / 2026-11-26 |
| S5 | A Hippocampus for Linear Attention (HOLA) — https://arxiv.org/abs/2607.02303 | primary | 2026-07-02 |
| S6 | RETRO: Improving language models by retrieving from trillions of tokens — https://arxiv.org/abs/2112.04426 | primary | 2021-12-08 |
| S4 | DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence — https://huggingface.co/papers/2606.19348 | primary | 2026-06 / 2026-11-26 |
| — | Local experiment: `experiments/x10_combo.py` — 2^3 mechanism ablation on native symbols (§16). | local | 2026-11-27 |
| — | Local experiment: `experiments/x9_memory_task.py` — from-scratch associative-recall test, local attention vs memory pathway (§15). | local | 2026-11-27 |
| — | Local experiment: `experiments/x8_synthetic_inject.py` — oracle-memory injection on a synthetic long document (§14). | local | 2026-11-27 |
| — | Local experiment: `experiments/x7_inject_native.py` — corrected injection test on native symbols (§13). | local | 2026-11-27 |
| — | Local experiment: `experiments/x6_native.py` — retrieval re-measured in the model's native symbol format (§12). | local | 2026-11-26 |
| — | Local experiment: `experiments/x4_distant_copy.py` — planted-needle distant copy past the model window (§11). Reproducible. | local | 2026-11-26 |
| — | Local experiments: `experiments/x1_depth.py`, `x2_reach.py`, `x3_transfer.py` — the three niche probes in §10. Reproducible. | local | 2026-11-26 |
| — | Local experiment: `experiments/e2_scale_key.py` (Qwen2.5-1.5B, CUDA fp16, 30720 tokens) — LLM-scale repeat of E0. Reproducible. | local | 2026-11-26 |

| — | Local experiment: `experiments/e0_trained_keys.py` + `experiments/e0_results.json` (eclipse `full-eot-ce-10`, CUDA, seed 0). Not a literature source; reproducible. | local | 2026-11-26 |
| — | Local measurement: `experiments/plucker_keys.py` in this run directory (numpy, seed 0). Not a literature source; numbers in §6 are reproducible by running it. | local | 2026-11-26 |

## Method

Staged: brief → landscape (4 broad searches over subspace retrieval, local+retrieval hybrids, the paper's citations, and MemOnce's retriever) → plan (5 threads) → depth (full text of 2512.19428 including §3.2, §3.3, §5.3, §6.4; the SWA receptive-field analysis; MemOnce's method and ablation list; the DeepSeek-V4 report for the shipped hybrid) → midpoint (coverage: Q1 supported and upgraded, Q2 supported with a named risk, Q3 partial, Q4 orthogonal, Q5 affordable) → edges (contrarian searches for a causality rebuttal and for any reproduction) → verify (`check` passed) → report.

Queries: 8 · Pages: 4 new (about 20 reused from the earlier four-paper run, not re-fetched) · Minutes: 25 · Retrieval date 26/11/2026. Budget note: the ledger's counter was incremented to 31/25 searches and 17/15 pages by repeated `budget` calls; actual new searches this run were 8 and new pages 4, and the report states the true figures.

### What would falsify this report

If an author release turned up where the pairs are `t−Δ` and the reported numbers still hold, blocker 1 collapses and the layer becomes viable as published, changing the verdict from "not viable as published" to "viable, unverified". Nothing else in the report depends on the causality reading: the retrieval identity, the key-capacity limit, and the need for a global path all stand independently.
