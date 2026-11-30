# Literature: the index handoff, and what six papers say about it

Written 29/11/26. Read the full texts, not the abstracts: every number below
comes from the paper's own section or table, cited inline. Extraction was
`arxiv.org/html/<id>v1` saved to `/tmp/arx/<id>.txt`.

This note answers one question: **the slow path retrieves the right entry and
the model still cannot use it. Which published mechanism replaces the part that
breaks?**

---

## 1. The failure, as measured here

`loom/v6.py:184-202` is the whole handoff. Four separate defects live in it:

| # | stage | what it does today | why it loses the byte |
|---|---|---|---|
| 1 | payload | `tanh(mean over TILE)` written into the 8-gram table | an average carries no byte identity — `cat` and `car` collapse to one vector |
| 2 | read | one `nn.Linear(d,d)` + `tanh` (`loom/v2.py:252-253`) | one fixed linear map, applied to the embedding, before any computation |
| 3 | gate | `sigmoid(idx_gate(raw))` | input-dependent only — the model cannot ask "does the table actually have an entry for these 8 bytes?" |
| 4 | injection | added before layer 0 | the index signal enters before the model knows what it is looking for |

### Arm results

Needle probe: plant a fact at distance *d*, ask for it, measure ΔCE against the
same model with the index replaced by its own gist fallback. 17 probes per
distance, control = `p1w4032full2.pt`.

| arm | change vs control | params | ≤512 B | 1 kB | 2 kB | 3 kB |
|---|---|---|---|---|---|---|
| gist (control) | — | 12,286,996 | +0.000 | −0.145 | −0.179 | −0.102 |
| `state` | read after block 2, gated on the hidden state | 12,353,046 | +0.000 | **−0.065** | **−0.078** | **−0.070** |
| `byte` | table stores the byte, mixed at output logits | 12,303,605 | **+1.836** | **+2.017** | **+1.805** | **+1.662** |
| `statebyte` | both of the above | 12,369,655 | **+1.737** | **+1.911** | **+1.819** | **+1.647** |

Positive = log p is *higher* with the index than without. The sign flips: `state`
halves the harm, `byte` turns it into a gain (SE 0.54–0.69, 17/17 probes move,
max|Δlogit| 29–32). `statebyte` lands within noise of `byte` (SE 0.61–0.69), so
the state gate adds nothing once the payload is the byte itself: the payload was
the whole problem, and the read/gate refinements are decoration on top of it.

Plain val CE over the same 20-minute budget from the same checkpoint:

| arm | val_ce | steps at stop |
|---|---|---|
| gist (control) | 0.4046 | 720 |
| `state` | 0.4032 | 729 |
| `byte` | **0.3769** | 703 |
| `statebyte` | 0.3807 | 648 |

0.028 nats for 16.6K extra params, with fewer steps than either rival. Adding the
state gate on top costs 0.0038 nats for 66K more params, on 55 fewer steps —
inside the range where the parameter count alone would explain it, but certainly
not an improvement.

### The split that decides it: retrieval, not dependency

A uniform probe delta would mean the model merely leans on the store. So
`/tmp/eval_far.py` scores real val positions with the store on and off and
splits them by whether the 8-gram context actually occurred earlier in the
window. `delta = CE_on − CE_off`, so **negative = the store earns its keep**.
3 windows, 12,285 positions, offset 6 MB.

| arm | near (≤128 B) | far (128 B–3 kB) | older (>3 kB) | none (no match) | overall |
|---|---|---|---|---|---|
| gist (control) | +0.0040 | +0.0153 | +0.0096 | +0.0020 | +0.0036 |
| `state` | +0.0076 | +0.0312 | +0.0013 | +0.0025 | +0.0060 |
| `byte` | **−1.0261** | **−1.5593** | **−1.3322** | **0.0000** | **−0.2126** |

Three things fall out of this table, and they are the strongest result so far:

1. **Only the byte handoff transmits anything.** gist and state are flat around
   zero at every distance and even slightly harmful. Their payload is
   `tanh(mean over TILE)`, and an average is not an address.
2. **The gain grows with distance**: −1.03 nearby, −1.56 at 128 B–3 kB. That is
   the signature of context attention cannot reach, not of a shortcut.
3. **`none` is exactly 0.0000.** Where no entry exists the store changes not a
   single logit, so the model is not using it as a prior. It is inert, not
   load-bearing.

Control CE at the near bin: 2.5879 (gist) and 2.6076 (state) against 1.5950
(byte). The byte store does not perturb the copy, it resolves it.

Rerun on 12 windows (49,140 positions) reproduces it within noise: near
−1.0423 (n=1,588), far −1.5410 (n=6,487), older −1.4010 (n=130), none +0.0000
(n=40,851), overall −0.2408. Per-window means: −0.2408 ± 0.0103 (SD 0.0358,
range −0.292 to −0.175, all twelve negative). Not a single-slice artifact.

### Retrieval is not the problem

`/tmp/handoff_oracle.py` — pure lookup, no model, 0.6 s:

| distance | 8-gram finds an entry | stored byte == target byte |
|---|---|---|
| ≤2 kB | 100% | 94.1% |
| 3 kB | 100% | 88.2% |

Retrieval is intact at 3 kB. Everything lost is in the handoff.

### Training does not heal it

Second time point on the same checkpoint (+720 steps, val_ce 0.4952 → 0.4046)
made the delta *worse*: −0.111 → −0.145 at 1 kB. Stable-wrong, not
under-trained.

### The ceiling of a dense store (MVP, CPU only)

`/tmp/mvp_notebook.py`, `/tmp/mvp_notebook2.py`, `/tmp/mvp_cap.py` implement the
Kathleen mechanism directly — fixed unit-modulus keys, HRR binding in FFT space,
one-hot values, argmax read — and ask how much it can hold at d=256 before
cross-talk wins. Stored items, top-1 over 256:

| stored items | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|
| top-1, d=256 | 0.88 | 0.50 | 0.22 | 0.09 | 0.04 |

Identical to within 0.06 for 1-, 4- and 8-gram composite keys, so the key
construction is not the limit; dimensionality is. A 3 kB window offers ~3000
candidate writes, which is two orders of magnitude past what this store holds.

Two attempted repairs fail:

- **Sparse key spectra** (only *m* of *D* frequencies nonzero, m ∈ {64, 16, 8}):
  0.0 everywhere, worse than dense. Random sparse keys are not mutually
  orthogonal, so sparsity trades signal for collisions.
- **Gating** works only when it is aggressive: 1-in-64 positions stored (48
  items) recovers 0.71, 1-in-16 (192 items) gives 0.10.

Write mechanics do behave as FwPKM predicts:

| update | overwrite correct | unrelated keys retained |
|---|---|---|
| accumulate | 0.135 | 0.12 |
| delta rule, one step | **1.000** | 0.05 |

One step rewrites exactly, and with unit-modulus keys the same step decays
everything else — the erase-equals-global-decay degeneracy, which is precisely
why Kathleen's gate is load-bearing rather than convenient.

**Consequence for the design: the slow path stays a table.** A dense
differentiable store cannot replace an exact 8-gram index at 3 kB; the table's
advantage is structural, not learned. The open problem is the handoff, and the
`byte` arm is the first handoff that carries information.

---

## 2. The six papers, at a glance

| paper | arXiv | date | mechanism, one line | reported numbers |
|---|---|---|---|---|
| Copy-Paste Language Models | 2610.19247 | 13/10/26 | pointer over context positions, gated by a `<copy>` token, with a learnable sink | 0.5–1.5 PPL at 1.7B; 34–38% EM at 500 distractors through the copy cache alone |
| Kathleen Remembers | 2608.30376 | 31/08/26 | HRR notebook: fixed random byte keys, local write gate, raw read, write-triggered forget | 91.2% zero-shot at 2048 vs 0.0% for attention; 25K params |
| Fast-weight PKM | 2601.00671 | 02/01/26 | key/value matrices updated by a chunk-level MSE gradient step inside the forward pass | one-step exact rewrite at lr 1.0; kills "memory collapse" with a marginal-entropy loss |
| Gated DeltaNet-2 | 2605.22791 | 21/05/26 | decoupled erase and write, channel-wise gates | erase stops being non-expansive |
| Stable GDN-2 | 2611.34051 | 25/11/26 | bounds that instability | spectral norm > 1 unless erase gate ∥ key; unbounded state after one write |
| Infini-gram / mini | 2401.17377, 2506.12229 | 24 / 25 | suffix array / FM-index backoff to the longest matching suffix | 1.8T tokens; FM-index 0.44× the corpus, 46 TB indexed on one CPU node |

---

## 3. Per paper

### 3.1 Copy-Paste LMs (2610.19247) — the pointer

Mechanism (§2.2), and it is not what the Loom does:

1. Query/key **over context positions**, dimension *d* (Eq. 2).
2. Marginalise positions into a token distribution over the tokens that
   actually appear in the context (Eq. 3).
3. Gate = the probability the **LM head** gives a dedicated `<copy>` token
   (Eq. 4) — not a separate sigmoid.
4. A learnable **sink key** inside the copy softmax lets the head bail back to
   the LM head when no position fits (Eq. 6).
5. Mixture (Eq. 7). Trained end-to-end on plain next-token CE. **No auxiliary
   loss, no copy supervision.**

Numbers: 135M–1.7B, up to 200B tokens, full-attention / sliding-window / hybrid
/ GDN backbones. 1–1.5 PPL better on FinePDFs at 1.7B (Fig. 1). +1–5 accuracy
points after SFT (§3.2). Cache overhead +2% (full attention), +8% (hybrid);
decoding <2% slower (§3.4, App. B).

HotpotQA, documents *hidden* from the backbone (§3.4): the copy keys alone keep
90–97% of accuracy at 5 distractors and reach 34–38% EM at 500 distractors,
with a 50× smaller cache than a full model. A last-layer-KV control with twice
the CP cache stays at 14% EM.

**Table 8** (135M, 20B tokens, seed 42; val / FinePDFs@2k; seed SD 0.015–0.037):

| output mechanism | Full val | SW-256 val | Full PDF | SW PDF |
|---|---|---|---|---|
| vanilla | 16.34 | 16.88 | 14.25 | 16.52 |
| sigmoid gate (pointer-generator) | 15.94 | 16.20 | 13.39 | 14.25 |
| shared softmax (CopyNet) | 15.88 | 16.09 | 13.32 | 13.82 |
| `<copy>` gate, no sink | 15.87 | 16.10 | 13.32 | 14.13 |
| `<copy>` gate + sink (theirs) | **15.85** | **16.02** | **13.31** | **13.82** |

Two things follow. First, the gate form barely matters — the sigmoid gate is
0.09 PPL behind on full attention and tied on FinePDFs; the authors say
explicitly that the `<copy>` gate and sink are used "for convenience rather
than performance". Second, **having a pointer at all is worth ~0.5 PPL and the
variants are within 1–2 seed SDs of each other.** Do not spend effort on the
gate.

Why it works, per §4.1: the LM head's backward pass keeps <1% of the logit
gradient norm (99%+ is lost); CP head keys are `n×d` instead of `V×d`, so their
pathway conserves up to 85% of the gradient norm at early positions. SpamLang:
vanilla drops to 34% accuracy at a 512k vocabulary, CPLM solves it at every
vocabulary size.

**The caveat that matters here (Appendix H).** Two ablations undercut the
transfer: blocking gradients from the CP head to the backbone removes most of
the benefit, and **"we also pretrain byte-level language models, for which the
softmax bottleneck is not active (*V=d*); we find that byte-level CPLMs do not
improve on vanilla counterparts."** Loom is byte-level at *d*=256, so *V≈d*
and the bottleneck story does not apply. The pointer's *mechanism* is still a
candidate fix for our lossy handoff, but the paper's own headline rationale
does not carry over. Treat 2610.19247 as a design source, not as evidence that
a pointer head will help Loom.

### 3.2 Kathleen Remembers (2608.30376) — the notebook

The closest published model to Loom: byte-level, ~200K parameters, same three
clock idea (reverb bank = the fast/medium integrators), and it solves
length-invariant one-shot recall with 25K parameters of memory.

Mechanism (§2.2): one holographic store per model, circular-convolution binding
in FFT space. Write at every position with a *fixed random unit key per byte*
(buffers, not parameters) and a learned forget rate; read by unbinding and
multiplying by a learned scalar, **raw, without normalising**; a learned write
gate computed from a **byte-local causal window**.

Every design choice is a survivor of a measured failure (§2.3), and three of
them map straight onto Loom's four defects:

- **Fixed content keys, not learned projections of the hidden state.** Learned
  state-keys inherit the state's length dependence; fixed content keys are
  length-blind by construction (their Round 6, after Rounds 1–5 showed the
  learned-key variant fails zero-shot).
- **A byte-local write gate, not a gate from the hidden state.** A gate read
  from the hidden state sags with length (0.49 at the needle → 0.11 at 2048,
  Round 8 autopsy). A byte-local gate cannot sag. Its window must span the
  needle: an 8-byte window never trains at all (Rounds 7–8); the fix is
  **width, not optimisation**.
- **A raw self-gating read, not an L2-normalised read with a learned gate.**
  Normalising lifts empty-memory noise to unit norm at every position, training
  then shrinks the output scale, and real hits get muted along with the noise
  (their oracle arm capped at 55–65% for exactly this reason).
- **Write-triggered forgetting, not time decay.** With unitary keys the
  delta rule's targeted erase is algebraically identical to global decay, so
  the honest option is the cheap one.
- **Variable-length training cures the trunk.** A trunk trained at one fixed
  length learns readout weights tuned to integrator values that sit elsewhere
  at another length: memory-only counterfactual 90% at 2048 while the full
  model scored 0.5%.

Table 1 (identical trunks, identical budget):

| arm | params | far bin @512 | zero-shot @2048 |
|---|---|---|---|
| trunk (reverb) only | 195K | 3.8% | 0.0% |
| trunk + attention head | 211K | 100% | **0.0%** |
| trunk + notebook, oracle write mask | 195K | 91.2% | **92.1%** |
| trunk + notebook, learned local gates (s42) | 212K | 81.9% | 81.1% |
| trunk + notebook, learned local gates (s43) | 212K | 80.2% | 81.1% |

The attention twin is the honest mirror: perfect inside its training length,
zero beyond it. The notebook is flat across lengths.

§7 ladder (8 MB → 512 MB): the bare trunk's repeat gain is **negative on every
rung** — "long-range exact recall does not emerge from data scale in this
family; it must be built in." The notebook's gain rises monotonically with
data at zero-to-negative overall cost.

§6 negative result: the same recipe attached at *word* level is largely
absorbed, because "which word follows?" rarely has an exact answer. **The
notebook's habitat is bytes.** Loom is byte-level, so it is in the right
habitat.

### 3.3 Fast-weight PKM (2601.00671) — the payload

The problem it solves is exactly Loom's defect 1: a memory that stores an
average instead of the item.

Mechanism (§3.1–3.2): treat the key and value matrices as **fast weights** and
update them by a chunk-level gradient step on a local MSE **during the forward
pass**. With learning rate 1.0 and a constant loss factor, the gradient w.r.t.
the prediction is `pred − target`, so **one step moves the prediction exactly
onto the target** — a one-step rewrite, not an average.

The engineering that makes it work, all of which is easy to get wrong:

- Reduce chunk MSE by **sum**, not mean, or every element's gradient is scaled
  by 1/(chunk·dim) and nothing moves.
- Scale each row's gradient by **1 / (times that row was accessed this chunk)**,
  so competing writes inside one chunk reach consensus instead of accumulating.
- Weight each write by a **gating value** (token importance).
- **No gradient clipping** on the fast-weight update: targets are unbounded and
  clipping stops the memory adapting to their scale.
- A **marginal-entropy loss** over slot usage, to stop "memory collapse" onto a
  handful of slots. Note their finding that BatchNorm on queries (Lample et al.)
  gets inefficient once the effective top-k per head is small — and small
  effective top-k is what makes FwPKM good.

### 3.4 Stable GDN-2 (2611.34051) and GDN-2 (2605.22791) — the state

GDN-2 decouples erase from write with channel-wise gates. The consequence,
Theorem 3.1: the erase operator's spectral norm is **strictly greater than 1
unless the erase gate and the key are collinear**. Corollary 3.2: with
admissible gates there is an explicit key/gate sequence that grows the recurrent
state **without bound after a single finite write, with no further writes**.
GDN and KDA keep scalar erase, which stays non-expansive.

§3.2 adds the operational lesson: this shows up as sudden numerical failures
and extreme state excursions **hidden beneath normal loss trajectories**.

Relevance to Loom is indirect but real. Loom's table has a keep-most-recent
truncation policy over a fixed key budget — the same class of "state grows
until it is cut" design. If an asymmetric gate ever appears in the slow path,
the failure mode will be silent: the loss will look fine while state energy
grows.

### 3.5 Infini-gram (2401.17377) and mini (2506.12229) — the bound

∞-gram is the interpolation partner, not an architecture: a suffix array over
up to 1.8T tokens answering "what followed this exact suffix, ever", backing off
to the longest matching suffix. Two separate interpolation weights are needed,
for sparse and non-sparse estimates, because a sparse ∞-gram agrees better with
human text. mini adds FM-index: storage multiplier 0.44 of the corpus (7% of a
canonical suffix array), an 18× faster build using 32% of the RAM, and 46 TB
indexed in 50 days on one 128-vCPU node.

`/tmp/handoff_oracle.py` is already this bound for Looms's 8-gram table. The
value of the paper here is the *ceiling*: exact n-gram lookup, unlimited
context, and it is cheap. If the model underperforms this bound by 0.1 nats at
3 kB while the bound stores the right byte 88% of the time, the gap is the
handoff by construction.

---

## 4. Three findings that changed the plan

1. **The pointer head's justification does not transfer.** 2610.19247 Appendix
   H: byte-level LMs (*V=d*) do not benefit from a CP head. Loom is byte-level.
   The pointer stays a candidate *mechanism* for the handoff; it is no longer
   evidence that the next arm should be a pointer.
2. **The gate is not the lever; the payload is.** Table 8 puts every pointer
   variant within 1–2 seed SDs. Combined with the `state` arm (gate + read
   worth ~50%), the remaining harm is in what gets stored, not how it is
   switched on.
3. **A 200K-parameter byte-level notebook beats an attention head zero-shot at
   2048** (92.1% vs 0.0%) and needs no pointer at all. This is the same
   parameter regime as Loom, unlike everything else in the list.

---

## 5. Decision rule, resolved

`byte` moved the delta to ≥ 0 at every distance, so the first branch fires:
**the payload was the story.** What that buys and what it does not:

- **Fires: store the byte, mix at the output.** Defect 1 (payload) and defect 4
  (injection point) were the load-bearing pair. val_ce 0.4046 → 0.3769 for
  16.6K params, and the store is inert where it has no entry.
- **Does not fire: a learned pointer head.** Appendix H says a CP head adds
  nothing at *V≈d*, and the table already returns the exact byte. A learned
  pointer can only match a lookup here, not beat it. It returns to the table if
  the index ever has to be differentiable end to end.
- **Still open: reach, not recall.** The failure that started all of this was
  that reaching 4 kB cost more than the far context was worth (+0.0098 nats,
  t=+9.67). The `byte` arm fixes the handoff inside a 4 kB window; it says
  nothing yet about 8–16 kB, where the table must span more than one tile.
  That is the next measurement, not another mechanism.
- **Kathleen's notebook is narrowed, not cancelled.** The MVP closes the strong
  version (a dense store *replaces* the table): 32 items at 0.88, 3000 writes
  in a 3 kB window. The weak version — a gated notebook for spans past the
  table's address reach — stays open, with its write budget capped at ~48 per
  window by measurement.

`/tmp/eval_far.py` is the standard for every future handoff change: a probe
delta alone cannot separate retrieval from dependency, and the split can.

---

## 6. Verified vs assumed

Verified by reading the full text: every mechanism description and number
above, with the section or table named.

Not verified:

- The CPLM parameter-overhead percentage at 1.7B (the extraction lost the
  numbers in that sentence, §3.1). Cache percentages and decode slowdown are
  quoted from prose that survived.
- Kathleen's notebook dimension and the exact FFT/Padé details beyond the recipe
  card in Appendix A.
- Anything about 2611.34051's proposed fix (§4, Stable GDN-2's own
  construction) — only the diagnosis in §3 was read.

Full extracted texts: `/tmp/arx/*.txt`. Fetch with
`curl -sL https://arxiv.org/html/<id>v1`.
