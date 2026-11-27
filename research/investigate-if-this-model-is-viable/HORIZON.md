# Where the field is, and four joins that are not in it

_Written 27/11/26 after reading the 2024-2026 literature across attention, memory, routing, recurrence and compression. Every claim is labelled either MEASURED (by us), PUBLISHED (by someone else) or NEW (neither)._

## 1. The map

| axis | what exists | best current answer |
|---|---|---|
| local attention | SWA (Mistral, Gemma local layers) | SWA **with sinks** beats retrofitted linear attention 2-10x on NIAH/BABILong (2608.28444) |
| sparse selection | NSA, LISA, pi-Attention, DeepSeek-V4 CSA/HCA | compress + select + window, gated; 27% FLOPs / 10% KV at 1M (2606.19348) |
| recurrence | Mamba2, Gated DeltaNet, DeltaNet-2, DART, Anchor | fixed-size state beside SWA, per token |
| memory at test time | Titans, TNT, Titan-Llama, Atlas | gradient-updated memory module, chunkwise |
| compression | BLT entropy patching, MoBA, HOLA | compute where entropy is high |
| routing | MoE, MoD, MoR, MoH/MoA/MoSA | per-token experts, per-token depth, per-token heads |
| weight sharing | ALBERT, Subformer, Basis Sharing, CS-MoE | one expert pool across layers, 55% active |
| pruning | TENP, IG-Pruning, Shortened LLaMA | 40% expert neurons, 25-40% blocks |
| optimiser | Muon, GaLore, 8-bit Adam | Muon for convergence, GaLore for memory |
| residuals | mHC (DeepSeek-V4) | manifold-constrained hyper-connections |

**The pattern across all of it:** every mechanism is indexed by the **token** — attention, experts, depth, heads, state, memory updates. Compute is spent per symbol.

**We measured what that costs:** a 128-byte window is blind past 128 (delta exactly 0.0000), and a retrieval notebook degrades 3.6x from 1k to 16k because the softmax denominator dilutes (2607.01538).

## 2. Four joins that are not in the literature

Each is a composition of published parts whose *interaction* nobody has described, ranked by how much of the field it touches.

### Join A — gradient-updated memory at patch rate (NEW)
Titans and TNT update a memory module by gradient descent, **chunkwise with fixed chunk boundaries** (2501.00663, 2511.07343). BLT cuts text where entropy says information is (2412.09871), but only to save compute.
**Join:** the memory module's **update step is triggered by an entropy boundary, not a fixed stride.** Memory then changes exactly when the data changes, and not at all through predictable text.
*Why it should win:* a fixed chunk spends an update on "the the the" and one on a formula. Information-rate updates spend where the learning signal is.
*Test:* same Titans-style memory, fixed vs entropy-triggered updates, equal update budget, compare CE and recall at 16k.

### Join B — a read-write workspace, not read-only sinks (NEW)
Sinks and registers are **read-only**: every query can look at them, nothing writes to them (2608.28444, register papers). Global-workspace work builds a broadcast module but asks whether it does any work (2611.26018).
**Join:** registers that every layer can **write** through a learned projection, and every later layer reads — a blackboard with a causal protocol to verify it is load-bearing.
*Why it should win:* the residual stream is 256-dim shared by 12 layers with no contention control; a small workspace gives layers a channel that is not the residual, so specialisation does not have to survive superposition.
*Test:* ablate read-only vs read-write; measure whether zeroing the workspace collapses performance (the causal protocol).

### Join C — the denominator as a feature (NEW)
Dilution is described as a failure (2607.01538) and corrected by scaling logits. Nobody feeds **the partition function itself** back to the model.
**Join:** expose `log Z` and the top-2 gap per query as scalar features, so the model can tell "one key dominates" from "a thousand are tied", and gate its branches on that.
*Why it should win:* it turns the dilution problem into an observable the model can act on, instead of a constant we tune.
*Test:* concat `log Z` and gap to the query before the gate; measure recall at 16k where dilution bites.

### Join D — depth allocated by information rate (NEW)
MoD and TSA allocate depth per **token** by a learned gate (2404.02258, 2605.05222). BLT allocates compute per **patch**.
**Join:** a patch's **number of layers** is set by its entropy — predictable text skips, surprising text runs the full stack.
*Why it should win:* our own skip router already chose to drop 41-46% of layers; information rate gives that decision a principled trigger instead of a learned coin.
*Test:* entropy-bucketed depth vs learned skip, equal average depth.

## 3. Why our model looks fast, and why nobody built it

**MEASURED:** 3.0 MiB cache and 120k tok/s prefill at 1M tokens, flat.

**PUBLISHED:** DeepSeek-V4 at 1M uses 27% of V3.2's FLOPs and 10% of its KV.

**The honest comparison:** our number is smaller because we **do less**. A 128-byte window cannot recall anything older than 128 bytes, and we measured that as an exact zero. DeepSeek-V4 spends its 27% to actually find a needle a million tokens back. **We are not faster at long context; we are faster at not having it.**

**Why nobody did it:** they did, and then stopped. Pure SWA is standard and known to fail long context — the SWAA paper calls it "catastrophic long-context forgetting". The field moved to hybrids because a window alone cannot pass retrieval benchmarks. Our contribution is not the window; it is the claim that a **patch-rate memory** can supply what the window lacks at a fraction of the cost. That claim is currently **untested** against NIAH.

## 4. What to do first

**Join C is the cheapest** (a few scalars into the gate) and tests the dilution story directly.
**Join A is the strongest** and is the only one that changes what the model fundamentally is: memory that learns when information arrives rather than when a counter ticks.
**Join B is the most interesting** and the most likely to be dismissed by reviewers, because "workspace" is a loaded word — which is exactly why the causal protocol in 2611.26018 matters.
**Join D is already half-built** (our skip router) and only needs an information-rate trigger.

**Not using the spike tool:** the four candidates differ by an order of magnitude in implementation cost, and none can be measured in minutes. A spike would rank implementations, not ideas, and the ranking we need is "which join is worth a day", which is an argument, not a benchmark.
