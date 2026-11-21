# ENGINE_LEVER_COMPLETENESS — does the lever stack attack EVERY root-cause component, or is speed left on the table?

**Date 2026-06-22. CARD-FREE.** No Gaudi card, no vLLM serve, no `docker --device`. Built by
cross-reading the digs (`DEVICE_WALL_DIG`, `STACK_COLLAPSE_MAP`, `SINGLE_STREAM_IDLE_ANALYSIS`,
`SINGLESTREAM_FORWARD_LEVERS`, `DEQUANT_KERNEL_DIG`, `ENGINE_BUILD_GAP_AUDIT`, `W7_COLLECTIVE_SEQ_READY`,
`HEAD_ACCEPT_MAX`, `HEAD_TTT`, `EXPERT_LOCALITY`, `CONCURRENCY_READY_v2`, `FP8_DIRECT_READY`,
`BATCHED_MOE_CO_READY`, `ENGINE_AB_OVERRIDE_PROOF`), the two memory files
(`glm52-single-stream-rootcause`, `glm52-mmel-rebuild`), and the raw on-card A/B logs
(`ab_TOPK4/8`, `ab_KBUCKET`, `l6_wirein_ab_SUMMARY`, `chain_layer_poison_SUMMARY`, `ab_CHAIN`).
Treats pre-2026-06-22-cache-fix env-only A/Bs as **stale-replay-contaminated** (`recipe-cache-stale-replay`).

---

## 0. BLUF — the answer, in three sentences

1. **There is ONE genuinely unattacked-OR-unproven single-stream component, and it is the
   pivot of the whole program: component (C) the device-busy MoE pole.** Two on-card
   datapoints CONTRADICT each other on whether it is exposed, and **the one clean
   discriminator that would settle it (`HPU_MOE_ROUTED_KBUCKET=1:8` vs all-32 on a
   wiped cache, with engagement proof) has NEVER been cleanly run.** Everything downstream
   (the 54–95 tok/s projection vs the ~22 tok/s ceiling) hinges on this single untaken test.
2. **No lever is structurally MISSING** — every decomposed component has a lever pointed at
   it (table in §3). But TWO levers are mis-ranked / under-pursued: (C1) routed-only
   **dequant** (not just top-k-combine), and (C-conc) the `_co` bs>1 fix that unblocks BOTH
   tree-verify AND batched concurrency — it is card-free-validated but never on-card-confirmed.
3. **The engine (chain-static-only) attacks component (A) launch/sync ONLY, and (A) is
   measured ~0 for single-stream** (the L6 ARM_ON==ARM_OFF==68.8ms flat, on a clean-wiped
   cache, poison-confirmed real). So the engine's value is **concurrency + correctness
   substrate, not single-stream** — the lever stack is correct to put HEAD (accept) on the
   single-stream lane, but it is **leaving the (C) device-pole question unresolved**, and that
   is where the single-stream ceiling actually lives.

---

## 1. CORRECTED ROOT-CAUSE DECOMPOSITION (verify/correct the working hypothesis)

### 1.1 The prompt's working decomposition vs the measured record

The prompt gave: SS step 68.8ms = (A) launch/host-serial [78L × ~135 dispatch → AIP 17%,
device idle 83%] + (B) inherent 78-layer serial data-dep + (C) device-busy HBM-read of
routed int4 at bs=1 [int4 minimal, fp8 worse → physics floor].

**This decomposition is HALF-CORRECT and contains a load-bearing error that must be fixed:**

> **The "device idle ~83%" premise is FALSE.** It was a profiler artifact (window-union ÷
> step). The device is **~83% BUSY**, not idle. `SINGLE_STREAM_IDLE_ANALYSIS.md` originally
> claimed 79% idle / host-fence-bound → its own header banner now REFUTES that
> (`SINGLE_STREAM_IDLE_ANALYSIS.md:1-33`). `DEVICE_WALL_DIG.md:14` proves it on the device's
> own clock: device BUSY 57.2ms (83%), idle only 10.8ms (16%). `glm52-single-stream-rootcause`
> 2026-06-20 (a865b846): "the device 90% idle was a PROFILER ARTIFACT … device is ~89% BUSY."
> **So (A) and (B) are NOT 83% of the step — (C) is. AIP 17% ≈ MME duty cycle, not device idle**
> (the binding engine is the TPC, which AIP under-counts; `DEVICE_WALL_DIG.md §4`).

The corrected single-stream budget (device clock, `DEVICE_WALL_DIG` + `SINGLESTREAM_FORWARD_LEVERS`, ⟐-re-derived):

| component | per-step | what it is | on critical path at bs=1? |
|---|---:|---|---|
| **(C) device-busy compute** | **~57 ms (83%)** | TPC int4→bf16 dequant 35.2 (exposed 20.8) + MoE gather_fwd_i32 11.6 (exposed 11.4) + MME GEMM 19.0 (exposed 4.6, 76% hidden) + attn/dense/norm ~3 (overlapped) | **YES — THIS IS THE WALL** |
| (A) launch/host-fence/dispatch | ~0 net | 455 ExecuteCachedGraph (host BLOCKED on device, not launching); 554 synchronizeEvent fences OVERLAP (248ms sum = 3.6× wall); 386 enqueue @30.5µs overlap | **NO — measured ~0** (3 proofs: idle-vs-decode host-CPU 942%→805%; AIP=21%; FED chain fence-deleted still 61.5ms) |
| (B) inter-layer serial data-dep | the carrier | layer N+1 RAW-depends on layer N residual; (C) is paid serially layer-by-layer | **structural** — (B) is WHY (C) can't overlap at bs=1; (B) alone is 0ms, it's the dependency that forces (C) serial |
| device micro-gaps | 10.8 ms (16%) | 2446 gaps, max 32µs | the fusion-only ceiling (~17.5 tok/s if all deleted) |

**Decompose (C) further (the only component that matters at bs=1):**

| (C) sub-pole | total /step | **EXPOSED** /step | routing-dependent? | lever |
|---|---:|---:|---|---|
| **(C1) int4→bf16 dequant** | 35.2 ms | **20.8 ms** | NO (all-32 dequanted; routing only picks combine) | routed-only dequant (KBUCKET) + faster unpack kernel + fp8-direct |
| **(C2) MoE expert gather** (`index_select`) | 11.6 ms | **11.4 ms** | NO (all-32 gathered) | routed-only gather (SAME KBUCKET flag) + gather relayout |
| **(C3) MoE MME GEMM** | 19.0 ms (16 is MoE) | **4.6 ms** (76% hidden) | partial | fp8 MME (pays only AFTER C1 exposes it) |
| (C4) attn/dense/norm/shared-exp | ~3 ms | ~3 ms | — | already fp8+fused+overlapped → ✗0 |

**Correction to the prompt's "(C) int4 minimal, fp8 WORSE → physics floor":** this is the
**concurrency/resident-fp8** result, mis-applied to single-stream. The "fp8 worse" datapoints
(`glm52-single-stream-rootcause` 2026-06-19, 180→286ms) were the **slow Python per-expert
fp8 loop** or **resident-fp8 (2× bytes)** — NOT the fused int4→fp8-DIRECT 1-node path. At
bs=1 the dequant is **NOT HBM-read-bound** (0.89 TB/s = 36% of peak, `DEVICE_WALL_DIG §5`) —
it is **TPC-compute-bound** (8× load amplification + f32 unpack, `DEQUANT_KERNEL_DIG §1`). So
(C) is NOT a clean "physics floor"; it is a **compute pole with three real levers (fewer
experts, faster unpack, fp8)**. **The "physics floor" framing is the single biggest analytical
error in the prompt's decomposition.**

### 1.2 CONCURRENCY decomposition (verify)

At bs256, step = 263ms but device needs only ≥116ms ⇒ **device ~44% utilized**
(`SINGLE_STREAM_IDLE_ANALYSIS §4`, arithmetic-consistent with the measured ~972 tok/s @
c256). So concurrency IS host/launch/fence-bound (unlike single-stream):

| concurrency component | share of the 263ms step | lever |
|---|---|---|
| host fence/launch/AR-barrier wall | **~56% (the device is idle 56% of the conc step)** | engine fence-collapse (C-2) + W7 AR-seq (C-4) + async-sched (C-3) |
| device compute (amortized MoE read across batch) | ~44%, rising toward compute-bound at bs32-64 | fp8 route-b (C-1, the 3.6-5× read-shrink) |
| batch-not-filling (bucket JIT, prefill ramp) | measurement artifact (the conc sweep dudded on this) | bucket pre-warm + longer window (CONCURRENCY_READY_v2) |

**This is correct and complete** — see §5.

---

## 2. THE ENGINE'S SINGLE-STREAM CEILING — fillable vs unfillable idle (the prompt's Q1)

**The prompt's Q1 ("how much of the 83% idle is fillable launch-gap vs unfillable serial
stall") is built on the FALSE 83%-idle premise. The honest re-framing:**

The device is **83% BUSY**, not idle. So the question becomes: *of the 68.8ms step, how much
can the engine (launch/fence-collapse) recover?*

- **Fillable by the engine (launch/host-fence gap): ~0 ms at bs=1.** PROVEN three ways:
  1. **The decisive on-card A/B (`l6_wirein_ab_SUMMARY.txt`, clean-wiped cache, 2026-06-22
     04:32):** ARM_OFF gap_med=**68.8ms** == ARM_ON gap_med=**68.8ms**, with 78 layers
     ENGAGED on all 8 ranks ([mmel.l6][ENGAGE] banner). **The engine fence-collapse recovers
     literally 0ms single-stream.** This script WIPES the cache (`l6_wirein_ab.sh`), so it is
     NOT stale-replay-contaminated (confirmed: `recipe-cache-stale-replay` lists it as
     "NOT contaminated — they wipe").
  2. **Poison-confirmed real, not a masked null** (`chain_layer_poison_SUMMARY.txt`,
     2026-06-22 11:19): ARM_CHAIN+POISON greedy text DIFFERS from ARM_OFF ⇒ the chain's
     DEVICE output IS served ⇒ the engine genuinely drove the device, and STILL the step is flat.
  3. The fence-deleted FED chain is 61.5ms (`RUN_CHAIN STEP-4`); the device-busy floor is
     57ms; so the residual ~4ms is the only fence headroom and it lands in the 16-17.5 tok/s
     band the dig predicts.
- **Unfillable (serial device-compute stall): ~57 ms = 83% of the step.** This is (C), paid
  serially because of (B). The engine cannot touch it — it owns *when* recipes launch, not
  *what* compute they do.

> **THE ENGINE'S SINGLE-STREAM CEILING (launch-collapse only) = ~16-17.5 tok/s** (recover the
> 10.8ms micro-gaps at most). **Fillable fraction ≈ 16% of the step; the engine recovers a
> fraction OF that 16% ⇒ +0-2 ms ⇒ +0-3% single-stream.** This is not ambiguous — it is the
> single most-measured result in the corpus (11+ host levers + the clean L6 A/B all flat at 68.8ms).

**Caveat (the honest exception):** the engine's S4 **async-layer-pipeline** is a DIFFERENT
engine sub-lever than fence-collapse — it would overlap layer N+1's *launch/host-prep* behind
layer N's *device compute*. But at bs=1 the host prep is already ~0 net (host is BLOCKED on
device, 805%<942% idle), so async-pipeline at bs=1 also has nothing to bite — `async-replay`
moved AIP 17%→46% (device busier) but gap_med stayed 195ms (`glm52-single-stream-rootcause`
2026-06-19, conclusive: the 4 MTP forwards are data-dependent serial, async overlaps WITHIN a
forward but not ACROSS). **So even the async half of B5 is ~0 for single-stream.** The engine,
in ALL its forms (chain-static fence-collapse, S4 async-pipeline, W7 collective-seq), recovers
~0 single-stream. This is the corrected, triple-confirmed verdict.

---

## 3. LEVER → COMPONENT MAP (the prompt's Q2 — is any component left with NO lever?)

| Component | Lever(s) pointed at it | Attacks how | Status | MISSED? |
|---|---|---|---|---|
| **(A) launch/host-fence/dispatch** (SS) | **chain-static-only (engine fence-collapse)**; S4 async-pipeline; W7 collective-seq | collapse 135→~3 dispatch/layer, 554→1 fence, AR barrier→on-device SOB | engine ENGAGES + byte-exact, but **measured ~0 SS** (L6 flat 68.8). PROVEN value = concurrency + substrate | **NO lever missing; but the component itself is ~0 at SS** (PHYSICS: host already faster than device floor) |
| **(B) 78-layer serial data-dep** (SS) | accept-multiplier (MTP/tree) — does NOT remove (B), AMORTIZES it across K accepted tokens | verify K candidates in ONE forward riding the same serial step | tree-verify designed; head-TTT for higher accept | **NO** — correctly attacked by amortization, not removal (removal is impossible at bs=1) |
| **(C1) int4 dequant pole** (SS, 20.8ms exposed) | **routed-only dequant (KBUCKET)** [3.5×]; faster unpack kernel [30-45%]; **fp8-direct dequant** [½ store] | dequant 9/32 not 32/32; fix 8× load-amp + f32→fp8; 1-node vs 8-node | op BUILT+validated relNorm 4.2e-3; fp8-direct BUILT+card-free-green; **DECISIVE A/B NEVER CLEANLY RUN (§4)** | **⚠️ UNDER-PURSUED — the #1 gap** |
| **(C2) MoE gather pole** (SS, 11.4ms exposed) | **routed-only gather (SAME KBUCKET flag)**; gather relayout [~2× per-event] | index_select 8/32 rows not 32/32; FCD-align packed weights | rides KBUCKET; relayout designed (GATHER_RELAYOUT_READY) | **⚠️ same gap as C1 (coupled — one flag)** |
| **(C3) MoE MME GEMM** (SS, 4.6ms exposed) | **fp8 MME** [2×] | fp8_gemm_v2, pays only after C1/C2 expose it | fp8 nodes BUILT (BUILD_FP8_NODES=1, FP8_DIRECT_READY) | NO — correctly sequenced after C1 |
| **(C4) attn/dense/norm/shared-exp** (SS, ~3ms) | MLA megakernel; qkv/RoPE/norm fusion | dispatch-collapse | BUILT, byte-exact 3.7e-3 | NO — but ✗0 SS (already overlapped); it's a dispatch (engine) win, real only at concurrency |
| **expert-locality / shared-expert residency** | hot-expert cache (analyzed) | reuse token-to-token routed experts | FALSIFIED as lever (EXPERT_LOCALITY): all-32 path caches nothing; shared-exp already fp8, pays 0 dequant tax; even active-path read is ~2.4% of step | **NO real lever — correctly de-prioritized** (PHYSICS: nothing to cache until C1 lands, then it's <2.5%) |
| **(C-conc) device-fill at batch** | **fp8 route-b** [3.6-5×]; **_co bs>1 fix** (unblocks batched MoE) | shrink read-floor; fix relNorm-1e11 at bs>1 | route-b designed+fnuz-oracle; `_co` card-free-validated, **never on-card** | **⚠️ `_co` under-pursued (gates both tree-verify AND concurrency)** |
| **(A-conc) host fence/AR at batch** | **engine fence-collapse @bs>1**; **W7 AR-seq**; async-sched | collapse the 56%-idle conc step's host wall | engine proven@bs=1; bs>1 wire-in UNTESTED; W7 mechanism proven, on-card queued | NO lever missing; **the bs>1 wire-in is untested headroom** |
| **accept multiplier itself** | tree-verify [×1.09-1.26]; **head-TTT** [dd 0.82→0.93/0.95 ⇒ ×1.33-1.55] | more accepted tokens/forward | tree designed; TTT needs on-card native-head self-feed dump (HEAD_TTT) | NO — but TTT is the real accept lever and needs an un-built on-card capture hook |

**Answer to Q2: NO component is left with ZERO lever.** Every box has a lever. But the map
surfaces **three under-pursued / mis-ranked levers**, all converging on the same untaken
measurement (§4): C1 routed-dequant, C2 routed-gather (coupled to C1), and the `_co` bs>1 fix.

---

## 4. THE PIVOTAL UNRESOLVED CONTRADICTION — is (C) exposed or not? (the prompt's Q4)

This is the single most important finding of this audit. **Two on-card datapoints directly
contradict each other on whether cutting the dequant cuts the step**, and the corpus has NOT
cleanly resolved it.

**Datapoint A — "cutting routed experts does NOTHING" (latest, 2026-06-22, rootcause memory):**
> top_k=8 → 68.5ms vs top_k=4 → 73.4ms (`ab_TOPK8.txt`/`ab_TOPK4.txt`). "Halving the
> routed/dequanted experts did NOT speed the step → REFUTES the device-83%-busy-on-dequant
> diagnosis → KILLS dequant-cheapening levers for single-stream."

**Datapoint B — "the dequant is 20.8ms EXPOSED, cutting it cuts the step to ~37ms"
(`DEVICE_WALL_DIG`, `SINGLESTREAM_FORWARD_LEVERS`, `DEQUANT_KERNEL_DIG`, 2026-06-21):**
> all-32 dequant is the long pole; routed-8 → ~28-34ms union → ~22-26 tok/s raw → ×accept → 54-95.

**RESOLUTION (the decisive insight — Datapoint A does NOT actually refute Datapoint B):**

`top_k` (= `num_experts_per_tok`) controls **which experts to COMBINE**, NOT **which to
DEQUANT**. The served path dequants **all 32 local experts regardless of top_k**, because
`HPU_MOE_ROUTED_KBUCKET` is **not set** — `HPU_MOE_ROUTED_K=8` and `top_k` only select the
combine set (`DEQUANT_KERNEL_DIG §3`, `SINGLESTREAM_FORWARD_LEVERS §2`: "K=8 only selects
which to *combine*, not which to *dequant*"; the trace is all-32 = 2736 dequant kernels/layer,
**routing-independent**). The `ab_TOPK4` log confirms it ran with `HPU_MOE_ROUTED_K=8` FIXED
and the fused op engaged at `x_buf shape=(8,6144)` = **still 8-wide, still all-32 dequant
machinery**. So top_k 8→4 changed the *combine* count and left the *dequant+gather* pole fully
intact — **which is exactly why the step didn't move, and that is NOT evidence the dequant
pole is unexposed.** The top_k test was the **wrong discriminator**; the rootcause memory's
"REFUTES the dequant pole" conclusion is **itself flawed** (it conflated combine with dequant).

**The CORRECT discriminator — `HPU_MOE_ROUTED_KBUCKET=1:8` vs all-32 — has NEVER been
cleanly run:**
- `SINGLESTREAM_FORWARD_LEVERS §8` lists it as "Lever 1 (decisive, RUNNING)" — i.e. queued,
  result not yet in.
- `DEQUANT_KERNEL_DIG §8`: the KBUCKET A/B "has NEVER been run."
- The ONE log that looks like it (`ab_KBUCKET.txt`, 2026-06-22 **00:27**) shows gap_med=68.8ms
  flat — BUT (1) it is **before the recipe-cache-stale-replay fix** (which landed 2026-06-22
  later that day) and `ab_arm.sh`-class drivers are on the **SUSPECT-contaminated list**
  (`recipe-cache-stale-replay`: "ab_arm.sh … do NOT wipe → replayed the old graph"); (2) it
  shows the exact flat-68.8 stale-replay signature the memory warns is "suspect stale-replay
  first"; (3) the routed SEQUENTIAL op was **numerically BROKEN at bs>1 with relNorm 1e11**
  (`BATCHED_MOE_CO_READY`) and even at bs=1 the KBUCKET path's coherence/engagement was never
  proven in that run. **So `ab_KBUCKET` at 68.8ms is NOT a trustworthy refutation either.**

> **VERDICT on (C): UNRESOLVED — and this is where the single-stream ceiling is decided.**
> If KBUCKET (clean cache + engagement proof + byte-coherence) drops the step to ~37-45ms,
> the SS ceiling is **~50-75 tok/s** (forward-collapse × accept). If it stays at 68.8ms on a
> CLEAN cache with PROVEN engagement, then (C) is genuinely per-token-fixed (read-shape-bound,
> not dequant-count-bound) and the SS ceiling is **~22 tok/s** (accept-only on the slow
> forward). **The entire 22-vs-75 question rides on this one untaken clean test.** The
> corpus currently ASSERTS both answers in different docs without a clean measurement.

This is the **biggest "speed left on the table" risk in the program**: a ~3.5× device-pole
cut (op already built, one env flag) whose decisive test is contaminated/unrun, while the
rootcause memory has prematurely written it off based on the wrong (top_k) test.

---

## 5. THE ENGINE×ACCEPT COUPLING + PROJECTION (the prompt's Q3)

**Q3 confirmed:** the MTP verify cost IS dominated by the same (C) device pole the forward
levers attack — and the engine does NOT cheapen it (engine is ~0 SS). The honest mechanism:

- At bs=1 the MME is 76% idle (4.6 of 19ms exposed). Verifying K candidates in ONE bs=K
  forward fills it **for free up to K≈32** (MME grows ~0.015ms/token, `tree_verify_estimate`).
- The device-busy floor (C) is paid ONCE per step regardless of K ⇒ accept multiplies tok/s
  on the SAME floor.
- **The coupling the prompt names is REAL but inverted from "engine-cheap-verify":** it is not
  the *engine* that makes verify cheap (engine=0 SS); it is the **parallel-tree-verify
  structure** (one forward vs 4 serial drafts) + the **free MME headroom**. Stock MTP runs 4
  SERIAL drafts each paying the full step → that is why measured SS is 14.5-16 not 33
  (`SINGLESTREAM_FORWARD_LEVERS §0`). The fix is parallel verify, which needs the `_co` bs>1
  fix to put bs=K through the MoE (`BATCHED_MOE_CO_READY` — the prerequisite).

**Quantified engine×accept projection (forward-floor × accept):**

| forward floor (the C question) | accept 2.26 (native, parallel) | tree 2.46-2.70 (×1.09-1.20) | TTT-head 3.0-3.3 (×1.33-1.46) |
|---|---:|---:|---:|
| **68.8ms (C NOT exposed — if KBUCKET stays flat)** | 33 / measured ~16* | ~18-22 | ~22-26 |
| **42ms (C1+C2 routed, IF KBUCKET works)** | 54 | 59-65 | 72-79 |
| **35ms (+ fp8 MME + fp8-direct)** | 65 | 71-78 | 86-95 |

\* the 33 is the parallel-verify ideal on the 69ms step; measured stock is ~16 because of the
serial-MTP penalty. Parallel tree-verify is required to even reach the 33.

**The decisive coupling:** accept is a **multiplier on the forward floor**. On the SLOW floor
(C unexposed) accept caps the program at **~22-26 tok/s** (rootcause memory's "MTP+higher-
accept-head caps ~22"). On the FAST floor (C exposed via KBUCKET) accept lifts it to **~72-95**.
**So the head/accept lane and the (C)/KBUCKET lane are MULTIPLICATIVE — pursuing accept alone
while leaving (C) unresolved caps the whole program at ~22.** The two lanes are not
alternatives; the program needs BOTH, and (C) is the unresolved one.

---

## 6. CONCURRENCY COMPLETENESS (the prompt's Q5 — any missed concurrency lever?)

The concurrency device-fill is covered by: engine fence-collapse@bs>1 + batch-HBM-amortization
+ `_co` + fp8-at-batch. **Checking for a MISSED concurrency lever:**

| candidate missed lever | verdict |
|---|---|
| **expert-parallel (EP) imbalance** | NOT a current lever — GLM-5.2 is already pure-EP (tp=1,ep=8); EP-only collectives MOOT (`glm52-single-stream-rootcause` wf_c14bbe75: no down_proj AR to remove, EP-combine AR can't swap to all-to-all at dp=1). **Correctly closed.** A *load-imbalance* across experts at batch (some experts hot) IS a real but unmeasured EP concern — no routing dump exists to measure it (`EXPERT_LOCALITY`). **MINOR potential gap (unmeasurable today).** |
| **the all-reduce at batch** | ATTACKED by W7 (on-device AR-seq, the 152-156 AR/step barrier is on the 56%-idle conc critical path). Mechanism proven, on-card queued. **Covered.** |
| **KV / paged-attention at batch** | fp8-KV is a CONTEXT play (2-4× context), ✗0 speed (`FP8_KV_DESIGN`, `STACK_COLLAPSE_MAP #12`). The paged gather is 1 node, ~2ms. **No speed lever, correctly scoped as memory.** **But:** at high concurrency, KV HBM pressure can FORCE the offload-overflow (the non-negotiable "never hit it") which craters throughput — fp8-KV is the lever that PREVENTS that. So fp8-KV IS a concurrency-enabler (lets the batch fit), not a speed lever. **Covered, correctly framed.** |
| **max-num-batched-tokens / prefill-decode interference** | NOT yet a named lever — the conc sweep dudded partly on `--max-num-batched-tokens 16384` starving 256 concurrent prefills (`CONCURRENCY_READY_v2 §6`). At the knee, prefill-chunking / a separate prefill-decode schedule could lift sustained decode batch. **MINOR under-explored concurrency lever** (flagged in CONCURRENCY_READY_v2 as the next dig if agg stays flat). |
| **bucket pre-warm / window** | the measurement fix (CONCURRENCY_READY_v2), not a perf lever — but without it the whole conc sweep reads 0/flat. **Correctly identified as the gating measurement fix.** |

**Answer to Q5: concurrency is essentially complete.** engine(fence) + amortization + `_co` +
fp8-route-b cover the device-fill. The only genuinely under-explored concurrency levers are
(a) EP per-expert load-imbalance (unmeasurable without a routing dump) and (b) prefill-decode
scheduling at the knee — both MINOR and both flagged. **No major concurrency lever is missed.**
The concurrency ceiling is ~972 (measured, fence-limited) → ~1300-1800 realistic (route-b 3.6-5×
+ engine fence-collapse@bs>1 toward the ~2200 roofline), gated HARD on a clean-fabric box.

---

## 7. RANKED LIST — genuinely missed / under-pursued speed levers

### SINGLE-STREAM

| rank | lever | component | why under-pursued | expected if it lands |
|---|---|---|---|---|
| **SS-MISS-1** | **`HPU_MOE_ROUTED_KBUCKET=1:8` clean A/B (routed dequant+gather)** | (C1)+(C2) | **decisive test contaminated (ab_KBUCKET pre-cache-fix) OR never run; rootcause memory wrongly wrote it off via the top_k conflation** | step 68.8→~37-45ms ⇒ SS ceiling 22→**50-75** tok/s. THE pivotal untaken test. |
| **SS-MISS-2** | **`_co` bs>1 offset-clone — on-card confirm** | (B-amortize) + (C-conc) | card-free-validated only; **gates BOTH tree-verify (parallel K-verify through MoE) AND bs>1 concurrency**; relNorm-1e11 hazard if wrong | unblocks the ENTIRE accept-multiplier lane (without it, MTP stays 4-serial → SS stuck at ~16) |
| **SS-MISS-3** | **fp8-direct dequant on-card A/B (stacked on KBUCKET)** | (C1)+(C3) | BUILT+card-free-green but the prior on-card A/B was a STALE-`.so` FALSE NULL (`FP8_DIRECT_READY §3`); never cleanly measured | stacks under SS-MISS-1: floor 42→~35ms ⇒ +~15-20% on top |
| **SS-MISS-4** | **native-head TTT (dd 0.82→0.93/0.95)** | accept multiplier | needs an UN-BUILT on-card native-head-self-feed capture hook (~40 LOC, `HEAD_TTT §4 A.1`); from-scratch head is data-saturated (dead end) | accept 2.7→3.0-3.3 ⇒ ×1.33-1.55 (the real path past the tree's ~2.7 ceiling) |
| **SS-MISS-5** | **faster int4 unpack kernel** (fix 8× load-amp + f32→fp8 + SIMD) | (C1) | ranked #2-3 behind KBUCKET; only worth ~30-45% of the dequant TPC time; stacks under KBUCKET | secondary; ~30-45% of the residual dequant after KBUCKET |
| SS-MISS-6 | gather relayout (FCD-align packed weights) | (C2) | the 2 hot index_select sites @90/43µs; cheap layout-only bonus on residual gather | ~2× on residual gather after KBUCKET (minor) |

### CONCURRENCY

| rank | lever | component | why under-pursued | expected |
|---|---|---|---|---|
| **C-MISS-1** | **fp8 route-b clean conc sweep** | device-fill | prior sweep dudded (bucket-JIT + too-short window + early engagement check) — CONCURRENCY_READY_v2 has the fix, not yet re-run | 3.6-5× at the knee (M3-proven; ~972→~1300-1800) |
| **C-MISS-2** | **engine fence-collapse wired @bs>1 / MTP-verify** | host-fence@conc | proven@bs=1, the bs>1/verify wire-in is the regime it pays (56%-idle conc step) — UNTESTED | the separate ~2× (263→~140ms half-step) |
| **C-MISS-3** | **W7 on-device AR-sequencing @conc** | AR barrier@conc | mechanism card-free-proven, on-card PART-B gate + serve A/B queued | latency-under-load; the AR-fence drop on the conc critical path |
| C-MISS-4 | prefill-decode scheduling at the knee | batch-filling | only surfaces if the corrected conc sweep still shows agg-flat; flagged in CONCURRENCY_READY_v2 §6 | lifts sustained decode batch (conditional) |
| C-MISS-5 | EP per-expert load-imbalance | EP-fill | unmeasurable — no routing dump exists (EXPERT_LOCALITY); would need the ~10-LOC routing tap | unknown (likely minor; speculative) |

---

## 8. THE BOTTOM LINE (does the stack attack every component?)

- **Every decomposed component HAS a lever** (§3 — no structural hole). The stack is
  **conceptually complete**.
- **But the stack is leaving single-stream speed on the table at the MEASUREMENT level**, in
  exactly one place: **component (C), the device-busy MoE pole, is UNRESOLVED** (§4). The
  decisive `KBUCKET` A/B is contaminated/unrun, and the rootcause memory has prematurely
  written off the dequant lever based on the **wrong (top_k) discriminator** that confused
  *combine-count* with *dequant-count*. This is a ~3.5× device-pole cut (op built, one flag)
  worth the difference between a **~22 tok/s** and a **~50-75 tok/s** single-stream ceiling.
- **The engine (chain-static-only) attacks component (A) only, and (A) is measured ~0 for
  single-stream** (L6 flat 68.8, clean-wiped, poison-confirmed). The lever stack is CORRECT to
  treat the engine as a concurrency/substrate play and put HEAD/accept on the single-stream
  lane — **but accept is a multiplier on the (C) floor**, so leaving (C) unresolved caps the
  whole single-stream program at ~22 regardless of how good the head gets.
- **The single highest-value action is the clean `HPU_MOE_ROUTED_KBUCKET=1:8` vs all-32 A/B**
  — wiped cache, engagement-proven (`fused_moe ENGAGED` + the routed-dequant-kernel-count
  drop), byte-coherence-gated — to settle the 22-vs-75 question that the whole stack hinges on.
  Stack `_co` (SS-MISS-2) and fp8-direct (SS-MISS-3) under it.
- **Concurrency is complete** (§6) — engine + amortization + `_co` + route-b cover device-fill;
  the only un-pursued items are minor (EP imbalance unmeasurable; prefill-decode scheduling
  conditional). The corrected conc sweep (CONCURRENCY_READY_v2) is the next measurement.

**One-line answer to the box owner:** the lever stack attacks every component on paper, but a
**speed lever is effectively MISSED on single-stream** — not because it's unbuilt, but because
its decisive on-card test (`KBUCKET` routed-dequant) is **contaminated/never-cleanly-run and was
prematurely dismissed via the wrong `top_k` test**; resolving it decides whether single-stream
caps at ~22 or reaches ~50-75 tok/s. Everything else (engine=concurrency, head=accept-multiplier)
is correctly placed.

---

## 9. Grounding (every load-bearing claim traces here)

- Device 83% BUSY not idle (corrects the prompt): `DEVICE_WALL_DIG.md:14,113`;
  `SINGLE_STREAM_IDLE_ANALYSIS.md:1-33` (self-refuting banner); `glm52-single-stream-rootcause`
  2026-06-20 a865b846 (89% busy, "profiler artifact").
- Engine SS=0 (clean A/B): `l6_wirein_ab_SUMMARY.txt` (68.8==68.8, ENGAGED);
  `chain_layer_poison_SUMMARY.txt` (poison DIFFERS = real, still flat);
  `glm52-mmel-rebuild` 2026-06-22 (B4.2 decisive); `recipe-cache-stale-replay` (l6 wipes = clean).
- (C) decomposition + exposed-ms: `SINGLESTREAM_FORWARD_LEVERS.md §0,§1,§8` (dequant 20.8 +
  gather 11.4 exposed; joint floor 25.8); `DEVICE_WALL_DIG.md §3,§5,§7`; `DEQUANT_KERNEL_DIG.md §1,§3`.
- The top_k-vs-KBUCKET resolution (the pivot): `ab_TOPK4.txt`/`ab_TOPK8.txt` (73.4 vs 68.8,
  HPU_MOE_ROUTED_K=8 fixed, x_buf=8); `glm52-single-stream-rootcause` final entry (the flawed
  "REFUTES dequant pole"); `DEQUANT_KERNEL_DIG.md §3` + `SINGLESTREAM_FORWARD_LEVERS.md:46,109`
  (top_k=combine NOT dequant; all-32 dequant routing-independent); `ab_KBUCKET.txt` (00:27,
  pre-cache-fix, suspect-contaminated 68.8); `recipe-cache-stale-replay` (ab_arm-class suspect).
- `_co` bs>1 fix (prerequisite): `BATCHED_MOE_CO_READY.md §1-2` (relNorm-1e11 bridge bug,
  card-free-validated, on-card queued).
- fp8-direct (built, prior null was stale-.so): `FP8_DIRECT_READY.md §2-3`.
- Accept ceiling + TTT: `HEAD_ACCEPT_MAX.md §3-4` (tree 2.46-2.84 ×1.09-1.26);
  `HEAD_TTT.md §0,§4` (dd 0.82→0.93/0.95 ×1.33-1.55; needs on-card native-head dump).
- Async SS=0: `glm52-single-stream-rootcause` 2026-06-19 (async-replay AIP 17→46% gap flat;
  4 MTP forwards data-dep serial).
- W7 (concurrency, SS=0): `W7_COLLECTIVE_SEQ_READY.md §0,§4` (AR=0.5% SS; conc the real win).
- Concurrency: `CONCURRENCY_READY_v2.md` (the two duds root-caused; bucket-prewarm fix; 972 =
  stock all-expert path); `STACK_COLLAPSE_MAP.md §2B` (44% util, C-1..C-5);
  `glm52-single-stream-rootcause` (EP-only moot, EP already pure-EP).
- Expert-locality dead lever: `EXPERT_LOCALITY.md` (no routing dump; all-32 caches nothing;
  shared-exp already fp8; read ~2.4% of step).
- Engine A/B untrickable (why the L6 flat is trustworthy): `ENGINE_AB_OVERRIDE_PROOF.md §1-5`.
- Engine attention CANNOT be chained (why chain-static-only): `ENGINE_BUILD_GAP_AUDIT.md`
  (MLA frozen S=128 dense no-DSA; `ab_CHAIN.txt` MMEL_CHAIN_LAYER=1 ERRORS in
  _run_decoder_layer_via_chain_replay = the live full-chain crash).
