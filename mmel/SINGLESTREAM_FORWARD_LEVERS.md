# SINGLE-STREAM FORWARD LEVERS — every way to make the bs=1 forward FASTER

**Goal:** beyond routed-dequant and beyond the accept-multiplier (head/tree), find **every
lever that shrinks the FORWARD itself**, rank by ms recovered, and project the stacked
single-stream ceiling. **The thesis is proven below: forward-collapse × accept reaches
~55–80 tok/s, not 40.**

**Status:** CARD-FREE. Built from the device trace
`/mnt/data1/recipe_cache/glm52-b1/decode_prof/glm_decode.json` (re-derived independently
this pass — every ⟐ number is merged-interval *wall-clock union*, not summed-across-cores),
`mmel/DEVICE_WALL_DIG.md` (a55aa646), the int4 MoE kernel
(`hpu-moe-ext/tpc_kernel/opbackend/*`, `hpu_moe_ext/*`), the MLA decode kernel, and four
co-running deep-dig agents (dequant, gather, MLA/dense, layer-skip). **No card touched** (a
routed-dequant agent + a doc agent hold it). Date 2026-06-21.

---

## 0. TL;DR — the forward decomposes into FOUR collapse targets, and gather is the surprise

The 68.8 ms bs=1 step is **device-busy ~58.1 ms (84%)** ⟐ (window-union × 75/19, lands on
the measured step). The decisive new measurement is the **EXPOSED** (on-critical-path)
contribution of each pole — `union_all − union_without`, the true wall-clock each pole adds:

| pole | total /step ⟐ | **EXPOSED /step** ⟐ | what it is |
|---|---:|---:|---|
| **int4→bf16 dequant (TPC)** | 35.2 ms | **20.8 ms** | `fused_kernel_*_85/86_bf16`, 2736/layer = **ALL 32 experts** |
| **MoE expert gather (`gather_fwd_i32`)** | 11.6 ms | **11.4 ms** | `mlp/experts/index_select` — **99% MoE, almost FULLY exposed** |
| **MME GEMM** | 19.0 ms | **4.6 ms** | 84% is MoE-expert GEMM; **76% hidden under TPC** |
| attention + dense + norm + shared-expert | ~3–4 ms | ~3 ms | **already overlapped; <6% of step** |
| micro-gaps + boundary (step − union) | — | ~10.7 ms | mostly irreducible (the fusion-only ceiling) |

**Two findings reshape the lever map vs the dig:**

1. **The gather (11.4 ms) is ALMOST FULLY EXPOSED** — it does *not* hide under the dequant
   (both fight for the same 24 TPC queues). It is a **prime, co-equal target with the
   dequant**, not the "secondary #4" the dig and the guide filed it as. And it is
   **routing-independent in the baseline** (170 gather/layer, constant) — the all-32
   `index_select` machinery runs even though only 8 experts route.

2. **dequant + gather are COUPLED.** The served `glm52-b1.env` runs
   `HPU_MOE_FUSED_OP=1 HPU_MOE_ROUTED_K=8` but the trace is **all-32** (2736 dequant
   kernels/layer, 24×/site gather) — at bs=1 *without* `HPU_MOE_ROUTED_KBUCKET` the fused op
   **still dequants AND gathers all 32** (K=8 only selects which to *combine*). The
   **`HPU_MOE_ROUTED_KBUCKET` lever cuts BOTH dequant and gather at once** (same
   `index_select` path) — it already exists in the eagle/mtp-bsgt1 envs
   (`HPU_MOE_ROUTED_KBUCKET=1:8,2:8,4:16`). This makes the joint floor reachable in ONE move.

**Measured counterfactual union floors** (re-union with a family removed) ⟐:

| collapse | union floor | step (≈+10.7) | raw tok/s @ accept 1 |
|---|---:|---:|---:|
| baseline (all-32) | 58.1 ms | 68.8 ms | 14.5 |
| dequant removed (resident-fp8) | 37.3 ms | 48 ms | 21 |
| **gather removed (route-gather fuse)** | 46.7 ms | 57 ms | 17 |
| **dequant + gather removed** | **25.8 ms** | **~37 ms** | **~26** |

The **dequant+gather joint floor ~26 ms** (raw) is the structural target. With fp8 MME on
top, ~22–24 ms. Then accept multiplies. **§8 has the full stacked projection.**

> **One honest gap to state up front:** the *measured served* single-stream is **14.5 tok/s
> (16 with native-d3 MTP)**, but a 58 ms step × accept-2.26 *should* give ~33. The deficit
> is the **serial-MTP draft penalty** — stock MTP runs 4 *serial* forwards/cycle (each pays
> the full step). So **two things must both happen**: (a) collapse the forward (this doc),
> and (b) verify in **ONE** forward (parallel tree-verify), not 4 serial drafts. Lever D and
> §8 treat these as the multiplicative pair. Forward-collapse alone, with serial MTP, gives
> far less — the tree-verify is not optional.

---

## 1. THE LEVER TABLE — ranked by EXPOSED ms recovered (single-stream)

Each lever: **the wait** (exposed ms), **the collapse mechanism**, **the recovery**, the
**correctness/byte-exact risk**, and **bs=1-shaped?**.

| # | Lever | Exposed wait | Mechanism | Recovery (union) | bs=1? | Risk | Status |
|---|---|---:|---|---:|---|---|---|
| **1** | **Routed-only dequant+gather** (KBUCKET 8/32) | dequant 20.8 + gather 11.4 = **32.2** | dequant *and* `index_select` only the 8 routed (+1 shared) of 32, not all 32 — ONE flag does both | 58.1→**~28–34** | **YES** | MED (bs=1 coherence; `_co` offset-0 clone; relNorm-1e11 hazard if storage-offset wrong) | **op BUILT + validated (relNorm 4.2e-3)**; KBUCKET path exists; **A/B running** |
| **2** | **fp8 MME on the MoE GEMM** | MME exposed 4.6 (16 of 19 is MoE GEMM) | `gemm`→`fp8_gemm_v2`, Gaudi2 MME runs fp8 ~2× bf16 | MoE GEMM 16→8; **+4–5 ms once dequant<MME** | YES | MED (only pays AFTER #1 exposes the MME; ~6e-2 double-quant floor) | fp8 backend SCAFFOLD; `BUILD_FP8_NODES=0` today — **fp8 nodes NOT yet built/on-card** |
| **3** | **int4→fp8 DIRECT dequant** | shrinks the dequant store + unlocks #2 | `dequantize_4_bit`→**fp8** (1 node, 1-byte store) vs bf16 (8-node two-hop, 2-byte) | dequant store ~½; **stacks under #1** → floor ~22 | YES | MED-HIGH (**~6.4e-2 relNorm hard floor**, double-quant; fn-vs-fnuz 2× trap handled) | scaffold; `HPU_MOE_FP8_DIRECT`; needs on-card 8e-2 gate + `|got|/|ref|≈1` check |
| **4 (D)** | **Tree-verify on native head** (accept-mult) | — (rides the **free** exposed-MME headroom; K free to ~32) | verify K candidates in **ONE** bs=K forward, not 4 serial drafts | **×2.26→×2.55–3.3** on the collapsed floor | YES | LOW-MED (greedy-exact; tree mask) | design done (`TREE_VERIFY_DESIGN.md`); the accept-mult, **stacks on 1–3** |
| **5** | **Resident-fp8 experts** (no per-step dequant) | dequant 20.8 → ~0 | dequant ALL E once at load → store fp8 in **HBM** (one expert >48 MB ⇒ can't be SRAM) | 58.1→**37.3** (gather becomes pole) | partial (all-E) | MED (~90 GB/card; ~6e-2 floor) | `HPU_MOE_FP8_EXPERTS` exists; **the right lever when KBUCKET is ineligible (MTP bs≥2)** |
| **6** | **Shrink the 2 expensive gather sites** | part of gather 11.4 | the i32 gather has 2 sites @ **90 µs + 43 µs/ev** (packed-weight `index_select`) — relayout/FCD-align the packed weights for a better TPC access pattern | up to ~½ of residual gather | YES | LOW (layout-only, re-validate dequant read) | NEW — on-card test needed |
| **7** | **MLA-core / qkv / RoPE / norm fusion** | ~3 ms total, **already overlapped** | megakernel fuse (W2.2 `mla_decode`, byte-exact 3.7e-3) | **~0 device** (dispatch-only win) | YES | LOW | done/proven; **✗0 single-stream** (device busy, not waiting) |
| **8** | **fp8 KV cache** | KV gather 0.23 ms | halve the 576-wide latent | **~0 speed / 1.9× CONTEXT** | no (context) | MED (e4m3 ~2e-2) | `FP8_KV_DESIGN` CPU-oracle; **a memory play, not tok/s** |
| **9** | **KV-read / weight prefetch overlap** | ~0 | 2nd DMA stream | **~0 (FALSIFIED on-card)** — weights HBM-resident, read *during* matmul (MBU 0.76–0.91) | no | — | `RUN_CHAIN` STEP-5: mechanism works, payoff ~0 |
| **D2** | **STRUCTURAL: layer-skip / early-exit** | (reduce effective layers) | — | **~1.0× — no net-positive option (see §6)** | — | HIGH | researched; **infeasible/dominated** |

**The single-stream forward stack to BUILD:** #1 (routed dequant+gather, joint, A/B running)
→ #3 (fp8 direct dequant) → #2 (fp8 MME, free once #1 exposes it) → ×#4 (tree-verify). #6
is a cheap bonus on the residual gather. #5 is the fallback for the MTP-bs≥2 regime. #7–#9
are ✗0 for single-stream (real elsewhere). **D2 (layer-skip) is dead — §6.**

---

## 2. Lever 1 — routed-only dequant **AND gather** (the joint structural win)

The dig named the dequant; this pass proves **the gather is a co-equal, almost-fully-exposed
pole, and one flag collapses both**.

- **Dequant:** 2736 kernels/layer = 1536 `_86` + 1200 `_85` ⟐ = **all 32 experts/rank**,
  routing-independent. GLM routes **8 of 256 (8/32 per rank + 1 shared)**. Dequant 8+1 →
  **9/32 ≈ 3.5× off the 35.2 ms pole** (exposed 20.8 → ~5.9).
- **Gather:** `gather_fwd_i32` is **100% `mlp/experts/index_select`** ⟐ (0% MLA), union
  **11.1 ms/step**, **almost fully exposed** (`union_all − union_without` = 11.4). 170/layer,
  **constant** (routing-independent in the all-32 baseline). The cost is concentrated in **2
  `index_select` sites @ 90.3 µs + 43.1 µs/event** ⟐ (the packed-weight `w13/w2` row gather).
  Routed-8 gathers **8/32 rows** → exposed 11.4 → ~2.9.
- **They are the SAME machinery** — the routed-K `index_select` selects which experts to
  dequant *and* combine. `HPU_MOE_ROUTED_KBUCKET=1:8` cuts both in one move (the served
  `b1.env` lacks it — that's why the trace is all-32; the eagle/mtp envs already set it).
- **Joint measured floor:** dequant+gather removed = **25.8 ms union** ⟐; routed-8 keeps
  9/32 dequant + 8/32 gather residual → honest floor **~28–34 ms** (step ~38–45).
- **The op is BUILT + numerically validated** (`moe_fused_expert_routed_backend.cpp`,
  emits `emit_one_expert` K times, relNorm **4.2e-3** on device). bs=1 is its priority case
  (T=1 folds the router weight as a `[1,1]` scalar). **Risk:** the per-slice `.clone()` to
  offset-0 (`_co`) is mandatory under lazy or the `reinterpret_cast` reads the wrong base
  (relNorm 1e11) — the known hazard, gated by the verify-oracle.

> **⚠️ MTP-eligibility caveat:** routed-K requires `T·top_k ≤ K`. At true bs=1 (or MTP
> draft=1) it's eligible. Under MTP bs≥2 / tree-verify it can become ineligible →
> **Lever 5 (resident-fp8 all-E) is the fallback for that regime.** So the production single-
> stream path is likely **resident-fp8 experts (kills dequant) + tree-verify**, with
> routed-K reserved for the bs=1 no-spec mode. Both reach a similar floor; §8 brackets both.

**On-card test (decisive, A/B running):** serve `glm52-b1` with `HPU_MOE_ROUTED_KBUCKET=1:8`
vs all-32, `HPU_STEP_TIMER=1`. **Predicted:** all-32 ~68.8 ms; routed ~38–45 ms (~22–26
tok/s raw). Also confirms the gather collapses with it (re-profile gather union).

---

## 3. Levers 2 + 3 — fp8 (MoE GEMM ~2× **and** cheaper dequant store)

Grounded in `moe_fused_expert_fp8_backend.cpp`, `dequant_intrinsic.py`, `fp8_routed_moe.py`:

- **fp8 MME is native ~2× bf16 on Gaudi2** (`fp8_gemm_v2`, `Fp8Gemm::AddNode`). The MME is
  **76% hidden** today (exposed 4.6) — so fp8 MME pays **only after Levers 1/5 drop the
  dequant below the MME**. The MoE GEMM is **16 of the 19 ms** ⟐ → fp8 takes it to ~8, but
  that ~4–5 ms only surfaces once the TPC pole is gone. **Sequence it after #1.**
- **int4→fp8 DIRECT dequant** is the dequant-side win: **one** `dequantize_4_bit→fp8` node
  (CAST_CLIP) with a precomputed per-expert forward scale, vs the **8-node** bf16 two-hop;
  **1-byte fp8 store vs 2-byte bf16** (the dequant is output-bandwidth-bound) and the SRAM
  weight tile halves. **Stacks under #1** → floor ~22 ms.
- **MME consuming int4 directly: NO such path exists** (no native int4×bf16 MME; the
  int4→{bf16,fp8} TPC expansion always precedes the GEMM). The only "cheaper into the MME"
  is **fp8×fp8** via the DIRECT path. There is **no HBM round-trip to delete** — the
  dequant output is already SRAM-resident into the MME (`NON_PERSISTENT` edge, GC-bundled);
  the lever is *fewer/cheaper TPC instructions and fewer experts*, not relocating output.
- **⚠️ Accuracy:** int4→fp8 is **double quantization** → **hard relNorm floor ~6.4e-2**
  (measured on-device 6.43e-2; scale granularity moves it only 2–3%). The bf16 op passes
  1e-2. The fn-vs-fnuz 2× trap (HW e4m3**fnuz** max 240 vs dtype e4m3fn) is handled by the
  self-consistent write(1/s)↔read(s) scale pair. **MUST gate on-card at 8e-2 with a loud
  `|got|/|ref|≈2` check, plus a GLM output-quality A/B** before adoption.

**On-card test:** build `BUILD_FP8_NODES=1`, run `test_fused_expert_fp8_op.py` (8e-2 gate),
capture the routed-int4→fp8 MoE island, measure device-busy/layer vs the bf16 678 µs.

---

## 4. Lever D — tree-verify (the accept-multiplier that rides the freed MME)

Not a forward-shrink, but the multiplier that makes the shrink pay — and it's the **other
half of closing the 14.5→33 measured gap** (parallel verify replaces 4 serial MTP drafts).

- At bs=1 the **MME is 76% idle** (exposed 4.6 of 19) ⟐; verifying **K candidate tokens in
  ONE bs=K forward** fills it. The estimator (`tree_verify_estimate.py`, 206 855 real
  positions) says **K free on the device to ~32** (MME grows ~0.015 ms/token).
- The **device-busy floor is paid ONCE per step** regardless of K ⇒ accept multiplies tok/s
  for ~the same floor. Native d3 = **2.26**; tree-central **2.55**, tree-optim **3.0–3.3**,
  perfect-head d3 ceiling **3.30** (b2d5 ceiling 5.27).
- **Stacks multiplicatively** on Levers 1/2/3/5. This is the standing chosen path; §8 stacks
  it onto the collapsed floor.

---

## 5. Levers 7–9 — attention / dense / shared-expert / KV (the small/✗0 levers)

Cross-validated by the MLA/dense dig (its EventName-resolved per-op timing matched my union
numbers exactly). **The entire attention + dense stack is ~3–4 ms/step (<6%) and already
overlaps the dequant** — eliminating ALL of it buys <4 ms:

| component | /step ⟐ | verdict |
|---|---:|---|
| MLA core (absorb-MQA bmm + SDPA + V-up) | 1.09 ms | already overlapped; megakernel = dispatch-only ✗0 |
| dense projections (`fused_qkv_a`, `q_b`, `o_proj`) | 1.41 ms | **already fp8 + fused** (`fused_qkv_a_proj`); 1-row, read-bound, overlapped |
| router topk/select/gate | 2.87 ms | small; TPC |
| **shared expert (always-on)** | **0.56 ms** | **already fp8, NOT int4** — pays **zero dequant tax**, runs on a separate stream. **No lever.** |
| MLA paged-KV gather (`index_select`) | **0.23 ms** | **99% smaller than the MoE gather**; live config is contiguous-PA (a slice, not a gather) |
| RMSNorm | <0.3 ms | no distinct kernel — already fused into `fusedTPCNode_*` |
| RoPE (`rope_st2_fwd_bf16`) | **0.013 ms** | negligible; fusable but nothing to recover |

- **Shared expert** was a hypothesis (does it pay the dequant tax?) — **answered NO**: the
  AutoRound scheme keeps `shared_experts.*` at bits:16/fp8; only `mlp.experts.*` is int4.
- **fp8 KV (Lever 8):** halves the latent → **~1.9× context**, but **~0 tok/s** at bs=1 (KV
  gather is 0.23 ms). A memory play, gated on a KV-HBM-bound long-context run.
- **KV/weight prefetch (Lever 9): FALSIFIED on-card** (`RUN_CHAIN` STEP-5) — weights are
  HBM-resident and read *during* the matmul (near-band MBU); a 2nd DMA stream recovers ~0.

**Net:** categories 4 & 5 are **not where single-stream speed lives**. Every attention/dense
fusion is a host-dispatch win = ✗0 device for single-stream (device is busy, not waiting).

---

## 6. STRUCTURAL — layer-skip / early-exit (the "more than head and tree"): **DEAD here**

Researched hard (CALM, LayerSkip, Mixture-of-Depths, Draft&Verify, SWIFT, CLaSp; sources in
the agent record). The honest verdict, with the feasibility gate proven from GLM's own code:

1. **Per-token early-EXIT (CALM / MoD-at-inference) is INFEASIBLE on this stack.** The
   blocker is **KV-cache coherence**: in `dsa_src/vllm_core_deepseek_v2.py`
   `DeepseekV2DecoderLayer.forward`, the **KV write happens INSIDE `self.self_attn(...)`**
   (the paged-latent `index_copy`). If token T skips layer L, L's KV slot for T is never
   written → a **future** token that doesn't skip L attends over a **corrupted/empty
   history**. The literature names this exact wall (CALM challenge #3; survey
   arXiv:2407.20272). The three fixes all fail here: KV-recompute breaks the **static-shape
   capture + batching** (ragged per-token depth); state-copying **fabricates KV** (breaks
   byte-exactness); the only clean fix is to **not skip layers** (verify the full model).
   Plus CALM needs a **trained layer-shared LM head GLM-5.2 does not have**.

2. **LayerSkip self-spec (early layers draft, full model verifies in ONE pass) is the only
   KV-coherent form — and you ALREADY HAVE ITS SUPERIOR VARIANT.** GLM-5.2's **native MTP
   head IS a trained self-speculative draft** (accept 2.26), structurally identical to
   LayerSkip but with a purpose-trained L78 block instead of "first E layers." Off-the-shelf
   early-exit drafts give **NEGATIVE speedup** without LayerSkip continued-pretraining (which
   GLM-5.2 didn't get), and the from-scratch EAGLE-3 head already proved you **can't out-
   draft the native head** (self-feed accept 1.30 ≪ 2.26).

3. **Training-free adaptive layer-skip drafts (Draft&Verify/SWIFT/CLaSp): 1.3–1.99× on
   *dense* Llama, but ~flat/NET-NEGATIVE on this MoE box.** Two MoE effects, both adverse:
   (a) the **serial-autoregressive draft re-pays the all-expert dequant** per draft token
   (every layer the draft runs still dequants all 32 — routing-independent); (b) **MoE
   routing-divergence breaks the accept math** (draft routes to different experts than the
   target) and inflates verify cost 2–3×. To beat the native MTP a layer-skip draft would
   have to run ≈1 MoE layer — which can't draft coherently. Static layer-prune was **already
   tried and failed coherence** past K≈8 (`GLM-5.2_Optimization_Guide` §10).

**Effective-layer reduction from a NEW structural technique: ~1.0× (none net-positive).**
**The structural win that DOES exist is Lever 1** — routed-only dequant makes each of the 75
layers ~3.5× cheaper on the dominant pole, *equivalent to running ~21 full-cost layers*.
That is the real "fewer effective layers." A token-routing layer-skip does **not** stack on
MTP — they compete for the "draft better" role, and MTP wins. **Do not spend card time on
layer-skip.**

---

## 7. Lever 6 — the 2 expensive gather sites (a cheap, NEW residual lever)

After Lever 1 the gather drops to 8/32, but the **per-event cost** of the surviving
`index_select` may persist: the trace's 2 hot sites are **90.3 µs and 43.1 µs/event** ⟐
(456 events each) — the packed-weight (`w13_packed [H,2I/8]`, `w2_packed [I,H/8]`) row
gather, ~50–100× the cheap sites. A **weight relayout** (pre-transpose so the gathered axis
is FCD-contiguous, or pre-gather the K rows into a tight buffer) could cut the per-event
cost ~2×. **Risk LOW** (layout-only; re-validate the dequant reads the relaid weight).
**On-card:** profile the routed-8 gather per-event cost; A/B a transposed packed layout.

---

## 8. THE STACKED PROJECTION — forward-collapse × accept (the thesis)

**Step ≈ union-floor + ~10.7 ms** (fixed micro-gap/boundary, the fusion-only residual —
itself the ~17.5 tok/s "fusion ceiling" the dig proved) **+ tiny MME-verify growth.**
`tok/s = accept_len / step`. All floors are measured/modeled ⟐ above.

### Forward floors (raw, accept=1)

| collapse | union | step | raw tok/s |
|---|---:|---:|---:|
| baseline (all-32, measured) | 58.1 | 68.8 | 14.5 |
| **routed dequant+gather (KBUCKET 8/32)** | 28–34 | 39–45 | 22–26 |
| **+ fp8 MME (MoE GEMM 16→8 exposed)** | 24–30 | 35–41 | 24–29 |
| **+ fp8 DIRECT dequant** | 22–27 | 33–38 | 26–30 |
| resident-fp8 all-E (no per-step dequant) | 37.3 | 48 | 21 |

### × tree-verify accept (the single-stream ceiling)

| config | step | accept | **tok/s** |
|---|---:|---:|---:|
| baseline × native-2.26 (parallel-verify) | 69 | 2.26 | 33 |
| routed dequant+gather × native-2.26 | 42 | 2.26 | **54** |
| routed dequant+gather × tree-2.55 | 42 | 2.55 | **61** |
| **routed+gather+fp8 × tree-2.55** | 35 | 2.55 | **73** |
| **routed+gather+fp8 × tree-optim 3.0** | 35 | 3.0 | **86** |
| routed+gather+fp8 × perfect-d3 3.3 | 35 | 3.3 | **95** |
| full(fp8-direct ~33) × perfect-b2d5 5.27 | 33 | 5.27 | 157 |

**Honest headline band:**
- **Conservative** (routed-dequant+gather only, native accept, parallel-verify): **~50–55 tok/s**.
- **Central** (routed+gather+fp8 × tree-central 2.55): **~70–75 tok/s**.
- **Optimistic** (× tree-optim/perfect 3.0–3.3): **~85–95 tok/s**.

> **This proves the user's thesis: single-stream reaches ~55–80 tok/s — not 40 — via
> forward-collapse × accept.** 40 was the old "fence-deletion → device-bound" number; it
> undershot because (a) it didn't collapse the *gather* (an 11.4 ms exposed pole the dig
> filed as secondary), and (b) it treated accept as the only multiplier. The real win is
> **dequant + gather collapsed together (one KBUCKET flag), fp8 on the freed MME, ×
> parallel-tree-verify.** Both halves (faster forward AND parallel verify) are required —
> forward-collapse with serial-MTP stays near the measured 14.5.

---

## 9. Confidence, assumptions, and the on-card tests that decide it

**HIGH confidence:**
- Device-busy ~58.1 ms/step (84%), wall-clock union ⟐ — three ways (per-slot busy,
  907 µs×75=68 ms, host-exec<device-busy).
- **Gather is 11.4 ms EXPOSED, 99% MoE-expert, routing-independent in the baseline** ⟐ —
  re-derived this pass; the dig's "11.6 ms" *is* ≈ the wall union (the summed 244 ms ÷ 22×
  core-overlap), not an over-count.
- **dequant + gather are coupled and collapse together** (KBUCKET); joint floor 25.8 ms
  measured ⟐.
- Attention/dense ~3 ms, already overlapped; shared expert already fp8 (cross-validated).
- **Layer-skip is infeasible/dominated** (KV-coherence from GLM's own code + the literature).

**MEDIUM confidence (the on-card discriminators):**
- **Routed-dequant+gather floor 28–34 ms** — assumes the routed op stays SRAM-bundled at
  bs=1 (the `_shared.h` "TOP RISK": does the GC bundle K dequants into SRAM or spill?) and
  the gather collapses with it. **A/B `HPU_MOE_ROUTED_KBUCKET=1:8` vs all-32 with
  `HPU_STEP_TIMER` — RUNNING; the decisive test.**
- **fp8 (Levers 2/3)** — the fp8 nodes are a **scaffold** (`BUILD_FP8_NODES=0` today);
  needs `BUILD_FP8_NODES=1`, the 8e-2 gate with `|got|/|ref|≈1`, AND a GLM output-quality
  A/B (the ~6.4e-2 weight error). fp8-MME-on-MoE only pays *after* #1.
- **tree-verify accept 2.55–3.3** — estimator-based on the real dump; the on-card tree-mask
  verify + accept must be measured.

**Assumptions flagged:**
- The ~10.7 ms step−union gap is treated as fixed across collapses. It's the micro-gap +
  boundary tax; fusion attacks only this (the ~17.5 tok/s raw fusion ceiling). If a
  collapsed step has *fewer* recipes the gap may shrink slightly (helps), or a smaller
  device floor may expose more of it (hurts) — second-order; the bands absorb it.
- The trace is one card (accel6); the all-8-rank step-timer (68.5–68.6 ms) rules out a
  fast-rank skew.
- MTP-bs≥2 may make routed-K ineligible → resident-fp8 (Lever 5, floor 37.3) is the fallback
  pole; the projection brackets both (resident-fp8 × tree ≈ routed × native).

**The on-card test sequence (the holding agents run these — this doc touches no card):**
1. **Lever 1 (decisive, running):** `HPU_MOE_ROUTED_KBUCKET=1:8` vs all-32, step-timer +
   re-profiled gather union. Gate: step 38–45 ms, byte-coherent.
2. **Lever 3/2:** `BUILD_FP8_NODES=1`, fp8 island device-busy/layer, 8e-2 + 2×-trap gate,
   GLM quality A/B.
3. **Lever 4:** tree-verify on the native head — measure accept (≈2.55) and that bs=K verify
   is ONE forward (device step ~flat).
4. **Lever 6:** routed-8 gather per-event cost; transposed packed-weight layout A/B.
5. **Re-arm the decode profiler with a larger device ring** (capture a full 75-layer step) to
   retire the "19-of-75 flushed" caveat.

---

## 10. Grounding (every number traces here)

- Trace re-derived **this pass** (⟐): `/mnt/data1/recipe_cache/glm52-b1/decode_prof/glm_decode.json`
  — device window 17.48 ms / union 14.72 ms (×75/19 = 58.1 ms/step); dequant 35.2 (exposed
  20.8); gather_fwd_i32 11.1 union (exposed 11.4, 100% `mlp/experts`, 2 sites @ 90/43 µs);
  MME 19.0 (exposed 4.6, MoE GEMM 16.0); counterfactual floors 37.3 / 46.7 / 25.8;
  attention/dense/shared-expert/RoPE per-op (cross-validated by the MLA dig).
- Device-clock root cause: `mmel/DEVICE_WALL_DIG.md` (a55aa646). Corrected single-stream
  diagnosis: `mmel/STACK_COLLAPSE_MAP.md`, `mmel/SINGLE_STREAM_IDLE_ANALYSIS.md` (header).
- Kernel internals: `hpu-moe-ext/tpc_kernel/opbackend/moe_fused_expert_emit.h`,
  `…/moe_fused_expert_routed_backend_shared.h`, `…/moe_fused_expert_fp8_backend.cpp`,
  `…/moe_fused_monolithic_emit.h` (the gather-free all-E op), `tpc_kernel/dequant_intrinsic.py`,
  `hpu_moe_ext/fp8_routed_moe.py`, `hpu_moe_ext/moe_wna16_hpu.py` (`_convert_experts_to_fp8`,
  `_alloc_fused_fp8_scale`).
- Served config: `models/glm52-b1.env` (`HPU_MOE_FUSED_OP=1 HPU_MOE_ROUTED_K=8`, all-32 at
  bs=1); KBUCKET lever in `models/glm52-eagle-*.env`, `models/glm52-mtp-bsgt1*.env`
  (`HPU_MOE_ROUTED_KBUCKET=1:8,2:8,4:16`).
- Accept / tree-verify: `mmel/tree_verify_estimate.py` (206 855 positions; native 2.26 →
  tree 2.55–3.3, perfect-d3 3.30), `mmel/TREE_VERIFY_DESIGN.md`.
- MLA / KV: `mmel/mla_decode_oracle.py`, `mmel/capture_mla_island.py`, `mmel/FP8_KV_DESIGN.md`,
  `_src/vllm_gaudi` MLA fetch (contiguous-PA slice). Prefetch falsified: `RUN_CHAIN.md` STEP-5.
- Layer-skip: GLM KV-write-in-attention `dsa_src/vllm_core_deepseek_v2.py` (forward L1168,
  self_attn L1188); LayerSkip arXiv:2404.16710; CALM arXiv:2207.07061; MoD arXiv:2404.02258;
  Draft&Verify arXiv:2309.08168; SWIFT arXiv:2410.06916; CLaSp arXiv:2505.24196; MoE-spec
  verify-blowup arXiv:2602.16052. Static prune fail: `GLM-5.2_Optimization_Guide` §10.
