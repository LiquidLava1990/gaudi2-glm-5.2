# Step-Lease P0 Verdict — GLM-5.2 triple, fresh on-card 2026-07-01

Run 1 of the model-wide step-lease plan. Measured the CHAMPION `glm52-triple-c128` (W4A8 mono +
fp8-KV + depth-skip K8, TP=8, lazy) with the existing profiler stack (HPU_STEP_TIMER + HPU_STEP_SPLIT
+ HPU_ENGINE_STEP_SPLIT + HPU_PROFILE_DECODE — all already built in hpu-moe-ext/decode_profiler_patch.py).
No new profiler was built; the plan's null/tiny/fake ladder was replaced by the engine-step-split gap
attribution + the device-op census, which are more direct and needed no synthetic models.

## Headline (clean, no profiler overhead)
| regime | step | tok/s | engine schedule+update+disp+samp | engine wait_other | worker fwd-dispatch | worker gap |
|---|---|---|---|---|---|---|
| **c1 (SS)** | 63.4 ms | 15.8 | **0.2 ms** | **63.2 ms (99.7%)** | ~35 ms | ~28 ms |
| **c32**     | 169.8 ms | 147 agg / 180 dec / 5.73 per-user | **0.5 ms** | **169.1 ms (99.6%)** | 27 ms (dispatch) | 139 ms |

## Device-op census at c32 (HPU_PROFILE_DECODE, 60 fwds; ABSOLUTE ms profiler-inflated, COUNTS are real)
- `synchronizeEvent` ×43,201 = **720 / forward**  (90.7% of profiled time = host sync-WAIT, not compute)
- `eventRecord` ×43,437 = 724/fwd ; `enqueueWithExternalEventsExt` ×28,799 = 480/fwd ; `streamWaitEvent` ×26,137 = 436/fwd
- `hcclAllReduce` ×12,831 = **213 all-reduce / fwd** ; `fused_kernel_*bf16` ×207,360 = **3,456 kernel launches / fwd**
- Real device COMPUTE (fused kernels + GEMM + collective + cast + gather) ≈ **~63 ms / fwd** of the 170 ms step.

## Verdict — the decode "lease" is TWO different walls (fresh-measured, no stale trace)
1. **bs=1 (SS) = device-forward + output-tail bound.** engine wait_other = 63.2 ms (99.7%), scheduler
   = 0.2 ms. Step = ~35 ms forward + ~28 ms sampler/output/next-token tail. NOT host-scheduler-bound.
   → **Only SS lever = accept-multiplier (verify K tokens / forward).** (Run 7.) Cheaper forward/format is secondary.
2. **c32 (concurrency) = HOST LAUNCH/SYNC FRAGMENTATION.** The forward is ~700 host-synchronized
   kernel islands (720 synchronizeEvent + 480 enqueue + 3,456 kernel launches + 213 all-reduce per fwd).
   Device compute ~63 ms drains across a 170 ms step → device idle >60%, serialized by the host relaunching
   each island. engine schedule+update = 0.5 ms → the host SCHEDULER is NOT the wall.

## What this KILLS (confirmed dead by direct measurement, stop chasing)
- async-overlap-the-scheduler (#4442), sampler opt, vocab-sort tail, input-prep opt, host-tail opt —
  schedule+update+dispatch+sample = **0.5–0.6 ms at both bs=1 and c32**. Nothing to overlap.
- The "rank-0 sampler 136 ms" theory — sampler (`_run_sampling`) = **0.6 ms**. Dead (was a sync-flush timer artifact).

## What this VALIDATES (the real levers, priority-ordered by the data)
- **Concurrency:** cut the ~700 launches/syncs per forward (island consolidation / chain-capture /
  whole-forward or static-tail capture — Runs 4/5) AND/OR fill the >60% device-idle with INDEPENDENT
  work (MTP-accept at concurrency — Run 2; PP/microbatch — Run 6). All three attack the measured wall.
- **Single-stream:** accept-multiplier / multi-token verify (Run 7).
- Reconciles the memory contradiction: ⭐ "sync-gated at concurrency, chain-capture is the lever" =
  CONFIRMED at c32; "consolidation flat / device 83% busy" was a bs=1 result (serial 78-layer chain).
  ⚠️ STILL a hypothesis on-card: that collapsing islands RECOVERS wall-clock at concurrency (mega-recipe
  force-compile regressed before → MECHANISM matters: fewer *launches*, not one giant recipe). Runs 4/5/6 test it.

## Run 2/3 — MTP-at-concurrency vs the W4A8 triple champion (MEASURED, same tokps.py harness)
Champion no-MTP bar (glm52-triple-c128, decode_agg tok/s): c8=50.4 c16=96.3 c32=182.5 c48=235.4
c64=296.9 c96=363.9 c128=433.7 (step 156→211 ms; matches the memory record 425@c128). Coherent.
- **MTP-conc LOSES / is unstable vs the champion:** measured MTP c8 decode=43.2 < champion 50.4;
  MTP c≥16 HANGS on the current build (shm "cancelled" / worker deadlock on the bs>1 verify-bucket
  mid-stream capture) — reproduced on BOTH the widened (max-num-seqs 64) AND the proven (max-num-seqs
  32) config after the stale-recipe wipe recompiled against newer plugin source. Even the result-doc's
  working MTP numbers (c16=69, c32=127, engine-agg) are BELOW the champion (96, 182).
- ROOT of the earlier "MTP ~1.4×": that was vs the PLAIN-int4 baseline (89.6@c32) which the W4A8 triple
  (+52%) SUPERSEDED. MTP can't stack with W4A8/fp8-KV/depth-skip (memory: regresses; no disable-by-bs knob).
- **VERDICT: no MTP lane for concurrency.** The champion's EXISTING auto-switch (bs=1→routed-SS 15.8;
  bs≥2→W4A8 triple) is already the optimal policy among proven levers → Run 3 ships as-is (the champion).
  MTP's only niche is bs=1 (there it is ~flat: verify cost ≈ accept gain).
- The 167 ms wall is NOT beaten by MTP; the ceiling-raisers are island-consolidation (MLA-megakernel,
  metadata-leaf capture) and PP/microbatch (all attack the ~700-island / 213-all-reduce forward).

## Ceiling-raiser attempts (island-consolidation) — MEASURED, both LOSE. REFINES the P0 lever verdict.
- **MLA-megakernel (HPU_MLA_MEGAKERNEL=1):** B==1 validated (relNorm 0). B>1 first CRASHED — VERIFY strict
  block-table check (`.item()`/`.tolist()` at patch:289) is a LAZY-MATERIALIZATION FALSE-POSITIVE (the
  attention output was byte-exact, relNorm 1.17e-32; the *check* read garbage counts). Without VERIFY it
  ran COHERENT at B>1 (8/8 distinct concurrent prompts correct) but was 3-7× SLOWER (c32 536ms, c64 1255ms,
  c128 OOM) — the builder compacts each query to [B, MB_flat] (the batch SUM of blocks ~256@c32) instead of
  the tight per-query max, so SDPA runs O(B*total_KV) = quadratic. **I FIXED it:** added a capture-safe
  `HPU_MLA_MEGAKERNEL_MB_CAP` (tight MB = ceil(max_model_len/block_size), the CPU gate already validates
  the tight-MB path). With cap=9: coherent 8/8 + no more blowup (c32 536->195ms). BUT still a ~10-15%
  REGRESSION vs champion (mega/champ decode: c32 159.9/182.5, c64 261.7/296.9, c128 391.4/433.7). The
  fused megakernel op does MORE device compute than stock flat_pa; the launch-collapse doesn't overcome it.
  Fix retained in-tree (env-gated, default off) — a real latent-bug fix, not a win. Task/verdict: CLOSED.
- **Per-layer HPU-graph wrap (memory, 2026-06-30, prior session):** same math, fewer launches -> TIE at
  c32 (191 vs 196), incoherent at N=78 (bare-layer contextvar-metadata bug), all-reduce boundary irreducible.
- **REFINED P0 CONCLUSION:** the ~700 launches/213 all-reduces per forward are a SYMPTOM, but collapsing
  them does NOT recover throughput (per-layer-wrap TIE + megakernel REGRESS, both measured). The inter-island
  time is genuine device-serial dependency + all-reduce sync + closed-libSynapse reclaim fences, NOT
  reclaimable host-launch idle. => island-consolidation / static-tail-capture / capacity-padded-MoE-capture
  (plan Runs 4/5) are EMPIRICALLY DEAD as concurrency levers on this stack. The champion (433 dec@c128) is
  at/near the practical concurrency ceiling for the current TP=8 architecture.
- **The only REAL remaining levers (both multi-day builds, characterized not yet delivered):**
  1. CONCURRENCY: PP/microbatch (TP2xPP4) — the pipeline provides INDEPENDENT microbatch work to hide the
     TP all-reduce serialization (the one thing island-collapse can't touch). Memory 2026-07-01: deadlock
     CRACKED, eager PP RUNS but crawls (host-dispatch tax); graphed-PP win needs 2 specific untried fixes
     (hold the routed-op index_select as a recipe-input leaf; or return a plain Tensor + rebuild
     IntermediateTensors outside the graph). Highest concurrency ceiling, real mechanism.
  2. SINGLE-STREAM: accept-multiplier (verify K tokens/forward on the idle bs=1 MME). Native MTP at bs=1
     is ~flat (verify cost == accept gain); the win needs the tree/multi-candidate verify (hpu_eagle_tree +
     mmel/tree_verify) which has a stubborn re-seed/committed-KV bug (multi-session). Target 15.8 -> 25-40.

## Cross-model generality (the plan's thesis: this is model-wide, not GLM-specific)
The fragmentation is the MoE-island shape (route/gather/expert/all-reduce per layer × 78 layers). The dense
control `qwen36-27b` (TP=8, fp8, SAME runner+collective) runs SS ~36 tok/s (~28 ms step) — i.e. WITHOUT MoE
islands the per-step runner contract is small. So the wall is the MoE-island count, shared by GLM/M3/Kimi-class
MoEs (size/arch-scaled), NOT a fixed runner/Synapse lease. (Qwen dense = the plan's near-null baseline.)
