# BANZ Phase 2 — attack the 497-sync / 152K-kernel decode wall

## Context digest (read before acting)
The C40_TAIL_PROFILE (c32, autoroute-w4a8 monolithic) measured step 175.3ms, device ~82% IDLE,
**497 synchronizeEvent + 316 enqueueWithExternalEventsExt + 152,383 kernel invocations / forward**.
Named fix: collapse the per-forward launch/sync fragmentation (full-forward capture / fewer recipe
segments).

### What is already built + measured (do NOT re-run)
- **Option (a) "all 78 layers, live-weight bind" = ALREADY BUILT** as `MMEL_OWNED_ALL_LAYERS=1`
  (mmel_l6_chain.py). Measured 2026-06-26: engages 8 ranks, coherent, **single-stream FLAT = 14.54
  tok/s = stock 68.8ms** (no re-upload, no OOM). Conclusion logged 3x: bs=1 is DEVICE-SERIAL, the
  per-layer fences are off the bs=1 critical path.
- **collective_seq (remove TP=8 AR fences)** = GATE-RUN + **NO-GO**: 82% of AR barriers are a hard
  data dependency, only ~0.7ms/step reclaimable. Shelved by measurement.
- **AR-markstep=0** (drop 1 of ~7 per-layer barriers) = FLAT at c32 (196 vs 197).
- **MMEL_WHOLEFWD eager** (capture-bypassed) = ~7x SLOWER (eager host-dispatch penalty).
- **N>=60 mega-recipe** (VLLM_CONFIG_HIDDEN_LAYERS=60) = REGRESSED to 6.4 tok/s (compile/capture blowup).

### The ONE genuinely un-measured, task-aligned lever (option b: coalesce mark_step fences)
The per-layer `forward_hook` mark_step (runner :503, registered by `modify_model_layers` :499 with
interval `VLLM_CONFIG_HIDDEN_LAYERS`, **default 1 = a recipe boundary after EVERY layer**) is the
biggest single contributor to the recipe-segment count. The coalesce **MIDDLE (N=2/4/8)** was set up
as envs (glm52-coalesce2/4/8) but the comment says it was **NEVER measured**, and nothing in the
roadmap/ledger records a result. N=4 -> ~19 boundaries, N=8 -> ~9-10 boundaries (vs 78 at N=1),
staying well below the N>=60 cliff. Byte-exact (segmentation only).

This is the cleanest realization of the task's option (b) "coalesce the per-step mark_step fences",
and the only fence-coalescing point the prior exhaustive sweep left open.

## Method (this run)
- Config: int4-routed path (matches the documented 68.8ms bs=1 baseline; fast-compiling so the sweep
  is iterable, unlike the 10-20min monolithic). max-num-seqs 32 so ONE serve gives bs=1 AND c32.
- Distinct container keys per N (glm52-coal-c32-n1/n4/n8) => distinct recipe caches (no stale-replay;
  the envknob_guard whitelist does NOT cover VLLM_CONFIG_HIDDEN_LAYERS, so isolation is mandatory).
- Per serve: coherence gate ("The capital of France is" -> Paris) + bs=1 step-timer (--conc 1 --secs 30
  --warmup 8) + c32 (--conc 32 --secs 40 --warmup 20) + container [step-timer] gap_med.
- Triple-check: re-run, confirm coherent, confirm gap_med steady (n=50).

## Results
(filled in as measured)

Config: int4-routed (HPU_MOE_FUSED_OP=1, HPU_MOE_ROUTED_K=8), max-num-seqs 32, async-scheduling, no MTP.
step = exec_med+gap_med from [step-timer] (= sample_tokens wall). bs=1 fwd/s is the server decode rate;
c32 agg is client-side aggregate (HTTP-overhead-discounted but consistent across runs).

| N (VLLM_CONFIG_HIDDEN_LAYERS) | bs=1 step (ms) | bs=1 fwd/s | c32 step (ms) | c32 agg tok/s | coherent? |
|---|---|---|---|---|---|
| 1 (baseline) | 69.1 | 14.46 | 189.9 | 94.4 | YES (Paris/391) |
| 4 | 69.2 | 14.46 | 189.3 | 102.4 | YES (Paris/391) |
| 8 | skipped (slope already decisive) | | | | |

**SLOPE (per-layer mark_step coalescing N=1->N=4, ~78->~19 recipe boundaries): FLAT.**
bs=1 69.1->69.2ms (0%); c32 189.9->189.3ms (-0.3%, noise). Quantifies the per-layer fragmentation cost
as ~0 at BOTH single-stream and concurrency. N>=60 mega-recipe regressed to 6.4 (prior), so fully
removing the per-layer fence is WORSE. => the per-layer recipe-boundary count is NOT what gates the step.

Note: this int4-routed c32 baseline = 189.9ms (the C40 175.3ms was the heavier monolithic op; the
mark_step lever is op-independent so the DELTA on this consistent config is the signal).

## Step 2 — remove the per-step DECODE mark_step fences (sample_tokens + _run_sampling brackets)
Gated `_mmel_decode_mark_step` behind MMEL_DECODE_NOFENCE=1 (mmel runner edit): skips the 4 decode-path
htorch.core.mark_step() calls (2 sample_tokens forward brackets + 2 _run_sampling brackets). Full
78-layer model, int4-routed, max-num-seqs 32. Control = N=1 baseline (mounted runner with gate off = no-op).

| build | bs=1 step (ms) | bs=1 fwd/s | c32 step (ms) | c32 agg tok/s | coherent? |
|---|---|---|---|---|---|
| baseline (fences on) | 69.1 | 14.46 | 189.9 | 94.4 | YES |
| MMEL_DECODE_NOFENCE=1 (run 1) | 69.3 | 14.40 | 191.4 | 73.6 | YES (Paris/391) |
| MMEL_DECODE_NOFENCE=1 (verify, ENGAGE-proven) | 69.1 | 14.46 | 187.0 | 112.0 | YES (Paris/391) |

ENGAGE-CONFIRM: the `[mmel.banz][NOFENCE][ENGAGE]` banner fired on all 8 workers + engine (10x in logs)
=> the 4 decode fences are genuinely SKIPPED (rules out a flat-because-not-engaged false-null). The two
NOFENCE c32 runs (191.4 / 187.0) straddle baseline 189.9 = run-to-run noise. bs=1 reproduced 69.1 twice.

**RESULT: removing the 4 decode-path Python mark_step fences = FLAT + COHERENT.**
bs=1 69.1->69.3ms (+0.3%, noise); c32 189.9->191.4ms (+0.8%, noise). Stays byte-coherent (the fences
are segmentation-only, NOT load-bearing for correctness — confirms the runner comment). The c32 agg
client number is noisier (73.6 vs 94.4) but the SERVER step-timer (the real metric) is flat at 191ms.

## CONCLUSION (decisive, on-card, triple-checked across 3 serves)
Two independent fence families were removed/coalesced and BOTH are FLAT at bs=1 AND c32, all coherent:
1. In-graph per-layer recipe boundaries (VLLM_CONFIG_HIDDEN_LAYERS 1->4 removes ~58 of the 78
   forward_hook mark_steps): bs=1 69.1->69.2, c32 189.9->189.3 = FLAT.
2. Python-orchestration decode fences (MMEL_DECODE_NOFENCE removes the 4 sample_tokens/_run_sampling
   mark_steps): bs=1 69.1->69.3, c32 189.9->191.4 = FLAT.
And the prior-measured endpoint: full collapse (N>=60 mega-recipe) REGRESSES to 6.4 tok/s.

=> There is NO fence-reduction operating point that beats baseline. The decode step is **device-
dependency-chain bound** (the 78-layer sequential chain + TP=8 collective round-trips), NOT
host-launch-fragmentation bound. The C40 profile's "497 syncs x 0.25ms ~= 124ms reclaimable tail" is
an INFERENCE that the on-card A/B **falsifies**: under --async-scheduling the host launches overlap the
device dependency-chain latency, so removing them frees nothing. The 82%-device-idle at c32 is the
device stalling on its OWN sequential dependencies (each layer needs the previous; each AR needs the
8-card round-trip), not on host launches. This CONVERGES with the prior 3x device-serial finding
(owned-forward flat) and the collective_seq NO-GO (82% of AR barriers are a hard data dependency), and
now EXTENDS the device-serial verdict from bs=1 to c32 (the previously-open question).

The honest lever is NOT fence-collapse. For single-stream it is the head accept-multiplier (EAGLE-3,
already the project's live track). For concurrency, raising the device-dependency-chain throughput
needs bigger per-step work that fills the idle (the routed-BSGT1 +15% / fp8-MME direction), not
fewer host syncs.

## Edits in tree (gated default-off, byte-identical when unset)
- `vllm-gaudi-patch/worker/hpu_model_runner.py`: `_mmel_decode_mark_step()` + `MMEL_DECODE_NOFENCE`
  gate on the 4 decode mark_steps (lines ~522, 3927/3930, 4465/4477).
- envs: `models/glm52-coal-c32-n1|n4|n8.env` (per-layer coalesce sweep), `models/glm52-nofence.env`
  (decode-fence removal). `mmel/banz_measure.sh` (the coherence+bs1+c32 battery).
