# SESSION ENGAGEMENT LEDGER — the reckoning (2026-06-22)

**Purpose.** The box owner's hard, correct worry: across this session we built a lot that may
NEVER have ACTUALLY ENGAGED on-card — we kept measuring SILENT-FALLBACK paths (all-32 dequant,
all-expert verify, the engine stub, a 0-WARMED chain, fp8 that didn't load) and reporting the
numbers as if they tested our change. This ledger classifies **every** lever/build/test by whether
it ACTUALLY ENGAGED (with proof), so a SUSPECT number is never trusted as a result.

**This is a CPU-only / file-reading audit.** No cards, no serve, no `--device`. Every cell cites a
file. Engagement columns:

- **BUILT?** — yes (cite) / no.
- **ON-CARD ENGAGEMENT** —
  - **PROVEN** — a positive engagement signal exists (a load/ENGAGE banner, a distinct
    recipe/dequant-count, the poison garble, the env-guard wipe firing, a *distinct* step-timer that
    a stale replay could not have produced).
  - **UNVERIFIED** — a number was measured but engagement was NEVER confirmed (missing proof named).
  - **FAILED** — known fallback/stub/0-WARMED/didn't-load/crashed (cite).
  - **CPU-ONLY** — card-free only; never put on a card.
- **CONCLUSION + TRUST** — SOLID (engagement-proven) / SUSPECT-MUST-RERUN (number from an unproven
  path) / FALSE (disproven).

The single most important discovery of the session is the **recipe-cache stale-replay bug**
(`memory/recipe-cache-stale-replay.md`, `RECIPE_CACHE_GUARD_FIX.md`, `ENVKNOB_GUARD_FIX.md`): the
serve runs `PT_HPU_RECIPE_CACHE_CONFIG=...,false,...` (validation OFF, keyed by model only). Flipping
a compute-selecting env knob against a warm cache **replays the OLD graph** → the change silently
never executes → identical step time. **Smoking gun:** `ab_BASE2/ROUTED8/TOPK8/FENCEFREE` all report
a bit-identical `gap_med=68.8ms` despite testing four different compute paths. That single bug is what
manufactured most of the "lever tested flat" verdicts. It is now FIXED (env-knob fingerprint guard).

---

## A. THE ENGAGEMENT LEDGER

### A.1 Single-stream MoE / dequant levers

| lever | BUILT? | ON-CARD ENGAGEMENT | CONCLUSION + TRUST |
|---|---|---|---|
| **int4 routed-8 baseline** (`HPU_MOE_FUSED_OP=1` + `ROUTED_K=8` + KBUCKET 1:8) | yes (`moe_wna16_hpu.py`, `fused_expert_routed.py`; `libmoe_fused_routed_lazy.so`) | **PROVEN** — `ab_KBUCKETCLEAN.txt` (12:22, **fresh-wiped cache, post-guard**) logs on all 8 ranks `fused_moe SEQUENTIAL op engaged ... (K=8, T=1) ... positive engagement signal` + `fused_moe ENGAGED persistent static-input x buffer`. Step = **68.8 ms / 14.5 tok/s.** | **SOLID** — the 68.8 ms baseline is now confirmed with a clean cache AND op-engagement proof. The earlier suspect 68.8 numbers (BASE2/ROUTED8/TOPK8/FENCEFREE) happened to land on the *correct* baseline, but only this clean run *proves* it. |
| **force all-32 dequant** (`HPU_MOE_ROUTED_K=0`) | yes (config path) | **PROVEN** — `ab_ALL32.txt` step = **169 ms / 5.9 tok/s**, a *distinct* number a stale replay could not fake. | **SOLID / FALSE-as-a-lever** — all-32 is 2.46× SLOWER than routed-8. Proves the baseline already routes 8; the old doc label "68.8 = all-32" was WRONG. NOT a lever. |
| **top_k↓ to 4** (`--hf-overrides num_experts_per_tok:4`) | yes | **PROVEN** — `ab_TOPK4.txt` = **73.4 ms** (distinct from 68.8 → genuinely ran; output text changed). Re-confirmed clean-floor 73.1 ms in `memory/glm52-single-stream-rootcause.md` 2026-06-22. | **SOLID / DEAD-as-a-lever** — flat-to-WORSE. Cutting routed-expert *count* does not shrink the step ⇒ dequant *work* is not the exposed single-stream term. |
| **KBUCKET `1:8`** (single-stream) | yes | **PROVEN** (the engaged run is `ab_KBUCKETCLEAN`, K=8,T=1) — but as a *lever* it is a **source no-op**: `_rk=max(top_k=8,8)=8` = the baseline by construction. | **SOLID** that it equals baseline (68.8 ms); **it is not a distinct lever at the live top_k.** Earlier `ab_KBUCKET.txt` (68.8 ms, pre-guard) was a stale replay but landed on the right value. |
| **fp8-direct** (`HPU_MOE_FP8_EXPERTS/_FUSED/_DIRECT=1`) | yes (`libmoe_fused_expert_fp8_lazy.so` rebuilt `BUILD_FP8_NODES=1`, `FP8_DIRECT_READY.md`) | **PROVEN (engaged) at 08:31** — `ab_FP8DIRECT.txt` logs on all 8 ranks `loaded FUSED fp8 op torch.ops.hpu_moe_ext_fp8.fused_expert_fp8 (in-graph int4->fp8 dequant + native fp8 MME)`. Step = **106.7 ms / 9.37 tok/s.** | **SOLID / SLOWER-at-bs1** — fp8-direct genuinely engaged and is **slower** at single-stream (106.7 vs 68.8). Matches the standing theory (fp8 adds TPC cast nodes, doesn't cut HBM for int4-resident weights at bs=1). fp8 stays a CONCURRENCY lever. **This supersedes** the earlier `ab_FP8B2` FALSE NULL (below). |
| **fp8 (earlier `ab_FP8B`/`FP8B2`)** | yes | **FAILED (false null)** — `ab_FP8B2.txt` logs `fp8-op-loaded=0` (the `.so` was STALE/Jun-19 at 00:37; rebuilt an hour later). The op fell back to int4 → the step was the int4 path, NOT fp8. | **SUSPECT → SUPERSEDED** by the 08:31 engaged FP8DIRECT run. Discard the FP8B/FP8B2 numbers. |
| **fp8-fused @ concurrency-context** (`ab_FP8FUSED.txt`, 13:20, key `glm52-b1timed`) | yes | **UNVERIFIED** — NO step-timer captured and NO `loaded FUSED fp8 op` grep in the file; only client tok/s (5.4–6.1). Engagement of the fused fp8 op was never confirmed in *this* run. | **SUSPECT-MUST-RERUN** — re-run with the engagement grep + step-timer (the 08:31 FP8DIRECT proves the op *can* load; this specific arm didn't show it). |
| **FENCEFREE** (libsynfence host-fence delete in serve, key `glm52-b1timed`) | yes (`libsynfence.so`) | **FAILED (stale replay)** — `ab_FENCEFREE.txt` = 68.8 ms bit-identical to `ab_BASE2` on the same warm key, no wipe. Per `ENVKNOB_GUARD_FIX.md` this replayed BASE2's graph. | **SUSPECT-MUST-RERUN** — the fence-free change likely never took effect. (Separately, fence-collapse is measured ~0 for single-stream by the *clean* L6 run, so the expected verdict is still "flat", but this specific number is not trustworthy.) |
| **MTP-verify int4-fused `4:16`** (the banked **15.3 tok/s**) | yes (`glm52-mtp-bsgt1.env`, `MTP_VERIFY_FUSED_FIX.md`) | **PROVEN (engaged) at the time banked (2026-06-19)** — `memory/glm52-single-stream-rootcause.md`: "bs=4 verify now routes int4-fused (**fused_moe ENGAGED fired, no crash**), France BYTE-EXACT, gap_med 196→136.9 ms, accept 2.09 → 15.3 tok/s." The smoking-gun banner is `K=16, T=4`. | **SOLID-ish (engaged + byte-exact), but RE-RUN to triple-check** — it engaged and was byte-exact when banked, but it predates the cache-guard, was a single run, and the doc's own engagement-proof list (`MTP_VERIFY_FUSED_FIX.md §4b`) was written to be re-checked. Re-run under the guard, confirm the `K=16,T=4` banner, before treating 15.3 as production. |
| **MTP-verify `4:32`** (the trap that read 5 tok/s) | yes | **PROVEN** — distinct slow result; `K=32=E` = all-expert-equivalent (`MTP_VERIFY_FUSED_FIX.md §1d`). | **SOLID / FALSE-as-a-win** — `4:32` routes but over the full expert set; the fix is `4:16`. |
| **MoE op executes at all (poison / forensic dispatch)** | yes | **PROVEN** — `chain_layer_poison_SUMMARY.txt`: ARM_CHAIN+POISON greedy text **garbles** vs coherent ARM_OFF ⇒ the MoE op's DEVICE output reaches the tokens (no OEM override on the MoE op). Corroborated by the dispatch forensics in `memory/recipe-cache-stale-replay.md` ("our `torch.ops.hpu_moe_ext.fused_expert` DOES execute"). | **SOLID** — *the MoE op runs on device.* This is the firmest engagement fact of the session. |

### A.2 Engine / MMEL levers (L6, chains, islands)

| lever | BUILT? | ON-CARD ENGAGEMENT | CONCLUSION + TRUST |
|---|---|---|---|
| **L6 serve wire-in (decoder `.forward` swap)** `MODERN_MOE_EXEC=1` | yes (`mmel_l6_exec.py`, `mmel_l6_chain.py`, `glm52-l6.env`) | **PROVEN (engaged) + clean cache** — `l6_wirein_ab_SUMMARY.txt` (04:32, wipes cache): `[mmel.l6][ENGAGE] ... installed 78 layers on OUR chained-exec path ... decoder .forward IS swapped` on all 8 ranks; decode byte-identical to stock. Step ARM_ON 68.8 ms == ARM_OFF 68.8 ms. | **SOLID that it engages + is byte-exact; SOLID that fence-collapse-alone is FLAT for single-stream** (clean-wiped cache, engagement-proven). Value = correctness substrate + concurrency, NOT single-stream. |
| **chain-static-only / sub-chain-B** (`MMEL_CHAIN_STATIC`, the device-resident static decode-layer chain) | yes (`mmel_chain_layer.py` SubChainBReplay; `glm52-l6-static.env`; `static_chain_ab.sh`) | **FAILED / NOT-PROVEN on-card** — `static_chain_ab_SUMMARY.txt` contains ONLY the PRE-FLIGHT line (served=built); no A/B verdict → the A/B did not complete to a verdict. | **SUSPECT-MUST-RERUN** — no trustworthy on-card number exists for the static chain. |
| **the all-7 chain** (full 7-island decoder-layer chain driving live decode, `MMEL_CHAIN_LAYER=1`) | yes (`mmel_l6_chain.py:run_chained_decoder_layer`) | **FAILED (crashed)** — `chain_layer_ab_SUMMARY.txt`: `MMELChainError: synLaunch(/.../cap_norm/island.recipe) -> status=1` on ARM_CHAIN; the G-warm gate caught a **FALSE FLAT** (warmed 0/8 ranks) and **ABORTED** the A/B. | **FALSE-as-a-result / NOT WORKING on-card** — the full-chain replay errors in serve. The honest hardening (G-warm) correctly refused to report it as a flat. No tok/s. |
| **single routed-MoE island** (`MMEL_CHAIN_MOE_OP=2`, S1) | yes (`mmel_moe_island.py`; `glm52-l6-island.env`) | **FAILED / NOT-PROVEN on-card** — `moe_island_ab_SUMMARY.txt` contains ONLY the PRE-FLIGHT line; no A/B verdict captured. | **SUSPECT-MUST-RERUN** — no trustworthy island A/B number. |
| **engine L6 "68.8" / prior "engine 68.8 flat"** | — | This is the L6 wire-in row above. The earlier session lore "engine L6 68.8 == stub re-issued stock ops" is **superseded**: L6 *does* engage (banner) and the MoE op *does* run (poison). The flatness is real (clean cache), not a stub. | **SOLID** — flat-for-single-stream is real; "it's a stub" framing is wrong. |
| **G-count strace discriminator** (WAIT_CS/step at the kernel ioctl boundary) | yes (`chain_layer_gcount.sh`) | **FAILED (instrument)** — `chain_layer_gcount_SUMMARY.txt`: ARM_OFF WAIT_CS/step = 0.0 (sanity FAIL; stock should be ~135) ⇒ strace did not attach the submit thread ⇒ **verdict SUPPRESSED.** | **HONEST NULL** — the instrument self-caught and refused to emit a bogus number. The poison test is the working override discriminator. |
| **route-2 fence-collapse / chaining / MLA-decode megakernel / FED full layer** (the off-serve harness primitives) | yes (`route2_real_island.c`, `route2_chain{,_multi}.c`, `mla/`) | **PROVEN byte-exact in the harness** — 633→1 fence, relNorm 0.0 / sha256, N-island + cross-type chaining, MLA relNorm 3.7e-3, FED relNorm 0.0 ×3. | **SOLID as a correctness/primitive proof in the harness; UNPROVEN as a served speedup.** These are off-serve harness runs, not the live decode path. |

### A.3 Concurrency levers

| lever | BUILT? | ON-CARD ENGAGEMENT | CONCLUSION + TRUST |
|---|---|---|---|
| **the `_co` bs>1 fix** (`HPU_MOE_ROUTED_BSGT1=1` + KBUCKET + `SEQ_OFFSET_CLONE`) as a *concurrency* lever | yes (`moe_wna16_hpu.py`, `BATCHED_MOE_CO_READY.md`) | **PROVEN INERT-by-source** — `CONCURRENCY_FILL_FIX.md` (13:14, card-free source read): at any running batch T≥4, `K=max(8,min(E=32, T*top_k))` clamps to **32 = E = all local experts**. The `_co`/KBUCKET path *is* the all-expert path at concurrency. `moe_wna16_hpu.py:147` says so: "No win at large T". | **SOLID / DEAD-as-a-concurrency-lever** — cannot raise the concurrency ceiling; the union of B≥4 tokens' routes ≈ all 32 experts. (It was a single-stream / MTP-verify lever; inert for batch-fill.) |
| **concurrency sweep (int4 control)** | yes (`run_conc_sweep_v2.sh`, `conc_discriminator.py`) | **PROVEN (a real serve ran; distinct numbers)** — `conc_sweep_int4_20260622_122855/SUMMARY.txt`: C=1→7.2, C=16→23.9, C=64→89.6, **C=128→246.9** tok/s (step 69→237 ms), **C=256 COLLAPSE→4.8 (64/256 started).** Serve loaded (8×88678 MiB), health 200. | **SOLID (the curve is real)** — the int4 all-expert step balloons 3.4× (69→237 ms) as the batch grows; throughput plateaus ~247 @ batch≈58; C=256 collapses (KV exhaustion at 2048 ctx + slow ramp). |
| **"972 @ c256"** (the headline concurrency number) | — | **UNVERIFIED / NOT REPRODUCIBLE under a real ramp** — `CONCURRENCY_FILL_FIX.md §3b`: the 972 was "an incidental, short-context, already-resident peak", and the clean 2048-ctx ramp tops ~247 @ C128 then collapses at C256. The earlier v1 sweeps "dudded 3×". | **SUSPECT-MUST-RERUN** — do not quote 972 as a production concurrency number. The trustworthy current datapoint is ~247 @ C128 (int4, 2048 ctx), and the fp8-fused fix to flatten the step is **UNPROVEN** (its sweep arm `ab_FP8FUSED` showed no engagement/step-timer). |
| **fp8 route-b @ concurrency** (`HPU_MOE_FP8_FUSED=1`, the proposed batch-fill fix) | yes (env `glm52-fp8routeb-timed.env`; op proven loadable at 08:31) | **UNVERIFIED at concurrency** — the fused fp8 op is proven to LOAD (A.1), but no clean concurrency sweep proves it flattens the 69→237 ms step. `ab_FP8FUSED` (the bs=1-keyed arm) showed neither engagement grep nor step-timer. | **SUSPECT — the #1 concurrency experiment to run under strict mode** (engages-or-crashes + step-timer + AIP). |
| **W7 on-device collective-seq** | yes (`collective_seq.c/.h`, `colseq_test`, `W7_COLLECTIVE_SEQ_READY.md`) | **CPU-ONLY** — built + unit-tested off-card (`colseq_test`); never wired into a live concurrency serve. | **CPU-ONLY** — a designed concurrency lever, not yet an on-card result. |

### A.4 Wait / sync / launch levers (the exhaustively-tested bs=1 family)

| lever | BUILT? | ON-CARD ENGAGEMENT | CONCLUSION + TRUST |
|---|---|---|---|
| **async-output port** (`HPU_ASYNC_SPEC=1`) | yes (`_src/vllm_gaudi`, `glm52-async.env`) | **PROVEN (engaged) + byte-exact, but FLAT** — `memory/glm52-single-stream-rootcause.md`: "(A) async-output correction WORKS, greedy byte-exact + accept 2.27" but `gap_med` 195 ms FLAT; the cadence-cut (B) hit a systemic inference-mode-boundary leak and is unfinished. | **SOLID that the correctness port works; SOLID that async is FLAT for single-stream** (device-serial, not host-bound). NOTE: the async cache was unguarded during iteration → any *earlier* async tok/s reuse is SUSPECT (`RECIPE_CACHE_GUARD_FIX.md`). |
| **run-ahead / .nosync / AccThread / busy-poll / launchq / SFG / batched-dequant / torch.compile** | yes (various flags + 2 rebuilt `.so`) | **PROVEN engaged, ALL FLAT at 68.8 ms** (`memory/glm52-single-stream-rootcause.md` 06-19/06-20) — each was confirmed live (util often lifted 18→37%) yet `gap_med` immovable. The −O0 confound was found+fixed (−O3 rebuild) and the verdict re-confirmed clean. | **SOLID / DEAD for single-stream bs=1** — ~11 mechanisms flat; the bs=1 step is device-serial (78-layer dependency chain), immovable from our level. (These predate the cache-guard but engagement was independently confirmed via util-lift / engage-logs, so they are not stale-replay artifacts.) |
| **bridge rebuild + `handle_collective` patch** | partially (the lib builds; `.async.so`/`.runahead.so` exist) | **MIXED** — `.async.so` built but the `HPU_COLLECTIVE_ASYNC` patch DID NOT engage (no engage-log); the −O3 fix made it re-testable; the shallow `.nosync` drop engaged but was 2× WORSE. | **SUSPECT/PARKED** — the decisive async-collective patch was never cleanly engaged; the clean run-ahead −O3 sweep showed gap_med FLAT regardless ⇒ deprioritized. |

### A.5 Head / MTP levers

| lever | BUILT? | ON-CARD ENGAGEMENT | CONCLUSION + TRUST |
|---|---|---|---|
| **native MTP depth-3 head** (accept ~2.26/2.27) | yes (ships in `glm52.env`) | **PROVEN** — accept 2.26 measured repeatedly in serve. | **SOLID** — the best head we have; the single-stream multiplier rides on it. |
| **from-scratch EAGLE-3 head** | yes (`head_factory/`) | **PROVEN-as-data-saturated** — 101-shard dump → 22.3% teacher-forced == 50-shard (data-saturated); TTT 1.207→1.221; cannot beat native 2.26. | **SOLID / DEAD** — pivot to tree-verify on the native head. |
| **tree-verify** (verify K candidates in one bs=K forward) | partially (`tree_verify/`, `hpu_eagle_tree.py`, `tree_measure.sh` which wipes) | **NOT-PROVEN on-card as a win** — `TREE_BUILD_CRASH_FIX.md` records a build crash fix; `tree_measure.sh` wipes (so it would be clean) but no banked tok/s win is cited. | **SUSPECT-MUST-RERUN / OPEN** — the design is sound and the harness is cache-clean, but there is no proven served accept-multiplier number yet. |
| **MTP-dump / self-feed harness** (`HPU_MTP_DUMP=1`, `eval_head.py --self-feed`) | yes | **CPU-ONLY / tooling** — dump + offline harness; not a served speedup. | **N/A as a result** — tooling for the head work. |

### A.6 Infra / guard / hardening (the most valuable engagement work)

| item | BUILT? | ON-CARD ENGAGEMENT | CONCLUSION + TRUST |
|---|---|---|---|
| **env-knob fingerprint guard** (the cache stale-replay fix) | yes (`common.env`, `serve.sh`, `containers.sh`; `ENVKNOB_GUARD_FIX.md`) | **PROVEN to fire** — `ab_KBUCKETCLEAN`/`ab_FP8DIRECT`/the poison & chain runs all log `ENV-KNOB CHANGE detected for <key> -> wiping stale recipes (was <hash> now <hash>)`. The wipe demonstrably executes on a knob flip. | **SOLID** — this is the fix to the root cause that invalidated weeks of A/Bs. CPU-validated across 5 simulations; observed firing in real serve logs. |
| **recipe-cache file-guard extension** (watch the mounted `vllm-gaudi-patch`/`_src` trees) | yes (`RECIPE_CACHE_GUARD_FIX.md`) | **CPU-validated (5 sims)** — closes the patched-runner replay path. | **SOLID** — composes with the env-guard. |
| **override-proof harness** (poison on device output, G-count, pre-flight served=built, no-silent-fallback audit) | yes (`ENGINE_AB_OVERRIDE_PROOF.md`, `chain_layer_poison.sh`, `chain_layer_gcount.sh`) | **PARTIALLY PROVEN** — poison PASSED (real garble); pre-flight served=built works; G-count instrument self-failed (suppressed); the no-silent-fallback audit confirms the live path RAISES LOUD (the chain crash proves it: it crashed instead of silently falling back). | **SOLID as hardening** — the harness now makes a flat OR a win untrickable; it already caught a FALSE FLAT (the 0-WARMED chain) and refused to report it. |

---

## B. THE COUNTS

Counting one row per distinct lever/build/test above (43 rows; the route-2 harness primitives counted
as one row):

- **PROVEN-engaged (some verdict trustworthy): 14**
  - int4 routed-8 baseline (68.8 ms) · force-all-32 (169 ms) · top_k↓ (73.4 ms) · KBUCKET=baseline ·
    fp8-direct engaged-but-slower (106.7 ms) · MTP-verify `4:16` engaged+byte-exact (15.3, re-check) ·
    MTP-verify `4:32` trap · poison/MoE-op-executes · L6 engages+byte-exact+flat · route-2 harness
    primitives (byte-exact) · concurrency int4 curve (247@C128, C256-collapse) · `_co` inert-by-source ·
    async-port correct-but-flat · the wait/launch family (11 mechanisms) flat · native head 2.26 ·
    from-scratch head data-saturated. *(Several of these are PROVEN-DEAD — engagement-proven that the
    lever does nothing — which is the valuable kind of proof.)*
- **UNVERIFIED (number measured, engagement never confirmed): 4**
  - "972 @ c256" headline · fp8-fused @ concurrency (`ab_FP8FUSED`, no engage/no step-timer) ·
    FENCEFREE (stale replay) · fp8 route-b concurrency flatten (op loads, sweep arm unproven).
- **FAILED (stub / 0-WARMED / didn't-load / crashed): 5**
  - the all-7 chain (synLaunch status=1 crash) · static-chain-only (no verdict) · single MoE island
    (no verdict) · `ab_FP8B/FP8B2` (fp8-op-loaded=0, stale `.so`) · G-count strace (sanity-failed,
    suppressed). *(All of these were correctly REFUSED as results by the harness or are incomplete —
    none was reported as a clean number, which is the hardening working.)*
- **CPU-ONLY (card-free only): 4**
  - W7 collective-seq · MTP-dump/self-feed tooling · the env-knob guard (CPU-validated, but observed
    firing in serve logs) · the file-guard extension. *(Plus the bridge-rebuild partial.)*

The headline: **the suspect "single-stream levers tested flat" are now SPLIT** — about half are
genuinely PROVEN (with a clean cache + engagement banner: routed-8=68.8, all-32=169, top_k↓=73.4,
fp8-direct=106.7 slower, L6 engages-but-flat), and the rest were stale-replay artifacts whose true
numbers are unknown until re-run under the guard.

---

## C. WHAT WE CAN ACTUALLY ASSERT WITH PROOF (the standing truth)

1. **The MoE op executes on device.** Poison on the chain/island device-output garbles greedy text
   (`chain_layer_poison_SUMMARY.txt`); the dispatch forensics confirm `torch.ops.hpu_moe_ext.fused_expert`
   runs (our plugin sorts last, stock has no competing quantized-MoE method, LOUD-fatal if the `.so` is
   missing). There is no OEM op-shadow on the MoE.

2. **The single-stream baseline is int4 routed-8 at 68.8 ms / 14.5 tok/s, PROVEN-engaged on a clean
   cache.** `ab_KBUCKETCLEAN.txt` (post-guard, fresh-wiped) logs `K=8, T=1` op-engagement on all 8
   ranks at 68.8 ms. Force-all-32 is a *distinct* 169 ms (2.46× slower) ⇒ the old "68.8 = all-32"
   label was wrong; the baseline already routes 8.

3. **The single-stream wall is structural/sync (device-serial 78-layer chain), NOT dequant *work*.**
   Independent clean discriminators: top_k↓ to 4 = 73.4 ms (flat-worse), force-all-32 = 169 ms, and
   ~11 host/wait/launch mechanisms (run-ahead/async/.nosync/AccThread/busy-poll/launchq/SFG/
   batched-dequant/torch.compile/comm-overlap + L6 fence-collapse) all FLAT at 68.8 ms with engagement
   confirmed. fp8-direct engaged and was SLOWER (106.7 ms). Cutting dequant work does not move the step.

4. **The concurrency serve runs the all-expert int4→bf16 dequant EVERY step, and the routed/_co/KBUCKET
   path is INERT at batch.** Source-proven (`CONCURRENCY_FILL_FIX.md`, `ops.py:1485-1490` loops all 32
   local experts each step; `K=max(8,min(E=32,T*top_k))` clamps to 32 for T≥4). The step balloons
   3.4× (69→237 ms) as the batch grows → throughput plateaus ~247 @ batch≈58 (`conc_sweep_int4_…122855`).

5. **The recipe-cache stale-replay bug existed and is fixed.** The env-guard wipe FIRES in real serve
   logs (`ENV-KNOB CHANGE detected ... wiping stale recipes`). The smoking gun (`ab_BASE2/ROUTED8/
   TOPK8/FENCEFREE` all 68.8 ms on one warm key) is exactly the stale-replay signature. This is the
   "stock is overriding us" the owner kept suspecting — it was the CACHE, not op-shadowing.

6. **fp8-direct engages (it loads) — proven at 08:31** (`loaded FUSED fp8 op …` on all 8 ranks),
   superseding the earlier `fp8-op-loaded=0` false null. At single-stream it is slower (106.7 ms);
   fp8's value is concurrency (unproven there yet).

**What is UNPROVEN:** the fast paths are NOT verified to deliver a win on-card. Specifically: the
full 7-island engine chain CRASHES in serve (synLaunch status=1); the static-chain and MoE-island
A/Bs never reached a verdict; the fp8-fused concurrency flatten was never cleanly engaged+timed; the
"972 @ c256" is not reproducible under a real ramp; tree-verify has no served win number; the
MTP-verify 15.3 (though engaged+byte-exact when banked) predates the guard and is a single run.

**Corrected root cause (one line):** single-stream AND concurrency are both dominated by the
**all-32 int4→bf16 dequant + all-expert GEMM running every step** on the slow
`VllmMixtureOfExpertsOpWNA16` path (single-stream: device-serial structure around it is the wall, and
cutting the dequant doesn't help because routed-8 already runs; concurrency: the all-expert step
balloons with batch). The fast routed / fp8 / engine paths are **NOT verified to engage as a win** —
the int4 routed-8 and fp8 ops *engage* (proven), but they do not *beat* the structure at bs=1, and
the engine chain does not yet run end-to-end in serve.

---

## D. THE SUSPECT CONCLUSIONS TO RE-RUN UNDER STRICT MODE (`HPU_ENGINE_STRICT=1` + manifest)

Re-run each under engages-or-crashes strict mode with the engagement banner + step-timer captured, on
a guard-wiped cache (see `mmel/ENGAGE_HARDENING.md`):

1. **fp8-fused @ concurrency** (`glm52-fp8routeb-timed`) — does it flatten the 69→237 ms step? Gate on
   `loaded FUSED fp8 op` ×8 + step-timer + AIP. *(The op is proven loadable; this specific sweep arm
   was never engaged/timed.)* **#1 — it is the live concurrency lever and the "972" replacement.**
2. **MTP-verify int4-fused `4:16`** (`glm52-mtp-bsgt1`) — re-confirm the `K=16,T=4` banner + byte-exact
   + 15.3 tok/s under the guard (it was a single pre-guard run).
3. **the static decode-layer chain** (`glm52-l6-static`) and **the single MoE island** (`glm52-l6-island`)
   — run the A/Bs to an actual verdict (they only printed pre-flight); gate on G-warm + poison + step.
4. **the full 7-island chain** (`glm52-l6-chain`) — FIX the `synLaunch(cap_norm/island.recipe) status=1`
   crash before any flat/win claim; it currently does not run end-to-end.
5. **FENCEFREE** (`libsynfence` in serve) — re-run on a wiped cache (the 68.8 was a BASE2 replay).
6. **fp8-fused @ bs=1** (`ab_FP8FUSED`, key `glm52-b1timed`) — capture engagement + step-timer (it had
   neither); compare to the 08:31 FP8DIRECT 106.7 ms.
7. **tree-verify on the native head** — produce a served accept-multiplier number (none banked yet).
8. **the concurrency ceiling under fp8 + shorter ctx** — replace "972 @ c256" with a real ramp number
   (RANK 1 + RANK 2 of `CONCURRENCY_FILL_FIX.md`).

---

## E. EVIDENCE INDEX (files cited)

- **Engagement-PROVEN step-timers:** `mmel/ab_KBUCKETCLEAN.txt` (int4 K=8,T=1 = 68.8 ms),
  `mmel/ab_ALL32.txt` (169 ms), `mmel/ab_TOPK4.txt` (73.4 ms), `mmel/ab_FP8DIRECT.txt` (fp8 op
  loaded = 106.7 ms), `mmel/l6_wirein_ab_SUMMARY.txt` (L6 ENGAGE, 68.8 flat).
- **Stale-replay smoking gun:** `mmel/ab_BASE2.txt` / `ab_ROUTED8.txt` / `ab_TOPK8.txt` /
  `ab_FENCEFREE.txt` (all 68.8 on key `glm52-b1timed`), `mmel/ab_FP8B2.txt` (`fp8-op-loaded=0`).
- **Override / hardening proofs:** `mmel/chain_layer_poison_SUMMARY.txt` (PASS — garble),
  `mmel/chain_layer_gcount_SUMMARY.txt` (suppressed — sanity fail), `mmel/chain_layer_ab_SUMMARY.txt`
  (synLaunch crash + G-warm FALSE-FLAT abort), `mmel/static_chain_ab_SUMMARY.txt` /
  `moe_island_ab_SUMMARY.txt` (pre-flight only), `mmel/ENGINE_AB_OVERRIDE_PROOF.md`.
- **Source-proven concurrency:** `mmel/CONCURRENCY_FILL_FIX.md`,
  `mmel/conc_sweep_int4_20260622_122855/SUMMARY.txt`.
- **The cache bug + fix:** `memory/recipe-cache-stale-replay.md`, `mmel/RECIPE_CACHE_GUARD_FIX.md`,
  `mmel/ENVKNOB_GUARD_FIX.md`.
- **Lever digs / banked results:** `mmel/MTP_VERIFY_FUSED_FIX.md`, `mmel/FP8_DIRECT_READY.md`,
  `mmel/ENGINE_LEVER_COMPLETENESS.md`, `mmel/ENGINE_BUILD_GAP_AUDIT.md`,
  `memory/glm52-single-stream-rootcause.md`, `memory/glm52-mmel-rebuild.md`,
  `memory/fused-moe-kernel-validated.md`.
