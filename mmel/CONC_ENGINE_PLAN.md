# CONC_ENGINE_PLAN — the on-card-testable path for the MMEL engine to cut the c64/c128 step

**Date 2026-06-23. The concurrency pole and the ranked plan to attack it.** CARD-FREE planning pass;
no serve started, no card touched. Every step below names the EXACT serve/env, the measurement +
step-timer expectation, the engagement proof, and the win-vs-flat gate. Leads with the single cheapest
experiment that could move the c64 step.

---

## 0. THE POLE (this session's fresh on-card numbers — trusted)

| metric | c64 | c128 |
|---|---:|---:|
| step | **247 ms** | **307 ms** |
| AIP/MME util | **~17%** (MME idle **83%**) | ~48% |
| inter-step host gap | **0.3 ms** (NOT host-sched-stalled) | — |
| throughput | ~124 tok/s | ~139 tok/s |
| TP=8 collective | 6.25 ms = **2.6%** of step (not the pole, no straggler) | — |

**The 247 ms is device-execution, not host.** With `MAX_EXPERTS_PER_SLICE=64` ≥ 32 local experts,
`VllmMixtureOfExpertsOpWNA16.forward` has `moe_n_slice=1` (`_src/vllm_gaudi/extension/ops.py:1471`),
so EVERY decode step it runs the loop `for j in range(self.num_experts)` over **all 32 local experts**,
each `get_dequant_weight()` = `torch.ops.hpu.convert_from_uint4(...)` int4→bf16
(`ops.py:1486-1488`), then ONE `htorch.core.mark_step()` (`ops.py:1489`) materializes ~32 experts of
bf16 to HBM, then ONE grouped `torch.ops.hpu.mixture_of_experts` GEMM (`ops.py:1492`). The dequant +
the bf16 HBM round-trip is a **FIXED per-step cost independent of batch**; the GEMM is idle 83% of the
step. At bs=1 the routed K=8 fast-path avoids the all-expert dequant; at concurrency
(`tokens*top_k>HPU_MOE_ROUTED_K=8`) the routed gather is disabled and the all-expert path is what runs
(K saturates to E=32 for any running batch T≥4; `CONCURRENCY_FILL_FIX.md` §3c,
`moe_wna16_hpu.py:147,289`). **So: cut the per-step all-expert TPC dequant + the bf16 HBM write, or
fill the idle MME — that is the whole concurrency lever.**

**Engine state (the prompt's facts, re-confirmed in source):**
- L6 wire-in `MODERN_MOE_EXEC=1` **without** `MMEL_CHAIN_STATIC` swaps the decoder `.forward` to the
  op-for-op "chained-exec" path (`mmel_l6_chain.run_chained_decoder_layer`), engages at **ALL** batch
  sizes (78 layers; the `_chain_*_enabled()` gates are all off, so it falls to the fence-free op-for-op
  spine at `mmel_l6_chain.py:996-1093`, MoE = `layer.mlp` at `:1256`). Single-stream step measured FLAT
  (68.8 ms). **Concurrency behavior UNPROVEN.**
- The static-chain (`MMEL_CHAIN_STATIC=1`) device-replays the MoE island but its coverage gate
  `_subchain_b_covers_bucket` only matches the **M=1** decode bucket (12288 B == `[1,6144]`;
  `mmel_l6_chain.py:1194` → `chain_layer_covers`); at M>1 it **delegates to `layer.mlp`**
  (`:1250`). So as built it does **NOT** touch concurrency.

**The hard truth about the engine's current MoE tail (decisive for ranking c, and for whether ANY MoE
device-replay can win at concurrency):** `mmel/cap_routed/manifest.txt` is captured at **`M=1 ... K=8`**
— it is the **routed K=8** recipe, the bs=1 fast-path, NOT the all-expert path that runs at
concurrency. The island replay (`mmel_moe_island`) binds 56 static int4 weights once and replays that
M=1/K=8 recipe. **It does not exist for the concurrency regime and cannot be "extended" by a flag — a
new capture at the M=64/128 all-expert geometry is required (option c is a real build, see RANK 3).**

---

## RANK 1 — (a) L6 fence-collapse A/B at c64 (the cheapest experiment; run FIRST)

**This is a pure A/B, no build, no new env file.** It answers the prompt's first question: does
`MODERN_MOE_EXEC=1` (no static) reduce the c64 step? The honest prior is **NO** (see "expectation"),
but it is the cheapest possible test and it must be run before anything is built, because (i) it is the
only experiment with zero build cost, and (ii) it establishes whether the op-for-op chain even stays
coherent + flat at concurrency (a precondition for RANKs 3/4 which build ON the L6 seam).

**Why it likely will NOT move c64 (be honest up front):** the L6 op-for-op path runs the SAME stock
`layer.mlp` for the MoE (`mmel_l6_chain.py:1256`) — i.e. the SAME `VllmMixtureOfExpertsOpWNA16` all-32-
expert dequant. Its only change is removing per-op `mark_step`s so the bridge captures fewer recipes
(a host-fence-COUNT collapse). But the c64 step is **device-execution-bound** (gap 0.3 ms, AIP 17%);
`STACK_COLLAPSE_MAP.md` §2 proves fence-collapse recovers ~0 when the step is device-serial, and at
concurrency the fences already overlap the long all-expert dequant. So the expected result is **FLAT**
(247 ms ± noise). A flat result is still a USEFUL gate: it confirms the pole is the dequant compute,
not launch/fence overhead, and that the win must come from RANK 2/4 (cheaper dequant) or RANK 3
(device-drive the all-expert block) — not from the L6 seam alone.

**Serve/env (existing files — `models/glm52-l6.env` carries the mounts; the conc shape comes from
`glm52-conc.env`).** The cleanest A/B keeps the conc batch geometry and only flips the wire:

- **ARM_OFF (baseline):** `glm52-conc.env` AS-IS but add `HPU_STEP_TIMER=1 HPU_STEP_TIMER_N=200` via
  `MODEL_ENV_EXTRA` (glm52-conc has no step-timer; glm52-conc-timed3 does — reuse that one to avoid an
  edit: `./containers.sh on glm52-conc-timed3`, `MODERN_MOE_EXEC` unset).
- **ARM_ON:** the SAME conc-shaped serve but with the L6 mounts + `MODERN_MOE_EXEC=1`. This needs a
  one-line off-card env that = `glm52-l6.env` MODEL_ENV/MOUNTS **but with `glm52-conc.env`'s
  `VLLM_ARGS`** (`--max-num-seqs 256 --max-num-batched-tokens 16384`, NOT mns 1). Call it
  `models/glm52-l6conc.env` (mounts+MODEL_ENV from glm52-l6, VLLM_ARGS from glm52-conc, add
  `HPU_STEP_TIMER_N=200`). One file, no code.

**On-card test (ORCHESTRATOR — serial, 8×768 idle pre-flight, NO reboot, release gate after):**
```
cd $HOME/AI && source ./common.env
# ARM_OFF:
./containers.sh on glm52-conc-timed3            # wait health 200 (~190s)
bash mmel/conc_sweep.sh --cname vllm-glm52-conc-timed3 --api $BIND_IP:$PORT \
     --key $API_KEY --model glm52 --levels 64,128 --warm 120 --win 30 --tag concOFF
./containers.sh off glm52-conc-timed3 ; # wait 8x768
# ARM_ON (the L6 wire, conc batch):
MODEL_ENV_EXTRA="-e MODERN_MOE_EXEC=1" ./containers.sh on glm52-l6conc
# ENGAGE PROOF (grep the worker log — the seam's unconditional banner, mmel_l6_exec.py:457):
docker logs vllm-glm52-l6conc 2>&1 | grep -c "\[mmel.l6\]\[ENGAGE\] MODERN_MOE_EXEC seen"  # expect >=1 (ideally 8)
bash mmel/conc_sweep.sh --cname vllm-glm52-l6conc --api $BIND_IP:$PORT \
     --key $API_KEY --model glm52 --levels 64,128 --warm 120 --win 30 --tag concON
./containers.sh off glm52-l6conc ; # wait 8x768
```
**Measurement + step-timer expectation:** `conc_sweep.sh` greps `[step-timer] ... step=…ms fwd/s=…`
(`conc_sweep.sh:127`). EXPECT ARM_ON step ≈ ARM_OFF step ≈ **247 ms @ c64 / 307 ms @ c128** (flat).
**Engagement proof:** the `[mmel.l6][ENGAGE] ... installed N layers` banner (`mmel_l6_exec.py:457`);
optionally `MMEL_POISON=1` on a tiny side-run → greedy MUST garble (proves the chain output is served,
`mmel_l6_chain.py:1092`). A garbled-poison + identical-step is the unambiguous "engaged but flat".
**Win-vs-flat gate:** WIN = ARM_ON c64 step < 0.95 × ARM_OFF c64 step (re-run the c64 point to confirm,
triple-check rule). **Predicted: FLAT** → proceed to RANK 2. (If it somehow WINS, the pole was
launch-overlap after all and RANK 2/3 priorities invert — measure, don't assume.)

---

## RANK 2 — (d/SS-2) the RESIDENT-fp8 all-expert path: ZERO per-step dequant (the real lever, an existing-flag A/B)

**This is the direct kill of the pole and it is ALREADY BUILT — `HPU_MOE_FP8_EXPERTS=1` WITHOUT
`HPU_MOE_FP8_FUSED`.** It is the honest answer to the prompt's option (d) "avoid re-dequanting all 32
experts every step": at weight-load it converts each int4 expert int4→bf16→fp8 ONCE and stores the fp8
weights resident on the layer; `fp8_allexpert_moe` (`hpu-moe-ext/fp8_routed_moe.py:457-553`,
`for e in range(E)` against the **pre-stored** fp8 weights) then runs every step with **"NOTHING is
dequantized per step — that is the whole point"** (`fp8_routed_moe.py:474`). This is exactly cross-step
caching of the dequant; it removes the fixed per-step TPC dequant + the bf16 HBM write that IS the c64
pole, and runs the GEMM in native fp8 (1 B/elem read, ~2× MME). **This directly flattens the 247 ms
step.**

**The catch the prompt names (and why this is RANK 2 not RANK 1):** the resident fp8 experts are
**~90.6 GB/card** vs int4 ~46.7 GB/card; both cannot stay resident (137 GB > 96 GB), so it REQUIRES
`HPU_MOE_FP8_FREE_INT4=1` (free int4 after the fp8 build) AND a short ctx / few seqs to leave KV room
(`moe_wna16_hpu.py` fp8-experts block, ~`:300`). **This is the OOM the memory flags** — but it is
**fittable**, not impossible: `models/glm52-fp8routeb-resident.env` ALREADY EXISTS, tuned for exactly
this (`--max-model-len 1024 --max-num-seqs 32 --max-num-batched-tokens 8192 --gpu-memory-utilization
0.94`, `HPU_MOE_FP8_EXPERTS=1`, `HPU_MOE_FP8_FREE_INT4=1`, NO `FP8_FUSED`). At mns 32 / ctx 1024 the c
knee is ~c32, which still exercises the all-expert regime (T≥4 → all 32 experts) so it is a valid
pole-kill test, just at a lower batch ceiling than int4's mns 256.

**IMPORTANT distinction from the FUSED fp8 op (do not confuse — this is the corrected finding):**
`CONCURRENCY_FILL_FIX.md` RANK-1 recommends `HPU_MOE_FP8_FUSED=1` (the `fp8_fused_moe` driver,
`fp8_routed_moe.py:714`). That op is **NOT** a per-step-dequant kill — its `for e in range(E)`
(`fp8_routed_moe.py:864`) **dequants int4→bf16→fp8 IN-GRAPH every step** ("consumes the LIVE int4
weights, dequanting in graph", `:580-582`); it only fuses the cast+2 GEMMs+silu into one recipe and
runs fp8 MME at ~2×. It keeps int4 resident (no OOM) and IS worth measuring, but it still pays a
per-step dequant — so on a **dequant-bound** pole (AIP 17%, MME idle 83%) its win is bounded by the
fp8-MME 2× on the GEMM (which is already idle) MINUS the still-present dequant; it is the safer-memory
arm, the **resident** path is the bigger pole-kill. Run BOTH (they share the harness), rank by step.

**Serve/env (BOTH already exist):**
- **RANK 2a (resident, zero per-step dequant):** `models/glm52-fp8routeb-resident.env` (add
  `HPU_STEP_TIMER=1 HPU_STEP_TIMER_N=200 HPU_MOE_FP8_EXPERTS_VERIFY=1` via `MODEL_ENV_EXTRA` — VERIFY
  is a LOAD-time A/B gate that catches the fnuz 2× bug, `moe_wna16_hpu.py` fp8 block).
- **RANK 2b (fused, int4-resident, no OOM):** `models/glm52-fp8routeb-timed.env` (already has the
  step-timer; `HPU_MOE_FP8_EXPERTS=1 HPU_MOE_FP8_FUSED=1 HPU_MOE_FP8_FREE_INT4=0`, mns 256 ctx 2048).

**On-card test (serial; resident arm needs the engage grep for the fp8 op):**
```
cd $HOME/AI && source ./common.env
# 2a — RESIDENT (the pole-kill). Note: lower batch ceiling (mns 32), so levels stop at 32.
MODEL_ENV_EXTRA="-e HPU_STEP_TIMER=1 -e HPU_STEP_TIMER_N=200" ./containers.sh on glm52-fp8routeb-resident
docker logs vllm-glm52-fp8routeb-resident 2>&1 | grep -ciE "FP8 EXPERTS.*resident|fp8_allexpert|freed int4"  # engage proof (>=1)
bash mmel/conc_sweep.sh --cname vllm-glm52-fp8routeb-resident --api $BIND_IP:$PORT \
     --key $API_KEY --model glm52 --levels 1,16,32 --warm 120 --win 30 --tag fp8resident
./containers.sh off glm52-fp8routeb-resident ; # wait 8x768
# 2b — FUSED (int4-resident, full mns 256). The fp8 op loads LAZILY on the 1st decode forward:
./containers.sh on glm52-fp8routeb-timed
for i in 1 2 3 4; do curl -s http://$BIND_IP:$PORT/v1/completions -H "Authorization: Bearer $API_KEY" \
  -H 'Content-Type: application/json' -d '{"model":"glm52","prompt":"warm '$i'","max_tokens":48,"temperature":0,"ignore_eos":true}' -o /dev/null; done
sleep 5
docker logs vllm-glm52-fp8routeb-timed 2>&1 | grep -c "loaded FUSED fp8 op torch.ops.hpu_moe_ext_fp8.fused_expert_fp8"  # >=1
bash mmel/conc_sweep.sh --cname vllm-glm52-fp8routeb-timed --api $BIND_IP:$PORT \
     --key $API_KEY --model glm52 --levels 1,16,64,128 --warm 120 --win 30 --tag fp8fused
./containers.sh off glm52-fp8routeb-timed ; # wait 8x768
```
**Step-timer expectation:**
- **2a resident:** step at c32 ≈ a small fraction of the int4 c32 step (the dequant term is GONE; only
  the fp8 GEMM + acts remain). The decisive signal: at c32, AIP should **rise above 50%** (MME no longer
  starved) and the step should be **dominated by the GEMM**, not flat-at-247.
- **2b fused:** step **lower than int4 but not as low as 2a** (still pays the in-graph dequant); AIP
  rises modestly.

**Engagement proof:** 2a — the resident-build banner / `fp8_allexpert` log on all 8 ranks + the
LOAD-time VERIFY pass; 2b — `loaded FUSED fp8 op ...` (`fp8_routed_moe.py:686`). **A missing op silently
falls back to int4 = FALSE NULL**; the engage grep (≥1, ideally 8) is mandatory before trusting a flat.
**Win-vs-flat gate:** WIN = step at the matched c-level drops **>20%** vs the int4 control at the SAME
c-level AND AIP climbs (discriminator flips toward DEVICE-bound). Compare 2a-resident@c32 vs
int4@c32 (run `glm52-conc-timed3 --levels 32` as the matched control), and 2b-fused@c128 vs the int4
~307 ms@c128. **Honest prior: 2a is the largest single step-cut available today** (it is the only path
that removes the per-step dequant entirely), gated on fitting KV at the short ctx.

---

## RANK 3 — (c) extend the engine's static MoE device-replay to the M>1 all-expert buckets (a REAL build, the engine's true concurrency role)

**This is the engine answer the prompt asks for, and it is a genuine build, not a flag.** Today the
MoE island (`mmel_moe_island`) replays `cap_routed` captured at **M=1 / K=8** (`cap_routed/manifest.txt`
line 2: `M=1 H=6144 ... K=8`) and `MMEL_CHAIN_STATIC` only engages on the M=1 bucket
(`mmel_l6_chain.py:1194`). To drive the **concurrency** MoE block, the engine must own the M>1
**all-expert** recipe — capture the routed-MoE island at the live decode-batch buckets (M=64, M=128)
**with the all-32-expert geometry** (NOT K=8), bind the int4 weights once, and replay it behind ONE
`synStreamSynchronize` per MoE block per step. Combined with RANK 2's resident-fp8 weights, the replay
would drive the **fp8 all-expert GEMM with zero per-step dequant on the engine's own stream** — that is
the MMEL-native version of the pole-kill, and the substrate the engine exists to provide
(control/overlap, `STACK_COLLAPSE_MAP.md` C-2).

**Why this is RANK 3, not higher:** (1) on its own (still int4, still per-step dequant) it recovers
~0 at concurrency — the device step is dequant-bound and the fences already overlap (same logic as
RANK 1; `STACK_COLLAPSE_MAP.md` C-2 is "untested headroom" precisely because it needs parallel work to
expose). Its value is **as the carrier for RANK 2's resident-fp8 weights + RANK 4's async overlap**,
not standalone. (2) It is a multi-step capture+wire+byte-exact build, the most expensive item here.
**Do RANK 2 first** to prove the fp8 weights flatten the step at all; only then is the engine-drive
worth building (to add overlap on top).

**Build steps (each on-card-gated):**
1. **Capture the all-expert MoE island at M=64 and M=128.** Reuse `capture_routed_island.py` with the
   batch dim = 64/128 and the all-32-expert routing (drop the K=8 gather). Produces
   `cap_routed_m64/`, `cap_routed_m128/` (recipe + 56 static int4 weights + out_ref).
2. **Widen the island-replay coverage gate** in `mmel_moe_island` + `_subchain_b_covers_bucket`
   (`mmel_l6_chain.py:493`) to match the M=64/128 byte sizes (64×6144×2 = 786432 B, etc.), selecting
   the recipe per live bucket (one recipe per decode-BS bucket — static-shape contract preserved).
3. **Gate G-byte:** the M=64 island replay byte-exact (relNorm < tol) vs the stock `layer.mlp` on a
   captured c64 routed batch (the `mmel_moe_island` A/B, `moe_island_ab.sh` extended to M>1).
4. **Gate G-count:** strace `DRM_IOCTL_HL_WAIT_CS` drops the MoE-block submissions toward 1/step.
5. **Gate B4.2 (the real one):** c64/c128 step under `MMEL_CHAIN_STATIC=1` (M>1 capture present) vs the
   int4 control. Standalone EXPECT ≈ FLAT; **stacked with RANK 2 resident-fp8** EXPECT the same step-cut
   RANK 2 shows, now on the engine's stream (and the precondition for RANK 4).

**Serve/env:** `models/glm52-l6-static.env` + `MMEL_CHAIN_STATIC=1`, plus a new
`MMEL_CAP_ROUTED_DIR`/coverage mount for the M64/M128 capture, plus `glm52-conc.env`'s VLLM_ARGS
(mns 256). Driven by an extended `mmel/static_chain_ab.sh`.
**Win-vs-flat gate:** WIN only counts when stacked (RANK 2 + this) and the c64 step beats the int4
control by the RANK-2 margin while ENGAGE breadcrumbs show `STATIC-ENGAGE` on the c64 bucket
(`mmel_l6_chain.py:1202`). Standalone-flat is the EXPECTED, ACCEPTABLE bring-up result (correctness +
the overlap substrate), not a tok/s claim.

---

## RANK 4 — (b) async pipeline: overlap the (cheaper) dequant of layer k+1 with the GEMM of layer k (the S4 idea at concurrency)

**The prompt's option (b): overlap the TPC dequant with the idle MME across layers.** This is the
single-stream **S4** async-pipeline idea (`STACK_COLLAPSE_MAP.md` C-3 / SS-pipeline) applied to the
all-expert concurrency path: while layer k's `mixture_of_experts` GEMM runs (the MME, idle 83%), issue
layer k+1's dequant on the TPC. If the dequant and the GEMM are on independent engines, the engine can
hide one behind the other → step → max(dequant, GEMM) instead of dequant + GEMM.

**Why it is RANK 4 (lowest), honestly:**
- **The GC may already overlap MME‖TPC within a step.** `STACK_COLLAPSE_MAP.md` §0/§4 measured at bs=1
  that the GC already unions MME‖TPC (device-union 14.72 vs serialized 17.7; intra-idle only 2.76 ms)
  and explicitly says **do NOT build a custom multi-engine scheduler** — Lever-4 was confirmed already
  collapsed. If the same holds at concurrency, the cross-LAYER overlap is the only remaining slack, and
  it is bounded by the RAW dependency (layer k+1's MoE input depends on layer k's attention output, so
  only the **weight dequant** — which is input-independent — can be prefetched, not the GEMM).
- **It requires RANK 3 (the engine owning the MoE recipe) to even attempt** — you cannot reorder the
  dequant ahead of the GEMM through the stock op (it does both inside one `forward`); you need the
  engine driving the islands on its own stream (the `RawCsIslandReplay` scaffold,
  `mmel_l6_chain.py:1439`, is the substrate, "STAGED" for exactly this B5/S4 step).
- **It is mostly mooted by RANK 2.** If the resident-fp8 path removes the per-step dequant entirely
  (RANK 2a), there is no dequant left to overlap — the step becomes the fp8 GEMM, and this lever's
  whole premise (hide the dequant) evaporates. Async overlap then only buys the cross-layer GEMM
  pipelining, a much smaller second-order win.

**So the honest sequencing:** RANK 4 is only worth building IF (RANK 2 resident-fp8 does NOT fit KV at
a useful batch — i.e. you are stuck on the in-graph-dequant fused path 2b or plain int4) AND RANK 3 has
landed (engine owns the M>1 recipe). In that world, async-prefetch the next layer's dequant.
**Serve/env:** RANK 3's static-chain env + a new `MMEL_ASYNC_PIPELINE=1` flag (to be built in
`mmel_moe_island`/`RawCsIslandReplay` — issue dequant island k+1 before sync of GEMM k).
**Measurement:** c64 step under the pipeline vs RANK 3 standalone; **win gate:** step → toward
max(dequant, GEMM) per layer (a >15% cut over RANK-3-standalone), AIP rising. **Build cost: highest,
EV: lowest (RANK 2 likely eats its lunch).** Park behind RANKs 1-3.

---

## 5. THE RANKING, one line each (cheapest experiment first)

| rank | lever | type | env (existing?) | expected c64 step | honest EV |
|---|---|---|---|---|---|
| **1** | (a) L6 fence-collapse A/B | **cheap A/B**, no build | `glm52-conc-timed3` vs `glm52-l6conc` (1 new env) | **FLAT ~247 ms** | low (diagnostic: confirms device-bound, not launch) |
| **2a** | (d) RESIDENT-fp8 all-expert, **zero per-step dequant** | **existing-flag A/B** | `glm52-fp8routeb-resident.env` ✅ | **largest cut** (dequant gone; AIP↑) | **HIGH** — the real pole-kill, gated on KV fit at short ctx |
| **2b** | fp8-FUSED (int4-resident, in-graph dequant) | **existing-flag A/B** | `glm52-fp8routeb-timed.env` ✅ | moderate cut (still per-step dequant) | MED — safe-memory arm, smaller cut on a dequant-bound pole |
| **3** | (c) engine drives M>1 all-expert MoE replay | **real build** (capture + wire) | `glm52-l6-static` + M64/M128 capture | flat alone; **= RANK 2 cut when stacked** | MED — engine's true conc role; carrier for fp8 + overlap |
| **4** | (b) async dequant‖GEMM cross-layer overlap | **real build**, needs RANK 3 | new `MMEL_ASYNC_PIPELINE=1` | toward max(dequant,GEMM) | LOW — GC may already overlap; RANK 2 moots the dequant |

**Lead experiment (run today, no build):** RANK 1 — `glm52-conc-timed3` (OFF) vs `glm52-l6conc` (ON,
`MODERN_MOE_EXEC=1`), `conc_sweep.sh --levels 64,128`, step-timer A/B. **The decisive build to queue
right behind it:** RANK 2a — `glm52-fp8routeb-resident.env` at `--levels 1,16,32`, watch the c32 step
collapse and AIP cross 50% (the proof the per-step dequant pole is gone). Everything in RANK 3/4 only
earns its build cost AFTER RANK 2 shows fp8-resident flattens the step.

---

## 6. What this plan explicitly does NOT chase (so it isn't re-litigated)

- **`HPU_MOE_ROUTED_BSGT1` / `KBUCKET` / `SEQ_OFFSET_CLONE` / routed-K** — inert at concurrency; K
  saturates to E=32 (all-expert) for T≥4 (`CONCURRENCY_FILL_FIX.md` §3c, `moe_wna16_hpu.py:147,289`).
  (Separately, `glm52-concurrency-routed-bsgt1-win` banked a +15% from BSGT1 at c128 via the
  routed-op-at-bs>1 admission — that is a DIFFERENT, already-won lever and is orthogonal to the
  per-step all-expert dequant pole this plan attacks.)
- **TP=8 collective reduction** — 6.25 ms = 2.6% of the step, no straggler (this session). Not the pole.
- **The slow per-expert `fp8_allexpert_moe` Python LOOP timing as a reason to avoid fp8** — that was the
  *loop overhead* (per-expert convert/cast/mark_step), measured slow for single-stream; the RESIDENT
  path (RANK 2a) has NO per-step dequant and the FUSED op (RANK 2b) removes the loop overhead. The
  "fp8 is 3.3× slower / OOMs" finding is superseded for concurrency (`CONCURRENCY_FILL_FIX.md` §7).
- **Per-bucket ATTENTION capture in the engine** — the MLA+DSA attention is context-dynamic and
  per-bucket recipe-switched; `ENGINE_BUILD_GAP_AUDIT.md` §4 proves it must stay on the stock bucketed
  path. RANK 3 captures ONLY the shape-static MoE tail, never attention.

---

### Evidence index (file:line)
- Pole: `_src/vllm_gaudi/extension/ops.py:1471,1486-1489,1492` (all-32-expert dequant loop + 1 mark_step
  + 1 grouped GEMM); `mmel/CONCURRENCY_FILL_FIX.md` §3 (the 69→237 ms balloon, K=E=32 at T≥4).
- L6 op-for-op chain (engages all batch, MoE=`layer.mlp`): `vllm-gaudi-patch/v1/worker/mmel_l6_chain.py:996-1093,1256`;
  ENGAGE banner `mmel_l6_exec.py:457`. Static-chain M=1 gate: `mmel_l6_chain.py:1194,493`.
- MoE island captured at M=1/K=8 (NOT all-expert): `mmel/cap_routed/manifest.txt:1-2`;
  `vllm-gaudi-patch/v1/worker/mmel_moe_island.py:22-35`.
- Resident-fp8 zero-per-step-dequant: `hpu-moe-ext/hpu_moe_ext/fp8_routed_moe.py:457-553` (esp. `:474`);
  90.6 GB/card + FREE_INT4 + short ctx in `moe_wna16_hpu.py` fp8-experts block; env
  `models/glm52-fp8routeb-resident.env`.
- Fused-fp8 still dequants in-graph per step: `fp8_routed_moe.py:580-582,714,864`; env
  `models/glm52-fp8routeb-timed.env`. Driver/engage log `fp8_routed_moe.py:686`.
- Async/overlap already-collapsed-by-GC caveat + RawCS substrate: `mmel/STACK_COLLAPSE_MAP.md` §0,§4;
  `mmel_l6_chain.py:1439` (`RawCsIslandReplay`, STAGED for B5/S4).
- Attention must stay stock: `mmel/ENGINE_BUILD_GAP_AUDIT.md` §4.
- Harness + serve: `mmel/conc_sweep.sh:69-127`, `containers.sh`, `common.env` (`BIND_IP/PORT/API_KEY`).
