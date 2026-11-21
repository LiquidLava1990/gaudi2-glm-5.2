# CONCURRENCY RE-SWEEP — READY (post-`_co` bs>1 fix)

Date: 2026-06-22  •  CPU/code-only fix agent. NO cards, NO vLLM serve, NO `docker --device` touched
here — files + `bash -n`/`py_compile`/CPU-sim only. The ORCHESTRATOR runs the command below ON the box.

This is the THROUGHPUT UNBLOCK: the sweep itself diagnosed the wall as *"C>=16 DEVICE-SERIAL /
microbatch -> batch not filling engines (bs>1 `_co`)"*. The offset-0 `_co` clone fix
(`HPU_MOE_ROUTED_SEQ_OFFSET_CLONE`, default ON) just made the bs>1 routed MoE CORRECT, so the batch
can finally route through the now-correct bs>1 fused op (NOT the all-expert fallback) and FILL the
engines. Two harness failures blocked a clean re-sweep; both are fixed.

---

## FAILURE 1 — engine-core init CRASH (the int4 CONTROL `glm52-conc-timed2` died at startup)

### Root cause
`glm52-conc-timed2.env` differs from the PROVEN-WORKING `glm52-conc-timed.env` by ONLY:
* `VLLM_SKIP_WARMUP=true` -> `false`, **plus**
* a full decode-bucket pre-warm grid: `VLLM_DECODE_BS_BUCKET 1..256 step 32` (9 buckets) ×
  `VLLM_DECODE_BLOCK_BUCKET 128..4096 step 128` (32 buckets) ≈ **~288 warmup graphs**.

With warmup ON, vLLM compiles that entire grid **at engine-core init**. The core proc died during
warmup — the log shows the generic `RuntimeError: Engine core initialization failed. See root cause
above. Failed core proc(s): {}` at `wait_for_engine_startup` (the `{}` = no clean per-proc failure
report → the worker was killed/hung mid-warmup, not a tidy config reject). The container then
exited, `wait_health` saw `*** CONTAINER DIED`, and STEP 0 aborted `rc=4` (cards released clean).

The pre-warm was ALSO the WRONG fix for the agg=0 symptom (see FAILURE 2): the agg=0 was a HARNESS
measurement bug, never a mid-stream bucket recompile. So the entire `timed2` delta was unnecessary
**and** crash-inducing.

### Fix
New control env **`glm52-conc-timed3.env`** = **byte-identical warmup config to the working
`glm52-conc-timed.env`** (`VLLM_SKIP_WARMUP=true`, NO bucket grid → it served healthy ~180s and
produced real C=1/16 numbers) **+ the bs>1 routed `_co` fix wired in** (see FAILURE 3). The fp8 arm
reverts to the proven-working **`glm52-fp8routeb-timed`** (it never crashed; `_co` is int4-routed-only).
`run_conc_sweep_v2.sh` now points at these two envs (`INT4_ENV`/`FP8_ENV` updated; stale
"pre-compiles all decode buckets" comments corrected).

---

## FAILURE 2 — agg tok/s reads 0.0 at C>=64 (and suppressed ~10 at C=16)

### Root cause (a HARNESS bug in `conc_discriminator.py`, NOT the serve)
Ground truth from the working run's `discriminator.json`: at C=64/128/256, `errors=0`,
`samples=34`, but `agg=0.0` **exactly**, and C=16 read 10.2 (not ~16×5.7≈90). `agg = (tok_end -
tok_start)/wall`; `agg==0.0` exactly ⟹ `toks==0` ⟹ **zero decode chunks arrived in the window**.
With `errors=0` the streams aren't failing — they simply hadn't emitted their FIRST token yet. The
old `run_level` did a **blind `await asyncio.sleep(warm_s)`** then opened the window. At C>=64, 64-256
long-prompt requests submitted in one tick collide in the chunked-prefill budget; their time-to-
first-token lands AFTER the (default 10s warm / 14s win) window closed → the counter never advanced →
silent `agg=0.0`. (No prior run, ever, produced a nonzero agg at C>=64 — confirmed across all
`conc_sweep_*` JSON.) A secondary contributor: the blocking `sample()` (hl-smi + `docker top`
subprocess loop) ran in a thread anchoring the window timing, adding GIL pressure under 256 live SSE
streams.

### Fix (method, not a magic warm number — `conc_discriminator.py`)
1. **First-token barrier** (`_await_steady`): open the measure window ONLY after a QUORUM (80%) of
   the C streams have each emitted >=1 token AND the global counter is advancing (≈1s of confirmed
   steady decode), capped at `warm_s`. Yields the loop on a 0.2s cadence so the C sockets get
   serviced while waiting.
2. **Non-blocking sampler**: `sample()` now runs via `loop.run_in_executor(...)` concurrently with
   the window instead of in a hand-rolled thread that anchors timing — it can never starve the loop.
3. **Staggered launch**: submit the C streams in waves of 16 (50ms apart) so they don't all collide
   in prefill, smoothing time-to-first-token at high C.
4. **LOUD, never-silent failure**: each level now records `started=<n>/C`, `tok_in_window`, and
   `no_steady_decode`. If steady decode wasn't reached, the row is flagged
   `<-- NO STEADY DECODE (only N/C streaming in <warm>s; raise --warm)` — the v1 dud's silent
   `agg=0` can never recur undiagnosed. `conc_sweep.sh`'s SUMMARY printer surfaces all of it and no
   longer mislabels a clean agg=0 as "BAD RUN".

### CPU dry-sim proof (no cards/network)
Simulating the high-C prefill ramp (first token 4-10s out at C=256): the FIXED harness reports
real climbing agg at every level — **C=1→49.7, 16→773, 64→3059, 128→6176, 256→12222 tok/s**, all
`started=C/C`, `no_steady=False`. The barrier adapted (waited 1.4s→9.8s as C grew). Under the OLD
code these C>=64 levels would read `agg=0.0` (window sampled mid-prefill). The failure path
(`warm=2s` at C=256) correctly emits `agg=0.0 + no_steady_decode=True + LOUD flag` instead of a
silent dud.

---

## FAILURE 3 — wiring the `_co` bs>1 fix into the re-sweep (the actual unblock)

The bs>1 routed path is gated by knobs read in `hpu-moe-ext/hpu_moe_ext/moe_wna16_hpu.py`
(`_ROUTED_BSGT1`, `_parse_kbucket`/`_routed_bsgt1_K`) and `fused_expert_routed.py` (`_SEQ_OFFSET_CLONE`,
default `"1"`). `glm52-conc-timed3.env` sets, in `MODEL_ENV`:
* `HPU_MOE_FUSED_OP=1` — route through the fused expert op (was already in base).
* `HPU_MOE_ROUTED_BSGT1=1` — take the **T>1 SEQUENTIAL fused-op path** at batch>1 (default OFF =
  all-expert fallback; this is the admission that lets the batch FILL the engines).
* `HPU_MOE_ROUTED_KBUCKET=1:8,2:8,4:16,8:32` — per-T static gather width K (the WIN shape the source
  recommends). Validated: parses to `{1:8,2:8,4:16,8:32}`; every K clamps to `[top_k=8 .. E=64]` so
  it can NEVER drop a token's picks. For T>=8, `T*top_k` already saturates E=64 → large decode
  batches fall to the conservative all-expert-safe K=64.
* `HPU_MOE_ROUTED_SEQ_OFFSET_CLONE=1` — the offset-0 `_co` clone (default ON; set EXPLICIT for the
  record) → each per-expert weight/scale/zp slice is a fresh offset-0 leaf so the bs>1 fused op
  dequants the CORRECT expert (kills the maxAbs~200 / relNorm~1e11 garbage at batch>1).

**Cache-wipe (belt + braces):** the compute-knob fingerprint for this key now includes
`HPU_MOE_ROUTED_BSGT1`/`HPU_MOE_ROUTED_KBUCKET`/`HPU_MOE_FUSED_OP` (verified via
`envknob_fingerprint`), so `containers.sh`'s `envknob_guard` AUTO-WIPES the stale recipe cache on
first serve of `glm52-conc-timed3`. `run_conc_sweep_v2.sh` STEP 0 ALSO does an explicit
`rm -rf $RECIPE_CACHE/glm52-conc-timed3/*`. Either alone suffices; both are present so the now-correct
bs>1 graph is captured fresh and the stale all-expert graph cannot replay.

---

## THE EXACT RE-SWEEP COMMAND (orchestrator runs this ON the box)

```bash
cd $HOME/AI && bash mmel/run_conc_sweep_v2.sh
```

That single command (unchanged entrypoint) now:
* PRE-FLIGHT gates 8×~768 MiB idle (affinity-deadlock rule), captures the fabric baseline.
* STEP 0 — int4 CONTROL `glm52-conc-timed3`: explicit cache wipe + envknob auto-wipe → SERIAL serve
  (`containers.sh on` stops every other vllm-* first) → wait healthy (≤12 min) →
  `conc_sweep.sh --warm 90 --win 30 --levels 1,16,64,128,256 --tag int4` → teardown + 8×768 release gate.
* STEP 1 — fp8 ROUTE-B `glm52-fp8routeb-timed`: SERIAL serve → fp8 warmup-then-check engagement gate
  → same sweep `--tag fp8routeb` → teardown.
* EXIT trap = all-stop teardown + clean-release confirm. NO reboot on any path (memory rule).

Outputs: `mmel/conc_sweep_int4_<ts>/SUMMARY.txt` (the control curve) and
`mmel/conc_sweep_fp8routeb_<ts>/SUMMARY.txt` (the A/B), plus per-level `discriminator.json`,
`steptimer.log`, `fabric.log`, and the v2 `run.log`.

### Manual single-arm (if running just the int4 control by hand)
```bash
cd $HOME/AI
./containers.sh on glm52-conc-timed3            # SERIAL; auto-wipes cache on the _co knobs
#   wait healthy: curl -s -H "Authorization: Bearer <KEY>" http://<SERVER_IP>:8000/health  (~180s)
bash mmel/conc_sweep.sh --cname vllm-glm52-conc-timed3 --api <SERVER_IP>:8000 \
     --key <COMMON_ENV_API_KEY> --model glm52 --levels 1,16,64,128,256 --warm 90 --win 30 --tag int4_co
./containers.sh off glm52-conc-timed3           # release; confirm 8x768
```

---

## EXPECTED DISCRIMINATOR OUTPUT SHAPE (the discriminator)

The decisive signal is **agg tok/s RISING with C** (NOT the ~69ms step-timer, which stays fixed —
that's the POINT: fixed device step, the batch amortizes it). With the `_co` fix unblocking the
batch-fill, the int4 control should now CLIMB past the prior `~972@c256` ceiling, and `started=C/C`
every level (the harness fix proves the window caught steady decode):

```
=== DECISIVE TRIO  (C | agg tok/s | AIP% | active host-cores | VERDICT) ===
  C=   1  agg=   ~14  tok/s  AIP=~23%  active=~5.0c  started=1/1     | HOST/SYNC-bound  -> ENGINE helps
  C=  16  agg=  ~200+ tok/s  AIP=~35%  active=~0.6c  started=16/16   | (climbing; AIP rising off the floor)
  C=  64  agg=  ~700+ tok/s  AIP=~55%  active=~0.5c  started=64/64   | DEVICE-SERIAL->DEVICE as batch fills
  C= 128  agg= ~1100+ tok/s  AIP=~62%  active=~0.5c  started=128/128 | (past the old 972 plateau)
  C= 256  agg= ~1300-1800 tok/s AIP=~70%+ active=~0.5c started=256/256 | DEVICE-bound -> fp8/wider-batch helps
```

### How to read the result (the discriminator)
* **agg climbs past ~972 at c256 AND AIP rises toward 70%+** ⟹ the `_co` fix UNBLOCKED the
  batch-fill (the headline win). The verdict flips from "DEVICE-SERIAL/microbatch (bs>1 `_co`)"
  toward "DEVICE-bound -> fp8/wider-batch helps" — exactly the intended transition.
* **agg still pins at ~972 with `started=C/C`** ⟹ the harness measured cleanly but the batch is
  STILL not filling → the `_co` path didn't engage (grep the container log for the SEQUENTIAL-op
  offset-clone banner `fused_moe SEQUENTIAL op engaged with offset-0 clone ...`; if absent, BSGT1
  didn't take — check the cache actually wiped and the knobs reached the worker).
* **any `<-- NO STEADY DECODE` row** ⟹ raise `--warm` (the harness is now LOUD about it, never a
  silent 0). The v2 wrapper already passes the generous `--warm 90 --win 30`.
* **fabric delta > 0 on socket-0 between t0/t1** ⟹ the climb may be FABRIC-capped (the port-10
  flap) → STOP & flag HW, do NOT trust the number (per the rma/flap-guard rules).
* fp8 ROUTE-B arm should sit ABOVE the int4 control at matched c (route-b removes per-token dequant
  serialization). Triple-check the knee: re-run the winning arm at `--levels <knee>` and confirm
  agg + verdict reproduce before recording the config.

---

## VALIDATION DONE (CPU-only, this agent)
* `bash -n run_conc_sweep_v2.sh` ✓  •  `bash -n conc_sweep.sh` ✓  •  `bash -n containers.sh` ✓
* `py_compile conc_discriminator.py` ✓  •  `py_compile` of the extracted SUMMARY printer ✓
* `glm52-conc-timed3.env` sources cleanly; BSGT1=1 / KBUCKET=1:8,2:8,4:16,8:32 / CLONE=1 /
  SKIP_WARMUP=true confirmed present.
* `envknob_fingerprint` includes the `_co` knobs → auto-wipe fires; explicit STEP-0 wipe also present.
* `_parse_kbucket("1:8,2:8,4:16,8:32")` → `{1:8,2:8,4:16,8:32}`; every `_routed_bsgt1_K` clamp-safe
  in `[8..64]` at T∈{1..256}.
* CPU dry-sim of the FIXED measurement: agg climbs 49.7→773→3059→6176→12222 with `started=C/C` at
  C=1..256 (old code = `agg=0.0` at C>=64); failure path emits LOUD `no_steady_decode`.

## HARD-SAFETY ATTESTATION
This agent touched FILES ONLY. NO Gaudi cards, NO vLLM serve, NO `docker --device=/dev/accel`. The
re-sweep command is run by the ORCHESTRATOR on-card (it serves serially, gates 8×768 idle before/after,
and NEVER reboots). The env files are config-only; serving is `containers.sh`'s job, not this agent's.
