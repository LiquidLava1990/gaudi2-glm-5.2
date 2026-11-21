# CONCURRENCY_READY_v2 — corrected control config + warmup-then-check fp8 gate

**Date:** 2026-06-22 · **Scope:** CARD-FREE root-cause + correction of the failed concurrency sweep
(both arms were duds). NO card touched, NO serve run, NO `--device`. Supersedes the run command in
`CONCURRENCY_READY.md` §4 with three real fixes the v1 plan missed.

> Companion to `CONCURRENCY_RUNPLAN.md` (design) and `CONCURRENCY_READY.md` (v1 go/no-go). This
> file is the **corrected** go: it explains WHY `conc_sweep_int4_20260622_032219` collapsed to
> agg=0 and `glm52-fp8routeb-timed` SKIPPED, and gives the exact corrected config + gate + command.

---

## 0. WHAT FAILED — the two duds, root-caused (card-free, from the on-disk artifacts)

### Arm A — int4 CONTROL (`glm52-conc-timed`): agg 5.7@c1, 10.2@c16, then 0.0 @ c64/128/256

The smoking gun is in `conc_sweep_int4_20260622_032219/steptimer.log`:
```
[step-timer] n=200 exec_med=0.0ms gap_med=69.3ms step=69.3ms fwd/s=14.43   # ALL 8 ranks, EVERY level
```
**`fwd/s=14.43` and `AIP≈22–25%` are FLAT across c=1…256.** The step never widened with the batch.
That is the single-stream cadence (the 68.8ms / 14.5 tok/s no-MTP bs=1 number from
`DEVICE_WALL_DIG.md:8`), reproduced unchanged at every concurrency level. Three compounding causes:

1. **The brief's "fused-op bs=1-only → batched int4 fails → agg=0" hypothesis is WRONG (falsified
   against the code).** At c>1 the control does NOT call the int4 fused op. The fused op
   (`HPU_MOE_FUSED_OP=1`) only fires inside the routed gate `tokens*top_k <= HPU_MOE_ROUTED_K`
   (=8) — i.e. T==1 decode only (`moe_wna16_hpu.py:1811`, the `_routed_ok = (_ROUTED_K>0 and
   _T*top_k <= _ROUTED_K)` test with `_ROUTED_BSGT1` unset). At T>1, `tokens*top_k > 8` →
   `_routed_ok=False` → it falls straight through to the **stock all-expert int4 op**
   `layer.moe_op(...)` = `VllmMixtureOfExpertsOpWNA16` (`moe_wna16_hpu.py:1988`). **That stock
   all-expert path IS the documented 972 path** (see §1) — it does NOT break at bs>1 and reads
   each expert once *per step*, not per token (`BATCHED_MOE_FIX.md §4`, `ops.py:1486`). So the int4
   fused op being bs=1-only is a **red herring** for the control; the control was already on the
   correct op at c>1.

2. **THE REAL CAUSE OF agg=0 (the measurement, not a serve crash): `err=0` at every level.** The
   discriminator's `Load` counts streamed decode-token chunks inside a fixed window
   (`conc_discriminator.py:102-111`); `agg = (tok_end − tok_start)/wall`. With `err=0` the requests
   are NOT failing — **no DECODE tokens streamed inside the window**, so the counter delta was 0.
   Why no decode tokens at c≥64:
   - `glm52-conc-timed.env` sets `VLLM_SKIP_WARMUP=true` AND has **NO decode-bucket pre-warm**
     (`grep VLLM_DECODE_BS_BUCKET → none`). The first time each NEW decode batch-size bucket
     (16, 64, 128, 256) is hit, the lazy engine **JIT-compiles that bucket's recipe mid-stream** —
     a multi-second-to-minute stall (the FP8B2 cold start was ~195s; a fresh decode bucket is a
     smaller but still multi-second compile).
   - `conc_sweep.sh` uses `WARM=10` and `WIN=14` (`conc_sweep.sh:66`). At c≥64 the 10s warmup +
     14s window does NOT outlast the bucket JIT + the prefill of 64–256 concurrent
     `max_tokens=2000` `ignore_eos` streams (each prefilling the multi-hundred-token `LONGPROMPT`
     through a shared `--max-num-batched-tokens 16384` budget → prefills serialize). The window
     samples while the batch is still ramping/compiling → 0 decode chunks → `agg=0`.
   - At c=1 (5.7) and c=16 (10.2) the bs=1/bs=16 buckets compile fast enough that *some* decode
     streamed in the window — but even c=16's 10.2 is the single-stream-class number (the step
     never widened: `fwd/s=14.4`), i.e. the window still mostly caught warmup, not steady batched
     decode.

3. **The steptimer reading is END-OF-RUN + stale.** `conc_sweep.sh:127` greps
   `docker logs --tail 4000 | grep step-timer | tail -16` ONCE at the very end. The timer prints
   every `HPU_STEP_TIMER_N=200` steps; with concurrency only ever ramping (never reaching steady
   batched decode), the last printed line is the warmup/low-batch cadence. So `fwd/s=14.4` is **not
   evidence the c=256 step is 69ms** — it is evidence the serve never got past the bs≈1 bucket in
   the measured windows.

**Verdict on Arm A:** the *config* is essentially correct for 972 (stock all-expert at c>1), but the
*run* failed because (a) no bucket pre-warm + `SKIP_WARMUP=true` → mid-stream JIT, and (b) the
warmup/window were far too short to reach steady batched decode. **Fix = pre-warm the decode buckets
+ much longer warmup/window + measure agg only after steady decode (§2).**

### Arm B — fp8 ROUTE-B (`glm52-fp8routeb-timed`): engagement gate read fp8-op-loaded=0 → SKIPPED

This is the brief's hypothesis #2, and it is **CONFIRMED against the loader code**:

- The `loaded FUSED fp8 op torch.ops.hpu_moe_ext_fp8.fused_expert_fp8` log line is emitted by
  `_load_fp8_fused_op()` (`fp8_routed_moe.py:664`), which is called **lazily from inside
  `fp8_fused_moe()`** (`fp8_routed_moe.py:743`, `op = _load_fp8_fused_op()`). `fp8_fused_moe` is
  only reached on a real decode forward via
  `apply_monolithic → _fp8_fused_moe_routed (moe_wna16_hpu.py:1788) → fp8_fused_moe`.
  **=> the op load + its log line happen on the FIRST DECODE FORWARD, not at weight-load.**
- At **weight-load**, with `glm52-fp8routeb-timed.env` setting `HPU_MOE_FP8_FREE_INT4=0` (int4 kept
  resident), the ONLY fp8-related load-time line is the `_alloc_fused_zp` zero-point alloc
  (`moe_wna16_hpu.py:525`) — **NOT** `loaded FUSED fp8 op`, and **NOT** the
  `converted N local int4 experts → resident` line (that fires only in the FREE_INT4 conversion
  path, which this env disables). So right after `/health` the `loaded FUSED fp8 op` count is
  legitimately 0 until traffic flows.
- **This already burned a prior run:** `ab_FP8B2.txt` shows `ENGAGE: alloc-direct-scale=8
  fp8-op-loaded=0` → `*** WARNING: fp8 path did NOT fully engage … (FALSE NULL)`. The op WAS fine;
  the gate just checked before any forward exercised it. (Note FP8B2 was a DIRECT env so it had the
  `alloc-direct-scale` line; the two-hop `glm52-fp8routeb-timed` will have NEITHER load-time fp8
  line, only `_alloc_fused_zp` — so an even-earlier 0.)

**Verdict on Arm B:** the gate checked too early. **Fix = drive ≥1 warmup decode request, THEN check
the `loaded FUSED fp8 op` line (§3).** The env DOES enable the path (`HPU_MOE_FP8_EXPERTS=1 +
HPU_MOE_FP8_FUSED=1`, two-hop, K=None all-expert fp8 at concurrency — `moe_wna16_hpu.py:1632`); it
just needed traffic before the proof line exists.

---

## 1. THE RIGHT CONCURRENCY CONTROL CONFIG (what achieves ~972 @ c=256) — with EVIDENCE

**The control op is the STOCK all-expert int4 op `VllmMixtureOfExpertsOpWNA16`, reached at c>1 when
`tokens*top_k > HPU_MOE_ROUTED_K`. `HPU_MOE_FUSED_OP=1` is HARMLESS in the control (it only changes
the T==1 routed path, which at c>1 is never taken) but is also IRRELEVANT to the throughput number —
so it can stay or be removed; it does NOT need the `_co` patch and does NOT gate bs>1.**

Evidence the 972 is the stock all-expert path (not the fused op, not a special env):
- `BATCHED_MOE_FIX.md §4` (the load-bearing reconciliation, CPU-validated): *"The stock all-expert
  path **already reads each expert once per STEP** (not per token — `ops.py:1486`), so the live
  972 tok/s @ c=256 is **host/sync-bound … NOT read-bound**."* and the per-step read ceiling is
  ≥13k tok/s — i.e. the stock op is NOT the cap, the host fences are.
- `memory/glm52-single-stream-rootcause.md:10`: the 972@c256 was measured **incidentally** during
  the 2026-06-18 single-stream dig (*"throughput hit 972 tok/s @ batch-256 … only batch=1 is
  host-bound (the 142ms … amortizes to ~0 across a 256-batch)"*). **There is no dedicated "972
  env" recorded** — it was the same int4 serve, just driven at batch-256. The config that
  reproduces it is the plain int4 all-expert serve at `--max-num-seqs 256` = exactly
  `glm52-conc.env` / `glm52-conc-timed.env`.
- The route to a RISING curve is NOT a different op — it is **letting the batch actually form**
  (pre-warm + long enough window). The stock op amortizes the ~69ms host-bound step across the
  batch: at a running batch of B decode tokens/step, agg ≈ B × 14.4 tok/s (the device-serial floor
  the engine/fp8 lever then attacks). 972 ≈ a running batch of ~67 at 14.4 fwd/s — i.e. the curve
  rises with B until the host/sync wall caps it near c≈256.

**=> The right control config is `glm52-conc-timed.env` (int4, mns=256, stock all-expert at c>1)
WITH the two run-level fixes baked in below (decode-bucket pre-warm + longer warmup/window). Do NOT
switch ops, do NOT set `HPU_MOE_ROUTED_BSGT1`, do NOT apply `_co`.**

### The ONE config edit the control needs: pre-warm the decode buckets

The control collapsed because `VLLM_SKIP_WARMUP=true` + no bucket pre-warm → mid-stream JIT at each
new batch size. Two ways to fix, pick ONE:

**Option 1 (preferred — pre-warm the decode buckets, keeps SKIP_WARMUP for fast startup):** add the
decode bucket grid so vLLM pre-captures bs=1…256 recipes at startup. Append to `MODEL_ENV` in a NEW
env file `glm52-conc-timed2.env` (copy of `glm52-conc-timed.env` + these — do NOT edit the original):
```
-e VLLM_SKIP_WARMUP=false
-e VLLM_DECODE_BS_BUCKET_MIN=1 -e VLLM_DECODE_BS_BUCKET_STEP=32 -e VLLM_DECODE_BS_BUCKET_MAX=256
-e VLLM_DECODE_BLOCK_BUCKET_MIN=128 -e VLLM_DECODE_BLOCK_BUCKET_STEP=128 -e VLLM_DECODE_BLOCK_BUCKET_MAX=4096
```
(`VLLM_DECODE_BS_BUCKET_MIN=1` is the only bucket var `glm52-c50-fixed.env` already sets — extend it
to the full 1→256 grid so c=16/64/128/256 each have a pre-compiled recipe.) Startup is longer
(warmup compiles all buckets once) but every sweep window then hits a WARM bucket → no mid-stream
JIT. **This is the clean fix.**

**Option 2 (no env change — absorb the JIT in a longer warmup):** keep `glm52-conc-timed.env`
as-is and instead give the sweep a long per-level warmup so the first-touch JIT for that bucket
completes BEFORE the measure window (see §2 `--warm 90 --win 30`). Cheaper to set up, but each level
pays the JIT inside its warmup (slower sweep) and is more fragile (a slow bucket can still bleed into
the window). **Prefer Option 1; fall back to Option 2 if you must not add an env file.**

---

## 2. THE CORRECTED SWEEP INVOCATION (longer warmup/window + steady-decode agg)

The v1 `conc_sweep.sh --warm 10 --win 14` (its defaults) is too short for c≥64. **The harness already
accepts `--warm`/`--win` flags — no code change needed; just pass bigger values** (and use the
pre-warmed env from §1 Option 1 so the warmup isn't eaten by JIT):

```bash
bash mmel/conc_sweep.sh --cname vllm-glm52-conc-timed2 --api "$API" --key "$KEY" \
     --model glm52 --levels 1,16,64,128,256 --tag int4 --warm 90 --win 30
```
- `--warm 90`: at each level, hold C steady streams for 90s before measuring. This outlasts (a) any
  first-touch decode-bucket JIT and (b) the prefill ramp of 64–256 concurrent `LONGPROMPT`+2000-tok
  streams, so the window opens on STEADY batched decode.
- `--win 30`: a 30s steady window (vs 14) gives the streamed-token counter a clean, large delta and
  averages over any per-bucket cadence jitter.
- With Option 1's pre-warm, `--warm 45 --win 30` is usually enough (buckets already compiled); keep
  90 if startup pre-warm is skipped or to be safe on the first real run.

**Steptimer cross-check (do it RIGHT this time):** the v1 end-of-run `tail -16` is stale. After the
sweep, confirm the c=256 step actually WIDENED by grepping the timer lines that printed DURING the
high-c window (they will show `fwd/s` still ~14 but the *running batch* large → agg = batch×fwd/s).
The decisive proof the curve is real is **agg RISING with c** in `discriminator.json` (e.g.
~5.7→~90→~400→~700→~970), NOT the steptimer ms (which stays ~69ms host-bound — that is the POINT:
the step is fixed, the batch amortizes it). If agg is still flat/0 at c≥64 after this, the bucket
pre-warm did not take → check `docker logs` for `Recipe ... not found`/recompile spam mid-stream.

---

## 3. THE CORRECTED fp8-ENGAGEMENT GATE (warmup-then-check — drives traffic FIRST)

Replace the v1 `CONCURRENCY_READY.md §3` gate (which checks right after `/health`) with this
**warmup-then-check** gate. It sends a handful of decode requests, waits for them to actually decode
(so `apply_monolithic → _fp8_fused_moe_routed → fp8_fused_moe → _load_fp8_fused_op` runs and emits
the log line), THEN greps. Two-hop env (`glm52-fp8routeb-timed`): the proof is the op-load line; do
NOT require the DIRECT `alloc-direct-scale` line (that env doesn't set `HPU_MOE_FP8_DIRECT`).

```bash
# fp8-ENGAGEMENT GATE v2 (WARMUP-THEN-CHECK) — run AFTER /health=200, BEFORE conc_sweep.sh.
# The fp8 op loads LAZILY on the first decode forward (fp8_routed_moe.py:743), NOT at weight-load,
# so we must DRIVE traffic, let it decode, THEN check the 'loaded FUSED fp8 op' line.
CN=vllm-glm52-fp8routeb-timed
API=<SERVER_IP>:8000
KEY=${VLLM_API_KEY}   # common.env API_KEY

echo "--- fp8 gate: driving warmup decode traffic (forces the lazy op load) ---"
for i in 1 2 3 4; do
  curl -s "http://$API/v1/completions" \
    -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
    -d "{\"model\":\"glm52\",\"prompt\":\"Warm the fp8 decode path (req $i): write three sentences about storage engines.\",\"max_tokens\":48,\"temperature\":0,\"ignore_eos\":true}" \
    -o /dev/null -w "  warm req $i -> http %{http_code}, %{time_total}s\n"
done
sleep 5   # let the lazy .so load + the INFO line flush to the container log

FP8OP=$(docker logs "$CN" 2>&1 | grep -c "loaded FUSED fp8 op torch.ops.hpu_moe_ext_fp8.fused_expert_fp8")
FP8FAIL=$(docker logs "$CN" 2>&1 | grep -ciE "FAILED to load FUSED fp8 op|did NOT .*register|falling back to the (loop|stock)")
echo "fp8-op-loaded=$FP8OP  fp8-load-failures=$FP8FAIL"
docker logs "$CN" 2>&1 | grep -iE "loaded FUSED fp8 op|FAILED to load FUSED fp8|did NOT .*register|fused_expert_fp8" \
  | sed 's/\x1b\[[0-9;]*m//g' | head
if [ "$FP8OP" -lt 1 ] || [ "$FP8FAIL" -gt 0 ]; then
  echo "*** ABORT: fp8 did NOT engage even AFTER warmup traffic -> the sweep would be a FALSE NULL."
  echo "    Check: is_lazy mode + the *_fp8_lazy.so present? (loader logs the exact mode/.so"
  echo "    mismatch above). The op loads on first decode forward; if still 0, the path is"
  echo "    genuinely not running (env flags not applied, or _fp8_fused_moe_routed returned None"
  echo "    -> AWQ/non-silu/.so-missing). Fix before sweeping."
  exit 1
fi
echo "OK: fp8 route-b ENGAGED (two-hop all-expert fused fp8 op, K=None at concurrency) -> sweep is REAL fp8."
# (fp8-op-loaded should be ~8 = one per TP worker; >=1 passes. _alloc_fused_zp at load is the
#  zero-point alloc, NOT proof of engagement — only the op-load line counts.)
```

**Why warmup-then-check is correct (vs v1's check-after-health):** v1 grepped immediately after
`/health` returned 200. But `/health` flips green at engine-ready (weights loaded), BEFORE any
decode forward — and the fp8 op load is gated behind that first forward (`fp8_routed_moe.py:743`).
v1 therefore read 0 every time = the FP8B2 false-null. Driving 4 short decode requests + a 5s flush
guarantees the lazy `torch.ops.load_library` ran and the INFO line is in the log.

---

## 4. THE FULL CORRECTED RUN SEQUENCE (card-free here; user/orchestrator runs it on the box)

> SERIAL (one serve on the 8 cards at a time); each serve 8×768-guarded before/after; clean-fabric
> 180s Δ gate (delayed-onset). All memory hard gates apply. DO NOT auto-run.

```bash
cd $HOME/AI
KEY=${VLLM_API_KEY}    # common.env API_KEY
API=<SERVER_IP>:8000                                  # Tailscale bind (NOT localhost)

# ---- PRE-FLIGHT: cards idle (8x768) + clean fabric (idle x2, Δ≈0 over 180s) ----
hl-smi --query-aip=index,memory.used --format=csv,noheader   # MUST be 8x ~768 MiB

# ============================================================================================
# STEP 0 — int4 CONTROL, FIXED (the real 972 curve). Pre-warmed buckets + long warmup/window.
# ============================================================================================
# Use glm52-conc-timed2.env (= glm52-conc-timed.env + the §1-Option-1 decode-bucket pre-warm).
# (If you did NOT create that env, use glm52-conc-timed.env with --warm 120 --win 30 instead —
#  §1 Option 2; the JIT is then absorbed in the longer warmup.)
rm -rf /mnt/data1/recipe_cache/glm52-conc-timed2/*        # clean baseline (or rely on STALE guard)
./containers.sh on glm52-conc-timed2
# wait healthy (LONGER cold: warmup now pre-compiles all decode buckets — allow up to ~6-10 min;
#   loop curl http://$API/health with Bearer $KEY until 200, abort if the container dies)
bash mmel/conc_sweep.sh --cname vllm-glm52-conc-timed2 --api "$API" --key "$KEY" \
     --model glm52 --levels 1,16,64,128,256 --tag int4 --warm 90 --win 30
# EXPECT: agg RISING with c (~5.7 -> ~90 -> ~400 -> ~700 -> ~970), AIP climbing, discriminator
#   HOST/SYNC-bound at the c=256 knee. If agg is flat/0 at c>=64 -> buckets didn't pre-warm
#   (grep docker logs for mid-stream recompile) -> raise --warm or fix the bucket env.
./containers.sh off glm52-conc-timed2
for i in $(seq 1 36); do sleep 5; [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = 8 ] && break; done

# ============================================================================================
# STEP 1 — fp8 ROUTE-B (the headline). WARMUP-THEN-CHECK gate, then the sweep.
# ============================================================================================
# Add the SAME decode-bucket pre-warm to a glm52-fp8routeb-timed2.env (copy + the §1-Option-1 lines)
# so the fp8 curve doesn't JIT mid-stream either. (Cache ABSENT -> fresh compile, no stale risk.)
./containers.sh on glm52-fp8routeb-timed2
# wait healthy (cold + bucket pre-warm + fp8 .so compile on first start: allow ~8-12 min)

# ---- fp8-ENGAGEMENT GATE v2 (§3 WARMUP-THEN-CHECK) — drive traffic, THEN check; HARD STOP on 0 ----
#   (paste the §3 block here, with CN=vllm-glm52-fp8routeb-timed2)

# ---- the discriminator sweep (long warmup/window so the batch forms) ----
bash mmel/conc_sweep.sh --cname vllm-glm52-fp8routeb-timed2 --api "$API" --key "$KEY" \
     --model glm52 --levels 1,16,64,128,256 --tag fp8routeb --warm 90 --win 30
# EXPECT: agg ABOVE the int4 control at matched c (M3-shaped 1.4-1.9x at the knee), discriminator
#   flipping toward DEVICE-bound as fp8 removes the per-token dequant serialization.
./containers.sh off glm52-fp8routeb-timed2
for i in $(seq 1 36); do sleep 5; [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = 8 ] && break; done

# ============================================================================================
# STEP 2 — TRIPLE-CHECK the knee (re-run the winning level only; agg + verdict must reproduce)
# ============================================================================================
# e.g. knee c=128: re-up, re-run the §3 gate, then:
#   bash mmel/conc_sweep.sh --cname vllm-glm52-fp8routeb-timed2 --api "$API" --key "$KEY" \
#        --model glm52 --levels 128 --tag fp8routeb_recheck --warm 90 --win 30

# ---- TEARDOWN: confirm clean release; NO reboot (memory rule) ----
./containers.sh off
hl-smi --query-aip=index,memory.used --format=csv,noheader   # expect 8x ~768 MiB
```

---

## 5. WHAT CHANGED vs CONCURRENCY_READY.md v1 (the three corrections)

| # | v1 said | v2 correction | Why |
|---|---|---|---|
| **A** | the int4 fused op is bs=1-only / the `_co` patch is the throughput concern | the control is the **stock all-expert op** at c>1 (fused op never taken); `_co` truly irrelevant; the failure was **no decode-bucket pre-warm + too-short warmup**, NOT the op | `moe_wna16_hpu.py:1811,1988` (the K-gate falls to `layer.moe_op`); `steptimer.log` flat `fwd/s=14.4` + `err=0` = ramp/JIT, not crash |
| **B** | fp8 gate = grep `loaded FUSED fp8 op` right after `/health` | **warmup-then-check**: drive ≥4 decode reqs + 5s flush, THEN grep | the op loads LAZILY on first decode forward (`fp8_routed_moe.py:743`), not at weight-load; `ab_FP8B2.txt` proves the early check reads 0 = false-null |
| **C** | `conc_sweep.sh --warm 10 --win 14` (defaults) | `--warm 90 --win 30` + decode-bucket pre-warm env | c≥64 needs the batch to actually form past the bucket JIT + prefill ramp before measuring; else agg=0 |

**Unchanged from v1 (still correct):** the API endpoint `<SERVER_IP>:8000` + real `$KEY` (NOT
`localhost`/`EMPTY`); the `_co` patch is NOT needed for the sweep; cache hygiene is automatic (STALE
guard) + one explicit int4 wipe; the fabric 180s-Δ gate at the knee; SERIAL one-serve-at-a-time.

---

## 6. BLOCKERS / OWED

**No hard blocker — runnable with §4.** The two duds were a missing decode-bucket pre-warm (Arm A)
and a too-early engagement check (Arm B), both card-free-correctable above. Owed / watch-items:

- **The decode-bucket pre-warm env files** (`glm52-conc-timed2.env`, `glm52-fp8routeb-timed2.env`)
  are NOT yet created — they are a copy of the existing `*-timed.env` + the 4 `VLLM_DECODE_*`
  lines from §1 Option 1. (Pure-config; create them card-free before the run, or use §1 Option 2 =
  longer `--warm` with the existing envs and no new file.)
- **`conc_sweep.sh` needs NO code change** — it already exposes `--warm`/`--win`; just pass 90/30.
  (Optional hardening, not required: fold the §3 warmup-then-check fp8 gate into the harness behind
  a `--fp8-engage-check` flag, and have it FAIL LOUD if agg==0 with err==0 at any c≥64, flagging
  "ramp/JIT — raise --warm" instead of silently recording a 0. The current harness already flags
  `agg==0 & errors>0` but NOT `agg==0 & errors==0`, which is exactly the dud signature.)
- **`glm52/ab_fp8routeb_conc.sh` is still broken** (`bench_client` arg mismatch, C3 from v1) — the
  discriminator is the primary instrument; if a raw tok/s A/B is wanted use the corrected inline
  `bench_client` call from `CONCURRENCY_READY.md §4`.
- **If agg is STILL flat/0 at c≥64 after the pre-warm + long warmup:** that would be a real serve
  finding (the batch genuinely not forming — e.g. `--max-num-batched-tokens 16384` starving 256
  concurrent prefills, or a scheduler cap). The next dig would be `docker logs` for the running
  batch size per step + the vLLM scheduler stats, and dropping `--max-model-len` to free KV for
  more concurrent decode. But the evidence (`err=0`, flat single-stream cadence) points to
  ramp/JIT, so the pre-warm + longer window is the high-confidence fix to try first.

**Bottom line:** Arm A's config is right (stock all-expert int4 at mns=256 = the 972 path); it needs
decode-bucket pre-warm + `--warm 90 --win 30`. Arm B's env is right (two-hop fp8); it needs the
warmup-then-check gate so the lazily-loaded op's proof line exists before the check. Both fixes are
config/arg only — no kernel, no `_co`, no card touched. **GO with §4.**
