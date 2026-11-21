#!/usr/bin/env bash
# ============================================================================================
# run_conc_sweep_v2.sh — CORRECTED concurrency sweep (THE go script for CONCURRENCY_READY_v2 §4)
# ============================================================================================
# The biggest aggregate-number lane: the int4 CONTROL curve (the ~972 path = stock all-expert op
# at c>1) A/B'd against fp8 ROUTE-B, swept c=1,16,64,128,256, to land a CLEAN 972 -> 1300-1800
# throughput curve. This is the CORRECTED run: the v1 sweep DUDDED (both arms agg=0/SKIPPED) on a
# MEASUREMENT-WINDOW artifact, not a serve fault. The three fixes (baked in here, per v2):
#   1. DECODE-BUCKET PRE-WARM env (glm52-conc-timed2 / glm52-fp8routeb-timed2 = the *-timed envs +
#      VLLM_SKIP_WARMUP=false + the VLLM_DECODE_BS/BLOCK bucket grid 1->256) so every level hits a
#      PRE-COMPILED decode recipe instead of JIT-compiling the bucket mid-stream (v1: SKIP_WARMUP +
#      no bucket pre-warm -> agg=0 with err=0 at c>=64).
#   2. LONGER warmup/window: conc_sweep.sh --warm 90 --win 30 (v1 default 10/14 was too short for
#      c>=64 to form the batch past the bucket JIT + the 64-256 concurrent prefill ramp).
#   3. fp8 WARMUP-THEN-CHECK engagement gate: the fp8 op loads LAZILY on the FIRST DECODE FORWARD
#      (fp8_routed_moe.py:743), NOT at weight-load, so drive >=4 decode reqs + 5s flush THEN grep
#      'loaded FUSED fp8 op' (v1 checked right after /health -> read 0 = FALSE NULL; ab_FP8B2.txt).
#
# CONFIG-ONLY here is FALSE: this script TOUCHES THE 8 CARDS (serve + sweep). The off-card PREP
# agent that created the envs DID NOT and MUST NOT run it. RUN BY THE ORCHESTRATOR, ON THE BOX:
#       cd $HOME/AI && bash mmel/run_conc_sweep_v2.sh
#
# HARD GATES (memory rules — this script CHECKS them and ABORTS LOUD if violated):
#   * 8x ~768 MiB idle BEFORE each serve (affinity-deadlock rule) and AFTER each teardown.
#   * SERIAL: exactly one vllm-* serve on the 8 cards at a time (containers.sh `on` stops the rest;
#     STEP 0 is fully torn down + released before STEP 1 comes up).
#   * NO REBOOT, ever (memory rule). A non-clean release is reported LOUD for human inspection.
#   * fabric capture at the deep-concurrency knee (socket-0 link counters t0 vs t1; the flap has
#     DELAYED onset so a fresh snapshot lies — compare the deltas).
#   * a trap teardown safety-net releases the cards on ANY abort/interrupt (still NO reboot).
# Ref: mmel/CONCURRENCY_READY_v2.md  (§1 pre-warm, §2 warm/win, §3 fp8 gate, §4 sequence). Mirrors
# the guard/teardown structure of mmel/ab_arm.sh.
# ============================================================================================
set -uo pipefail

# ---- config (real API/KEY per v2 §4 + common.env; Tailscale bind, NOT localhost) ----
HERE=$HOME/AI
API="<SERVER_IP>:8000"
KEY="${VLLM_API_KEY}"     # common.env API_KEY
MODEL="glm52"
LEVELS="1,16,64,128,256"
WARM=120
WIN=30
export MAXTOK=880   # ctx1k fix: ~60-tok LONGPROMPT + 880 decode = 940 < max-model-len 1024 (the 2000 default 400'd every req). Load re-launches to hold C, so 880 is ample for the 150s measure.
# CORRECTED ENVS (post-mortem on the timed2 dud): timed2 added VLLM_SKIP_WARMUP=false + the full
# decode-bucket pre-warm grid -> engine-core init CRASHED compiling ~288 warmup graphs ("Engine core
# initialization failed ... Failed core proc(s): {}"). The agg=0-at-c>=64 dud was ALSO a HARNESS bug
# (conc_discriminator opened the measure window mid-prefill), NOT a bucket recompile -> the pre-warm
# was the WRONG fix. So: int4 control = glm52-conc-timed3 (the WORKING timed.env warmup config + the
# bs>1 routed _co fix wired in: BSGT1=1 + KBUCKET=4:16 + FUSED_OP=1 + SEQ_OFFSET_CLONE=1, so the
# batch finally fills the engines through the now-CORRECT bs>1 fused op). fp8 arm = the PROVEN-WORKING
# glm52-fp8routeb-timed (it never crashed; _co is int4-routed-only, so no fp8 change needed).
INT4_ENV="glm52-conc-ctx1k"          # WORKING timed.env warmup + the bs>1 routed _co fix (the unblock)
FP8_ENV="glm52-fp8routeb-ctx1k"       # proven-working fp8 route-b A/B partner (no bucket-grid crash)
INT4_CN="vllm-$INT4_ENV"
FP8_CN="vllm-$FP8_ENV"
RECIPE_CACHE_BASE="/mnt/data1/recipe_cache"   # common.env RECIPE_CACHE; per-key subdir

TS="$(date +%Y%m%d_%H%M%S)"
OUT="$HERE/mmel/run_conc_sweep_ctx1k_${TS}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
log(){ echo "$@" | tee -a "$LOG"; }

# ---- guards/helpers (mirror ab_arm.sh) ----
free8(){ [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = "8" ]; }

card_snapshot(){ # $1 = label  -> dump 8x card mem
  log "--- cards [$1] $(date) ---"
  hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | tee -a "$LOG" || log "  WARN: hl-smi unavailable"
}

fabric_snapshot(){ # $1 = label -> socket-0 link counters (delayed-onset: compare deltas across calls)
  { echo "=== fabric [$1] $(date) ==="
    # local_faults / pcs_link_toggles are monotonic & zero-on-healthy (gaudi2-nic-link-spec).
    hl-smi -n link 2>/dev/null | grep -iE "local_faults|toggle|port" || echo "  (no link counters from this shell)"
  } >> "$OUT/fabric.log" 2>&1
  log "  fabric snapshot [$1] -> $OUT/fabric.log"
}

# ---- teardown safety net: release the cards on ANY exit/abort (NO reboot) ----
RELEASED=0
teardown_all(){
  [ "$RELEASED" = "1" ] && return 0
  RELEASED=1
  log "--- TEARDOWN: stopping ALL vllm-* (safety net; NO reboot) ---"
  cd "$HERE" && timeout 120 ./containers.sh off 2>&1 | tee -a "$LOG" || true
  for i in $(seq 1 36); do sleep 5; free8 && break; done
  card_snapshot "after-teardown"
  if free8; then log "  CLEAN RELEASE: 8x768."; else log "  *** WARNING: cards NOT fully released — inspect by hand, do NOT reboot."; fi
}
on_exit(){ local rc=$?; log ""; log ">>> run_conc_sweep_v2 EXIT rc=$rc $(date)"; teardown_all; }
trap on_exit EXIT
trap 'log "*** INTERRUPTED (signal) — releasing cards"; exit 130' INT TERM

# ---- wait-health loop (Bearer auth; detect container death) — mirrors ab_arm.sh ----
wait_health(){ # $1 = container name, $2 = max tries (x5s)
  local cn="$1" tries="$2" i c
  log "--- wait health $cn (up to $((tries*5/60)) min) ---"
  for i in $(seq 1 "$tries"); do
    c=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $KEY" "http://$API/health" 2>/dev/null)
    [ "$c" = "200" ] && { log "  health=200 ~$((i*5))s"; return 0; }
    if ! docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$cn"; then
      log "  *** CONTAINER DIED: $cn"; docker logs --tail 60 "$cn" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | tee -a "$LOG"
      return 1
    fi
    sleep 5
  done
  log "  *** NOT healthy after $((tries*5))s"; docker logs --tail 60 "$cn" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | tee -a "$LOG"
  return 1
}

# ============================================================================================
log "=== run_conc_sweep_v2  $(date) ==="
log "    API=$API  model=$MODEL  levels=$LEVELS  warm=$WARM  win=$WIN"
log "    int4=$INT4_ENV  fp8=$FP8_ENV  out=$OUT"

# ---- sanity: env files + harness present (LOUD if not) ----
for f in "$HERE/models/$INT4_ENV.env" "$HERE/models/$FP8_ENV.env" "$HERE/mmel/conc_sweep.sh" "$HERE/containers.sh"; do
  [ -f "$f" ] || { log "*** ABORT: required file missing: $f"; exit 2; }
done

# ============================================================================================
# PRE-FLIGHT: cards idle (8x768) + clean-fabric baseline
# ============================================================================================
log ""
log "########## PRE-FLIGHT ##########"
card_snapshot "pre-flight"
if ! free8; then
  log "*** ABORT: cards NOT idle (need 8x ~768 MiB) before serve (affinity-deadlock rule). STOP, NO reboot."
  RELEASED=1   # nothing of ours is up; do not run teardown-off
  exit 3
fi
fabric_snapshot "preflight(idle)"
log "  PRE-FLIGHT OK: 8x768 idle."

# ============================================================================================
# STEP 0 — int4 CONTROL (glm52-conc-timed2): the real ~972 curve, pre-warmed buckets + long win.
# ============================================================================================
log ""
log "########## STEP 0 — int4 CONTROL ($INT4_ENV) ##########"
log "--- explicit recipe-cache wipe (clean baseline; $RECIPE_CACHE_BASE/$INT4_ENV) ---"
rm -rf "${RECIPE_CACHE_BASE:?}/${INT4_ENV:?}"/* 2>/dev/null || true
mkdir -p "$RECIPE_CACHE_BASE/$INT4_ENV"

log "--- start $INT4_CN (SERIAL: containers.sh on stops every other vllm-* first) ---"
log "    (envknob_guard auto-wipes the cache on the BSGT1/KBUCKET/FUSED_OP _co knobs; explicit wipe above too)"
cd "$HERE" && timeout 200 ./containers.sh on "$INT4_ENV" 2>&1 | tee -a "$LOG"
# SKIP_WARMUP=true (the working config) -> cold weight-load + lazy first-step compile, no bucket
# pre-warm grid (timed2's grid is what crashed engine-core init) -> allow up to ~12 min (144 x 5s)
if ! wait_health "$INT4_CN" 144; then
  log "*** ABORT STEP 0: int4 control not healthy. Tearing down (trap will release)."
  exit 4
fi
card_snapshot "step0-loaded"
fabric_snapshot "step0(pre-sweep)"

log "--- STEP 0 sweep: conc_sweep.sh int4  --warm $WARM --win $WIN ---"
bash "$HERE/mmel/conc_sweep.sh" --cname "$INT4_CN" --api "$API" --key "$KEY" \
     --model "$MODEL" --levels "$LEVELS" --tag int4ctx1k --warm "$WARM" --win "$WIN" 2>&1 | tee -a "$LOG"
fabric_snapshot "step0(post-sweep, knee-load applied)"
log "  EXPECT: agg RISING with c (~5.7 -> ~90 -> ~400 -> ~700 -> ~970). agg=0 & err=0 at c>=64 ==> buckets"
log "          did NOT pre-warm (grep the conc_sweep_int4_* docker logs for mid-stream recompile)."

# ---- STEP 0 teardown + release gate (must hit 8x768 before STEP 1 = SERIAL) ----
log "--- STEP 0 teardown + release gate ---"
cd "$HERE" && timeout 120 ./containers.sh off "$INT4_ENV" 2>&1 | tee -a "$LOG" || true
for i in $(seq 1 36); do sleep 5; free8 && break; done
card_snapshot "step0-after-teardown"
if ! free8; then
  log "*** ABORT: STEP 0 did not release the cards (need 8x768 before STEP 1). STOP, NO reboot."
  exit 5
fi
log "  STEP 0 RELEASE OK: 8x768. Proceeding SERIAL to STEP 1."

# ============================================================================================
# STEP 1 — fp8 ROUTE-B (glm52-fp8routeb-timed2): the headline. WARMUP-THEN-CHECK gate, then sweep.
# ============================================================================================
log ""
log "########## STEP 1 — fp8 ROUTE-B ($FP8_ENV) ##########"
# Cache ABSENT -> fresh compile, no stale risk (no explicit wipe needed; STALE guard covers it).
log "--- start $FP8_CN ---"
cd "$HERE" && timeout 200 ./containers.sh on "$FP8_ENV" 2>&1 | tee -a "$LOG"
# cold + bucket pre-warm + fp8 .so compile on first start -> allow up to ~14 min (168 x 5s)
if ! wait_health "$FP8_CN" 168; then
  log "*** ABORT STEP 1: fp8 serve not healthy. Tearing down (trap will release)."
  exit 6
fi
card_snapshot "step1-loaded"

# ---- fp8-ENGAGEMENT GATE v2 (§3 WARMUP-THEN-CHECK): drive traffic FIRST, THEN grep. HARD STOP on 0.
log "--- fp8 GATE (warmup-then-check): driving warmup decode traffic (forces the lazy op load) ---"
for i in 1 2 3 4; do
  curl -s "http://$API/v1/completions" \
    -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
    -d "{\"model\":\"$MODEL\",\"prompt\":\"Warm the fp8 decode path (req $i): write three sentences about storage engines.\",\"max_tokens\":48,\"temperature\":0,\"ignore_eos\":true}" \
    -o /dev/null -w "  warm req $i -> http %{http_code}, %{time_total}s\n" | tee -a "$LOG"
done
log "  sleeping 5s to let the lazy .so load + the INFO line flush to the container log ..."
sleep 5

FP8OP=$(docker logs "$FP8_CN" 2>&1 | grep -c "loaded FUSED fp8 op torch.ops.hpu_moe_ext_fp8.fused_expert_fp8")
FP8FAIL=$(docker logs "$FP8_CN" 2>&1 | grep -ciE "FAILED to load FUSED fp8 op|did NOT .*register|falling back to the (loop|stock)")
log "  fp8-op-loaded=$FP8OP  fp8-load-failures=$FP8FAIL  (expect op-loaded ~8 = one per TP worker; >=1 passes)"
docker logs "$FP8_CN" 2>&1 | grep -iE "loaded FUSED fp8 op|FAILED to load FUSED fp8|did NOT .*register|fused_expert_fp8" \
  | sed 's/\x1b\[[0-9;]*m//g' | head | tee -a "$LOG"
if [ "$FP8OP" -lt 1 ] || [ "$FP8FAIL" -gt 0 ]; then
  log "*** ABORT: fp8 did NOT engage even AFTER warmup traffic -> the sweep would be a FALSE NULL."
  log "    Check: is_lazy mode + the *_fp8_lazy.so present? (loader logs the exact mode/.so mismatch"
  log "    above). The op loads on first decode forward; if still 0, the path is genuinely not running"
  log "    (env flags not applied, or _fp8_fused_moe_routed returned None -> AWQ/non-silu/.so-missing)."
  log "    Tearing down (trap will release). Fix before re-sweeping."
  exit 7
fi
log "  OK: fp8 route-b ENGAGED (two-hop all-expert fused fp8 op, K=None at concurrency) -> sweep is REAL fp8."
fabric_snapshot "step1(pre-sweep)"

log "--- STEP 1 sweep: conc_sweep.sh fp8routeb  --warm $WARM --win $WIN ---"
bash "$HERE/mmel/conc_sweep.sh" --cname "$FP8_CN" --api "$API" --key "$KEY" \
     --model "$MODEL" --levels "$LEVELS" --tag fp8ctx1k --warm "$WARM" --win "$WIN" 2>&1 | tee -a "$LOG"
fabric_snapshot "step1(post-sweep, knee-load applied)"
log "  EXPECT: agg ABOVE the int4 control at matched c (M3-shaped ~1.4-1.9x at the knee); discriminator"
log "          flipping toward DEVICE-bound as fp8 removes the per-token dequant serialization."

# ---- STEP 1 teardown ----
log "--- STEP 1 teardown ---"
cd "$HERE" && timeout 120 ./containers.sh off "$FP8_ENV" 2>&1 | tee -a "$LOG" || true
for i in $(seq 1 36); do sleep 5; free8 && break; done
card_snapshot "step1-after-teardown"
if free8; then log "  STEP 1 RELEASE OK: 8x768."; else log "  *** WARNING: STEP 1 did not fully release — inspect, NO reboot."; fi

# ============================================================================================
# DONE — the trap (on_exit) runs the final teardown_all safety net + clean-release check.
# ============================================================================================
log ""
log "=== run_conc_sweep_v2 SWEEPS DONE $(date) ==="
log "    int4 control  -> mmel/conc_sweep_int4_*/SUMMARY.txt  (the ~972 curve)"
log "    fp8 route-b   -> mmel/conc_sweep_fp8routeb_*/SUMMARY.txt  (the headline curve)"
log "    fabric deltas -> $OUT/fabric.log  (compare t0/t1 per step; >0 on socket-0 => fabric-capped, flag HW)"
log "    run log       -> $LOG"
log ""
log "NEXT (triple-check the knee per v2 §4 STEP 2): re-up the WINNING env, re-run the §3 fp8 gate,"
log "  then conc_sweep.sh --levels <knee> --tag <...>_recheck --warm 90 --win 30 and confirm agg + verdict"
log "  reproduce before recording the config. The decisive proof is agg RISING with c (NOT the ~69ms"
log "  steptimer, which stays host-bound — that is the POINT: fixed step, batch amortizes it)."
# (EXIT trap performs the final all-stop teardown + 8x768 clean-release confirmation.)
