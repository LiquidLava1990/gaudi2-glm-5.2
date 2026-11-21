#!/usr/bin/env bash
# ============================================================================================
# DEQUANT GATE — the decisive fp8-fused batch-curve experiment, made UN-GHOSTABLE.
#
# THE QUESTION: does fp8-fused FLATTEN the on-device per-step ms at batch, while int4 balloons
#   (known int4 curve: ~69 ms @ c1 -> ~237 ms @ c128)?  If fp8 stays ~flat as c grows, the
#   batch dequant is killed -> concurrency AND tree-verify (both live at bs>=4) cash out.
#
# WHY IT CANNOT LIE (the 4 instruments, after a session of ghosts):
#   1. HPU_ENGINE_STRICT=1 + HPU_ENGAGE_MANIFEST=1  -> engage-or-CRASH (fp8 only)
#   2. 'loaded FUSED fp8 op' banner asserted x8 ranks in docker logs
#   3. hl-smi BOARD WATTS — the one instrument the recipe cache / silent-fallback cannot fake.
#      Under load dW(peak-idle) MUST be >0; flat step + low dW at high c = device starved.
#   4. the on-device [step-timer] step=..ms — the authoritative cadence, NOT client tok/s.
#
# CHURN-SAFE: one container at a time via the guarded containers.sh; graceful teardown; HBM
#   back to ~768 MiB before the next serve (never compound the affinity deadlock).
#
# Usage:  CONFIGS="glm52-fp8routeb-timed" CONCS="1 16 64 128" bash mmel/dequant_gate.sh
#   default CONFIGS = fp8-fused only (fast answer vs the KNOWN int4 curve). Add 'glm52-conc' to
#   CONFIGS for a fresh matched int4 control.
# ============================================================================================
set -uo pipefail
cd $HOME/AI
source ./common.env                       # BIND_IP PORT API_KEY
OUT="$HOME/AI/mmel/DEQUANT_GATE_$(date +%Y%m%d_%H%M%S).log"
CONCS="${CONCS:-1 16 64 128}"
CONFIGS="${CONFIGS:-glm52-fp8routeb-timed}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-1800}"   # 753B int4 load + compile can take minutes

log(){ echo "$@" | tee -a "$OUT"; }
wsum(){ hl-smi --query-aip=power.draw --format=csv,noheader 2>/dev/null | grep -oE '[0-9]+' | awk '{s+=$1}END{print s+0}'; }
hbmmax(){ hl-smi --query-aip=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1; }
med(){ sort -n | awk '{a[NR]=$1}END{print (NR?a[int((NR+1)/2)]:"NA")}'; }
wait_idle(){ local t=0 h; while :; do h=$(hbmmax); [ -z "$h" ] && break; [ "$h" -le 2000 ] 2>/dev/null && break; [ $t -ge 360 ] && { log "  (warn: HBM still ${h}MiB after ${t}s)"; break; }; sleep 6; t=$((t+6)); done; }

log "================= DEQUANT GATE  $(date) ================="
log "configs=[$CONFIGS]  concs=[$CONCS]"
IDLE_W=$(wsum); log "IDLE board power = ${IDLE_W} W (8 cards)"

for KEY in $CONFIGS; do
  CON="vllm-$KEY"
  SNAME=$(set +u; source "$HOME/AI/models/$KEY.env" 2>/dev/null; echo "${SERVED_NAME:-glm52}")
  log ""; log "################ CONFIG: $KEY  (served=$SNAME) ################"
  wait_idle
  EXTRA=""; case "$KEY" in *fp8*) EXTRA="-e HPU_ENGINE_STRICT=1 -e HPU_ENGAGE_MANIFEST=1";; esac
  log "[$KEY] serve up (strict='${EXTRA:-none}') ..."
  if ! MODEL_ENV_EXTRA="$EXTRA" ./containers.sh on "$KEY" >>"$OUT" 2>&1; then
    log "[$KEY] FAIL: containers.sh on aborted (deadlock guard?) — skip"; continue
  fi
  t=0; ok=0
  while [ $t -lt $HEALTH_TIMEOUT ]; do
    code=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $API_KEY" "http://$BIND_IP:$PORT/health" 2>/dev/null || echo 000)
    [ "$code" = 200 ] && { ok=1; break; }
    docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$CON" || { log "[$KEY] FAIL-CLOSED: container EXITED before healthy (strict engage-or-crash / OOM). NOT engaged."; docker logs --tail 40 "$CON" >>"$OUT" 2>&1; break; }
    sleep 10; t=$((t+10))
  done
  if [ $ok != 1 ]; then log "[$KEY] not healthy in ${HEALTH_TIMEOUT}s -> teardown, skip"; ./containers.sh off "$KEY" >/dev/null 2>&1; continue; fi
  log "[$KEY] HEALTHY after ${t}s."
  case "$KEY" in *fp8*)
    n=$(docker logs "$CON" 2>&1 | grep -c 'loaded FUSED fp8 op' || true)
    if [ "$n" -ge 8 ]; then log "[$KEY] ENGAGED: 'loaded FUSED fp8 op' x$n"; else log "[$KEY] *** WARN: banner x$n (<8) — engagement NOT proven ***"; fi ;;
  esac
  log "[$KEY] --- RAMP (step_ms = on-device authoritative cadence) ---"
  log "[$KEY]   c | step_ms | exec_ms | fwd/s | agg_tok/s | tpot_ms | peakW | dW | ok/fail"
  for cc in $CONCS; do
    np=$(( cc*2 )); [ $np -lt 12 ] && np=12
    jf=$(mktemp); psf=$(mktemp)
    ( for i in $(seq 1 240); do wsum; sleep 1; done ) >"$psf" 2>/dev/null & PS=$!
    python3 mmel/gate_load.py --base-url "http://$BIND_IP:$PORT/v1" --api-key "$API_KEY" \
        --model "$SNAME" --concurrency "$cc" --num-prompts "$np" --max-tokens 128 --json "$jf" >>"$OUT" 2>&1
    kill $PS 2>/dev/null; wait $PS 2>/dev/null
    peakW=$(sort -rn "$psf" | head -1); rm -f "$psf"
    agg=$(python3 -c "import json;print(json.load(open('$jf')).get('throughput_tok_s','NA'))" 2>/dev/null || echo NA)
    tpot=$(python3 -c "import json;print(json.load(open('$jf')).get('mean_tpot_ms','NA'))" 2>/dev/null || echo NA)
    okf=$(python3 -c "import json;d=json.load(open('$jf'));print('%s/%s'%(d.get('ok','?'),d.get('fail','?')))" 2>/dev/null || echo '?/?'); rm -f "$jf"
    sm=$(docker logs "$CON" 2>&1 | grep '\[step-timer\]' | grep -oE 'step=[0-9.]+ms'      | grep -oE '[0-9.]+' | tail -16 | med)
    em=$(docker logs "$CON" 2>&1 | grep '\[step-timer\]' | grep -oE 'exec_med=[0-9.]+ms'  | grep -oE '[0-9.]+' | tail -16 | med)
    fs=$(docker logs "$CON" 2>&1 | grep '\[step-timer\]' | grep -oE 'fwd/s=[0-9.]+'        | grep -oE '[0-9.]+' | tail -16 | sort -rn | awk '{a[NR]=$1}END{print (NR?a[int((NR+1)/2)]:"NA")}')
    dW=$(( ${peakW:-0} - IDLE_W ))
    log "[$KEY]   $cc | ${sm} | ${em} | ${fs} | ${agg} | ${tpot} | ${peakW}W | +${dW}W | ${okf}"
  done
  log "[$KEY] teardown ..."; ./containers.sh off "$KEY" >/dev/null 2>&1; wait_idle
done
log ""
log "================= GATE COMPLETE -> $OUT ================="
log "VERDICT RULE: fp8-fused WINS iff step_ms stays ~flat across c (vs int4 KNOWN 69ms@c1 -> 237ms@c128)."
log "  dW MUST be >0 under load (engagement physical-proof); flat step + low dW at high c = device starved."
