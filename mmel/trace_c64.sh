#!/usr/bin/env bash
# #2 GATE: capture a BATCHED c64 decode trace (every existing trace is bs=1) and break the device
# step into gather / matmul / dequant / attention -> confirm or REFUTE "gather = ~86% of the
# 69->237ms concurrency balloon" BEFORE building the route->gather->experts megakernel.
set -uo pipefail
cd $HOME/AI
source ./common.env
KEY=glm52-conc; CON="vllm-$KEY"; SERVED=glm52
OUT="$HOME/AI/mmel/TRACE_C64_$(date +%Y%m%d_%H%M%S).log"
PDIR=/mnt/data1/recipe_cache/glm_decode_prof_c64
CONC="${CONC:-64}"
log(){ echo "$@" | tee -a "$OUT"; }
H(){ curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $API_KEY" "http://$BIND_IP:$PORT/health" 2>/dev/null; }
hbmmax(){ hl-smi --query-aip=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1; }
wait_idle(){ local t=0 h; while :; do h=$(hbmmax); [ -z "$h" ]&&break; [ "$h" -le 2000 ] 2>/dev/null&&break; [ $t -ge 300 ]&&break; sleep 6; t=$((t+6)); done; }

rm -rf "$PDIR"; mkdir -p "$PDIR"
log "================= #2 GATE: c${CONC} batched decode trace  $(date) ================="
wait_idle
log "[serve] glm52-conc + injected decode profiler (HPU_PROFILE_DECODE, N=40) ..."
if ! MODEL_ENV_EXTRA="-e PT_PYTORCH_PROFILER_USE_KINETO=0 -e HPU_PROFILE_DECODE=1 -e HPU_PROFILE_DIR=/recipe_cache/glm_decode_prof_c64 -e HPU_PROFILE_N=40 -e HPU_STEP_TIMER=1 -e HPU_STEP_TIMER_N=100" \
     ./containers.sh on "$KEY" >>"$OUT" 2>&1; then log "FAIL: serve aborted"; exit 1; fi
true  # (profiler env extended below at serve line)
t=0; ok=0
while [ $t -lt 1500 ]; do [ "$(H)" = 200 ] && { ok=1; break; }
  docker ps --format '{{.Names}}' | grep -qx "$CON" || { log "FAIL-CLOSED: container EXITED"; docker logs --tail 30 "$CON" >>"$OUT" 2>&1; break; }
  sleep 10; t=$((t+10)); done
[ $ok = 1 ] || { log "FAIL: not healthy in ${t}s"; ./containers.sh off "$KEY" >/dev/null 2>&1; exit 1; }
log "[healthy ${t}s]"
docker logs "$CON" 2>&1 | grep -iE 'decode-prof.*wrapped' | tail -1 >>"$OUT" 2>&1 || log "(warn: decode-prof wrap banner not seen yet)"
log "[warm] compiling decode recipes ..."
curl -s -o /dev/null -H "Authorization: Bearer $API_KEY" -X POST "http://$BIND_IP:$PORT/v1/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$SERVED\",\"prompt\":\"Count slowly to twenty:\",\"max_tokens\":40,\"ignore_eos\":true,\"temperature\":0}" 2>/dev/null
log "[load] firing c${CONC} concurrent decode in the background ..."
python3 mmel/gate_load.py --base-url "http://$BIND_IP:$PORT/v1" --api-key "$API_KEY" --model "$SERVED" \
  --concurrency "$CONC" --num-prompts 6400 --max-tokens 4000 >>"$OUT" 2>&1 &
LOAD=$!
log "[fill] waiting 100s for the c${CONC} batch to fill PAST prefill (c64 TTFT ~60s) into steady decode ..."
sleep 100
log "[arm] touch START -> capture 40 BATCHED steps"
touch "$PDIR/START"
sleep 50
log "[step-timer @ c${CONC}]"; docker logs "$CON" 2>&1 | grep '\[step-timer\]' | tail -8 >>"$OUT" 2>&1 || true
log "[decode-prof log]"; docker logs "$CON" 2>&1 | grep -iE 'decode-prof' | tail -6 >>"$OUT" 2>&1 || true
log "[trace files]"; ls -la "$PDIR/" >>"$OUT" 2>&1 || true
if [ -f "$PDIR/glm_decode.json" ]; then
  log ""; log "============ c${CONC} GATHER-AWARE BUDGET (the #2 verdict) ============"
  $HOME/.venvs/m3calib/bin/python $HOME/AI/bench/gather_budget.py "$PDIR/glm_decode.json" 40 2>&1 | tee -a "$OUT"
else
  log "!!! NO glm_decode.json — profiler didn't export. Check the decode-prof log above (sentinel/steps)."
fi
kill $LOAD 2>/dev/null; wait $LOAD 2>/dev/null
log "[teardown]"; ./containers.sh off "$KEY" >/dev/null 2>&1; wait_idle
log "================= DONE -> $OUT ================="
