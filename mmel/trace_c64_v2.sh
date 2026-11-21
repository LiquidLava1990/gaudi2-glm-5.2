#!/usr/bin/env bash
# #2 GATE v2 — c64 device-time BREAKDOWN via the fixed profiler (kineto in-memory -> ops.json,
# sidesteps the broken chrome export). Decides the concurrency pole: fused int4 expert kernel
# (matmul+FUSED dequant = #3's target) vs per-token GATHER (the megakernel premise). Right timing:
# arm PAST the c64 prefill (~60s TTFT) so the 40 captured forwards are steady batched DECODE.
set -uo pipefail
cd $HOME/AI
source ./common.env
KEY=glm52-conc; CON="vllm-$KEY"; SERVED=glm52
OUT="$HOME/AI/mmel/TRACE_C64v2_$(date +%Y%m%d_%H%M%S).log"
PDIR=/mnt/data1/recipe_cache/glm_decode_prof
log(){ echo "$@" | tee -a "$OUT"; }
H(){ curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $API_KEY" "http://$BIND_IP:$PORT/health" 2>/dev/null; }
hbmmax(){ hl-smi --query-aip=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1; }
wait_idle(){ local t=0 h; while :; do h=$(hbmmax); [ -z "$h" ]&&break; [ "$h" -le 2000 ] 2>/dev/null&&break; [ $t -ge 300 ]&&break; sleep 6; t=$((t+6)); done; }

rm -rf "$PDIR"; mkdir -p "$PDIR"
log "================= #2 c64 DEVICE BREAKDOWN -> ops.json  $(date) ================="
wait_idle
log "[serve] glm52-conc + fixed decode profiler (kineto->ops.json) ..."
if ! MODEL_ENV_EXTRA="-e HPU_PROFILE_DECODE=1 -e HPU_STEP_TIMER=1 -e HPU_PROFILE_DIR=/recipe_cache/glm_decode_prof -e HPU_PROFILE_N=40 -e HPU_PROFILE_MAX_S=25" \
     ./containers.sh on "$KEY" >>"$OUT" 2>&1; then log "FAIL: serve aborted"; exit 1; fi
t=0; ok=0
while [ $t -lt 1500 ]; do [ "$(H)" = 200 ] && { ok=1; break; }
  docker ps --format '{{.Names}}' | grep -qx "$CON" || { log "FAIL-CLOSED: container EXITED"; docker logs --tail 30 "$CON" >>"$OUT" 2>&1; break; }
  sleep 10; t=$((t+10)); done
[ $ok = 1 ] || { log "FAIL: not healthy in ${t}s"; ./containers.sh off "$KEY" >/dev/null 2>&1; exit 1; }
log "[healthy ${t}s]"
log "[warm]"; curl -s -o /dev/null -H "Authorization: Bearer $API_KEY" -X POST "http://$BIND_IP:$PORT/v1/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$SERVED\",\"prompt\":\"Count slowly to twenty:\",\"max_tokens\":40,\"ignore_eos\":true,\"temperature\":0}" 2>/dev/null
log "[load] c64 concurrent decode in background ..."
python3 mmel/gate_load.py --base-url "http://$BIND_IP:$PORT/v1" --api-key "$API_KEY" --model "$SERVED" \
  --concurrency 64 --num-prompts 384 --max-tokens 400 >>"$OUT" 2>&1 &
LOAD=$!
log "[fill] 100s past prefill -> steady c64 decode ..."; sleep 100
log "[arm] START -> 40 decode forwards (or 25s cap)"; touch "$PDIR/START"; sleep 35
[ -f "$PDIR/ops.json" ] || { log "[force] auto-trigger flaky -> STOP sentinel"; touch "$PDIR/STOP"; sleep 12; }
log "[step-timer @ c64]"; docker logs "$CON" 2>&1 | grep '\[step-timer\]' | tail -3 >>"$OUT" 2>&1 || true
log "[decode-prof / key_averages]"; docker logs "$CON" 2>&1 | grep -iE 'decode-prof|OPS.JSON|key.aver' | tail -12 >>"$OUT" 2>&1 || true
log "[trace files]"; ls -la "$PDIR/" >>"$OUT" 2>&1 || true
if [ -f "$PDIR/ops.json" ]; then
  log ""; log "============ c64 DEVICE-TIME BUCKETS — the #2 verdict (fused-int4-kernel vs gather) ============"
  $HOME/.venvs/m3calib/bin/python $HOME/AI/bench/gather_budget_ops.py "$PDIR/ops.json" 2>&1 | tee -a "$OUT"
else
  log "!!! NO ops.json — full decode-prof log:"; docker logs "$CON" 2>&1 | grep -iE 'decode-prof' | tail -20 >>"$OUT" 2>&1
fi
kill $LOAD 2>/dev/null; wait $LOAD 2>/dev/null
log "[teardown]"; ./containers.sh off "$KEY" >/dev/null 2>&1; wait_idle
log "================= DONE -> $OUT ================="
