#!/usr/bin/env bash
# BATCHED-K single-stream A/B: collapse the routed-K per-expert dequant+gemm chains into ONE
# batched 16-node chain (HPU_MOE_FUSED_BATCHED=1, stock guids -> loads, no synStatus-26).
# Attacks the per-expert per-node launch overhead the read-vs-unpack microbench exposed.
# Gated: strict engagement banner + coherence + on-device step-timer + board watts.
# Baseline = per-expert routed-8 = 68.8 ms / 14.5 tok/s.
set -uo pipefail
cd $HOME/AI
source ./common.env
OUT="$HOME/AI/mmel/BATCHED_SS_AB_$(date +%Y%m%d_%H%M%S).log"
KEY=glm52; CON="vllm-$KEY"
log(){ echo "$@" | tee -a "$OUT"; }
wsum(){ hl-smi --query-aip=power.draw --format=csv,noheader 2>/dev/null | grep -oE '[0-9]+' | awk '{s+=$1}END{print s+0}'; }
hbmmax(){ hl-smi --query-aip=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1; }
med(){ sort -n | awk '{a[NR]=$1}END{print (NR?a[int((NR+1)/2)]:"NA")}'; }
wait_idle(){ local t=0 h; while :; do h=$(hbmmax); [ -z "$h" ]&&break; [ "$h" -le 2000 ] 2>/dev/null&&break; [ $t -ge 300 ]&&break; sleep 6; t=$((t+6)); done; }

log "================= BATCHED-K SS A/B  $(date) ================="
IDLE=$(wsum); log "idle board power=${IDLE}W"
wait_idle
log "[serve] glm52 + HPU_MOE_FUSED_BATCHED=1 (routed-K per-expert -> 1 batched chain)"
if ! MODEL_ENV_EXTRA="-e HPU_MOE_FUSED_BATCHED=1 -e HPU_STEP_TIMER=1 -e HPU_STEP_TIMER_N=100" ./containers.sh on "$KEY" >>"$OUT" 2>&1; then
  log "FAIL: serve aborted"; exit 1; fi
t=0; ok=0
while [ $t -lt 1500 ]; do
  c=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $API_KEY" "http://$BIND_IP:$PORT/health" 2>/dev/null || echo 000)
  [ "$c" = 200 ] && { ok=1; break; }
  docker ps --format '{{.Names}}' | grep -qx "$CON" || { log "FAIL-CLOSED: container EXITED"; docker logs --tail 40 "$CON" >>"$OUT" 2>&1; break; }
  sleep 10; t=$((t+10))
done
[ $ok = 1 ] || { log "FAIL: not healthy in ${t}s"; ./containers.sh off "$KEY" >/dev/null 2>&1; exit 1; }
log "[healthy after ${t}s]"
nb=$(docker logs "$CON" 2>&1 | grep -ciE 'BATCHED-K|fused_moe_batched|loaded.*batched' || true)
log "[engagement] batched-op banner count=$nb (want >=8 ranks; 0 = fell back to per-expert)"
docker logs "$CON" 2>&1 | grep -iE 'batched|BATCHED' | tail -4 >>"$OUT" 2>&1 || true
log "[coherence]"
COH=$(curl -s "http://$BIND_IP:$PORT/v1/completions" -H 'Content-Type: application/json' -H "Authorization: Bearer $API_KEY" \
  -d '{"model":"glm52","prompt":"List the first eight prime numbers:","max_tokens":40,"temperature":0}' 2>/dev/null \
  | python3 -c "import sys,json;print(json.load(sys.stdin)['choices'][0]['text'][:140])" 2>/dev/null || echo "(coherence parse failed)")
log "  -> $COH"
# measure single-stream (concurrency 1) + power + on-device step-timer
psf=$(mktemp); ( for i in $(seq 1 200); do wsum; sleep 1; done ) >"$psf" 2>/dev/null & PS=$!
python3 mmel/gate_load.py --base-url "http://$BIND_IP:$PORT/v1" --api-key "$API_KEY" --model glm52 \
  --concurrency 1 --num-prompts 4 --max-tokens 160 >>"$OUT" 2>&1 || log "(load driver nonzero)"
kill $PS 2>/dev/null; wait $PS 2>/dev/null
peak=$(sort -rn "$psf" | head -1); rm -f "$psf"
sm=$(docker logs "$CON" 2>&1 | grep '\[step-timer\]' | grep -oE 'step=[0-9.]+ms' | grep -oE '[0-9.]+' | tail -16 | med)
fs=$(docker logs "$CON" 2>&1 | grep '\[step-timer\]' | grep -oE 'fwd/s=[0-9.]+' | grep -oE '[0-9.]+' | tail -16 | sort -rn | awk '{a[NR]=$1}END{print (NR?a[int((NR+1)/2)]:"NA")}')
agg=$(grep -oE '"throughput_tok_s":[ ]*[0-9.]+' "$OUT" | tail -1 | grep -oE '[0-9.]+$' || echo NA)
log ""
log "================= RESULT — BATCHED-K single-stream ================="
log "  on-device step = ${sm} ms   fwd/s=${fs}   client agg tok/s=${agg}"
log "  BASELINE (per-expert routed-8) = 68.8 ms / 14.5 tok/s"
log "  power: idle=${IDLE}W peak=${peak}W  dW=+$(( ${peak:-0} - IDLE ))W   engaged_banner=${nb}"
log "  VERDICT: WIN iff step < 68.8 ms AND coherent AND banner>=8 (else fell back / no help)."
log "[teardown]"; ./containers.sh off "$KEY" >/dev/null 2>&1; wait_idle
log "================= DONE -> $OUT ================="
