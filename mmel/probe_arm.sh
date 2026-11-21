#!/bin/bash
# DEQUANT-COUNT PROBE arm: serve glm52-b1probe (FUSED_OP=0, ROUTED_STEP_PROBE=3), warm with a
# short decode so layer-0's _routed_moe logs the [routed-step] active=[...] fingerprint, capture
# it + the step-timer + a greedy coherence check, STOP, verify 8x768. Churn-safe: verify BEFORE,
# ONE container, STOP+poll AFTER, NO reboot.
# Usage: probe_arm.sh <key> <label>
set -uo pipefail
KEY="${1:?key}"; LABEL="${2:?label}"
API="<SERVER_IP>:8000"; AKEY="${VLLM_API_KEY}"
SERVED="glm52"; CNAME="vllm-$KEY"; HERE=$HOME/AI; PY=$HOME/.venvs/m3calib/bin/python
OUT="$HOME/AI/mmel/probe_${LABEL}.txt"
: > "$OUT"; log(){ echo "$@" | tee -a "$OUT"; }
free8(){ [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = "8" ]; }

log "=== PROBE ARM [$LABEL] key=$KEY  $(date) ==="
log "--- (0) verify 8x768 BEFORE ---"
hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | tee -a "$OUT"
free8 || { log "ABORT: cards not free BEFORE. STOP (no reboot)."; exit 3; }

log "--- (1) start $CNAME ---"
cd "$HERE" && timeout 180 ./containers.sh on "$KEY" 2>&1 | tee -a "$OUT"

log "--- (2) wait health (up to 16 min) ---"
ok=0
for i in $(seq 1 192); do
  c=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $AKEY" http://$API/health 2>/dev/null)
  [ "$c" = "200" ] && { ok=1; log "  health=200 ~$((i*5))s"; break; }
  docker ps --format '{{.Names}}'|grep -q "^$CNAME$" || { log "  CONTAINER DIED"; docker logs --tail 50 "$CNAME" 2>&1|tee -a "$OUT"; ok=-1; break; }
  sleep 5
done
if [ "$ok" != "1" ]; then
  log "ABORT not healthy"; timeout 90 ./containers.sh off "$KEY" 2>&1|tee -a "$OUT"
  for i in $(seq 1 36); do sleep 5; free8 && break; done
  hl-smi --query-aip=index,memory.used --format=csv,noheader|tee -a "$OUT"; exit 4
fi

GEN(){ local p="$1" n="$2" t0 t1 body comp txt; t0=$(date +%s.%N)
  body=$(curl -s -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"prompt\":$(printf '%s' "$p" | $PY -c 'import sys,json;print(json.dumps(sys.stdin.read()))'),\"max_tokens\":$n,\"ignore_eos\":true,\"temperature\":0}")
  t1=$(date +%s.%N); comp=$(echo "$body"|$PY -c 'import sys,json;print(json.load(sys.stdin).get("usage",{}).get("completion_tokens","?"))' 2>/dev/null)
  txt=$(echo "$body"|$PY -c 'import sys,json;print(repr(json.load(sys.stdin).get("choices",[{}])[0].get("text","")[:90]))' 2>/dev/null)
  log "  [$LABEL] wall=$(echo "$t1-$t0"|bc)s comp_tok=$comp text0=$txt"; }

log "--- (3) WARM + drive a short decode so layer-0 logs the probe (>=8 tokens crosses the onset) ---"
GEN "Count slowly from one to thirty:" 40
log "--- (3b) COHERENCE gate (greedy temp=0): 43 / primes / France ---"
GEN "What is 21 plus 22? The answer is exactly" 10
GEN "List the first ten prime numbers:" 36
GEN "The capital of France is" 10
log "--- (3c) one longer window for a clean step-timer median (n>=250) ---"
GEN "Write a long detailed essay about databases, storage, and consensus, never stopping:" 360

log "--- (4) THE PROBE LINES (active = the experts gathered/dequanted per step; rows = T) ---"
docker logs "$CNAME" 2>&1 | grep -E '\[routed-step' | sed 's/\x1b\[[0-9;]*m//g' | tee -a "$OUT"
log "--- (4b) step-timer (stock _routed_moe path, FUSED_OP=0) ---"
docker logs "$CNAME" 2>&1 | grep -E '\[step-timer\]' | sed 's/\x1b\[[0-9;]*m//g' | grep -E 'n=(50|100|150|200|250|300)' | tail -16 | tee -a "$OUT"
log "--- (4c) which MoE path engaged ---"
docker logs "$CNAME" 2>&1 | grep -iE 'fused-expert op|HPU_MOE_FUSED_OP|routed|all-expert|VllmMixtureOfExpertsOpWNA16|ROUTED_K' | sed 's/\x1b\[[0-9;]*m//g' | head -12 | tee -a "$OUT"

log "--- (STOP) + verify clean release ---"
timeout 90 ./containers.sh off "$KEY" 2>&1 | tee -a "$OUT"
for i in $(seq 1 36); do sleep 5; free8 && break; done
hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | tee -a "$OUT"
free8 && log "  CLEAN: 8x768." || log "  WARNING: not all freed — inspect, NO reboot."
log "=== PROBE ARM [$LABEL] DONE $(date) ==="
