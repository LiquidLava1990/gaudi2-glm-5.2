#!/bin/bash
# BYTE-EXACT verify arm: serve <key> (a *_VERIFY env), drive a SHORT greedy decode, harvest the
# [routed-verify]/[fused-verify] relNorm/maxdiff lines (the gate). Churn-safe: 8x768 before/after.
# Usage: ab_verify.sh <key> <label> <grep-tag>   e.g. ab_verify.sh glm52-b1verify ROUTEDvsALL32 routed-verify
set -uo pipefail
KEY="${1:?key}"; LABEL="${2:?label}"; TAG="${3:?grep tag}"
API="<SERVER_IP>:8000"; AKEY="${VLLM_API_KEY}"
SERVED="glm52"; CNAME="vllm-$KEY"; HERE=$HOME/AI
OUT="$HOME/AI/mmel/verify_${LABEL}.txt"
: > "$OUT"; log(){ echo "$@" | tee -a "$OUT"; }
free8(){ [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = "8" ]; }

log "=== VERIFY [$LABEL] key=$KEY tag=$TAG  $(date) ==="
log "--- (0) 8x768 BEFORE ---"; hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null|tee -a "$OUT"
free8 || { log "ABORT not free. STOP."; exit 3; }
log "--- (1) start ---"; cd "$HERE" && timeout 180 ./containers.sh on "$KEY" 2>&1|tee -a "$OUT"
log "--- (2) health ---"; ok=0
for i in $(seq 1 192); do
  c=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $AKEY" http://$API/health 2>/dev/null)
  [ "$c" = "200" ] && { ok=1; log "  health=200 ~$((i*5))s"; break; }
  docker ps --format '{{.Names}}'|grep -q "^$CNAME$" || { log "  DIED"; docker logs --tail 40 "$CNAME" 2>&1|tee -a "$OUT"; ok=-1; break; }
  sleep 5
done
[ "$ok" = "1" ] || { log "ABORT not healthy"; timeout 90 ./containers.sh off "$KEY" 2>&1|tee -a "$OUT"; for i in $(seq 1 30); do sleep 5; free8 && break; done; hl-smi --query-aip=index,memory.used --format=csv,noheader|tee -a "$OUT"; exit 4; }

GEN(){ local p="$1" n="$2" body txt; body=$(curl -s -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' -d "{\"model\":\"$SERVED\",\"prompt\":\"$p\",\"max_tokens\":$n,\"temperature\":0}")
  txt=$(echo "$body"|$HOME/.venvs/m3calib/bin/python -c 'import sys,json;print(repr(json.load(sys.stdin).get("choices",[{}])[0].get("text","")[:120]))' 2>/dev/null); log "  GEN($p) -> $txt"; }

log "--- (3) greedy canaries (drive the verify on real routed batches) ---"
GEN "The capital of France is" 24
GEN "List three primary colors:" 24
GEN "What is 17 plus 26? Answer:" 16
GEN "Write one sentence about the ocean:" 40

log "--- (4) VERIFY lines [$TAG] (the byte-exact gate) ---"
docker logs "$CNAME" 2>&1 | grep -iE "$TAG" | sed 's/\x1b\[[0-9;]*m//g' | tee -a "$OUT"
log "--- (4b) counts ---"
mm=$(docker logs "$CNAME" 2>&1 | grep -icE "$TAG.*MISMATCH"); ok=$(docker logs "$CNAME" 2>&1 | grep -icE "$TAG.*(relNorm|maxdiff)")
log "  [$LABEL] MISMATCH_lines=$mm  PASS_lines=$ok"
[ "$mm" = "0" ] && [ "$ok" -gt 0 ] && log "  *** BYTE-EXACT GATE PASS ($ok verify lines, 0 mismatch) ***" || log "  *** GATE: inspect (mm=$mm ok=$ok) ***"
log "--- (4c) max relNorm/maxdiff seen ---"
docker logs "$CNAME" 2>&1 | grep -ioE "(relNorm|maxdiff)=[0-9.eE+-]+" | sort -t= -k2 -g | tail -3 | tee -a "$OUT"

log "--- (STOP) ---"; timeout 90 ./containers.sh off "$KEY" 2>&1|tee -a "$OUT"
for i in $(seq 1 36); do sleep 5; free8 && break; done
hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null|tee -a "$OUT"
free8 && log "  CLEAN 8x768." || log "  WARN not freed — inspect, NO reboot."
log "=== VERIFY [$LABEL] DONE $(date) ==="
