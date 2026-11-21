#!/bin/bash
# ONE ARM of the single-stream MoE-dequant A/B (routed-8 vs all-32). Churn-safe:
#   verify 8x768 BEFORE, start ONE container, warm, capture HPU_STEP_TIMER over a long decode
#   (>= ~600 forward steps so n>=500 medians are rock-solid), STOP, poll 8x768 AFTER (no reboot).
# Usage: ab_arm.sh <key> <label>     e.g. ab_arm.sh glm52-b1timed ROUTED8
# Triple-check: 3 separate long-decode windows; report all step-timer lines + the steady tail.
set -uo pipefail
KEY="${1:?need container key}"; LABEL="${2:?need label}"
API="<SERVER_IP>:8000"; AKEY="${VLLM_API_KEY}"
SERVED="glm52"; CNAME="vllm-$KEY"; HERE=$HOME/AI
OUT="$HOME/AI/mmel/ab_${LABEL}.txt"
: > "$OUT"; log(){ echo "$@" | tee -a "$OUT"; }
free8(){ [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = "8" ]; }

log "=== A/B ARM [$LABEL] key=$KEY  $(date) ==="
log "--- (0) verify 8x768 BEFORE ---"
hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | tee -a "$OUT"
free8 || { log "ABORT: cards not free BEFORE. STOP (no reboot)."; exit 3; }

log "--- (1) start $CNAME ---"
cd "$HERE" && timeout 180 ./containers.sh on "$KEY" 2>&1 | tee -a "$OUT"

log "--- (2) wait health (up to 16 min for load) ---"
ok=0
for i in $(seq 1 192); do
  c=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $AKEY" http://$API/health 2>/dev/null)
  [ "$c" = "200" ] && { ok=1; log "  health=200 ~$((i*5))s"; break; }
  docker ps --format '{{.Names}}'|grep -q "^$CNAME$" || { log "  CONTAINER DIED"; docker logs --tail 40 "$CNAME" 2>&1|tee -a "$OUT"; ok=-1; break; }
  sleep 5
done
if [ "$ok" != "1" ]; then
  log "ABORT not healthy"; timeout 90 ./containers.sh off "$KEY" 2>&1|tee -a "$OUT"
  for i in $(seq 1 30); do sleep 5; free8 && break; done
  hl-smi --query-aip=index,memory.used --format=csv,noheader|tee -a "$OUT"; exit 4
fi

GEN(){ local p="$1" n="$2" t0 t1 body comp; t0=$(date +%s.%N)
  body=$(curl -s -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"prompt\":\"$p\",\"max_tokens\":$n,\"ignore_eos\":true,\"temperature\":0}")
  t1=$(date +%s.%N); comp=$(echo "$body"|$HOME/.venvs/m3calib/bin/python -c 'import sys,json;print(json.load(sys.stdin).get("usage",{}).get("completion_tokens","?"))' 2>/dev/null)
  local txt; txt=$(echo "$body"|$HOME/.venvs/m3calib/bin/python -c 'import sys,json;print(repr(json.load(sys.stdin).get("choices",[{}])[0].get("text","")[:80]))' 2>/dev/null)
  log "  [$LABEL] wall=$(echo "$t1-$t0"|bc)s comp_tok=$comp client_tok/s=$(echo "scale=2;$comp/($t1-$t0)"|bc 2>/dev/null) text0=$txt"; }

log "--- (3) WARM (force bucket compile at bs=1) ---"
GEN "Count slowly from one:" 64
GEN "Write a sentence about databases:" 64

log "--- (4) THREE long decode windows (>=600 steps each -> n>=500 step-timer medians) ---"
GEN "Write an extremely long, exhaustive, never-ending technical essay about distributed consensus, storage engines, and compiler optimization, in great detail, never stopping:" 700
GEN "Explain in extreme detail, step by step, how a log-structured merge tree, a B-tree, and an LSM compaction strategy each work, at maximum length:" 700
GEN "Describe in exhaustive detail the full lifecycle of a database transaction under MVCC, isolation levels, WAL, and recovery, never stopping:" 700

log "--- (5) ALL step-timer lines (the authoritative device-side cadence) ---"
docker logs "$CNAME" 2>&1 | grep -E '\[step-timer\]' | sed 's/\x1b\[[0-9;]*m//g' | tee -a "$OUT"
log "--- (5b) steady-state TAIL (last 6 windows) ---"
docker logs "$CNAME" 2>&1 | grep -E '\[step-timer\]' | sed 's/\x1b\[[0-9;]*m//g' | tail -6 | tee -a "$OUT"

log "--- (6) which MoE path engaged? (routed/fused vs stock all-expert log evidence) ---"
docker logs "$CNAME" 2>&1 | grep -iE 'fused-expert op|HPU_MOE_FUSED_OP|routed|all-expert|VllmMixtureOfExpertsOpWNA16|fused-verify|routed-verify|ROUTED_K|num_experts_per_tok|experts_per_tok|hf_overrides|Overriding|top_k|mmel.l6|chained-exec|\[ENGAGE\]|\[SKIP\]|installed [0-9]+ layers|MMELShapeError|MMELChainError|loaded FUSED fp8 op' | sed 's/\x1b\[[0-9;]*m//g' | head -32 | tee -a "$OUT"

log "--- (STOP) + verify clean release ---"
timeout 90 ./containers.sh off "$KEY" 2>&1 | tee -a "$OUT"
for i in $(seq 1 36); do sleep 5; free8 && break; done
hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | tee -a "$OUT"
free8 && log "  CLEAN: 8x768." || log "  WARNING: not all freed — inspect, NO reboot."
log "=== ARM [$LABEL] DONE $(date) ==="
