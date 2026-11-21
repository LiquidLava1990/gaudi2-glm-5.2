#!/bin/bash
# ARM B of the single-stream DEQUANT-PRECISION A/B (Lever B: int4->fp8 dequant).
# ONE container session does BOTH the coherence gate AND the step-timer windows (churn-safe:
# verify 8x768 BEFORE, ONE container, warm, coherence probes (43/primes/France), then 3 long
# decode windows for n>=500 step-timer medians, grep step-timer + the fp8-ENGAGEMENT proof,
# STOP, poll 8x768 AFTER, NO reboot). Mirrors ab_arm.sh; adds the coherence probes + the
# false-null guard (proves the fp8 op actually engaged, not silently fell back to int4).
# Usage: ab_fp8B.sh <key> <label>     e.g. ab_fp8B.sh glm52-b1fp8timed FP8B
set -uo pipefail
KEY="${1:?need container key}"; LABEL="${2:?need label}"
API="<SERVER_IP>:8000"; AKEY="${VLLM_API_KEY}"
SERVED="glm52"; CNAME="vllm-$KEY"; HERE=$HOME/AI
PY=$HOME/.venvs/m3calib/bin/python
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
  docker ps --format '{{.Names}}'|grep -q "^$CNAME$" || { log "  CONTAINER DIED"; docker logs --tail 60 "$CNAME" 2>&1|tee -a "$OUT"; ok=-1; break; }
  sleep 5
done
if [ "$ok" != "1" ]; then
  log "ABORT not healthy"; timeout 90 ./containers.sh off "$KEY" 2>&1|tee -a "$OUT"
  for i in $(seq 1 36); do sleep 5; free8 && break; done
  hl-smi --query-aip=index,memory.used --format=csv,noheader|tee -a "$OUT"; exit 4
fi

# ---- (2b) FP8-ENGAGEMENT PROOF (false-null guard) -------------------------------------------
# If the fp8 .so failed to register, the path silently falls back to int4 and the A/B is a FALSE
# NULL. The load-time logs MUST show both: the DIRECT scale alloc + the fp8 op load.
log "--- (2b) FP8 ENGAGEMENT PROOF (must be present or the A/B is a false null) ---"
FP8SC=$(docker logs "$CNAME" 2>&1 | grep -c "_alloc_fused_fp8_scale precomputed per-expert DIRECT int4->fp8")
FP8OP=$(docker logs "$CNAME" 2>&1 | grep -c "loaded FUSED fp8 op torch.ops.hpu_moe_ext_fp8.fused_expert_fp8")
FP8FB=$(docker logs "$CNAME" 2>&1 | grep -ciE "did NOT.*register|falling back|the .so is absent")
docker logs "$CNAME" 2>&1 | grep -iE "_alloc_fused_fp8_scale|loaded FUSED fp8 op|HPU_MOE_FP8_EXPERTS on|did NOT.*register|falling back|fp8 .so is absent" | sed 's/\x1b\[[0-9;]*m//g' | head -20 | tee -a "$OUT"
log "  ENGAGE: alloc-direct-scale=$FP8SC  fp8-op-loaded=$FP8OP  fallback-warnings=$FP8FB"
if [ "$FP8OP" = "0" ] || [ "$FP8SC" = "0" ]; then
  log "  *** WARNING: fp8 path did NOT fully engage (alloc=$FP8SC op=$FP8OP) -> step-ms below may be the int4 path (FALSE NULL). Reporting anyway, flagged."
else
  log "  OK: fp8 DIRECT op engaged on this serve."
fi

GEN(){ local p="$1" n="$2" t0 t1 body comp txt; t0=$(date +%s.%N)
  body=$(curl -s -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"prompt\":$(printf '%s' "$p" | $PY -c 'import sys,json;print(json.dumps(sys.stdin.read()))'),\"max_tokens\":$n,\"ignore_eos\":true,\"temperature\":0}")
  t1=$(date +%s.%N); comp=$(echo "$body"|$PY -c 'import sys,json;print(json.load(sys.stdin).get("usage",{}).get("completion_tokens","?"))' 2>/dev/null)
  txt=$(echo "$body"|$PY -c 'import sys,json;print(repr(json.load(sys.stdin).get("choices",[{}])[0].get("text","")[:120]))' 2>/dev/null)
  log "  [$LABEL] wall=$(echo "$t1-$t0"|bc)s comp_tok=$comp client_tok/s=$(echo "scale=2;$comp/($t1-$t0)"|bc 2>/dev/null) text0=$txt"; }

log "--- (3) WARM (force bs=1 bucket compile) ---"
GEN "Count slowly from one:" 64
GEN "Write a sentence about databases:" 64

# ---- (3b) COHERENCE GATE (NOT byte-exact; fp8 has a ~6e-2 relNorm floor) --------------------
log "--- (3b) COHERENCE GATE (43 / primes / France + extras; greedy temp=0) ---"
GEN "What is 21 plus 22? The answer is exactly" 12
GEN "List the first ten prime numbers:" 40
GEN "The capital of France is" 12
GEN "Count from one to twenty:" 48
GEN "The three primary colors are" 20

log "--- (4) THREE long decode windows (>=600 steps each -> n>=500 step-timer medians) ---"
GEN "Write an extremely long, exhaustive, never-ending technical essay about distributed consensus, storage engines, and compiler optimization, in great detail, never stopping:" 700
GEN "Explain in extreme detail, step by step, how a log-structured merge tree, a B-tree, and an LSM compaction strategy each work, at maximum length:" 700
GEN "Describe in exhaustive detail the full lifecycle of a database transaction under MVCC, isolation levels, WAL, and recovery, never stopping:" 700

log "--- (5) ALL step-timer lines (authoritative device-side cadence) ---"
docker logs "$CNAME" 2>&1 | grep -E '\[step-timer\]' | sed 's/\x1b\[[0-9;]*m//g' | tee -a "$OUT"
log "--- (5b) steady-state TAIL (last 8 lines) ---"
docker logs "$CNAME" 2>&1 | grep -E '\[step-timer\]' | sed 's/\x1b\[[0-9;]*m//g' | tail -8 | tee -a "$OUT"

log "--- (6) which MoE path engaged (fp8 vs int4 evidence) ---"
docker logs "$CNAME" 2>&1 | grep -iE 'fused fp8 op|fused_expert_fp8|HPU_MOE_FP8|DIRECT int4->fp8|fused-expert op|routed|all-expert' | sed 's/\x1b\[[0-9;]*m//g' | head -25 | tee -a "$OUT"
log "--- (6b) any CPU fallbacks / errors? ---"
docker logs "$CNAME" 2>&1 | grep -iE 'cpu fallback|fallback to|relNorm|FAIL|Traceback|Error' | sed 's/\x1b\[[0-9;]*m//g' | head -20 | tee -a "$OUT"

log "--- (STOP) + verify clean release ---"
timeout 90 ./containers.sh off "$KEY" 2>&1 | tee -a "$OUT"
for i in $(seq 1 36); do sleep 5; free8 && break; done
hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | tee -a "$OUT"
free8 && log "  CLEAN: 8x768." || log "  WARNING: not all freed — inspect, NO reboot."
log "=== ARM [$LABEL] DONE $(date) ==="
