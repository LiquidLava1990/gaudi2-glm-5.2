#!/bin/bash
# BANZ Phase 2 measurement battery for a live GLM serve.
# Usage: banz_measure.sh <container-name> <tag>
# Waits for health-200, runs coherence + bs=1 + c32 drives, extracts [step-timer] step= per window.
set -uo pipefail
CN="${1:?container name}"; TAG="${2:?tag}"
API="<SERVER_IP>:8000"
KEY="${VLLM_API_KEY}"
H="Authorization: Bearer $KEY"
DRV=$HOME/AI/mmel/conc_mtp_driver.py

echo "===== BANZ MEASURE tag=$TAG container=$CN ====="
# 1) wait for health
ok=0
for i in $(seq 1 90); do
  c=$(curl -s -o /dev/null -w '%{http_code}' -m 4 -H "$H" http://$API/health 2>/dev/null)
  if [ "$c" = "200" ]; then echo "HEALTH_200 after ~$((i*10))s"; ok=1; break; fi
  if ! docker ps --filter "name=$CN" --format '{{.Names}}' | grep -q .; then echo "CONTAINER_EXITED"; docker logs "$CN" 2>&1 | tail -25; exit 1; fi
  sleep 10
done
[ "$ok" = 1 ] || { echo "TIMEOUT_NO_HEALTH"; docker logs "$CN" 2>&1 | tail -25; exit 1; }

snap() { docker logs "$CN" 2>&1 | grep -c '\[step-timer\]'; }
last_steps() { # print [step-timer] lines that appeared after line-count $1
  local before="$1"; docker logs "$CN" 2>&1 | grep '\[step-timer\]' | tail -n +"$((before+1))"; }

# 2) coherence gate
echo "--- COHERENCE (The capital of France is) ---"
curl -s -m 60 -H "$H" -H 'Content-Type: application/json' \
  -d '{"model":"glm52","prompt":"The capital of France is","max_tokens":16,"temperature":0}' \
  http://$API/v1/completions | python3 -c 'import sys,json; d=json.load(sys.stdin); print("TEXT:",repr(d["choices"][0]["text"]))' 2>/dev/null || echo "coherence curl/parse failed"

# 3) bs=1 drive
B1=$(snap)
echo "--- BS=1 DRIVE (conc 1, secs 30, warmup 8) [step-timer snap=$B1] ---"
python3 "$DRV" --conc 1 --secs 30 --warmup 8 2>&1 | grep -iE 'CONC=|agg|tok/s|per-stream|ok' | tail -6
echo "[bs1 step-timer lines]"; last_steps "$B1" | tail -5

# 4) c32 drive
C32=$(snap)
echo "--- C32 DRIVE (conc 32, secs 40, warmup 20) [step-timer snap=$C32] ---"
python3 "$DRV" --conc 32 --secs 40 --warmup 20 2>&1 | grep -iE 'CONC=|agg|tok/s|per-stream|ok' | tail -6
echo "[c32 step-timer lines]"; last_steps "$C32" | tail -6

echo "===== DONE tag=$TAG ====="
