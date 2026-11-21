#!/bin/bash
# GREEDY BYTE-EXACT A/B: serve <key>, capture temp=0 greedy completions on a FIXED prompt set,
# write each to a per-arm file. Run for both arms, then diff -> identical tokens == byte-exact
# equivalence of the two MoE-dequant paths (the lazy HPU_MOE_ROUTED_VERIFY ref is itself a
# documented lazy-capture artifact md=100/200; greedy-text equality is the robust on-card gate
# the project uses elsewhere -- L6_WIREIN_DESIGN.md "byte-exact greedy A/B vs the stock path").
# Usage: ab_greedy.sh <key> <label>    e.g. ab_greedy.sh glm52-b1timed ROUTED8
set -uo pipefail
KEY="${1:?key}"; LABEL="${2:?label}"
API="<SERVER_IP>:8000"; AKEY="${VLLM_API_KEY}"
SERVED="glm52"; CNAME="vllm-$KEY"; HERE=$HOME/AI
OUT="$HOME/AI/mmel/greedy_${LABEL}.txt"; GENS="$HOME/AI/mmel/greedy_${LABEL}.gens"
: > "$OUT"; : > "$GENS"; log(){ echo "$@" | tee -a "$OUT"; }
free8(){ [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = "8" ]; }

log "=== GREEDY A/B [$LABEL] key=$KEY  $(date) ==="
log "--- 8x768 BEFORE ---"; hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null|tee -a "$OUT"
free8 || { log "ABORT not free. STOP."; exit 3; }
log "--- start ---"; cd "$HERE" && timeout 180 ./containers.sh on "$KEY" 2>&1|tee -a "$OUT"
log "--- health ---"; ok=0
for i in $(seq 1 192); do
  c=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $AKEY" http://$API/health 2>/dev/null)
  [ "$c" = "200" ] && { ok=1; log "  health=200 ~$((i*5))s"; break; }
  docker ps --format '{{.Names}}'|grep -q "^$CNAME$" || { log "  DIED"; docker logs --tail 40 "$CNAME" 2>&1|tee -a "$OUT"; ok=-1; break; }
  sleep 5
done
[ "$ok" = "1" ] || { log "ABORT not healthy"; timeout 90 ./containers.sh off "$KEY" 2>&1|tee -a "$OUT"; for i in $(seq 1 30); do sleep 5; free8 && break; done; hl-smi --query-aip=index,memory.used --format=csv,noheader|tee -a "$OUT"; exit 4; }

# Fixed deterministic prompt set. Greedy (temp=0), modest n so the bucket is stable, ignore_eos
# so both arms emit exactly n tokens for a clean token-for-token diff.
PROMPTS=(
  "The capital of France is"
  "List the first ten prime numbers:"
  "What is 17 plus 26? The answer is"
  "Write one sentence about the ocean:"
  "Count from one to twenty:"
  "The three primary colors are"
  "Explain photosynthesis in two sentences:"
  "Translate 'good morning' to Spanish:"
)
GEN(){ local p="$1" n="$2" body txt
  body=$(curl -s -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"prompt\":$(printf '%s' "$p" | $HOME/.venvs/m3calib/bin/python -c 'import sys,json;print(json.dumps(sys.stdin.read()))'),\"max_tokens\":$n,\"temperature\":0,\"ignore_eos\":true}")
  txt=$(echo "$body"|$HOME/.venvs/m3calib/bin/python -c 'import sys,json;print(json.load(sys.stdin).get("choices",[{}])[0].get("text",""))' 2>/dev/null)
  printf '### PROMPT: %s\n%s\n' "$p" "$txt" >> "$GENS"; }

log "--- WARM (compile bs=1 bucket) ---"; GEN "Warmup:" 32
log "--- GREEDY captures (temp=0, n=48, ignore_eos) -> $GENS ---"
for p in "${PROMPTS[@]}"; do GEN "$p" 48; done
log "  captured $(grep -c '### PROMPT' "$GENS") prompts to $GENS"

log "--- STOP ---"; timeout 90 ./containers.sh off "$KEY" 2>&1|tee -a "$OUT"
for i in $(seq 1 36); do sleep 5; free8 && break; done
hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null|tee -a "$OUT"
free8 && log "  CLEAN 8x768." || log "  WARN not freed — inspect, NO reboot."
log "=== GREEDY A/B [$LABEL] DONE $(date) ==="
