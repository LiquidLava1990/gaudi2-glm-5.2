#!/bin/bash
# STEP-1 PROFILE: the REAL served single-stream number + host/device attribution for glm52-b1
# (no-MTP, single-stream, the device-serial spine the FED chain models).
# Assumes vllm-glm52-b1 already serving with HPU_STEP_TIMER=1 + HPU_PROFILE_DECODE=1.
# Produces: (1) ground-truth tok/s (client wall), (2) step-timer exec/gap split,
#           (3) decode_profiler Kineto budget (device-busy vs idle, per-bucket).
set -uo pipefail
API="<SERVER_IP>:8000"; AKEY="${VLLM_API_KEY}"
SERVED="glm52"
PDIR_HOST=/mnt/data1/recipe_cache/glm52-b1/decode_prof
CNAME=vllm-glm52-b1

GEN_TIMED(){  # prompt, max_tokens -> prints tok/s from server completion + wall
  local p="$1" n="$2"
  local t0 t1 body comp
  t0=$(date +%s.%N)
  body=$(curl -s -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"prompt\":\"$p\",\"max_tokens\":$n,\"ignore_eos\":true,\"temperature\":0}")
  t1=$(date +%s.%N)
  comp=$(echo "$body" | $HOME/.venvs/m3calib/bin/python -c 'import sys,json;d=json.load(sys.stdin);print(d.get("usage",{}).get("completion_tokens","?"))' 2>/dev/null)
  echo "  wall=$(echo "$t1 - $t0"|bc)s completion_tokens=$comp  => client tok/s=$(echo "scale=2; $comp/($t1-$t0)"|bc 2>/dev/null)"
}

echo "=== (0) health ==="
curl -s -o /dev/null -w 'health=%{http_code}\n' -H "Authorization: Bearer $AKEY" http://$API/health

echo "=== (1) WARM the decode buckets (compile recipes; SKIP_WARMUP is on) ==="
GEN_TIMED "Count slowly from one:" 80
GEN_TIMED "Write about distributed databases:" 80

echo "=== (2) GROUND-TRUTH single-stream tok/s (warm, 3 runs) ==="
GEN_TIMED "Write a long detailed technical essay about consensus algorithms:" 128
GEN_TIMED "Explain how a log-structured merge tree works in detail:" 128
GEN_TIMED "Describe the architecture of a modern CPU pipeline step by step:" 128

echo "=== (3) ARM decode profiler + run a profiled decode (>30 steps) ==="
rm -f "$PDIR_HOST/glm_decode.json" 2>/dev/null
touch "$PDIR_HOST/START"
GEN_TIMED "Write an extremely long detailed essay about storage engines, consensus, and networking:" 80
echo "  (waiting for profiler export...)"
