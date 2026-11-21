#!/usr/bin/env bash
# ============================================================================================
# ON-CARD A/B: GLM-5.2 fp8 route-b (CONCURRENCY) vs int4 baseline.
# Run by the USER on the box (serves are on-card). OFF-CARD agents do NOT run this.
#
# Measures aggregate + per-stream tok/s at c=8/16/32/50 for THREE configs:
#   (1) int4 baseline        -> glm52-conc.env       (the control)
#   (2) fp8 on-the-fly       -> glm52-fp8routeb.env  (LEVER #1, zero extra HBM)
#   (3) fp8 resident batched -> glm52-fp8routeb-resident.env  (LEVER #2, fastest step, smaller KV)
#
# GATE / kill-criterion: if (2) and (3) do NOT beat (1) by >=1.5x aggregate at c>=16, fp8 route-b
#   is dead for GLM concurrency (the M3 win did not transfer) -> report + stop.
# SUCCESS: >=2.5x at c=32/50 -> the HUGE multiplier landed; promote the winner to production-conc.
# ============================================================================================
set -uo pipefail
cd $HOME/AI
HOST=http://localhost:8000
# Set to the served API + key the box uses (see bench/glm_concurrency.sh for the live ones).
BASE_URL="${BASE_URL:-http://localhost:8000/v1}"
API_KEY="${API_KEY:-EMPTY}"
CS="8 16 32 50"
OUT=$HOME/AI/glm52/ab_fp8routeb_$(date +%Y%m%d_%H%M%S).log
echo "writing $OUT"

bench() {  # $1 = label
  local label="$1"
  echo "=================== $label ===================" | tee -a "$OUT"
  # warm + coherence check FIRST (must be coherent before trusting tok/s)
  curl -s "$HOST/v1/completions" -H 'Content-Type: application/json' \
    -d '{"model":"glm52","prompt":"The capital of France is","max_tokens":8,"temperature":0}' \
    | tee -a "$OUT"; echo | tee -a "$OUT"
  for c in $CS; do
    echo "--- concurrency=$c ---" | tee -a "$OUT"
    # bench/bench_client.py already does streaming mean_tpot = (dur-ttft)/(ntok-1) — the CORRECT
    # per-stream metric (NOT non-streaming short-gen, per glm52-40plus memory CLIENT-GAP note).
    python3 bench/bench_client.py --host "$HOST" --model glm52 \
      --concurrency "$c" --max-tokens 256 --prompt-tokens 512 2>&1 | tee -a "$OUT"
  done
}

# The user brings each serve up SERIALLY (one fits on the 8 cards at a time):
#   ./containers.sh on glm52-conc            ; (wait healthy)            ; bash this with arg int4
#   ./containers.sh on glm52-fp8routeb       ; (wait healthy)            ; bash this with arg fp8otf
#   ./containers.sh on glm52-fp8routeb-resident (EAGER-VERIFY first run) ; bash this with arg fp8res
case "${1:-}" in
  int4)   bench "INT4 BASELINE (glm52-conc)";;
  fp8otf) bench "FP8 ROUTE-B ON-THE-FLY (glm52-fp8routeb)";;
  fp8res) bench "FP8 ROUTE-B RESIDENT BATCHED (glm52-fp8routeb-resident)";;
  *) echo "usage: $0 {int4|fp8otf|fp8res}  (bring up the matching serve FIRST)"; exit 2;;
esac
echo "DONE -> $OUT"
