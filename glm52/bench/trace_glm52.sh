#!/bin/bash
# ==================================================================================================
# trace_glm52.sh — ONE-COMMAND timing + correctness trace for a running GLM-5.2 serve.
#
# Run this the moment GLM-5.2 is serving (post-quant; ideally on a CLEAN-fabric tray so tok/s is real).
# It captures every signal the goal needs and prints each next to its EXPECTED value so "perfect" is
# checkable at a glance. Fabric-INDEPENDENT signals (coherence, IndexShare fired-count, MTP accept)
# are valid even on a flapping fabric; tok/s + per-step budget need a clean window.
#
# Usage:  ./trace_glm52.sh [PORT] [SERVE_LOG]
#   PORT       OpenAI port of the glm52 serve            (default 8000)
#   SERVE_LOG  the container's stdout log (for fired-count + budget)  (default: auto from containers.sh)
#
# Existing GLM bench tools (GLM-generic; point at the live serve) — see each tool's --help for args:
#   bench/glm_peak.sh             clean-window PEAK gen-throughput (the structural tok/s metric)
#   bench/glm_budget.py           per-step torch.profiler budget: dequant / collective / attn ms
#   bench/glm_mtp_serve_accept.py spec-decode acceptance (mean-accept-len, draft-accept %)
#   bench/serve_baseline.py       single-stream + concurrency tok/s + util
# This script adds the GLM-5.2-SPECIFIC gate (IndexShare fired-count) and ties them in sequence.
# ==================================================================================================
set -uo pipefail
PORT="${1:-8000}"
LOG="${2:-}"
AI=$HOME/AI
BENCH=$AI/bench
GLM52=$AI/glm52/bench
BASE="http://localhost:${PORT}/v1"

say() { printf '\n==== %s ====\n' "$*"; }

say "1) COHERENCE (fabric-independent) — expect a sane 'Paris'"
curl -s "$BASE/chat/completions" -H 'Content-Type: application/json' -d '{
  "model":"glm52","messages":[{"role":"user","content":"What is the capital of France? One word."}],
  "max_tokens":8,"temperature":0}' | python3 -c 'import sys,json;d=json.load(sys.stdin);print("  ->",d["choices"][0]["message"]["content"].strip())' \
  || echo "  (serve not up on :$PORT)"

say "2) IndexShare ACTIVE (fabric-independent) — expect ~21 fires/forward (NOT ~75)"
echo "  Fire a >2048-token prompt so the indexer fires (ctx<=2048 short-circuits dense), then:"
if [ -n "$LOG" ] && [ -f "$LOG" ]; then
  # --steps = the number of decode forwards in the window you captured (e.g. max_tokens you requested).
  python3 "$GLM52/glm52_indexshare_check.py" "$LOG" --steps "${TRACE_STEPS:-32}" --expected-full 21
else
  echo "  [pass SERVE_LOG arg + TRACE_STEPS=<#decode tokens>] e.g.:"
  echo "    grep 'indexer FIRED' <serve.log> | python3 $GLM52/glm52_indexshare_check.py --steps 32"
fi

say "3) MTP ACCEPT (fabric-independent) — expect ~72% / mean-accept-len ~1.6 (depth-1)"
echo "  python3 $BENCH/glm_mtp_serve_accept.py --port $PORT    # sweep n_spec 1/3/5 (5.2 head likes deeper)"

say "4) PER-STEP BUDGET (clean window) — expect dequant~0 (fused int4 K-kernel), collective small"
echo "  python3 $BENCH/glm_budget.py --port $PORT              # dequant / collective / attn ms per step"

say "5) PEAK tok/s (clean fabric) — structural ceiling; MTP rides it ~1.6x"
echo "  bash $BENCH/glm_peak.sh $PORT                          # clean-window peak gen-throughput"
echo "  python3 $BENCH/serve_baseline.py --port $PORT          # single-stream + concurrency + util"

say "EXPECTED-PERFECT SUMMARY (when the new tray lands)"
cat <<'EOF'
  coherence        : coherent ("Paris")                       [fabric-independent]
  IndexShare       : ~21 fires/forward (PASS), NOT ~75        [fabric-independent]  <- the 5.2 win
  MTP accept       : ~72%, mean-accept-len ~1.6 (depth-1)      [fabric-independent]
  per-step budget  : dequant ~0 ms, collective small          [needs clean window]
  tok/s            : structural peak x ~1.6 (MTP); FABRIC is the ceiling (new tray = the lever)
  precision        : int4 experts + fp8 non-expert Linears + fp8 MTP head + bf16 indexer/gate/norms
EOF
