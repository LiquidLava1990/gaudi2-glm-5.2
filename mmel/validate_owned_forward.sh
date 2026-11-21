#!/usr/bin/env bash
# OWNED-FORWARD ALL-LAYERS (#4b) engine validation — run AFTER serve glm52-owned-alllayers is health-200.
# Confirms the engine engages on ALL MoE layers (WARNING breadcrumbs, Round-2 fix), is COHERENT, and
# reports the honest SS rate. The decisive poison override-proof needs a 2nd serve (HPU_MOE_POISON=1).
set -uo pipefail
cd $HOME/AI
CN=vllm-glm52-owned-alllayers
api=<SERVER_IP>:8000; KEY=${VLLM_API_KEY}

echo "================ 1. ENGAGEMENT BREADCRUMBS (WARNING-level, Round-2 fix) ================"
echo "--- [STATIC-ENTER] (reached _run_moe_block w/ CHAIN_STATIC; per worker) ---"
docker logs "$CN" 2>&1 | grep -E 'STATIC-ENTER' | tail -10
echo "--- [STATIC-ENGAGE][OWNED-ALL-LAYERS] (the #4b engage proof; want all 8 ranks) ---"
docker logs "$CN" 2>&1 | grep -E 'STATIC-ENGAGE.*OWNED-ALL-LAYERS|OWNED-ALL-LAYERS.*ENGAGE' | tail -10
echo "--- [ENGAGE-MANIFEST ... OWNED-ALL-LAYERS] (cross-check) ---"
docker logs "$CN" 2>&1 | grep -E 'ENGAGE-MANIFEST.*OWNED-ALL-LAYERS' | tail -10
echo "--- [STATIC-DELEGATE] (BAD: coverage failed -> fell back to stock; should be ABSENT at bs=1) ---"
docker logs "$CN" 2>&1 | grep -E 'STATIC-DELEGATE' | tail -5
echo "--- rank count for the engage proof ---"
n=$(docker logs "$CN" 2>&1 | grep -cE 'STATIC-ENGAGE.*OWNED-ALL-LAYERS'); echo "  STATIC-ENGAGE[OWNED-ALL-LAYERS] line count = $n"

echo ""
echo "================ 2. COHERENCE (greedy; must match the GLM-5.2 reference) ================"
curl -s -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"glm52","prompt":"The capital of France is","max_tokens":24,"temperature":0}' \
  http://$api/v1/completions | python3 -c "import sys,json; print('  ->', repr(json.load(sys.stdin)['choices'][0]['text']))" 2>&1

echo ""
echo "================ 3. SS RATE (honest number; expected ~flat vs 14.5 per D.2) ================"
python3 glm52/client_itl.py --n 200 --warmup 1 --runs 3 2>/dev/null | tail -4

echo ""
echo "================ 4. STEP TIMER (device cadence) ================"
docker logs "$CN" 2>&1 | grep -iE 'step.timer|gap_med|step_ms' | tail -4
