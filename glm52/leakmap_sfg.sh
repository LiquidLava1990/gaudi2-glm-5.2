#!/bin/bash
# LEAK-MAP-SFG: A/B the UNTRIED 40+ lever — PT_HPU_ENABLE_SFG=1 (side-stream collectives) on the
# clean no-MTP single-stream base (glm52-sfg = glm52-b1 + SFG). Measures whether moving the ~157
# all_reduces off the main stream (device-side stream_wait_event ordering, hccl_kernels.cpp:221-271)
# cuts the device-serial 68.8ms bs=1 cadence. GATE: France BYTE-EXACT vs b1.
#
# RUN:  cd $HOME/AI && ./glm52/leakmap_sfg.sh
# Compares against the established b1 baseline (gap_med ~68.8ms / ~14.5 fwd/s / ExecuteCachedGraph
# ~125/step / hcclAllReduce 157/step / France=" Paris. Distance from Paris to Lyon is 391 km, while").
set -uo pipefail
HERE=$HOME/AI; API=<SERVER_IP>:8000; AKEY=${VLLM_API_KEY}
KEY=glm52-sfg; CTR=vllm-$KEY; PDIR=/recipe_cache/leakmap_sfg
H(){ curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $AKEY" http://$API/health 2>/dev/null; }
FRANCE(){ curl -s "http://$API/v1/completions" -H "Authorization: Bearer $AKEY" -H 'Content-Type: application/json' \
  -d '{"model":"glm52","prompt":"The capital of France is","max_tokens":14,"temperature":0}' \
  | python3 -c 'import sys,json;print(json.load(sys.stdin)["choices"][0]["text"])' 2>/dev/null; }

echo "=== LEAK-MAP-SFG: serve $KEY (no-MTP b1 + PT_HPU_ENABLE_SFG=1) + Kineto + step-timer ==="
cd "$HERE" && MODEL_ENV_EXTRA="-e HPU_PROFILE_DECODE=1 -e HPU_PROFILE_DIR=$PDIR -e HPU_PROFILE_N=15 -e HPU_STEP_TIMER=1 -e HPU_STEP_TIMER_N=50" ./containers.sh on "$KEY" 2>&1 | tail -1
for i in $(seq 320); do [ "$(H)" = "200" ] && { echo "healthy ~$((i*10))s"; break; }
  docker ps -a --format '{{.Names}}\t{{.Status}}'|awk -F'\t' -v c="$CTR" '$1==c{print $2}'|grep -qiE 'Exited'&&{ echo DIED; docker logs "$CTR" 2>&1|tail -30; exit 1;}; sleep 10; done
[ "$(H)" = "200" ] || { echo NOT-HEALTHY; exit 1; }
docker exec "$CTR" mkdir -p $PDIR 2>/dev/null

echo "-- SFG engaged? (the gate: PT_HPU_ENABLE_SFG must be live in-container) --"
docker exec "$CTR" bash -lc 'echo "  PT_HPU_ENABLE_SFG=$PT_HPU_ENABLE_SFG  PT_HPU_ENABLE_LAZY_COLLECTIVES=$PT_HPU_ENABLE_LAZY_COLLECTIVES"'

echo "=== warm 10, trigger Kineto, capture 15 decode steps (one long decode) ==="
for w in $(seq 1 10); do curl -s -o /dev/null -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' -d "{\"model\":\"glm52\",\"prompt\":\"warm $w\",\"max_tokens\":60,\"temperature\":0,\"ignore_eos\":true}"; done
docker exec "$CTR" touch $PDIR/START
curl -s -o /dev/null -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' -d '{"model":"glm52","prompt":"Write a long detailed essay:","max_tokens":120,"temperature":0,"ignore_eos":true}'
sleep 8

echo "=== GATE: France byte-exact (MUST == \" Paris. Distance from Paris to Lyon is 391 km, while\") ==="
F="$(FRANCE)"; echo "  France: $F"
echo "$F" | grep -q "Paris" && echo "  COHERENCE: OK (contains Paris)" || echo "  COHERENCE: *** FAIL — investigate before trusting any speed number ***"

echo "=== CADENCE: step-timer gap_med (vs b1 baseline 68.8ms) ==="
docker logs "$CTR" 2>&1|grep -E '\[step-timer\]'|tail -2

echo "=== RECIPE/COLLECTIVE A/B: ExecuteCachedGraph/step + hcclAllReduce/step + device-span (vs b1: ~125 ECG, 157 AR) ==="
TRACE=$(docker exec "$CTR" bash -c "ls -t $PDIR/*.json 2>/dev/null | head -1")
echo "trace: $TRACE"
docker cp "$HERE/glm52/trace_split.py" "$CTR":/tmp/trace_split.py >/dev/null 2>&1
docker exec "$CTR" python3 /tmp/trace_split.py "$TRACE" 15 2>/dev/null \
  | grep -iE 'WINDOW|device-span|sum\(device|ExecuteCachedGraph|hcclAllReduce|synchronizeEvent|fused_kernel' | head -16 \
  || echo "  (trace parse failed — inspect $TRACE manually in $CTR)"

echo ""
echo "=== VERDICT (interpret) ==="
echo "  If gap_med << 68.8 (e.g. <55) AND France byte-exact -> SFG OVERLAPS the AR -> the 40+ lever is LIVE; sweep + stack MTP."
echo "  If gap_med ~= 68.8 -> the device-serial floor is the LAYER DEPENDENCY CHAIN (SFG events still serialize"
echo "     layer N+1's AR behind layer N's compute) -> confirms collective stream-placement is NOT the lever; the"
echo "     78-layer serial critical path is irreducible at bs=1 -> 40+ lives only at the MTP-verify + head + concurrency."
echo "LEAKMAP_SFG_DONE"
