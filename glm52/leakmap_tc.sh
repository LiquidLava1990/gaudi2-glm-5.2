#!/bin/bash
# LEAK-MAP-TC: the UNTRIED 40+ lever — torch.compile / hpu_backend (eager PT_HPU_LAZY_MODE=0) on the
# clean no-MTP/no-DSA single-stream base (glm52-tc = glm52-b1 minus lazy-only flags + LAZY_MODE=0 ->
# auto-engages _maybe_compile). Measures whether the inductor+HPU compile path collapses the ~125
# ExecuteCachedGraph replays / ~573 synchronizeEvent fences / 68.8ms cadence toward the ~7-15ms
# device compute floor. A DIFFERENT mechanism than lazy/HPUGraph (the wall every prior lever hit).
#
# RUN:  cd $HOME/AI && ./glm52/leakmap_tc.sh         # REGIONAL compile (vllm-gaudi default)
#       cd $HOME/AI && ./glm52/leakmap_tc.sh full    # FULLGRAPH whole-model compile (1 graph)
#
# GATE: France BYTE-EXACT vs b1 (" Paris. Distance from Paris to Lyon is 391 km, while").
# Baseline (b1 LAZY): gap_med 68.8ms / fwd/s 14.5 / ECG ~125/step / synchronizeEvent ~573/step.
set -uo pipefail
HERE=$HOME/AI; API=<SERVER_IP>:8000; AKEY=${VLLM_API_KEY}
MODE="${1:-regional}"; KEY=glm52-tc; CTR=vllm-$KEY; PDIR=/recipe_cache/leakmap_tc
H(){ curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $AKEY" http://$API/health 2>/dev/null; }
FRANCE(){ curl -s "http://$API/v1/completions" -H "Authorization: Bearer $AKEY" -H 'Content-Type: application/json' \
  -d '{"model":"glm52","prompt":"The capital of France is","max_tokens":14,"temperature":0}' \
  | python3 -c 'import sys,json;print(json.load(sys.stdin)["choices"][0]["text"])' 2>/dev/null; }

# REGIONAL (default) vs FULLGRAPH whole-model compile toggle.
REG=1; [ "$MODE" = "full" ] && REG=0
EXTRA="-e VLLM_T_COMPILE_REGIONAL_COMPILATION=$REG -e HPU_PROFILE_DECODE=1 -e HPU_PROFILE_DIR=$PDIR -e HPU_PROFILE_N=8 -e HPU_STEP_TIMER=1 -e HPU_STEP_TIMER_N=50"
echo "=== LEAK-MAP-TC: serve $KEY  MODE=$MODE (REGIONAL_COMPILATION=$REG) + torch.compile(hpu_backend) ==="
echo "    (PT_HPU_LAZY_MODE=0 -> _maybe_compile engages; NO MTP, NO DSA-sparse, NO fused-lazy .so)"
cd "$HERE" && MODEL_ENV_EXTRA="$EXTRA" ./containers.sh on "$KEY" 2>&1 | tail -1
# Compile + warmup are SLOW (dynamo traces every bucket once). Give it a long window.
for i in $(seq 480); do [ "$(H)" = "200" ] && { echo "healthy ~$((i*10))s"; break; }
  docker ps -a --format '{{.Names}}\t{{.Status}}'|awk -F'\t' -v c="$CTR" '$1==c{print $2}'|grep -qiE 'Exited'&&{ echo DIED; docker logs "$CTR" 2>&1|tail -40; exit 1;}; sleep 10; done
[ "$(H)" = "200" ] || { echo NOT-HEALTHY; docker logs "$CTR" 2>&1 | tail -30; exit 1; }
docker exec "$CTR" mkdir -p $PDIR 2>/dev/null

echo "-- COMPILE engaged? (the gate: dynamo must be live, NOT disabled) --"
docker logs "$CTR" 2>&1 | grep -iE 'is_lazy|lazy mode|Forcing CompilationMode|torch.compile|hpu_backend|Compilation took|recompile|graph break|dynamo' | head -12
echo "-- lazy disabled in-container? (PT_HPU_LAZY_MODE must be 0) --"
docker exec "$CTR" bash -lc 'echo "  PT_HPU_LAZY_MODE=$PT_HPU_LAZY_MODE  VLLM_T_COMPILE_REGIONAL_COMPILATION=$VLLM_T_COMPILE_REGIONAL_COMPILATION"; python3 -c "import habana_frameworks.torch as ht; print(\"  htorch.is_lazy() =\", ht.utils.internal.is_lazy())"' 2>&1 | grep -v Warning

echo "=== warm 10 ==="
for w in $(seq 1 10); do curl -s -o /dev/null -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' -d "{\"model\":\"glm52\",\"prompt\":\"warm $w\",\"max_tokens\":60,\"temperature\":0,\"ignore_eos\":true}"; done

# --- COHERENCE + tok/s FIRST (before profiler, so the gate can't be raced by the capture/shutdown) ---
echo "=== GATE: France byte-exact (MUST == \" Paris. Distance from Paris to Lyon is 391 km, while\") ==="
F=""; for t in 1 2 3; do F="$(FRANCE)"; [ -n "$F" ] && break; echo "  (France attempt $t empty; retry)"; sleep 4; done
echo "  France: $F"
echo "$F" | grep -q "Paris" && echo "  COHERENCE: OK (contains Paris)" || echo "  COHERENCE: *** FAIL/EMPTY — investigate before trusting any speed number ***"

echo "=== ground-truth tok/s (completion_tokens / wall, the honest single-stream number) ==="
python3 - "$API" "$AKEY" <<'PY' 2>/dev/null
import sys,json,time,urllib.request
api,key=sys.argv[1],sys.argv[2]
req=urllib.request.Request(f"http://{api}/v1/completions",
  data=json.dumps({"model":"glm52","prompt":"Count slowly and explain each number:","max_tokens":200,"temperature":0,"ignore_eos":True}).encode(),
  headers={"Authorization":f"Bearer {key}","Content-Type":"application/json"})
t=time.time(); r=json.load(urllib.request.urlopen(req,timeout=300)); dt=time.time()-t
n=r["usage"]["completion_tokens"]; print(f"  ground-truth: {n} tok in {dt:.2f}s = {n/dt:.2f} tok/s (single-stream)")
PY

echo "=== trigger Kineto, capture decode steps (one long decode) ==="
docker exec "$CTR" touch $PDIR/START
curl -s -o /dev/null -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' -d '{"model":"glm52","prompt":"Write a long detailed essay:","max_tokens":120,"temperature":0,"ignore_eos":true}'
sleep 8

echo "=== CADENCE: step-timer step/fwd-s (vs b1 LAZY baseline 68.8ms / 14.5 fwd/s) ==="
docker logs "$CTR" 2>&1|grep -E '\[step-timer\]'|tail -2

echo "=== RECIPE/REPLAY A/B: ExecuteCachedGraph/step + synchronizeEvent/step + device-span (vs b1 ~471 ECG, ~573 sync) ==="
TRACE=$(docker exec "$CTR" bash -c "ls -t $PDIR/*.json 2>/dev/null | head -1")
echo "trace: $TRACE"
docker cp "$HERE/glm52/trace_split.py" "$CTR":/tmp/trace_split.py >/dev/null 2>&1
docker exec "$CTR" python3 /tmp/trace_split.py "$TRACE" 15 2>/dev/null \
  | grep -iE 'WINDOW|device-span|sum\(device|ExecuteCachedGraph|synchronizeEvent|hcclAllReduce|fused_kernel|GEMM|mixture' | head -20 \
  || echo "  (trace parse failed — inspect $TRACE manually in $CTR)"

echo "=== DYNAMO health: recompiles + graph breaks (high count = fragmentation NOT collapsed) ==="
docker logs "$CTR" 2>&1 | grep -ciE 'recompiling|graph break|cache_size_limit|torch._dynamo hit' | sed 's/^/  dynamo-warning lines: /'
docker logs "$CTR" 2>&1 | grep -iE 'graph break|Unsupported|skipping' | head -6

echo ""
echo "=== VERDICT (interpret) ==="
echo "  WIN  : ECG/step << 125 AND gap_med << 68.8 AND France byte-exact -> compile collapsed the launches -> 40+ alive; sweep fullgraph + stack MTP/head."
echo "  NULL : ECG/step ~= 125 OR gap_med ~= 68.8 -> compile did NOT reduce submissions (graph breaks at custom ops / per-bucket recipes) -> lazy framework caps single-stream; document file:line; 40+ = concurrency."
echo "  FAIL : DIED / France salad -> compile path broken for GLM decode -> capture the exact graph-break / error above."
echo "LEAKMAP_TC_DONE"
