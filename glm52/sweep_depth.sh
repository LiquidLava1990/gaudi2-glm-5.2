#!/bin/bash
# Depth-sweep one config: serve <key>, warm, drive a long steady single-stream decode, report the
# steady step-timer (median over a clean window) + mean acceptance length + France coherence.
# No profiler (just step-timer) -> the step time is the clean banked single-stream number.
set -uo pipefail
HERE=$HOME/AI; API=<SERVER_IP>:8000; AKEY=${VLLM_API_KEY}
KEY="${1:?need key}"; NM="vllm-$KEY"
H(){ curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $AKEY" http://$API/health 2>/dev/null; }
echo "=== SWEEP serve: $KEY (step-timer only) ==="
cd "$HERE" && MODEL_ENV_EXTRA="-e HPU_STEP_TIMER=1 -e HPU_STEP_TIMER_N=50" ./containers.sh on "$KEY" 2>&1 | tail -1
for i in $(seq 360); do [ "$(H)" = "200" ] && { echo "healthy ~$((i*10))s"; break; }
  docker ps -a --format '{{.Names}}\t{{.Status}}'|awk -F'\t' -v n="$NM" '$1==n{print $2}'|grep -qiE 'Exited'&&{ echo DIED;docker logs "$NM" 2>&1|tail -30;exit 1;}; sleep 10; done
[ "$(H)" = "200" ] || { echo NOT-HEALTHY; docker logs "$NM" 2>&1|tail -15; exit 1; }
echo "-- ENGAGE fused_moe --"; docker logs "$NM" 2>&1|grep -iE 'fused_moe ENGAGED|loaded single-recipe'|tail -2
echo "-- depth in use --"; docker logs "$NM" 2>&1|grep -iE 'num_speculative_tokens|speculative_config'|tail -1
echo "=== warm 6 ==="
for w in $(seq 1 6); do curl -s -o /dev/null -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' -d "{\"model\":\"glm52\",\"prompt\":\"warm $w\",\"max_tokens\":40,\"temperature\":0,\"ignore_eos\":true}"; done
echo "=== steady single-stream: ONE long decode (no concurrency) ==="
curl -s -o /dev/null -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' -d '{"model":"glm52","prompt":"Write a very long detailed essay about the history of computing decade by decade with no summary:","max_tokens":400,"temperature":0,"ignore_eos":true}'
echo "=== France byte-exact ==="
echo "  France: $(curl -s "http://$API/v1/completions" -H "Authorization: Bearer $AKEY" -H 'Content-Type: application/json' -d '{"model":"glm52","prompt":"The capital of France is","max_tokens":14,"temperature":0}' | python3 -c 'import sys,json;print(repr(json.load(sys.stdin)["choices"][0]["text"]))' 2>/dev/null)"
echo "=== RESULT $KEY ==="
echo "  step-timer (last 3 windows):"; docker logs "$NM" 2>&1|grep -E '\[step-timer\]'|grep -oE 'gap_med=[0-9.]+ms step=[0-9.]+ms fwd/s=[0-9.]+'|tail -3
echo "  accept (last 3):"; docker logs "$NM" 2>&1|grep -iE 'acceptance length'|grep -oE 'Mean acceptance length: [0-9.]+'|tail -3
echo "SWEEP_DONE $KEY"
