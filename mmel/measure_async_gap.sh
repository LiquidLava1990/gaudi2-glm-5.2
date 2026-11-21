#!/usr/bin/env bash
# Measure whether the _src async-output port overlaps the 90ms worker gap at c32.
set -uo pipefail
cd $HOME/AI
CN=vllm-glm52-nomtp-async-conc
api=<SERVER_IP>:8000; KEY=${VLLM_API_KEY}
echo "=== coherence (async port byte-exact?) ==="
curl -s -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"glm52","prompt":"The capital of France is","max_tokens":20,"temperature":0}' \
  http://$api/v1/completions | python3 -c "import sys,json; print('  ', repr(json.load(sys.stdin)['choices'][0]['text']))" 2>&1
echo "=== warm c32 (compile the bucket) then drive c32 60s ==="
python3 mmel/conc_mtp_driver.py --conc 32 --secs 45 --warmup 45 >/dev/null 2>&1
python3 mmel/conc_mtp_driver.py --conc 32 --secs 60 --warmup 10 2>/dev/null | sed -n 's/^/  [client] /p'
echo "=== ENGINE gen-throughput @ Running=32 (vs no-MTP baseline 89.6) ==="
docker logs --since 65s "$CN" 2>&1 | grep 'generation throughput' | grep 'Running: 32' | grep -oP 'generation throughput: \K[0-9.]+' \
  | python3 -c "import sys,statistics as s; v=[float(x) for x in sys.stdin]; v=v[1:] if len(v)>4 else v; print(f'  ENGINE_AGG median={s.median(v):.1f} max={max(v):.1f} n={len(v)}') if v else print('  none')"
echo "=== STEP-TIMER @ c32 — THE DECISIVE METRIC (worker gap_med: was 90ms) ==="
docker logs "$CN" 2>&1 | grep -iE 'step-timer' | tail -9
