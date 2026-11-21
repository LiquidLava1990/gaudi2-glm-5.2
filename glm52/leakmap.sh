#!/bin/bash
# LEAK-MAP: granular device-op trace -> ranked, % of step -> the fix spot. Reusable.
# arg1: HPU_MOE_FP8_EXPERTS (default 1). Persistent (glm52/), survives /tmp cleanup.
set -uo pipefail
HERE=$HOME/AI; API=<SERVER_IP>:8000; AKEY=${VLLM_API_KEY}
PDIR=/recipe_cache/leakmap; FP8="${1:-1}"
H(){ curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $AKEY" http://$API/health 2>/dev/null; }
echo "=== LEAK-MAP serve: glm52-async + Kineto profiler + HPU_MOE_FP8_EXPERTS=$FP8 ==="
cd "$HERE" && MODEL_ENV_EXTRA="-e HPU_ASYNC_SPEC=1 -e HPU_MOE_FP8_EXPERTS=$FP8 -e HPU_PROFILE_DECODE=1 -e HPU_PROFILE_DIR=$PDIR -e HPU_PROFILE_N=15 -e HPU_STEP_TIMER=1 -e HPU_STEP_TIMER_N=50" ./containers.sh on glm52-async 2>&1 | tail -1
for i in $(seq 320); do [ "$(H)" = "200" ] && { echo "healthy ~$((i*10))s"; break; }
  docker ps -a --format '{{.Names}}\t{{.Status}}'|awk -F'\t' '$1=="vllm-glm52-async"{print $2}'|grep -qiE 'Exited'&&{ echo DIED;docker logs vllm-glm52-async 2>&1|tail -25;exit 1;}; sleep 10; done
[ "$(H)" = "200" ] || { echo NOT-HEALTHY; exit 1; }
docker exec vllm-glm52-async mkdir -p $PDIR 2>/dev/null
[ "$FP8" = "1" ] && { echo "-- fp8-experts engaged? --"; docker logs vllm-glm52-async 2>&1|grep -iE 'FP8_EXPERTS on|converted.*int4.*fp8|not the stacked'|head -3; }
echo "=== warm 10, trigger Kineto, capture 15 steps ==="
for w in $(seq 1 10); do curl -s -o /dev/null -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' -d "{\"model\":\"glm52\",\"prompt\":\"warm $w\",\"max_tokens\":60,\"temperature\":0,\"ignore_eos\":true}"; done
docker exec vllm-glm52-async touch $PDIR/START
curl -s -o /dev/null -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' -d '{"model":"glm52","prompt":"Write a long detailed essay:","max_tokens":120,"temperature":0,"ignore_eos":true}'
sleep 8
echo "=== coherence + cadence ==="
echo "  France: $(curl -s "http://$API/v1/completions" -H "Authorization: Bearer $AKEY" -H 'Content-Type: application/json' -d '{"model":"glm52","prompt":"The capital of France is","max_tokens":14,"temperature":0}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["choices"][0]["text"])' 2>/dev/null)"
docker logs vllm-glm52-async 2>&1|grep -E '\[step-timer\]'|tail -1
docker logs vllm-glm52-async 2>&1|grep -iE 'acceptance length'|tail -1
echo "=== LEAK-MAP: top device ops by total time (the fix spot) ==="
TRACE=$(docker exec vllm-glm52-async bash -c "ls -t $PDIR/*.json 2>/dev/null | head -1")
echo "trace: $TRACE"
docker exec vllm-glm52-async python3 -c "
import json,collections,sys
try: d=json.load(open('$TRACE'))
except Exception as e: print('NO TRACE:',e); sys.exit(0)
ev=d.get('traceEvents',[]) if isinstance(d,dict) else d
dev=collections.defaultdict(lambda:[0.0,0]); tot=0.0
for e in ev:
    if not isinstance(e,dict) or e.get('ph')!='X': continue
    cat=str(e.get('cat','')).lower()
    if any(k in cat for k in ('kernel','hpu','gpu','device')) and 'runtime' not in cat:
        nm=e.get('name','?'); dev[nm][0]+=e.get('dur',0) or 0; dev[nm][1]+=1; tot+=e.get('dur',0) or 0
print(f'total device-op time: {tot/1000:.1f} ms / ~15 steps = {tot/1000/15:.1f} ms/step')
print(f'{\"ms\":>9} {\"%\":>6} {\"calls\":>6}  op')
for nm,(us,n) in sorted(dev.items(),key=lambda x:-x[1][0])[:22]:
    print(f'{us/1000:9.1f} {100*us/tot if tot else 0:5.1f}% {n:6d}  {nm[:60]}')
" 2>&1 | head -30
echo "LEAKMAP_DONE"
