#!/bin/bash
set -uo pipefail
HERE=$HOME/AI; API=<SERVER_IP>:8000; AKEY=${VLLM_API_KEY}
PDIR=/recipe_cache/leakmap_long
H(){ curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $AKEY" http://$API/health 2>/dev/null; }
echo "=== LONG-CTX leak-map: glm52-async + DSA-gather_width fix + profiler (fp8 OFF) ==="
cd "$HERE" && MODEL_ENV_EXTRA="-e HPU_ASYNC_SPEC=1 -e HPU_DSA_SPARSE=1 -e HPU_PROFILE_DECODE=1 -e HPU_PROFILE_DIR=$PDIR -e HPU_PROFILE_N=15 -e HPU_STEP_TIMER=1 -e HPU_STEP_TIMER_N=50" ./containers.sh on glm52-async 2>&1 | tail -1
for i in $(seq 320); do [ "$(H)" = "200" ] && { echo "healthy ~$((i*10))s"; break; }
  docker ps -a --format '{{.Names}}\t{{.Status}}'|awk -F'\t' '$1=="vllm-glm52-async"{print $2}'|grep -qiE 'Exited'&&{ echo DIED;docker logs vllm-glm52-async 2>&1|grep -iE 'error|sparse|gather|topk'|tail -20;exit 1;}; sleep 10; done
[ "$(H)" = "200" ] || { echo NOT-HEALTHY; exit 1; }
docker exec vllm-glm52-async mkdir -p $PDIR 2>/dev/null
# build a ~1800-token prompt with a buried needle (long ctx -> triggers the DSA sparse path)
PFX=$(python3 -c "print('The history of computing spans many decades. '*180 + 'IMPORTANT: the secret code is 4471. ' + 'Researchers continued their work. '*40)")
echo "=== warm (long), trigger Kineto, capture 15 long-ctx decode steps ==="
for w in 1 2 3; do curl -s -o /dev/null -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' -d "{\"model\":\"glm52\",\"prompt\":\"$PFX What did researchers do?\",\"max_tokens\":40,\"temperature\":0,\"ignore_eos\":true}"; done
docker exec vllm-glm52-async touch $PDIR/START
curl -s -o /dev/null -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' -d "{\"model\":\"glm52\",\"prompt\":\"$PFX Continue the essay:\",\"max_tokens\":120,\"temperature\":0,\"ignore_eos\":true}"
sleep 8
echo "=== NEEDLE byte-exact (sparse path correctness) ==="
echo "  needle(want 4471): $(curl -s "http://$API/v1/completions" -H "Authorization: Bearer $AKEY" -H 'Content-Type: application/json' -d "{\"model\":\"glm52\",\"prompt\":\"$PFX\nWhat is the secret code? The secret code is\",\"max_tokens\":6,\"temperature\":0}" | python3 -c 'import sys,json;print(json.load(sys.stdin)["choices"][0]["text"])' 2>/dev/null)"
docker logs vllm-glm52-async 2>&1|grep -E '\[step-timer\]'|tail -1
echo "=== LEAK-MAP (long-ctx): synchronizeEvent count vs baseline 9735/650-per-step ==="
TRACE=$(docker exec vllm-glm52-async bash -c "ls -t $PDIR/*.json 2>/dev/null | head -1")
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
print(f'total {tot/1000:.0f}ms /15 steps')
for nm,(us,n) in sorted(dev.items(),key=lambda x:-x[1][0])[:8]:
    print(f'{us/1000:8.1f} {100*us/tot if tot else 0:5.1f}% {n:7d}  {nm[:55]}')
" 2>&1 | head -12
echo "LEAKMAPLONG_DONE"
