#!/bin/bash
set -uo pipefail
HERE=$HOME/AI; API=<SERVER_IP>:8000; AKEY=${VLLM_API_KEY}
PDIR=/recipe_cache/batchtest; BATCHED="${1:-1}"
H(){ curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $AKEY" http://$API/health 2>/dev/null; }
echo "=== no-MTP bs=1 serve, HPU_MOE_FUSED_BATCHED=$BATCHED (T==1 single-recipe MoE) ==="
cd "$HERE" && MODEL_ENV_EXTRA="-e HPU_MOE_FUSED_BATCHED=$BATCHED -e HPU_PROFILE_DECODE=1 -e HPU_PROFILE_DIR=$PDIR -e HPU_PROFILE_N=15 -e HPU_STEP_TIMER=1 -e HPU_STEP_TIMER_N=50" ./containers.sh on glm52-b1 2>&1 | tail -1
for i in $(seq 300); do [ "$(H)" = "200" ] && { echo "healthy ~$((i*10))s"; break; }
  docker ps -a --format '{{.Names}}\t{{.Status}}'|awk -F'\t' '$1=="vllm-glm52-b1"{print $2}'|grep -qiE 'Exited'&&{ echo DIED;docker logs vllm-glm52-b1 2>&1|grep -iE 'error|batched|fused'|tail -15;exit 1;}; sleep 10; done
[ "$(H)" = "200" ] || { echo NOT-HEALTHY; exit 1; }
docker exec vllm-glm52-b1 mkdir -p $PDIR 2>/dev/null
[ "$BATCHED" = "1" ] && docker logs vllm-glm52-b1 2>&1|grep -iE 'BATCHED-K|fused_moe_batched|batched op'|head -2
echo "  France: $(curl -s "http://$API/v1/completions" -H "Authorization: Bearer $AKEY" -H 'Content-Type: application/json' -d '{"model":"glm52","prompt":"The capital of France is","max_tokens":16,"temperature":0}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["choices"][0]["text"])' 2>/dev/null)"
for w in $(seq 1 8); do curl -s -o /dev/null -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' -d "{\"model\":\"glm52\",\"prompt\":\"warm $w\",\"max_tokens\":60,\"temperature\":0,\"ignore_eos\":true}"; done
docker exec vllm-glm52-b1 touch $PDIR/START
curl -s -o /dev/null -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' -d '{"model":"glm52","prompt":"Write a long essay:","max_tokens":120,"temperature":0,"ignore_eos":true}'
sleep 6
for m in 1 2 3; do t0=$(date +%s.%3N); r=$(curl -s "http://$API/v1/completions" -H "Authorization: Bearer $AKEY" -H 'Content-Type: application/json' -d '{"model":"glm52","prompt":"Write a long detailed essay about systems:","max_tokens":200,"temperature":0,"ignore_eos":true}'); t1=$(date +%s.%3N); nt=$(echo "$r"|python3 -c 'import sys,json;print(json.load(sys.stdin)["usage"]["completion_tokens"])' 2>/dev/null||echo 0); echo "  m$m: $(python3 -c "print(round($nt/($t1-$t0),2))" 2>/dev/null) tok/s"; done
docker logs vllm-glm52-b1 2>&1|grep -E '\[step-timer\]'|tail -1
TRACE=$(docker exec vllm-glm52-b1 bash -c "ls -t $PDIR/*.json 2>/dev/null | head -1")
docker exec vllm-glm52-b1 python3 -c "
import json,collections,sys
try: d=json.load(open('$TRACE'))
except Exception as e: print('NO TRACE:',e); sys.exit(0)
ev=d.get('traceEvents',[]) if isinstance(d,dict) else d
dev=collections.defaultdict(lambda:[0.0,0]); tot=0.0
for e in ev:
    if not isinstance(e,dict) or e.get('ph')!='X': continue
    c=str(e.get('cat','')).lower()
    if any(k in c for k in ('kernel','hpu','gpu','device')) and 'runtime' not in c:
        nm=e.get('name','?'); dev[nm][0]+=e.get('dur',0) or 0; dev[nm][1]+=1; tot+=e.get('dur',0) or 0
print(f'BATCHED=$BATCHED total {tot/1000:.0f}ms/15')
for nm,(us,n) in sorted(dev.items(),key=lambda x:-x[1][0])[:6]: print(f'{us/1000:8.1f} {100*us/tot if tot else 0:5.1f}% {n:7d} {nm[:48]}')
" 2>&1 | head -10
echo "BATCHTEST_DONE_$BATCHED"
