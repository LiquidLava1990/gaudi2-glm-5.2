#!/bin/bash
# LEAK-MAP for the BANKED MTP serve (glm52-mtp-bsgt1, NO async, NO HPU_ASYNC_SPEC, verify-mode OFF).
# Profiles the 137ms/step decode: device-op table (the fix spot) + a CPU-side d2h/memcpy/sync parse
# (to catch the rejection-sampler .cpu() host sync that the device-only table misses).
# arg1 = model key (default glm52-mtp-bsgt1). Persistent (glm52/), survives /tmp cleanup.
set -uo pipefail
HERE=$HOME/AI; API=<SERVER_IP>:8000; AKEY=${VLLM_API_KEY}
KEY="${1:-glm52-mtp-bsgt1}"; NM="vllm-$KEY"; PDIR=/recipe_cache/leakmap_mtp
H(){ curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $AKEY" http://$API/health 2>/dev/null; }
echo "=== LEAK-MAP-MTP serve: $KEY + Kineto(CPU+HPU) profiler (NO async; banked verify-OFF path) ==="
cd "$HERE" && MODEL_ENV_EXTRA="-e HPU_PROFILE_DECODE=1 -e HPU_PROFILE_DIR=$PDIR -e HPU_PROFILE_N=20 -e HPU_STEP_TIMER=1 -e HPU_STEP_TIMER_N=50" ./containers.sh on "$KEY" 2>&1 | tail -1
for i in $(seq 360); do [ "$(H)" = "200" ] && { echo "healthy ~$((i*10))s"; break; }
  docker ps -a --format '{{.Names}}\t{{.Status}}'|awk -F'\t' -v n="$NM" '$1==n{print $2}'|grep -qiE 'Exited'&&{ echo DIED;docker logs "$NM" 2>&1|tail -30;exit 1;}; sleep 10; done
[ "$(H)" = "200" ] || { echo NOT-HEALTHY; docker logs "$NM" 2>&1|tail -15; exit 1; }
docker exec "$NM" mkdir -p $PDIR 2>/dev/null
echo "-- ENGAGE: fused_moe op loaded? capture-safe? --"
docker logs "$NM" 2>&1|grep -iE 'loaded single-recipe fused_moe|fused_moe captured.*WITHOUT|capture-safe|ROUTED_BSGT1|KBUCKET|x_buf='|tail -6
echo "=== warm 10, trigger Kineto, capture 20 steps (one long decode) ==="
for w in $(seq 1 10); do curl -s -o /dev/null -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' -d "{\"model\":\"glm52\",\"prompt\":\"warm $w\",\"max_tokens\":60,\"temperature\":0,\"ignore_eos\":true}"; done
docker exec "$NM" touch $PDIR/START
curl -s -o /dev/null -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' -d '{"model":"glm52","prompt":"Write a long detailed essay about the history of computing:","max_tokens":160,"temperature":0,"ignore_eos":true}'
sleep 10
echo "=== ENGAGE coherence (France byte-exact) + cadence + accept ==="
echo "  France: $(curl -s "http://$API/v1/completions" -H "Authorization: Bearer $AKEY" -H 'Content-Type: application/json' -d '{"model":"glm52","prompt":"The capital of France is","max_tokens":14,"temperature":0}' | python3 -c 'import sys,json;print(repr(json.load(sys.stdin)["choices"][0]["text"]))' 2>/dev/null)"
docker logs "$NM" 2>&1|grep -E '\[step-timer\]'|tail -1
docker logs "$NM" 2>&1|grep -iE 'acceptance length'|tail -1
TRACE=$(docker exec "$NM" bash -c "ls -t $PDIR/*.json 2>/dev/null | head -1")
echo "trace: $TRACE"
echo "=== PARSE: device ops + CPU-side d2h/memcpy/sync (rejection-sampler host-sync hunt) ==="
docker exec "$NM" python3 -c "
import json,collections,sys,re
try: d=json.load(open('$TRACE'))
except Exception as e: print('NO TRACE:',e); sys.exit(0)
ev=d.get('traceEvents',[]) if isinstance(d,dict) else d
dev=collections.defaultdict(lambda:[0.0,0]); cpu=collections.defaultdict(lambda:[0.0,0])
sync=collections.defaultdict(lambda:[0.0,0]); devtot=0.0; cputot=0.0
NSTEP=20.0
for e in ev:
    if not isinstance(e,dict) or e.get('ph')!='X': continue
    nm=e.get('name','?'); cat=str(e.get('cat','')).lower(); dur=e.get('dur',0) or 0
    isdev=any(k in cat for k in ('kernel','hpu','gpu','device')) and 'runtime' not in cat
    if isdev:
        dev[nm][0]+=dur; dev[nm][1]+=1; devtot+=dur
    else:
        cpu[nm][0]+=dur; cpu[nm][1]+=1; cputot+=dur
    # host-sync hunt across ALL cats: copies, memcpy, d2h, synchronize, item/tolist/cpu
    low=nm.lower()
    if any(k in low for k in ('memcpy','dtoh','d2h','_to_copy','copy_','synchronize','tolist','aten::item','aten::_local_scalar','.cpu','wait','htod','h2d')):
        sync[nm][0]+=dur; sync[nm][1]+=1
print(f'=== DEVICE ops: total {devtot/1000:.1f}ms / {NSTEP:.0f} steps = {devtot/1000/NSTEP:.1f} ms/step ===')
print(f'{\"ms\":>9} {\"ms/step\":>8} {\"%\":>6} {\"calls\":>7} {\"c/step\":>7}  op')
for nm,(us,n) in sorted(dev.items(),key=lambda x:-x[1][0])[:18]:
    print(f'{us/1000:9.1f} {us/1000/NSTEP:8.2f} {100*us/devtot if devtot else 0:5.1f}% {n:7d} {n/NSTEP:7.1f}  {nm[:54]}')
print(f'=== CPU-side ops: total {cputot/1000:.1f}ms / {NSTEP:.0f} steps = {cputot/1000/NSTEP:.1f} ms/step (host work; overlaps device under async) ===')
print(f'{\"ms\":>9} {\"ms/step\":>8} {\"%\":>6} {\"calls\":>7} {\"c/step\":>7}  op')
for nm,(us,n) in sorted(cpu.items(),key=lambda x:-x[1][0])[:18]:
    print(f'{us/1000:9.1f} {us/1000/NSTEP:8.2f} {100*us/cputot if cputot else 0:5.1f}% {n:7d} {n/NSTEP:7.1f}  {nm[:54]}')
print('=== HOST-SYNC HUNT (copies / memcpy / d2h / synchronize / item / tolist — the .cpu() sampler tax) ===')
print(f'{\"ms\":>9} {\"ms/step\":>8} {\"calls\":>7} {\"c/step\":>7}  op')
for nm,(us,n) in sorted(sync.items(),key=lambda x:-x[1][0])[:20]:
    print(f'{us/1000:9.1f} {us/1000/NSTEP:8.2f} {n:7d} {n/NSTEP:7.1f}  {nm[:58]}')
" 2>&1 | head -80
echo "LEAKMAP_MTP_DONE"
