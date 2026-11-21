#!/usr/bin/env bash
# Demonstrate kernel consolidation: monolithic MoE op vs the 8,150-kernel / 233ms baseline @ c32.
set -uo pipefail
cd $HOME/AI
CN=vllm-glm52-mono-prof; PDIR=/mnt/data1/recipe_cache/glm_mono_prof
api=<SERVER_IP>:8000; KEY=${VLLM_API_KEY}
echo "=== 1. coherence (monolithic byte-exact?) ==="
curl -s -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"glm52","prompt":"The capital of France is","max_tokens":20,"temperature":0}' \
  http://$api/v1/completions | python3 -c "import sys,json; print('   ', repr(json.load(sys.stdin)['choices'][0]['text']))" 2>&1
echo "=== 2. warm c32 (compile monolithic recipes under SKIP_WARMUP) ==="
python3 mmel/conc_mtp_driver.py --conc 32 --secs 50 --warmup 50 >/dev/null 2>&1
echo "=== 3. arm START + capture 40 fwds @ c32 ==="
touch "$PDIR/START"
python3 mmel/conc_mtp_driver.py --conc 32 --secs 45 --warmup 2 >/dev/null 2>&1
sleep 3
echo "=== 4. profiler export ==="
docker logs "$CN" 2>&1 | grep -iE 'decode-prof.*(STARTED|OPS.JSON written|forwards profiled)' | tail -3
echo "=== 5. KERNEL COUNT vs baseline (8,150 fused_kernel_bf16; 14,201 total) ==="
python3 -c "
import json,re,os
f='$PDIR/ops.json'
if not os.path.exists(f) or os.path.getsize(f)==0: print('   no ops.json'); exit()
d=json.load(open(f)); N=float(d.get('forwards',40)); rows=d['ops']
def cnt(r): return float(r.get('count') or 0)
host_kw=('synchronizeEvent','enqueueWithExternal','eventRecord','streamWaitEvent','synchronizeAllStreams','memcpyAsync','allocateDeviceMemory','hlthunk','compileGraph','profiling','recipeHandle','getRecipeDebugInfo','getDeviceId')
comp=sum(cnt(r) for r in rows if not any(k in r.get('name','') for k in host_kw))
fk=sum(cnt(r) for r in rows if 'fused_kernel' in r.get('name','') and 'bf16' in r.get('name',''))
enq=sum(cnt(r) for r in rows if 'enqueueWithExternalEventsExt' in r.get('name',''))
print(f'   compute kernels/fwd = {comp/N:.0f}   (baseline 14,201)')
print(f'   fused_kernel_bf16/fwd = {fk/N:.0f}   (baseline 8,150)')
print(f'   recipe enqueues/fwd  = {enq/N:.0f}   (baseline 1,397)')
"
echo "=== 6. STEP-TIMER @ c32 (vs baseline rank0 233ms / workers 143+gap89) ==="
docker logs "$CN" 2>&1 | grep step-timer | tail -3
