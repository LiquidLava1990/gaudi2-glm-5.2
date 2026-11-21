#!/bin/bash
# DECISIVE-v2: interpret the run-1 finding (AIP 26%, host CPU ~14 cores). Resolve whether
# the host CPU is GENUINE decode dispatch on the critical path (=> host-launch-bound,
# idle-analysis right, chaining helps) or SPIN/poll off the path (=> device-serial, L6 right).
#
# Discriminators added vs run-1:
#   A. step-timer gap_med (rock-solid cadence; was missing in run-1)
#   B. IDLE host-CPU (server up, NO requests) vs DECODE host-CPU. Genuine dispatch => decode>>idle.
#      Spin/poll (async-sched, HCCL progress) => idle already high, decode~idle.
#   C. per-worker CPU (one launcher pegged vs all 8 evenly busy)
#   D. AIP during decode (re-confirm)
# IN-CONTAINER vllm-gaudi:next, ONE container (glm52-b1timed). Churn-safe: verify 8x768
# before AND after (with a longer post-stop wait), STOP+report if wedged, NO reboot.
set -uo pipefail
API="<SERVER_IP>:8000"; AKEY="${VLLM_API_KEY}"
SERVED="glm52"; CNAME="vllm-glm52-b1timed"; HERE=$HOME/AI
OUT=$HOME/AI/mmel/decisive_v2_results.txt
: > "$OUT"; log(){ echo "$@" | tee -a "$OUT"; }
free8(){ [ "$(hl-smi --query-aip=memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = "8" ]; }

# Reusable instantaneous host-CPU sampler over the container's worker procs (host /proc).
# Args: duration_s label. Also samples AIP. Prints summary lines.
sample_cpu_aip() {
python3 - "$CNAME" "$1" "$2" <<'PYS'
import subprocess,time,sys,os,statistics as st
cname,dur,label=sys.argv[1],float(sys.argv[2]),sys.argv[3]
HZ=os.sysconf('SC_CLK_TCK')
def aip():
    try:
        o=subprocess.run(["hl-smi","--query-aip=index,utilization.aip","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=5).stdout
        return [float(l.split(',')[1]) for l in o.splitlines() if ',' in l]
    except Exception: return []
def wpids():
    try:
        t=subprocess.run(["docker","top",cname,"-eo","pid,comm"],capture_output=True,text=True,timeout=10).stdout
    except Exception: return []
    return [ln.split(None,1)[0] for ln in t.splitlines()[1:] if len(ln.split(None,1))>=2 and any(k in ln.split(None,1)[1] for k in ('python','pt_main','VLLM','ray'))]
def ticks_per(pids):
    d={}
    for p in pids:
        try:
            with open(f'/proc/{p}/stat') as f: pr=f.read().split()
            d[p]=int(pr[13])+int(pr[14])
        except Exception: pass
    return d
pids=wpids()
prev=ticks_per(pids); tprev=time.time(); t0=time.time()
tot=[]; per={p:[] for p in pids}; aips=[]
while time.time()-t0<dur:
    time.sleep(0.25); a=aip(); cur=ticks_per(pids); now=time.time(); dt=now-tprev
    if dt>0:
        s=0
        for p in pids:
            if p in cur and p in prev:
                c=(cur[p]-prev[p])/HZ/dt*100; per[p].append(c); s+=c
        tot.append(s)
    prev=cur; tprev=now
    if a: aips.append(st.mean(a))
def m(x): return st.mean(x) if x else 0
print(f"  [{label}] AIP_mean={m(aips):.0f}%  hostCPU_total={m(tot):.0f}%(=cores*100)  med={st.median(tot) if tot else 0:.0f}%  n={len(tot)}")
# per-worker: report the top-CPU worker and the spread
pm=sorted(((p,m(v)) for p,v in per.items() if v), key=lambda x:-x[1])
if pm:
    print(f"  [{label}] per-worker CPU%%: top={pm[0][1]:.0f} (pid {pm[0][0]}), "
          f"others~={st.mean([v for _,v in pm[1:]]) if len(pm)>1 else 0:.0f}, n_workers={len(pm)}")
PYS
}

log "=== DECISIVE-v2 host-CPU interpretation  $(date) ==="
log "--- (0) verify 8x768 BEFORE ---"
hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | tee -a "$OUT"
free8 || { log "ABORT: cards not free. STOP."; exit 3; }

log "--- (1) start glm52-b1timed (step-timer ON) ---"
cd "$HERE" && ./containers.sh on glm52-b1timed 2>&1 | tee -a "$OUT"

log "--- (2) wait health ---"
ok=0
for i in $(seq 1 144); do
  c=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $AKEY" http://$API/health 2>/dev/null)
  [ "$c" = "200" ] && { ok=1; log "  health=200 ~$((i*5))s"; break; }
  docker ps --format '{{.Names}}'|grep -q "^$CNAME$" || { log "  CONTAINER DIED"; docker logs --tail 30 "$CNAME" 2>&1|tee -a "$OUT"; ok=-1; break; }
  sleep 5
done
[ "$ok" = "1" ] || { log "ABORT not healthy"; ./containers.sh off glm52-b1timed 2>&1|tee -a "$OUT"; sleep 25; hl-smi --query-aip=index,memory.used --format=csv,noheader|tee -a "$OUT"; exit 4; }

GEN(){ local p="$1" n="$2" t0 t1 body comp; t0=$(date +%s.%N)
  body=$(curl -s -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"prompt\":\"$p\",\"max_tokens\":$n,\"ignore_eos\":true,\"temperature\":0}")
  t1=$(date +%s.%N); comp=$(echo "$body"|$HOME/.venvs/m3calib/bin/python -c 'import sys,json;print(json.load(sys.stdin).get("usage",{}).get("completion_tokens","?"))' 2>/dev/null)
  log "  wall=$(echo "$t1-$t0"|bc)s comp_tok=$comp client_tok/s=$(echo "scale=2;$comp/($t1-$t0)"|bc 2>/dev/null)"; }

log "--- (3) WARM ---"
GEN "Count slowly from one:" 48
GEN "Write about databases:" 48

log "--- (B-IDLE) host-CPU with server UP but NO requests (5s) — the spin/poll baseline ---"
sample_cpu_aip 5 IDLE | tee -a "$OUT"

log "--- (B-DECODE) host-CPU DURING sustained decode (12s) + AIP + per-worker ---"
( GEN "Write an extremely long detailed technical essay about consensus algorithms and storage engines in great detail, never stopping:" 500 ) &
GP=$!
sleep 2
sample_cpu_aip 12 DECODE | tee -a "$OUT"
wait $GP 2>/dev/null

log "--- (A) step-timer gap_med (clean cadence) ---"
docker logs "$CNAME" 2>&1 | grep -E '\[step-timer\]' | tail -8 | sed 's/\x1b\[[0-9;]*m//g' | tee -a "$OUT"

log "--- TRIPLE-CHECK: 2nd decode window + idle re-check ---"
sample_cpu_aip 4 IDLE2 | tee -a "$OUT"
( GEN "Explain in extreme detail how a log-structured merge tree works step by step:" 400 ) & GP=$!
sleep 2; sample_cpu_aip 10 DECODE2 | tee -a "$OUT"; wait $GP 2>/dev/null
docker logs "$CNAME" 2>&1 | grep -E '\[step-timer\]' | tail -4 | sed 's/\x1b\[[0-9;]*m//g' | tee -a "$OUT"

log "--- (STOP) + verify clean release (longer wait) ---"
./containers.sh off glm52-b1timed 2>&1 | tee -a "$OUT"
for i in $(seq 1 24); do sleep 5; free8 && break; done
hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | tee -a "$OUT"
free8 && log "  CLEAN: 8x768." || log "  WARNING: not all freed — inspect, NO reboot."
log "=== DONE $(date) ==="
