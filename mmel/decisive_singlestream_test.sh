#!/bin/bash
# DECISIVE single-stream host-vs-device test — resolve idle-analysis (host-launch-serial,
# recoverable ~52ms) vs L6-profile (device-serial, fences overlap, ~0 recoverable) by
# MEASURING the LIVE serve with CO-TIMESTAMPED host-CPU + device-AIP sampling.
#
# The Kineto trace CANNOT resolve this (device HW window is on a separate clock, flushed
# at trace-end, zero host overlap — verified). The ONLY discriminator is: during the
# step's blocking GAP, is a host thread PEGGED (host-launch-bound) or is the host BLOCKED
# while the device computes (device-serial)?
#
#   VERDICT LOGIC:
#     AIP-util HIGH (>60%) + host worker CPU < ~1 core busy  => DEVICE-SERIAL (L6 right)
#     AIP-util LOW (~17%)  + host worker CPU PEGGED (~1 core) => HOST-LAUNCH (idle-anal right)
#     AIP-util LOW         + host worker CPU also LOW/blocked => device-serial STALL on its
#                                                                own dep chain / HBM (L6 right;
#                                                                NOT host-recoverable)
#
# IN-CONTAINER vllm-gaudi:next, ONE container (glm52-b1 stock, no-MTP, --max-num-seqs 1).
# Card-churn safety: verify 8x768 before starting; stop+report if wedged; NO reboot.
set -uo pipefail
API="<SERVER_IP>:8000"; AKEY="${VLLM_API_KEY}"
SERVED="glm52"; CNAME="vllm-glm52-b1"
HERE=$HOME/AI
OUT=$HOME/AI/mmel/decisive_results.txt
: > "$OUT"
log(){ echo "$@" | tee -a "$OUT"; }

free8(){ [ "$(hl-smi --query-aip=memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = "8" ]; }

log "=== DECISIVE single-stream test  $(date) ==="
log "--- (0) verify all 8 cards free (768 MiB) BEFORE start ---"
hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | tee -a "$OUT"
if ! free8; then log "ABORT: cards not all 768 MiB free (churn safety). STOP."; exit 3; fi

log "--- (1) start stock glm52-b1 (no-MTP single-stream); SKIP_WARMUP is on, recipes cached ---"
cd "$HERE" && ./containers.sh on glm52-b1 2>&1 | tee -a "$OUT"

log "--- (2) wait for health (up to ~12 min; cached recipes => fast) ---"
ok=0
for i in $(seq 1 144); do
  code=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $AKEY" http://$API/health 2>/dev/null)
  if [ "$code" = "200" ]; then ok=1; log "  health=200 after ~$((i*5))s"; break; fi
  # bail early if the container died
  if ! docker ps --format '{{.Names}}' | grep -q "^$CNAME$"; then
     log "  CONTAINER EXITED during load -- tail:"; docker logs --tail 40 "$CNAME" 2>&1 | tee -a "$OUT"; ok=-1; break
  fi
  sleep 5
done
if [ "$ok" != "1" ]; then
  log "ABORT: server not healthy. Stopping container, verifying card release."
  ./containers.sh off glm52-b1 2>&1 | tee -a "$OUT"; sleep 8
  hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | tee -a "$OUT"
  exit 4
fi

GEN(){ # prompt n -> server completion tok/s (warm)
  local p="$1" n="$2" t0 t1 body comp
  t0=$(date +%s.%N)
  body=$(curl -s -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"prompt\":\"$p\",\"max_tokens\":$n,\"ignore_eos\":true,\"temperature\":0}")
  t1=$(date +%s.%N)
  comp=$(echo "$body" | $HOME/.venvs/m3calib/bin/python -c 'import sys,json;d=json.load(sys.stdin);print(d.get("usage",{}).get("completion_tokens","?"))' 2>/dev/null)
  log "  wall=$(echo "$t1 - $t0"|bc)s comp_tok=$comp client_tok/s=$(echo "scale=2; $comp/($t1-$t0)"|bc 2>/dev/null)"
}

log "--- (3) WARM the decode buckets ---"
GEN "Count slowly from one:" 64
GEN "Write about distributed databases:" 64

log "--- (4) BASELINE step-timer (rock-solid engine cadence) — capture gap_med from logs ---"
# fire a long generation; step-timer prints every N=50 steps to container stderr
( GEN "Write an extremely long detailed technical essay about consensus algorithms, storage engines, and networking, in great detail:" 400 ) &
GENPID=$!

log "--- (5) DECISIVE CO-SAMPLE: AIP-util + INSTANTANEOUS host-CPU during sustained decode ---"
# Sample device AIP util (all 8 cards) AND the INSTANTANEOUS CPU of the vLLM worker procs
# (from /proc/<pid>/stat tick deltas — NOT docker-top lifetime-avg), SIMULTANEOUSLY.
# This is the discriminator: during the blocking gap, is a launch thread PEGGED (host-bound)
# or BLOCKED while the device computes (device-serial)?
sleep 2   # let decode get going
python3 - "$CNAME" >> "$OUT" 2>&1 <<'PYSAMPLE'
import subprocess, time, sys, os, glob, statistics as st
cname=sys.argv[1]
HZ=os.sysconf('SC_CLK_TCK')

def aip_util():
    try:
        out=subprocess.run(["hl-smi","--query-aip=index,utilization.aip","--format=csv,noheader,nounits"],
                           capture_output=True,text=True,timeout=5).stdout
        return [float(l.split(',')[1]) for l in out.splitlines() if ',' in l]
    except Exception: return []

# Worker PIDs: container's processes are visible on the host kernel. Get them from docker top
# (host-namespace PIDs), then read /proc/<pid>/stat directly for instantaneous CPU.
def worker_pids():
    try:
        top=subprocess.run(["docker","top",cname,"-eo","pid,comm"],capture_output=True,text=True,timeout=10).stdout
    except Exception: return []
    pids=[]
    for ln in top.splitlines()[1:]:
        f=ln.split(None,1)
        if len(f)>=2 and any(k in f[1] for k in ('python','pt_main','VLLM','ray')):
            pids.append(f[0])
    return pids

def ticks(pids):
    # sum utime+stime across pids AND all their threads (task/) — captures the lazy+SCAL threads
    tot=0; alive=0
    for p in pids:
        try:
            with open(f'/proc/{p}/stat') as fh: parts=fh.read().split()
            tot+=int(parts[13])+int(parts[14]); alive+=1
        except Exception: pass
    return tot, alive

pids=worker_pids()
print(f"  [info] {len(pids)} vLLM worker procs (host PIDs): {pids[:10]}{'...' if len(pids)>10 else ''}")
aips=[]; per0=[]; cpus=[]
prev,_=ticks(pids); tprev=time.time()
t0=time.time()
while time.time()-t0 < 14:
    time.sleep(0.25)
    a=aip_util()
    cur,alive=ticks(pids); now=time.time()
    dt=now-tprev
    if dt>0 and prev is not None:
        # %CPU summed across all worker procs, in units of "cores" (100% = 1 core)
        cpu_cores=(cur-prev)/HZ/dt*100.0
        cpus.append(cpu_cores)
    prev=cur; tprev=now
    if a: aips.append(st.mean(a)); per0.append(a[0])

def s(x): return f"mean={st.mean(x):.1f} med={st.median(x):.1f} max={max(x):.1f} min={min(x):.1f} n={len(x)}" if x else "NO DATA"
ncore=int(subprocess.run(["nproc"],capture_output=True,text=True).stdout.strip())
print(f"  [DECISIVE] AIP-util %% (mean across 8 cards): {s(aips)}")
print(f"  [DECISIVE] AIP-util %% (card0 only):          {s(per0)}")
print(f"  [DECISIVE] host worker CPU (SUM all procs+threads, 100%%=ONE core busy): {s(cpus)}")
print(f"  [DECISIVE] host has {ncore} cores. If host-launch-bound, expect ~1 core (~100%%) PEGGED on the launch thread.")
ma=st.mean(aips) if aips else 0; mc=st.mean(cpus) if cpus else 0
print(f"  [VERDICT-HINT] AIP_mean={ma:.0f}%  hostWorkerCPU_mean={mc:.0f}%(=cores*100)")
if ma>55:
    print("  [VERDICT-HINT] => AIP HIGH: device busy through the step => DEVICE-BOUND (L6 right)")
elif mc>=85:
    print("  [VERDICT-HINT] => AIP low + a host thread PEGGED (~1 core) => HOST-LAUNCH-bound (idle-analysis right): chaining should help")
else:
    print("  [VERDICT-HINT] => AIP low + host NOT pegged (blocked on device) => device-serial STALL on its own dep-chain/HBM (L6 right; chaining ~0)")
PYSAMPLE

wait $GENPID 2>/dev/null

log "--- (6) step-timer cadence from container logs (last 8 windows) ---"
docker logs "$CNAME" 2>&1 | grep -E '\[step-timer\]' | tail -8 | tee -a "$OUT"

log "--- (7) TRIPLE-CHECK: re-run a fresh long gen + step-timer ---"
GEN "Explain in extreme detail how a log-structured merge tree works, with every step:" 300
docker logs "$CNAME" 2>&1 | grep -E '\[step-timer\]' | tail -4 | tee -a "$OUT"

log "--- (8) stop container, VERIFY clean card release (churn safety) ---"
./containers.sh off glm52-b1 2>&1 | tee -a "$OUT"
sleep 10
hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | tee -a "$OUT"
if free8; then log "  CLEAN: all 8 cards back to 768 MiB."; else log "  WARNING: cards NOT all freed -- inspect (do NOT reboot, report)."; fi
log "=== DONE  $(date) ==="
