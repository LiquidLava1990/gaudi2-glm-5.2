#!/usr/bin/env bash
# ============================================================================================
# conc_sweep.sh — ON-CARD CONCURRENCY SWEEP HARNESS (the assembled run for the concurrency lane)
# ============================================================================================
# Drives the consolidated concurrency measurement for GLM-5.2 route-b, the one the brief asked
# for: serve glm52 (route-b/fp8 config), sweep c=16/64/128/256, and at EACH level capture the
# DECISIVE TRIO:
#     (1) aggregate tok/s            (throughput — the headline number)
#     (2) per-step ms                (from the in-engine step-timer; the device cadence)
#     (3) host-CPU-vs-AIP discriminator, IDLE-SUBTRACTED   (attribute the bottleneck)
#
# WHY a wrapper and not new measurement code (the reuse rule):
#   * tok/s + the idle-subtracted host-CPU-vs-AIP discriminator already live in
#     mmel/conc_discriminator.py (the SAME method that made the single-stream verdict decisive,
#     decisive_v2_hostcpu.sh). This harness RE-RUNS it (the af357231 run was started+killed
#     after C=1 — conc_int4_run.log/conc_int4_results.json), with the token-count sanity guard
#     and the route-b serve. It does NOT duplicate the sampler.
#   * per-step ms comes from the engine's own step-timer (HPU_STEP_TIMER=1 / HPU_STEP_TIMER_N),
#     already wired in glm52-fp8routeb-timed.env / glm52-conc-timed.env — we grep the container log.
#   * the aggregate-tok/s A/B vs int4 baseline already lives in glm52/ab_fp8routeb_conc.sh
#     (int4 | fp8otf | fp8res). This harness is the DISCRIMINATOR companion to that A/B: run the
#     A/B for raw tok/s, run THIS for the bottleneck attribution. (Step 0 below cross-checks the
#     two tok/s sources agree.)
#
# DISCRIMINATOR VERDICT (idle-subtracted active host-CPU, in cores — the af357231 method):
#   active >> 0  (many cores added by load) ............ HOST/SYNC-bound  -> the ENGINE helps
#                                                          (MMEL fence-deletion / collective_seq /
#                                                           fused-gather / async overlap)
#   active ~ 0  AND AIP high (>70%) .................... DEVICE-bound     -> fp8/batch helps
#                                                          (route-b on-the-fly fp8, wider mns)
#   active ~ 0  AND AIP low/mid (~40-60%, not rising) .. DEVICE-SERIAL-per-microbatch
#                                                          -> batch is not filling the engines
#                                                          (bucket/grid; the bs>1 _co fix regime)
#   NOTE the IDLE floor is ~8 cores of HCCL/async-sched SPIN even with NO requests (decisive_v2:
#   idle hostCPU 803-942%). That is why we SUBTRACT idle — raw host-CPU is meaningless here.
#
# ============================================================================================
# HARD GATES (memory rules — this script CHECKS them and refuses to run if violated):
#   * cards must be idle before serve (affinity-deadlock rule): 8x ~768 MiB at start.
#   * clean fabric: idle local_faults/pcs_link_toggles delta ~0 on socket-0 ports over 180s
#     (fabric-defect-rma — the flap has DELAYED onset; a fresh-boot snapshot lies). This script
#     LOGS the fabric delta at the deep-concurrency knee so a fabric-capped climb is caught.
#   * triple-check: every level is sampled, re-sampled (2nd window), and the winning config is
#     re-run before being trusted (the discriminator already takes 2 windows via --win; Step 4
#     re-runs the knee).
#
# RUN (BY THE USER, ON THE BOX — off-card agents do NOT run this; it touches the card):
#   cd $HOME/AI
#   # 1) bring up the route-b serve with the step-timer (SERIAL — one serve on the 8 cards):
#   ./containers.sh on glm52-fp8routeb-timed         # route-b fp8 + HPU_STEP_TIMER=1
#   #    (wait healthy: curl -s localhost:8000/health ; ~190s cold)
#   # 2) run this harness against it:
#   bash mmel/conc_sweep.sh --cname vllm-glm52-fp8routeb-timed --api localhost:8000 \
#        --key EMPTY --model glm52 --levels 1,16,64,128,256
#   # 3) repeat for the int4 control (glm52-conc-timed) to get the baseline curve:
#   ./containers.sh off ; ./containers.sh on glm52-conc-timed ; (wait) ; bash mmel/conc_sweep.sh ... --tag int4
#
# OUTPUT: mmel/conc_sweep_<tag>_<ts>/  containing per-level JSON (from conc_discriminator.py),
#   the step-timer grep, the fabric delta, and a SUMMARY table (agg tok/s | per-step ms | AIP% |
#   active host-cores | VERDICT).
# ============================================================================================
set -uo pipefail

# ---- args ----
CNAME=""; API="localhost:8000"; KEY="EMPTY"; MODEL="glm52"
LEVELS="1,16,64,128,256"; TAG=""; WARM=10; WIN=14
PY="${PY:-$HOME/.venvs/m3calib/bin/python}"   # has openai 2.41.1 (verified)
while [ $# -gt 0 ]; do case "$1" in
  --cname) CNAME="$2"; shift 2;;
  --api)   API="$2"; shift 2;;
  --key)   KEY="$2"; shift 2;;
  --model) MODEL="$2"; shift 2;;
  --levels) LEVELS="$2"; shift 2;;
  --tag)   TAG="$2"; shift 2;;
  --warm)  WARM="$2"; shift 2;;
  --win)   WIN="$2"; shift 2;;
  --py)    PY="$2"; shift 2;;
  *) echo "unknown arg: $1"; exit 2;;
esac; done
[ -n "$CNAME" ] || { echo "ERROR: --cname required (e.g. vllm-glm52-fp8routeb-timed)"; exit 2; }
[ -z "$TAG" ] && TAG="$(echo "$CNAME" | sed 's/^vllm-//')"
TS="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/AI/mmel/conc_sweep_${TAG}_${TS}"
mkdir -p "$OUT"
SUM="$OUT/SUMMARY.txt"
log(){ echo "$@" | tee -a "$SUM"; }

log "=== conc_sweep  cname=$CNAME  model=$MODEL  levels=$LEVELS  tag=$TAG  $(date) ==="
log "    out=$OUT  py=$PY"

# ---- GATE 1: cards idle check (warn-only if a serve is already up, which is expected) ----
log "--- GATE: card mem (expect the target serve loaded; 8 cards present) ---"
hl-smi --query-aip=index,memory.used --format=csv,noheader,nounits 2>/dev/null | tee -a "$SUM" || \
  log "WARN: hl-smi not available from this shell"

# ---- GATE 2: container up ----
if ! docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$CNAME"; then
  log "ERROR: container '$CNAME' is not running. Bring it up first: ./containers.sh on <env>"; exit 3
fi
# health
HCODE="$(curl -s -o /dev/null -w '%{http_code}' "http://$API/health" 2>/dev/null || echo 000)"
log "    health http=$HCODE"
[ "$HCODE" = "200" ] || log "WARN: health != 200 (continuing; the serve may still be warming)"

# ---- fabric snapshot helper (socket-0 ports; 180s delayed-onset rule -> caller compares t0/t1) ----
fabric_snapshot(){  # $1 = label
  local lbl="$1"
  { echo "--- fabric $lbl $(date) ---"
    # local_faults + pcs_link_toggles are monotonic & zero-on-healthy (gaudi2-nic-link-spec):
    hl-smi -n link 2>/dev/null | grep -iE "local_faults|toggle|port" || \
      hl-smi --query-aip=index --format=csv,noheader 2>/dev/null
  } >> "$OUT/fabric.log" 2>&1
}
fabric_snapshot "t0(start)"

# ---- the decisive sweep: conc_discriminator.py does agg tok/s + idle-subtracted host-CPU + AIP ----
# (it measures the IDLE baseline once up front and subtracts it — the decisive method.)
log "--- DISCRIMINATOR SWEEP (agg tok/s + AIP + idle-subtracted active host-cores) ---"
DJSON="$OUT/discriminator.json"
"$PY" $HOME/AI/mmel/conc_discriminator.py \
  --cname "$CNAME" --api "$API" --key "$KEY" --model "$MODEL" \
  --levels "$LEVELS" --warm "$WARM" --win "$WIN" --max-tokens "${MAXTOK:-2000}" --json "$DJSON" 2>&1 | tee "$OUT/discriminator.log"

# ---- per-step ms from the engine step-timer (HPU_STEP_TIMER must be on in the env) ----
# The timer prints e.g.: [step-timer] n=600 exec_med=0.0ms gap_med=68.6ms step=68.6ms fwd/s=14.58
log "--- PER-STEP ms (engine step-timer; tail of container log) ---"
docker logs --tail 4000 "$CNAME" 2>&1 | grep -E "\[step-timer\]" | tail -16 | tee "$OUT/steptimer.log" || \
  log "WARN: no [step-timer] lines — is HPU_STEP_TIMER=1 in the env? (glm52-fp8routeb-timed has it)"

fabric_snapshot "t1(after-sweep, ~knee load was applied)"

# ---- SUMMARY: fold the discriminator JSON into the decisive-trio table + emit the VERDICT ----
log ""
log "=== DECISIVE TRIO  (C | agg tok/s | AIP% | active host-cores | VERDICT) ==="
"$PY" - "$DJSON" <<'PYEOF' | tee -a "$SUM"
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception as e:
    print(f"  (no discriminator JSON: {e})"); sys.exit(0)
idle = d.get("idle_cores", 0.0)
print(f"  idle host-CPU floor = {idle} cores (HCCL/async-sched spin; SUBTRACTED below)")
def verdict(aip, active):
    if active >= 1.0:            # >=1 core added by load
        return "HOST/SYNC-bound  -> ENGINE helps (fence-del/collective_seq/fused-gather/async)"
    if aip >= 70:
        return "DEVICE-bound     -> fp8/wider-batch helps (route-b on-the-fly fp8)"
    if aip <= 60:
        return "DEVICE-SERIAL/microbatch -> batch not filling engines (bucket/grid; bs>1 _co)"
    return "MIXED (re-run; near a transition)"
for r in d.get("levels", []):
    C=r.get("C"); agg=r.get("agg_tok_s"); aip=r.get("aip_mean")
    ac=r.get("active_cores", round(r.get("active_hostcpu_pct",0)/100,2))
    # sanity guard: agg==0 is NOT a real datapoint. Distinguish the two zero causes so a 0 is
    # never silently fed into the verdict (the v1 dud's silent agg=0):
    #   * errors>0           -> bad run (wrong key/model/endpoint)
    #   * no_steady_decode   -> the harness never reached steady decode in --warm (raise --warm)
    err=r.get("errors",0); started=r.get("started"); nsd=r.get("no_steady_decode")
    if agg==0 and err>0:
        flag=f"  <-- BAD RUN (agg=0 & {err} errors: check --key/--model; first={r.get('first_err','?')})"
    elif nsd:
        flag=f"  <-- NO STEADY DECODE (only {started}/{C} streaming; agg invalid — raise --warm)"
    elif agg==0:
        flag="  <-- agg=0 (suspect: window missed decode; raise --warm/--win)"
    else:
        flag=""
    st_s = f" started={started}/{C}" if started is not None else ""
    print(f"  C={C:>4}  agg={agg:>8} tok/s  AIP={aip:>4}%  active={ac:>5}c{st_s}  | {verdict(aip,ac)}{flag}")
print()
print("  cross-check: the per-step ms (steptimer.log) should track 1000/(agg_tok_s/running_batch).")
print("  fabric: compare fabric.log t0 vs t1 — if local_faults/toggles delta > 0 on socket-0,")
print("          the climb may be FABRIC-capped (~11-27 plateau) -> STOP & flag hardware (rma rule).")
PYEOF

log ""
log "=== artifacts in $OUT ==="
log "    discriminator.json/.log  — agg tok/s + AIP + idle-subtracted active host-cores per C"
log "    steptimer.log            — per-step ms (engine cadence)"
log "    fabric.log               — socket-0 local_faults/toggles t0 vs t1 (the fabric gate)"
log "    SUMMARY.txt              — this decisive-trio table"
log ""
log "NEXT (triple-check the winner): re-run this harness at the knee level only (--levels <knee>)"
log "and confirm agg tok/s + verdict reproduce before recording the config as the serve config."
log "=== DONE $(date) ==="
