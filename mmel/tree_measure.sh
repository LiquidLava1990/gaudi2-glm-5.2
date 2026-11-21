#!/bin/bash
# ==================================================================================================
# tree_measure.sh -- ON-CARD measure + KNEE PROBE for the SHARED-TREE parallel verify (single-stream
# Lever #5, the x-accept lever) on the GLM-5.2 NATIVE fp8-MTP head.  env = glm52-mtp-tree.
#
# WHAT IT DOES (churn-safe, mirrors ab_arm.sh's proven guard skeleton):
#   (pre) LOUD guard: the tree proposer .py is mounted (else abort -- a missing proposer would silently
#         replay the stock depth-3 chain and the whole measure would be a lie). 8x768 free BEFORE.
#   (0)   MANDATORY recipe-cache wipe for glm52-mtp-tree (the serve stale-guard ONLY watches
#         hpu-moe-ext/hpu-dsa-ext -- NOT the mounted proposer/runner .py; a stale recipe replays the old
#         graph and the tree code never runs on device). This is the documented stale-cache trap.
#   (1)   serve glm52-mtp-tree (containers.sh on => deadlock_guard + serialize + one-model-at-a-time).
#   (2)   wait health; scan the log for a tree assert / FATAL / MISMATCH (LOUD).
#   (3)   WARM (compile the bs<=48 tree-verify recipe at bs=1).
#   (a)   ACCEPT-LEN  via serve_accept_glm52.py --single   (GATE: > native 2.26 ; target ~2.85 CENTRAL).
#   (b)   TOK/S       via client_itl.py --n 256 --runs 3   (steady-state single-stream).
#   (c)   KNEE PROBE  T in {16,32,48,64}: re-serve the tree at HPU_TREE_BUDGET=T with the step-timer ON,
#         warm + a long decode, read the device per-step median -> the MME free-ride fill point T_fill
#         (picks the production budget 32 vs 45/48 -- HEAD_ACCEPT_MAX models the knee at 32; if step-time
#         is still FLAT at T=48 then T_fill>32 and 45/48 wins).
#   (d)   teardown + verify 8x768 (no reboot). Fabric local_faults/toggles snapshot t0 vs t1 (the flap
#         has DELAYED onset -- a fresh-boot snapshot lies; we compare start vs end like the conc wrappers).
#   BYTE-EXACT note: temperature 0 + ignore_eos => the tree's greedy output MUST match the bsgt1 baseline.
#         Compare text0 here against a bsgt1 run (PHASE 2 of tree_verify/ONCARD_MEASURE_PLAN.sh).
#
# THIS TOUCHES THE 8 GAUDI CARDS. Run ONLY on the box, at true idle, by the orchestrator. SERIAL.
#   cd $HOME/AI && bash mmel/tree_measure.sh
# (Optional: restrict the knee-probe T set:  KNEE_TS="32,48" bash mmel/tree_measure.sh)
# ==================================================================================================
set -uo pipefail

KEY="glm52-mtp-tree"
BASE="glm52-mtp-bsgt1"                                  # the native depth-3 chain A/B anchor (FYI)
API="<SERVER_IP>:8000"
AKEY="${VLLM_API_KEY}"
SERVED="glm52"
CNAME="vllm-$KEY"
HERE=$HOME/AI
PY="${PY:-$HOME/.venvs/m3calib/bin/python}"
ACCEPT="$HERE/glm52/serve_accept_glm52.py"
CLIENT="$HERE/glm52/client_itl.py"
RECIPE_CACHE="/mnt/data1/recipe_cache"                  # <- common.env (NOT data2; the ONCARD plan's data2 was wrong)
TREE_CACHE="$RECIPE_CACHE/$KEY"
# the tree proposer the env mounts; MUST exist or the serve silently falls back to the stock chain:
PROPOSER="$HERE/vllm-gaudi-patch/v1/spec_decode/hpu_eagle_tree.py"
KNEE_TS="${KNEE_TS:-16,32,48,64}"                       # the free-ride fill-point probe set
OUT="$HERE/mmel/tree_measure.out"
: > "$OUT"; log(){ echo "$@" | tee -a "$OUT"; }
free8(){ [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = "8" ]; }
fabric(){ # $1=label -> append socket-0 local_faults/toggles (delayed-onset: compare t0 vs t1)
  { echo "--- fabric $1 $(date) ---"
    hl-smi -n link 2>/dev/null | grep -iE "local_faults|toggle|port" || \
      hl-smi --query-aip=index --format=csv,noheader 2>/dev/null
  } >> "$HERE/mmel/tree_fabric.log" 2>&1; }

log "=== TREE-VERIFY on-card measure  key=$KEY  $(date) ==="

# ---- (pre) LOUD guards: proposer mounted + cards free -------------------------------------------
log "--- (pre) proposer-mounted guard ---"
if [ ! -f "$PROPOSER" ]; then
  log "ABORT: tree proposer NOT present: $PROPOSER"
  log "       (owned by the tree-integration lane a4e28854). Without it the env mounts a missing file and"
  log "       the serve would silently replay the STOCK depth-3 chain -> the measure would be a LIE. STOP."
  exit 2
fi
log "  OK proposer present: $PROPOSER"
log "  env in use: $HERE/models/$KEY.env"
grep -o 'HPU_TREE[^ ]*' "$HERE/models/$KEY.env" | sed 's/^/    /' | tee -a "$OUT"
grep -o 'num_speculative_tokens[^,}]*' "$HERE/models/$KEY.env" | sed 's/^/    /' | tee -a "$OUT"

log "--- (pre) verify 8x768 BEFORE ---"
hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | tee -a "$OUT"
free8 || { log "ABORT: cards not free BEFORE. STOP (no reboot)."; exit 3; }
: > "$HERE/mmel/tree_fabric.log"; fabric "t0(start)"

# ---- helpers -----------------------------------------------------------------------------------
wait_health(){ # $1 = name ; up to 16 min for cold load
  local ok=0 i c
  for i in $(seq 1 192); do
    c=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $AKEY" http://$API/health 2>/dev/null)
    [ "$c" = "200" ] && { ok=1; log "  health=200 ~$((i*5))s"; break; }
    docker ps --format '{{.Names}}'|grep -q "^$1$" || { log "  CONTAINER DIED"; docker logs --tail 60 "$1" 2>&1|sed 's/\x1b\[[0-9;]*m//g'|tee -a "$OUT"; ok=-1; break; }
    sleep 5
  done
  [ "$ok" = "1" ]
}
scan_tree_log(){ # LOUD-surface any tree assert/FATAL/mismatch in the server log
  log "--- tree/assert log scan ---"
  docker logs "$CNAME" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' \
    | grep -iE "HPU_TREE_VERIFY|tree|TREE|assert|FATAL|MISMATCH|num_speculative" | tail -30 | tee -a "$OUT" || true
}
GEN(){ local p="$1" n="$2" t0 t1 body comp txt
  t0=$(date +%s.%N)
  body=$(curl -s -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"prompt\":\"$p\",\"max_tokens\":$n,\"ignore_eos\":true,\"temperature\":0}")
  t1=$(date +%s.%N)
  comp=$(echo "$body"|$PY -c 'import sys,json;print(json.load(sys.stdin).get("usage",{}).get("completion_tokens","?"))' 2>/dev/null)
  txt=$(echo "$body"|$PY -c 'import sys,json;print(repr(json.load(sys.stdin).get("choices",[{}])[0].get("text","")[:80]))' 2>/dev/null)
  log "  wall=$(echo "$t1-$t0"|bc)s comp_tok=$comp client_tok/s=$(echo "scale=2;$comp/($t1-$t0)"|bc 2>/dev/null) text0=$txt"; }
stop_key(){ # $1 = key ; graceful, verify release, NO reboot
  timeout 90 "$HERE/containers.sh" off "$1" 2>&1 | tee -a "$OUT"
  local i; for i in $(seq 1 36); do sleep 5; free8 && break; done
}

# ==================================================================================================
# PRIMARY RUN -- budget = env default (45 / full shape). accept + tok/s.
# ==================================================================================================
log ""
log "--- (0) MANDATORY wipe stale tree recipe cache: $TREE_CACHE ---"
log "    (serve stale-guard watches ONLY hpu-moe-ext/hpu-dsa-ext, NOT the mounted proposer/runner .py)"
rm -rf "${TREE_CACHE:?}"/* 2>/dev/null || true
mkdir -p "$TREE_CACHE"

log "--- (1) start $CNAME (env default budget; tree ON) ---"
cd "$HERE" && timeout 180 ./containers.sh on "$KEY" 2>&1 | tee -a "$OUT"

log "--- (2) wait health (up to 16 min; warmup compiles the bs<=48 tree-verify recipe) ---"
if ! wait_health "$CNAME"; then
  log "ABORT not healthy"; scan_tree_log; stop_key "$KEY"
  hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null|tee -a "$OUT"; fabric "t1(abort)"; exit 4
fi
scan_tree_log

log "--- (3) WARM (compile bs=1 tree-verify recipe) ---"
GEN "Count slowly from one:" 64
GEN "Write a sentence about databases:" 64

log "--- (a) ACCEPT-LEN (single-stream)  GATE: > native 2.26 ; target ~2.85 ---"
"$PY" "$ACCEPT" --single 2>&1 | tee -a "$OUT"

log "--- (b) TOK/S (steady-state single-stream) ---"
"$PY" "$CLIENT" --n 256 --warmup 1 --runs 3 2>&1 | tee -a "$OUT"

log "--- (a/b context) which path engaged? (tree precedence + verify width log evidence) ---"
docker logs "$CNAME" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' \
  | grep -iE 'HPU_TREE_VERIFY|TREE_VERIFY|widths|pruned_budget|fused-verify|ROUTED_K|num_speculative|multi_cand DISABLED' \
  | head -20 | tee -a "$OUT" || true

log "--- (primary) teardown before the knee probe (one model at a time) ---"
stop_key "$KEY"
free8 && log "  freed 8x768 after primary." || log "  WARN: not all freed after primary — inspect, NO reboot."

# ==================================================================================================
# (c) KNEE PROBE -- re-serve the tree at HPU_TREE_BUDGET = T in {16,32,48,64}, step-timer ON, read the
# DEVICE per-step median. The verify forward (bs=T) dominates the step => the step-timer IS the bs=T
# verify cost. Flat step-time up to some T = the MME free-ride; the first T where it RISES = T_fill.
# Each T: wipe cache (the budget changes the static verify shape => a stale recipe would replay the old
# T), serve with MODEL_ENV_EXTRA overriding the budget + enabling the step-timer (a LATER -e wins).
# ==================================================================================================
log ""
log "=== (c) KNEE PROBE: bs=T verify device step-time for T in {$KNEE_TS} (find T_fill / pick 32 vs 45-48) ==="
IFS=',' read -r -a TS <<< "$KNEE_TS"
for T in "${TS[@]}"; do
  log "--- knee T=$T : wipe cache + serve tree@budget=$T (step-timer ON) ---"
  rm -rf "${TREE_CACHE:?}"/* 2>/dev/null || true; mkdir -p "$TREE_CACHE"
  # override budget=T + turn the step-timer on for this probe arm (env default has it OFF for the clean
  # accept/tok-s run). num_speculative_tokens=48 in the env covers T<=48; for T=64 we also bump nst.
  STX="-e HPU_TREE_BUDGET=$T -e HPU_STEP_TIMER=1 -e HPU_STEP_TIMER_N=50"
  AOV=""
  if [ "$T" -gt 48 ]; then
    AOV="--tensor-parallel-size 8 --enable-expert-parallel --max-model-len 512 --max-num-seqs 8 --gpu-memory-utilization 0.88 --block-size 128 --async-scheduling --no-enable-prefix-caching --trust-remote-code --speculative-config '{\"method\":\"deepseek_mtp\",\"num_speculative_tokens\":$T}'"
    log "    (T>48 -> also bump num_speculative_tokens to $T so tree_runner_config's nst>=budget assert passes)"
  fi
  cd "$HERE" && MODEL_ENV_EXTRA="$STX" ${AOV:+VLLM_ARGS_OVERRIDE="$AOV"} timeout 180 ./containers.sh on "$KEY" 2>&1 | tee -a "$OUT"
  if ! wait_health "$CNAME"; then
    log "  knee T=$T NOT healthy -> scan + skip (a too-tight buffer/assert at this T surfaces here)"; scan_tree_log; stop_key "$KEY"; continue
  fi
  # warm + ONE long decode -> n>=500 step-timer medians (the rock-solid device cadence)
  GEN "Count slowly from one:" 64
  GEN "Write an extremely long, exhaustive, never-ending technical essay about distributed consensus, storage engines, and compilers, in great detail, never stopping:" 700
  log "  [knee T=$T] step-timer device cadence (median per-step; the bs=$T verify cost):"
  docker logs "$CNAME" 2>&1 | grep -E '\[step-timer\]' | sed 's/\x1b\[[0-9;]*m//g' | tail -8 | sed "s/^/    T=$T  /" | tee -a "$OUT"
  scan_tree_log
  stop_key "$KEY"
  free8 && log "  knee T=$T: freed 8x768." || log "  knee T=$T: WARN not all freed — inspect, NO reboot."
done

# ==================================================================================================
# (d) final teardown verify + fabric delta
# ==================================================================================================
log ""
log "--- (d) FINAL verify 8x768 + fabric flap delta (t0 vs t1) ---"
stop_key "$KEY"
hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | tee -a "$OUT"
free8 && log "  CLEAN: 8x768." || log "  WARNING: not all freed — inspect, NO reboot."
fabric "t1(end)"
log "  fabric: compare $HERE/mmel/tree_fabric.log t0 vs t1 -- any local_faults/toggles delta>0 on socket-0"
log "          ports means the flap fired during the run (gaudi-fabric-defect-rma; the run may be tainted)."
log "=== TREE-VERIFY measure DONE $(date) ==="
log ""
log "READ-OFF:"
log "  * accept-len (a): GATE > 2.26 ; target ~2.85. If <=2.26 -> tree lost, keep native (floor rule)."
log "  * tok/s (b):      should rise vs native by ~the accept ratio (x1.1-1.26 on the engine step)."
log "  * knee (c):       the LARGEST T whose step-timer median is still ~flat = T_fill. Pick the production"
log "                    HPU_TREE_BUDGET = min(45, T_fill). If flat through 48 -> 45/48; if it rises by 32 -> 32."
log "  * byte-exact:     diff this run's text0 vs a bsgt1 run (ONCARD_MEASURE_PLAN.sh PHASE 2). Any divergence = STOP."
