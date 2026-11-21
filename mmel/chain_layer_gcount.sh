#!/bin/bash
# chain_layer_gcount.sh — THE OEM-OVERRIDE DISCRIMINATOR (G-count, run SEPARATELY).
# CARD-FREE to write/syntax-check; RUNS ON CARDS ONLY when invoked on the box by the
# orchestrator (NOT a build/architect agent — the standing card-safety rule).
#
# WHAT IT PROVES (the decisive gate the box owner demanded — distinct from gap_med):
#   Whether the device-resident chained-layer / island replay ACTUALLY DRIVES THE DEVICE,
#   or a stock/OEM stack (HPU-graph replay, fused-op silent fallback, the flag engaging
#   only in Python while the device runs stock) is quietly running the original graph.
#
#   The forensic counter is the KERNEL ioctl DRM_IOCTL_HL_WAIT_CS (0xc0386443) — the
#   per-completion-submission wait the habanalabs driver gets per recipe/graph the bridge
#   submits. strace counts it at the SYSCALL boundary, so NO OEM library can fake the
#   number (an interposer or a bridge counter could; the kernel ioctl cannot).
#
#   READOUT (the override discriminator):
#     * stock single-stream forward issues ~135 WAIT_CS / decode step (glm52-single-stream-
#       rootcause: 78-layer serial issue + per-layer fences + ~151 all-reduces).
#     * ARM_CHAIN (MMEL_CHAIN_LAYER=1): the 7 islands of EACH layer collapse to ONE
#       synStreamSynchronize/layer -> WAIT_CS/step DROPS HARD (toward ~78 + the un-chained
#       collectives, well below 135). A DROP == the engine replay drove the device.
#     * If ARM_CHAIN's WAIT_CS/step == ARM_OFF's (~135, unchanged) -> the chain did NOT
#       reach the device: an OEM/stock path OVERRODE it == a FALSE FLAT. ABORT/flag LOUD.
#
#   This is the count-collapse the "flat 68.8" stub NEVER produced — measured at the
#   kernel boundary so a cache stale-replay or a stock override cannot fake a win OR a flat.
#
# WHY strace (not the LD_PRELOAD interposer syn_fence_count.so): the override we must
#   exclude is a stack that bypasses our code entirely. An interposer only counts calls
#   that go THROUGH it; the kernel ioctl is counted no matter which library issued it.
#   strace -f follows the worker's threads (the bridge issues from a worker thread).
#
# SAFETY: ONE card-acquiring container; verify 8x768 BEFORE+AFTER; NEVER reboot. Two arms
#   (OFF then CHAIN), serial, 8x768-gated, each on a FRESH-WIPED cache.
#
# Usage (ON THE BOX ONLY):
#   bash mmel/chain_layer_gcount.sh            # OFF then CHAIN, strace WAIT_CS/step each
#   bash mmel/chain_layer_gcount.sh --check    # CARD-FREE dry-run (safe anywhere)
set -uo pipefail
HERE=$HOME/AI
KEY="${KEY:-glm52-l6-chain}"
API="<SERVER_IP>:8000"; AKEY="${VLLM_API_KEY}"
SERVED="glm52"; CNAME="vllm-$KEY"
RECIPE_CACHE="${RECIPE_CACHE:-/mnt/data1/recipe_cache}"
L6_CACHE="$RECIPE_CACHE/$KEY"
OUT="$HERE/mmel/chain_layer_gcount_SUMMARY.txt"
WAIT_CS_IOCTL="0xc0386443"            # DRM_IOCTL_HL_WAIT_CS (the per-submission kernel wait)
WORKER_COMM="VLLM::Worker_TP0_EP0"    # rank-0 worker (the proc the bridge submits from)
NTOK="${NTOK:-300}"                   # decode tokens to measure WAIT_CS over (bs=1 => 1 fwd/tok)
STOCK_REF=135                         # the stock ~WAIT_CS/step baseline (the override threshold)
say(){ echo "$@" | tee -a "$OUT"; }
free8(){ [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = "8" ]; }

wipe_cache(){
  if [ -d "$L6_CACHE" ]; then
    find "$L6_CACHE" -mindepth 1 ! -name '.envknobs_hash' -exec rm -rf {} + 2>/dev/null || true
    say "  [fresh-capture] wiped $L6_CACHE/*"
  fi
}

# ---------------------------------- CARD-FREE dry-run -----------------------------------
if [ "${1:-}" = "--check" ]; then
  echo "[chain_layer_gcount --check] CARD-FREE. Would, SERIALLY (8x768-gated, fresh cache each):"
  echo "  ARM_OFF   : serve $KEY (MODERN_MOE_EXEC unset), strace -f the $WORKER_COMM worker over $NTOK"
  echo "              decode tokens, count ioctl $WAIT_CS_IOCTL (DRM_IOCTL_HL_WAIT_CS), divide by tokens."
  echo "  ARM_CHAIN : serve $KEY (MODERN_MOE_EXEC=1 MMEL_CHAIN_LAYER=1), same strace count."
  echo "  VERDICT   : OFF ~= $STOCK_REF WAIT_CS/step (the stock baseline). CHAIN must DROP HARD."
  echo "              CHAIN ~= OFF (no drop) => OEM/stock OVERRODE the chain == FALSE FLAT (FAIL LOUD)."
  echo "              CHAIN << OFF           => the engine replay drove the device (the count-collapse)."
  echo "  The count is taken at the KERNEL ioctl boundary (strace), so NO OEM library can fake it."
  command -v docker  >/dev/null 2>&1 && echo "  docker present"  || echo "  WARN: docker not found (on-card run needs it)"
  command -v strace  >/dev/null 2>&1 && echo "  strace present (host)" || echo "  NOTE: strace runs INSIDE the container (it has --cap-add=SYS_PTRACE); host strace not required"
  echo "[chain_layer_gcount --check] (no card touched)."
  exit 0
fi

# ===================================== ON-CARD =========================================
: > "$OUT"
say "=== CHAIN-LAYER G-COUNT (OEM-OVERRIDE DISCRIMINATOR)  $(date) ==="
[ -f "$HERE/models/$KEY.env" ] || { say "ABORT: models/$KEY.env missing."; exit 1; }
free8 || { say "ABORT: cards not 8x768 before start (no reboot; inspect)."; exit 1; }

# Count DRM_IOCTL_HL_WAIT_CS over $NTOK decode tokens for ONE arm. strace runs INSIDE the
# container (it already has SYS_PTRACE) attached to the rank-0 worker by its comm. Returns
# the integer WAIT_CS/step on stdout via the SUMMARY (the caller reads the say()'d value).
measure_arm(){ # $1=label  $2=MODEL_ENV_EXTRA
  local label="$1" extra="$2" ok=0
  say "--- ARM_$label : serve + strace WAIT_CS over $NTOK decode tokens ---"
  wipe_cache
  free8 || { say "  ABORT: not 8x768 before ARM_$label."; return 1; }
  ( cd "$HERE" && MODEL_ENV_EXTRA="$extra" timeout 200 ./containers.sh on "$KEY" ) 2>&1 | tee -a "$OUT"
  # wait health
  for i in $(seq 1 192); do
    c=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $AKEY" http://$API/health 2>/dev/null)
    [ "$c" = "200" ] && { ok=1; say "  health=200 ~$((i*5))s"; break; }
    docker ps --format '{{.Names}}' | grep -q "^$CNAME$" || { say "  CONTAINER DIED"; docker logs --tail 40 "$CNAME" 2>&1 | tee -a "$OUT"; break; }
    sleep 5
  done
  if [ "$ok" != 1 ]; then say "  ABORT ARM_$label: not healthy."; ( cd "$HERE" && timeout 90 ./containers.sh off "$KEY" ); return 1; fi
  # warm the bs=1 bucket (so the strace window measures steady decode, not compile)
  curl -s -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"prompt\":\"Warm:\",\"max_tokens\":48,\"ignore_eos\":true,\"temperature\":0}" >/dev/null 2>&1

  # Find the rank-0 worker PID *inside the container* and strace it for ioctl, while a
  # decode of exactly $NTOK tokens runs.
  #
  # BUG-2 FIX (the prior WAIT_CS=0 for BOTH arms): `strace -f -p <pid>` attaches ONLY to the
  # main thread, and -f follows children spawned AFTER the attach. But DRM_IOCTL_HL_WAIT_CS is
  # issued by a habana RUNTIME thread that ALREADY EXISTS before the attach (the bridge's submit
  # thread), so -f never sees it -> 0 ioctls captured. We instead attach to EVERY existing thread
  # of the worker by enumerating /proc/<pid>/task/* and passing each TID as its own -p to a SINGLE
  # strace (strace -p T1 -p T2 ... attaches to all of them at once); -f still follows any new ones.
  # SANITY: ARM_OFF must then read ~135 (the stock baseline) — if ARM_OFF is still ~0, the attach
  # is STILL wrong (do not trust the verdict; the poison is the primary discriminator regardless).
  # We use `bash -c` (NOT -lc) so the login profile (which starts sshd and prints the harmless
  # "no hostkeys" noise) does not run.
  say "  locating $WORKER_COMM PID in container + attaching strace to ALL its threads (ioctl) ..."
  docker exec "$CNAME" bash -c '
    set -e
    command -v strace >/dev/null 2>&1 || { apt-get update -qq >/dev/null 2>&1 && apt-get install -y -qq strace >/dev/null 2>&1; }
    command -v strace >/dev/null 2>&1 || { echo "STRACE_MISSING"; exit 0; }
    pid=""
    for _ in $(seq 1 20); do
      pid=$(ps -eo pid,comm,args 2>/dev/null | grep -F "'"$WORKER_COMM"'" | grep -v grep | awk "{print \$1}" | head -1)
      [ -z "$pid" ] && pid=$(pgrep -f "'"$WORKER_COMM"'" | head -1)
      [ -n "$pid" ] && break; sleep 1
    done
    [ -z "$pid" ] && { echo "WORKER_PID_NOT_FOUND"; ps -eo pid,comm 2>/dev/null | grep -i vllm | head; exit 0; }
    echo "WORKER_PID=$pid"
    # Build a -p TID arg for EVERY existing thread of the worker (the runtime submit thread
    # pre-exists the attach, so a bare -p <pid> would miss it). /proc/<pid>/task lists all TIDs.
    pargs=""
    if [ -d "/proc/$pid/task" ]; then
      for tid in $(ls /proc/$pid/task 2>/dev/null); do pargs="$pargs -p $tid"; done
    fi
    [ -z "$pargs" ] && pargs="-p $pid"
    ntid=$(printf "%s" "$pargs" | grep -oc " -p ")
    echo "STRACE_THREADS=$ntid"
    : > /tmp/gcount_strace.txt
    # -f also follows threads created after the attach; the per-TID -p covers the pre-existing ones.
    timeout 120 strace -f -q -e trace=ioctl $pargs 2>/tmp/gcount_strace.txt &
    echo $! > /tmp/gcount_strace.pid
    sleep 2   # let strace finish attaching to all threads before the decode
    echo "STRACE_ATTACHED"
  ' 2>&1 | tee -a "$OUT"

  if grep -q "STRACE_MISSING\|WORKER_PID_NOT_FOUND" "$OUT"; then
    say "  >>> G-count FAIL (ARM_$label): could not strace the worker (strace missing or PID not found)."
    ( cd "$HERE" && timeout 90 ./containers.sh off "$KEY" ); for i in $(seq 1 36); do sleep 5; free8 && break; done
    return 1
  fi

  # Fire a decode of EXACTLY $NTOK tokens (bs=1 => $NTOK forward steps) under strace.
  say "  running $NTOK-token decode under strace ..."
  local body comp
  body=$(curl -s -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"prompt\":\"Write an exhaustive never-ending essay about storage engines, never stopping:\",\"max_tokens\":$NTOK,\"ignore_eos\":true,\"temperature\":0}")
  comp=$(echo "$body" | $HOME/.venvs/m3calib/bin/python -c 'import sys,json;print(json.load(sys.stdin).get("usage",{}).get("completion_tokens",0))' 2>/dev/null)
  [ -z "$comp" ] || [ "$comp" = "0" ] && comp=$NTOK
  say "  decode emitted $comp tokens"

  # Stop strace, tally the WAIT_CS ioctls, compute per-step.
  local n_wait per_step
  n_wait=$(docker exec "$CNAME" bash -lc '
    kill "$(cat /tmp/gcount_strace.pid 2>/dev/null)" 2>/dev/null || true
    sleep 1
    grep -c "ioctl(.*'"$WAIT_CS_IOCTL"'" /tmp/gcount_strace.txt 2>/dev/null || echo 0
  ' 2>/dev/null | tail -1)
  n_wait=${n_wait//[^0-9]/}; [ -z "$n_wait" ] && n_wait=0
  per_step=$($HOME/.venvs/m3calib/bin/python -c "print(round($n_wait/max($comp,1),2))" 2>/dev/null)
  say "  ARM_$label: WAIT_CS(0xc0386443)=$n_wait over $comp steps  =>  WAIT_CS/step=$per_step"
  echo "$label $per_step $n_wait $comp" >> /tmp/gcount_results.txt

  ( cd "$HERE" && timeout 90 ./containers.sh off "$KEY" ) 2>&1 | tee -a "$OUT"
  for i in $(seq 1 36); do sleep 5; free8 && break; done
  free8 || say "  WARNING: not all freed after ARM_$label — inspect, NO reboot."
  return 0
}

: > /tmp/gcount_results.txt
measure_arm OFF   '' || { say "ARM_OFF failed; aborting."; exit 1; }
measure_arm CHAIN '-e MODERN_MOE_EXEC=1 -e MODERN_MOE_EXEC_FAMILIES=glm_moe_dsa -e MMEL_CHAIN_LAYER=1' || { say "ARM_CHAIN failed; aborting."; exit 1; }

# ----------------------------------- THE VERDICT --------------------------------------
off_ps=$(awk '/^OFF /{print $2}'   /tmp/gcount_results.txt | tail -1)
chain_ps=$(awk '/^CHAIN /{print $2}' /tmp/gcount_results.txt | tail -1)
say ""
say "=== G-COUNT VERDICT (the OEM-override discriminator) ==="
say "  ARM_OFF   WAIT_CS/step = ${off_ps:-?}  (stock baseline; expect ~$STOCK_REF)"
say "  ARM_CHAIN WAIT_CS/step = ${chain_ps:-?}"
# SANITY (BUG-2 guard): ARM_OFF MUST read in the stock ballpark (~$STOCK_REF). If ARM_OFF is
# near-zero, the strace attach STILL missed the runtime submit thread (the per-TID /proc attach
# did not bind it) -> the WHOLE G-count is invalid; the verdict below is meaningless. Use the
# POISON (chain_layer_poison.sh) as the PRIMARY override discriminator — it needs no ptrace.
off_sane=1
if [ -n "${off_ps:-}" ]; then
  off_sane=$($HOME/.venvs/m3calib/bin/python -c "print(1 if float('${off_ps}') >= 20.0 else 0)" 2>/dev/null || echo 1)
fi
if [ "${off_sane:-1}" = 0 ]; then
  say "  >>> G-count SANITY FAIL: ARM_OFF WAIT_CS/step=${off_ps} is implausibly low (stock should be ~$STOCK_REF)."
  say "      The strace did NOT capture the runtime submit thread's ioctls -> this G-count is INVALID. Do NOT read the"
  say "      verdict below. The PRIMARY override discriminator is mmel/chain_layer_poison.sh (binary, no ptrace needed)."
fi
if [ -n "${off_ps:-}" ] && [ -n "${chain_ps:-}" ] && [ "${off_sane:-1}" = 1 ]; then
  verdict=$($HOME/.venvs/m3calib/bin/python - "$off_ps" "$chain_ps" <<'PY'
import sys
off, ch = float(sys.argv[1]), float(sys.argv[2])
# An override leaves the count ~unchanged. The engine collapse drops it materially.
# Require CHAIN to be at most 80% of OFF (a >=20% drop) to call "engine drove the device".
if ch <= off * 0.80:
    print(f"PASS: CHAIN {ch} is {(1-ch/off)*100:.0f}% below OFF {off} -> the 7-island chain "
          f"COLLAPSED the per-step submissions ON DEVICE. The engine drove the serve (NOT an override).")
else:
    print(f"FAIL-OVERRIDE: CHAIN {ch} is NOT materially below OFF {off} (>{ch/off*100:.0f}% of it). "
          f"The chained-layer replay did NOT reach the device -> an OEM/stock path OVERRODE it == a FALSE FLAT. "
          f"Do NOT trust any gap_med from this arm. Re-check: served code (pre-flight), recipe-cache wipe, the WARMED line.")
PY
)
  say "  $verdict"
elif [ "${off_sane:-1}" = 0 ]; then
  say "  >>> G-count VERDICT SUPPRESSED: ARM_OFF sanity failed (see above) — the count is invalid. Defer to the POISON."
else
  say "  >>> G-count INCONCLUSIVE: a per-step count is missing (strace attach or token count failed) — re-run, or defer to the POISON."
fi
say "=== CHAIN-LAYER G-COUNT DONE $(date) ==="
