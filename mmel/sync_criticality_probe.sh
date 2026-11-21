#!/usr/bin/env bash
# sync_criticality_probe.sh — PROVE-or-KILL the raw-CS sync-collapse lever in ONE
# c32 serve sweep, with ZERO serve-code change and ZERO new capture.
#
# THE TEST: LD_PRELOAD libsynsyncdelay.so into the live serve and charge a KNOWN
# host-serial cost into each libSynapse host fence (synEventSynchronize /
# synStreamSynchronize — the per-recipe drains the route-2 chain would collapse).
# Read the server step-timer (banz_measure.sh c32) at several delay values.
#
#   slope = d(step_ms) / d(injected_ms_per_forward)
#     ~ 1.0  => the ~497 syncs/fwd ARE on the c32 critical path
#             => raw-CS 1-sync-for-N WOULD cut the step => BUILD the chain.
#     ~ 0    => syncs are overlapped behind device exec (the BANZ_PHASE2 verdict)
#             => collapsing them frees nothing => raw-CS is the flat prior => DROP.
#
# This shim wraps ONLY the two host WAITS (NOT synLaunch) so it cannot zero eager
# output (the documented libsynfence.so hazard, RUN_CHAIN.md:120) — safe on serve.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SO="$HERE/libsynsyncdelay.so"
CC="${CC:-cc}"

build() {
  $CC -O2 -Wall -fPIC -shared -o "$SO" "$HERE/syn_sync_delay.c" -ldl -lpthread -lrt
  echo "OK -> $SO"
}

# Env to ADD to the EXISTING c32 serve launch (all 8 TP workers inherit it). Pass
# the delay (us) and an output tag. WHICH=both charges every host fence; refine to
# 'event' (the per-recipe drains raw-CS removes) once 'both' shows a slope.
serve_env() {  # $1=delay_us  $2=tag
  cat <<EOF
# --- add to the serve's environment (per-worker), then start the c32 serve ---
export LD_PRELOAD="$SO\${LD_PRELOAD:+:\$LD_PRELOAD}"
export SYN_FENCE_DELAY_US=$1
export SYN_FENCE_DELAY_WHICH=both        # then re-run with =event to attribute
export SYN_FENCE_DELAY_SKIP=0
export SYN_FENCE_OUT=/tmp/syncdelay_${2}.\$(hostname).\${RANK:-0}.log
EOF
}

# Measure: run the EXISTING step battery (server step-timer is the real metric).
#   bash banz_measure.sh   # -> coherence gate + bs=1 + c32 step_med (exec_med+gap_med)
# The shim's own per-rank log gives HOST_FENCES + injected_ms; per-forward syncs =
# stream_sync / n_decode_forwards (n_forwards ~= c32_steps*32 client tokens / 32).

# The decisive matrix (each row = a SEPARATE serve; distinct recipe cache not needed
# since the only change is LD_PRELOAD env, but restart so warmup is clean):
#   delay_us :   0(control)   100   200   400
# For each: record c32 step_med (ms) and the shim injected_ms + stream_sync count,
# divide injected_ms by the decode-forward count to get injected_per_fwd, then:
analyze() {  # paste rows "delay_us step_ms injected_ms_per_fwd" -> prints slope
  awk 'NR==1{b_step=$2; b_inj=$3; print "  delay_us  step_ms  inj/fwd_ms  dStep  dInj  slope"}
       {ds=$2-b_step; di=$3-b_inj; s=(di!=0)?ds/di:0;
        printf "  %7s  %7.1f  %9.2f  %5.1f  %5.1f  %5.2f\n",$1,$2,$3,ds,di,s}'
}

# PASS-BAR (BUILD-IT): slope >= ~0.5 AND the C40-inferred reclaim (removing ~417 of
#   the 497 per-fwd syncs at the MEASURED us/sync) projects a >=10-15% step drop.
# KILL-BAR (DROP-IT): slope ~ 0 (step flat as we charge each sync) => syncs overlapped
#   => converges with BANZ_PHASE2 mark_step-removal FLAT => the lever is dead.

case "${1:-}" in
  build) build ;;
  env)   serve_env "${2:-100}" "${3:-d100}" ;;
  analyze) analyze ;;
  *) echo "usage: $0 build | env <delay_us> <tag> | analyze   (see header)"; exit 0 ;;
esac
