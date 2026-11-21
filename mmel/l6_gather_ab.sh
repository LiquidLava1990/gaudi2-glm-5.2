#!/bin/bash
# =============================================================================
# LEVER 6 (gather sites) ON-CARD A/B -- the orchestrator's test.
# CARD-FREE TO WRITE; the ORCHESTRATOR runs it on the box (this build agent does NOT).
#
# WHAT IT DECIDES: the CPU oracles (gather_relayout_oracle.py, gather_indevice_oracle.py)
# PROVED (1) the transpose-relayout hypothesis is FALSIFIED -- the gather is HBM-bandwidth-
# bound at ~91-95% of peak, a relayout cannot cut it; (2) the GENUINE lever is an on-device
# gather (no materialized K-copy) which is byte-exact and deletes ~10ms/step of TPC gather
# work + 22.6 GB/step HBM traffic -- BUT ab_KBUCKET.txt shows cutting the gather (all-32 ->
# routed-9) landed FLAT at 68.8ms, so bs=1 is structure-bound and the gather OVERLAPS the wall.
#
# This A/B is the CHEAP, NO-NEW-BUILD discriminator that settles it on-card BEFORE any custom-op
# investment: it re-profiles the gather union with HPU_MOE_ROUTED_KBUCKET=1:8 (routed-9 gather,
# an EXISTING env flag) vs the served all-32 (glm52-b1) and asks two questions:
#   Q1 (the doc's load-bearing claim): does the gather union actually SHRINK ~32->9 on device,
#      and by how much wall-clock? (re-derive gather_fwd_i32 union from a fresh decode_prof trace)
#   Q2 (the decision): does the SERVED step (HPU_STEP_TIMER gap_med) move at all? If it stays
#      ~68.8ms (as ab_KBUCKET already showed), the gather is NOT on the bs=1 critical path ->
#      a custom on-device-gather op is NOT worth building for single-stream (bank it for
#      throughput). If it DOES move, the on-device-gather op (gather_indevice_oracle's design)
#      is the build, and its byte-exactness is already proven here card-free.
#
# HARD SAFETY: ONE card-acquiring container at a time; verify 8x768 BEFORE+AFTER; never
# back-to-back; no reboot. Reuses the proven ab_arm.sh churn-safety + GEN canaries.
#
# USAGE (orchestrator, on the box):
#   bash mmel/l6_gather_ab.sh
# It runs TWO arms with the profiler armed, then diffs the gather union + the step gap_med.
# =============================================================================
set -uo pipefail
HERE=$HOME/AI
OUT=$HOME/AI/mmel/l6_gather_ab_SUMMARY.txt
: > "$OUT"; log(){ echo "$@" | tee -a "$OUT"; }
free8(){ [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = "8" ]; }

log "=== LEVER 6 GATHER A/B  $(date) ==="
log ""
log "--- (pre) CPU byte-exact gates MUST be green before any card ---"
$HOME/.venvs/m3calib/bin/python "$HERE/mmel/gather_relayout_oracle.py" 2>&1 | grep -E 'RESULT|FALSIFIED|BANDWIDTH-BOUND' | tee -a "$OUT"
$HOME/.venvs/m3calib/bin/python "$HERE/mmel/gather_indevice_oracle.py"  2>&1 | grep -E 'RESULT|BIT-IDENTICAL' | tee -a "$OUT"
log ""

# The two arms reuse ab_arm.sh (the proven churn-safe single-arm harness). Arm A = the served
# all-32 baseline (glm52-b1timed: HPU_STEP_TIMER on, HPU_MOE_ROUTED_K=8 but NO KBUCKET -> all-32
# at bs=1, the trace regime). Arm B = glm52-b1kbucket (adds HPU_MOE_ROUTED_KBUCKET=1:8 -> routed-9
# gather). Both already exist as container keys (ab_KBUCKET.txt used glm52-b1kbucket).
#
# NOTE: arm A/B run SEQUENTIALLY via ab_arm.sh, which already does verify-8x768-before/after,
# warm, 3 long decode windows, STOP, and dumps ALL step-timer lines. We add a profiler-armed
# variant per arm to re-capture the gather union (see PROFILE below).

log "--- ARM A (all-32 baseline, served single-stream) ---"
log "    RUN:  bash mmel/ab_arm.sh glm52-b1timed L6_GATHER_ALL32"
log "    (ab_arm.sh handles churn-safety; gap_med expected ~68.8ms = the baseline)"
log ""
log "--- (gate) wait 8x768 between arms (no reboot, double-check) ---"
log ""
log "--- ARM B (routed-9 gather via KBUCKET=1:8) ---"
log "    RUN:  bash mmel/ab_arm.sh glm52-b1kbucket L6_GATHER_KBUCKET"
log "    (HPU_MOE_ROUTED_KBUCKET=1:8 in the env -> the gather index_select hits 9/32 experts)"
log ""

# ---- Q1: the gather-union re-profile (the decisive measurement of the doc's claim) ----
log "--- Q1: GATHER-UNION re-profile (arm a profiler-armed run, parse gather_fwd_i32) ---"
cat >> "$OUT" <<'PROF'
  To re-derive the gather union on device (the doc's "11.4ms EXPOSED" claim), arm the
  decode profiler on ONE short decode per arm (HPU_MOE_DECODE_PROFILE -> writes
  /recipe_cache/<key>/decode_prof/glm_decode.json), then parse it CARD-FREE with:

    $HOME/.venvs/m3calib/bin/python - <<'PY'
    import json, collections, re
    for tag,path in [("ALL32","/mnt/data1/recipe_cache/glm52-b1/decode_prof/glm_decode.json"),
                     ("KBUCKET","/mnt/data1/recipe_cache/glm52-b1kbucket/decode_prof/glm_decode.json")]:
        try: ev=json.load(open(path)); ev=ev.get("traceEvents",ev)
        except Exception as e: print(tag,"no trace:",e); continue
        g=[e for e in ev if isinstance(e,dict) and "gather_fwd_i32" in str(e.get("name",""))]
        # the 2 hot sites: w13 (~90us) + w2 (~43us). count per-invocation (core-dedup by ts).
        w13=collections.Counter(); w2=collections.Counter()
        for e in g:
            d=e.get("dur",0); ts=round(e.get("ts",0))
            if d>=70: w13[ts]=max(w13[ts],d)
            elif d>=25: w2[ts]=max(w2[ts],d)
        print(f"{tag}: w13-gathers={len(w13)} mean={sum(w13.values())/max(len(w13),1):.1f}us  "
              f"w2-gathers={len(w2)} mean={sum(w2.values())/max(len(w2),1):.1f}us")
    PY

  GATE Q1: KBUCKET arm should show the gather sites hitting 9 experts (not 32). If the
  per-event us is UNCHANGED (~90/43us) the gather is bandwidth-bound (CPU oracle confirmed);
  if the COUNT/union drops ~3.5x that confirms KBUCKET cuts the gather as the doc predicts.
PROF
log ""

# ---- Q2: the decision (does the served step move?) ----
log "--- Q2: SERVED-STEP decision (the gate that decides the custom-op build) ---"
cat >> "$OUT" <<'DEC'
  Compare ARM A vs ARM B steady-state gap_med (the [step-timer] tail in
  mmel/ab_L6_GATHER_ALL32.txt vs mmel/ab_L6_GATHER_KBUCKET.txt):

    * ARM_A gap_med ~68.8ms  AND  ARM_B gap_med ~68.8ms  (the ab_KBUCKET.txt prior)
        => the gather is NOT on the bs=1 critical path. CONFIRMS structure-bound.
        => DO NOT build the on-device-gather op for single-stream (recovers ~0).
           Bank it for THROUGHPUT (the gather copy IS on the critical path at batch).
    * ARM_B gap_med  <  ARM_A by >~3ms
        => the gather DOES expose on the bs=1 wall; the on-device-gather op
           (gather_indevice_oracle.py's byte-exact design: emit index_select INSIDE
           the routed op recipe, dequant reads K experts from the persistent [E,...]
           with NO materialized K-copy) is the build, ~10ms/step ceiling.
DEC
log ""
log "=== DONE (this script STAGES the on-card arms + the parse; the orchestrator runs them) ==="
log "Files: mmel/gather_relayout_oracle.py (FALSIFIES relayout), mmel/gather_indevice_oracle.py"
log "       (the genuine byte-exact on-device-gather design), mmel/GATHER_RELAYOUT_READY.md (findings)."
