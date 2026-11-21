#!/bin/bash
# l6_wirein_ab.sh — the L6 serve wire-in A/B HAND-OFF (lever #8). CARD-FREE to write/syntax-check;
# RUNS ON CARDS ONLY when invoked on the box by the orchestrator (NOT by a build/architect agent).
#
# Drives the B3.1 / B3.2 / B4 steps of mmel/L6_BUILD_PLAN.md against the LIVE glm52-b1timed serve,
# toggling MODERN_MOE_EXEC via MODEL_ENV_EXTRA (a later -e wins; the env is otherwise untouched).
# It REUSES mmel/ab_arm.sh verbatim for the churn-safe serve+warm+step-timer+clean-release engine,
# then layers the L6-specific engagement + correctness gates on top.
#
# PRECONDITIONS the orchestrator MUST have met first (this script LOUDLY checks what it can):
#   (P1) B1 landed: chain_is_wired() is TRUE in the SERVE image (run_chained_decoder_layer real,
#        not the stub). Checked here via the engine self-report line + a refusal if the funnel
#        logged "on-card chain not wired".
#   (P2) B2 applied + MOUNTED: the G2 wire is in vllm-gaudi-patch/worker/hpu_model_runner.py (the
#        L6_BUILD_PLAN §5 / G2_runner_wire.patch diff, APPLIED), AND the L6 serve key (KEY below,
#        models/glm52-l6.env) bind-mounts that patched runner + mmel_l6_chain.py (G1) + mmel_l6_exec.py
#        (seam) into /opt/vllm-gaudi/vllm_gaudi/v1/worker/ so the in-container `from vllm_gaudi.v1.worker
#        import mmel_l6_chain` resolves to OUR files. Without BOTH (wire AND mount) MODERN_MOE_EXEC=1 is
#        inert and ARM_ON looks identical to ARM_OFF (this script flags that as "wire absent or chain
#        not installed", NOT a tok/s null).
#
# SAFETY: ONE card-acquiring container at a time; ab_arm.sh verifies 8x768 BEFORE and AFTER each
# arm and NEVER reboots. This wrapper runs the arms SERIALLY with a free-card gate between them.
#
# Usage (ON THE BOX ONLY):
#   bash mmel/l6_wirein_ab.sh            # runs ARM_OFF (baseline) then ARM_ON (wire-in), serially
#   bash mmel/l6_wirein_ab.sh --check    # CARD-FREE: just print what it WOULD do + the gates (safe anywhere)
set -uo pipefail
HERE=$HOME/AI
ARM="$HERE/mmel/ab_arm.sh"
KEY="glm52-l6"                                   # the L6 serve key: clones glm52-b1timed + mounts the
                                                 # G2-patched runner + G1 chain + L6 seam into the image
                                                 # (models/glm52-l6.env). Without those mounts the in-image
                                                 # stock vllm_gaudi has no G1/G2 -> MODERN_MOE_EXEC=1 would
                                                 # be INERT and ARM_ON would falsely == ARM_OFF.
RECIPE_CACHE="${RECIPE_CACHE:-/mnt/data1/recipe_cache}"  # host recipe-cache root (see common.env)
L6_CACHE="$RECIPE_CACHE/$KEY"                            # this key's per-model recipe cache (/recipe_cache/glm52-l6)
SUMMARY="$HERE/mmel/l6_wirein_ab_SUMMARY.txt"
free8(){ [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = "8" ]; }
say(){ echo "$@" | tee -a "$SUMMARY"; }

# ---- CARD-FREE self-description / dry-run (safe for a build agent to run) -------------------------
if [ "${1:-}" = "--check" ]; then
  echo "[l6_wirein_ab --check] CARD-FREE dry-run. Would run, SERIALLY, with an 8x768 gate between:"
  echo "  KEY=$KEY  (models/$KEY.env: clones glm52-b1timed + EXTRA_MOUNTS the G2-patched runner + G1 chain + L6 seam"
  echo "            into /opt/vllm-gaudi/vllm_gaudi/v1/worker/ so MODERN_MOE_EXEC=1 is LIVE, not inert)."
  echo "  PRE     : WIPE $L6_CACHE/*  (the STALE-RECIPE GUARD does NOT watch the mounted vllm_gaudi files; wipe forces recompile)."
  echo "  ARM_OFF : MODERN_MOE_EXEC unset    -> $ARM $KEY L6OFF   (baseline; must reproduce ~68.8ms/14.5 tok/s; byte-identical to stock)"
  echo "  ARM_ON  : MODERN_MOE_EXEC=1         -> MODEL_ENV_EXTRA='-e MODERN_MOE_EXEC=1 -e MODERN_MOE_EXEC_FAMILIES=glm_moe_dsa' $ARM $KEY L6ON"
  echo ""
  echo "GATES (from L6_BUILD_PLAN §3-4):"
  echo "  B3.1 flag-off byte-identical : ARM_OFF greedy text0 == pre-wire baseline, to the token."
  echo "  B3.2 install smoke           : ARM_ON log shows 'N layers on OUR chained-exec path', N==78; serve starts (capture OK)."
  echo "  B3.3 count (W4.2)            : recipe submissions/forward ~135 -> toward 1-8 (py-spy/strace WAIT_CS; run SEPARATELY)."
  echo "  B4.1 A/B byte-exact          : MmelGreedyABHarness coherent=True, every layer mismatching_bytes==0 (or relNorm<1e-2); token stream == stock."
  echo "  B4.2 tok/s (W4.3, decisive)  : ARM_ON gap_med vs ARM_OFF 68.8ms. Honest band: floor ~61.5ms/15.9 (fences-only); target ~45-55ms/18-22 (needs B5 collective+async)."
  echo ""
  echo "REFUSALS this script makes on the box:"
  echo "  - cards not 8x768 before an arm        -> ABORT (no reboot)."
  echo "  - ARM_ON log lacks the engagement line  -> FAIL LOUD: wire absent OR chain not installed (NOT a tok/s null)."
  echo "  - ARM_ON funnel logged 'chain not wired'-> FAIL LOUD: B1 (FED chain) not in the serve image."
  echo "  - py_compile of seam/G1/L5 fails OR G1 self-test fails -> ABORT before touching a card."
  echo ""
  echo "G1 (mmel_l6_chain.py) STATUS: BUILT card-free (8/8 self-test). It supplies the real"
  echo "  run_chained_decoder_layer (composes the proven device ops into a fence-free forward;"
  echo "  importing it flips chain_is_wired() True). Default forward routes the MoE through the"
  echo "  stock submodule (byte-exact baseline); MMEL_CHAIN_MOE_OP=1 is the op-swap (binds after B4.1)."
  echo "G2 (the runner wire) is APPLIED in vllm-gaudi-patch/worker/hpu_model_runner.py (the G2_runner_wire.patch"
  echo "  apply-by-hand block at apply_model_specific_patches, after apply_hpu_llama4_post_load_patches; py_compile"
  echo "  OK). The L6 serve key (models/glm52-l6.env) bind-mounts that patched runner + G1 + seam into the image."
  echo ""
  echo "B3.3 recipe-COUNT gate (run SEPARATELY, ON-CARD, the FIRST measured gate — target ~135 -> 1-8):"
  echo "  start ARM_ON, then on the box:  py-spy dump / strace -f -e trace=ioctl on the engine PID,"
  echo "  count WAIT_CS (synStreamSynchronize) per forward vs ARM_OFF. If the count does NOT drop,"
  echo "  the bridge is still fragmenting (G4 not met) -> W4.1 static-shape is the lever; B4 is moot."
  exit 0
fi

# ---- ON-CARD: a build/architect agent must NOT reach here. Hard environment gate. ----------------
: > "$SUMMARY"
say "=== L6 WIRE-IN A/B  $(date) ==="
say "--- (pre) card-free syntax gate on the seam + G1 chain body (must be green before any card) ---"
if ! $HOME/.venvs/m3calib/bin/python -m py_compile \
      "$HERE/vllm-gaudi-patch/v1/worker/mmel_l6_exec.py" \
      "$HERE/vllm-gaudi-patch/v1/worker/mmel_l6_chain.py" \
      "$HERE/mmel/exec_config.py" 2>>"$SUMMARY"; then
  say "ABORT: L6 seam / G1 chain / L5 adapter failed py_compile. Fix before any card run."; exit 2; fi
say "  py_compile OK (mmel_l6_exec.py + mmel_l6_chain.py + exec_config.py)"
say "--- (pre) G1 chain body card-free self-test (8/8 expected) ---"
if ! $HOME/.venvs/m3calib/bin/python "$HERE/vllm-gaudi-patch/v1/worker/mmel_l6_chain.py" >>"$SUMMARY" 2>&1; then
  say "ABORT: G1 (mmel_l6_chain.py) card-free self-test FAILED. Fix before any card run."; exit 2; fi
say "  G1 self-test OK (static-shape + wired-detection + raw-CS guards)"

[ -f "$HERE/models/$KEY.env" ] || { say "ABORT: models/$KEY.env missing (the L6 serve key that mounts the patched runner+chain+seam)."; exit 2; }
[ -x "$ARM" ] || { say "ABORT: $ARM not found/executable."; exit 2; }

# ---- STALE-RECIPE WIPE for the L6 key (REQUIRED) -------------------------------------------------
# containers.sh's STALE-RECIPE GUARD only watches hpu-moe-ext/hpu-dsa-ext/hpu-m3-ext — it does NOT
# watch the bind-mounted vllm_gaudi files (the G2 runner + G1 chain + L6 seam this key mounts). So a
# recipe minted before this wire would REPLAY the OLD (stock) graph silently and the wire-in would be
# inert. Wipe THIS key's recipe cache so both arms recompile against the mounted patched package.
say "--- (pre) WIPE L6 recipe cache so the mounted runner/chain/seam recompile (guard doesn't watch them) ---"
if [ -d "$L6_CACHE" ]; then
  rm -rf "${L6_CACHE:?}"/* 2>/dev/null && say "  wiped $L6_CACHE/*" || say "  WARN: could not wipe $L6_CACHE (check perms); recipe may be stale."
else
  say "  $L6_CACHE absent (first run) — containers.sh will create it; nothing to wipe."
fi

free8 || { say "ABORT: cards not 8x768 BEFORE the run. STOP (no reboot)."; \
           hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | tee -a "$SUMMARY"; exit 3; }

# ARM_OFF — baseline, MODERN_MOE_EXEC unset (the wire must be invisible when off).
say "--- ARM_OFF (MODERN_MOE_EXEC unset; expect ~68.8ms / 14.5 tok/s, byte-identical to stock) ---"
MODEL_ENV_EXTRA="" bash "$ARM" "$KEY" L6OFF
say "  ARM_OFF tail:"; grep -E 'gap_med=.*fwd/s' "$HERE/mmel/ab_L6OFF.txt" 2>/dev/null | tail -3 | tee -a "$SUMMARY"

say "--- (gate) wait for 8x768 between arms (ab_arm released; double-check, no reboot) ---"
for i in $(seq 1 36); do free8 && break; sleep 5; done
free8 || { say "ABORT: cards not free after ARM_OFF; inspect, NO reboot."; exit 3; }

# ARM_ON — MODERN_MOE_EXEC=1, scoped to glm_moe_dsa (later -e wins -> toggles flag on the same env).
say "--- ARM_ON (MODERN_MOE_EXEC=1 MODERN_MOE_EXEC_FAMILIES=glm_moe_dsa) ---"
MODEL_ENV_EXTRA="-e MODERN_MOE_EXEC=1 -e MODERN_MOE_EXEC_FAMILIES=glm_moe_dsa" bash "$ARM" "$KEY" L6ON
say "  ARM_ON tail:"; grep -E 'gap_med=.*fwd/s' "$HERE/mmel/ab_L6ON.txt" 2>/dev/null | tail -3 | tee -a "$SUMMARY"

# ---- L6-specific gates on the captured ARM_ON log -------------------------------------------------
say "--- (B3.2) engagement gate: 'N layers on OUR chained-exec path' (N must == 78) ---"
ENG=$(grep -iE 'layers on OUR chained-exec path|chained-exec path|MODERN_MOE_EXEC active' "$HERE/mmel/ab_L6ON.txt" 2>/dev/null | head -3)
if [ -n "$ENG" ]; then say "  ENGAGED:"; echo "$ENG" | tee -a "$SUMMARY"
else say "  *** FAIL (B3.2): no engagement line in ARM_ON. The wire is ABSENT (B2 not applied) OR the"
     say "      chain was refused (B1 not in image). This is NOT a tok/s null — fix the wire/chain first."; fi
say "--- (B1 guard) funnel must NOT have logged 'chain not wired' under the flag ---"
if grep -iE 'on-card chain.*not wired|Refusing to install|chain_is_wired' "$HERE/mmel/ab_L6ON.txt" >/dev/null 2>&1; then
  say "  *** FAIL: funnel refused install (chain_is_wired()==False). Land B1 (FED chain) in the serve image."; fi

say "--- (B4.2) single-stream verdict (ARM_ON vs ARM_OFF gap_med) ---"
OFF=$(grep -oE 'gap_med=[0-9.]+ms' "$HERE/mmel/ab_L6OFF.txt" 2>/dev/null | tail -1)
ON=$(grep -oE 'gap_med=[0-9.]+ms' "$HERE/mmel/ab_L6ON.txt" 2>/dev/null | tail -1)
say "  ARM_OFF $OFF   |   ARM_ON $ON"
say "  Honest read: ~equal => fences-only/structure not yet collapsed (need B5: W7 collective-seq + async layer-pipeline)."
say "               ON < OFF => structure yielding; record host/device split + AIP-util to attribute."
say ""
say "NEXT (NOT run here): B3.3 recipe-count (py-spy/strace WAIT_CS, target ~135->1-8); B4.1 MmelGreedyABHarness"
say "  byte-exact A/B; B5 collective+async overlap; B6 triple-check from cold. See mmel/L6_BUILD_PLAN.md."
say "=== L6 WIRE-IN A/B DONE $(date) ==="
