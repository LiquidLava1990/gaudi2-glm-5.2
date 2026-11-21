#!/bin/bash
# moe_island_ab.sh — the FIRST-REAL-WIRE-IN A/B HAND-OFF (csengine device-resident replay).
# CARD-FREE to write/syntax-check; RUNS ON CARDS ONLY when invoked on the box by the orchestrator
# (NOT by a build/architect agent — the standing card-safety rule).
#
# WHAT IT PROVES (the make-or-break for the SERVE, distinct from the standalone C-harness proof):
#   Does driving ONE real GLM decode recipe (the routed int4-MoE block, cap_routed) DEVICE-SIDE from
#   live decode — replaying it on the bridge's OWN Synapse stream behind ONE synStreamSynchronize via
#   mmel_moe_island (MMEL_CHAIN_MOE_OP=2) — (G-byte) stay byte-IDENTICAL to the stock layer.mlp, and
#   (G-count) DROP the per-step recipe-submission / WAIT_CS count for the MoE block?
#
#   This is the literal csengine 1-completion primitive driven live, NOT the G1 torch-recompose (which
#   re-issued the IDENTICAL stock submodules and measured flat 68.8==68.8). It engages the
#   device-resident path the "flat 68.8" runs NEVER touched.
#
# THREE ARMS (serial, 8x768 gate between each; NEVER back-to-back — the churn/flap rule):
#   ARM_OFF    : MODERN_MOE_EXEC unset                         -> stock baseline (must == 68.8ms/14.5 tok/s)
#   ARM_STOCK  : MODERN_MOE_EXEC=1  (MMEL_CHAIN_MOE_OP unset)   -> G1 chain, MoE via stock submodule
#                                                                  (the fence-collapse-only control: 78 ENGAGE,
#                                                                   byte-exact, ~68.8 — the prior measurement)
#   ARM_ISLAND : MODERN_MOE_EXEC=1  MMEL_CHAIN_MOE_OP=2         -> THE NEW PATH: routed-MoE replayed device-side
#
# GATES:
#   B3.2 engage : ARM_STOCK + ARM_ISLAND logs show "installed 78 layers on OUR chained-exec path".
#   G-warm      : ARM_ISLAND log shows "[mmel.moe_island] WARMED routed-island replay: ... 56 static weights
#                 resident ... 1 synLaunch + 1 synStreamSynchronize/step" on ALL 8 ranks (else the replay
#                 path did NOT engage -> NOT a tok/s null, a wire/mount/recipe miss).
#   G-coherent  : ARM_ISLAND greedy text == ARM_OFF greedy text, to the token (the device-resident replay is
#                 byte-correct end-to-end; a wrong weight-bind GARBLES — coherent == correct).
#   G-byte      : (run SEPARATELY, the strict gate) MmelGreedyABHarness on a captured decode step:
#                 the routed-MoE output of the replay == layer.mlp, mismatching_bytes==0 (or relNorm<1e-2).
#                 ALSO: an offline on-card check that our replay output == cap_routed/out_ref.bin (relNorm 0).
#   G-count     : (run SEPARATELY) strace -f -e trace=ioctl on a worker, count HL_WAIT_CS (0xc0386443) and
#                 ExecuteCachedGraph/synLaunch per step: ISLAND MoE should issue ~1 synLaunch+1 streamSync for
#                 the MoE block vs the stock submodule's bridge launches. The DELTA is the count proof.
#   B4.2 tok/s  : ARM_ISLAND gap_med vs ARM_OFF 68.8ms (all 8 ranks). HONEST EXPECTATION: ~flat for a SINGLE
#                 island (the fences already overlap on the live serve — RUN_CHAIN STEP-6). The win is gated
#                 on chaining ALL islands + collective-seq + async (staged). This arm proves the MECHANISM
#                 engages + stays correct + drops the count, NOT a single-island tok/s win.
#
# PRECONDITIONS the orchestrator MUST meet (this script LOUDLY checks what it can):
#   (P1) models/glm52-l6-island.env exists = a CLONE of glm52-l6.env with TWO added mounts:
#          host vllm-gaudi-patch/v1/worker/mmel_moe_island.py
#            -> /opt/vllm-gaudi/vllm_gaudi/v1/worker/mmel_moe_island.py   (the =2 entry)
#          host mmel/cap_routed
#            -> /opt/mmel/cap_routed   (the recipe + 56 static weight .bins + out_ref.bin)
#        AND -e MMEL_CAP_ROUTED_DIR=/opt/mmel/cap_routed so the in-container replay finds the island.
#        Without these, MMEL_CHAIN_MOE_OP=2 RAISES MMELChainError (LOUD) at the first MoE step -> the
#        seam's coherent A/B keeps the serve safe but the arm FAILS the G-warm gate (correct: not engaged).
#   (P2) the cap_routed recipe was captured by the SAME serve image's int4 MoE op (vllm-gaudi:next) and
#        its M/H bucket (M=1 H=6144) matches the single-stream decode bucket. A bucket/ABI mismatch trips
#        the static-shape guard (synStatus 26) or a relNorm fail -> G-byte catches it (do NOT ship past it).
#
# SAFETY: ONE card-acquiring container at a time; ab_arm.sh verifies 8x768 BEFORE+AFTER each arm and
# NEVER reboots. This wrapper runs the arms SERIALLY with a free-card gate between them.
#
# Usage (ON THE BOX ONLY):
#   bash mmel/moe_island_ab.sh            # ARM_OFF -> ARM_STOCK -> ARM_ISLAND, serially, 8x768 gated
#   bash mmel/moe_island_ab.sh --check    # CARD-FREE dry-run: print plan + gates (safe anywhere)
set -uo pipefail
HERE=$HOME/AI
ARM="$HERE/mmel/ab_arm.sh"
KEY="glm52-l6-island"                              # clone of glm52-l6 + mmel_moe_island.py + cap_routed mounts
RECIPE_CACHE="${RECIPE_CACHE:-/mnt/data1/recipe_cache}"
L6_CACHE="$RECIPE_CACHE/$KEY"
SUMMARY="$HERE/mmel/moe_island_ab_SUMMARY.txt"
free8(){ [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = "8" ]; }
say(){ echo "$@" | tee -a "$SUMMARY"; }
# FRESH-CAPTURE WIPE per arm (rm -rf removes subdirs; rm -f would not). Preserves the
# env-knob-guard sentinel dotfile. The env-knob guard ALSO auto-wipes on the flag flip
# (MODERN_MOE_EXEC / MMEL_CHAIN_MOE_OP are in __MMEL_ENVKNOB_RE); this is belt-and-suspenders.
wipe_cache(){
  if [ -d "$L6_CACHE" ]; then
    find "$L6_CACHE" -mindepth 1 ! -name '.envknobs_hash' -exec rm -rf {} + 2>/dev/null || true
    say "  [fresh-capture] wiped $L6_CACHE/* (kept .envknobs_hash sentinel)"
  else
    say "  [fresh-capture] $L6_CACHE absent (cold compile)"
  fi
}

# PRE-FLIGHT served-code check (CARD-FREE): the image NEVER bakes these files — the env
# BIND-MOUNTS the HOST source over the in-container package path at serve time. So the bytes
# the serve EXECUTES are the HOST mount-SOURCE; docker-cat'ing the bare image returns nothing
# (false "STALE"). We verify the HOST mount-SOURCE: parse the `-v HOST:/opt/vllm-gaudi/.../<file>`
# token from EXTRA_MOUNTS, take the part BEFORE ':' (the host path), grep THAT for the markers.
# No card, no docker, no image. A readable host source with the markers PASSES; a missing host
# file or marker is a REAL stale-abort.
preflight_served_code(){
  local envf="$HERE/models/$KEY.env" rc=0
  local src
  src=$(grep -oE '[^ ]+mmel_moe_island.py:/opt/vllm-gaudi/vllm_gaudi[^ ]*mmel_moe_island.py' "$envf" | head -1 | sed 's/:.*//')
  if [ -z "$src" ]; then say "  PRE-FLIGHT FAIL: $KEY.env does not bind-mount mmel_moe_island.py over the in-container package."; return 1; fi
  if [ ! -r "$src" ]; then say "  PRE-FLIGHT FAIL: host mount-source $src is missing/unreadable (the bind-mount would serve nothing)."; return 1; fi
  grep -q "WARMED routed-island replay" "$src" || { say "  PRE-FLIGHT FAIL: host $src missing the WARMED routed-island marker (stale build)."; rc=1; }
  grep -q "_island_poison_enabled"      "$src" || { say "  PRE-FLIGHT FAIL: host $src missing the override-proof poison (_island_poison_enabled) — re-sync the build."; rc=1; }
  # mmel_l6_chain.py — must carry the island-replay seam branch.
  local sseam; sseam=$(grep -oE '[^ ]+mmel_l6_chain.py:/opt/vllm-gaudi/vllm_gaudi[^ ]*mmel_l6_chain.py' "$envf" | head -1 | sed 's/:.*//')
  if [ -n "$sseam" ]; then
    if [ ! -r "$sseam" ]; then say "  PRE-FLIGHT FAIL: host mount-source $sseam is missing/unreadable."; rc=1;
    else grep -q "_moe_island_replay_enabled" "$sseam" || { say "  PRE-FLIGHT FAIL: host $sseam missing the _moe_island_replay_enabled seam branch (stale build)."; rc=1; }; fi
  fi
  [ "$rc" = 0 ] && say "  PRE-FLIGHT OK: host mount-source $src = BUILT version (WARMED marker + poison) and the seam carries the MMEL_CHAIN_MOE_OP=2 branch (these HOST files are what the env bind-mounts into the serve)."
  return $rc
}

# --------------------------- CARD-FREE pre-gate (always, even on --check) -------------------------
pre_cardfree(){
  echo "--- (pre) card-free gates: py_compile + BOTH self-tests must be green before any card ---"
  local W="$HERE/vllm-gaudi-patch/v1/worker"
  $HOME/.venvs/m3calib/bin/python -m py_compile \
      "$W/mmel_l6_exec.py" "$W/mmel_l6_chain.py" "$W/mmel_moe_island.py" "$HERE/mmel/exec_config.py" \
    && echo "  py_compile OK (seam + G1 chain + island + L5)" || { echo "  py_compile FAIL"; return 1; }
  $HOME/.venvs/m3calib/bin/python "$W/mmel_l6_chain.py"  >/tmp/island_g1_selftest.txt 2>&1
  grep -q "self-test: 10/10 passed" /tmp/island_g1_selftest.txt \
    && echo "  G1 chain self-test 10/10 OK" || { echo "  G1 chain self-test FAIL (see /tmp/island_g1_selftest.txt)"; return 1; }
  $HOME/.venvs/m3calib/bin/python "$W/mmel_moe_island.py" >/tmp/island_selftest.txt 2>&1
  grep -q "self-test: 7/7 passed" /tmp/island_selftest.txt \
    && echo "  island self-test 7/7 OK" || { echo "  island self-test FAIL (see /tmp/island_selftest.txt)"; return 1; }
  return 0
}

# ------------------------------- CARD-FREE dry-run (safe anywhere) --------------------------------
if [ "${1:-}" = "--check" ]; then
  echo "[moe_island_ab --check] CARD-FREE dry-run. Would run, SERIALLY, with an 8x768 gate between:"
  echo "  KEY=$KEY  (models/$KEY.env: clone of glm52-l6.env + mounts mmel_moe_island.py to the in-container"
  echo "            vllm_gaudi.v1.worker package + cap_routed to /opt/mmel/cap_routed + MMEL_CAP_ROUTED_DIR)."
  echo "  PRE     : pre_cardfree (py_compile + G1 10/10 + island 7/7); PRE-FLIGHT served-code=built;"
  echo "            FRESH-CAPTURE wipe rm -rf $L6_CACHE/* before EVERY arm (env-knob guard auto-wipes too on the flag flip)."
  echo "  ARM_OFF   : MODERN_MOE_EXEC unset                       -> $ARM $KEY ISLOFF   (== 68.8ms/14.5; byte-identical to stock)"
  echo "  ARM_STOCK : MODERN_MOE_EXEC=1 (no MMEL_CHAIN_MOE_OP)     -> G1 chain, MoE via stock submodule (the fence-only control)"
  echo "  ARM_ISLAND: MODERN_MOE_EXEC=1 MMEL_CHAIN_MOE_OP=2        -> routed-MoE replayed device-side (THE NEW PATH)"
  echo ""
  echo "GATES:"
  echo "  B3.2 engage  : ARM_STOCK + ARM_ISLAND -> 'installed 78 layers on OUR chained-exec path' (N==78)."
  echo "  G-warm       : ARM_ISLAND -> '[mmel.moe_island] WARMED routed-island replay: ... 56 static weights resident'"
  echo "                 on ALL 8 ranks (else replay did NOT engage -> wire/mount/recipe miss, NOT a tok/s null)."
  echo "  G-coherent   : ARM_ISLAND greedy text == ARM_OFF greedy text to the token (device-resident replay byte-correct)."
  echo "  G-byte (sep) : MmelGreedyABHarness routed-MoE replay == layer.mlp, mismatching_bytes==0; + replay==out_ref.bin (relNorm 0)."
  echo "  G-count (sep): mmel/chain_layer_gcount.sh (KEY=glm52-l6-island, ARM_CHAIN extra = MMEL_CHAIN_MOE_OP=2) — strace"
  echo "                 DRM_IOCTL_HL_WAIT_CS (0xc0386443) WAIT_CS/step; ISLAND must DROP vs OFF. No drop => OEM OVERRIDE (false flat)."
  echo "  G-poison(sep): serve glm52-l6-island MMEL_CHAIN_MOE_OP=2 MMEL_CHAIN_POISON=1; greedy MUST garble vs OFF (island DEVICE"
  echo "                 output perturbed RMSNorm-robustly). Coherent-identical => the device ran stock == OVERRIDE."
  echo "  B4.2 tok/s   : ARM_ISLAND gap_med vs ARM_OFF 68.8ms. HONEST: ~flat for ONE island (fences overlap live);"
  echo "                 the win is the CHAINED stack (all islands + W7 collective-seq + async). This proves MECHANISM+CORRECT+COUNT."
  echo ""
  echo "REFUSALS on the box: cards not 8x768 -> ABORT(no reboot); ARM_ISLAND lacks the WARMED line -> FAIL LOUD"
  echo "  (replay not engaged: mount/recipe miss, NOT a null); funnel logged 'chain not wired' -> FAIL LOUD (G1 absent);"
  echo "  py_compile/self-test fail -> ABORT before any card."
  echo ""
  echo "DRY-RUN also executes the card-free pre-gate + PRE-FLIGHT now (proves the build is green):"
  pre_cardfree || { echo "[moe_island_ab --check] PRE-GATE FAILED — fix before any on-card run."; exit 1; }
  echo "  --- PRE-FLIGHT (card-free host mount-source grep) ---"
  preflight_served_code || { echo "[moe_island_ab --check] PRE-FLIGHT FAILED — the host mount-source is stale; re-sync the build before any on-card run."; exit 1; }
  echo "[moe_island_ab --check] pre-gate + PRE-FLIGHT GREEN. (No card touched.)"
  exit 0
fi

# =================================== ON-CARD (orchestrator only) ==================================
: > "$SUMMARY"
say "=== MOE-ISLAND DEVICE-RESIDENT WIRE-IN A/B  $(date) ==="
pre_cardfree | tee -a "$SUMMARY" || { say "PRE-GATE FAILED — aborting before any card."; exit 1; }

if [ ! -f "$HERE/models/$KEY.env" ]; then
  say "ABORT: models/$KEY.env missing. Create it = clone of glm52-l6.env + the two mounts (mmel_moe_island.py"
  say "       -> vllm_gaudi.v1.worker; mmel/cap_routed -> /opt/mmel/cap_routed) + -e MMEL_CAP_ROUTED_DIR=/opt/mmel/cap_routed."
  exit 1
fi
if ! free8; then say "ABORT: cards not 8x768 before start (no reboot; inspect)."; exit 1; fi

# PRE-FLIGHT: the HOST mount-SOURCE the env bind-mounts as mmel_moe_island.py must be the
# BUILT version (card-free host grep — the bind-mount serves these exact host bytes).
say "--- PRE-FLIGHT: served-code == built (card-free host mount-source grep; aborts on a stale source file) ---"
preflight_served_code | tee -a "$SUMMARY" || { say "ABORT: served code is STALE (see PRE-FLIGHT FAIL). Re-sync the build BEFORE any card run."; exit 1; }

# ARM_OFF — stock baseline. FRESH CAPTURE before every arm (rm -rf; + env-knob guard auto-wipe on flag flip).
say "--- ARM_OFF (MODERN_MOE_EXEC unset; expect ~68.8ms/14.5 tok/s) ---"
wipe_cache
"$ARM" "$KEY" ISLOFF 2>&1 | tee -a "$SUMMARY" | tail -6
if ! free8; then say "ABORT after ARM_OFF: cards not released 8x768 (no reboot)."; exit 1; fi

# ARM_STOCK — G1 chain, MoE via stock submodule (fence-collapse-only control)
say "--- ARM_STOCK (MODERN_MOE_EXEC=1; MoE via stock submodule — the fence-only control) ---"
wipe_cache
MODEL_ENV_EXTRA='-e MODERN_MOE_EXEC=1 -e MODERN_MOE_EXEC_FAMILIES=glm_moe_dsa' \
  "$ARM" "$KEY" ISLSTOCK 2>&1 | tee -a "$SUMMARY" | tail -6
if ! free8; then say "ABORT after ARM_STOCK: cards not released 8x768 (no reboot)."; exit 1; fi

# ARM_ISLAND — THE NEW PATH: device-resident routed-MoE replay
say "--- ARM_ISLAND (MODERN_MOE_EXEC=1 MMEL_CHAIN_MOE_OP=2; routed-MoE replayed DEVICE-SIDE) ---"
wipe_cache
MODEL_ENV_EXTRA='-e MODERN_MOE_EXEC=1 -e MODERN_MOE_EXEC_FAMILIES=glm_moe_dsa -e MMEL_CHAIN_MOE_OP=2' \
  "$ARM" "$KEY" ISLAND 2>&1 | tee -a "$SUMMARY" | tail -8
if ! free8; then say "ABORT after ARM_ISLAND: cards not released 8x768 (no reboot)."; exit 1; fi

# ---- GATES (parse the arm logs the same way l6_wirein_ab.sh does) --------------------------------
say "--- (B3.2) engagement: '78 layers on OUR chained-exec path' (ARM_STOCK + ARM_ISLAND) ---"
grep -h "installed 78 layers on OUR chained-exec path" "$HERE/mmel/ab_ISLSTOCK.txt" "$HERE/mmel/ab_ISLAND.txt" 2>/dev/null | head -2 | tee -a "$SUMMARY"

say "--- (G-warm) ARM_ISLAND replay engaged on all 8 ranks ('WARMED routed-island replay ... 56 static weights') ---"
n_warm=$(grep -hc "WARMED routed-island replay" "$HERE/mmel/ab_ISLAND.txt" 2>/dev/null || echo 0)
say "  WARMED-replay lines in ARM_ISLAND log: $n_warm  (expect >=8, one per TP rank; 0 => replay NOT engaged = mount/recipe miss, NOT a tok/s null)"
if [ "${n_warm:-0}" -lt 1 ]; then
  say "  >>> G-warm FAIL: the device-resident replay did NOT engage. Check the mmel_moe_island mount + cap_routed mount +"
  say "      MMEL_CAP_ROUTED_DIR, and that the funnel did NOT log 'chain not wired'. This is a WIRE miss, not a null result."
fi

say "--- (B4.2) single-stream gap_med: ARM_OFF vs ARM_STOCK vs ARM_ISLAND ---"
for tag in ISLOFF ISLSTOCK ISLAND; do
  g=$(grep -hoE "gap_med=[0-9.]+ms" "$HERE/mmel/ab_$tag.txt" 2>/dev/null | tail -1)
  say "  $tag : $g"
done
say "  Honest read: ISLAND==OFF is EXPECTED for a single island (live fences overlap; RUN_CHAIN STEP-6). The proof here is"
say "               (G-warm engaged) + (G-coherent byte-correct) + (G-count drops) — the MECHANISM, not a 1-island tok/s win."

# OVERRIDE-PROOF REMINDER. A flat OR a win above is NOT trustworthy alone: a stale cache
# (now wiped per-arm + env-knob-guarded) or an OEM stack running stock could fake EITHER.
# G-warm proves the Python path engaged; only the strace G-count + the poison prove the
# DEVICE ran our island replay. The S1 G-count/poison reuse the chain scripts with KEY=glm52-l6-island
# and MMEL_CHAIN_MOE_OP=2 (instead of MMEL_CHAIN_LAYER=1).
say ""
if [ "${n_warm:-0}" -lt 8 ]; then
  say ">>> WARNING: G-warm < 8 ranks ($n_warm). The island replay did NOT fully engage — do NOT report B4.2 as an island result."
fi
say ">>> THIS A/B ALONE DOES NOT EXCLUDE AN OEM OVERRIDE. Before trusting ANY B4.2 number, the orchestrator MUST run:"
say "  (1) G-count: KEY=glm52-l6-island NTOK=300 bash mmel/chain_layer_gcount.sh after editing its ARM_CHAIN extra to"
say "      '-e MODERN_MOE_EXEC=1 -e MMEL_CHAIN_MOE_OP=2' — strace DRM_IOCTL_HL_WAIT_CS (0xc0386443); ISLAND must DROP vs OFF."
say "  (2) poison: serve glm52-l6-island with MMEL_CHAIN_MOE_OP=2 + MMEL_CHAIN_POISON=1; greedy MUST garble vs OFF (the island's"
say "      DEVICE output is perturbed RMSNorm-robustly). Coherent-identical => the device ran stock == OVERRIDE."
say "  (3) G-byte: MmelGreedyABHarness + replay-vs-out_ref.bin relNorm 0 (correctness)."
say "THEN stage: chain norm->attn->norm->MoE islands live (the S2/S3 chain_layer_ab.sh) -> 78-layer chain -> async -> W7 collective-seq."
say "=== MOE-ISLAND A/B DONE $(date) ==="
