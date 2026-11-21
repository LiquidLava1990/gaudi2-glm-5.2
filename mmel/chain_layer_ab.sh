#!/bin/bash
# chain_layer_ab.sh — the S2/S3 A/B HAND-OFF (device-resident FULL 7-island decoder-layer chain).
# CARD-FREE to write/syntax-check + the pre-gate; RUNS ON CARDS ONLY when invoked on the box by the
# orchestrator (NOT by a build/architect agent — the standing card-safety rule).
#
# WHAT IT PROVES (the S2/S3 structural-collapse make-or-break, past S1's single MoE island):
#   Does driving the WHOLE decoder layer (norm->q/kv->MLA->o_proj->norm->MoE = 7 captured islands)
#   DEVICE-SIDE from live decode — replaying all 7 on the bridge's OWN Synapse stream behind ONE
#   synStreamSynchronize (live-fed linear spine + staged pre-attention branch) via mmel_chain_layer
#   (MMEL_CHAIN_LAYER=1) — (G-warm) ENGAGE on all 8 ranks, (G-count) collapse the per-layer WAIT_CS /
#   recipe-submission count (~135/forward -> toward 1/layer * 78), (G-byte) reproduce a 7-step SERIAL
#   CONTROL byte-for-byte, and (B4.2) does the step drop below 68.8 ms?
#
#   This is the C-harness STEP-4 result (7 islands -> 1 fence, byte-IDENTICAL to a 7-step serial control,
#   relNorm 0.0) now driven INSIDE a live vLLM decode step — the structural substrate for S4 (async
#   layer-pipeline) + S5 (W7 collective-seq) where the single-stream tok/s payoff (if any) lives.
#
# THREE ARMS (serial, 8x768 gate between each; NEVER back-to-back — the churn/flap rule):
#   ARM_OFF    : MODERN_MOE_EXEC unset                       -> stock baseline (must == 68.8ms/14.5 tok/s)
#   ARM_STOCK  : MODERN_MOE_EXEC=1 (MMEL_CHAIN_LAYER unset)   -> G1 op-for-op chain, stock submodules
#                                                                (the fence-collapse-only control: 78 ENGAGE,
#                                                                 byte-exact, ~68.8 — the prior measurement)
#   ARM_CHAIN  : MODERN_MOE_EXEC=1 MMEL_CHAIN_LAYER=1         -> THE NEW PATH: the 7-island layer chain device-side
#
# GATES:
#   B3.2 engage : ARM_STOCK + ARM_CHAIN logs show "installed 78 layers on OUR chained-exec path".
#   G-warm      : ARM_CHAIN log shows "[mmel.chain_layer] WARMED 7-island decode-layer chain: 7 islands resident
#                 (3 LIVE-fed spine edges, 3 STAGED branch edges)" on ALL 8 ranks (else the chain did NOT
#                 engage -> a wire/mount/recipe miss, NOT a tok/s null — the script flags it LOUD).
#   G-coherent  : ARM_CHAIN greedy text — HONEST CAVEAT: the staged-branch chain is byte-exact vs a SERIAL
#                 CONTROL, NOT vs live stock end-to-end (the q_nope MLA consumes is the captured one, not
#                 this-step's live q_proj OUT — that is S3-FULL). So ARM_CHAIN greedy text is NOT expected to
#                 match ARM_OFF token-for-token; what IS expected is that the serve stays UP + coherent-shaped
#                 (the seam's coherent A/B keeps it safe). The strict correctness gate is G-byte below.
#   G-byte (sep): the strict gate, run SEPARATELY via mmel/chain_layer_byteexact.sh — on-card, replay the SAME
#                 7-island chain in the standalone C harness (route2_chain_multi --autofeed) and compare the
#                 1-fence chained output to the 7-step SERIAL control: mismatching_bytes==0 (relNorm 0.0,
#                 cmp + equal sha256). This is the in-serve chain's math, proven byte-exact against the serial
#                 control (the SAME P2 gate RUN_CHAIN STEP-4 passed). The chain module replays the IDENTICAL
#                 recipes the C harness does, so the C-harness P2 IS the in-serve chain's correctness arbiter.
#   G-count (sep): strace -f -e trace=ioctl on a worker, count HL_WAIT_CS (0xc0386443) + synLaunch/
#                 ExecuteCachedGraph per step. The stock single-stream forward issues ~135 recipe submissions/
#                 step (glm52-single-stream-rootcause); ARM_CHAIN should issue ~1 synStreamSynchronize per
#                 LAYER for the chained islands (78 * 1 + the un-chained ops). The DELTA is the structural
#                 count-collapse proof — the thing the "flat 68.8" stub NEVER produced.
#   B4.2 tok/s  : ARM_CHAIN gap_med vs ARM_OFF 68.8ms (all 8 ranks). HONEST EXPECTATION: a single chained
#                 LAYER may be ~flat (the live fences already overlap — RUN_CHAIN STEP-6); the structural win
#                 is S4 (async pipeline filling within-chain idle) + S5 (collective-seq). This arm proves the
#                 7-island chain ENGAGES + collapses the count + is byte-exact vs the serial control. If
#                 gap_med DOES drop below 68.8 here, that is the fence-collapse floor (~61.5 ms standalone)
#                 finally served — report it; do NOT claim it is the structural win (that needs S4/S5).
#
# PRECONDITIONS the orchestrator MUST meet (this script LOUDLY checks what it can):
#   (P1) models/glm52-l6-chain.env exists = a CLONE of glm52-l6-island.env + the mmel_chain_layer.py mount
#        + MMEL_CAP_DIR=$HOME/AI/mmel (the cap_* dirs are reachable via the existing mmel/ mount).
#   (P2) ALL 7 cap_* recipes were captured by THIS serve image's ops (vllm-gaudi:next) at the M=1 H=6144
#        single-stream bucket (RUN_CHAIN STEP-4 captured them). A bucket/ABI mismatch trips the static-shape
#        guard or the edge-size sanity -> G-byte / G-warm catch it. Do NOT ship past a relNorm fail.
#
# SAFETY: ONE card-acquiring container at a time; ab_arm.sh verifies 8x768 BEFORE+AFTER each arm and NEVER
# reboots. This wrapper runs the arms SERIALLY with a free-card gate between them.
#
# Usage (ON THE BOX ONLY):
#   bash mmel/chain_layer_ab.sh            # ARM_OFF -> ARM_STOCK -> ARM_CHAIN, serially, 8x768 gated
#   bash mmel/chain_layer_ab.sh --check    # CARD-FREE dry-run: print plan + gates (safe anywhere)
set -uo pipefail
HERE=$HOME/AI
ARM="$HERE/mmel/ab_arm.sh"
KEY="glm52-l6-chain"                              # clone of glm52-l6-island + mmel_chain_layer.py mount
RECIPE_CACHE="${RECIPE_CACHE:-/mnt/data1/recipe_cache}"
L6_CACHE="$RECIPE_CACHE/$KEY"
SUMMARY="$HERE/mmel/chain_layer_ab_SUMMARY.txt"
free8(){ [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = "8" ]; }
say(){ echo "$@" | tee -a "$SUMMARY"; }
# FRESH-CAPTURE WIPE: every arm wipes the recipe cache for KEY before serving so NO
# stale recipe can replay (a flat-OR-win faked by a warm cache). rm -rf removes
# subdirs too (rm -f would not); the env-knob-guard sentinel dotfile is preserved
# (it is rewritten on the next serve) so the companion guard's state is untouched.
wipe_cache(){
  if [ -d "$L6_CACHE" ]; then
    find "$L6_CACHE" -mindepth 1 ! -name '.envknobs_hash' -exec rm -rf {} + 2>/dev/null || true
    say "  [fresh-capture] wiped $L6_CACHE/* (kept .envknobs_hash sentinel)"
  else
    say "  [fresh-capture] $L6_CACHE absent (nothing to wipe; cold compile)"
  fi
}

# PRE-FLIGHT served-code check (CARD-FREE): the image NEVER bakes these files — the env
# BIND-MOUNTS the HOST source over the in-container package path at serve time (EXTRA_MOUNTS
# `-v HOST:DEST`). So the bytes the serve EXECUTES are exactly the HOST mount-SOURCE file, and
# docker-cat'ing the bare image returns nothing (false "STALE"). We therefore verify the HOST
# MOUNT-SOURCE: parse the `-v HOST:/opt/vllm-gaudi/.../<file>` token out of the env's
# EXTRA_MOUNTS, take the part BEFORE the ':' (the host path), and grep THAT file for the built
# markers. No card, no docker, no image — just the file the bind-mount will serve. A readable
# host source carrying the markers PASSES; a missing host file or a missing marker is a REAL
# stale-abort. ABORT the whole A/B on a real stale.
preflight_served_code(){
  local envf="$HERE/models/$KEY.env" rc=0
  # mmel_chain_layer.py — must carry the LAYER branch markers + the override poison.
  local src_chain
  src_chain=$(grep -oE '[^ ]+mmel_chain_layer.py:/opt/vllm-gaudi/vllm_gaudi[^ ]*mmel_chain_layer.py' "$envf" | head -1 | sed 's/:.*//')
  if [ -z "$src_chain" ]; then say "  PRE-FLIGHT FAIL: $KEY.env does not bind-mount mmel_chain_layer.py over the in-container package."; return 1; fi
  if [ ! -r "$src_chain" ]; then say "  PRE-FLIGHT FAIL: host mount-source $src_chain is missing/unreadable (the bind-mount would serve nothing)."; return 1; fi
  grep -q "class LayerChainPlan"               "$src_chain" || { say "  PRE-FLIGHT FAIL: host $src_chain has NO LayerChainPlan (stale build)."; rc=1; }
  grep -q "WARMED 7-island decode-layer chain"  "$src_chain" || { say "  PRE-FLIGHT FAIL: host $src_chain missing the WARMED 7-island marker (stale build)."; rc=1; }
  grep -q "_chain_poison_enabled"               "$src_chain" || { say "  PRE-FLIGHT FAIL: host $src_chain missing the override-proof poison (_chain_poison_enabled) — re-sync the build."; rc=1; }
  # mmel_l6_chain.py — must carry the MMEL_CHAIN_LAYER seam branch.
  local src_seam
  src_seam=$(grep -oE '[^ ]+mmel_l6_chain.py:/opt/vllm-gaudi/vllm_gaudi[^ ]*mmel_l6_chain.py' "$envf" | head -1 | sed 's/:.*//')
  if [ -n "$src_seam" ]; then
    if [ ! -r "$src_seam" ]; then say "  PRE-FLIGHT FAIL: host mount-source $src_seam is missing/unreadable."; rc=1;
    else grep -q "_chain_layer_enabled" "$src_seam" || { say "  PRE-FLIGHT FAIL: host $src_seam missing the _chain_layer_enabled seam branch (stale build)."; rc=1; }; fi
  fi
  [ "$rc" = 0 ] && say "  PRE-FLIGHT OK: host mount-source $src_chain = BUILT version (LayerChainPlan + WARMED marker + poison) and the seam carries the MMEL_CHAIN_LAYER branch (these HOST files are what the env bind-mounts into the serve)."
  return $rc
}

# --------------------------- CARD-FREE pre-gate (always, even on --check) -------------------------
pre_cardfree(){
  echo "--- (pre) card-free gates: py_compile + ALL self-tests must be green before any card ---"
  local W="$HERE/vllm-gaudi-patch/v1/worker"
  $HOME/.venvs/m3calib/bin/python -m py_compile \
      "$W/mmel_l6_exec.py" "$W/mmel_l6_chain.py" "$W/mmel_moe_island.py" "$W/mmel_chain_layer.py" "$HERE/mmel/exec_config.py" \
    && echo "  py_compile OK (seam + G1 chain + island + LAYER-chain + L5)" || { echo "  py_compile FAIL"; return 1; }
  $HOME/.venvs/m3calib/bin/python "$W/mmel_l6_chain.py"  >/tmp/chain_g1_selftest.txt 2>&1
  grep -q "self-test: 11/11 passed" /tmp/chain_g1_selftest.txt \
    && echo "  G1 chain self-test 11/11 OK (incl. C10 MMEL_CHAIN_STATIC gate)" || { echo "  G1 chain self-test FAIL (see /tmp/chain_g1_selftest.txt)"; return 1; }
  $HOME/.venvs/m3calib/bin/python "$W/mmel_chain_layer.py" >/tmp/chain_layer_selftest.txt 2>&1
  grep -q "self-test: 15/15 passed" /tmp/chain_layer_selftest.txt \
    && echo "  LAYER-chain self-test 15/15 OK (incl. E11 static gate + E12 sub-chain B plan + E13 coverage + E14 BYTE-EXACT-vs-STOCK o_proj + E15 off-card guard)" || { echo "  LAYER-chain self-test FAIL (see /tmp/chain_layer_selftest.txt)"; return 1; }
  return 0
}

# ------------------------------- CARD-FREE dry-run (safe anywhere) --------------------------------
if [ "${1:-}" = "--check" ]; then
  echo "[chain_layer_ab --check] CARD-FREE dry-run. Would run, SERIALLY, with an 8x768 gate between:"
  echo "  KEY=$KEY  (models/$KEY.env: clone of glm52-l6-island.env + the mmel_chain_layer.py mount + MMEL_CAP_DIR)."
  echo "  PRE     : pre_cardfree (py_compile + G1 10/10 + LAYER-chain 10/10 incl. E9 poison + E10 coverage); PRE-FLIGHT served-code=built;"
  echo "            FRESH-CAPTURE wipe rm -rf $L6_CACHE/* before EVERY arm (env-knob guard auto-wipes too on the flag flip)."
  echo "  ARM_OFF   : MODERN_MOE_EXEC unset                     -> $ARM $KEY CHAINOFF   (== 68.8ms/14.5; byte-identical to stock)"
  echo "  ARM_STOCK : MODERN_MOE_EXEC=1 (no MMEL_CHAIN_LAYER)    -> G1 op-for-op chain, stock submodules (the fence-only control)"
  echo "  ARM_CHAIN : MODERN_MOE_EXEC=1 MMEL_CHAIN_LAYER=1       -> 7-island decoder-layer chain device-side (THE NEW PATH)"
  echo ""
  echo "GATES:"
  echo "  B3.2 engage  : ARM_STOCK + ARM_CHAIN -> 'installed 78 layers on OUR chained-exec path' (N==78)."
  echo "  G-warm       : ARM_CHAIN -> '[mmel.chain_layer] WARMED 7-island decode-layer chain: 7 islands resident"
  echo "                 (3 LIVE-fed spine edges, 3 STAGED branch edges)' on ALL 8 ranks (else NOT engaged -> mount/recipe miss)."
  echo "  G-byte (sep) : mmel/chain_layer_byteexact.sh — the in-serve chain's recipes replayed in route2_chain_multi"
  echo "                 --autofeed: 1-fence chain == 7-step SERIAL control, mismatching_bytes==0 (relNorm 0.0, cmp+sha256)."
  echo "  G-count (sep): mmel/chain_layer_gcount.sh — THE OEM-OVERRIDE DISCRIMINATOR: strace -f the rank-0 worker for ioctl"
  echo "                 DRM_IOCTL_HL_WAIT_CS (0xc0386443), WAIT_CS/step. ARM_OFF ~135; ARM_CHAIN must DROP HARD (>=20%)."
  echo "                 CHAIN ~= OFF (no drop) => an OEM/stock path OVERRODE the chain == a FALSE FLAT (counted at the"
  echo "                 kernel ioctl boundary, so NO library can fake it). This is the decisive 'did the engine drive the device' gate."
  echo "  G-poison(sep): mmel/chain_layer_poison.sh — arm MMEL_CHAIN_POISON=1 on ARM_CHAIN; greedy text MUST garble (the chain's"
  echo "                 DEVICE output is perturbed RMSNorm-robustly). COHERENT-identical-to-OFF => override (the device ran stock)."
  echo "  B4.2 tok/s   : ARM_CHAIN gap_med vs ARM_OFF 68.8ms. HONEST: a single chained LAYER may be ~flat (fences overlap live);"
  echo "                 the structural win is S4 (async pipeline) + S5 (collective-seq). This proves ENGAGE + COUNT + BYTE-EXACT."
  echo ""
  echo "HONEST SCOPE: the pre-attention branch (norm->q/kv->MLA) is STAGED -> ARM_CHAIN is byte-exact vs the SERIAL CONTROL"
  echo "  (the C-harness P2 gate), NOT vs live stock end-to-end (that is S3-FULL: in-graph split/RoPE/gather). ARM_CHAIN"
  echo "  greedy text is therefore NOT expected to match ARM_OFF token-for-token; the strict correctness gate is G-byte."
  echo ""
  echo "REFUSALS on the box: cards not 8x768 -> ABORT(no reboot); ARM_CHAIN lacks the WARMED line -> FAIL LOUD"
  echo "  (chain not engaged: mount/recipe miss, NOT a null); funnel logged 'chain not wired' -> FAIL LOUD (G1 absent);"
  echo "  py_compile/self-test fail -> ABORT before any card."
  echo ""
  echo "DRY-RUN also executes the card-free pre-gate + PRE-FLIGHT now (proves the build is green):"
  pre_cardfree || { echo "[chain_layer_ab --check] PRE-GATE FAILED — fix before any on-card run."; exit 1; }
  echo "  --- PRE-FLIGHT (card-free host mount-source grep) ---"
  preflight_served_code || { echo "[chain_layer_ab --check] PRE-FLIGHT FAILED — the host mount-source is stale; re-sync the build before any on-card run."; exit 1; }
  echo "[chain_layer_ab --check] pre-gate + PRE-FLIGHT GREEN. (No card touched.)"
  exit 0
fi

# =================================== ON-CARD (orchestrator only) ==================================
: > "$SUMMARY"
say "=== CHAIN-LAYER DEVICE-RESIDENT 7-ISLAND A/B  $(date) ==="
pre_cardfree | tee -a "$SUMMARY" || { say "PRE-GATE FAILED — aborting before any card."; exit 1; }

if [ ! -f "$HERE/models/$KEY.env" ]; then
  say "ABORT: models/$KEY.env missing. Create it = clone of glm52-l6-island.env + the mmel_chain_layer.py"
  say "       mount (-> vllm_gaudi.v1.worker) + -e MMEL_CAP_DIR=$HOME/AI/mmel."
  exit 1
fi
if ! free8; then say "ABORT: cards not 8x768 before start (no reboot; inspect)."; exit 1; fi

# PRE-FLIGHT: the HOST mount-SOURCE the env bind-mounts as mmel_chain_layer.py must be the
# BUILT version (card-free host grep — the bind-mount serves these exact host bytes, the image
# bakes nothing). A stale host source => ARM_CHAIN is a false flat. ABORT.
say "--- PRE-FLIGHT: served-code == built (card-free host mount-source grep; aborts on a stale source file) ---"
preflight_served_code | tee -a "$SUMMARY" || { say "ABORT: served code is STALE (see PRE-FLIGHT FAIL above). Re-sync the build BEFORE any card run."; exit 1; }

# ARM_OFF — stock baseline.  FRESH CAPTURE: wipe the recipe cache before EVERY arm so no
# stale recipe can replay (a flat/win faked by a warm cache). The env-knob guard ALSO
# auto-wipes on the flag flip (MODERN_MOE_EXEC / MMEL_CHAIN_LAYER are in __MMEL_ENVKNOB_RE);
# this explicit wipe is belt-and-suspenders and covers the cold-first-serve sentinel case.
say "--- ARM_OFF (MODERN_MOE_EXEC unset; expect ~68.8ms/14.5 tok/s) ---"
wipe_cache
"$ARM" "$KEY" CHAINOFF 2>&1 | tee -a "$SUMMARY" | tail -6
if ! free8; then say "ABORT after ARM_OFF: cards not released 8x768 (no reboot)."; exit 1; fi

# ARM_STOCK — G1 op-for-op chain, stock submodules (fence-collapse-only control)
say "--- ARM_STOCK (MODERN_MOE_EXEC=1; G1 op-for-op chain — the fence-only control) ---"
wipe_cache
MODEL_ENV_EXTRA='-e MODERN_MOE_EXEC=1 -e MODERN_MOE_EXEC_FAMILIES=glm_moe_dsa' \
  "$ARM" "$KEY" CHAINSTOCK 2>&1 | tee -a "$SUMMARY" | tail -6
if ! free8; then say "ABORT after ARM_STOCK: cards not released 8x768 (no reboot)."; exit 1; fi

# ARM_CHAIN — THE NEW PATH: the 7-island decoder-layer chain device-side
say "--- ARM_CHAIN (MODERN_MOE_EXEC=1 MMEL_CHAIN_LAYER=1; 7-island decoder-layer chain DEVICE-SIDE) ---"
wipe_cache
MODEL_ENV_EXTRA='-e MODERN_MOE_EXEC=1 -e MODERN_MOE_EXEC_FAMILIES=glm_moe_dsa -e MMEL_CHAIN_LAYER=1' \
  "$ARM" "$KEY" CHAIN 2>&1 | tee -a "$SUMMARY" | tail -8
if ! free8; then say "ABORT after ARM_CHAIN: cards not released 8x768 (no reboot)."; exit 1; fi

# ---- GATES (parse the arm logs the same way moe_island_ab.sh does) -------------------------------
say "--- (B3.2) engagement: '78 layers on OUR chained-exec path' (ARM_STOCK + ARM_CHAIN) ---"
grep -h "installed 78 layers on OUR chained-exec path" "$HERE/mmel/ab_CHAINSTOCK.txt" "$HERE/mmel/ab_CHAIN.txt" 2>/dev/null | head -2 | tee -a "$SUMMARY"

say "--- (G-warm) ARM_CHAIN 7-island chain engaged on all 8 ranks ('WARMED 7-island decode-layer chain') ---"
n_warm=$(grep -hc "WARMED 7-island decode-layer chain" "$HERE/mmel/ab_CHAIN.txt" 2>/dev/null || echo 0)
n_warm=${n_warm//[!0-9]/}; n_warm=${n_warm:-0}
# The captured-bucket routing breadcrumbs (the 2026-06-22 fix): CHAIN-ENGAGE = the chain
# drove the M=1 decode bucket; CHAIN-DELEGATE = prefill/non-M=1 ran the G1 spine (NOT a
# silent stock pass). Surface BOTH so the operator sees the division of labor.
n_engage=$(grep -hc "CHAIN-ENGAGE" "$HERE/mmel/ab_CHAIN.txt" 2>/dev/null || echo 0); n_engage=${n_engage//[!0-9]/}; n_engage=${n_engage:-0}
n_deleg=$(grep -hc "CHAIN-DELEGATE" "$HERE/mmel/ab_CHAIN.txt" 2>/dev/null || echo 0); n_deleg=${n_deleg//[!0-9]/}; n_deleg=${n_deleg:-0}
# The chain's own LOUD shape-refusal (a MISMATCHED M=1 capture, not prefill): if this
# fires the bucket the chain CLAIMED to cover did not match -> a real capture/bucket bug.
n_shapeerr=$(grep -hc "MmelChainLayerShapeError" "$HERE/mmel/ab_CHAIN.txt" 2>/dev/null || echo 0); n_shapeerr=${n_shapeerr//[!0-9]/}; n_shapeerr=${n_shapeerr:-0}
say "  WARMED-chain lines in ARM_CHAIN log: $n_warm  (expect >=8, one per TP rank)"
say "  CHAIN-ENGAGE (decode bucket -> chain): $n_engage ; CHAIN-DELEGATE (prefill/non-M=1 -> G1): $n_deleg ; chain shape-refusals (BAD if >0 with this fix): $n_shapeerr"

# ── HARD ABORT on a 0-WARMED outcome (the 2026-06-22 false-flat guard) ──────────────────
# A 0-WARMED ARM_CHAIN is NOT a tok/s flat — it means the device-resident chain NEVER ran
# the decode bucket (a mount/recipe/bucket miss), and the served decode silently ran STOCK
# underneath (that is exactly the false-null the owner refuses). With the captured-bucket
# routing fix in place, prefill correctly delegates to G1 (CHAIN-DELEGATE) WITHOUT crashing,
# so the M=1 decode step MUST reach the chain and warm. If it did not, FAIL HARD and do NOT
# let the B4.2 gap_med below be read as a chain result.
if [ "${n_warm:-0}" -lt 8 ]; then
  say ""
  say ">>> G-warm HARD FAIL: ARM_CHAIN warmed the 7-island chain on $n_warm/8 ranks (need 8). The device-resident chain did"
  say "    NOT drive the M=1 decode bucket on every rank => the served decode ran STOCK underneath == a FALSE FLAT, NOT a"
  say "    tok/s null. Triage in order:"
  if [ "${n_shapeerr:-0}" -gt 0 ]; then
    say "      * $n_shapeerr MmelChainLayerShapeError: the chain CLAIMED a bucket whose byte size != the captured M=1 norm"
    say "        input. The captures are at the WRONG bucket (or MMEL_CAP_DIR points at a stale set). Re-capture at M=1 H=6144."
  fi
  if [ "${n_engage:-0}" -lt 1 ]; then
    say "      * 0 CHAIN-ENGAGE: no forward matched the captured M=1 decode bucket. Either the served decode bucket differs"
    say "        (check VLLM_DECODE_BS_BUCKET_MIN=1 / max-num-seqs 1) or the bind-mount/MMEL_CAP_DIR is wrong so the plan"
    say "        could not resolve (look for '[mmel.chain_layer] captured_layer_input_nbytes: could not resolve')."
  fi
  say "      * confirm the mmel_chain_layer + cap_* mounts and MMEL_CAP_DIR, and that the funnel did NOT log 'chain not wired'."
  say "    ABORTING — a 0/partial-WARMED ARM_CHAIN must NOT be reported as a flat."
  say "=== CHAIN-LAYER A/B ABORTED (G-warm) $(date) ==="
  exit 2
fi
say "  >>> G-warm PASS: the 7-island chain warmed on $n_warm/8 ranks (decode bucket driven device-side; prefill delegated to G1)."

say "--- (B4.2) single-stream gap_med: ARM_OFF vs ARM_STOCK vs ARM_CHAIN ---"
for tag in CHAINOFF CHAINSTOCK CHAIN; do
  g=$(grep -hoE "gap_med=[0-9.]+ms" "$HERE/mmel/ab_$tag.txt" 2>/dev/null | tail -1)
  say "  $tag : $g"
done
say "  Honest read: ARM_CHAIN at/near OFF is the EXPECTED single-chained-LAYER result (live fences overlap; RUN_CHAIN STEP-6)."
say "               A drop toward ~61.5 ms (the standalone fence-free floor) finally SERVED is a real fence-collapse result —"
say "               but the STRUCTURAL single-stream win needs S4 (async pipeline) + S5 (collective-seq). The proof here is"
say "               (G-warm engaged) + (G-byte vs serial control) + (G-count collapses 135->fewer) — the substrate, not a tok/s claim."

# OVERRIDE-PROOF REMINDER (the box owner's gate). A flat OR a win in B4.2 above is NOT
# trustworthy on its own: a stale cache (now wiped per-arm + env-knob-guarded) or an OEM
# stack silently running stock could fake EITHER. The G-warm line proves the Python path
# engaged; ONLY the G-count strace + the poison prove the DEVICE actually ran our chain.
say ""
# NB: a G-warm < 8 outcome already HARD-ABORTED above (exit 2) — reaching here means the
# chain warmed on all 8 ranks (decode bucket driven device-side; prefill delegated to G1).
say ">>> THIS A/B ALONE DOES NOT EXCLUDE AN OEM OVERRIDE. Before trusting ANY B4.2 number, the orchestrator MUST run:"
say "  (1) mmel/chain_layer_gcount.sh  — strace DRM_IOCTL_HL_WAIT_CS (0xc0386443) WAIT_CS/step; ARM_CHAIN must DROP HARD vs OFF."
say "      CHAIN ~= OFF (no drop) => OEM/stock overrode the chain == a FALSE FLAT (the kernel-boundary count cannot be faked)."
say "  (2) mmel/chain_layer_poison.sh  — arm MMEL_CHAIN_POISON=1; ARM_CHAIN greedy MUST garble (the chain's DEVICE output is"
say "      perturbed RMSNorm-robustly). Coherent-identical-to-OFF => the device ran stock == OVERRIDE."
say "  (3) mmel/chain_layer_byteexact.sh — G-byte: 1-fence chain == 7-step serial control, relNorm 0.0 (correctness)."
say "THEN S4: async layer-pipeline (overlap layer k+1 issue under layer k compute, 2nd Synapse stream + synStreamWaitEvent) —"
say "  see CSENGINE_S2S3_BUILD.md S4. That on-card A/B is where the single-stream tok/s payoff lives (if any)."
say "=== CHAIN-LAYER A/B DONE $(date) ==="
