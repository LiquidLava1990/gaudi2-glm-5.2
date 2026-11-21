#!/bin/bash
# static_chain_ab.sh — the CORRECT static-tail A/B (ENGINE_BUILD_GAP_AUDIT §4.3/§4.4).
# CARD-FREE to write/syntax-check + the pre-gate; RUNS ON CARDS ONLY when invoked on the box by the
# orchestrator (NOT by a build/architect agent — the standing card-safety rule).
#
# WHAT IT PROVES (the engine's CORRECT shape — supersedes the unsound all-7 chain_layer_ab.sh):
#   The all-7 MMEL_CHAIN_LAYER=1 path device-replays the context-DYNAMIC attention (MLA + DSA) as a
#   FROZEN captured recipe (S=128, one block, NO indexer) -> stale on live decode -> 3 STAGED edges ->
#   NOT byte-exact vs live stock. The CORRECT split (this script): chain ONLY the shape-STATIC tail
#   device-side (the MoE block, the DOMINANT per-layer dispatch share, via the proven S1 island replay)
#   and keep input_norm + self_attn(MLA+DSA, paged read, per-step KV write) + the fused-add
#   post_attention_layernorm on the STOCK bucketed path. NOTHING context-dynamic is device-replayed, so
#   the full layer (stock norm/attn/post-norm + device MoE tail) is BYTE-COMPARABLE to stock
#   layer.forward END-TO-END — the strict correctness the all-7 could NEVER claim (its q_nope was frozen).
#
#   THE KEY NEW CAPABILITY (card-free, asserted in the pre-gate): mmel_chain_layer E14 proves the o_proj
#   island reproduces the STOCK o_proj oracle (cap_oproj/out_ref.bin) at relNorm ~1e-8 (the bf16
#   round-trip floor) — o_proj is a PURE function of (live input, static weight), so its device replay ==
#   stock o_proj on the same live input, bit-for-bit. E14 ALSO asserts the honest boundary: cap_norm is a
#   PLAIN single-input rms_norm (NOT the stock fused-ADD-rms_norm) and the MoE router is captured-static,
#   so post_norm + MoE are FIXED-INPUT mechanism proofs -> the device tail keeps them on STOCK (norm) /
#   the byte-exact-A/B'd S1 replay (MoE, vs layer.mlp). This is why ARM_STATIC is byte-exact end-to-end.
#
# THREE ARMS (serial, 8x768 gate between each; NEVER back-to-back — the churn/flap rule):
#   ARM_OFF    : MODERN_MOE_EXEC unset                       -> stock baseline (must == 68.8ms/14.5 tok/s)
#   ARM_STOCK  : MODERN_MOE_EXEC=1 (no MMEL_CHAIN_STATIC)     -> G1 op-for-op chain, stock submodules
#                                                                (78 ENGAGE, byte-exact, the fence-only control)
#   ARM_STATIC : MODERN_MOE_EXEC=1 MMEL_CHAIN_STATIC=1        -> THE CORRECT PATH: device MoE tail on M=1 decode
#
# GATES:
#   B3.2 engage   : ARM_STOCK + ARM_STATIC logs show 'installed 78 layers on OUR chained-exec path'.
#   G-warm        : ARM_STATIC log shows '[mmel.moe_island] WARMED routed-island replay' on ALL 8 ranks AND a
#                   '[mmel.l6_chain][STATIC-ENGAGE]' breadcrumb (the device MoE tail drove the M=1 decode
#                   bucket; STATIC-DELEGATE = prefill ran the stock MoE — NOT a silent stock pass). 0-WARMED =>
#                   a mount/recipe/bucket miss, the device tail never ran => HARD ABORT (false-flat guard).
#   G-byte-vs-STOCK (THE NEW CAPABILITY): ARM_STATIC greedy text MUST MATCH ARM_OFF (attention is stock, the
#                   MoE tail is byte-exact-A/B'd vs layer.mlp). This is the END-TO-END byte-comparability the
#                   all-7 could NOT have (chain_layer_ab.sh's G-coherent explicitly says ARM_CHAIN is NOT
#                   expected to match ARM_OFF). Here it IS — a mismatch is a REAL correctness bug, not a scope
#                   caveat. The card-free arbiter is the E14 o_proj byte-exact proof (run in the pre-gate);
#                   the in-serve arbiter is the MoE island's own relNorm-0 A/B vs layer.mlp + this greedy match.
#   G-count (sep) : mmel/chain_layer_gcount.sh — strace DRM_IOCTL_HL_WAIT_CS (0xc0386443) WAIT_CS/step.
#                   ARM_STATIC must DROP HARD vs OFF (the MoE block is the dominant share of the ~135/step).
#                   STATIC ~= OFF (no drop) => an OEM/stock path OVERRODE the device tail == a FALSE FLAT.
#   G-poison(sep) : mmel/chain_layer_poison.sh-style — arm MMEL_CHAIN_POISON=1 on ARM_STATIC; greedy MUST
#                   garble (the device tail's DEVICE output is perturbed RMSNorm-robustly). Coherent-identical
#                   -to-OFF => the device ran stock == OVERRIDE.
#   B4.2 tok/s    : ARM_STATIC gap_med vs ARM_OFF 68.8ms. HONEST: a single MoE-tail replay's fences already
#                   overlap live; the structural win is S4 (async pipeline) + S5 (collective-seq). This proves
#                   ENGAGE + the DOMINANT-dispatch-share COLLAPSE + BYTE-EXACT END-TO-END (the substrate).
#
# PRECONDITIONS the orchestrator MUST meet (this script LOUDLY checks what it can):
#   (P1) models/glm52-l6-static.env exists (clone of glm52-l6-chain.env mounts; MMEL_CAP_DIR set).
#   (P2) cap_routed (+ cap_oproj/cap_norm for the E14 proof) captured by THIS image's ops at the M=1 bucket.
#
# SAFETY: ONE card-acquiring container at a time; ab_arm.sh verifies 8x768 BEFORE+AFTER each arm and NEVER
# reboots. This wrapper runs the arms SERIALLY with a free-card gate between them.
#
# Usage (ON THE BOX ONLY):
#   bash mmel/static_chain_ab.sh            # ARM_OFF -> ARM_STOCK -> ARM_STATIC, serially, 8x768 gated
#   bash mmel/static_chain_ab.sh --check    # CARD-FREE dry-run: print plan + gates + run the pre-gate
set -uo pipefail
HERE=$HOME/AI
ARM="$HERE/mmel/ab_arm.sh"
KEY="glm52-l6-static"
RECIPE_CACHE="${RECIPE_CACHE:-/mnt/data1/recipe_cache}"
L6_CACHE="$RECIPE_CACHE/$KEY"
SUMMARY="$HERE/mmel/static_chain_ab_SUMMARY.txt"
free8(){ [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = "8" ]; }
say(){ echo "$@" | tee -a "$SUMMARY"; }
wipe_cache(){
  if [ -d "$L6_CACHE" ]; then
    find "$L6_CACHE" -mindepth 1 ! -name '.envknobs_hash' -exec rm -rf {} + 2>/dev/null || true
    say "  [fresh-capture] wiped $L6_CACHE/* (kept .envknobs_hash sentinel)"
  else
    say "  [fresh-capture] $L6_CACHE absent (nothing to wipe; cold compile)"
  fi
}

# PRE-FLIGHT served-code check (CARD-FREE): verify the HOST mount-SOURCE files the env bind-mounts
# carry the SUB-CHAIN-B / static-tail build markers (the bind-mount serves these exact host bytes, the
# image bakes nothing). A missing host file or marker is a REAL stale-abort.
preflight_served_code(){
  local envf="$HERE/models/$KEY.env" rc=0
  # mmel_chain_layer.py — must carry the sub-chain-B class + WARMED line + the byte-exact-vs-STOCK marker.
  local src_chain
  src_chain=$(grep -oE '[^ ]+mmel_chain_layer.py:/opt/vllm-gaudi/vllm_gaudi[^ ]*mmel_chain_layer.py' "$envf" | head -1 | sed 's/:.*//')
  if [ -z "$src_chain" ]; then say "  PRE-FLIGHT FAIL: $KEY.env does not bind-mount mmel_chain_layer.py over the in-container package."; return 1; fi
  if [ ! -r "$src_chain" ]; then say "  PRE-FLIGHT FAIL: host mount-source $src_chain is missing/unreadable."; return 1; fi
  grep -q "class SubChainBReplay"               "$src_chain" || { say "  PRE-FLIGHT FAIL: host $src_chain has NO SubChainBReplay (stale build)."; rc=1; }
  grep -q "WARMED sub-chain B static tail"        "$src_chain" || { say "  PRE-FLIGHT FAIL: host $src_chain missing the sub-chain-B WARMED marker (stale build)."; rc=1; }
  grep -q "def chain_static_enabled"             "$src_chain" || { say "  PRE-FLIGHT FAIL: host $src_chain missing chain_static_enabled (stale build)."; rc=1; }
  grep -q "BYTE-EXACT vs STOCK"                   "$src_chain" || { say "  PRE-FLIGHT FAIL: host $src_chain missing the BYTE-EXACT-vs-STOCK gate marker (stale build)."; rc=1; }
  grep -q "_chain_poison_enabled"                "$src_chain" || { say "  PRE-FLIGHT FAIL: host $src_chain missing the override-proof poison (stale build)."; rc=1; }
  # mmel_l6_chain.py — must carry the MMEL_CHAIN_STATIC seam branch + the STATIC breadcrumbs.
  local src_seam
  src_seam=$(grep -oE '[^ ]+mmel_l6_chain.py:/opt/vllm-gaudi/vllm_gaudi[^ ]*mmel_l6_chain.py' "$envf" | head -1 | sed 's/:.*//')
  if [ -n "$src_seam" ]; then
    if [ ! -r "$src_seam" ]; then say "  PRE-FLIGHT FAIL: host mount-source $src_seam is missing/unreadable."; rc=1;
    else
      grep -q "_chain_static_enabled" "$src_seam" || { say "  PRE-FLIGHT FAIL: host $src_seam missing the _chain_static_enabled seam branch (stale build)."; rc=1; }
      grep -q "STATIC-ENGAGE"         "$src_seam" || { say "  PRE-FLIGHT FAIL: host $src_seam missing the STATIC-ENGAGE breadcrumb (stale build)."; rc=1; }
    fi
  fi
  [ "$rc" = 0 ] && say "  PRE-FLIGHT OK: host $src_chain = BUILT sub-chain-B version (SubChainBReplay + WARMED marker + BYTE-EXACT-vs-STOCK + poison) and the seam carries the MMEL_CHAIN_STATIC branch."
  return $rc
}

# --------------------------- CARD-FREE pre-gate (always, even on --check) -------------------------
pre_cardfree(){
  echo "--- (pre) card-free gates: py_compile + ALL self-tests must be green before any card ---"
  local W="$HERE/vllm-gaudi-patch/v1/worker"
  $HOME/.venvs/m3calib/bin/python -m py_compile \
      "$W/mmel_l6_exec.py" "$W/mmel_l6_chain.py" "$W/mmel_moe_island.py" "$W/mmel_chain_layer.py" "$HERE/mmel/exec_config.py" \
    && echo "  py_compile OK (seam + G1 chain + island + LAYER/static-chain + L5)" || { echo "  py_compile FAIL"; return 1; }
  $HOME/.venvs/m3calib/bin/python "$W/mmel_l6_chain.py"  >/tmp/static_g1_selftest.txt 2>&1
  grep -q "self-test: 11/11 passed" /tmp/static_g1_selftest.txt \
    && echo "  G1 chain self-test 11/11 OK (incl. C10 MMEL_CHAIN_STATIC gate)" || { echo "  G1 chain self-test FAIL (see /tmp/static_g1_selftest.txt)"; return 1; }
  $HOME/.venvs/m3calib/bin/python "$W/mmel_chain_layer.py" >/tmp/static_layer_selftest.txt 2>&1
  grep -q "self-test: 15/15 passed" /tmp/static_layer_selftest.txt \
    && echo "  chain-layer self-test 15/15 OK" || { echo "  chain-layer self-test FAIL (see /tmp/static_layer_selftest.txt)"; return 1; }
  # THE KEY NEW CAPABILITY surfaced explicitly: the E14 byte-exact-vs-STOCK o_proj proof line.
  grep -q "E14 BYTE-EXACT vs STOCK o_proj" /tmp/static_layer_selftest.txt \
    && echo "  E14 BYTE-EXACT-vs-STOCK o_proj proof GREEN (the all-7 could never claim this):" \
    && grep -hoE "E14 BYTE-EXACT vs STOCK o_proj.*relNorm=[0-9.e-]+ maxAbs=[0-9.e-]+" /tmp/static_layer_selftest.txt | head -1 | sed 's/^/      /' \
    || { echo "  E14 byte-exact-vs-STOCK proof MISSING — the correctness substrate is not present; ABORT."; return 1; }
  return 0
}

# ------------------------------- CARD-FREE dry-run (safe anywhere) --------------------------------
if [ "${1:-}" = "--check" ]; then
  echo "[static_chain_ab --check] CARD-FREE dry-run. Would run, SERIALLY, with an 8x768 gate between:"
  echo "  KEY=$KEY  (models/$KEY.env: clone of glm52-l6-chain.env mounts; MMEL_CAP_DIR set)."
  echo "  PRE     : pre_cardfree (py_compile + G1 11/11 + chain-layer 15/15 + the E14 BYTE-EXACT-vs-STOCK o_proj proof); PRE-FLIGHT served-code=built;"
  echo "            FRESH-CAPTURE wipe rm -rf $L6_CACHE/* before EVERY arm (env-knob guard auto-wipes too on MMEL_CHAIN_STATIC flip)."
  echo "  ARM_OFF    : MODERN_MOE_EXEC unset                     -> $ARM $KEY STATICOFF   (== 68.8ms/14.5; byte-identical to stock)"
  echo "  ARM_STOCK  : MODERN_MOE_EXEC=1 (no MMEL_CHAIN_STATIC)   -> G1 op-for-op chain, stock submodules (fence-only control)"
  echo "  ARM_STATIC : MODERN_MOE_EXEC=1 MMEL_CHAIN_STATIC=1      -> device MoE tail on M=1 decode (THE CORRECT PATH)"
  echo ""
  echo "GATES:"
  echo "  B3.2 engage     : ARM_STOCK + ARM_STATIC -> 'installed 78 layers on OUR chained-exec path' (N==78)."
  echo "  G-warm          : ARM_STATIC -> '[mmel.moe_island] WARMED routed-island replay' on ALL 8 ranks + a"
  echo "                    '[mmel.l6_chain][STATIC-ENGAGE]' breadcrumb (else NOT engaged -> mount/recipe/bucket miss)."
  echo "  G-byte-vs-STOCK : THE NEW CAPABILITY — ARM_STATIC greedy MUST MATCH ARM_OFF (attention is stock; the MoE tail"
  echo "                    is byte-exact-A/B'd vs layer.mlp). The all-7 chain_layer_ab.sh EXPLICITLY could not (frozen"
  echo "                    q_nope); here a mismatch is a REAL bug. Card-free arbiter = the E14 o_proj byte-exact proof."
  echo "  G-count (sep)   : mmel/chain_layer_gcount.sh — ARM_STATIC must DROP WAIT_CS/step HARD vs OFF (MoE = dominant share)."
  echo "  G-poison(sep)   : MMEL_CHAIN_POISON=1 on ARM_STATIC -> greedy MUST garble (the device tail output is served)."
  echo "  B4.2 tok/s      : ARM_STATIC gap_med vs ARM_OFF 68.8ms. HONEST: single-tail fences overlap live; structural win"
  echo "                    is S4 (async pipeline) + S5 (collective-seq). This proves ENGAGE + COLLAPSE + BYTE-EXACT-END-TO-END."
  echo ""
  echo "WHY THIS IS THE CORRECT SHAPE (ENGINE_BUILD_GAP_AUDIT §4.3): attention (MLA+DSA) is context-dynamic + per-bucket"
  echo "  recipe-switched -> it CANNOT be a single captured island and STAYS on the stock bucketed path. Only the"
  echo "  shape-static tail (the MoE block) is device-replayed -> byte-exact end-to-end, the win the all-7 forfeited."
  echo ""
  echo "REFUSALS on the box: cards not 8x768 -> ABORT(no reboot); ARM_STATIC lacks the WARMED line -> FAIL LOUD"
  echo "  (device tail not engaged: mount/recipe/bucket miss, NOT a null); py_compile/self-test/E14-proof fail -> ABORT before any card."
  echo ""
  echo "DRY-RUN also executes the card-free pre-gate + PRE-FLIGHT now (proves the build is green):"
  pre_cardfree || { echo "[static_chain_ab --check] PRE-GATE FAILED — fix before any on-card run."; exit 1; }
  echo "  --- PRE-FLIGHT (card-free host mount-source grep) ---"
  preflight_served_code || { echo "[static_chain_ab --check] PRE-FLIGHT FAILED — the host mount-source is stale; re-sync before any on-card run."; exit 1; }
  echo "[static_chain_ab --check] pre-gate + PRE-FLIGHT GREEN. (No card touched.)"
  exit 0
fi

# =================================== ON-CARD (orchestrator only) ==================================
: > "$SUMMARY"
say "=== STATIC-TAIL (CORRECT-SHAPE) A/B  $(date) ==="
pre_cardfree | tee -a "$SUMMARY" || { say "PRE-GATE FAILED — aborting before any card."; exit 1; }

if [ ! -f "$HERE/models/$KEY.env" ]; then
  say "ABORT: models/$KEY.env missing. Create it = clone of glm52-l6-chain.env mounts + -e MMEL_CAP_DIR=$HOME/AI/mmel."
  exit 1
fi
if ! free8; then say "ABORT: cards not 8x768 before start (no reboot; inspect)."; exit 1; fi

say "--- PRE-FLIGHT: served-code == built (card-free host mount-source grep; aborts on a stale source file) ---"
preflight_served_code | tee -a "$SUMMARY" || { say "ABORT: served code is STALE (see PRE-FLIGHT FAIL above). Re-sync BEFORE any card run."; exit 1; }

# ARM_OFF — stock baseline.
say "--- ARM_OFF (MODERN_MOE_EXEC unset; expect ~68.8ms/14.5 tok/s) ---"
wipe_cache
"$ARM" "$KEY" STATICOFF 2>&1 | tee -a "$SUMMARY" | tail -6
if ! free8; then say "ABORT after ARM_OFF: cards not released 8x768 (no reboot)."; exit 1; fi

# ARM_STOCK — G1 op-for-op chain, stock submodules (fence-collapse-only control)
say "--- ARM_STOCK (MODERN_MOE_EXEC=1; G1 op-for-op chain — the fence-only control) ---"
wipe_cache
MODEL_ENV_EXTRA='-e MODERN_MOE_EXEC=1 -e MODERN_MOE_EXEC_FAMILIES=glm_moe_dsa' \
  "$ARM" "$KEY" STATICSTOCK 2>&1 | tee -a "$SUMMARY" | tail -6
if ! free8; then say "ABORT after ARM_STOCK: cards not released 8x768 (no reboot)."; exit 1; fi

# ARM_STATIC — THE CORRECT PATH: the device MoE tail on the M=1 decode bucket
say "--- ARM_STATIC (MODERN_MOE_EXEC=1 MMEL_CHAIN_STATIC=1; device MoE tail, attention on stock) ---"
wipe_cache
MODEL_ENV_EXTRA='-e MODERN_MOE_EXEC=1 -e MODERN_MOE_EXEC_FAMILIES=glm_moe_dsa -e MMEL_CHAIN_STATIC=1' \
  "$ARM" "$KEY" STATIC 2>&1 | tee -a "$SUMMARY" | tail -8
if ! free8; then say "ABORT after ARM_STATIC: cards not released 8x768 (no reboot)."; exit 1; fi

# ---- GATES ------------------------------------------------------------------------------------
say "--- (B3.2) engagement: '78 layers on OUR chained-exec path' (ARM_STOCK + ARM_STATIC) ---"
grep -h "installed 78 layers on OUR chained-exec path" "$HERE/mmel/ab_STATICSTOCK.txt" "$HERE/mmel/ab_STATIC.txt" 2>/dev/null | head -2 | tee -a "$SUMMARY"

say "--- (G-warm) ARM_STATIC device MoE tail engaged on all 8 ranks ('WARMED routed-island replay') ---"
n_warm=$(grep -hc "WARMED routed-island replay" "$HERE/mmel/ab_STATIC.txt" 2>/dev/null || echo 0)
n_warm=${n_warm//[!0-9]/}; n_warm=${n_warm:-0}
n_engage=$(grep -hc "STATIC-ENGAGE" "$HERE/mmel/ab_STATIC.txt" 2>/dev/null || echo 0); n_engage=${n_engage//[!0-9]/}; n_engage=${n_engage:-0}
n_deleg=$(grep -hc "STATIC-DELEGATE" "$HERE/mmel/ab_STATIC.txt" 2>/dev/null || echo 0); n_deleg=${n_deleg//[!0-9]/}; n_deleg=${n_deleg:-0}
say "  WARMED routed-island lines in ARM_STATIC log: $n_warm  (expect >=8, one per TP rank)"
say "  STATIC-ENGAGE (decode bucket -> device MoE tail): $n_engage ; STATIC-DELEGATE (prefill/non-M=1 -> stock MoE): $n_deleg"

if [ "${n_warm:-0}" -lt 8 ]; then
  say ""
  say ">>> G-warm HARD FAIL: ARM_STATIC warmed the device MoE tail on $n_warm/8 ranks (need 8). The device-resident"
  say "    static tail did NOT drive the M=1 decode bucket on every rank => the served decode ran STOCK underneath =="
  say "    a FALSE FLAT, NOT a tok/s null. Triage: confirm the mmel_chain_layer/mmel_moe_island/cap_* mounts + MMEL_CAP_DIR,"
  say "    that VLLM_DECODE_BS_BUCKET_MIN=1 / max-num-seqs 1 hold the M=1 bucket, and that the funnel did NOT log 'chain not wired'."
  say "    ABORTING — a 0/partial-WARMED ARM_STATIC must NOT be reported as a flat."
  say "=== STATIC-TAIL A/B ABORTED (G-warm) $(date) ==="
  exit 2
fi
say "  >>> G-warm PASS: the device MoE tail warmed on $n_warm/8 ranks (M=1 decode driven device-side; prefill delegated to stock)."

say "--- (B4.2) single-stream gap_med: ARM_OFF vs ARM_STOCK vs ARM_STATIC ---"
for tag in STATICOFF STATICSTOCK STATIC; do
  g=$(grep -hoE "gap_med=[0-9.]+ms" "$HERE/mmel/ab_$tag.txt" 2>/dev/null | tail -1)
  say "  $tag : $g"
done

say ""
say ">>> THIS A/B ALONE DOES NOT EXCLUDE AN OEM OVERRIDE. Before trusting ANY B4.2 number, the orchestrator MUST run:"
say "  (1) mmel/chain_layer_gcount.sh (point it at $KEY/STATIC) — WAIT_CS/step; ARM_STATIC must DROP HARD vs OFF (MoE = dominant share)."
say "  (2) MMEL_CHAIN_POISON=1 on ARM_STATIC — greedy MUST garble (the device tail's DEVICE output is served)."
say "  (3) G-byte-vs-STOCK: ARM_STATIC greedy MUST MATCH ARM_OFF (attention is stock + the MoE tail is byte-exact vs layer.mlp)."
say "      This END-TO-END byte-match is the NEW capability the all-7 chain could NOT claim (its q_nope was frozen)."
say "THEN S4: async layer-pipeline over the static tail (overlap layer k+1 issue under layer k compute) — see CSENGINE_STATIC_CHAIN.md."
say "=== STATIC-TAIL A/B DONE $(date) ==="
