#!/bin/bash
# chain_layer_poison.sh — THE POISON OVERRIDE-PROOF (run SEPARATELY).
# CARD-FREE to write/syntax-check; RUNS ON CARDS ONLY (orchestrator; the card-safety rule).
#
# WHAT IT PROVES (gate 3, the companion to the strace G-count): that the device-resident
#   chained-layer's OUTPUT is *what the serve actually emits*. We arm a gated, RMSNorm-robust
#   perturbation on the chain's DEVICE output (MMEL_CHAIN_POISON=1 -> mmel_chain_layer.run()
#   adds a per-channel offset + a single-channel spike to the returned [M,H] hidden). Then:
#     * ARM_CHAIN+POISON greedy text GARBLES (differs hard from ARM_OFF) => the chain's
#       device output IS served — the engine drives the serve (perturbation reached tokens).
#     * ARM_CHAIN+POISON greedy text == ARM_OFF (still coherent) => the chain output was
#       DISCARDED — an OEM/stock path overrode it == OVERRIDE CONFIRMED.
#
#   RMSNorm-robustness is the load-bearing detail (the prior FALSE-coherent mistake was a
#   *uniform scale*, which RMSNorm washes). The poison is additive-offset + single-channel
#   spike -> NOT scale-invariant -> the next layer's RMSNorm cannot normalize it away ->
#   a real engine path MUST visibly garble. (Proven on CPU by mmel_chain_layer E9.)
#
# SAFETY: ONE card-acquiring container; 8x768 BEFORE+AFTER; NEVER reboot; FRESH-WIPED cache.
#
# Usage (ON THE BOX ONLY):
#   bash mmel/chain_layer_poison.sh            # ARM_OFF (coherent) then ARM_CHAIN+POISON
#   bash mmel/chain_layer_poison.sh --check    # CARD-FREE dry-run (safe anywhere)
set -uo pipefail
HERE=$HOME/AI
KEY="${KEY:-glm52-l6-chain}"
API="<SERVER_IP>:8000"; AKEY="${VLLM_API_KEY}"
SERVED="glm52"; CNAME="vllm-$KEY"
RECIPE_CACHE="${RECIPE_CACHE:-/mnt/data1/recipe_cache}"
L6_CACHE="$RECIPE_CACHE/$KEY"
OUT="$HERE/mmel/chain_layer_poison_SUMMARY.txt"
PROMPT="Count from one to twenty in words:"
say(){ echo "$@" | tee -a "$OUT"; }
free8(){ [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = "8" ]; }
wipe_cache(){ [ -d "$L6_CACHE" ] && { find "$L6_CACHE" -mindepth 1 ! -name '.envknobs_hash' -exec rm -rf {} + 2>/dev/null || true; say "  [fresh-capture] wiped $L6_CACHE/*"; }; }

# PRE-FLIGHT served-code check (CARD-FREE; same fix as the A/Bs): the image NEVER bakes the
# engine files — the env BIND-MOUNTS the HOST source over the in-container package path, so the
# bytes the serve EXECUTES are the HOST mount-SOURCE (docker-cat'ing the bare image returns
# nothing). We verify the HOST mount-SOURCE the env's EXTRA_MOUNTS declares. The poison runtime
# proof is only valid if the served code actually carries the device-output poison; if the host
# source is stale (no poison), the poison would be inert and the test would mis-read coherent ==
# override. We auto-detect which engine path THIS key arms: if the env mounts mmel_chain_layer.py
# (the S2/S3 chain) check the chain markers (incl. _chain_poison_enabled); if it mounts
# mmel_moe_island.py (the S1 island) check the island markers (incl. _island_poison_enabled).
# Grep the host file (part BEFORE ':' in the -v token). A readable source with the poison marker
# PASSES; a missing host file or missing poison marker is a REAL stale-abort.
preflight_served_code(){
  local envf="$HERE/models/$KEY.env" rc=0 checked=0
  local src_chain src_isl
  src_chain=$(grep -oE '[^ ]+mmel_chain_layer.py:/opt/vllm-gaudi/vllm_gaudi[^ ]*mmel_chain_layer.py' "$envf" | head -1 | sed 's/:.*//')
  src_isl=$(grep   -oE '[^ ]+mmel_moe_island.py:/opt/vllm-gaudi/vllm_gaudi[^ ]*mmel_moe_island.py'   "$envf" | head -1 | sed 's/:.*//')
  if [ -n "$src_chain" ]; then
    checked=1
    if [ ! -r "$src_chain" ]; then say "  PRE-FLIGHT FAIL: host mount-source $src_chain is missing/unreadable (the bind-mount would serve nothing)."; return 1; fi
    grep -q "_chain_poison_enabled" "$src_chain" || { say "  PRE-FLIGHT FAIL: host $src_chain missing the device-output poison (_chain_poison_enabled) — the poison would be INERT; re-sync the build."; rc=1; }
    grep -q "WARMED 7-island decode-layer chain" "$src_chain" || { say "  PRE-FLIGHT FAIL: host $src_chain missing the WARMED 7-island marker (stale build)."; rc=1; }
  fi
  if [ -n "$src_isl" ]; then
    checked=1
    if [ ! -r "$src_isl" ]; then say "  PRE-FLIGHT FAIL: host mount-source $src_isl is missing/unreadable."; return 1; fi
    grep -q "_island_poison_enabled" "$src_isl" || { say "  PRE-FLIGHT FAIL: host $src_isl missing the device-output poison (_island_poison_enabled) — the poison would be INERT; re-sync the build."; rc=1; }
    grep -q "WARMED routed-island replay" "$src_isl" || { say "  PRE-FLIGHT FAIL: host $src_isl missing the WARMED routed-island marker (stale build)."; rc=1; }
  fi
  if [ "$checked" = 0 ]; then say "  PRE-FLIGHT FAIL: $KEY.env bind-mounts NEITHER mmel_chain_layer.py NOR mmel_moe_island.py — no engine path to poison."; return 1; fi
  [ "$rc" = 0 ] && say "  PRE-FLIGHT OK: host mount-source carries the device-output poison marker (the serve will run code that CAN garble — the poison test is valid)."
  return $rc
}

if [ "${1:-}" = "--check" ]; then
  echo "[chain_layer_poison --check] CARD-FREE. Would, SERIALLY (8x768-gated, fresh cache each):"
  echo "  PRE-FLIGHT       : host mount-source for $KEY carries the device-output poison marker (else the poison is INERT -> ABORT)."
  echo "  ARM_OFF          : serve $KEY (MODERN_MOE_EXEC unset) -> capture greedy text for PROMPT (the coherent reference)."
  echo "  ARM_CHAIN+POISON : serve $KEY (MODERN_MOE_EXEC=1 MMEL_CHAIN_LAYER=1 MMEL_CHAIN_POISON=1) -> capture greedy text."
  echo "  VERDICT: POISON text != OFF text (garbled) => the chain DEVICE output is served (engine drives the serve)."
  echo "           POISON text == OFF text (coherent) => the device ran stock; the chain output was overridden == OVERRIDE."
  echo "  The poison is RMSNorm-robust (additive offset + single-channel spike), proven on CPU by mmel_chain_layer E9."
  echo ""
  echo "DRY-RUN runs the card-free PRE-FLIGHT now (proves the served code can garble):"
  preflight_served_code || { echo "[chain_layer_poison --check] PRE-FLIGHT FAILED — re-sync the build before any on-card run."; exit 1; }
  echo "[chain_layer_poison --check] PRE-FLIGHT GREEN. (No card touched.)"
  exit 0
fi

# capture greedy text for one arm; echo it to the SUMMARY + a temp file.
capture_arm(){ # $1=label  $2=MODEL_ENV_EXTRA  $3=outfile
  local label="$1" extra="$2" of="$3" ok=0
  say "--- ARM_$label ---"
  wipe_cache
  free8 || { say "  ABORT: not 8x768 before ARM_$label."; return 1; }
  ( cd "$HERE" && MODEL_ENV_EXTRA="$extra" timeout 200 ./containers.sh on "$KEY" ) 2>&1 | tee -a "$OUT"
  for i in $(seq 1 192); do
    c=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $AKEY" http://$API/health 2>/dev/null)
    [ "$c" = "200" ] && { ok=1; say "  health=200 ~$((i*5))s"; break; }
    docker ps --format '{{.Names}}' | grep -q "^$CNAME$" || { say "  CONTAINER DIED"; docker logs --tail 40 "$CNAME" 2>&1 | tee -a "$OUT"; break; }
    sleep 5
  done
  if [ "$ok" != 1 ]; then say "  ABORT ARM_$label: not healthy."; ( cd "$HERE" && timeout 90 ./containers.sh off "$KEY" ); return 1; fi
  # greedy (temperature 0) — deterministic so OFF vs POISON is a clean equality test.
  local body txt
  body=$(curl -s -H "Authorization: Bearer $AKEY" -X POST http://$API/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"prompt\":\"$PROMPT\",\"max_tokens\":64,\"temperature\":0}")
  txt=$(echo "$body" | $HOME/.venvs/m3calib/bin/python -c 'import sys,json;print(json.load(sys.stdin).get("choices",[{}])[0].get("text",""))' 2>/dev/null)
  printf '%s' "$txt" > "$of"
  say "  ARM_$label greedy text: $(printf '%s' "$txt" | head -c 120 | tr "\n" " ")"
  # ARM_CHAIN must show the WARMED + POISON-ARMED markers (else not engaged -> not a valid poison test).
  if [ "$label" = "CHAINPOISON" ]; then
    docker logs "$CNAME" 2>&1 | grep -q "WARMED 7-island decode-layer chain" \
      && say "  (engaged: WARMED 7-island chain seen)" \
      || say "  >>> WARNING: WARMED 7-island chain NOT in log — the chain may not have engaged (poison would be inert)."
    docker logs "$CNAME" 2>&1 | grep -q "MMEL_CHAIN_POISON. ARMED" \
      && say "  (poison ARMED marker seen)" \
      || say "  >>> WARNING: MMEL_CHAIN_POISON ARMED marker NOT in log — confirm the served code carries the poison."
  fi
  ( cd "$HERE" && timeout 90 ./containers.sh off "$KEY" ) 2>&1 | tee -a "$OUT"
  for i in $(seq 1 36); do sleep 5; free8 && break; done
  return 0
}

: > "$OUT"
say "=== CHAIN-LAYER POISON OVERRIDE-PROOF  $(date) ==="
[ -f "$HERE/models/$KEY.env" ] || { say "ABORT: models/$KEY.env missing."; exit 1; }

# PRE-FLIGHT (card-free): the HOST mount-SOURCE the env bind-mounts must carry the device-output
# poison marker, else the poison is INERT and the coherent==override read would be a false alarm.
say "--- PRE-FLIGHT: served-code carries the device-output poison (card-free host mount-source grep) ---"
preflight_served_code | tee -a "$OUT" || { say "ABORT: served code is STALE / missing the poison (see PRE-FLIGHT FAIL). Re-sync the build BEFORE any card run."; exit 1; }

free8 || { say "ABORT: cards not 8x768 before start."; exit 1; }

capture_arm OFF          ''                                                                                  /tmp/poison_off.txt   || exit 1
capture_arm CHAINPOISON  '-e MODERN_MOE_EXEC=1 -e MODERN_MOE_EXEC_FAMILIES=glm_moe_dsa -e MMEL_CHAIN_LAYER=1 -e MMEL_CHAIN_POISON=1' /tmp/poison_chain.txt || exit 1

say ""
say "=== POISON VERDICT (the override discriminator) ==="
if cmp -s /tmp/poison_off.txt /tmp/poison_chain.txt; then
  say ">>> FAIL-OVERRIDE: ARM_CHAIN+POISON greedy text is IDENTICAL to ARM_OFF. The RMSNorm-robust perturbation on the chain's"
  say "    DEVICE output did NOT reach the tokens => the device ran STOCK; an OEM/stock path OVERRODE the chain == OVERRIDE."
  say "    Do NOT trust this arm's gap_med. (Sanity: confirm WARMED + POISON-ARMED markers appeared; if not, the chain never engaged.)"
else
  say ">>> PASS: ARM_CHAIN+POISON greedy text DIFFERS from ARM_OFF (garbled) => the chain's DEVICE output IS served."
  say "    The engine drives the serve (the perturbation reached the tokens; coherent would have meant an override)."
fi
say "=== CHAIN-LAYER POISON DONE $(date) ==="
