#!/bin/bash
# chain_layer_byteexact.sh — the S2/S3 G-byte STRICT GATE (the in-serve 7-island chain's correctness arbiter).
# CARD-FREE to write/syntax-check; RUNS ON A CARD ONLY (one card-acquiring container, 8x768 gated, no reboot).
#
# WHY THIS IS THE ARBITER: mmel_chain_layer (MMEL_CHAIN_LAYER=1) replays the IDENTICAL captured recipes
# (cap_norm/qproj/kvproj/mla_paged/oproj/routed) that the standalone C harness route2_chain_multi chains,
# with the IDENTICAL live-fed-spine + staged-branch edge topology (--autofeed). So the C harness's P2 gate
# — the 1-fence chained output == a 7-step SERIAL control (a synStreamSynchronize after EVERY island, the
# bridge-equivalent) byte-for-byte — IS the in-serve chain's correctness proof: same recipes, same feed,
# same on-device stream order. This is RUN_CHAIN STEP-4, re-run as the S2/S3 strict gate.
#
# GATE (the same P2 RUN_CHAIN STEP-4 passed, re-asserted): (P1) host fences for the 7-island layer == 1
# (interposer synStreamSynchronize=1, launches=7); (P2) 1-fence chain == 7-step serial control,
# mismatching_bytes==0 (relNorm 0.0), confirmed 3 ways: harness comparator + host cmp + equal sha256;
# the 4 STAGED islands each reproduce their own out_ref EXACTLY; the 3 LIVE spine edges propagate.
#
# This does NOT require the serve — it is the device-math proof the in-serve chain rests on. Run it
# alongside chain_layer_ab.sh's ARM_CHAIN (which proves the SAME chain ENGAGES + collapses the count live).
#
# Usage (ON THE BOX ONLY):
#   bash mmel/chain_layer_byteexact.sh            # build (if needed) + on-card P1/P2 + independent cmp/sha256
#   bash mmel/chain_layer_byteexact.sh --check    # CARD-FREE: print the plan + the gate (safe anywhere)
set -uo pipefail
HERE=$HOME/AI
W="$HERE/mmel"
IMG=vllm-gaudi:next
ORDER="0 1 2 3 4 0 5"   # norm q kv MLA(paged) o_proj norm MoE  (RUN_CHAIN STEP-4 layer order)
DIRS="/work/cap_norm /work/cap_qproj /work/cap_kvproj /work/cap_mla_paged /work/cap_oproj /work/cap_routed"
free8(){ [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = "8" ]; }

if [ "${1:-}" = "--check" ]; then
  echo "[chain_layer_byteexact --check] CARD-FREE. The S2/S3 G-byte strict gate (the in-serve chain's arbiter):"
  echo "  Builds (in-container, card-free): libsynfence.so + route2_chain_multi (the proven STEP-4 harness)."
  echo "  Runs ON ONE CARD: ./route2_chain_multi $DIRS --order \"$ORDER\" --autofeed --reps 200 --warmup 30"
  echo "  GATE: (P1) 1 host fence for the 7-island layer (interposer synStreamSynchronize=1, launches=7);"
  echo "        (P2) 1-fence chain == 7-step SERIAL control byte-for-byte (mismatching_bytes==0, relNorm 0.0),"
  echo "             confirmed by the harness comparator + host cmp + equal sha256 on the dumped .bin files."
  echo "  This is RUN_CHAIN STEP-4 re-run as the S2/S3 strict correctness gate (the in-serve MMEL_CHAIN_LAYER=1"
  echo "  chain replays the IDENTICAL recipes with the IDENTICAL --autofeed edge topology, so STEP-4's P2 is"
  echo "  the in-serve chain's math proof). NB all 7 cap_* dirs must exist (RUN_CHAIN STEP-4 captured them)."
  for d in cap_norm cap_qproj cap_kvproj cap_mla_paged cap_oproj cap_routed; do
    if [ -f "$W/$d/island.recipe" ] && [ -f "$W/$d/manifest.txt" ]; then echo "    cap dir OK: $d"; else echo "    >>> MISSING cap dir: $d (re-capture on-card per RUN_CHAIN)"; fi
  done
  exit 0
fi

# --- on-card ---
echo "=== S2/S3 G-byte STRICT GATE (route2_chain_multi 7-island == serial control)  $(date) ==="
free8 || { echo "ABORT: cards not 8x768 before start (no reboot; inspect)."; exit 1; }

# build the harness (card-free; link needs libSynapse in-container).
echo "--- build libsynfence.so + route2_chain_multi (in-container, card-free) ---"
docker run --rm -v "$HERE/mmel:/work" -w /work "$IMG" bash -lc '
  cc -O2 -Wall -Wextra -std=c11 -fPIC -shared -o libsynfence.so syn_fence_count.c -ldl -lpthread &&
  cc -O2 -Wall -Wextra -std=c11 route2_chain_multi.c -lm -L/usr/lib/habanalabs -lSynapse \
     -Wl,-rpath,/usr/lib/habanalabs -o route2_chain_multi &&
  ./route2_chain_multi --selftest' || { echo "BUILD/selftest FAILED"; exit 1; }

# on-card P1/P2 (one card-acquiring container; WITH LD_PRELOAD for the fence count).
echo "--- ON-CARD: 7-island layer chain (--autofeed) vs 7-step serial control ---"
DEV=""; for d in /dev/accel/accel* /dev/infiniband/uverbs*; do [ -e "$d" ] && DEV="$DEV --device=$d"; done
docker run --rm $DEV --cap-add=sys_nice --cap-add=SYS_PTRACE --ipc=host --net=host \
  --ulimit memlock=-1:-1 -e HABANA_VISIBLE_DEVICES=all -e LD_PRELOAD=/work/libsynfence.so \
  -v "$HERE/mmel:/work" -w /work "$IMG" \
  bash -lc "./route2_chain_multi $DIRS --order \"$ORDER\" --autofeed --reps 200 --warmup 30" \
  | tee "$W/chain_layer_byteexact.out"

echo "--- independent triple-check (host cmp + sha256 on the dumped chain-vs-serial .bin) ---"
# route2_chain_multi dumps multi_chained_final.bin / multi_serial_control.bin under the LAST dir (cap_routed).
if [ -f "$W/cap_routed/multi_chained_final.bin" ] && [ -f "$W/cap_routed/multi_serial_control.bin" ]; then
  if cmp -s "$W/cap_routed/multi_chained_final.bin" "$W/cap_routed/multi_serial_control.bin"; then
    echo "  cmp: IDENTICAL (1-fence chain == 7-step serial control, byte-for-byte)"
  else
    echo "  >>> cmp: DIFFER — G-byte FAIL (the in-serve chain's math does NOT match the serial control)."
  fi
  sha256sum "$W/cap_routed/multi_chained_final.bin" "$W/cap_routed/multi_serial_control.bin"
else
  echo "  (note: chained/serial .bin not found under cap_routed — check the harness dump path)"
fi

echo "--- verify clean release (8x768 after; no reboot) ---"
for i in $(seq 1 36); do sleep 5; free8 && break; done
hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB' | xargs -I{} echo "  cards at 768MiB: {}/8"
free8 && echo "  CLEAN: 8x768." || echo "  WARNING: not all freed — inspect, NO reboot."
echo "=== S2/S3 G-byte STRICT GATE DONE $(date) ==="
