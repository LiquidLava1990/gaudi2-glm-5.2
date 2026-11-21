#!/usr/bin/env bash
# ============================================================================================
# run_offcard_gates.sh -- the OFF-CARD (no Gaudi) numeric gate for the MULTI-CANDIDATE accept lever
# (HPU_MULTI_CAND). Compiles the patched plugin files and runs the four card-free self-tests proving the
# multi-candidate algorithmic cores are numerically correct:
#   1. proposer  -- top-k branch at draft pos-1 + k greedy chains -> [batch,k,d]
#   2. KV        -- per-chain scratch-block isolation (drafter), distinct non-colliding slots
#   3. verify    -- k-row verify layout, drafter<->verify slot CONSISTENCY, true rope
#   4. accept    -- longest-match chain selection, greedy-identical-to-single-chain, 4000x fuzz
# Exit 0 = all pass. This is the pre-on-card gate; the on-card serve A/B is in models/glm52-mtp-mc4.env.
# ============================================================================================
set -euo pipefail
PY="${PY:-$HOME/.venvs/m3calib/bin/python3}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC=$HOME/AI/_src/vllm_gaudi

echo "== syntax-compile the patched / new plugin files (the container-mounted copy) =="
for f in v1/worker/hpu_model_runner.py v1/spec_decode/hpu_eagle.py \
         v1/spec_decode/multi_cand_accept.py v1/spec_decode/multi_cand_verify.py \
         v1/sample/hpu_rejection_sampler.py platform.py; do
  "$PY" -m py_compile "$SRC/$f" && echo "  OK  $f"
done

echo
echo "== gate 1: multi-candidate PROPOSER drafting (top-k branch + k greedy chains) =="
"$PY" "$DIR/multi_cand_proposer_selftest.py"
echo
echo "== gate 2: multi-candidate drafter KV ISOLATION (per-chain scratch blocks) =="
"$PY" "$DIR/multi_cand_kv_selftest.py"
echo
echo "== gate 3: multi-candidate VERIFY layout (drafter<->verify slot consistency) =="
"$PY" "$DIR/multi_cand_verify_selftest.py"
echo
echo "== gate 4: multi-candidate longest-match ACCEPT (4000x fuzz vs brute-force) =="
"$PY" "$DIR/multi_cand_accept_selftest.py"

echo
echo "ALL MULTI-CAND OFF-CARD GATES PASS (compile + 4 numeric self-tests)."
