#!/usr/bin/env bash
# ============================================================================================
# run_offcard_gates.sh — the OFF-CARD (no Gaudi) numeric gate for the async+spec port.
# Runs the two card-free self-tests that prove the device-side rejection sampler + the
# device-side accepted-count/bonus reductions are numerically identical to the stock host path.
# Exit 0 = both pass. Use as the pre-on-card gate (the on-card serve test is in
# models/glm52-mtp-bsgt1-async.env's header).
# ============================================================================================
set -euo pipefail
PY="${PY:-$HOME/.venvs/m3calib/bin/python3}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "== syntax-compile the patched plugin files (_src/vllm_gaudi, the container-mounted copy) =="
SRC=$HOME/AI/_src/vllm_gaudi
for f in v1/worker/hpu_model_runner.py v1/sample/hpu_rejection_sampler.py \
         v1/spec_decode/hpu_eagle.py v1/worker/hpu_input_batch.py platform.py; do
  "$PY" -m py_compile "$SRC/$f" && echo "  OK  $f"
done

echo
echo "== numeric gate 1: device-side rejection sampler =="
"$PY" "$DIR/rejection_device_side.py"

echo
echo "== numeric gate 2: device-side accepted-count + bonus + greedy-exactness =="
"$PY" "$DIR/accepted_count_bonus_device.py"

echo
echo "ALL OFF-CARD GATES PASS (compile + both numeric self-tests)."
