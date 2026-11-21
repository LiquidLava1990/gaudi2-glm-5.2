#!/bin/bash
# Re-run every CARD-FREE GLM-5.2 gate (no Gaudi, no serve). Green here = all the fabric-independent
# software is correct; the only remaining steps are the (auto-gated) quant run + the on-card serve.
PY=python3
VENV=$HOME/.venvs/m3calib/bin/python3   # for the torch-needing fp8 numeric check
AI=$HOME/AI
pass=0; fail=0
chk() { # label cmd...
  local label="$1"; shift
  if "$@" >/tmp/glm52_val.out 2>&1; then echo "  PASS  $label"; pass=$((pass+1));
  else echo "  FAIL  $label"; tail -3 /tmp/glm52_val.out | sed 's/^/        /'; fail=$((fail+1)); fi
}
export PYTHONDONTWRITEBYTECODE=1
echo "==== GLM-5.2 card-free validation ===="
chk "int4 quantizer --dry-run (experts-only + 3 asserts)"      $PY $AI/glm52/quant/quantize_glm52_int4.py --dry-run
chk "fp8-other --plan (selection + asserts)"                   $PY $AI/glm52/quant/quantize_glm52_fp8_other.py --plan
chk "fp8-other --validate (per-tensor fp8 numerics, m3calib)"  $VENV $AI/glm52/quant/quantize_glm52_fp8_other.py --validate
chk "mtp-head --plan (layer-78 selection locked)"              $PY $AI/glm52/quant/quantize_glm52_mtp_head.py --plan
chk "fp8-other graft --selftest (routing + index parse)"       $PY $AI/hpu-moe-ext/hpu_moe_ext/glm52_fp8_other_graft.py --selftest
chk "DSA IndexShare wire 17/17 (cadence == real config)"       $PY $AI/hpu-dsa-ext/hpu_dsa_ext/tests/test_glm_moe_dsa_wire.py
chk "IndexShare fired-count check --selftest"                  $PY $AI/glm52/bench/glm52_indexshare_check.py --selftest
chk "device-side rejection sampler numerics (async+spec)"      $VENV $AI/glm52/async_spec/rejection_device_side.py
chk "build_glm52.sh syntax"                                    bash -n $AI/glm52/build_glm52.sh
chk "trace_glm52.sh syntax"                                    bash -n $AI/glm52/bench/trace_glm52.sh
echo "==== $pass passed, $fail failed ===="
exit $fail
