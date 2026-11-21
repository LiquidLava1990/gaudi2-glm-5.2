#!/bin/bash
# ==================================================================================================
# build_glm52.sh — GATED, autonomous GLM-5.2 quant build. Waits for the BF16 download to
# /mnt/data1/GLM-5.2 to COMPLETE (282 shards + index), then runs the 3 quant stages in the m3calib CPU
# venv (card-free — NEVER touches the Gaudi cards / the serving box). Safe to launch in the background.
#
#   stage int4 : routed experts -> int4 (AutoRound model-free RTN) -> /mnt/fastmodels/GLM-5.2-int4-experts-AutoRound
#   stage fp8  : non-expert big Linears (layers 0..77) -> per-tensor fp8 -> /mnt/fastmodels/glm52-fp8-other
#   stage mtp  : native MTP head (layer 78) -> per-tensor fp8 -> /mnt/fastmodels/glm52-fp8-l78
#
# Usage:  ./build_glm52.sh [all|int4|fp8|mtp]   (default all). Logs to glm52/build.log.
# ==================================================================================================
set -uo pipefail
VENV=$HOME/.venvs/m3calib/bin/python3
Q=$HOME/AI/glm52/quant
SRC=/mnt/data1/GLM-5.2
LOG=$HOME/AI/glm52/build.log
mkdir -p $HOME/AI/glm52
exec >> "$LOG" 2>&1
echo "==================== build_glm52 ($*) start $(date) ===================="

_shards() { ls -1 "$SRC"/*.safetensors 2>/dev/null | wc -l; }
_index()  { [ -f "$SRC/model.safetensors.index.json" ]; }

# 0) wait for the download to complete (poll every 10 min; card-free)
while true; do
  n=$(_shards)
  if [ "$n" -ge 282 ] && _index; then echo "download COMPLETE ($n/282 + index) $(date)"; break; fi
  echo "waiting for download: $n/282 shards, index=$(_index && echo yes || echo no) $(date)"
  sleep 600
done

_stage() {  # label script flag
  echo "-------------------- STAGE $1 start $(date) --------------------"
  if ! $VENV "$Q/$2" "$3"; then echo "!!!! STAGE $1 FAILED $(date)"; exit 1; fi
  echo "-------------------- STAGE $1 DONE  $(date) --------------------"
}

case "${1:-all}" in
  int4) _stage int4 quantize_glm52_int4.py --run ;;
  fp8)  _stage fp8-other quantize_glm52_fp8_other.py --run ;;
  mtp)  _stage mtp-head quantize_glm52_mtp_head.py --run ;;
  all)
    _stage int4 quantize_glm52_int4.py --run
    _stage fp8-other quantize_glm52_fp8_other.py --run
    _stage mtp-head quantize_glm52_mtp_head.py --run
    ;;
  *) echo "unknown stage: $1 (use all|int4|fp8|mtp)"; exit 2 ;;
esac

# post-quant LOUD self-check (the 3-tier contract)
echo "-------------------- POST-QUANT SELF-CHECK $(date) --------------------"
$VENV - <<'PY'
import json, os
def idx(d):
    f = os.path.join(d, "model.safetensors.index.json")
    return json.load(open(f))["weight_map"] if os.path.exists(f) else {}
i4 = idx("/mnt/fastmodels/GLM-5.2-int4-experts-AutoRound")
fo = idx("/mnt/fastmodels/glm52-fp8-other")
l7 = idx("/mnt/fastmodels/glm52-fp8-l78")
qw = [k for k in i4 if k.endswith(".qweight")]
assert qw, "int4 ckpt has NO .qweight (experts not quantized)!"
assert all(".mlp.experts." in k for k in qw), "a NON-expert tensor was int4-quantized!"
assert any(k.endswith(".weight_scale") for k in fo), "fp8-other has NO weight_scale!"
assert not any(".mlp.experts." in k for k in fo), "fp8-other contains a routed expert (must stay int4)!"
assert not any(".indexer." in k for k in fo), "fp8-other touched the DSA indexer (must stay bf16)!"
assert not any(k.endswith(".mlp.gate.weight") for k in fo), "fp8-other touched the router gate!"
assert any(k.endswith(".weight_scale") for k in l7), "fp8-l78 (MTP head) has NO weight_scale!"
print(f"POST-QUANT SELF-CHECK PASS: int4 {len(qw)} expert .qweight; "
      f"fp8-other {sum(k.endswith('.weight_scale') for k in fo)} fp8 Linears (no experts/indexer/gate); "
      f"fp8-l78 {sum(k.endswith('.weight_scale') for k in l7)} fp8 head weights.")
PY
echo "==================== build_glm52 DONE $(date) ===================="
