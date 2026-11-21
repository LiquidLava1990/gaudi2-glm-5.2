#!/usr/bin/env python3
# STEP B (ENGINE_FIX_NEXT.md): in-process probe of the Python single-island replay.
# Validates BUG1 (no synLaunch status=1) + BUG2 (probe resolves a byte-exact OUT). On-card.
import os, importlib.util, sys
os.environ.setdefault("MMEL_CHAIN_MOE_OP", "2")
CAP = os.environ.get("MMEL_CAP_ROUTED_DIR", "$HOME/AI/mmel/cap_routed")
SO = os.environ.get("MOE_ROUTED_SO",
                    "$HOME/AI/hpu-moe-ext/tpc_kernel/opbackend/build/libmoe_fused_routed_lazy.so")
import habana_frameworks.torch  # noqa: F401  acquires the card
import torch
torch.ops.load_library(SO)
assert hasattr(torch.ops, "hpu_moe_ext") and hasattr(torch.ops.hpu_moe_ext, "fused_moe"), \
    "fused_moe op not registered after load_library"
p = "$HOME/AI/vllm-gaudi-patch/v1/worker/mmel_moe_island.py"
spec = importlib.util.spec_from_file_location("vllm_gaudi.v1.worker.mmel_moe_island", p)
mmi = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mmi
spec.loader.exec_module(mmi)
m = mmi.RoutedIslandManifest.parse(CAP)
print("PARSE OK: live=%r out=%r scratch=%r n_static=%d"
      % (m.live_in_name, m.out_name, getattr(m, "scratch_names", ()), len(m.static_in_names)))
r = mmi.MoeBlockIslandReplay(manifest=m).warmup_once()   # probe-launch + byte-exact gate
print("WARMUP OK: resolved OUT =", getattr(r, "_resolved_out_name", "<none>"))
h = torch.zeros(1, 6144, dtype=torch.bfloat16, device="hpu")
out = r.run(h)   # must NOT raise status=1
print("run() OK: out.shape=%s dtype=%s norm=%.4f"
      % (tuple(out.shape), out.dtype, float(out.float().norm().cpu())))
print(">>> STEP B PASS: Python single-island replay launches + byte-exact (BUG1+BUG2 fixed)")
