# ENGINE_BIND_FIX — the python-vs-C `synLaunch status=1` launch-binding fix

The standalone C harness `route2_real_island` launches the restored 0621 routed-int4 MoE
recipe with `synLaunch status=0` and proves it (P1 1-fence/step + P2 BYTE-IDENTICAL). The
in-serve Python replay (`MoeBlockIslandReplay`) failed the SAME recipe with
`MMELChainError synLaunch status=1`, and the earlier live-input "clone-commit" fix did NOT
resolve it. This documents the actual root cause (a SECOND, distinct uncommitted-VA), the
fix, and the on-card confirm.

Recipe under test: `$HOME/AI/mmel/cap_routed/` — the RESTORED 0621 recipe. Ground truth
from `route2_real_island` (run_pre*.log): **58 launch tensors named `0`..`57`, all dims=2
type=0 (DATA_TENSOR); the single `isInput=0` output is `57`; NO OUT_SCRATCH; workspace =
0.13 MB (131072 B); M=1 H=6144.** P2 = BYTE-IDENTICAL (0/12288). So the recipe + the C launch
are correct, and the bind SET + NAMES match the manifest exactly.

---------------------------------------------------------------------------------------------
## ROOT CAUSE — the workspace VA was captured BEFORE the lazy-materialisation commit

The C struct ABI, the `SYN_FLAGS_TENSOR_NAME` flag, the `DATA_TENSOR` type, and the bound
tensor name-set are ALL byte-identical between the two launch sites (verified):

  * C `synLaunchTensorInfo` (`mmel/syn_min.h:106-113`) vs Python `_LTI`
    (`vllm-gaudi-patch/v1/worker/mmel_l6_chain.py:1379-1387`): both `sizeof == 232` with
    identical field offsets (tensorName 0, pTensorAddress 8, tensorType 16, tensorSize 24
    [25×u64], tensorId 224). NOT the bug.
  * Flag: C passes `SYN_FLAGS_TENSOR_NAME` (`route2_real_island.c:752`); Python passes
    `SYN_FLAGS_TENSOR_NAME` (`mmel_l6_chain.py:1524`). NOT the bug.
  * Tensor set: C binds the 58 names `0`..`57` (`route2_real_island.c:708-712`); Python
    `_bind_map` binds 56 static + live `0` + out `57` = the same 58
    (`mmel_moe_island.py:_bind_map`). Confirmed identical for this recipe (run_pre*.log
    enumerate `0`..`57`; the python parse yields live=`0`, out=`57`, scratch=()). NOT the bug.

The ONE real difference is the **workspace pointer** (`pWorkspace`, the 4th `synLaunch` arg):

  * The C harness `synDeviceMalloc`s the 131072-B workspace SYNCHRONOUSLY, so its VA is
    always backed (`route2_real_island.c:538-540`, passed at `:752`/`:769`).
  * The Python read the workspace VA via `torch.empty(ws, device="hpu").data_ptr()` ONE
    statement BEFORE the lazy-materialisation `mark_step()`+`synchronize()` commit. Under
    PT_HPU lazy, a `torch.empty(...).data_ptr()` read before a `mark_step` is an
    UNCOMMITTED / relocatable address; the commit then materialises the real backing at a
    (possibly different) VA, leaving the captured integer stale/unbacked. Binding that stale
    integer as `synLaunch`'s `pWorkspace` makes the recipe's scratch pointer invalid and
    `synLaunch` rejects the recipe with **status=1 (synInvalidArgument)**.

This is the SAME uncommitted-VA failure class the code already documents + fixes for the live
input (the `run()` comment and the proven `fused_moe_op.py` mark_step→data_ptr pattern), but
it had been MISSED for the workspace because its `data_ptr()` read sat one line too early. The
live-input clone-commit fix could not resolve it — the workspace is a separate allocation, and
the workspace VA is captured at warmup, not per-step.

Why the earlier hypotheses were wrong:
  * "uncommitted live-input VA" — FALSIFIED by the prompt: the probe commits the live input
    (mark_step + synchronize) before launch. The live input was already backed.
  * "manifest set ≠ recipe launch-tensor set / by-id vs by-name / tensorType differs" —
    FALSIFIED by run_pre*.log: the recipe enumerates exactly `0`..`57`, type=0, matching the
    manifest; route2 binds by-name with DATA_TENSOR and gets status=0 + byte-exact.

### Cited file:line
  * C (WORKING): workspace alloc `mmel/route2_real_island.c:538-540`; launch
    `:752` (warmup) / `:769` (measured) — pWorkspace = a synchronous synDeviceMalloc VA.
  * Python (FAILING, pre-fix): workspace VA read pre-commit at
    `vllm-gaudi-patch/v1/worker/mmel_moe_island.py` (old line 524,
    `self._ws_dev_va = int(self._ws_keepalive.data_ptr())` BEFORE the `mark_step()` at old
    line 533), bound into `synLaunch` at the probe launch (`mmel_moe_island.py` ~602) and the
    per-step run (~712). The actual `synLaunch` ctypes call is
    `mmel_l6_chain.py:1522-1527` (`RawCsIslandReplay.launch`).

---------------------------------------------------------------------------------------------
## THE FIX

File: `vllm-gaudi-patch/v1/worker/mmel_moe_island.py`, `MoeBlockIslandReplay.warmup_once`.

1. ALLOCATE the workspace where it was (so it is part of the graph the warmup `mark_step`
   commits), but DO NOT read its `.data_ptr()` there; set `self._ws_dev_va = 0` for now and
   keep the `torch.empty` tensor in `self._ws_keepalive`.
2. AFTER the lazy-materialisation `mark_step()` + `hpu.synchronize()` commit, read the
   workspace VA: `self._ws_dev_va = int(self._ws_keepalive.data_ptr())`. The bound
   `pWorkspace` is now a real, recipe-resolvable VA — exactly what the C harness's
   synchronous synDeviceMalloc gives, so `synLaunch` returns status=0.

The static weights and output buffers were already safe: their `.data_ptr()` is read
post-commit inside `RawCsIslandReplay.build_launch_array` (`mmel_l6_chain.py:1509`), not
captured pre-commit. (`_static_dev_va`, read pre-commit at warmup, is used ONLY in a log
count — never in binding.) No change to `mmel_l6_chain.py`'s launch path was needed: the ABI,
flag, and by-name bind are all correct; the bug was purely the pre-commit workspace VA.

### Deliverable #3 — single-candidate probe-resolve robustness
For the restored 0621 single-output recipe (`out_candidate_names == ('57',)`, route2
P2-proven byte-exact), `_resolve_output_from_probe` now branches on candidate count:
  * SINGLE output-class candidate: that tensor IS the output (nothing to disambiguate). The
    probe still LAUNCHES (populating it); when `out_ref.bin` is present it is a CONFIRMATION,
    not a chooser. A single-candidate mismatch is a LOUD warning (genuine replay-divergence
    signal to chase), NOT a refusal — there is no alternative candidate to switch to, and the
    recipe's structure already settles the choice. The served tensor is the single candidate
    either way, so the probe can never be the fragile thing that breaks the single-output path.
  * MULTIPLE candidates: the strict BYTE-EXACT gate is UNCHANGED — resolve to the matching
    candidate, and refuse to serve (LOUD raise) if NONE matches.

---------------------------------------------------------------------------------------------
## FILES + LINES CHANGED
  * `vllm-gaudi-patch/v1/worker/mmel_moe_island.py`
      - `warmup_once`: workspace allocated pre-commit but its VA read POST-commit (the
        status=1 root-cause fix); `_ws_keepalive` set to `None` when ws==0.
      - `_resolve_output_from_probe`: single- vs multi-candidate branching (deliverable #3).
      - self-tests: D6 adds the single-output-candidate logic (`_single_output_manifest`
        helper, `out_candidate_names == ('57',)`, single-candidate branch); D7 adds the
        workspace-VA ordering REGRESSION GUARD (source assert: the workspace `.data_ptr()`
        read must come AFTER `mark_step()` — no pre-commit read may remain).
  * No change to `mmel_l6_chain.py` (ABI/flag/by-name bind already correct).

---------------------------------------------------------------------------------------------
## CARD-FREE VALIDATION (done)
  * `python3 -m py_compile` of all 4 worker modules (mmel_chain_layer, mmel_l6_chain,
    mmel_l6_exec, mmel_moe_island): OK.
  * Self-tests stay GREEN: mmel_chain_layer 15/15, mmel_l6_chain 11/11, mmel_moe_island 7/7
    (D6 + D7 now also assert the single-output-candidate logic and the workspace-VA
    post-commit ordering invariant).
  * Real-manifest parse of `$HOME/AI/mmel/cap_routed` confirms the restored 0621
    contract: live=`0`, out=`57`, out-candidates=`('57',)`, scratch=(), 56 static, 58
    tensors, single_candidate=True.

---------------------------------------------------------------------------------------------
## ON-CARD CONFIRM (STEP B from ENGINE_FIX_NEXT.md — the orchestrator runs this; the editing
## agent does NOT run any docker/serve/card command)

In-container, FREE card, the routed int4 op `.so` loaded (so `synRecipeDeSerialize` finds its
TPC glob), `habana_frameworks.torch` imported so the device is acquired:

    $HOME/.venvs/<container-venv>/bin/python - <<'PY'
    import os
    os.environ["MMEL_CHAIN_MOE_OP"] = "2"
    os.environ["MMEL_CAP_ROUTED_DIR"] = "$HOME/AI/mmel/cap_routed"
    import habana_frameworks.torch  # acquires the card
    import torch
    torch.ops.load_library(os.environ.get("MOE_ROUTED_SO",
        "$HOME/AI/hpu-moe-ext/tpc_kernel/opbackend/build/libmoe_fused_routed_lazy.so"))
    import importlib.util, sys
    p = "$HOME/AI/vllm-gaudi-patch/v1/worker/mmel_moe_island.py"
    spec = importlib.util.spec_from_file_location("vllm_gaudi.v1.worker.mmel_moe_island", p)
    mmi = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mmi
    spec.loader.exec_module(mmi)
    m = mmi.RoutedIslandManifest.parse(os.environ["MMEL_CAP_ROUTED_DIR"])
    r = mmi.MoeBlockIslandReplay(manifest=m).warmup_once()   # probe-launch (no status=1)
    print("RESOLVED OUT =", r._resolved_out_name)            # expect '57'
    h = torch.zeros(1, 6144, dtype=torch.bfloat16, device="hpu")
    out = r.run(h)
    print("run() OK, out.shape =", tuple(out.shape), "dtype", out.dtype)  # expect (1,6144) bf16
    PY

EXPECTED (both bugs fixed):
  * `warmup_once()` COMPLETES — no `MmelIslandError ... synLaunch -> status=1`: the workspace
    VA is now post-commit (status=0).
  * It logs `WARMED routed-island replay: ... resolved OUT='57' (of candidates ['57'])` and,
    with out_ref present, the single-candidate "confirmed BYTE-EXACT" info line (route2 P2
    parity).
  * `r.run(h)` returns a `[1,6144]` bf16 tensor with NO status=1.
