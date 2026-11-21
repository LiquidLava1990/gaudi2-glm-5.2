# ENGINE_FIX_NEXT — on-card confirmation of the MMEL route-2 launch + byte-exact fixes

Card-free work is DONE and validated (py_compile + self-tests all green: mmel_chain_layer
15/15, mmel_l6_chain 11/11, mmel_moe_island 7/7). Two on-card runs remain to CONFIRM the
two fixes. **Do NOT run any docker/serve/card command from the editing agent — the
orchestrator (which owns the cards) runs the two steps below.**

Recipe under test: `$HOME/AI/mmel/cap_routed/` (the post-BSGT1 routed int4 MoE island;
59 launch tensors: 57 IN_FILE, OUT `171`, OUT_SCRATCH `2`; live input = the unique 12288-B
IN `15`; M=1 H=6144).

---------------------------------------------------------------------------------------------
## What was changed and why (the two root causes)

### BUG 1 — Python `synLaunch` status=1 (the C harness returns 0 on the SAME recipe)
ROOT CAUSE: `MoeBlockIslandReplay.run()` (mmel_moe_island.py) cloned the live hidden_states
to a fresh-storage buffer under lazy mode, then bound that clone's `.data_ptr()` into the
launch array **without committing the clone**. A `.clone()` under PT_HPU lazy is itself an
un-flushed lazy op: its device storage is NOT materialised until a graph boundary, so the
bound VA is unbacked and `synLaunch` rejects the recipe (status=1 / synInvalidArgument).
The C harness never hits this — it uploads the live bytes to a `synDeviceMalloc` buffer
SYNCHRONOUSLY (always-backed VA).

FIX (mmel_moe_island.py `run()`): after `.clone().contiguous()` under lazy, do
`mark_step()` + `hpu.synchronize()` to MATERIALISE the clone's storage BEFORE the launch
binds it. (The pre-clone `mark_step` flushes the producer graph; the post-clone
`mark_step`+`synchronize` materialises the clone.) Mirrors the proven in-serve op
fused_moe_op.py:147-158 commit-then-bind.

### BUG 2 — byte-exact divergence (the C harness's P2 also FAILS: relNorm 5.48e-3, 4278/12288)
ROOT CAUSE: the capture (`capture_routed_island.py`) selected the **highest-recipe-ID**
output-class tensor as the compared OUT (`171`) and labelled the lower-ID one OUT_SCRATCH
(`2`) — an UNVERIFIED heuristic, because THIS capture used the signature-selection path (no
`launch_tensors.tsv` ground-truth dump was preserved; `_bind_recipe_to_staged` ran, not
`_bind_from_launch_dump`). The bridge's actually-returned tensor (the one `out_ref.bin` was
written from) is very likely the OTHER same-size output-class tensor (`2`, the natural
first/primary output). Comparing the wrong one yields the ~5e-3, ~1-ULP-tail divergence
(NOT a binding error: inputs are all present + size-correct; both `2` and `171` are 12288-B
bf16 outputs with identical descriptor structure in island.recipe).

FIX (mmel_moe_island.py): at warmup the replay now allocates a resident buffer for EVERY
output-class candidate (`171` AND `2`), does ONE probe launch with the captured live input,
reads each candidate back, and **selects the one BYTE-EXACT to out_ref.bin** as the served
output (`_resolve_output_from_probe`). LOUD-raises if NEITHER matches (refuses to serve a
~5e-3-wrong output). The per-step `run()` then returns that probe-resolved tensor. This
self-corrects the capture's id-guess on-card with no manifest edit needed.

FIX (route2_real_island.c, P2 block): on a P2 FAIL it now reads back EVERY output-sized
OUT/OUT_SCRATCH candidate and reports which (if any) is byte-exact to out_ref — turning the
harness into the definitive BUG-2 arbiter and reporting the exact manifest relabel to apply.

Files changed:
- `vllm-gaudi-patch/v1/worker/mmel_moe_island.py`
    - `RoutedIslandManifest.out_candidate_names` (new property)
    - `MoeBlockIslandReplay`: `_out_buffers`/`_resolved_out_name` fields; `warmup_once` now
      allocates all output-class buffers + calls `_resolve_output_from_probe`; new
      `_resolve_output_from_probe` + `_bind_map`; `run()` rewritten to commit the lazy clone
      (BUG-1) and use `_bind_map` + the resolved output (BUG-2).
    - self-tests D3/D6 + `_synthetic_manifest` updated to the post-BSGT1 contract (live `15`,
      out `171`, out-sized scratch `2`).
- `mmel/route2_real_island.c` — P2 multi-candidate byte-exact scan + resolution report.

---------------------------------------------------------------------------------------------
## STEP A — rebuild + run route2_real_island (confirms BUG 1 launch + BUG 2 byte-exact)

Build (in-container, where libSynapse + the TPC op .so live; the .so must be loaded so the
serialized recipe deserialises — the same prereq the original run had):

    cd $HOME/AI/mmel
    gcc -O2 -Wall -Wextra -Wno-unused-parameter -std=gnu11 \
        route2_real_island.c ../csengine/libcsengine.a -lm \
        -L/usr/lib/habanalabs -lSynapse -Wl,-rpath,/usr/lib/habanalabs \
        -o route2_real_island
    # (also ensure libsynfence.so is built — present already — for the P1 fence tally)

Run (the routed int4 op .so loaded into the process; on a FREE card):

    LD_PRELOAD=$HOME/AI/mmel/libsynfence.so \
      $HOME/AI/mmel/route2_real_island $HOME/AI/mmel/cap_routed 200 20

PASS CRITERIA:
  - (P1) "HOST_FENCES/step = 1.000" and ">>> (P1) PASS" (1 host fence/step) — UNCHANGED by
    these edits (the launch path is the same synLaunch; the edit only affects the COMPARED
    tensor + the Python clone-commit, which the C harness does not have).
  - (P2) ONE of:
      (a) ">>> (P2) PASS: BYTE-IDENTICAL" on tensor `171` — then BUG-2 was a stale compare and
          `171` is right after the rebuild; OR
      (b) ">>> (P2) RESOLVED: output-class tensor '2' IS byte-exact to out_ref" — the EXPECTED
          outcome: the real output is `2`, the capture mislabeled it. The harness prints the
          exact fix. The Python replay ALREADY auto-resolves to `2` via the same probe, so no
          code change is needed; OPTIONALLY relabel manifest.txt (`2`->OUT, `171`->OUT_SCRATCH)
          so the default also matches.
  - A ">>> (P2) FAIL: NO output-class candidate is byte-exact" means a GENUINE replay
    divergence (input bind / scratch init / stale recipe) — escalate (do NOT trust the replay).

---------------------------------------------------------------------------------------------
## STEP B — confirm the Python replay launches + is byte-exact in-process (BUG 1 + BUG 2)

This is the actual deliverable: the Python path that previously raised
`MMELChainError synLaunch status=1`. Run the in-container probe (a free card, the routed op
.so loaded, habana_frameworks imported so the device is acquired). The warmup's probe launch
IS the byte-exact gate; a clean warmup == both bugs fixed.

    # in-container, free card, op .so loaded:
    $HOME/.venvs/<container-venv>/bin/python - <<'PY'
    import os
    os.environ["MMEL_CHAIN_MOE_OP"] = "2"
    os.environ["MMEL_CAP_ROUTED_DIR"] = "$HOME/AI/mmel/cap_routed"
    # load the routed int4 op .so FIRST (so synRecipeDeSerialize finds its TPC glob), e.g.:
    #   import torch; torch.ops.load_library(".../libmoe_fused_routed_lazy.so")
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
    r = mmi.MoeBlockIslandReplay(manifest=m).warmup_once()   # <-- probe-launch + byte-exact gate
    print("RESOLVED OUT =", r._resolved_out_name)
    # one live-fed step (12288-B [1,6144] bf16) must NOT raise status=1:
    h = torch.zeros(1, 6144, dtype=torch.bfloat16, device="hpu")
    out = r.run(h)
    print("run() OK, out.shape =", tuple(out.shape), "dtype", out.dtype)
    PY

PASS CRITERIA:
  - warmup_once() COMPLETES (no `MmelIslandError ... synLaunch -> status=1`): BUG 1 fixed.
  - it logs `WARMED routed-island replay: ... resolved OUT='2' (of candidates ['2','171'])`
    (or `'171'` if the rebuild made `171` exact): the probe found a BYTE-EXACT output: BUG 2
    fixed. If warmup raises `BUG-2 UNRESOLVED: NO output-class tensor is byte-exact`, the
    replay genuinely diverges — escalate.
  - `r.run(h)` returns a `[1,6144]` bf16 tensor with NO status=1.

After STEP A+B pass, the single-island Python replay (MMEL_CHAIN_MOE_OP=2) is launch-correct
+ byte-exact in-serve — the substrate the all-7 chain (which hit the SAME status=1 on
cap_norm) reuses; apply the identical clone-commit + probe-resolve to mmel_chain_layer's
per-island replay next.
