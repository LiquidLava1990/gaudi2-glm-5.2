# ENGINE_BYTEEXACT_DIAG — the route-2 replay 5.48e-3 divergence: root cause + fix

**Date:** 2026-06-24  **Author:** read-only deep-analysis (no card, no live-engine edits)
**Subject:** `mmel/route2_real_island` replaying `mmel/cap_routed/island.recipe` is P1-PASS
(1.000 fence/step) but P2-FAIL: replay output (`out_got.bin`) vs bridge `out_ref.bin` =
relNorm **5.48e-3**, 4278/12288 mismatching bytes; neither output-class candidate (`171`
nor `2`) is byte-exact.

---

## TL;DR — the single most-likely cause (decisive)

**`island.recipe` (the 0623 capture) is NOT the graph that produced `out_ref.bin`.** It is a
*different, scaffolded compilation* of the same `fused_moe` op, mis-selected by
`capture_routed_island.py`'s **signature-selection fallback** (`_select_routed_recipe`,
capture_routed_island.py:540-556) because the **ground-truth launch dump was never
preserved** (`launch_tensors.tsv` is absent → `_bind_from_launch_dump` could not run →
`_bind_recipe_to_staged` ran instead). `out_ref.bin` was written at
**capture_routed_island.py:711** from the **eager `out_t` graph**; `island.recipe` is a
*different* `_rcache` blob (the 89700-B / 59-tensor one, with a DUPLICATE output —
`OUT_SCRATCH 2` + `OUT 171`). Replaying that other-but-mathematically-identical graph
reproduces the MoE to the **bf16-rounding floor**, which is ~5.5e-3 — *not* 1e-8.

The 5.48e-3 is therefore the **replay correctly reproducing a DIFFERENT-but-VALID bridge
graph's bf16 rounding**, measured against an oracle (`out_ref`) written from *another*
graph. The replay math is RIGHT; the **gate's oracle does not belong to the selected
recipe**. (Candidate cause #3 in the prompt — confirmed.)

This is a **capture-path regression**: the 0621 capture (`cap_routed.bak_0621/`) was
**byte-EXACT (relNorm 0.0, 0/12288)** with a clean **58-tensor, single-output** recipe.

---

## THE DECISIVE EVIDENCE — the "equilateral triangle"

Recomputing the per-expert int4 MoE on the CPU in fp32 from the captured `.bin` inputs and
comparing all three points (measured here, read-only):

| pair | relNorm |
|---|---|
| CPU fp32 ideal  vs  `out_ref` (bridge oracle) | **5.80e-3** |
| CPU fp32 ideal  vs  `out_got` (our replay)    | **5.96e-3** |
| `out_got` (replay)  vs  `out_ref` (oracle)    | **5.48e-3** |

All three distances are **~equal (~5.5-6e-3)** → `out_ref` and `out_got` are **two
independent bf16 roundings of the *same* computation**, each ~equidistant from ideal and
from each other. Character of the diff: median |Δ|=0.00146, max |Δ|=0.0117, got/ref ratio
mean **0.99933** (std 0.048) over 68% of elements — a **small, distributed, ~1-ULP-tail**
perturbation.

**Why this rules out a wrong-input bind (causes #1/#2):** an expert-swap or wrong-`x` bind
would put `out_got` *tens of percent* from BOTH ideal and `out_ref` — a large, asymmetric
error. Here `out_got` is *as close to ideal as `out_ref` is*. Same math, different rounding
= different graph, not different inputs. Corroborated directly:
- live input `15.bin` == `x.bin` (md5 identical) → cause #2 (wrong x) **FALSIFIED**.
- the 8 per-expert weight bins are byte-identical (`9.bin`==`30.bin`==`50.bin`, same md5 —
  identical-experts default), so weight-order/expert-swap is a **no-op** → cause #1's
  expert-swap mechanism cannot produce this. Router bins (`22,42,…`) are the only distinct
  per-slot inputs (2 B each) and are all present/sized.
- the capture's own log already recorded `out_ref vs per-expert oracle: relNorm=4.77e-03`
  (capture_routed_island.py:743) — the SAME ~5e-3 floor, written into `out_ref` at capture
  time. The gate compares the replay against an oracle that was *never* 1e-8-tight.

---

## WHY THE RECIPE IS THE WRONG ONE (the mechanism, with file:line)

1. **`out_ref` is the EAGER op output, captured before recipe selection.**
   `capture_routed_island.py:708-711`:
   ```
   out_t = torch.ops.hpu_moe_ext.fused_moe(x, w13p, s13, z13, w2p, s2, z2, rws)
   htorch.mark_step(); htorch.hpu.synchronize()
   out_ref = out_t.detach().to(torch.bfloat16).cpu().clone()
   ```
   This compiles graph **G_eager** and serializes its bytes to `out_ref.bin`.

2. **Then the per-expert oracle compiles MORE recipes into `_rcache`.**
   `capture_routed_island.py:738-740` calls `_ref_one` → `torch.ops.hpu.convert_from_uint4`
   for every expert → those `convert_from_uint4` sub-op graphs ALSO land blobs in `_rcache`.
   Confirmed on disk: `cap_routed/_rcache/` holds **7 fresh `.recipe` blobs** (sizes 89700,
   88848, 20398, 15705, 15577, 12445, 8631).

3. **The selector cannot identify G_eager — no ground-truth dump exists.**
   `_select_routed_recipe` (capture_routed_island.py:486-556) tries a tensorId join against
   the launch dump first, but **`launch_tensors.tsv` is absent** for this capture (verified:
   no `cap_routed/launch_tensors.tsv`; the only one on disk is the unrelated `cap_fp8/`).
   So the tensorId-join branch (lines 522-539) finds nothing and it **falls to
   SIGNATURE-SELECTION** (lines 540-556): "pick the blob with ≥8 of each weight-size class +
   ≥8 routers". That predicate matches **multiple** blobs (the 89700 *and* the 88848 are both
   full routed recipes); it iterates `cands` which are sorted **largest-first** (line 509),
   so it returns the **89700-B / 59-tensor** blob — **not necessarily G_eager**.

4. **The selected blob is a scaffolded compilation with a DUPLICATE output.**
   `cap_routed/manifest.txt`: 59 launch tensors, with **two** 12288-B output-class tensors —
   `2  12288  OUT_SCRATCH` and `171  12288  OUT`, non-sequential IDs (interleaved
   `3,4,5 / 9,10,11 / 15 / 22 …`). The 0621 byte-exact capture
   (`cap_routed.bak_0621/manifest.txt`): **58 tensors, ONE output (`57`)**, sequential IDs.
   Two outputs + 59 tensors ≠ the clean eager op recipe → this blob is a different
   GC compilation (different fusion/scratch/output-aliasing) whose bf16 rounding differs
   from G_eager by the observed ~5e-3.

5. **`out_ref` was the recipe's own output in 0621 → byte-exact.** `cap_routed.bak_0621`
   replays to **relNorm 0.0, 0/12288 mismatching bytes** (measured here). Same harness, same
   op, same math — the ONLY difference is the recipe-selection landed the right (single-
   output) blob that quarter. **The 0623 capture regressed the selection.**

This is exactly why scanning candidates `171` and `2` both fail (the prompt's FALSIFIED
relabel hypothesis from ENGINE_FIX_NEXT.md §BUG-2): **neither output of the wrong recipe can
equal an oracle written from a different recipe.** The relabel hypothesis was treating a
wrong-recipe problem as a wrong-output-tensor problem.

---

## RANKED ROOT-CAUSE HYPOTHESES

| # | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| **1** | **Wrong RECIPE selected: `island.recipe` ≠ the graph that wrote `out_ref` (signature-selection picked a different, scaffolded `_rcache` blob; ground-truth launch dump absent).** | **CONFIRMED — root cause** | equilateral triangle (5.80/5.96/5.48e-3 all equal); 0621 byte-exact w/ 58-T single-out recipe vs 0623 59-T dual-out; 7 fresh blobs in `_rcache`; no `launch_tensors.tsv`; selector falls to signature path (capture:540-556) which matches >1 blob and returns largest-first. |
| 2 | `out_ref` is a wrong/loose oracle (eager-op output, itself ~5e-3 from ideal) → gate, not replay, is wrong | **PARTLY TRUE / secondary** | `out_ref` IS the eager `out_t` (capture:711), and is 5.80e-3 from ideal. But it WOULD be a valid oracle *if* the selected recipe were G_eager. The gate is only "wrong" because it's paired with the wrong recipe. Fixing #1 makes `out_ref` the correct 1e-8 oracle again. |
| 3 | Input bind wrong identity (expert-swap / wrong-x) — "the right COUNT but wrong CONTENT per slot" | **FALSIFIED** | `15.bin`==`x.bin`; 8 weight bins md5-identical (swap is a no-op); error is symmetric ULP-tail not large/asymmetric; relNorm would be ≫1e-2 for a real swap. |
| 4 | Output-tensor relabel (`171` vs `2`) | **FALSIFIED** (already, on-card + here) | both candidates ~5.48e-3; a duplicate-output recipe can't match a different recipe's oracle on either output. |
| 5 | Scratch/workspace init affecting output | **FALSIFIED** | output is fully deterministic & coherent (norm 23.91, all 6144 nonzero, matches ideal to 6e-3); uninit scratch would give garbage or run-to-run nondeterminism, not a stable 1-ULP tail. Harness zero-inits all non-input buffers (route2_real_island.c:680-683). |

---

## THE FIX

**File:** `mmel/capture_routed_island.py` — the capture must select the recipe by
**GROUND TRUTH**, not by signature. Two concrete, ordered changes:

### Fix A (primary) — preserve + require the launch-tensor ground-truth dump
The machinery ALREADY exists and is preferred (`_bind_from_launch_dump`,
capture_routed_island.py:427-477; selected at :843-848) — it just never had a dump to read.

1. The capture sets `SYN_DUMP_LAUNCH_TENSORS=<dir>/launch_tensors.tsv` (capture:698-704) and
   relies on **`libsynfence.so`** to honor that env and emit one block per launch
   (`# launch <seq> tensors=<n>` then `name\taddr\ttensorId`). **Verify `libsynfence.so`
   actually writes the dump** (it is absent → the interposer either ignores
   `SYN_DUMP_LAUNCH_TENSORS` or was not `LD_PRELOAD`ed during capture). The capture MUST run
   under `LD_PRELOAD=$HOME/AI/mmel/libsynfence.so` (it currently is not guaranteed —
   route2 is, but the *capture* python is the one that needs it here).
2. **Make a missing dump FATAL** when a recipe was selected by signature. Today
   `_select_routed_recipe` silently returns `(p, rts, None)` on the signature path
   (capture:555) and the caller proceeds with the `(role,size,ordinal)` heuristic
   (capture:849-854). Change: if `gt_name_to_addr is None`, **raise** — refuse to write a
   capture whose recipe is not address-joined to the buffers that produced `out_ref`. (This
   turns the exact silent regression that produced this bug into a LOUD capture failure.)

### Fix B (make the oracle provably the selected recipe's own output)
Even with the dump, the surest guarantee is to **serialize `out_ref` FROM THE SELECTED
RECIPE**, not from the eager `out_t`:

- After `_select_routed_recipe` returns the chosen blob, **re-launch that exact recipe**
  (via the same `synLaunchWithExternalEvents`/`synLaunch` path the harness uses) with the
  ground-truth-bound buffers, read back the resolved OUT tensor, and write THAT to
  `out_ref.bin`. Then `out_ref` is by-construction the selected recipe's own bf16 output →
  replay is 1e-8 byte-exact. (This is the same self-validation the docstring at
  capture:38-41 promises — "proves the recipe it just wrote deserializes and that every IN
  tensor it staged matches" — extended to the OUTPUT.)

Minimal version of Fix B if a full re-launch in capture is too heavy: keep `out_ref` from
`out_t`, but **assert the selected blob is G_eager** by requiring the address join
(`_bind_from_launch_dump`) to cover the `out_t.data_ptr()` (capture:727, `addr_to_src[out_t]
= (..,"OUT","out")`). If the selected recipe's OUT tensorId/addr does not join to
`out_t`'s address, it is the wrong blob → raise. Fix A's dump is the prerequisite for this.

**Do NOT** "fix" this by loosening the P2 gate to a tolerance. The byte-exact gate is correct
and is the whole point of route-2; the 0621 capture proves 1e-8 is achievable. The bug is
the capture handing the gate a mismatched (recipe, oracle) pair.

> Note: the prior on-card-added probe-resolve in `mmel_moe_island.py`
> (`_resolve_output_from_probe`, :560-634) and the multi-candidate scan in
> `route2_real_island.c` (:859-889) are **correct as diagnostics but cannot fix this** —
> they search for a byte-exact *output tensor of the loaded recipe*, and none exists when the
> recipe itself is the wrong one. They will keep raising `BUG-2 UNRESOLVED`. The fix belongs
> in capture, not in the replay's output resolution.

---

## THE PRECISE ON-CARD TEST TO CONFIRM (orchestrator runs; no card here)

**Step 1 — re-capture with the ground-truth dump (Fix A), on a FREE card, op .so loaded:**
```
LD_PRELOAD=$HOME/AI/mmel/libsynfence.so \
  MOE_ROUTED_SO=$HOME/AI/hpu-moe-ext/tpc_kernel/opbackend/build/libmoe_fused_routed_lazy.so \
  python $HOME/AI/mmel/capture_routed_island.py --dir $HOME/AI/mmel/cap_routed_gt
```
Expected: capture log prints `binding : GROUND-TRUTH from the bridge's launch array`
(capture:847), `launch-join : N/59 recipe tensors joined …` (capture:475), and
`cap_routed_gt/launch_tensors.tsv` EXISTS and is non-empty. If it instead prints
`(role,size,ordinal) heuristic` or the WARN at :850, Fix A's dump is still not being written
— fix `libsynfence.so`'s `SYN_DUMP_LAUNCH_TENSORS` honoring before proceeding.

**Step 2 — replay the ground-truth capture (the byte-exact gate):**
```
LD_PRELOAD=$HOME/AI/mmel/libsynfence.so \
  $HOME/AI/mmel/route2_real_island $HOME/AI/mmel/cap_routed_gt 200 20
```
PASS CRITERIA (BOTH):
- **(P1)** `HOST_FENCES/step = 1.000` + `>>> (P1) PASS` (unchanged — selection doesn't touch
  the launch path).
- **(P2)** `>>> (P2) PASS: BYTE-IDENTICAL to the bridge (0 mismatching bytes)` on the manifest
  `OUT` tensor — relNorm 0.0, mismatching_bytes **0**/12288 (the 0621 outcome, restored).

**Cheap confirmation available WITHOUT re-capture (validates the diagnosis now):** the
0621 backup already replays byte-exact — re-point the harness at it:
```
LD_PRELOAD=$HOME/AI/mmel/libsynfence.so \
  $HOME/AI/mmel/route2_real_island $HOME/AI/mmel/cap_routed.bak_0621 200 20
```
Expected: **(P2) PASS, 0/12288** (its `out_got.bin`==`out_ref.bin` on disk already, measured
here). That a clean single-output capture is byte-exact while the dual-output 0623 capture is
5.48e-3 is the proof that the cause is recipe-selection, not the launch/bind path.

**Negative control (proves it's not inputs):** the equilateral triangle above was computed
purely from the on-disk `.bin`s; a wrong-input replay would have broken the symmetry. No card
needed for that control — it already holds.
