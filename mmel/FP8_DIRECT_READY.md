# FP8_DIRECT_READY — Lever 3 (int4->fp8 DIRECT dequant) BUILT + CARD-FREE VALIDATED

**Date:** 2026-06-22. **Agent:** CPU-only fp8-direct build agent (no card, no serve, no
`--device=/dev/accel` — card-free docker compile + pure-numpy validation only).

**TL;DR:** Lever 3 (`HPU_MOE_FP8_DIRECT`) is **BUILT (`BUILD_FP8_NODES=1`) and card-free
GREEN**. The fp8 nodes are no longer a scaffold — the rebuilt `.so` emits the real
`dequantize_4_bit->fp8` (CAST_CLIP) + `fp8_gemm` chain. The card-free gates prove the new
direct-fold path is **bit-identical to the two-hop** (`relNorm 0.0`), lands at the
**~6.4e-2 double-quant floor** (0.0747 < 0.08), shows **`|got|/|ref| = 0.9946` (NO 2x trap)**,
and the negative control reintroduces the trap. **The prior on-card A/B was a FALSE NULL — a
STALE `.so` (fp8-op-loaded=0); the `.so` is now FRESH + verified.** The orchestrator's on-card
test (stacked on KBUCKET) is below; do NOT run it from this agent.

---

## 1. The rebuilt `.so` (the deliverable)

Both built CPU-only in `vllm-gaudi:next` with `BUILD_FP8_NODES=1`, link-gap check PASS
(OpBackend/BuildNode/KernelRegistry resolve), `MoeFusedExpertFp8::AddNode` symbol present:

| artifact | path | bytes | sha256 | serve path |
|---|---|---:|---|---|
| **LAZY (production serve)** | `hpu-moe-ext/tpc_kernel/opbackend/build/libmoe_fused_expert_fp8_lazy.so` | 564072 | `737ecf91…f990bf` | loaded under `PT_HPU_LAZY_MODE=1` (the serve) |
| EAGER (test harness) | `…/build/libmoe_fused_expert_fp8.so` | 402392 | `f5d90245…a655d5` | loaded by `test_fused_expert_fp8_op.py` non-lazy |

- **BUILD_FP8_NODES=1 CONFIRMED** by exact-match guid string literals compiled into BOTH
  `.so` (these appear ONLY inside `#if BUILD_FP8_NODES` in the shared header): `fp8_gemm`,
  `convert_to_fp8`, `reduce_max_multi_dim_fwd`, `abs_fwd`, `add_fwd`, `div_fwd`,
  `dequantize_4_bit` (1 each). Control: the int4-bf16 `libmoe_fused_expert.so` has **0** of
  the fp8 guids — clean separation.
- **Deterministic build:** byte-identical (sha-equal) to the prior fresh build it replaced
  (`.prev` kept). Source→artifact mapping is stable; no env drift.
- Build commands (card-free; the orchestrator can reproduce):
  ```
  # LAZY (serve):
  docker run --rm -e PT_HPU_LAZY_MODE=1 -v $HOME/AI/hpu-moe-ext/tpc_kernel:/work \
    -w /work/opbackend vllm-gaudi:next bash -c 'BUILD_FP8_NODES=1 bash build_fp8_lazy.sh'
  # EAGER (test):
  docker run --rm -v $HOME/AI/hpu-moe-ext/tpc_kernel:/work \
    -w /work/opbackend vllm-gaudi:next bash -c 'BUILD_FP8_NODES=1 bash build_fp8.sh'
  ```

The DIRECT path is the `direct_fp8` branch in
`hpu-moe-ext/tpc_kernel/opbackend/moe_fused_expert_fp8_backend_shared.h` (`dequant_fp8`
lambda, L196-232): `div_fwd(w_scale_int4, s_fp8)` folds the recovery scale, then ONE
`dequantize_4_bit` with `params.mode = CAST_CLIP` straight to fp8 — emitting **1 dequant node
+ 1 div_fwd + 1 cast** per weight (vs the two-hop's 8). `s_fp8` is `fp8_gemm`'s `scaleB`.

## 2. Card-free validation (triple-checked, all GREEN)

The full `test_fused_expert_fp8_op.py` is on-card (imports `habana_frameworks`, runs on
`dev="hpu"`) — NOT run here. The card-free equivalents (pure numpy, model the e4m3 grid +
the dequant/cast/gemm math parameterized by the fn/fnuz bias) cover the 8e-2 floor + the 2x
trap, and were run:

**(a) `hpu-moe-ext/tests/fp8_experts_numeric_cardfree.py`** (the env-referenced gate) — PASS:
- scale-cancel round-trip relNorm **0.029** at BOTH biases; GEMM fnuz-vs-fn product drift
  **0.0** (the bias cancels exactly).
- round-trip path coherent at relNorm **0.0700 < 0.08** (the int4->fp8 double-quant floor);
  the **un-recovered** int4->fp8 write reproduces the **2.003x** trap it must avoid.
- FP8_MAX = **240** (fnuz) provenance confirmed.

**(b) `hpu-moe-ext/tests/fp8_direct_fold_cardfree.py`** (NEW — proves the SPECIFIC fold the
rebuilt `.so` emits, the `.cpp` DIRECT-DEQUANT PROOF claim) — PASS:
- **stored-bits identity: relNorm 0.0** — `dequant_fp8(fold)` writes the EXACT same hf8 grid
  values as `convert_to_fp8(W_real, 1/s)`.
- **output identity: `y_direct == y_twohop` at relNorm 0.0** (full expert, both GEMMs);
  relNorm vs fp64 ref **0.0747 < 0.08**; **`|got|/|ref| = 0.9946 ≈ 1.0` (NO 2x)**.
- **negative control:** dropping the `s_fp8` recovery → output grossly wrong (ratio ≫ 1) →
  proves the recovery scaleB is exactly what cancels the fn-vs-fnuz factor.

Both validators `py_compile`-clean in-container; `test_fused_expert_fp8_op.py` syntax OK.

> **The 2x-trap check `|got|/|ref|`** is the load-bearing gate (catches the fn-vs-fnuz bug).
> Card-free it reads **0.9946** (recovered) vs **2.003** (un-recovered). The on-card test
> (`test_fused_expert_fp8_op.py`) has the SAME check built in (L166-168) — demand ~1.0 there.

## 3. WHY THE PRIOR ON-CARD A/B FAILED (the blocker — found + fixed)

`mmel/ab_FP8B2.txt` (2026-06-22 **00:37**, env `glm52-b1fp8timed`) showed:
```
ENGAGE: alloc-direct-scale=8  fp8-op-loaded=0  fallback-warnings=0
*** WARNING: fp8 path did NOT fully engage (alloc=8 op=0) -> ... (FALSE NULL).
```
`alloc-direct-scale=8` = the DIRECT scales were precomputed on all 8 workers (flags ON,
layout=stacked OK). But `fp8-op-loaded=0` = the decode-time log `"loaded FUSED fp8 op
torch.ops.hpu_moe_ext_fp8.fused_expert_fp8"` never fired → the fp8 op fell back to int4 →
the step-ms was the int4 path (a **FALSE NULL**, not a real fp8 measurement).

**Root cause:** the LAZY `.so` was **STALE/absent at 00:37** — it was rebuilt an hour LATER
at **01:37** (and again, byte-identically, by this agent at 07:34). The sources were edited
~23:53; the A/B at 00:37 loaded the Jun-19-era build (the `.so.jun19bak` confirms it). The
`.so` is now FRESH (07:34, newer than all sources) and verified. **No code/scale bug — pure
build-staleness.** Re-running the A/B now should engage (mandatory engagement proof below).

## 4. THE ORCHESTRATOR'S ON-CARD TEST (do NOT run from this agent)

**Stacking:** at true **bs=1** the fp8 path's `_fp8_fused_moe_routed`
(`moe_wna16_hpu.py:1632`) takes the routed-K branch keyed on **`HPU_MOE_ROUTED_K=8`** (the
SAME routed-8 gather as Lever 1 — `fp8_routed_moe.fp8_fused_moe` K-gather, L776). So Lever 3
**already rides the routed-8 gather**; `HPU_MOE_ROUTED_KBUCKET=1:8` is the explicit
bucket form (and covers the MTP bs>1 verify regime for the int4 path).

**Ready env (BUILT this pass):** `models/glm52-b1fp8kbucket.env` — byte-identical to the
proven `models/glm52-b1kbucket.env` (KBUCKET routed dequant+gather base + step-timer N=50)
**PLUS exactly the 3 fp8 flags** `HPU_MOE_FP8_EXPERTS=1 HPU_MOE_FP8_FUSED=1
HPU_MOE_FP8_DIRECT=1` (strict one-variable delta — verified; VLLM_ARGS identical).

```
# A/B (run BOTH; same routed-8 gather, ONLY the dequant precision/compute differs):
cd $HOME/AI && ./containers.sh on glm52-b1kbucket      # ARM A: int4->bf16->bf16-MME
cd $HOME/AI && ./containers.sh on glm52-b1fp8kbucket   # ARM B: int4->fp8(1 node)->fp8-MME
```
(A simpler ARM B that also works at bs=1, no explicit KBUCKET: the pre-existing
`models/glm52-b1fp8timed.env` — `HPU_MOE_ROUTED_K=8` + the 3 fp8 flags + step-timer. Use
`glm52-b1fp8kbucket` for the strict KBUCKET-stacked comparison.)

**MANDATORY engagement proof (else the A/B is STILL a false null — grep the worker logs for
BOTH; report `alloc=N op=M`):**
1. `_alloc_fused_fp8_scale precomputed per-expert DIRECT int4->fp8 recovery scales`  (load)
2. `loaded FUSED fp8 op torch.ops.hpu_moe_ext_fp8.fused_expert_fp8`                  (1st decode)

If #2 is absent: confirm `build/libmoe_fused_expert_fp8_lazy.so` present + `PT_HPU_LAZY_MODE=1`;
the loader (`fp8_routed_moe.py:639-660`) logs a LOUD error on a mode/.so mismatch.

**Gates (DSA build quality bar):**
- **A. NUMERIC — `8e-2` relNorm + `|got|/|ref|≈1`:** the surgical op test on the box:
  ```
  cd $HOME/AI/hpu-moe-ext/tpc_kernel/opbackend
  PT_HPU_LAZY_MODE=1 FP8_DIRECT=1 python test_fused_expert_fp8_op.py        # GLM shape T=1 H=6144 I=2048 GS=128
  PT_HPU_LAZY_MODE=1 FP8_DIRECT=0 python test_fused_expert_fp8_op.py        # two-hop, must match
  ```
  PASS = relNorm ≤ 0.08 AND `|got|/|ref|` NOT in [1.5, 2.5] (the test prints a LOUD 2x-trap
  warning if it is). Also (serve-side) `HPU_MOE_FP8_EXPERTS_VERIFY=1` for the load-time
  real-op relNorm-vs-int4 gate.
- **B. QUALITY — greedy A/B:** temp=0, "What is the capital of France?" + an arithmetic + a
  list prompt, ARM B vs ARM A. fp8 is a few-% requant → a small greedy divergence is OK ONLY
  if COHERENT (Paris/arithmetic/lists correct). Garbage/repetition ⇒ scale/transpose/offset
  bug — bisect: drop `HPU_MOE_FP8_DIRECT` (two-hop), then `HPU_MOE_FP8_FUSED`, then
  `HPU_MOE_FP8_EXPERTS`. The card-free fold equivalence (relNorm 0.0) predicts DIRECT and
  TWO-HOP decode the SAME tokens — verify that.
- **C. SPEED — device-busy/layer + step-timer:** `HPU_STEP_TIMER=1` (on, N=50) gap_med vs
  ARM A; capture the routed int4->fp8 MoE island device-busy/layer vs the **bf16 678 µs**
  baseline (`SINGLESTREAM_FORWARD_LEVERS.md §3`). Projected step floor with fp8-direct
  ~33-38 ms (§8). Honest caveat: single-stream is ~85% host/AccThread-bound, so the
  compute-term win may be modest until the forward is also overlapped — **measure, don't
  assume** (the prior MoE 8→1 monolithic A/B moved gap_med ~0).

## 5. Files

- **Built:** `hpu-moe-ext/tpc_kernel/opbackend/build/libmoe_fused_expert_fp8_lazy.so`,
  `…/build/libmoe_fused_expert_fp8.so` (both `BUILD_FP8_NODES=1`).
- **Source (unchanged, already complete):**
  `…/opbackend/moe_fused_expert_fp8_backend_shared.h` (the AddNode chain + `dequant_fp8`
  fold), `…/moe_fused_expert_fp8_backend.cpp` (eager frontend),
  `…/moe_fused_expert_fp8_backend_lazy.cpp` (lazy frontend),
  `…/build_fp8_lazy.sh` / `…/build_fp8.sh`.
- **Python wiring (unchanged, already complete):** `hpu_moe_ext/moe_wna16_hpu.py`
  (`_alloc_fused_fp8_scale` L374, `_fp8_fused_moe_routed` L1579, `_FP8_DIRECT` L309,
  stacked-layout precondition L1334), `hpu_moe_ext/fp8_routed_moe.py` (`fp8_fused_moe` L688,
  `_load_fp8_fused_op` L585).
- **Card-free validators:** `hpu-moe-ext/tests/fp8_experts_numeric_cardfree.py` (existing),
  `hpu-moe-ext/tests/fp8_direct_fold_cardfree.py` (**NEW this pass** — the fold-equivalence
  + 2x-trap proof).
- **On-card test harness:** `…/opbackend/test_fused_expert_fp8_op.py` (`FP8_DIRECT=1` toggle).
- **On-card env (NEW this pass):** `models/glm52-b1fp8kbucket.env` (Lever 1 ⊗ Lever 3).
  Pre-existing: `models/glm52-b1fp8timed.env`, `models/glm52-fp8direct.env`.
