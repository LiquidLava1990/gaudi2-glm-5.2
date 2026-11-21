# W4A8 int4→fp8 monolithic MoE kernel — BUILD SPEC (2026-06-26)

**Validated by DPQ (arXiv 2505.14638, Intel, on Gaudi-2): int4→fp8→fp8-MME = up to 3× over W4A16.**
The fn/fnuz trap is a MYTH on Gaudi (AMD-only). Direct int4→fp8 is fine. Calibrate fp8 to ±240.

## Goal
A new monolithic MoE op that keeps int4 experts RESIDENT (GLM can't hold fp8 = 90GB/card) but
dequants int4→fp8 IN-KERNEL (SRAM) and runs the native fp8 MME (2× bf16). Stacks the SRAM-residency
win (forward 2.6×) × fp8 MME (2×). Honest: GLM concurrency step is ~208ms of which the MoE forward is
only ~55ms (26%) — the fixed ~153ms tail caps the NET win at ~1.15× on GLM; shines on forward-bound
workloads + at high concurrency (the all-expert cost is FIXED per step → scales linearly).

## The merge (two existing files → one new emit header)
- `moe_fused_monolithic_emit.h` (int4): slice → reinterpret_u4 → `dequantize_4_bit`→bf16 → `batch_gemm`(bf16).
- `moe_fused_monolithic_fp8_emit.h` (fp8): `emit_dynamic_quant`(→fp8+scale, ±240) + `emit_fp8_batch_gemm`
  (the `fp8_gemm` complex-guid, sA per-token, sB per-output-channel) → bf16.

## NEW file: `moe_fused_monolithic_int4fp8_emit.h` — per-chunk chain
For a chunk of C experts (x[T,H] bf16, int4 stacked weights):
1. slice int4 weights [C,...] (reuse `emit_chunk_slice`).
2. `dequant` int4 → bf16  W13_bf16[C,H,2I] (SRAM, non-persistent — reuse int4 `dequant` lambda).
3. **NEW `emit_weight_fp8_quant(W13_bf16, reduce_dim=1)`** → W13_fp8[C,H,2I] + s13[C,1,2I]:
   per-OUTPUT-channel amax over the CONTRACTION axis (dim 1=H), keepDim. mask = 1<<(rank-dim-1)=1<<1=2.
   (abs → reduce_max dim1 → +eps → /240 fwd_scale + 240/x inv_scale → convert_to_fp8(W,inv_scale)).
4. `emit_dynamic_quant(x)` → x_fp8[T,H] + x_s[T,1]; reshape/broadcast to x_fp8_b[C,T,H], x_s_b[C,T,1].
5. `emit_fp8_batch_gemm(x_fp8_b, sA=x_s_b, W13_fp8, sB=s13)` → gu[C,T,2I] bf16  (fp8 MME 2×).
6. slice gate/up; STANDARD SiLU (GLM, NOT swigluoai): silu=gate*sigmoid(gate); h=silu*up  → [C,T,I].
7. `emit_dynamic_quant(h)` → h_fp8[C,T,I] + h_s[C,T,1].
8. `dequant` int4 W2 → bf16 W2_bf16[C,I,H] → `emit_weight_fp8_quant(reduce_dim=1=I)` → W2_fp8 + s2[C,1,H].
9. `emit_fp8_batch_gemm(h_fp8, sA=h_s, W2_fp8, sB=s2)` → y[C,T,H] bf16.
10. yw = y * rw_c[C,T,1] (reuse); reduce_sum over C → [T,H]; add-chain chunks (reuse `emit_monolithic_experts`).

## Wiring
- Backend: `moe_fused_monolithic_int4fp8_backend.cpp` + `_lazy.cpp` (copy `moe_fused_monolithic_backend*.cpp`,
  6 int4 weight inputs + rw, scalar_types bf16 out). New op `torch.ops.hpu_moe_ext.fused_moe_monolithic_int4fp8`.
- Build: add to `tpc_kernel/opbackend/build_monolithic.sh` (or build_monolithic_fp8.sh). In-container, bridge tag.
- Python: `fused_monolithic_moe_int4fp8.py` wrapper; dispatch in `moe_wna16_hpu.py apply_monolithic` under a new
  flag `HPU_MOE_FUSED_MONO_INT4FP8=1` (requires HPU_MOE_FUSED_MONOLITHIC=1). Default OFF, byte-identical.

## STATUS 2026-06-26: BUILT + WIRED ✅ (validating)
- **COMPILED clean first try:** `build/libmoe_fused_monolithic_int4fp8_lazy.so` (568KB) via
  `build_monolithic_int4fp8_lazy.sh`. Files: `moe_fused_monolithic_int4fp8_emit.h` (the W4A8 node chain),
  `_backend_shared.h`, `_backend_lazy.cpp` (op `fused_moe_monolithic_int4fp8`).
- **WIRED:** `fused_monolithic_moe.py` `_load_monolithic_op` swaps to the int4fp8 op under
  `HPU_MOE_FUSED_MONO_INT4FP8=1` (identical signature → router-matrix logic unchanged). Env
  `models/glm52-mono-int4fp8.env` = mono-inimg + the flag.
- **VALIDATING:** serving glm52-mono-int4fp8 (container vllm-glm52-mono-int4fp8). Watch:
  `docker logs vllm-glm52-mono-int4fp8 | grep -iE 'loaded MONOLITHIC.*int4fp8|fp8 MME|error|fp8_gemm'`.
  If it crashes on the fp8 graph: the suspects are the `fp8_gemm` complex-guid params (sA/sB broadcast
  shapes), `convert_to_fp8` output-attr, or the per-channel `emit_fp8_quant` reduce_dim=1 mask.
- **Re-build after a kernel edit:** `docker run --rm -v $HOME/AI/hpu-moe-ext/tpc_kernel:/work
  -w /work/opbackend vllm-gaudi:next bash build_monolithic_int4fp8_lazy.sh`

## 🎉 FINAL RESULT 2026-06-26: W4A8 int4→fp8 SPEEDS UP GLM CONCURRENCY ~1.33× (SOLID, triple-checked)
The **DIRECT int4→fp8 dequant** (DPQ `w_fp8=(w4-z)·s`, group scale folded into the fp8 weight → sB=1; NO
per-step amax, NO bf16→fp8 convert) flipped it from slower to FASTER. `dequantize_4_bit` supports fp8
output on Gaudi-2 (discovery — `get_guid_with_precision("dequantize_4_bit", Float8_e4m3fn)`). Engaged 8/8
ranks, coherent (byte-exact Paris/391/Marseille660), stable n=250:
- **step @ c32: 233.7 (int4 base) → 204 (bf16 mono) → 175.4ms (W4A8) = 1.33× over baseline / 1.16× over bf16.**
- forward 54.5 → **46.6ms** (fp8 MME 2× landed). fwd/s 4.30 → **5.70**. client agg 68.3 → **92–105**.
- The "GLM dequant-bound → fp8 won't help" verdict (below) was WRONG: the direct dequant keeps the dequant
  cost flat (same as int4→bf16) while halving the MME → the step drops. SHIPPABLE: `models/glm52-mono-int4fp8.env`.
- NEXT (more): the per-group fp8 LUT (FireQ) for an even cheaper dequant; push to c64/c128 (the all-expert
  cost is fixed → scales); stack with MTP. The activation fp8 quant (emit_fp8_quant per-token) still runs
  per step — a small further cost to trim.

## (SUPERSEDED) intermediate result: the amax-version was ~2× SLOWER on GLM
- ✅ **Built, compiled clean, ENGAGED on all 8 ranks** (banner: `loaded MONOLITHIC
  fused_moe_monolithic_int4fp8 op ... native fp8 MME`), **COHERENT** (Paris/391/Marseille660, byte-correct
  — fp8 quant error within DPQ's budget). The from-scratch W4A8 int4→fp8 Gaudi kernel RUNS CORRECTLY.
- ❌ **SLOWER: forward 54.5→105ms, step 204→395ms, c32 agg 83→31.** The fp8 MME 2× is OVERWHELMED by the
  per-step weight fp8 quant (`emit_fp8_quant` = abs+reduce_max(amax)+convert_to_fp8 on the FULL W13[C,H,2I]
  & W2[C,I,H] every step). ROOT: **GLM's MoE is DEQUANT-bound (TPC/bandwidth), not MME-bound** — fp8 doubles
  the MME (not the bottleneck) while ADDING conversion (which IS). DPQ's 3× was on dense 70B that FIT
  resident fp8 (no per-step convert); GLM is int4-forced-resident (90GB/card fp8 OOMs), so it re-converts
  every step.
- **THE FIX (next iteration):** kill the per-step weight conversion.
  1. **Precompute the per-channel weight fp8 scale at LOAD** (static weights → static scale) and pass as an
     op input; per step do only dequant(int4→bf16)→convert(bf16→fp8, static inv_scale) — removes the
     expensive per-step amax reduction. (Moderate: +2 op inputs, emit uses passed scales not amax.)
  2. **Better — the FireQ/CUTLASS-55 per-group 16-entry fp8 LUT:** fold the int4 group-scale into 16
     precomputed fp8 values at load; per step the dequant is a LUT gather (no convert, no amax). BUT group-
     quant (scale per-128 along the contraction H) vs the fp8 MME's per-channel sB needs a BLOCK-SCALED fp8
     GEMM (DeepGEMM-style, per-128 scales + FP32 accum) — the genuinely-correct GLM path, bigger build.
  3. **Honest caveat:** even fix #1 only helps if dequant+convert < dequant+bf16MME. Since GLM is dequant-
     bound, fp8 may stay net-flat-or-slower on GLM. fp8's real home is the dense/resident-fp8 case (M3
     already wins there) — for GLM the bf16 monolithic (forward 2.6×) remains the throughput build.

## Validate (triple-check)
1. CARD micro-test relNorm vs the bf16 monolithic op (the fp8 quant error budget ~ DPQ +0.3ppl; relNorm < ~0.05).
2. Serve glm52-mono-int4fp8 (env from glm52-mono-inimg + the flag + VLLM_HPU_FORCE_CHANNEL_FP8 not needed —
   our op does its own fp8). Coherence (Paris/391). Step-timer: forward should DROP from 55ms toward ~30ms.
3. c32/c64 A/B vs the bf16 monolithic (204/208ms). Honest: net ~1.15× (tail-capped) — the FORWARD is the win.

## Open follow-up (the real remaining wall)
The fixed ~153ms tail (constant c32→c64) is the cap. It's NOT the lm_head GEMM (cheap) — likely the
all-expert monolithic's serial chunk-chain + the per-step host/collective. Profiling that fixed tail is
the next lever after the fp8 forward win. The all-expert FIXED cost also means: push concurrency to c128
(the all-expert amortizes) — monolithic may beat the 247 baseline more there.

## ✅ PRODUCTION CONFIG: auto-routing W4A8 (`models/glm52-autoroute-w4a8.env`) — 2026-06-26
ONE serve, auto-routes per-step by live batch size (apply_monolithic gate `_T=x.shape[0]`,
`_routed_ok=(ROUTED_K>0 and T*top_k<=ROUTED_K)`): bs=1→routed int4 op, bs>1→W4A8 monolithic-fp8.
Flags: HPU_MOE_FUSED_OP=1 + HPU_MOE_ROUTED_K=8 (routed SS) + HPU_MOE_FUSED_MONOLITHIC=1 +
HPU_MOE_FUSED_MONO_INT4FP8=1 (monolithic-fp8 conc). NO MTP (it doesn't compound on the all-expert
monolithic — verify forces bs*4 through it; MTP belongs on the routed SS path if SS-MTP is wanted).
MEASURED both ends, one serve: **SS (c1) step 69.1ms = 14.48 tok/s byte-exact (routed); conc (c32)
step 175.2ms / fwd/s 5.71 (W4A8 monolithic-fp8, 1.33× over the 233ms int4 baseline).** Both op
banners fire (routed T=1, int4fp8 T>1). The earlier ROUTED_K=0 bug forced all-expert at bs=1 (SS waste) —
this re-enables the built-in batch-routing. Lever stack for c40: this is the base; +routed-BSGT1 already in.

## NEXT BUILD (spec'd, executable): routed-int4fp8 op = spec + fp8 unified
Apply the EXACT direct-fp8 transform (proven in the monolithic) to the ROUTED emit so the MTP verify
(and low-mid-conc routed gather) runs int4→fp8→fp8-MME instead of int4→bf16.
- TARGET: `moe_fused_expert_emit.h::emit_one_expert` (per-expert dequant→bf16→batch_gemm→SiLU→batch_gemm→
  ×router[1,1]). Mirror `moe_fused_monolithic_int4fp8_emit.h`: dequant `dequantize_4_bit`→Float8_e4m3fn
  (group scale folded, sB=1 via build_ones), `emit_fp8_quant`(x,h per-token), `fp8_gemm` (the 2D per-expert
  variant — A[T,K]/B[K,N], sA[T,1]/sB[1,N]) → bf16. Keep the [1,1]/[T,1] router weight + the bs>1 offset-clone.
- WIRING: new op `fused_moe_routed_int4fp8` (copy the routed backend); flag `HPU_MOE_ROUTED_INT4FP8=1` in
  `fused_expert_routed.py` `_load`/the op selector; build `build_routed_int4fp8_lazy.sh` (copy routed lazy).
- HONEST EV: helps the MTP-verify at c8–c16 (union is a subset → fp8 cheaper) and the bs=4 SS verify; MARGINAL
  at SS (memory-bound, bs small) and SATURATES to all-expert by ~c32–40 (== the monolithic-int4fp8, already
  built). So it mainly closes the SS+MTP and low-conc+MTP gap, not the c40 number. Build deliberately, not rushed.
- THE UNIFIED CONFIG it enables: HPU_MOE_FUSED_OP=1 + ROUTED_BSGT1=1 + ROUTED_INT4FP8=1 (routed fp8, T=1..mid)
  + MONOLITHIC + MONO_INT4FP8 (all-expert fp8, high T) + MTP → auto-routed fp8+spec at both ends.

## routed-int4fp8 RESULT 2026-06-26: BUILT + WIRED + COHERENT + ENGAGED, but ~9% SLOWER than bf16 (fp8 ≠ small-M win) — keep OFF
- **COMPILED clean first try** → `build/libmoe_fused_routed_int4fp8_lazy.so` (570KB) via `build_routed_int4fp8_lazy.sh`.
  New files: `moe_fused_expert_int4fp8_emit.h` (the W4A8 per-expert chain `emit_one_expert_i4f8`),
  `_backend_shared.h` (`MoeFusedMoEInt4Fp8`), `_backend_lazy.cpp` (op `fused_moe_routed_int4fp8`). The emit
  REUSES the proven `emit_fp8_quant` + `emit_fp8_batch_gemm_i4f8` from the monolithic header (byte-identical,
  no drift; the fp8_gemm complex-guid is dimension-agnostic → the 2D per-expert operands [M,H]/[H,2I], sA[M,1],
  sB[1,N]=1-folded work as-is). dequant int4→fp8 DIRECT (group scale folded, sB=1 via build_ones [1,N]),
  per-token fp8 quant of x+h, SiLU + [1,1]/[T,1] router fold kept BYTE-FOR-BYTE from the bf16 routed emit.
- **WIRED:** `fused_expert_routed.py` `_load_single_recipe_op` now selects `fused_moe_routed_int4fp8` +
  `libmoe_fused_routed_int4fp8_lazy.so` under `HPU_MOE_ROUTED_INT4FP8=1` (mirrors the monolithic `_MONO_OP`
  swap; identical x+7-TensorList signature → the gather/route/feed is UNCHANGED). Fails LOUD (engage_fallback
  intended=True, strict_env=HPU_MOE_ROUTED_INT4FP8) if the .so is missing. Env `models/glm52-routed-int4fp8.env`
  = glm52-mtp-conc + the flag. DEFAULT OFF → bf16 routed byte-identical.
- **SERVES + ENGAGED (on-card, 8×Gaudi-2, glm52-routed-int4fp8):** coherent byte-match the int4 baseline —
  `'The capital of France is' → ' Paris. Distance from Paris to Lyon is 391 km, while direct flight time is
  1 h 5 min'`. Op-load banner fired on ALL ranks: `loaded single-recipe fused_moe_routed_int4fp8 op ... W4A8
  int4->fp8 in-SRAM dequant + native fp8 MME (2x; DPQ-validated)`; SEQUENTIAL op engaged at T=1 (SS decode)
  AND T=128 (MTP-verify warmup batch) — so the fp8 op serves both the single-stream and the MTP-verify routed
  gathers, coherent at T>1 (the [T,1] router fold + the bs>1 offset-clone work under fp8).
- **PERF (device step-timer, the W4A8_BUILD metric; A/B vs glm52-mtp-conc = bf16 routed, SAME env −flag;
  MTP depth-3, accept ~2.0; both confirmed engaging their respective routed op on all 8 ranks):**
  | regime | int4fp8 routed | bf16 routed (baseline) | Δ |
  |---|---|---|---|
  | SS (c1, T=1, K=8) | step **148.8ms** / fwd/s 6.71 | step **136.8ms** / fwd/s 7.31 | **+8.8% SLOWER** |
  | c8 (verify batch) | step **271.8ms** / fwd/s 3.68 | step **249.7ms** / fwd/s 4.00 | **+8.5% SLOWER** |
  (Client conc_mtp_driver AGG is compile-stall + client-saturation noise under VLLM_SKIP_WARMUP/maxtok=1900
  → the step-timer is the clean device metric. The task's "69ms/14.5" is the NO-MTP autoroute routed SS, NOT
  comparable to these MTP-on steps — hence the same-env bf16 baseline run here.)
- **VERDICT (honest, triple-checked): the routed int4fp8 op is CORRECT + COHERENT but ~9% SLOWER than bf16
  routed at BOTH SS and c8 — fp8 does NOT win the routed (small-M) path.** The ~9% slowdown is CONSISTENT
  across SS and c8 (8.8% vs 8.5%, ratios align → systematic, not noise). ROOT: at the routed path's small per-
  expert M (T=1 SS, T=depth+1 per-seq verify, K≈8) the fp8 MME 2x is NOT the bottleneck (the gemm is tiny;
  the path is dequant/host-bound), while the fp8 chain ADDS the per-token activation fp8 quant (emit_fp8_quant:
  abs+reduce_max+convert_to_fp8 on x[M,H] AND h[M,I]) every step → net overhead. This is the SAME small-M
  lesson the monolithic learned inverted: the monolithic int4fp8 WON (~1.33x) because at THROUGHPUT/all-expert
  M is large → the all-expert MME IS the bottleneck → fp8's 2x repays the activation-quant cost; the routed
  path's M is small → it can't. The build CONFIRMS the spec's "MARGINAL at SS" EV resolves NEGATIVE (slower),
  and shows the c8 "helps the MTP-verify" hypothesis does NOT hold (still small-M / host-bound there).
- **SHIPPABLE?: NO as a speed win — keep HPU_MOE_ROUTED_INT4FP8 DEFAULT OFF.** The op is the from-scratch W4A8
  routed Gaudi kernel proven to RUN CORRECTLY (the capability is validated: int4→fp8 direct dequant + 2D fp8
  MME + per-token quant + [1,1]/[T,1] router fold + bs>1 offset-clone all work coherently under lazy capture
  at T=1 AND T=128). It is retained as the building block for the unified config, but the routed SS+MTP path
  should stay bf16 (faster). The real fp8 win remains the all-expert MONO_INT4FP8 at high T (already shipped).
  Possible future lever to flip it positive: drop the per-token h-activation re-quant (reuse a coarser scale)
  or fold the activation quant into the SiLU — but the EV is small (routed is host-bound, not MME-bound).
