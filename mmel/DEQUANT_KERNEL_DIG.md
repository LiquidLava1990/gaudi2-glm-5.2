# DEQUANT_KERNEL_DIG — cutting the int4→bf16 dequant TPC compute pole

**Status:** CARD-FREE. Built from the kernel source, the ISA-object intrinsic list, the
device trace dig, and the on-card MBU/locality/fp8 datapoints already banked. **No card
touched** (the fp8-direct A/B agent holds it; other agents' files untouched; this is a new
file). Date 2026-06-21.

**Mandate:** the prompt frames the dequant as the entire 68.8 ms pole running at
**0.32 TB/s = 13 % of HBM = compute-inefficient, 87 % of the engine idle → headroom in the
kernel.** Dig the kernel and find every way to drop it. Be rigorous; 5 prior analyses were
refuted on-card.

---

## TL;DR (read this first)

1. **The kernel IS under-vectorized and compute-bound — confirmed from the source + ISA.**
   The live dequant (`convert_from_uint4` / its complex-guid `dequantize_4_bit_bf16`, mirrored
   by `moe_ext_unpack_dequant_w4.c`) does **~4 vector-math ops + 3 tensor-loads + 1 store per
   output element**, and — the smoking gun — it **loads each 4-bit code as a full 32-bit lane**
   (`v_i32_ld_tnsr` → 4 bytes read per nibble that is only 0.5 B of real data = **8× read
   amplification inside the kernel**), then runs the whole `(code−zero)*scale` in **f32**, then
   casts to bf16. That is exactly the compute signature the prompt suspected.

2. **BUT the headline "0.32 TB/s / 13 %" and "compute-bound" are TWO DIFFERENT framings of the
   same fact, and the prior on-card numbers look contradictory ONLY because they measured
   different operating points.** Reconciled in §1. The honest, defensible statement is:
   *the dequant is NOT HBM-read-bound; the TPC is the binding engine; the kernel spends most of
   its time on unpack/convert arithmetic, not on moving int4 bytes.* The "13 % of HBM" is a
   **consequence** of compute-bound (few bytes moved per unit time), not an independent finding.

3. **The single largest recoverable ms is NOT a faster kernel — it is dequanting fewer
   experts.** The live `glm52-b1` serve dequants **all 32 local experts every layer** (trace:
   2736 dequant kernels/layer, routing-independent) even though only **8 are routed**, because
   `HPU_MOE_ROUTED_KBUCKET` is **not set** (`HPU_MOE_ROUTED_K=8` only chooses which 8 to
   *combine*, not which to *dequant*). Turning on routed-only dequant is a **~3.5× cut on the
   dequant pole**, the op is **already built + validated (relNorm 4.2e-3)**, and it is one env
   flag. This dwarfs any per-nibble kernel micro-opt. **Rank #1.**

4. **A genuinely faster unpack kernel is real and worth ~30–45 % of the dequant TPC time**
   (fix the 8× load amplification + fuse scale into the convert + go to a SIMD/byte unpack).
   It **stacks under** routed-only and is the right "kernel dig" deliverable. **Rank #2–3.**

5. **⚠️ HONESTY GATE — the make-or-break is whether cutting the dequant cuts the STEP.**
   This is exactly where prior analyses split:
   - `DEVICE_WALL_DIG.md` + `SINGLESTREAM_FORWARD_LEVERS.md` (both 2026-06-21): the dequant is
     **20.8 ms EXPOSED on the critical path** (of 35.2 ms total) → cutting it cuts the step.
   - `glm52-single-stream-rootcause.md` (2026-06-20): a **batched dequant measured 9.58× faster
     in isolation (2.97 vs 28.4 ms) but the served step stayed 68.8 ms** → "the wall is recipe/
     sync structure, not the MoE." **This is the refutation that must be beaten.**
   The reconciliation (§7) is that the batched test still dequanted **all 32** and the served
   trace was all-32 — it changed *launch count*, not *work*. The unfalsified lever is
   **dequant FEWER experts** (routed-8), which the 2026-06-20 test did **not** do. **But this is
   a prediction, not a measurement.** The decisive on-card test (§8, test A) is cheap and
   **has never been run**.

6. **The cleanest kernel-level discriminator for the prompt's exact thesis already exists as
   code and was NEVER executed on-card:** `hpu-moe-ext/tests/read_vs_unpack_microbench.py`. It
   isolates pure-read vs read+unpack vs fused. **Run it first** (§8, test 0) — it directly
   measures "is the unpack the cost" in ~2 minutes, single-card, no vLLM.

---

## 1. Reconciling the bandwidth numbers (the crux — why prior digs look contradictory)

Three "bandwidth" figures are in the record and look like they disagree. They do not; they
measure different things. **The arithmetic:**

GLM-5.2 int4, per-card EP=8 → 32 local experts; per-expert int4 = 18.9 MB, per-expert bf16 =
75.5 MB (**bf16 is 4× the int4 byte count**). All-32 int4/layer = **604 MB**; routed-8 =
151 MB. 75 MoE layers/step.

| source | what it measured | number | what it actually means |
|---|---|---|---|
| `MBU_DESIGN.md §8` (on-card, forced-HBM) | `convert_from_uint4` **in isolation, bf16 WRITTEN to HBM** | MBU **0.70–0.73** ("near-band") | the **bf16 write dominates** (2.4 GB write ≫ 0.6 GB int4 read), so the op looks band-saturated — but that traffic is the write, not the unpack |
| `DEVICE_WALL_DIG.md §5` (trace, live) | the **FUSED** dequant in decode, **SRAM-resident, NO bf16 write** | 604 MB / 678 µs = **0.89 TB/s = 36 %** | only the int4 read is HBM traffic now; 36 % ⇒ **not read-bound**, TPC-throughput-bound |
| **prompt** | the dequant as the whole-step pole | **0.32 TB/s = 13 %** | a stricter/whole-step framing of the same "few bytes moved per unit time" = compute-bound |

**The key insight the prior digs talked past each other on:** once the dequant is **fused
(SRAM-resident, which the live serve IS — `HPU_MOE_FUSED_OP=1`)**, the bf16 write to HBM is
gone, so the *only* HBM traffic is the tiny int4 read. A compute-bound kernel that reads few
bytes **necessarily** shows a low "effective bandwidth" — that is the signature of
compute-bound, exactly the prompt's thesis. The MBU-0.70 "near-band" result is **not a
contradiction**: it measured the *un*fused write-dominated op, a different operating point that
is irrelevant to the fused decode path. **So: the prompt is right that the kernel is
compute-bound; "13 % BW" is the symptom, not a second independent claim.**

> The exact ratio (13 % vs 36 %) depends on whether you count only the int4 read and on the
> all-32-vs-step framing — I do **not** assert a single BW %. The load-bearing, defensible
> claim is the **direction**: TPC-compute-bound, read is a minor term. That is consistent with
> all three sources and with the ISA (§2).

---

## 2. Why the kernel is at low BW = COMPUTE-inefficient (from the source + ISA)

The live decode uses the stock complex-guid **`dequantize_4_bit_bf16`** (preceded by
`reinterpret_cast`), bundled into the MME by the GC. Our `moe_ext_unpack_dequant_w4.c` is a
**bit-exact mirror** of `torch.ops.hpu.convert_from_uint4` and the **best available proxy for
the per-element work** (we cannot disassemble the closed `libtpc_kernels.so` complex guid, but
its semantics are identical and Habana's elementwise kernels share this structure).

**The per-element op chain (verified from the ISA-object intrinsic list of the built `.o`):**

```
llvm.tpc.ld.tnsr.v64i32         # load 64 codes as int32 lanes   <-- 8× READ AMPLIFICATION
llvm.tpc.convert.v64f32.v64i32  # int32 -> f32   (vector convert)
llvm.tpc.ld.tnsr.v64f32         # load scale (f32, 64 lanes)
llvm.tpc.ld.tnsr.v64f32         # load zero  (f32, 64 lanes)
llvm.tpc.sub.v64f32             # code - zero  (f32)
llvm.tpc.mul.v64f32             # * scale      (f32)
llvm.tpc.convert.v128bf16.v64f32# f32 -> bf16
llvm.tpc.st.tnsr.v128bf16       # store bf16
```

(Source: `moe_ext_unpack_dequant_w4.c:88-101`; intrinsics recovered from
`tpc_kernel/build/moe_ext_unpack_dequant_w4.isa.o`.)

**Three concrete inefficiencies, ranked by likely cost:**

### (a) 8× read amplification on the codes — the biggest kernel-level waste
The kernel loads each 4-bit code as a **full int32 lane** (`v64i32`). The U4 tensor descriptor
presents the unpacked nibble, but the load consumes **4 bytes of lane width per 0.5 B of real
data**. So the *internal* (SRAM/VRF) traffic for the codes is **8× the int4 footprint**. The
nibble unpack itself (shift+mask of 8 nibbles per int32) is effectively done by the descriptor/
load path at i32 granularity rather than by a packed-byte SIMD unpack. This is the single
clearest "under-vectorized" symptom and the prompt's "per-nibble work" suspicion is correct.

### (b) Everything is f32 → the math is 2× the data it needs
`(code − zero) * scale` runs in **f32** (sub + mul on `v64f32`), then a separate `f32→bf16`
convert. f32 lanes are half the throughput of bf16 lanes on the TPC vector unit, and the
convert is a third pass. The zero (GPTQ-sym constant 8) is even materialized as a **full f32
tensor load per element** (`v_f32_ld_tnsr` of `zero_point`) — a load and a subtract that are
**a compile-time constant** for the symmetric case.

### (c) The G128 scale is loaded per-output-element, not per-group
Scale is constant across 128 contiguous IN rows in a group, but the kernel issues a scale load
on every (in, out) step. The descriptor broadcasts within a group, but the **load instruction
still issues**; the scale is not hoisted/held in a register across the 128-row group.

**Net:** per int4 input *byte* (= 2 output elements) the kernel does ~8 vector-math ops + ~6
tensor-loads + 2 stores, with the codes carried at 8× width and the math at 2× width. **That is
why the TPC is the binding engine at ~74 % occupancy while the MME sits ~28 % idle** (trace,
DEVICE_WALL_DIG §3) — the MME is *starved by this kernel*, not by HBM.

---

## 3. Every way to cut the dequant compute — RANKED by ms recoverable

Numbers are grounded in the EXPOSED-time table (`SINGLESTREAM_FORWARD_LEVERS.md §0`,
2026-06-21): **dequant total 35.2 ms/step, EXPOSED on critical path 20.8 ms**; gather 11.6 ms
total / **11.4 ms exposed**; MME 19 ms total / 4.6 ms exposed (76 % hidden under the TPC).
All single-stream, bs=1, before any accept multiplier.

### Lever 1 — dequant only the routed 8 experts (NOT a kernel change; a flag + the built op) — **HIGHEST ms, HIGH confidence the op is correct; MEDIUM that the step moves**
- **What:** the live serve dequants **all 32** local experts/layer (trace: 2736 dequant
  kernels/layer, routing-independent). `HPU_MOE_ROUTED_K=8` only selects which 8 to *combine*;
  the all-32 dequant happens because **`HPU_MOE_ROUTED_KBUCKET` is unset** in `glm52-b1.env`.
  Setting it routes the fused op to dequant **9/32** (8 routed + 1 shared).
- **ms:** dequant 35.2 → ~10 ms (×3.5). Because dequant+gather are **coupled** under the same
  flag, the gather also collapses (11.6 → ~3 ms). Joint counterfactual floor (both removed):
  **union 58.1 → 25.8 ms → step ~37 ms ≈ 26 tok/s** at accept 1 (table, §0 of forward-levers).
- **Cost:** none — `fused_expert_routed` / the KBUCKET path is **built + validated** (relNorm
  4.2e-3 real weights). This is the one lever that *changes the work*, not the launch count.
- **Why it's not already in:** the routed-K fused op was historically "broken at bs>1"; **bs=1
  single-stream is exactly where it works** (route-2 K-bucket).

### Lever 2 — faster unpack kernel: kill the 8× load amplification + go bf16-native — **MEDIUM-HIGH ms, the actual "kernel dig" deliverable**
- **What (three fused fixes in one rewritten kernel):**
  1. **Packed-byte SIMD unpack:** load the int32 word once and unpack 8 nibbles with a vector
     shift+mask (or a 16-entry LUT) into bf16 lanes — instead of 8 separate i32 lanes. Removes
     the 8× internal read amplification.
  2. **Do the math in bf16, fold the constant zero:** for GPTQ-sym, `zero` is the compile-time
     constant 8 → replace `code − zero_tensor` with `code − 8` (immediate; drop the zero load
     entirely). Run `(code−8)*scale` in bf16, eliminating the separate f32 pass + the final
     convert.
  3. **Hoist the G128 scale:** load scale once per 128-row group into a held register, broadcast
     across the group, rather than re-issuing the load per element.
- **ms:** these attack the *binding-engine* time directly. Honest estimate: **~30–45 % off the
  dequant TPC pole** (the load-amplification + the f32→bf16 third pass + the redundant zero
  load are the bulk of the non-essential work). On the **routed** floor (dequant ~10 ms) that's
  ~3–4.5 ms; on the all-32 floor ~6–9 ms. **Not a 2×** — some work (the actual multiply, the
  store) is irreducible.
- **Cost:** a real TPC-C kernel rewrite. We **own the toolchain** (`tpc-clang 2.7.33
  -mcpu=gaudi2`, builds rc=0, proven) and the OpBackend wire-in path
  (`moe_fused_expert_*_backend.cpp`). The risk is whether the GC still **bundles the rewritten
  kernel into the MME** (SRAM-residency) — the current win depends on that bundling, and a
  hand-written guid may not stitch. **Must re-check the PostGraph dump for 0 MB workspace.**
- **⚠️ Honesty:** the stock complex-guid `dequantize_4_bit_bf16` is Habana-optimized; a
  hand-rolled kernel must *beat* it, and prior history (`fused-moe-kernel-validated.md`) shows
  the stock intrinsics are hard to beat. This is the lever the prompt is asking for, it is
  *physically motivated* by the ISA, but it is **unproven and the highest-effort.**

### Lever 3 — int4 → fp8 dequant (1-byte store, fp8 MME) — **MEDIUM ms, stacks under 1+2; A/B LIVE NOW**
- **Kernel-level why (the prompt's item 3):** the dequant's SRAM-resident output edge to the
  MME carries **1 byte/elem (fp8) instead of 2 (bf16)** → halves the dequant *output* traffic
  and the intermediate VRF pressure, and the convert target is narrower. Then the **Gaudi-2 MME
  runs fp8 at ~2× bf16** — but the MME is **76 % hidden** today, so the fp8-MME half only pays
  *after* Lever 1 exposes the MME. Net: shrinks the dequant store + (post-routed) the MME.
- **ms:** on the collapsed routed floor, ~22–24 ms union (forward-levers §8). Alone at bs=1 it
  is **~1.0×** (rootcause 2026-06-19: fp8 does not cut HBM since weights stay int4-resident, and
  it *adds* ~28 TPC nodes/expert for the cast/amax). **fp8's value is post-collapse + at
  concurrency, not standalone single-stream.**
- **⚠️⚠️ The fn-vs-fnuz 2× trap (load-bearing correctness constraint):** `convert_from_uint4`
  / a kernel that **writes fp8 bits directly with no matching forward scale is a 2× bug** on
  Gaudi-2 (HW element is e4m3**fnuz** bias 8; the dtype handed in is e4m3**fn** bias 7 → factor
  2 with nothing to cancel). The **correct** kernel-level fp8 dequant folds the precomputed
  forward scale into the dequant: `scale_in = scale_int4 · (1/s_fp8)` so the stored value is
  `W_real/s_fp8` = bit-identical to `convert_to_fp8(W_real, 1/s_fp8)`, then `fp8_gemm(scaleB =
  s_fp8)` recovers. This is **exactly the `HPU_MOE_FP8_DIRECT` path** the live A/B is testing
  right now. Double-quant accuracy floor: **relNorm ~6.4e-2** (gate 8e-2) vs int4's 1e-2.
- **Status:** the fp8-direct A/B is **in flight on-card** but the last run (`ab_FP8B.txt`,
  03:37) **failed to load the .so**: `libmoe_fused_expert_fp8.so: undefined symbol
  EagerOpBase::validate_inputs`. That is a **link bug** (the fp8 TU needs the same
  `--allow-shlib-undefined` + link-only-`libhabana_pytorch_backend` recipe the bf16 op uses;
  see `fused-moe-kernel-validated.md`), not a numerics result. The A/B is currently a **false
  null** until the symbol resolves. (Flagging so the running agent's failure is understood.)

### Lever 4 — fuse the expert gather into the dequant pass (the prompt's item 4) — **MEDIUM ms, the surprise co-equal pole**
- **What:** the MoE expert gather (`gather_fwd_i32`, `index_select` over the stacked `[E,…]`
  packed weights) is **11.4 ms EXPOSED — almost fully on the critical path**, not hidden under
  the dequant (both fight for the same 24 TPC queues). Two hot sites at **90.3 µs + 43.1 µs/
  event**. **Gather-while-unpacking**: have the dequant kernel take the `active` row indices and
  read the packed int4 rows it needs *through the gather*, emitting dequanted bf16/fp8 directly
  — removing a separate TPC pass and its `index_select` round-trip.
- **ms:** Lever 1 (routed KBUCKET) already collapses most of the gather (it gathers 8 not 32).
  The *residual* post-collapse gather is where an in-kernel gather-fuse buys **up to ~½** of
  what's left (forward-levers Lever 6, "weight relayout so the gathered axis is FCD-contiguous
  / pre-gather K rows into a tight buffer"). LOW risk (layout-only) but **on-card untested.**
- **Note:** this is largely *subsumed* by Lever 1 for the bulk; it matters as the **second
  collapse target** once routed-only is on. Don't build it before measuring Lever 1's residual.

### Lever 5 — cache/reuse the dequanted active-8 across steps (the prompt's item 5) — **LOW, mostly DEAD**
- **What:** reuse last step's dequanted experts if the same ones route again.
- **Verdict:** **deprioritize** (`EXPERT_LOCALITY.md`, analyzed): measured step-to-step expert
  overlap is **~0.035 (≈ K/E random floor)** — GLM routing is near-zero-locality, so a hot-
  expert cache nearly always misses. The *right* "reuse" is **amortize across K tokens in ONE
  forward** (read/dequant the 8 experts once, verify K MTP candidates) — that is **Lever 6**,
  and it is the already-chosen accept path, not a dequant-kernel change.

### Lever 6 (orthogonal multiplier, not a dequant cut) — amortize the dequant over accepted tokens — **HIGH, already the chosen path**
- The device pays the same dequant whether it decodes 1 or K tokens (the MME has 72 % idle
  headroom). **K MTP candidates verified in ONE forward ride the same dequant floor** → accept
  ≈2.26 ⇒ ~2.26× on top of Levers 1–4. This is `glm52-40plus-autonomous-run` (int4-verify
  banked 15.3 tok/s; multi-cand built). **Stacks multiplicatively** with everything above.

---

## 4. Stacked projection (forward-collapse × accept), honest ranges

From `SINGLESTREAM_FORWARD_LEVERS.md §8`, grounded in the EXPOSED-time measurements:

| stage | union floor | step (~+10.7 ms boundary) | tok/s @ accept 1 |
|---|---:|---:|---:|
| baseline (all-32, today) | 58.1 ms | 68.8 ms | 14.5 |
| **+ Lever 1 (routed dequant+gather)** | 25.8 ms | ~37 ms | ~26 |
| + Lever 2 (faster unpack, ~−35 % dequant) | ~22 ms | ~33 ms | ~30 |
| + Lever 3 (fp8 MME, post-collapse) | ~22–24 ms | ~33 ms | ~30 |
| **× Lever 6 (accept 2.26)** | — | — | **~55–68** |
| × tree/optimized accept ~3.0 | — | — | ~73–86 |

**The dequant-kernel work (Levers 1–4) gets the FLOOR from ~69 ms to ~33 ms (~2×); the accept
multiplier turns that into the 40+ headline.** Lever 1 alone is ~⅔ of the floor cut and is one
flag.

---

## 5. The kernel changes needed (concrete, for Lever 2 — the actual rewrite)

Target: a new GUID `moe_ext_unpack_dequant_w4_v2_bf16` (and an `_fp8` sibling for Lever 3),
wired via the existing OpBackend path (`moe_fused_expert_backend.cpp` pattern). Diff vs
`moe_ext_unpack_dequant_w4.c`:

1. **Unpack at byte granularity, not i32:** load the packed int32 word, then within the kernel
   `v_and`/`v_shift` to extract 8 nibbles into 8 bf16 lanes (or use a 16-entry LUT for nibble→
   bf16 if a TPC `lookup`/`gather` over a tiny constant table is cheaper). Removes the `v64i32`
   load-amplification. *Validate the descriptor still presents the U4 tensor correctly.*
2. **Fold the symmetric zero:** drop the `zero_point` tensor input and the `v_f32_ld_tnsr(zr)`
   + `v_f32_sub`; use the immediate `−8` baked into the unpack (subtract on the integer code
   before convert, or bias the LUT). (Keep an AWQ per-group-zero code path that still loads zp.)
3. **bf16-native math:** convert nibble→bf16 once, multiply by the bf16 scale directly; drop the
   intermediate `v64f32` sub/mul/convert chain. (Watch accuracy — the int4 path's 1e-2 bar; if
   bf16-accumulate of `(code−8)*scale` drifts, keep the mul in f32 but still drop the zero load
   and the amplified code load — that alone is most of the win.)
4. **Hoist the G128 scale:** restructure the loop so the scale load is `O(groups)` not
   `O(in×out)` — load once per 128-row group, hold in a register, reuse across the group's rows.
5. **Keep the output edge NON-PERSISTENT** so the GC bundles into the MME (SRAM-resident). For
   the fp8 sibling, the output is fp8 (1 byte) and the forward scale is **folded into `scale_in`**
   (the fn-vs-fnuz-safe convention, §3) — never a bare fp8 write.

**Build:** `tpc-clang -mcpu=gaudi2 -O2` (proven rc=0, no gaudi2.bc); register via the OpBackend
TU; A/B behind a flag (`HPU_MOE_DEQUANT_V2=1`) with `HPU_MOE_FUSED_VERIFY=1` (relNorm vs the
stock `convert_from_uint4` oracle, LOUD on mismatch).

### 5.1 BUILD STATUS — Lever 2 kernel BUILT + CARD-FREE BYTE-EXACT (2026-06-22)

The Lever-2 rewrite is implemented as **two variants in one TU** (the `_v2` GUID above is
realized as these two), `hpu-moe-ext/tpc_kernel/moe_ext_unpack_dequant_w4_fast.c`:

- **LEAN** (`moe_ext_unpack_dequant_w4_lean_bf16`): keeps the proven U4-descriptor load (AP
  byte-identical to the live kernel = **zero lane-mapping risk**), applies changes **(b) folded
  zero** + **(c) hoisted G128 scale** + **(d) single f32 mul, one convert**. Drops the
  zero_point input (3→2 tensors). This is the **low-risk, shippable** variant.
- **FAST** (`moe_ext_unpack_dequant_w4_fast_bf16`): also does **(a)** — loads the PLAIN int32
  word ONCE and unpacks all 8 nibbles in-kernel (`v_i32_shr`/`v_i32_and`), killing the **8×
  read amplification**, with a **stride-8 deinterleave** store. The deinterleave access pattern
  is the one **on-card risk** (modeled exactly card-free; may need an AP tweak on the box).

**CARD-FREE byte-exact validation — RE-CONFIRMED 2026-06-22** (triple-checked: 3 identical
deterministic runs, all exit 0) by `hpu-moe-ext/tests/dequant_fast_cpu_validate.py` (numpy-only,
no torch/card; models the exact TPC op chain + SW_RHNE bf16 round): on real GLM int4 shapes
**w13 [in=6144,out=4096]**, **w2 [in=2048,out=6144]**, and a small odd shape —

| shape | FAST vs live-kernel bf16 bits | LEAN vs live-kernel bf16 bits | relNorm vs fp64 oracle |
|---|---|---|---|
| w13 (25.2M elems) | **0 differ — BYTE-EXACT** | **0 differ — BYTE-EXACT** | OLD=FAST=LEAN=1.47e-3 |
| w2 (12.6M elems)  | **0 differ — BYTE-EXACT** | **0 differ — BYTE-EXACT** | OLD=FAST=LEAN=1.47e-3 |
| small             | **0 differ — BYTE-EXACT** | **0 differ — BYTE-EXACT** | 1.48e-3 |

Adversarial gate: corrupting one nibble (row0/word0/nib3 → OUT col3) changes the output at
**exactly col 3 and nowhere else** → the validator **catches** corruption (not a vacuous pass).
relNorm is the bf16 round-off floor (≈1.5e-3), *equal* to the live kernel's → **no precision
regression**. Both `_fast.c` variants compile **rc=0** (`build_fast.sh`).

**Files (all card-free-built, NO live file touched):**
`tpc_kernel/moe_ext_unpack_dequant_w4_fast.c`, `tpc_kernel/moe_ext_perflib_fast.cpp`
(GetKernelGuids/InstantiateTpcKernel, both GUIDs), `tpc_kernel/moe_ext_custom_op_fast.cpp`
(PT2 glue binding the GUIDs → `torch.ops.hpu_moe_ext.unpack_dequant_w4_{lean,fast}` so the
on-card A/B has a REAL op — never a `convert_from_uint4` self-A/B), `tpc_kernel/build_fast.sh`
(builds all three .so card-free), `tpc_kernel/oncard_dequant_ab.sh` (the orchestrator harness).

---

## 6. Does the live serve use the BUILT fused kernel? (the prompt's item 6) — YES

`glm52-b1.env` runs `HPU_MOE_FUSED_OP=1 HPU_MOE_ROUTED_K=8 PT_HPU_LAZY_MODE=1` → the **fused
single-recipe op is live** (dequant bundled into MME, **SRAM-resident**, *not* the per-expert
`convert_from_uint4` loop — that loop in `moe_wna16_hpu.py` is the STOCK fallback, confirmed
not-live by `glm52-single-stream-rootcause` 2026-06-20). So:
- The dequant **is** the efficient fused path already (no bf16 HBM round-trip). The remaining
  inefficiency is **inside the TPC dequant kernel** (§2) + the fact that it runs **all 32
  experts** (§3 Lever 1), **not** an HBM round-trip.
- The fused path's dequant is the **same** `dequantize_4_bit_bf16` complex-guid analyzed here;
  fusion already removed the write, leaving the compute as the pole. **This is why "fuse harder"
  is exhausted and "cut the kernel compute / dequant fewer" is the live frontier.**

---

## 7. ⚠️ The refutation that must be beaten (be honest about this)

**The 2026-06-20 datapoint (`glm52-single-stream-rootcause.md`):** a **batched** dequant ran
**9.58× faster in isolation (2.97 vs 28.4 ms)** yet the **served step stayed 68.8 ms** →
"~11 levers flat; the wall is the recipe/sync structure + 78-layer device-serial chain,
IMMOVABLE from our level (closed libSynapse)." This is the strongest prior refutation of "cut
the dequant → cut the step."

**Why it does NOT kill Levers 1–2 (the reconciliation):**
- That batched test **still dequanted all 32 experts** — it changed the *number of kernel
  launches* (collapsed many small launches into one big one), **not the amount of dequant
  work**. The served all-32 trace confirms the work was unchanged.
- The **newer** `DEVICE_WALL_DIG.md` (2026-06-21) re-examined this on the device clock and found
  the device is **genuinely busy ~57 ms/step** with the dequant the **20.8 ms exposed pole** —
  i.e. it is *real compute*, and the "it's all sync structure" read was itself partly a
  profiler-union artifact. The two newest analyses (wall-dig vs the batched-refute memory) are
  in **direct tension**, and the wall-dig is the more careful (per-layer cadence × 75 lands on
  the measured step).
- **The untested lever is dequant FEWER experts (routed-8), which the 2026-06-20 test never
  did.** If the dequant is real exposed compute (wall-dig), cutting the *work* 3.5× must move
  the step; if it's sync structure (batched-refute), it won't.

**This is unresolved and is the single thing the report cannot assert.** It is decided by ONE
cheap on-card A/B (§8 test A). **Treat Lever 1's step-level magnitude as a prediction with
MEDIUM confidence until that A/B runs.** Everything else here (the kernel inefficiency in §2,
the op-correctness in §3, the BW reconciliation in §1) is solid.

---

## 8. On-card tests for each lever (the chaining/serve agent runs these; I touch nothing)

Ordered cheapest-first; each is a clean discriminator.

### Test 0 — the kernel-thesis discriminator (RUN THIS FIRST; ~2 min, never been run)
`hpu-moe-ext/tests/read_vs_unpack_microbench.py` (single-card, no vLLM, no docker, no model).
It already exists and **was never executed on-card** (verified: no captured output anywhere).
```
PT_HPU_LAZY_MODE=1 python tests/read_vs_unpack_microbench.py --experts 8 --layers 75
PT_HPU_LAZY_MODE=1 python tests/read_vs_unpack_microbench.py --experts 32 --layers 75
```
- **Reads:** `(R)` pure int4 read, `(Dx)` read+unpack (no writeback), `(D)` read+unpack+bf16
  write, `(G)` fused dequant+MME.
- **Decisive:** `(Dx) − (R)` = **the pure unpack-compute add**. If it is a large fraction of
  `(Dx)` → **the prompt is right, the unpack is the cost** (Lever 2 is justified). If
  `(D) ≈ (R)` → read-bound (Lever 2 is futile, only amortization helps). **This directly
  measures the §2 thesis.**

### Test A — the make-or-break (resolves §7; cheap, just a flag)
Serve `glm52-b1` and **A/B `HPU_MOE_ROUTED_KBUCKET=1:8` ON vs OFF**, `HPU_STEP_TIMER=1`,
greedy coherence gate (43 / primes / France).
- **Predicted:** OFF (all-32) ~68.8 ms (14.5 tok/s); ON (routed-9) **~37 ms (~26 tok/s)**.
- **If ON collapses the step → Lever 1 is the real win and §7's refutation is beaten.** If it
  does NOT move → the wall is sync structure and the dequant kernel is not the single-stream
  lever (fall back to fp8-at-concurrency + accept). **This one test decides the whole question.**

### Test B — fp8-direct (fix the link bug first, then it's the running A/B)
Resolve `libmoe_fused_expert_fp8.so: undefined symbol EagerOpBase::validate_inputs` (apply the
bf16 op's link recipe: `--allow-shlib-undefined`, link only `libhabana_pytorch_backend`). Then
the in-flight `ab_fp8B.sh` A/B (`HPU_MOE_FP8_DIRECT=1`) is valid. Gate relNorm ≤ 8e-2 (the
double-quant floor) and confirm the fn-vs-fnuz round-trip (no 2× inflation). Stacks on Test A.

### Test C — the rewritten unpack kernel (Lever 2; BUILT — run after Test 0 confirms unpack-bound)
The rewrite is **built + card-free byte-exact** (§5.1: LEAN + FAST, both 0-bit-differ vs the
live kernel on w13/w2). The standalone GUID A/B is now ONE command (builds card-free, then
on-cards):
```
bash tpc_kernel/oncard_dequant_ab.sh                 # build (card-free) + on-card A/B
bash tpc_kernel/oncard_dequant_ab.sh --experts 32 --layers 75   # MTP-verify footprint
```
It LOUDLY refuses to run if the new op isn't callable (NO `convert_from_uint4` self-A/B).
**Gates (hard):** (1) **LEAN bf16 == `convert_from_uint4` BYTE-EXACT** on-device (primary,
proven AP); (2) adversarial mismatch-detect; FAST attempted — if GC rejects its stride-8 AP it
is **SKIPPED** (LEAN ships), if its bits are wrong it is **FAIL** (the AP in
`moe_ext_perflib_fast.cpp` needs a tweak). Then it times convert_from_uint4 vs LEAN (vs FAST if
live) → ms/iter + speedup. **Still-required serve gate (the orchestrator does this next):** wire
LEAN/FAST into the fused recipe behind a flag and confirm the **PostGraph dump shows 0 MB
workspace** (the new guid must still bundle into the MME — if it spills, the win is lost), then
`HPU_STEP_TIMER` A/B on the routed floor. The standalone speedup is necessary but **not**
sufficient (cf. §7: an isolated win need not move the step).

### Test D — gather-fuse (Lever 4; only after Test A, on the residual)
Measure the **residual** gather with KBUCKET on (forward-levers Lever 6 relayout), A/B the
FCD-contiguous packed-weight layout. LOW risk; only worth it if Test A leaves a gather pole.

---

## 9. Confidence & what could still move it

- **The kernel is compute-bound / under-vectorized (§2): HIGH.** From the source + ISA intrinsic
  list (8× i32 load amplification, f32 math, per-element zero+scale loads). Independent of the
  contested step-level question.
- **The three BW numbers reconcile to "TPC-compute-bound, read is minor" (§1): HIGH.** The
  bf16-write-dominated MBU-0.70 is a different operating point from the fused decode.
- **Lever 1 (routed-only dequant) is the largest ms AND the cheapest (flag + built op): the
  op-correctness is HIGH; the step-level magnitude is MEDIUM** — gated entirely on Test A,
  because §7's on-card refutation (batched dequant 9.58× isolation → 0 step) is unbeaten until
  routed-*work*-reduction is measured.
- **Lever 2 (faster unpack) ms estimate ~30–45 %: MEDIUM** — physically motivated but a
  hand-rolled guid must beat Habana's optimized complex-guid AND still bundle into the MME
  (both unproven). Worth building **only if Test 0 confirms unpack-bound.**
- **Lever 3 (fp8): standalone single-stream ~1.0× (LOW), post-collapse + concurrency 2× (HIGH).**
  Correctness gated by the fn-vs-fnuz convention; the live A/B is currently a false-null on a
  link bug.
- **Possible miss:** if Test A shows the step does NOT move with routed-only (i.e. the
  2026-06-20 "sync-structure wall" is the truth at the step level even with less *work*), then
  **no dequant-kernel change cuts single-stream** and the honest path is fp8-at-concurrency +
  the accept multiplier (already banked). The kernel inefficiency in §2 would then only matter
  at concurrency (where the dequant *is* on the critical path of the bandwidth-bound regime).

**Bottom line:** the kernel genuinely has compute headroom (§2 is real, the prompt's instinct is
correct). The biggest, cheapest drop is **dequant fewer experts** (Lever 1, one flag, built op);
the truest "kernel dig" is the **bf16-native, de-amplified unpack** (Lever 2). Both are gated on
**two cheap on-card tests that have never been run** — Test 0 (is the unpack the cost) and
Test A (does cutting the dequant work cut the step). Run those before any kernel rewrite; they
resolve the exact disagreement that refuted the prior 5 analyses.

---

## 10. fp8 LINK-BUG FIX — the `EagerOpBase::validate_inputs` false-null (2026-06-22, CPU-only)

**Context.** A separate lane ran the fp8-dequant single-stream A/B (`glm52-fp8direct.env`,
`ab_fp8B.sh`). Its serve log showed the false-null signature `alloc-direct-scale=8` but
`fp8-op-loaded=0`: the fp8 fused op failed to load with `undefined symbol:
EagerOpBase::validate_inputs`, so the serve silently fell back to int4 and the A/B measured
int4 = a FALSE NULL on the headline single-stream verdict. Card-free debug per the safety
mandate (no cards / no serve / no `--device`); the OpBackend `.so` compiles CPU-only in the
1.24 dev image.

### Root cause (mode↔frontend `.so` mismatch — NOT a link-line bug)

The fp8 op ships in **two** OpBackend builds, one per PyTorch frontend, exactly like the
working int4 routed op:

| frontend | `.so` | build script | references | resolved at runtime by |
|---|---|---|---|---|
| EAGER | `libmoe_fused_expert_fp8.so` | `build_fp8.sh` | `habana::eager::EagerOpBase::{validate_inputs,run}`, `HbEagerTensorPool::get_backend_tensor` (`U`) | the **eager** plugin `libhabana_pytorch2_plugin.so` |
| LAZY | `libmoe_fused_expert_fp8_lazy.so` | `build_fp8_lazy.sh` | `habana_lazy::*` (`flush_op`, `LazyOp`, `StepMarker`, …) (`U`); **no `EagerOpBase` at all** | the **lazy** plugin `libhabana_pytorch_plugin.so` |

`EagerOpBase::validate_inputs` is **always `U` (undefined) in the eager `.so`** — that is by
design. The build link line is byte-identical between the fp8 and the working int4 builds
(only `SRC`/`OUT`/`-DFUSED_FP8=1` differ) and links **only** `libhabana_pytorch_backend.so`
with `-Wl,--allow-shlib-undefined`; the eager/lazy frontend symbols are intentionally left
undefined and resolved **at `torch.ops.load_library()` time** from the plugin that
`import habana_frameworks.torch` already loaded **in-process**. The backend lib does **not**
(and must not) export `validate_inputs`.

So the `undefined symbol: validate_inputs` abort means exactly one thing: **the EAGER `.so`
was loaded under `PT_HPU_LAZY_MODE=1`** (the serve runs lazy — `glm52-fp8direct.env` sets
`PT_HPU_LAZY_MODE=1`), where only the *lazy* plugin is in-process, so the eager
`EagerOpBase` symbols have no resolver → load fails → `fp8-op-loaded=0` → silent int4
fallback. (The original crash log predates the lazy `.so` existing / the two-build split in
`fp8_routed_moe._load_fp8_fused_op`, which picks the `.so` by `_htc.is_lazy()`.) The fix had
already been re-applied as the **23:54–23:57 06-21 rebuild** of both `.so`s; this lane
**validated it card-free**, confirmed the on-disk artifact was not stale, and **hardened the
loader** so the failure can never silently recur.

### The fix (two parts)

1. **Artifacts (already built; validated + clean-rebuilt card-free here).** Both `.so`s are
   present, fresh, and built `BUILD_FP8_NODES=1` (rodata carries `fp8_gemm` / `convert_to_fp8`
   / `div_fwd` / `reduce_max_multi_dim_fwd`). Clean rebuild from the scripts in
   `vault.habana.ai/.../pytorch-installer-2.10.0` (via `vllm-gaudi:next`, **no device**)
   reproduces an **identical symbol set** → on-disk was not stale. The loader
   `fp8_routed_moe._load_fp8_fused_op()` already selects the lazy `.so` under lazy mode.
   Deliverables:
   - `$HOME/AI/hpu-moe-ext/tpc_kernel/opbackend/build/libmoe_fused_expert_fp8_lazy.so`  ← the SERVE path (lazy)
   - `$HOME/AI/hpu-moe-ext/tpc_kernel/opbackend/build/libmoe_fused_expert_fp8.so`        ← the eager path

2. **Loader hardening (`hpu_moe_ext/fp8_routed_moe.py`, `_load_fp8_fused_op`).** Wrapped
   `torch.ops.load_library(so)` in `try/except OSError`. A wrong-mode `.so` (or any future
   link regression) now logs a **LOUD `error`** that names the undefined-symbol class
   (eager-under-lazy vs lazy-under-eager) + the exact rebuild command, and returns `None`
   (documented int4 fallback) — instead of either crashing the whole vLLM worker or silently
   producing a false null. Previously the call was unguarded.

### nm before/after proof (the load-bearing evidence)

```
# BEFORE framing — eager .so referenced under LAZY mode is unresolvable:
nm -DC libmoe_fused_expert_fp8.so | grep validate_inputs
                 U habana::eager::EagerOpBase::validate_inputs(...)   # U, resolver = eager plugin ONLY
#   under PT_HPU_LAZY_MODE=1 the eager plugin is NOT in-process  ->  load aborts  ->  fp8-op-loaded=0

# AFTER / the SERVE .so (lazy) — validate_inputs is NOT EVEN REFERENCED, op registers:
nm -DC libmoe_fused_expert_fp8_lazy.so | grep -c validate_inputs      ->  0   (lazy frontend, no EagerOp)
nm -C  libmoe_fused_expert_fp8_lazy.so | grep TORCH_LIBRARY_init_hpu_moe_ext_fp8
   t TORCH_LIBRARY_init_hpu_moe_ext_fp8(torch::Library&)              ->  op-registration entry PRESENT
   t TORCH_LIBRARY_IMPL_init_hpu_moe_ext_fp8_HPU_2(torch::Library&)
```

Card-free **runtime** resolution proof (the decisive check — `nm` shows `U`, this shows it
RESOLVES), in `vllm-gaudi:next`, **no `--device`**:

```
# (a) RTLD_NOW|RTLD_GLOBAL forces eager resolution of EVERY undefined symbol immediately:
PT_HPU_LAZY_MODE=1 python: ctypes.CDLL(lazy_so, RTLD_GLOBAL|RTLD_NOW)
   -> "dlopen RTLD_NOW: OK (every undefined symbol resolved in-process)"   # validate_inputs N/A; habana_lazy::* resolve

# (b) the ACTUAL serve loader path:
PT_HPU_LAZY_MODE=1 python: hpu_moe_ext.fp8_routed_moe._load_fp8_fused_op()
   -> INFO  "loaded FUSED fp8 op torch.ops.hpu_moe_ext_fp8.fused_expert_fp8 from .../libmoe_fused_expert_fp8_lazy.so"
   -> returns  hpu_moe_ext_fp8.fused_expert_fp8   (NOT None)              # == the A/B's fp8-op-loaded=1 line
   -> schema: fused_expert_fp8(..., Tensor? w13_fp8_scale=None, Tensor? w2_fp8_scale=None) -> Tensor   # DIRECT args present
```

The build script's own link-gap check also passes on the clean rebuild: `OpBackend/BuildNode/
KernelRegistry resolve from the linked backend lib`; `66 lazy-frontend symbol(s) left UNDEFINED
on purpose (resolved at runtime from libhabana_pytorch_plugin.so)`; `habana_lazy::flush_op is a
global dynamic symbol in libhabana_pytorch_plugin.so`.

### Verdict for the A/B

The fp8 `.so` now loads + registers cleanly under the serve's lazy mode → the fp8 single-stream
A/B will measure the **real fp8 DIRECT path**, not int4. The `ab_fp8B.sh` engagement proof must
read `fp8-op-loaded=1` (+ `alloc-direct-scale=8`); if it ever reads `0` again the hardened
loader will emit the LOUD `error` naming the mode/.so mismatch. **No card was touched.**
