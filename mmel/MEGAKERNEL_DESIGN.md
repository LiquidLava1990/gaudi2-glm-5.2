# Build A — the CAPTURE-COMPATIBLE fused-MoE-block megakernel for GLM-5.2 concurrency

Status: **DESIGN + first-increment plan** (off-card, card-free; no live code edited, no
docker/card touched). Date 2026-06-24. Author handoff: the reader implements from this.

> **One sentence.** Collapse the per-step all-expert int4→bf16 dequant + bf16-HBM round-trip
> that is the measured concurrency pole into **one LazyOp+OpBackend GC-captured recipe** — the
> SAME mechanism that makes the existing int4 fused op survive `wrap_in_hpu_graph` — so the
> fence/recipe collapse happens *inside the bridge's own capture*, with **zero raw `synLaunch`**
> (the thing that killed the MMEL island-replay path).

---

## 0. Why this build, and why it is NOT the dead MMEL island-replay

The whole reason Build A exists is the capture-foreignness wall, re-proven exhaustively this
session and recorded in `memory/glm52-mmel-rebuild.md` (2026-06-22-PM + 2026-06-24):

- The **MMEL engine** tried to collapse per-layer host fences by a **raw `ctypes` `synLaunch`
  replay** of a captured recipe (`mmel/route2_real_island.c`, `MMEL_CHAIN_STATIC`,
  `mmel_l6_chain.RawCsIslandReplay`). It is **byte-exact STANDALONE** (relNorm 0.0, 1 fence/step)
  but **DEAD in-serve**: the 1st decode is *inside* vLLM's `wrap_in_hpu_graph` capture, and a raw
  `synLaunch` issued outside the torch dispatcher is foreign to that capture →
  `synLaunch(...) status=1` (synInvalidArgument), every rank, recipe-independent. Not a bug — the
  documented wall. **Do not re-litigate it.**

- The **existing int4 fused MoE op WORKS in-serve** for exactly the opposite reason: it is a
  **LazyOp + OpBackend** op (`moe_fused_expert_routed_backend_lazy.cpp:72`
  `LazyOp<at::Tensor> hpu_op{"hpu_moe_ext::fused_moe", ...}`). It does **not** call `synLaunch`; it
  **emits IR nodes** the Graph-Compiler lowers and the bridge's HPU-graph **captures natively**.
  One op call → one (or a chain of) GC nodes → folded into the captured forward → replayed by
  `replayV3` like any stock op. ZERO foreign launch.

**So Build A rebuilds the fence-collapse the legal way:** a fused op that folds the MoE block's
per-op chain (the 32-expert dequant loop + the intra-op `mark_step` + the bf16 HBM write + the
grouped GEMM) into **ONE captured OpBackend recipe** the GC compiles and the hpu-graph captures.
It collapses the concurrency pole **without raw `synLaunch`**.

**The crucial reuse fact (check-existing-before-building rule):** this op **already exists in
nucleus form.** `torch.ops.hpu_moe_ext.fused_moe_monolithic`
(`moe_fused_monolithic_backend_lazy.cpp`, `moe_fused_monolithic_backend_shared.h`,
`moe_fused_monolithic_emit.h`; built `.so` present:
`hpu-moe-ext/tpc_kernel/opbackend/build/libmoe_fused_monolithic_lazy.so`, 2026-06-09) is a
LazyOp+OpBackend all-E megakernel, wired behind `HPU_MOE_FUSED_MONOLITHIC=1` via
`moe_wna16_hpu.py:_fused_monolithic` (call site `:2144`). **Build A is largely the
hardening + clean concurrency bring-up + measurement of this op, not a from-scratch kernel.**
The prior concurrency attempt (`models/glm52-mono-conc.env`, `mmel/conc_sweep_monoB_*`) never
produced a clean step number — it **hung in a warmup compile-storm**, not a numeric or capture
failure (root-caused in §4). It has **never been cleanly measured at the c64/c128 knee.**

---

## 1. EXACT op granularity + scope

### 1.1 The pole, restated from this session's on-card numbers

Fresh `mmel/CONC_ENGINE_PLAN.md` §0 + `mmel/CONCURRENCY_FILL_FIX.md` §3, deployed-int4 baseline
`mmel/conc_sweep_int4_20260622_181126/SUMMARY.txt`:

| metric | c64 | c128 |
|---|---:|---:|
| step | **247 ms** | **307 ms** |
| agg throughput | 123.5 tok/s | 229.9 tok/s |
| AIP / MME util | **~17%** (MME idle **83%**) | ~34–48% |
| inter-step host gap | **0.3 ms** (NOT host-sched-stalled) | — |
| TP=8 collective | 6.25 ms = **2.6%** of step (NOT the pole) | — |

At concurrency `tokens*top_k > HPU_MOE_ROUTED_K=8`, so the routed-K gather is disabled and the
batch routes to the **stock all-expert** op `VllmMixtureOfExpertsOpWNA16.forward`
(`_src/vllm_gaudi/extension/ops.py:1456`, the dispatch at `moe_wna16_hpu.py:2192`). Every decode
step it runs (`ops.py:1486-1492`):

```python
for j in range(self.num_experts):                       # ALL 32 local experts, EVERY step  (:1486)
    w13_list.append(self.w13_list[j].get_dequant_weight())   # convert_from_uint4 int4->bf16  (:1487)
    w2_list.append(self.w2_list[j].get_dequant_weight())     # convert_from_uint4 int4->bf16  (:1488)
htorch.core.mark_step()                                  # materialize ~32 experts bf16 -> HBM  (:1489)
return torch.ops.hpu.mixture_of_experts(x, ... w12=w13_list, w3=w2_list, ...)   # grouped GEMM   (:1492)
```
(`get_dequant_weight` = `convert_from_uint4`, `ops.py:1448-1450`.)

The **dequant of all 32 local experts + the bf16-HBM write/read is a FIXED per-step cost,
batch-independent**; the grouped GEMM scales with batch but the MME sits idle 83% of the step
because the **TPC dequant starves it** (`mmel/DEVICE_WALL_DIG.md`: "MME idle 72%… starved by the
TPC dequant, not an HBM read-stall"). The step balloons 69 ms → 237/247 ms as the batch fills
(`CONCURRENCY_FILL_FIX.md` §3a) → throughput plateaus ~230 @ c128.

### 1.2 The op: ONE LazyOp covering the MoE block, all-expert / bs>1 regime

**Granularity: one OpBackend `LazyOp` per MoE layer per decode step**, schema (existing,
`moe_fused_monolithic_backend_lazy.cpp:87`):

```
fused_moe_monolithic(Tensor x[T,H],
    Tensor w13_packed[E,H,2I/8] i32, Tensor w13_scale[E,H/GS,2I] bf16, Tensor w13_zp[E,H/GS,2I/8] i32,
    Tensor w2_packed[E,I,H/8] i32,  Tensor w2_scale[E,I/GS,H] bf16,  Tensor w2_zp[E,I/GS,H/8] i32,
    Tensor router_weights[E,T,1] bf16, int chunk) -> Tensor[T,H] bf16
```

**Block scope it folds into ONE recipe** (`moe_fused_monolithic_emit.h:emit_monolithic_experts`,
`:367`): for each chunk of `CHUNK` experts (default 8, the proven batched tile;
`fused_monolithic_moe.py:82`), in ONE recipe —

```
on-device slice [E,...]->[C,...]           (emit_chunk_slice :117 — NO Python gather)
reinterpret_cast int32 -> uint4            (:207)
dequantize_4_bit_bf16 W13c  (NON-PERSISTENT -> GC bundles into the MME, SRAM)   (:221-236)
broadcast x[T,H]->[C,T,H]; batch_gemm gu[C,T,2I]                                 (:241-258)
slice gate/up; SiLU(gate)*up -> h[C,T,I]                                          (:260-310)
dequantize_4_bit_bf16 W2c   (NON-PERSISTENT, SRAM)                                (:312)
batch_gemm y[C,T,H]                                                               (:315-322)
yw = y * router_w[C,T,1]; reduce_sum over experts -> chunk_out[T,H]               (:324-352)
add-chain chunk_out's; LAST add ties to syn_out(0)                               (:398-414)
```

**WHY this collapses the pole (four mechanisms, ranked by measured weight):**

1. **Eliminates the bf16→HBM round-trip of all 32 dequanted experts.** Stock writes ~32 experts
   of bf16 to HBM (`mark_step` `:1489`) then the GEMM reads them back. In the megakernel each
   chunk's two dequants are emitted **NON-PERSISTENT** (`final_result_index=nullopt`,
   emit `:234`/`:313`), so the GC's `fuseDequantIntoMoeGemm`/SRAM-slicer keeps the dequant tile
   **SRAM-resident** and feeds it straight into the `batch_gemm` — **no HBM write, no re-read.**
   This is the largest, best-supported win at concurrency (the documented `~99us/token
   bf16->HBM floor`, `fused_monolithic_moe.py:9,28-30`).
2. **Removes the intra-op `mark_step` and the 32-recipe-segment fragmentation.** The stock op's
   `:1489` `mark_step` is a hard recipe boundary; the per-expert `convert_from_uint4` calls each
   lower as their own nodes. The megakernel is ONE OpBackend node-chain → ONE GC recipe → the
   bridge captures it as part of the forward and `replayV3` issues it as a fat dispatch (fewer
   `ExecuteCachedGraph`/step → the host-fence/launch term `STACK_COLLAPSE_MAP.md` #2 calls
   "untested concurrency headroom" shrinks).
3. **Overlaps the TPC dequant with the MME GEMM *inside the op*.** Because the chunk dequant and
   the chunk `batch_gemm` are adjacent NON-PERSISTENT nodes in one recipe, the GC schedules the
   dequant of chunk j+1 onto the TPC while chunk j's GEMM runs on the MME (the GC already unions
   MME‖TPC — `STACK_COLLAPSE_MAP.md` §4, union 14.72 vs serialized 17.7 at bs=1). At concurrency
   the GEMM is no longer near-idle, so this overlap is where the idle-83% MME gets fed: the step
   moves toward `max(Σdequant, Σgemm)` instead of `Σdequant + Σgemm`.
4. **Routing is a DENSE static-shape `[E,T,1]` matrix, never a data-dependent gather** — see §2;
   this is what makes the whole block one *capturable, bucket-stable* recipe at bs>1.

### 1.3 Attention is explicitly OUT of scope

Attention (MLA latent + DSA top-k) is **context-dynamic** — the kept-key count, paged block list,
and DSA top-2048 select change per step/sequence, so its recipe is per-bucket switched and cannot
be a single static fold. It **stays on the stock bucketed path** (the bridge's `flat_pa_mla` +
the DSA serve path), as `mmel/ENGINE_BUILD_GAP_AUDIT.md` §4 and `CONC_ENGINE_PLAN.md` §6 both
require. Build A captures **ONLY the shape-static MoE tail.** The collective (the EP-combine
all-reduce) also stays the bridge's HCCL all-reduce at the layer boundary — it is 2.6% of the
step, not the pole, and porting it was the csengine over-reach (`MODERN_MOE_EXECUTION_LAYER_DESIGN.md`
L3). Build A is a **per-MoE-op swap (seam A)**, not a per-layer or whole-forward megakernel — the
smallest blast radius that kills the measured pole.

---

## 2. THE KEY TECHNICAL CHALLENGE — the data-dependent gather, folded graph-internal

The MMEL guide says the modern-MoE `index_select` (route→expert mapping) is **FORCED
un-collapsible as separate ops** (md=100-200 recipe segments) — that is true for the *routed-K*
path, and Build A's central design decision is **to not gather at all in the concurrency regime.**

### 2.1 Why the routed-K gather is un-collapsible (and why it doesn't matter at concurrency)

The routed op (`fused_expert_routed.py:fused_moe_routed`, `:337`) must:
```python
active = torch.topk(present, K).indices            # data-dependent K local-expert ids   (:407)
htorch.mark_step()                                  # MANDATORY: materialize `active`...   (:530)
w13p = w13_packed.index_select(0, active)           # ...before the data-dependent gather  (:533)
...
```
The `mark_step` at `:530` is **mandatory**: HPU-graph capture mishandles an `index_select` whose
indices are an un-materialized dynamic value (it reads stale/garbage `active`,
`fused_expert_routed.py:523-529`). That `mark_step` is a recipe boundary that cannot be removed
for the routed path → the gather forces a graph break. This is the "md=100-200 un-collapsible"
the guide warns about.

**But at concurrency the gather is moot.** With B≥4 tokens each picking 8 of 32 local experts, the
routed **union saturates to all 32** (`CONCURRENCY_FILL_FIX.md` §3c: K clamps to `min(E=32,
T*top_k)=32` for any T≥4; `moe_wna16_hpu.py:147` "No win at large T"). So the correct expert set
*is* all-E — there is nothing to gather. Build A therefore **drops the gather entirely** and
processes all E, replacing the data-dependent `index_select` with a **dense, static-shape router
matrix** that needs no `mark_step`.

### 2.2 How OpBackend expresses the "gather" graph-internal: the dense `[E,T,1]` router + on-device slice

The monolithic op already does this (`fused_monolithic_moe.py:160-184`, the design rationale at
`:32-46`, the emit at `moe_fused_monolithic_emit.h:1.ROUTER`):

- **No `index_select` on a Python-built index tensor.** The op is fed the layer's **persistent
  stacked `[E,...]` nn.Parameters DIRECTLY** (`_fused_monolithic` passes `layer.w13_qweight` etc.,
  no gather). Each chunk's `[C,...]` sub-tensor is an **on-device `slice` node along the expert
  axis** (`emit_chunk_slice`, `emit.h:117` — `synSliceParamsV2`, static `[chunk_start,
  chunk_start+C)`). A `slice` with static bounds is **fully capturable** (no dynamic index, no
  `mark_step`). The slice output is a graph-internal *view of the persistent base*, so it is
  multi-bucket-capture-safe (the held-leaf weights ARE the recipe inputs; the Gate-10 free-inplace
  hazard does not apply — there is no freed Python intermediate; `fused_monolithic_moe.py:48-61`).

- **The routing becomes a value, not an index.** The Python side builds a DENSE per-(token,expert)
  weight matrix `W[t,e] = Σ_{slots s: local_id(t,s)==e} safe_w[t,s]` as a **vectorized
  `one_hot(local_id) * weight` sum** (`fused_monolithic_moe.py:178-184`):
  ```python
  onehot = (safe_id.unsqueeze(-1) == arange(E)).float()    # [T,top_k,E]  static shape
  W      = (onehot * safe_w.unsqueeze(-1)).sum(dim=1)       # [T,E] f32
  rw     = W.transpose(0,1).contiguous().to(bf16).unsqueeze(-1)   # [E,T,1]
  ```
  This is the EXACT vectorized-routing form the routed path already uses for its per-(token,k)
  weights (`fused_expert_routed.py:586`), generalized to all E columns. **Every node is
  static-shape value-only arithmetic** (sub / compare / where / `==` against a static `arange(E)` /
  mult / sum / transpose) over `[T,top_k]`/`[T,top_k,E]` tensors whose dims (E, T, top_k) are all
  **fixed per decode bucket**. There is **no data-dependent index anywhere** → the bridge captures
  the `rw` build + the op into ONE recipe and **NO `mark_step` is needed** (the legacy one is
  removed by default, `fused_monolithic_moe.py:202-232`; restorable via
  `HPU_MOE_FUSED_MONO_MARKSTEP=1` for bisect).

- **Inside the op the routing is applied as `yw = y[C,T,H] * rw_c[C,T,1]` then `reduce_sum` over
  the expert axis** (`emit.h:324-352`). A non-routed `(t,e)` carries `W=0` so it contributes
  exactly 0 → **numerically identical to gather-and-weight**, but dense, so the GC can compute
  every expert in ONE static recipe. This is the answer to "express a data-dependent gather inside
  one op": **don't — convert it to a dense static-shape multiply + reduce, which captures.**

### 2.3 Does the existing routed op already do this for K-experts? Extend to all-expert/bs>1?

- The **routed** op (`fused_moe`) does the dynamic gather (`index_select` on `active`) — it is the
  bs=1 / small-K capturable path with the mandatory `mark_step`, **not** collapsible at bs>1.
- The **monolithic** op (`fused_moe_monolithic`) is the all-expert/bs>1 path with the dense router
  and on-device slice — **it is the extension already built.** Build A's job is not to invent it
  but to (a) bring it up cleanly at the concurrency buckets, (b) byte-exact-gate it at bs∈{64,128},
  (c) measure the step, (d) harden it. The `bs>1` numeric break that plagued the *routed* op
  (relNorm 1e11 from offset-view storage aliasing, `fused_expert_routed.py:166-200`) **does not
  apply** to the monolithic op: it does NO `.unbind`/offset-view feed — it slices persistent bases
  on-device, so the storage-offset class is structurally absent (`fused_monolithic_moe.py:48-61`).

---

## 3. Reuse map — exactly what is reused vs new

| Component | Reuse / New | Source |
|---|---|---|
| OpBackend substrate (`struct : OpBackend`, `BuildNode`, KernelRegistry, eager/lazy `.so`, CPU-only build) | **REUSE verbatim** | `MODERN_MOE_EXECUTION_LAYER_DESIGN.md` L1; proven by int4 op |
| LazyOp frontend (capture-safe, no synLaunch) | **REUSE verbatim** | `moe_fused_monolithic_backend_lazy.cpp:72` (`LazyOp{"hpu_moe_ext::fused_moe_monolithic"}`) |
| The per-chunk expert math (reinterpret→dequant→batch_gemm→SiLU→dequant→batch_gemm) | **REUSE byte-for-byte** from the proven batched chain | `moe_fused_monolithic_emit.h:172` `emit_monolithic_chunk` (== `emit_batched_experts`) |
| Dense `[E,T,1]` router build (one_hot×weight sum, static-shape, no `mark_step`) | **REUSE** | `fused_monolithic_moe.py:160-232` |
| On-device expert-axis `slice` (no gather) | **REUSE** | `emit.h:117` `emit_chunk_slice` |
| The chunked all-E fold + add-tree → 1 recipe | **REUSE** | `emit.h:367` `emit_monolithic_experts` |
| Held-leaf x buffer / stacked zp (multi-bucket capture safety) | **REUSE** | `moe_wna16_hpu.py:_alloc_fused_x_buf` (`:361`), `_alloc_fused_zp` (`:520`) |
| Wireup + dispatch gate (`HPU_MOE_FUSED_MONOLITHIC=1`, `_fused_monolithic`, fallback-on-ineligible) | **REUSE** | `moe_wna16_hpu.py:283,1941-2173` (call `:2144`) |
| Byte-exact A/B harness (`HPU_MOE_FUSED_MONOLITHIC_VERIFY`, relNorm<1e-2, stay-coherent) | **REUSE** | `moe_wna16_hpu.py:2147-2172` |
| Built `.so` | **REUSE** (rebuild only if the emit changes) | `build/libmoe_fused_monolithic_lazy.so` |
| **Clean concurrency serve env (warmup-ON, bounded bucket grid)** | **NEW** (the prior one storm-hung) | `models/glm52-mono-conc.env` exists but needs the §4 fix shipped/validated |
| **bs∈{64,128} byte-exact gate + clean c64/c128 step measurement** | **NEW** (never done) | — |
| **CHUNK sweep + SRAM-spill check at T=64/128** (the spill-vs-CHUNK risk is unproven at T>1) | **NEW** | the TOP risk, §6 |
| **(Phase 2) fp8 expert GEMM inside the same megakernel** | **NEW**, optional | extends with the fp8 emit (`moe_fused_expert_fp8_backend_shared.h`) |

**Net: ~80% reuse.** Build A is a bring-up + harden + measure of an existing LazyOp megakernel,
not a new kernel. The only genuinely new C++ is (if Phase 2) the fp8 expert variant of the chunk
chain; Phase 1 is **zero new C++** if the existing `.so` passes the bs>1 byte-exact gate.

---

## 4. THE FIRST BUILDABLE INCREMENT (smallest measurable concurrency-step reduction)

**Increment A0 — clean-bring-up + measure the existing int4 monolithic megakernel at c64/c128.**
This is the smallest unit that produces a MEASURABLE concurrency-step delta and it requires
**no C++ build** (the `.so` exists) — it is a serve-env + gate task. It directly answers "does
folding the 32-expert dequant+GEMM into one captured op, with no per-expert `mark_step`, reduce
the c64/c128 step vs the 247/307 ms baseline?"

### 4.1 The fix the prior attempt needed (root cause of the storm-hang, code-cited)

The 2026-06-23 `conc_sweep_monoB` read `started=0/1, 0/16` (no steady decode) — **NOT** a capture
or numeric failure. The monolithic op is a heavy CUSTOM chunked recipe (`fused_monolithic_moe.py:56`
"each bucket's capture rebuilds"); with `VLLM_SKIP_WARMUP=true` + `max-num-seqs 256` + the default
EXPONENTIAL bucket grid, all ~70 monolithic recipes deferred to the first request's lazy compile,
whose first bucket alone exceeded the 60 s TP=8 shared-memory broadcast barrier → repeated
"No available shared memory broadcast block found in 60 seconds" → 0 tokens. The fix (already
written into `models/glm52-mono-conc.env` notes, ship + validate it):

1. **WARMUP ON** — drop `VLLM_SKIP_WARMUP=true` so the grid compiles at startup inside
   `VLLM_ENGINE_ITERATION_TIMEOUT_S=1800`, into the persistent recipe cache (reused across sweep
   levels + restarts).
2. **BOUND THE BS GRID** — `VLLM_BUCKETING_STRATEGY=lin` + `VLLM_DECODE_BS_BUCKET_MIN/STEP/MAX=1/32/128`
   → bs buckets {1,32,64,96,128}, covers c64/c128 exactly (~5 vs exp's 9).
3. **BOUND THE BLOCK GRID** — `VLLM_DECODE_BLOCK_BUCKET_MAX=640` (the dominant multiplier; default
   runs to ~1764). Net warmup matrix ~5×5≈25 recipes, bounded startup compile.

### 4.2 Build/serve command (CPU-only build only if the emit changes — A0 needs none)

The `.so` is current (built 2026-06-09 from the unchanged emit). **Only rebuild if you touch the
emit** — the command, identical idiom to every existing `build*.sh`, CPU-only, in-container:

```bash
# (NOT needed for A0; only if emit_monolithic_* changes)
docker run --rm -v $HOME/AI/hpu-moe-ext/tpc_kernel:/work \
  -w /work/opbackend vllm-gaudi:next bash build_monolithic_lazy.sh
# -> build/libmoe_fused_monolithic_lazy.so   (lazy frontend, the serve variant)
```

A0 serve (ORCHESTRATOR, on the box — serial, 8×768 idle pre-flight, NO reboot, release gate
after; the env carries `HPU_MOE_FUSED_MONOLITHIC=1 HPU_MOE_FUSED_MONO_MARKSTEP=0 HPU_MOE_ROUTED_K=0`
so EVERY T takes the all-E megakernel branch):

```bash
cd $HOME/AI && source ./common.env
./containers.sh on glm52-mono-conc      # WARMUP-ON: cold compile ~10-20 min, wait health 200
# ENGAGE GATE (must hit — a silent stock fallback is a FALSE NULL):
docker logs vllm-glm52-mono-conc 2>&1 | grep -ciE 'FUSED-MONOLITHIC|fused_moe_monolithic|loaded.*monolithic'   # >=1 (ideally 8)
bash mmel/conc_sweep.sh --cname vllm-glm52-mono-conc --api $BIND_IP:$PORT \
     --key $API_KEY --model glm52 --levels 16,64,128 --warm 180 --win 45 --tag mono_conc
./containers.sh off glm52-mono-conc      # release: wait 8×768 before any next serve
```

### 4.3 The A0 gate (the measurable win)

- **Engagement:** the `_emit_moe_engage_manifest` manifest (`moe_wna16_hpu.py:1950`) shows
  `MoE=FUSED-MONOLITHIC-op` + `.so` loaded ×8. (Optionally a tiny `HPU_MOE_FUSED_MONOLITHIC_VERIFY=1`
  side-run greedy A/B vs stock at bs=64 to prove byte-exactness on-device, relNorm<1e-2.)
- **Steady decode:** `started=64/64` and `128/128` (NOT `0/1`) — proves the warmup fix worked.
- **WIN gate:** the engine step-timer at c64 < **0.90 × 247 ms** AND/OR agg @c128 > the int4
  baseline 229.9 with **AIP rising above ~17%** toward the GEMM-bound regime. (Triple-check:
  re-run the c64 point.) **Honest floor:** the round-trip-elimination (mechanism 1.2.1) is the
  reliable part; if the step drops even 10–20% with AIP climbing, A0 has proven the fold collapses
  the pole and Phase 2 (fp8) is justified.

---

## 5. VALIDATION (byte-exact + capture-proof + step reduction + AIP)

Three independent axes, all reusing established harnesses:

### 5.1 Byte-exact vs stock
- **On-card A/B:** `HPU_MOE_FUSED_MONOLITHIC_VERIFY=1` runs BOTH the megakernel and the stock
  all-expert op (with the LOCAL-window remap) every forward and asserts **relNorm < 1e-2**,
  stay-coherent-on-mismatch (`moe_wna16_hpu.py:2147-2172`). Run at bs∈{1,64,128} (the never-done
  bs>1 gate). EAGER-only for the `.item()` (the verify breaks lazy capture) — so do the byte-exact
  gate on a small eager side-serve, then the *flat* serve runs lazy without the verify.
- **CPU oracle (card-free, first):** extend `mmel/batched_moe_oracle.py` to feed the same dense
  `[E,T,1]` routing at T=64 and assert the megakernel's dense-sum == the stock gather-and-weight in
  fp32 — catches a routing-math regression before any card time.

### 5.2 PROOF it is captured (no synLaunch; engages under hpu-graph) — THE distinguishing gate
This is what separates Build A from the dead island-replay. The op is a LazyOp, so it MUST capture:
- **Negative proof (no foreign launch):** grep the worker log for `synLaunch.*status=1` — must be
  **ABSENT** (the island-replay's signature). The op never calls `synLaunch`.
- **Positive capture proof:** the serve runs **WITHOUT** `bypass_hpu_graphs` (i.e. the normal
  captured decode path, `hpu_model_runner.py:3743`), and the megakernel still produces coherent
  greedy output across the full sweep → it is inside the captured forward and `replayV3` replays it
  (a non-capturable op would `status=1` on the 1st decode, exactly as the island-replay does).
- **Recipe-count proof (optional, decisive):** strace `DRM_IOCTL_HL_WAIT_CS` / count
  `ExecuteCachedGraph`/step (the `STACK_COLLAPSE_MAP.md` method) before/after — the MoE-block
  submissions drop toward 1/layer (the 32 per-expert dequant segments + the intra-op `mark_step`
  segment collapse into the one megakernel recipe).
- **Recipe-cache guard:** confirm the env-knob fingerprint guard (`memory/recipe-cache-stale-replay`)
  is active so the A/B is not a stale-replay false-flat.

### 5.3 The c64/c128 step reduction + AIP rise (the perf claim, MEASURE don't model)
- **Baseline:** int4 all-expert, `mmel/conc_sweep_int4_20260622_181126/SUMMARY.txt` — c64 247 ms /
  123.5 tok/s @ AIP 36.5%; c128 307 ms / 229.9 tok/s @ AIP 34.5%. (Also compare against the
  deployed champion `glm52-conc-bsgt1` 264.5@c128 — Build A must beat *that* to ship, not just the
  plain baseline; the routed-BSGT1 +15% is the real bar, `memory/glm52-concurrency-routed-bsgt1-win`.)
- **Win signal:** step-timer **stays flatter as C rises** (the dequant HBM round-trip gone) AND
  **AIP rises above 17%→ toward ≥50%** (the discriminator `conc_discriminator.py:149` flips from
  "DEVICE-SERIAL/microbatch" to "DEVICE-bound" — the MME is now fed by the overlapped dequant).
- **The honest prior (do not over-claim):** the int4 megakernel **still pays the int4→bf16 dequant
  every step** (it only removes the HBM round-trip + fragmentation + adds the in-op overlap). The
  dequant *volume* is unchanged. `STACK_COLLAPSE_MAP.md` §4 measured the GC ALREADY overlaps
  MME‖TPC at bs=1, so the in-op overlap (mechanism 1.2.3) may be partly pre-collapsed. Therefore
  the int4 A0 win is bounded — expect **~10–30%**, not 2×. The **2× requires fp8** (Phase 2, §6),
  which is what halves the dequant/read bytes and runs the GEMM at native fp8 ~2× MME.

---

## 6. Realistic ceiling + risks

### 6.1 Realistic ceiling
- **A0 (int4 megakernel), honest:** **~1.1–1.4× the c128 baseline** (step 307→~220–270 ms; agg
  230→~280–350). The reliable component is the bf16-HBM round-trip removal + fragmentation
  collapse; the in-op MME‖TPC overlap may be partly pre-collapsed by the GC. This is real and
  shippable but is **not** the 2×.
- **The 2× requires Phase 2 = the fp8 expert GEMM folded into the SAME megakernel.** Two routes,
  both keep the capture-compatible LazyOp shape:
  - **fp8-in-graph (int4 resident, no OOM):** dequant int4→bf16→fp8 inside the chunk chain and run
    the two `batch_gemm`s as native `fp8_gemm` (~2× MME, 1 B/elem read). This is the `HPU_MOE_FP8_FUSED`
    idea (`fp8_routed_moe.py:714`) but folded all-E + chunked like the monolithic emit. It **still
    pays a per-step dequant** (`CONC_ENGINE_PLAN.md` RANK 2b) so its win over A0 is the fp8-MME 2×
    on the now-fed GEMM — net target ~1.5–1.8× over int4 baseline, no OOM.
  - **fp8-resident (zero per-step dequant — the true pole-kill):** store fp8 experts once at load
    (`fp8_allexpert_moe`, `fp8_routed_moe.py:457-553`, `:474` "NOTHING is dequantized per step").
    This removes the dequant ENTIRELY → the step becomes the fp8 GEMM, AIP crosses 50%, the
    **largest single step-cut available** (`CONC_ENGINE_PLAN.md` RANK 2a). **The catch:** fp8
    experts are ~90.6 GB/card vs int4 ~46.7 GB/card → requires `HPU_MOE_FP8_FREE_INT4=1` + short
    ctx/few seqs (`models/glm52-fp8routeb-resident.env`, ctx 1024 / mns 32). `_build_fp8_experts`
    OOM'd at mns 256 ctx 2048 (`memory/glm52-mmel-rebuild` 2026-06-24); it **fits at the short-ctx
    config** — a lower batch ceiling but a valid pole-kill. Build A's fp8-resident phase is the
    monolithic megakernel reading the pre-stored fp8 weights (no per-step dequant, one captured
    recipe) — the cleanest 2×.

  **Combined realistic ceiling:** A0 int4 ~1.2× as the safe first win; fp8-resident monolithic
  megakernel ~1.8–2.2× at the short-ctx config as the headline; fp8-in-graph ~1.5× as the
  full-ctx/no-OOM middle. **All measured-gated, none modeled.**

### 6.2 Risks (ranked)
1. **TOP RISK — SRAM spill of the chunk dequant at T=64/128 (unproven).** The CHUNK fusion lever
   assumes each chunk's `[C,T,2I]`/`[C,T,H]` dequant+GEMM tile stays SRAM-resident (48 MB Gaudi-2).
   At T=1 this was proven; at **T=64/128 the intermediates are 64–128× larger** — the GC may spill
   to HBM, partly defeating the round-trip win. *De-risk:* CHUNK is the knob
   (`HPU_MOE_FUSED_MONOLITHIC_CHUNK`, default 8, clamped [1,E]); sweep CHUNK∈{1,2,4,8} at c64 and
   read the on-device HBM-bytes/iter (the `fused_monolithic_moe.py:25,80` spill check). Smaller
   CHUNK = less co-resident = less spill, at the cost of more, smaller `batch_gemm`s. This sweep is
   the new measurement A0 must produce.
2. **The in-op overlap is partly pre-collapsed by the GC** (`STACK_COLLAPSE_MAP.md` §4) → the int4
   A0 win could be small (the ~10% floor). *De-risk:* this is exactly why A0 is the cheap measured
   gate before Phase 2; if A0 is flat, the win lives entirely in fp8 (still worth building) and the
   priority inverts to fp8-resident first.
3. **Warmup compile-storm at startup** (the prior hang). *De-risk:* §4.1 fix (warmup-ON + bounded
   lin bucket grid + capped block grid + persistent recipe cache); accept a slow (~10–20 min) but
   bounded cold start.
4. **Custom OpBackend recipe has no Shape-Inference Function** → a shape-changed shape-agnostic
   cache hit crashes (`[SHAPE AGNOSTIC] ... shape inference failed`); CGUIDs reject non-pow2 dims
   (`synStatus 26`). *De-risk:* the bounded static bucket grid (§4.1) makes every per-step shape
   bucket-stable; the megakernel only sees the {1,32,64,96,128} bs buckets it warmed. (This is the
   `MODERN_MOE_EXECUTION_LAYER_DESIGN.md` §3.2 named risk; the bounded grid is the mitigation.)
5. **bs>1 numeric correctness never gated.** *De-risk:* the §5.1 bs∈{64,128} byte-exact gate
   (relNorm<1e-2) is mandatory before any tok/s number; the storage-offset class that broke the
   *routed* op does NOT apply (the monolithic op slices persistent bases, no `.unbind` views —
   `fused_monolithic_moe.py:48-61`).
6. **Two-image ABI drift** (OpBackend builds against `:next`; a vLLM bump can drift the FusedMoE
   method signature). *De-risk:* the wireup is thin Python on a named seam
   (`_fused_monolithic`/`process_weights_after_loading`); pin the bridge tag `v1.24.0-1007` + the
   `apt-mark hold` (`memory/gaudi-update-policy`).
7. **Quality bar (DSA build-quality rule):** LOUD failures, no silent stock-fallback masquerading
   as a null (the engage grep is mandatory), adversarial bs>1 byte-exact, triple-check every step.

### 6.3 Kill-threshold
If A0 (int4) is flat (<1.05×) **and** fp8-resident does not fit a useful batch **and** fp8-in-graph
is <1.2×, then the capture-compatible MoE-block megakernel is falsified as a 2× concurrency lever,
and the standing ceiling reverts to the deployed `glm52-conc-bsgt1` +15% — the only further 2×
being the whole-forward-capture rebuild (multi-week, owns the decode loop;
`memory/glm52-mmel-rebuild` 2026-06-24). **Do not declare a win until §5.3 measures it on-card.**

---

### File/symbol index (implement from these)
- **Pole:** `_src/vllm_gaudi/extension/ops.py:1456` (`VllmMixtureOfExpertsOpWNA16`), loop+mark_step+GEMM `:1486-1492`, `convert_from_uint4` `:1448-1450,1471`.
- **The megakernel (REUSE):** `hpu-moe-ext/tpc_kernel/opbackend/moe_fused_monolithic_backend_lazy.cpp:72,87-100`; `..._shared.h:107-203`; `moe_fused_monolithic_emit.h:117,172,367`. Built `.so`: `.../build/libmoe_fused_monolithic_lazy.so`. Build: `build_monolithic_lazy.sh`.
- **Wireup + dispatch + verify (REUSE):** `hpu-moe-ext/hpu_moe_ext/moe_wna16_hpu.py:283,1941,2144-2173`; `fused_monolithic_moe.py:123-242` (dense router `:160-184`, no-mark_step rationale `:202-232`).
- **Routed-gather contrast (why bs>1 needs the dense path):** `fused_expert_routed.py:337,407,530,533,586`; `fused_moe` routed backend `moe_fused_expert_routed_backend_shared.h:128-226`.
- **Capture-foreignness wall (do NOT re-do):** `memory/glm52-mmel-rebuild.md` (2026-06-22-PM, 2026-06-24); `mmel/route2_real_island.c`.
- **Concurrency pole analysis + ranking:** `mmel/CONC_ENGINE_PLAN.md` §0,RANK2-3; `mmel/CONCURRENCY_FILL_FIX.md` §3; `mmel/STACK_COLLAPSE_MAP.md` §2,§4.
- **Baselines:** `mmel/conc_sweep_int4_20260622_181126/SUMMARY.txt`; champion `models/glm52-conc-bsgt1.env` (`memory/glm52-concurrency-routed-bsgt1-win`).
- **Serve env (FIX + ship):** `models/glm52-mono-conc.env`; harness `mmel/conc_sweep.sh`, `mmel/conc_discriminator.py`; `containers.sh`, `common.env`.
- **fp8 phase-2:** `hpu-moe-ext/hpu_moe_ext/fp8_routed_moe.py:457-553,714,864`; `moe_fused_expert_fp8_backend_shared.h`; envs `models/glm52-fp8routeb-resident.env`, `glm52-fp8routeb-timed.env`.
- **Design context:** `Gaudi2_Kernel/MODERN_MOE_EXECUTION_LAYER_DESIGN.md` (L1/L2b/L6-seam-A), `PROJECT_FINDINGS.md` §3.
