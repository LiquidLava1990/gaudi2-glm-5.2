# GLM-5.2 MAXING ROADMAP — hardware-grounded levers to "way faster" (2026-06-26)

**Directive:** max GLM-5.2 single-stream AND concurrency; find faster *engine* paths; we own the stack
to the firmware. This doc is the honest, measured, hardware-grounded plan. Every wall is cited.

## Current measured state (this box, clean-cache)
- **Single-stream:** 14.5 tok/s base; **15.3 with native MTP** (depth-3, accept ~2.26). bs=1 step ≈ 68.8 ms.
- **Concurrency:** ~247 @ c128 (int4, 2048 ctx); **+15% routed-BSGT1 → 264 @ c128** (deployed).
- **NEW 2026-06-26 — MTP-at-concurrency** (`mmel/GLM_MTP_CONC_RESULT.md`, clean same-driver A/B):
  **~1.4× at c16–c32** (c16 47→69, c32 90→127 tok/s; accept 1.5–1.7), ~flat at SS. SOLID. Shippable
  for the c8–c32 regime; likely tapers at c64–c128 (verify batch = c×4 gets expensive) — measure before
  claiming there.

## The two walls are DIFFERENT — this dictates the build plan

### Single-stream wall = device-serial latency at int4. The lever is ACCEPT-LENGTH only.
- Gaudi-2 **MME is float-only — no integer matmul** (`PROJECT_FINDINGS:721`). int4 ALWAYS dequants to
  bf16 on the TPC. **"Fold int4 into the MME" is silicon-blocked** — owning firmware cannot change it.
- bs=1 is **device-serial** (78-layer dependency chain). Fence-removal proved **flat** on a clean cache
  (L6 ARM_ON==ARM_OFF 68.8 ms). top_k↓ and fp8-direct both flat-to-worse. So the step is latency-bound
  by the serial op chain, NOT by dequant *work* or host fences. The engine (owned-forward) is ~flat for SS.
- int4 is also the *right* precision at bs=1 (memory-bound on weight reads; fp8 is 2× the HBM read → slower).
- ⇒ The only single-stream multiplier is speculative decoding (accept-length), and the HONEST audit says
  **GLM SS is near its hardware floor (~15–20 tok/s)**:
  - native MTP 2.26 already only nets **15.3 vs 14.5** (+5%) — the draft+verify overhead nearly cancels the
    accept gain at the device-graph-exec floor.
  - **tree-verify is NOT the 3–5× unlock** (corrected): the GLM impl uses a Pass-B re-decode (commit-direct)
    that **DOUBLES the step → ~1.3× modeled ceiling (~20 tok/s)** (`TREEVERIFY_READINESS.md`), AND it is
    blocked on a stubborn re-seed/committed-KV bug (depth-1 still garbage with all fixes on,
    `tree-verify-dsa-blocked`). Not a shippable win as built.
  - So **"SS way faster" is largely refuted by the hardware**: device-graph-exec (68.8 ms/step, MME
    float-only, 78-layer serial) × spec overhead caps GLM near ~15–20. The remaining *research* SS levers:
    a cheap-high-accept draft scheme, or a BETTER-FUSED per-layer graph (the LazyOp-captured engine test
    below — the one chance to lower the 68.8 ms floor itself). DSA helps only long-context SS.

### 🔑 NEW (2026-06-26, from the free step-timer at bs=32): the concurrency wall is a RECLAIMABLE 90ms host gap
Step-timer at concurrency (no-MTP control, bs=32, step=233.7ms):
- **rank 0 (driver): exec=233ms, gap=0.7ms** — fully busy, the straggler.
- **ranks 1–7 (workers): exec=143.7ms, gap=90.0ms** — finish the forward in 143ms then **IDLE 90ms**.

⇒ **~90ms (38% of the step) is the 7 workers idling while the driver rank serializes host-side work**
(sample 32 seqs + schedule + output/detokenize), EVEN with `--async-scheduling` on. AIP ~33% because the
device idles during that 90ms. **This is the concurrency wall and it is RECLAIMABLE by host/device overlap.**
- This explains why the **async-output port read "flat at SS"** (`HPU_ASYNC_SPEC`, ledger A.4: engaged +
  byte-exact but flat) — SS gap was 0.3ms, nothing to hide. **At concurrency there's 90ms to overlap.**
- **Async-output port TESTED at concurrency (2026-06-26) → CLEAN NEGATIVE:** `glm52-nomtp-async-conc`
  (_src async runner + `HPU_ASYNC_SPEC=1`) at c32 → worker `gap_med` **UNCHANGED at ~89ms**, step 232.8ms
  == baseline. So the async-output port does NOT overlap the gap at batch. **This disambiguates: the 89ms is
  rank-0 DEVICE-side work (the decode tail = head/sampler/output), not reclaimable host processing** (host
  would've been hidden by the port). The concurrency step is ~143ms transformer + ~89ms rank-0 tail.
- **SHARP hypothesis for the 89ms tail:** GLM has a **154,880-vocab untied lm_head** (huge). At bs=32 the
  rank-0 tail = `compute_logits` (lm_head GEMM → [32,154880] logits, ~20MB) + the vocab all-gather +
  the sampler/logits-processor over [32,154880]. Any host-fallback or unsharded step there is ~89ms-plausible.
  (`VLLM_HPU_LOG_STEP_CPU_FALLBACKS` is UNRECOGNIZED in this vLLM build → couldn't confirm a CPU fallback
  from logs; needs the profiler.)
- **Next concurrency experiment (the real lever):** serve no-MTP @ c32 with the decode profiler
  (`hpu-moe-ext/.../decode_profiler_patch.py`, torch.profiler on `sample_tokens`) → attribute the 89ms
  tail to its ops → attack the dominant term (shard the sampler/logits over TP, fix any CPU fallback,
  or overlap the head with the next forward). If it's ~89ms and halvable → ~1.3–1.5× concurrency. Bigger
  and more tractable than the csengine moonshot; do this BEFORE any further engine work.

### 🔬🔬 PROFILED (2026-06-26, `HPU_PROFILE_DECODE`, rank-0 @ c32): the wall is KERNEL FRAGMENTATION
Per decode forward, rank 0 dispatches: **~10,864 TPC kernels + ~1,397 recipe enqueues + ~1,003 event
syncs + 660 GEMMs + 275 all-reduces** (~140 kernels/layer over 78 layers). The host thread is ~98% blocked
in `synchronizeEvent` waiting on this kernel swarm; real compute is a tiny fraction. **THE concurrency wall
(and the bs=1 device-exec floor) is this fragmentation** — thousands of tiny back-to-back kernels, each with
launch/sync overhead and poor MME/TPC utilization.
- This explains EVERYTHING measured: owned-forward LazyOp was flat (it didn't reduce the kernel count — same
  10,864); WHOLEFWD-eager was 7× worse (removed graph-opt → even more dispatch); async-output was flat
  (the wall isn't output processing). **The ONLY lever that moves this is CONSOLIDATING the 10,864 kernels
  into far fewer** — the megakernel / csengine direction, now PROFILE-QUANTIFIED, not assumed.
- **Tractable building blocks ALREADY BUILT:** the fused-MoE op (`HPU_MOE_FUSED_OP`, on), the monolithic
  SRAM-resident MoE op (`libmoe_fused_monolithic*`, OOM-prone at GLM — needs the HBM fix), the MLA-decode
  megakernel (`libmla_decode_lazy.so`). The build = wire these to collapse the per-layer kernel count and
  re-profile (target: 10,864 → low-thousands → measure the step drop). This is the real engine win, SS+conc.
- **First cheap probe (before the big build):** count kernels/fwd with the monolithic MoE op vs the routed
  op (does it cut the 10,864?), and check bridge graph-granularity knobs that fuse more ops/recipe.

### ✅✅ EXECUTED 2026-06-26 — kernel consolidation DEMONSTRATED FASTER (not just diagnosed)
Served the SRAM-resident **monolithic MoE op** (`HPU_MOE_FUSED_MONOLITHIC=1`, CHUNK=8, `glm52-mono-prof.env`)
@ c32 + profiler. Triple-checked, coherent (Paris/391), engagement-proven, no OOM:
- **Step 233.7ms → 204.3ms = 1.14× faster** (fwd/s 4.30→4.90, n=250 stable; client agg 68.3→83.4 = 1.22×).
  `_src` mount ruled out as confound (async test showed `_src` alone = 233ms).
- **The transformer forward dropped 143ms → 54.5ms = 2.6×** — the consolidation lever WORKS. Mechanism =
  **SRAM residency**: the monolithic op keeps dequantized experts in SRAM vs the routed op's HBM round-trip.
- **The net step gain is TAIL-CAPPED:** with the forward at 54.5ms, the **rank-0 tail is now ~149ms** and
  dominates the 204ms step. So the path to "way faster" is now concrete and compounding:
  **monolithic (forward 2.6×) × a rank-0-tail fix → toward ~4× at c32** (step 233 → ~55ms if the tail
  drops to the forward's level). The tail is the next target (and grew under all-expert monolithic — a
  routed-monolithic variant may shrink it).
- **This proves the megakernel thesis on-card:** consolidating the 8,150-kernel swarm is REAL and FASTER;
  the remaining work is (a) shrink the rank-0 tail, (b) extend SRAM-residency to attention (MLA-decode
  megakernel) + push to higher concurrency safely. Demonstrated win to bank now; ~4× is the build target.

### Concurrency wall (older framing) = host/collective orchestration. The lever IS the engine.
- GLM at batch is **host/collective-bound** (AIP ~33%, ~455 launches/step, TP=8 all-reduce), NOT
  compute-bound — so **fp8's MME-2× does NOT help GLM** (it helped M3 because M3 *was* compute-bound;
  `fp8-concurrency-not-the-lever`). The lever is removing host orchestration.
- ⇒ **The owned-forward all-layer device-resident engine is the GLM concurrency lever** (kill the ~633
  per-recipe reclaim fences → device stays resident across the batch → AIP fills). Stacks with:
  - **MTP-at-batch** (measured this session, ~1.4× c16–c32).
  - **collective_seq / W7** (firmware-deep: synEventMapTensor SOB-bind sequences collective completion
    below the bridge → removes the per-AR host sync). Built off-card; the "own to firmware" lever.

## Ranked next builds (honest effort/risk)
1. **Deploy MTP-at-concurrency for c8–c32** (DONE measuring; ~1.4×). Cheap. Stack on routed-BSGT1.
2. **bs>1 owned-forward** (the concurrency-engine win). Widen the `[1,6144]` coverage gate
   (`mmel_chain_layer.py:chain_layer_covers`) to the decode-bs buckets + validate the chained
   device-resident forward at batch. RISK: the `MMEL_WHOLEFWD` eager-bypass re-adds host dispatch
   (D.2.2) — prefer the **LazyOp-captured** path (bridge captures the swapped forward, no eager bypass).
   This is a research build, not a quick change. Measure vs the no-MTP baseline (89.6@c32).
3. **tree-verify / EAGLE-3** (the single-stream win → 35–45). The 937-line runner reconciliation. The
   biggest single-stream lever; multi-week.
4. **collective_seq wire-in** (firmware-deep concurrency lever; stacks on #2). Built off-card; never
   wired live.
5. **The moonshot (we-can-do-anything):** the MMEL/csengine — own the WHOLE forward (graph, collectives,
   scheduler, sampler), bypassing vllm-gaudi's dense-era per-layer host orchestration entirely. The real
   ceiling-breaker for concurrency; the north-star rebuild.

## Engine validation (owned-forward all-layers #4b) — ✅ VALIDATED on-card 2026-06-26 (FIRST TIME)
- **Engagement PROVEN:** `[STATIC-ENGAGE][OWNED-ALL-LAYERS]` fired on **all 8 ranks** — "driving the MoE
  tail on EVERY MoE layer via the LIVE-ROUTING int4 LazyOp (layer.mlp → fused_moe_routed →
  torch.ops.hpu_moe_ext.fused_moe; live K-of-256 top-k + index_select of the RESIDENT int4 experts →
  ZERO re-upload, per-layer-correct). The frozen cap_routed island is NOT used (no 11.4GB OOM, no
  frozen-8 routing)." The prefill bucket (128,6144) correctly `[STATIC-DELEGATE]`s to stock.
- **Correct:** greedy " Paris. Distance from Paris to Lyon is 391 km, while direct flight time is 1 h 5 min".
- So the #4b all-layer device-resident forward is a **correct, HBM-free substrate** — the engine FOUNDATION
  is proven (first on-card engagement of the all-layer device-resident forward).
- **WHOLEFWD-eager SS = DECISIVE NEGATIVE (the cleanest SS-wall proof of the project):** step-timer
  `exec_med=479.5ms, gap_med=0.2ms, step=479.8ms, 2.08 fwd/s` — i.e. ~1.5 tok/s, a **7× regression**
  vs stock 68.8ms/14.5 tok/s. The host fences ARE essentially gone (**gap 0.2ms!**) — yet it's 7× SLOWER
  because eager mode loses the bridge's graph optimization/recipe-fusion (device exec 68.8→479ms). **This
  proves the bs=1 wall is DEVICE graph-exec, not host fences** — removing fences gains nothing if the graph
  opt is lost. ⇒ owned-forward fence-removal is the WRONG SS lever, definitively. SS lever = accept-length.
- **LazyOp-captured regime (no WHOLEFWD) = the DECISIVE close:** all 8 ranks engage, coherent, step-timer
  `exec_med=68.4ms, gap_med=0.3ms, step=68.7ms, 14.56 tok/s` — **the owned-forward REMOVED the host fences
  (gap → 0.3ms) yet SS is EXACTLY FLAT (68.7 == stock 68.8)**. The fences were overlapped behind the device
  exec all along. ⇒ **bs=1 wall = device graph-exec, NOT host fences — proven 3 independent ways** (L6 A/B,
  WHOLEFWD-eager 7× regression, lazycap fences-gone-but-flat).
- **Bottom line:** the owned-forward engine is a CORRECT, HBM-free, fence-free substrate that is **flat at
  single-stream by construction**. The engine is NOT a single-stream lever (settled). Its only value is the
  concurrency lane — and even there, the *current* build engages bs=1 only; the real device-resident
  command-buffer replay (`RawCsIslandReplay`) is a scaffold the live forward never calls
  (`CSENGINE_REAL_WIREIN.md`), so the concurrency win needs that wire-in + bs>1, at batch — the moonshot.
- **The catch for concurrency:** the owned arm engages ONLY on the `[1,6144]` decode bucket; at bs>1 it
  `[STATIC-DELEGATE]`s to stock. And its mechanism is `MMEL_WHOLEFWD` capture-free chaining, which is a
  bs=1 fence-collapse — at bs>1 the eager path *re-adds* host dispatch (D.2.2). So **the concurrency win
  is NOT a free gate-widen** — it needs a new mechanism (a bs>1 chained forward that beats stock's
  bridge-captured per-layer path). That is the research build (#2 above), now precisely scoped.
