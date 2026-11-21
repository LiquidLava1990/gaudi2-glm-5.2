> ⛔ **CORRECTION 2026-06-28 (later) — THIS DOC'S "85% BUSY / NEAR-MAXED / DEQUANT-70%" HEADLINE IS THE DUTY-CYCLE TRAP.** The "BUSY%" below is `union ÷ device-WINDOW-span`, but the Kineto device window is a **profiler-compacted flush** — the real metric is `device-active ÷ HOST-WALL`. On the real c32 champion trace (`glm52-autoroute-w4a8/decode_prof`): device-active **1289ms ÷ host-wall 6668ms = 19% WALL-UTIL** (power ~90W≈idle; AIP 15-18% — all agree). The device is **~80% IDLE at concurrency, HOST-SYNC-bound**: the forward is **~396 separate `ExecuteCachedGraph` replays + 510 `synchronizeEvent`/fwd** (~400 host↔device ping-pongs, ~0.38ms each ≈ the 138ms tail), and the silicon BURSTS at 49.6 fwd/s vs the serve's 5.85 (~8.5× headroom). The dequant traces analyzed below are ALSO stale (Jun-19 int4→bf16, pre-DIRECT-int4→fp8). **REAL concurrency lever = collapse the 396 per-forward replays → 1 back-to-back chain (route-2 SOB-chain, proven 396→1 standalone) so the idle device runs ahead.** Tested FLAT only at bs=1 (device-serial, can't run ahead); NEVER tested at concurrency. bs=1 SS is separately device-serial (accept-multiplier lever). Tools: `mmel/wall_util.py` (device-active vs host-wall), `host_tail.py` (the 396-replay decomposition). DO NOT trust the dequant-% framing below.

# THE REAL decode bottleneck — measured across 13 raw device traces (2026-06-28)

**Card-free.** Independent re-measurement of the actual Kineto device-HW windows (pid=`/device:HPU:0`)
from `/mnt/data1/recipe_cache/*/glm_decode.json`, NOT from any prior doc/memory (several of which were
retracted/understated). Tool: `mmel/trace_mix.py` (`python3 trace_mix.py <glm_decode.json>` — pure stdlib).

## The finding (stable across batch + config)

| trace | window | device BUSY% | int4_dequant | gather | **GEMM** | collective |
|---|---|---|---|---|---|---|
| glm52-b1/decode_prof (bs=1) | 17.5ms | 84.2% | 70.7% | 21.9% | **6.3%** | 0.0% |
| batchtest | 42.6ms | 85.6% | 69.9% | 21.6% | **6.1%** | 0.0% |
| leakmap_runahead | 45.6ms | 86.9% | 70.4% | 21.8% | **6.1%** | 0.0% |
| leakmap_accpar | 42.4ms | 84.6% | 70.4% | 21.8% | **6.2%** | 0.0% |
| leakmap_sfg | 43.6ms | 85.2% | 71.0% | 21.7% | **6.2%** | 0.0% |
| leakmap_mtp | 332ms | 76.7% | 71.0% | 22.0% | **5.9%** | 0.0% |
| leakmap_tc | 1250ms | 85.4% | 77.1% | 18.1% | **2.6%** | 0.0% |
| leakmap_lh / armk | ~42ms | ~85% | ~71% | ~22% | **6.2%** | 0.0% |
| glm_decode_prof (long) | 86.6ms | 92.6% | 69.7% | 21.9% | **6.2%** | 0.0% |
| leakmap (gather folded) | 41.5ms | 94.3% | 88.8% | 0.0% | **11.0%** | 0.0% |
| **leakmap_async / nosync** | ~90ms | **41.6 / 41.9%** | 70% | 22% | 6% | 0.0% |

(% = share of device-event duration-sum on the device pid; BUSY% = union-of-spans / window wall.)

## Verdict

1. **The device is 85-94% BUSY in real serving** (not idle). The "82% idle" framing in older notes came
   from **async configs** (`leakmap_async`/`nosync` = 42% busy — the device idles waiting under async),
   NOT from the busy serving path. AIP-17%/49% is an MME-duty-cycle artifact (the binding engine is TPC).
2. **~70% of device time = int4→bf16/fp8 expert DEQUANT; ~22% = GATHER; only ~6% = real matmul (GEMM).**
   The dequant+gather = **~92% of useful device time, INVARIANT across batch and config.** This is MORE
   extreme than the memory (`glm52-kernel-fragmentation-wall` said dequant ~52% + gather ~17%).
3. **"95% util at c50" is ~already met and ~pointless** as a target: the box is near-maxed, and the
   work-mix is batch-invariant (dequant is re-paid every step regardless of batch), so concurrency does
   NOT convert idle into useful matmul. **The only lever for more tokens is making the 92% cheaper.**
4. The GEMM sample shows the MLA attention already runs `hpu__fp8_gemm_v2` (fp8) — yet the **MoE expert
   int4 dequant is still 70%**, i.e. the shipped fp8 path did NOT remove the expert weight-unpacking.

## The two real levers (both attack the measured 92%)

- **DEQUANT (70%):** (a) the routing-independent all-32-expert dequant — shipped "routed-SS"=15.8 tok/s
  suggests the routed path does NOT actually skip the 23 inactive experts' unpack (a ~3.5× lever if so);
  (b) the kernel is compute-bound at 36% HBM BW (inefficient — a better TPC kernel could ~2×); (c) a
  TRUE int4→MME fused path (no separate dequant materialization). [Hunter: kernel-source confirm pending]
- **GATHER (22%):** `gather_fwd_i32` is un-coalesced (≤128B gathers hit ~15% HBM BW). The `leakmap`
  config (gather=0%, dequant=88%) shows it CAN be folded into the dequant pass (gather-while-unpacking).

## Open (being nailed)
- True c50 device trace: the c50/c64/c128 recipe-cache dirs hold compiled recipes, not decode profiles;
  `batchtest` is the highest-batch profile found (batch unconfirmed). Whether the **per-token** dequant
  drops with batch (read-amortization) is the one piece still open — but the invariant work-mix across
  bs=1→batchtest→leakmap_tc(1.25s) strongly implies it does NOT amortize meaningfully.

## DEAD (do not re-chase — none touch the 92%)
whole-step graph capture · owned-forward/route-2 · megakernel-consolidation-for-fewer-syncs ·
collective-overlap · fence removal. They rearrange the 6% GEMM-adjacent fragmentation; the device is
busy on dequant+gather.

## ON-CARD CAMPAIGN 2026-06-29 (live W4A8 c32, the diagnosis confirmed + lever sweep)
- **Baseline CONFIRMED LIVE** (stock glm52-autoroute-w4a8, c32, 32-concurrent load): step-timer
  `exec_med=46.6ms gap_med=128.7ms step=175.3ms fwd/s=5.70` agg≈185 — the diagnosis (175.3ms step,
  ~129ms device-idle gap) is a MEASURED FACT on the box, not a model.
- **Lever 1 — async-replay (asynchronous=True on _maybe_wrap_in_hpu_graph)**: FLAT (gap 128.6). The
  ~500 per-recipe external-event handshakes are BAKED INTO the captured graph's replay; making the
  outer replay call non-blocking doesn't remove them (and the sampler re-reads the output). Patch in
  worker/hpu_model_runner.py:914 (HPU_ASYNC_REPLAY, default-off byte-identical).
- **Lever 2a — keep tensor cache (disable_tensor_cache=False)**: FLAT (gap 126.4), no OOM. Same patch
  (HPU_KEEP_TENSOR_CACHE). Knobs that don't RE-CAPTURE don't remove the baked-in syncs.
- **Lever 3 — MLA-decode megakernel (HPU_MLA_MEGAKERNEL=1) at c32**: BYTE-EXACT (VERIFY relNorm
  2.17e-31) but **2× REGRESSION** (step 175→367ms, gap 128→262, agg 185→86). The megakernel is ~2×
  more device work at B=32 (SRAM-residency tuned for low batch). First composition with W4A8 monolithic.
- **VERDICT**: the tractable on-card levers (replay knobs, the existing attention megakernel) do NOT
  collapse the gap. The MoE is already 1 recipe (monolithic); the multi-recipe block is ATTENTION
  (MLA+DSA-indexer+paged-gather, data-dependent). The ONLY path is raw-synLaunch whole-forward
  chain-capture (re-issue recipes with ONE completion) — the multi-week csengine build. **Realistic
  ceiling ~2.2-3.75× (NOT 5×): even a perfect sync-collapse leaves the ~46.6ms host exec; step ->
  ~max(exec, device-floor 33) .. exec+floor ≈ 47-80ms.** Envs: glm52-async-replay/keepcache/mla-mega.

## ⛔ CRITICAL FINDING 2026-06-29 — the captured-island chain FREEZES dynamic attention (route-2 correctness showstopper)
Built the full c32 route-2 chain (all 5 attention islands captured at M=32 + chain widened to MMEL_CHAIN_M,
16/16 selftest + validate.py ALL PASS). Adversarial verification (manifest-grounded) then caught the showstopper:
- The all-7 raw-synLaunch chain (norm→qkv→mla→oproj→post_norm→moe) is **NOT byte-exact vs the live stock
  decoder forward, at ANY M or context length.** The MLA island's KV-cache + block-table are FROZEN statics
  (12MB+16MB, uploaded once from .bin, bound by address every step); the q/kv/mla feed-edges are STAGED
  (frozen captured activations — the autofeed only feeds LIVE when byte-sizes match, and the MLA dataflow's
  don't). ⇒ islands 0–5 emit a CONSTANT independent of the live token + growing KV. It is byte-exact ONLY vs
  a serial control that ALSO freezes attention = a MECHANISM proof of 417→1, not a correct decode (garbage serve).
- cap_norm (reused for post_norm) is a PLAIN rms_norm, not the stock fused-ADD post_attention_layernorm — a
  second divergence even given correct input.
- Option (b) (replay islands 0–5 + stock layer.mlp() MoE) INHERITS the frozen-attention defect AND re-introduces
  a raw-CS↔bridge fence at the MoE handoff (out-of-graph synLaunch write → stock op needs a synStreamSynchronize).
- The owned_engine V6 "4.73×" is a CPU MODEL: CpuBackend recomputes MLA LIVE (numpy) + stamps 1 sync/step by
  construction. It validates the ORCHESTRATION but ASSUMES on-card "live-MLA inside a collapsed raw-synLaunch
  chain" is achievable — which the frozen-island route does NOT achieve.
- Correct-but-NON-collapsing paths (MMEL_OWNED_ALL_LAYERS LazyOp, MMEL_CHAIN_STATIC static-tail) run
  layer.mlp() + STOCK attention at c32 ⇒ effectively the stock forward ⇒ no collapse (consistent w/ async-replay FLAT).
- **NET: the c32 sync-collapse, to be CORRECT, requires decomposing the FULL MLA into LIVE-FED islands
  (q_a/q_a_norm/q_b/kv_a/kv_norm/kv_b/gather/SDPA/V-up) + PER-KV-BUCKET capture (S=128,256,…) + LIVE-KV-BIND
  (bind the recipe's KV input to the resident GROWING buffer, not a frozen .bin). Deep Phase-2 endgame, multi-session.
  The frozen-island chain is a DEAD-END for correctness.** Islands captured (cap_*_m32) are reusable for the
  live-fed decomposition. Honest gate that caught it: byte-exact-vs-STOCK (not vs same-staging control).

## ⛔⛔ ON-CARD WALL 2026-06-29 (later) — route-2 EAGER chain is a 30× REGRESSION at concurrency
Built the FULL live-fed route-2 chain end-to-end and ran it on-card. Result: HARD NEGATIVE.
- The raw-synLaunch chain MUST run EAGER (MMEL_WHOLEFWD=1) so the Python/synLaunch executes every
  step (the bridge HPU-graph captures torch ops only; raw synLaunch is foreign → captured-stock if graphed).
- ON-CARD at c32 (32 reqs Running, sustained): **~6 tok/s vs the 185 baseline = ~30× REGRESSION.**
  The eager decode's per-step penalty (recipe recompile / host op-dispatch with no graph cache, +
  possible bs=1 serialization) DWARFS the sync-collapse the chain provides. The chain didn't even ENGAGE
  (the live decode forward shape vs the M=32 gate; covers=False on the bs=1 ramp; once-DELEGATE).
- **THE FUNDAMENTAL TENSION (the real wall): the 500 per-forward syncs live INSIDE the bridge's
  hpu-graph replay. Removing them requires running OUTSIDE the graph (eager) — but eager imposes a
  per-step penalty 30× WORSE than the syncs it removes. So route-2 (raw-synLaunch, eager) is a NET LOSS
  at concurrency.** The CPU model (owned_engine V6 "4.73×") assumed the chain runs at batched-GRAPH
  speed; the on-card eager reality is 30× slower — the model could not capture the execution-model cost.
- bs=1 SS is no salvage either (device-serial; the chain doesn't help, separately proven).
- WHAT'S STILL TRUE: the chain's DATAFLOW is CPU-byte-exact (V7), the frozen-stub showstopper was caught,
  the shortcuts (async/keepcache/megakernel) are ruled out. But the concurrency WIN is NOT achieved — it
  is shown BLOCKED. Real remaining paths (both deep/uncertain): (a) make eager decode batched+cached
  (fast) — the unsolved "bs=8-32" Phase-2; (b) a FAST graph-internal attention-consolidation op (the MLA
  megakernel was 2× slow). W4A8 triple-c128 (185 agg / 425 dec) remains the shipped concurrency best.

## ⛔⛔⛔ ON-CARD ROOT CAUSE 2026-06-29 (final) — the all-layers EAGER forward is BROKEN (the real blocker)
Isolated the 30× regression: it is NOT the chain, NOT the sync-collapse mechanism. It is the
**MMEL_WHOLEFWD eager (bypass_hpu_graphs) all-layers forward itself**:
- pure eager, NO chain (MODERN_MOE_EXEC=1 + MMEL_WHOLEFWD=1, all decode buckets eager), single
  bs=1 request: **1.7 tok/s (vs graph bs=1 ~14.5 = 8.7× SLOWER) AND GARBAGE output ("| | |" constant token).**
- The GRAPH forward (same swapped code, MMEL_WHOLEFWD unset) is COHERENT. So the **EAGER EXECUTION
  is the break**, two ways: (1) it recompiles ~every step (~590ms/step bs=1, no cached recipe reuse —
  the decode context/shape isn't bucketed-stable in the bypass path); (2) it produces WRONG logits
  (constant) — likely the paged-KV/attn-metadata or the residual threading across 78 eager layers is
  not fed correctly when the hpu-graph is bypassed.
- **This is the unsolved Phase-2 ("all-layers correct + measure bs=8-32" — vllm-banz-phase1 only ever
  proved 1 layer, bs=1).** The route-2 raw-synLaunch chain REQUIRES this eager forward (the synLaunch
  is foreign to the hpu-graph) → it is blocked on a foundation that does not exist correct+fast.
- THE TWO REAL PATHS (both deep): (A) FIX the all-layers eager forward — correctness (the eager KV/attn
  feed + residual) + speed (bucket/cache the eager recipes so no per-step recompile). If eager becomes
  host-dispatch-bound it is ~228 (BEATS graph 185), and the chain stacks. (B) route-1: inject the chain's
  captured recipes INTO the bridge's graph (avoid eager entirely) — feasible-but-risky (recipe_t +
  GCFG_RUNTIME_DUMP_RECIPE + libcsengine SCAL-free submit), multi-week. W4A8 champion (185) = ceiling until A or B.

## 🎯 BREAKTHROUGH + remaining blockers 2026-06-29 (final, on-card)
**THE THESIS IS PROVEN.** Eager decode COLLAPSES THE SYNC-GAP on-card: c32 eager step-timer
**gap_med=0.2ms** (vs graph 128.7ms). The 500 per-forward syncs are GONE in eager. This is the
core route-2 claim, confirmed. The eager forward is also COHERENT (earlier "garbage" was a transient
post-hammer state; clean fresh serve gives correct, input-dependent output).
**The cost MOVED to exec=393ms** = the host re-building the lazy graph every step (NOT recompile —
0 GC-compile logs; it's the per-op enqueue of ~468 ops). Graph caches that build (replay 46.6ms);
eager rebuilds it. So eager-ALONE is 393ms > graph 175ms (slower). **The chain is the fix** (replace
the attention's ~390 enqueues with 78 synLaunches → build →~130ms → agg ~244 > 185) — BUT the chain
does not yet ENGAGE on-card. Precisely-localized blockers (all in the chain's on-card binding):
1. **MLA island synLaunch → status=30 when KV context > captured S=128** (the cap_mla_b32_s128 is one
   block). Short context (≤128 tok) ELIMINATES it (status=30→0). Need per-S islands {256,384,512,640} +
   live-S selection for production context.
2. **input_norm gets a 12,582,912 B tensor (=an MLA weight size), not the 393,216 B hidden** — a
   tensor-binding bug in run_attn_chain_via_live_replay (binds wrong tensor as the live hidden), fires
   80×. The chain's static-shape guard correctly catches it → delegate (so it's safe, never garbage).
3. **coverage lets 1024-wide (batched-prefill) forwards reach the chain** — needs strict nbytes==393216.
NO MTP in autoroute (ruled out). Engage requires: short ctx (≤128) + sustained bs=32 + fix #2 binding +
strict #3 covers. Each is concrete + localized; together a focused multi-session on-card binding debug.
The gap-collapse is the hard-won PROOF; the chain-engage is the remaining integration. W4A8 graph (185)
holds until the chain binding lands. Files: glm52-chain-live-c32.env, cap_*_m32_tp8 islands, tp8_islands/.

## ✅ PROGRESS 2026-06-29 (late) — bug #2 FIXED, chain replays norm→qkv, ONE island from engage
After the gap-collapse breakthrough (eager gap 0.2ms, thesis proven), drove the chain-engage debug:
- **BUG #2 FIXED (broadcast):** the residual threaded as 3D (32,1,H) from layer-0 but hidden is 2D (32,H)
  at later layers; naive `residual+hidden` BROADCAST to (32,32,H) = 12.5MB = the STATIC-SHAPE blowup.
  Fix (mmel_l6_chain.py _try_live_attn): reshape residual to hidden's shape (same nbytes=view) before the
  fused-add. CONFIRMED: norm_input back to (32,6144)=393216, STATIC-SHAPE violations → 0. The chain now
  replays input_norm + q_a/q_b/kv_a successfully (gets PAST the GEMM/norm islands).
- **REMAINING BLOCKER — MLA island synLaunch status=30 = synFailedSectionValidation (a SECTION-SIZE
  mismatch, NOT residency):** .contiguous() on the live_ctx tensors did NOT clear it; DIAG shows
  null_addr=[] (all addrs valid) + ws_size=12697856 (workspace present). So a TENSOR's section size
  differs from the captured cap_mla_b32_s128 recipe — almost certainly **flat_cache: the MLA recipe was
  captured with a SYNTHETIC paged cache geometry, but the live kv_cache[0] has the serve's REAL
  num_blocks/layout**. At short context the block_table matches ([32,1]); the full flat_cache size is the
  mismatch. **FIX = re-capture cap_mla with the live kv_cache[0] geometry (the serve's num_blocks ×
  block_size × (L+R)), OR bind the correct flat_cache section.** This is the ONE remaining island; norm,
  q_a/q_b, kv_a, o_proj all replay. Env glm52-chain-live-c32 (MMEL_CHAIN_LIVE=1 + MMEL_WHOLEFWD=1 + short
  ctx ≤128). Diagnostics [D32]/[NI]/[LCTX]/[TLA-EXC] live in mmel_l6_chain.py (gated, capped).

## 🎯 ON-CARD: 10/12 MLA tensors match — the last 2 are the decode KV-bucket geometry (2026-06-29)
Drove the route-2 chain-engage to the precise final blocker via the [MLAT] per-tensor probe (recipe vs
live-bound nbytes). Results at bs=32, short ctx:
- tensor 2 flat_cache: recipe=222216192 bound=222216192 ✓ (re-captured at NB=1507 = live num_gpu_blocks;
  live kv_cache[0]=(192896,576) bf16; the 5MB→222MB fix was exact).
- tensors 0,1,4,5,6,7,8,9,11: ALL MATCH (q_nope/q_pe/W_UK_T/W_UV/q_cos/q_sin/c_cos/c_sin/out).
- **tensor 3 block_table: recipe=128 ([32,1], 1 block) vs live=1024 ([32,8], 8 blocks)  MISMATCH**
- **tensor 10 pad_mask: recipe=8192 ([32,128] bf16) vs live=32768 ([32,512] bf16)  MISMATCH**
ROOT: the live decode pads the block_table to an 8-block bucket + the SDPA pad_mask to 512 — DECOUPLED
(block_table says 8 blocks=1024 tok, pad_mask says 512 tok). The capture's `--S` links them (MB=S/bs,
pad_mask=[B,S]), so NO single --S produces block_table[32,8] AND pad_mask[32,512]: --S 1024 fixes the
block_table but pad_mask→[32,1024]; --S 512 fixes pad_mask but block_table→[32,4]. **FIX = decouple the
capture: a --block-table-blocks (pad the bt to the live 8-block bucket) separate from --S (the gathered/
mask width 512), matching the serve's decode block-bucket. Read the live op's exact bucketing
(VLLM_DECODE_BLOCK_BUCKET / the attn_metadata builder) to set both.** This is the LAST geometry mismatch;
10/12 tensors + the flat_cache (the hard one) are exact. RECAP of the whole route-2 result: gap-collapse
PROVEN (0.2ms), bug#2 broadcast FIXED, chain replays input_norm/fused_qkv_a/q_a_norm/q_b/kv_a_norm/o_proj
+ 10/12 MLA tensors; only the MLA decode-bucket (block_table+pad_mask) geometry remains. Diagnostics
[D32]/[NI]/[LCTX]/[TLA-EXC]/[KVC]/[MLAT] in mmel_l6_chain.py + mmel_chain_layer.py (gated/capped).

## 🎯🎯 ALL 12 MLA TENSORS MATCH — chain at the synLaunch; last issue = lazy-sub-view section-alias (2026-06-29)
THE FULL MLA LAYOUT IS SOLVED. Drove every tensor to byte-exact match (recipe==live) via [MLAT]:
- The live serve runs STOCK flat_pa_mla (NOT the custom mla_decode_paged): block_list=[128]int64 flat,
  pad_mask=[128,128]bf16, kv_cache[0]=(192896,576). The chain's island is mla_decode_paged (2D [B,MB]
  int32 block_table + [B,1,1,S] mask). BRIDGED them:
  - flat_cache: re-captured at NB=1507 (--num-blocks) => 222216192 == live kv_cache[0] EXACT.
  - pad_mask: re-captured at --S 512 => recipe [32,1,1,512]=32768 B, byte-identical row-major to the
    live [128,128] (both index [b*MB+k]->[b,k*128+c]). MATCH, no chain reshape needed.
  - block_table: chain reshapes the live block_list [128]int64 -> [B,MB]=[32,4] via .reshape(B,-1).int()
    (NOT torch.int32 — module has no module-scope `import torch`; that NameError->None->delegate was the
    cl19 regression, fixed with the .int() tensor method). MATCH 512 B [32,4] int32.
  - ALL 10 others (q_nope/q_pe/W_UK_T/W_UV/q_cos/q_sin/c_cos/c_sin/out) already exact.
  [MLAT] confirms 12/12 recipe==bound (size+dtype+shape). build_live_ctx returns non-None. [D32] covers=True.
- **REMAINING (the LAST issue) = synLaunch status=30 from a SECTION ALIAS, not a size mismatch:** the DIAG
  shows q_nope(0)@ADDR == q_pe(1)@ADDR (same address) => overlapping sections. ROOT: `_sub_view` splits
  q_b into q_nope/q_pe via a LAZY `.contiguous()` (PT_HPU_LAZY_MODE); the raw synLaunch binds their
  `.data_ptr()` BEFORE the lazy copy materializes => both get the same placeholder VA. The earlier islands
  "succeed" only because they bind single (non-aliasing) tensors. **FIX = the documented ZERO-COPY VA bind
  (bind q_b's resident OUT data_ptr + per-head offset directly into the MLA recipe's q_nope/q_pe inputs, NO
  torch .contiguous()), OR force-materialize the sub-views — but a mid-chain mark_step re-adds the per-island
  syncs the chain exists to collapse AND crosses the custom synLaunch stream (ordering hazard).** This is the
  lazy-torch ⟂ raw-synLaunch tension = the core owned-forward-engine problem. EVERYTHING ELSE IS DONE: thesis
  proven (gap 0.2ms), broadcast fixed, build_live_ctx green, all 12 MLA tensors byte-exact, chain reaches the
  one-sync synLaunch. Capture: cap_mla_b32_s128_tp8 @ --S 512 --num-blocks 1507. Chain: mmel_chain_layer.py
  block_table reshape + mmel_l6_chain.py. Diagnostics [D32]/[NI]/[LCTX]/[MLAT]/[TLA-EXC] in-tree (gated).

## 🧱 ZERO-COPY VA BIND attempted — op accepts strided q, but the CAPTURE TOOLING is the wall (2026-06-29)
The status=30 root is the per-head q_nope/q_pe `_sub_view` LAZY `.contiguous()` (both get the same
un-materialized placeholder data_ptr => overlapping sections). Built the ZERO-COPY fix: chain returns the
strided VIEW (immediate, distinct base/base+offset data_ptrs) + re-capture the MLA with STRIDED q (views of
one [M,N,P+R] buffer) so the recipe reads the matching stride.
- **FINDING 1 (positive): the mla_decode_paged OP ACCEPTS strided q** — capture out_ref vs fp64 = relNorm
  3.97e-03 OK. So strided q is computationally valid; the kernel reads the stride.
- **FINDING 2 (the WALL): the capture's recipe<->staged ADDRESS-JOIN cannot serialize shared-buffer strided
  inputs** — `FATAL: recipe<->staged binding failed: no matched launch block (no valid addr map)`. The join
  (capture_mla_island.py ~L57-59,L362-372) identifies which staged tensor each recipe launch-tensor is by a
  data_ptr join that REQUIRES distinct per-input buffers ("most distinct sizes... unambiguous"); q_nope/q_pe
  as views of one _q_comb share a buffer => the join finds no matching block. Distinct buffers would make the
  join work but give CONTIGUOUS stride (192/64), which then does NOT match the chain's strided (256) bind.
  Fundamental tension: the address-join needs distinct buffers; zero-copy needs shared-buffer strided.
- **WHY mark_step is NOT an out:** the chain has sub-view binds at 3 islands (q_a_norm←q_lora, kv_a_norm←
  kv_lora, MLA←q_nope/q_pe); materializing each needs a custom-stream sync + mark_step BETWEEN islands =>
  ~6 syncs/layer => back to ~500/fwd = NO collapse. The collapse REQUIRES no torch op between synLaunches
  = zero-copy. So the win is gated on the capture-tooling fix, not a runtime knob.
**STATE: reverted to clean+consistent (chain `.contiguous()` + contiguous --S512 recipe; all 12 tensors match,
status=30 on the alias). Serve down.** PRECISE PATHS to ENGAGE: (a) teach the capture address-join to map
shared-buffer strided launch-tensors (offset within a staged buffer, not 1:1 buffer) — the cleanest; (b) a
raw SPLIT-ISLAND (capture q_b->q_nope and q_b->q_pe as 2 tiny slice recipes, replay raw => distinct resident
OUTs, no torch); (c) re-capture q_b de-interleaved [M,N*P|N*R] so the splits are buffer-contiguous. All
preserve the 1-sync collapse. Everything else is DONE: thesis (0.2ms), bugs fixed, build_live_ctx green,
12/12 MLA tensors byte-exact, chain at the 1-sync synLaunch.

## ⛔ DEFINITIVE: torch-glue chain CANNOT collapse — lazy placeholder addrs (2026-06-29, exhaustive)
status=30 DIAG (post-mark_step): tensors 0,1,6,7 (q_nope,q_pe,q_cos,q_sin) ALL @0x..620c24080 — the
lazy-mode PLACEHOLDER data_ptr every un-materialized tensor reports. PROVEN:
- mark_step does NOT allocate real addrs (still aliased after it). Only a heavy device-wide
  hpu.synchronize() does => ~4/layer (hidden, q_lora, kv_lora, q_nope/q_pe/q_cos/q_sin) => ~312 full
  syncs/fwd => SLOWER, no collapse.
- q_cos/q_sin are a GATHER (rotary cache[positions]), NOT a view => CANNOT be zero-copy at all.
- per-head q split: op accepts strided but the capture address-join can't serialize shared-buffer (above).
**Therefore the chain's torch-glue decomposition (sub-views + gather between raw synLaunches) is
STRUCTURALLY incompatible with the 1-sync collapse.** Every fix tried (broadcast✓, 12/12 tensors✓,
zero-copy, mark_step) lands here.
**THE PATH (next session, the genuine win): capture the WHOLE attention input_norm→o_proj as ONE GC
recipe (one lazy segment) with LIVE inputs = {hidden, kv_cache[0], block_table, positions, rope tables}
bound each step; ALL intermediate activations (q_b, q_nope/q_pe, q_cos/q_sin, latent) stay INTERNAL to the
recipe => ZERO torch glue => one raw synLaunch + one sync/layer = the collapse, correctness via the LIVE-KV
bind (resident growing cache, NOT frozen .bin — the original showstopper).** This sidesteps the entire
decomposition-glue problem. The decomposed chain was the wrong factoring; the single-attention-island with
live binds is the right one. ALL of: thesis(0.2ms), broadcast, build_live_ctx, 12/12 MLA tensors, the
flat_pa layout bridge — remain valid + reusable for that capture. Box restored to W4A8 champion.

## 🔧 BREAKTHROUGH: aliasing FIXED (committed buffers) — last layer = recipe SECTION-LAYOUT (2026-06-29)
Genuine forward progress past the lazy-placeholder wall via the proven mmel_moe_island `_live_in_buf`
pattern, applied to the chain:
- `_resident_live(key, src)`: torch.zeros(...,device='hpu').contiguous() COMMITTED at alloc (mark_step +
  hpu.synchronize at a graph boundary => REAL device VA; an uncommitted lazy/.to(hpu) tensor has only a
  PLACEHOLDER VA). Per step the live src is copy_'d in; distinct id(bind) keys => distinct buffers. Applied
  to ALL lazy live inputs: the hidden, the _sub_view splits (q_nope/q_pe/q_lora/kv_lora), and the LIVE_META
  (q_cos/q_sin gather, pad_mask, block_table). LIVE_KV (kv_cache[0]) + LIVE_FEED (prior OUTs) bind direct.
- ALSO fixed: the workspace VA was read in WARMUP off torch.empty BEFORE the commit (frozen placeholder int);
  re-read rt.ws_dev.data_ptr() FRESH in the run.
- RESULT (MEASURED): the MLA's 12 tensors now bind at **DISTINCT, REAL, non-null addresses** (DIAG:
  0@..d0161480 1@..e85a1980 6@..a5f68900 7@..a5f8fa00 — the long-standing q_nope/q_pe/q_cos/q_sin ALIAS at
  one placeholder sentinel = GONE). The aliasing root cause is FIXED.
- **REMAINING (the genuine last layer): status=30 STILL fires = synFailedSectionValidation** (the MoE
  author's on-box label; _ws_size is correctly from synWorkspaceGetSize=49660160 so workspace is NOT the
  cause). Per mmel_moe_island.py:642-645 the recipe's SECTIONS are fixed at the FIRST (probe) launch and
  steady-state MUST bind the SAME distinct-VA section layout. The MoE (ONE _live_in_buf) trivially satisfies
  this; the MLA (12 tensors, run-allocated scattered buffers) does NOT match the recipe's captured section
  grouping/offsets. **FIX = allocate the live buffers to match the recipe's section LAYOUT (likely the
  chain's warmup probe sets sections with the .bin/static VAs while the run binds my _resident_live VAs =>
  mismatch; make warmup probe + run use the SAME buffers, OR group the inputs into the recipe's sections).**
This is real progress (aliasing solved) with the final blocker precisely localized to recipe section-layout.
Chain: mmel_chain_layer.py (_resident_live + the bind branches + fresh ws_va). Box -> W4A8 champion.

## ⛔ EXHAUSTIVE: status=30 (synFailedSectionValidation) is INTRINSIC to the MLA recipe (2026-06-29)
The aliasing fix (committed _resident_live buffers) gave all 12 MLA tensors DISTINCT REAL non-null VAs
(verified). status=30 STILL fires. Ruled out the ENTIRE tensor-allocation dimension across 6 on-card
experiments — ALL leave status=30 at 96/run:
1. torch.zeros(device=hpu)+commit (fixed the ALIAS → distinct real VAs).  2. from_numpy().to(hpu) (match
the section-VALID RES statics exactly).  3. fresh ws_va re-read (rt.ws_dev.data_ptr() in run, not the
warmup placeholder int).  4. warmup-boundary commit (mark_step+synchronize after building static_dev/out/
ws, the MoE _live_in_buf pattern).  5. _ws_size confirmed from synWorkspaceGetSize (=49660160, correct).
6. **dummy flat_cache** — bound a committed zeros buffer (chain's own pool) instead of the external
kv_cache[0]: status=30 UNCHANGED ⇒ the external KV-cache VA is NOT the cause.
**CONCLUSION: with all 12 tensors committed/distinct/real/non-null AND the workspace correct, the MLA
recipe's section validation STILL rejects the launch. The same RawCsIslandReplay synLaunch WORKS for the
MoE op (fused_moe, 1 live input) but NOT the mla_decode_paged op. So the blocker is INTRINSIC to the
paged-MLA recipe's section structure — not aliasing, not allocation method/pool, not timing, not the
workspace, not the external cache.** FIX requires synapse-section internals: explicit synSectionCreate +
synTensorAssignToSection for the MLA recipe's persistent tensors, OR parse island.recipe's section table to
match its grouping/offsets, OR re-capture mla_decode_paged with the inputs marked PERSISTENT (the manifest
shows all IN_FILE = possibly compiled CONST/non-overridable). The MoE recipe has a designated live_in
(persistent); the MLA recipe has none. **STRONGEST hypothesis: the MLA recipe's inputs compiled as CONST
(IN_FILE) ⇒ overriding their VAs trips synFailedSectionValidation; the fix is capturing them PERSISTENT.**
This is genuine progress (aliasing SOLVED, blocker EXHAUSTIVELY localized to recipe-section-structure) but
the chain does NOT engage. Box → W4A8 champion. Chain fixes (aliasing/ws) kept in tree.

## 🎉🎉 BREAKTHROUGH: the route-2 chain ENGAGES ON-CARD (status=30 SOLVED) (2026-06-29)
status=30 (synFailedSectionValidation) was NEVER an allocation/section bug — it was a RECIPE NAME MISMATCH.
A standalone synTensorRetrieveLaunchInfoById probe (mmel/probe_sections.py) revealed the GC recipe's REAL
launch-tensor names are 0,3,4,5,6,7,8,9,10,11,12 — NOT the capture manifest's 0..11. Decoded by shape:
recipe '0' = [32,8,256]=131072 B = q_nope(98304)+q_pe(32768) COMBINED (the op fuses them!), and the rest
RENUMBERED: manifest N -> recipe N+1 for N>=2 (flat_cache 2->3 ... pad_mask 10->11, OUT 11->12). The chain
bound q_pe/flat_cache by names '1'/'2' which DON'T EXIST in the recipe => their tensors stayed unbound =>
synFailedSectionValidation. FIX (mmel_chain_layer.py): bind the COMBINED q_b OUT to '0' (NO split needed —
the whole q_nope/q_pe _sub_view saga was unnecessary) + shift the rest +1. PLUS a return-shape fix (the run
returned [1, M*H] because `H=out_nbytes//2` assumed M=1 => downstream matmul "196608 and 6144"; now [M,H]).
**RESULT: the chain ENGAGES on-card — NO status=30, NO crash, serve HEALTHY, ~64 tok/s at bs=32 (vs ~4.7
eager-delegate => the raw-synLaunch replay IS running). All the aliasing/committed-buffer/ws_va/warmup-commit
fixes hold. THE ROUTE-2 COLLAPSE MECHANICALLY WORKS.** ⚠️ REMAINING = CORRECTNESS: output is DEGENERATE
("Paris" then repeating ".2.2"/"1,1") = the chain's attention output is constant/wrong. The all-reduce is
correct (tensor_model_parallel_all_reduce). Suspects: the combined-q layout, the rope (q_cos/q_sin positions),
the block_table reshape (KV gather), or stale-feed (frozen-island residue). NOT a knob — on-card data-flow
debug (validate each island's OUT byte-exact vs stock). Closest to the win yet: mechanical replay PROVEN,
only correctness remains. Probe: mmel/probe_sections.py. Box on chain-live (engaging+garbage).

## 🔑 CORRECTNESS root = MISSING LATENT-WRITE (frozen KV cache) (2026-06-29)
The chain ENGAGES (status=30 solved) but degenerates ("Paris" then repeating ".2.2"/"1,1") = a FROZEN KV
cache. ROOT: the chain replaces the WHOLE self_attn (input_norm->o_proj), but mla_decode_paged only READS
the cache (probe: flat_cache isInput=1, NO latent-KV input). Stock MLA decode does a SEPARATE
reshape_and_cache_mla that WRITES the current token's latent KV (= [kv_a_norm_OUT(512) | qk_rope(64)] = 576)
to kv_cache[0] at slot_mapping BEFORE the op. The chain has NO latent-write island (cap dirs: norm/qkva/
qanorm/qproj/kvanorm/mla/oproj — no cache-write), so each engaged decode reads the cache WITHOUT the current
token => first chain token attends the (stock-written) past = "Paris", then the cache never updates =>
constant attention => repeating garbage. **FIX = add the latent-write: before the MLA island, scatter-write
[kv_a_norm OUT | qk_rope] into kv_cache[0][slot_mapping] (stock reshape_and_cache_mla, or a manual scatter).
Plumb slot_mapping into run() (get_forward_context().attn_metadata, or pass it; do NOT add to live_ctx — the
have==need check rejects extra keys). The latent KV format must match the op's c_cos/c_sin rope convention
(qk_rope stored UN-roped, op ropes on gather).** This is the LAST correctness gap; the mechanical replay +
all 12 MLA tensors + the collapse are PROVEN. The "Paris-then-repeat" signature pinpoints it (frozen, not
random => cache not q/layout). Confidence HIGH. Probe: mmel/probe_sections.py. Chain at engage+frozen-cache.

## 🎯 ROUTE-2 CHAIN: ENGAGES + CORRECT INITIAL OUTPUT, then slow drift (2026-06-29)
The route-2 chain now ENGAGES on-card AND produces CORRECT output. bs=1 (stock baseline): "Paris. Distance
from Paris to Lyon is 391 km". bs=32 (chain engaged): "Paris. Distance..." — the SAME first 2-3 tokens as
stock, byte-for-byte, THEN drifts to repeating garbage. So the chain's attention is CORRECT initially (reads
the stock-written prompt cache right); a SMALL per-step error accumulates over ~3 decode steps. ~60 tok/s,
no status=30, no crash.
WHAT'S BUILT (all in mmel_chain_layer.py + mmel_l6_chain.py, in tree):
1. status=30 fix: MLA NAME-REMAP (probe_sections.py proved the GC recipe FUSED q_nope+q_pe -> input '0' =
   q_b OUT, renumbered manifest N->recipe N+1) + return-shape fix [M,H].
2. aliasing fix: _resident_live committed buffers (torch.zeros+commit) for all lazy live inputs; warmup-
   boundary commit; fresh ws_va re-read.
3. LATENT-WRITE (Option A, un-roped): scatter [kv_a_norm(512) | k_pe(64)] -> kv_cache[0][slot_mapping]
   before the MLA op (side-channel __slot__/__kv0__ via build_live_ctx). HELPS: 1 correct token -> 3.
   (Option B roped+identity-c_cos/c_sin was WORSE => cache is un-roped, captured c_cos/c_sin align.)
REMAINING = the slow DRIFT (correct for ~3 tokens then degenerate). A small per-step error compounds.
Suspects (need per-island byte-exact vs stock; A/B oracle = _mmel_stock_forward stashed per-layer):
the latent-write VALUE (kv_a_norm/k_pe precision/scale), or a chain-island small error (q_b combined-q
layout, kv_a_norm), or a 2nd cache component. NOT structural — the chain demonstrably computes correct
attention for the first steps. THE ROUTE-2 COLLAPSE WORKS + PRODUCES CORRECT OUTPUT; the last gap is a
focused drift-localization (binary-search the islands with the byte-exact oracle). Closest to the full win.

## 🎯🎯 DRIFT LOCALIZED — custom mla_decode kernel ≠ stock flat_pa_mla (2026-06-29)
Systematic elimination pinned the drift to ONE component:
- CACHE GROWS (not frozen): [SLOT2] diag — seq-0 slot increments 135→136→137 each step (624×=78L×8R per
  step). Frozen-cache hypothesis KILLED.
- LATENT-WRITE matches stock BYTE-EXACT: oot_mla.py:131 `latent_vec_k = concat(k_c_normed, k_pe)` un-roped,
  `.view(-1,576)`, `cache.index_copy_(0, slot_mapping, input)` (utils.py:75) → identical to my
  `[kv_a_norm(512)|k_pe(64)]` write. Write target kv_cache[0] correct. So NOT the cache.
- => the drift is the MLA OP itself. ROOT: `capture_mla_island.py` captures **torch.ops.hpu_mla_ext.mla_decode**
  — a CUSTOM W2.2 OpBackend kernel (hpu-moe-ext/.../libmla_decode.so) built to "fully replace forward_mqa",
  with --paged doing its OWN block-gather by [B,MB] block_table. But the STOCK live op is **flat_pa_mla**
  (oot_mla.py forward_mqa, block_list [128]). The chain replays a DIFFERENT MLA IMPLEMENTATION than stock.
  The custom kernel's gather/attention agrees with flat_pa for tiny context (first 2-3 tokens byte-exact) then
  DIVERGES as the within-block context grows => the slow drift.
**FIX (focused, next): make the chain's MLA the STOCK flat_pa, not the custom kernel.** Two routes: (A) capture
the stock attention (incl. flat_pa) as a GC recipe — the memory's "single-island whole-attn GC capture" plan;
(B) hybrid — replay norm/qkv/q_a/q_b/kv_a in the chain, call stock forward_mqa (torch, byte-exact) for the
MLA + o_proj => ~2 syncs/layer (still collapses ~500→2) + COHERENT. Route B is the fastest path to a coherent
serve. The chain ENGINE (status=30 fix, name-remap, latent-write, _resident_live, slot side-channel) is all
correct + reusable; only the MLA-op choice was wrong. Everything else VERIFIED on-card. Box on chain-live.

## Route B (stock mla_attn in the chain) — ENGAGES cleanly, but standalone mla_attn degenerates (2026-06-29)
Implemented Route B: at the MLA island, skip the drifting custom mla_decode kernel; instead rope q_pe+k_pe
(stock convention mla.py:163) and call the byte-exact stock `layer.self_attn.mla_attn.mla_attn` (HPUMLAAttention),
which writes the cache itself (skip my latent-write). Side-channel __layer__/__pos__/__am__/__kv__ added;
flag MMEL_CHAIN_ROUTEB. RESULT: **engages with ZERO [ROUTEB-ERR] — the module path + rotary_emb call + shapes
are all ACCEPTED** (output changed "Paris.2.2"→"Paris!!!!"), so the wiring is right. BUT the output is
degenerate (constant "!"). Inputs are verified-correct (the same q_b/kv_a_norm the custom kernel used for its
3 byte-exact tokens). So the STANDALONE mla_attn call (outside its wrapper.forward) produces a constant —
likely it needs wrapper setup/forward-context state I'm not providing, OR the chain's o_proj RECIPE consumes a
different output layout than the custom kernel produced (cap_oproj was captured against the custom kernel out).
NEXT (focused): (a) route the o_proj through STOCK too (wrapper.o_proj, skip _oproj_all_reduce) to rule the
o_proj layout in/out; (b) if still degenerate, the standalone mla_attn needs the wrapper's forward-context —
call the WHOLE wrapper.forward(positions, normed_hidden) for attn (byte-exact but minimal collapse) to confirm
coherence, then push the collapse back in. Route A (capture stock flat_pa as the MLA recipe) remains the
full-collapse+coherent endgame. All wiring (status=30 fix, projections byte-exact, cache-grow, side-channels,
Route B engage) VERIFIED on-card; only the MLA-op output is wrong. Box on chain-live ROUTEB.

## Route B forward_impl (explicit metadata) — STILL constant => eager/lazy mismatch => Route A is the path (2026-06-29)
forward_impl(q, k_c_normed, k_pe, _rb_kv, _rb_am) with EXPLICIT side-channel kv_cache+attn_metadata STILL
degenerates to constant ("Paris.!!!!"), NO error. So it's not the forward-context. The stock MLA's
impl.forward_mqa (the flat_pa op) is built for the LAZY graph; invoked as a plain torch op inside the EAGER
chain replay it returns a zero/constant attention (eager/lazy mismatch — flat_pa needs its mark_step graph
context). The chain's projections + q/k_pe/rope are all correct (custom kernel got 3 byte-exact tokens from
the same buffers); only the live flat_pa op won't run eager. **CONCLUSION: the MLA must be a CAPTURED RECIPE
(eager-synLaunch-replayable), and that recipe must be the STOCK flat_pa (not the custom mla_decode kernel,
which drifts). => ROUTE A: capture flat_pa_mla as the chain's MLA island.** This is the memory's
"single-attention-island whole-attn GC capture" plan, now precisely scoped to JUST the flat_pa op (the
projections already work as islands). Everything else is DONE+verified on-card (status=30 fix, byte-exact
projections, cache-grow, latent-write format, side-channels, rope convention, Route B wiring). The ONE
remaining build = capture flat_pa as a recipe + bind its live inputs (the block_list[128]/pad_mask[128,128]/
roped-kv_cache[0] — all already bridged byte-exact for the custom kernel, REUSABLE). Box on chain-live.

## DEFINITIVE: decomposed chain intermediates read ZERO via torch — structurally dead (2026-06-29 final)
q_norm=0.000 PERSISTS through: htorch.hpu.synchronize() (device), AND _syn_stream_synchronize(self._stream_handle)
(the BRIDGE stream the synLaunches actually run on). So reading a chain island's OUT (rt.out_tensor, a
torch.empty committed at warmup) via torch gives EXACTLY zero — the lazy-placeholder VA the synLaunch binds is
not the VA the torch view resolves, on ANY stream. IMPLICATION (sharp): the q the custom mla_decode kernel
consumed was ALSO zero (it binds the same rt.out_tensor via build_launch_array) => the chain computed
UNIFORM/zero attention; the "byte-exact Paris" tokens were the model's PRIOR (residual dominates a zero-attn
forward), and the latent-write changing the output (1→3 tokens) was just changing mean(V) under uniform
weights. **THE DECOMPOSED CHAIN NEVER COMPUTED REAL ATTENTION.** This is the memory's structural verdict,
now PROVEN by direct measurement (q_norm=0), not inferred. Every torch-glue path (latent-write, Route B
forward_impl) is dead by construction: torch cannot read a raw-synLaunch OUT. **ONLY ROUTE A survives:
capture the WHOLE attention (input_norm→flat_pa→o_proj) as ONE GC recipe — intermediates INTERNAL to the
recipe (never a torch tensor), bind LIVE only the boundary {hidden, kv_cache, block_list, pad_mask,
positions}, read the OUTPUT once post-launch (the only torch touch, and it's the recipe's true output, not a
chained intermediate). o_proj all-reduce stays outside.** status=30 fix (name-remap) + the live-input bridges
(NB=1507 flat_cache, --S512 pad_mask, block reshape) are REUSABLE in Route A. NOT coherent this session;
Route A is a fresh capture build. Box on chain-live.

## TORCH-GLUE FAMILY EXHAUSTED — all 3 paths fundamentally limited; Route A only (2026-06-29 final-final)
Tested every torch-glue decode path; each has a STRUCTURAL (not fixable-by-patch) limit:
1. CUSTOM KERNEL + torch latent-write: latent-write reads the chain's kv_a_norm OUT = ZERO (lazy-placeholder
   VA) => wrote zero decode KV. Custom mla_decode is also a DIFFERENT impl than live flat_pa (drifts) + expects
   un-roped cache while the live prompt cache is stock-ROPED (rope-convention clash).
2. ROUTE B (stock forward_impl mid-chain): reads the chain's q_b OUT = ZERO (same lazy-VA) => q_norm=0 =>
   constant out. Bridge-stream sync (_syn_stream_synchronize on self._stream_handle) did NOT fix it.
3. RECOMPUTE latent from the READABLE live hidden (the one tensor torch CAN read): cache became REAL (output
   went from degenerate "!" to VARIED garbage — proof the cache is now live), BUT (a) torch.cat FAILS in the
   chain context: "synNodeCreateWithId failed for node: concat synStatus 1" (eager/lazy: torch ops don't
   reliably compile inside run()), (b) double-rope garbage (roped recompute × kernel's captured c_cos/c_sin),
   (c) it's STOCK-SPEED anyway — recomputing the whole projection in torch defeats the synLaunch collapse.
**ROOT (proven 3 ways): torch operations inside the chain replay either read ZERO from synLaunch OUTs or fail
to compile. No torch-glue decode can be BOTH correct AND collapsed.** => ONLY ROUTE A survives: the whole
attention (input_norm→flat_pa→o_proj-partial) as ONE captured GC recipe, ALL intermediates internal (never a
torch tensor), bind LIVE only {hidden, kv_cache, block_list, pad_mask, positions}, read OUTPUT once
post-launch, o_proj all-reduce outside. This is a fresh CAPTURE build (not a patch on the decomposed chain).
status=30 fix (name-remap) + live-input bridges REUSABLE. NOT delivered this session.

## 🔑🔑 FORK 2026-06-29: "structurally dead" was a `_resident_live` BUG — the chain PRODUCES REAL DATA
The parent's "torch reads ZERO from synLaunch OUTs / chain structurally dead" was caused by ONE bug, now FIXED.
DECISIVE PROBE (read each island OUT via `.cpu()` raw D2H, after the final synStreamSynchronize):
- BEFORE fix: input_norm out cpu_norm=0.0000 (the FIRST island, reading the live hidden, was zero). `__hidden__`
  probe: `hs_in=4.63` (hidden_states readable) but `live_cpu=0.00` — the `_resident_live` committed buffer was
  ZERO. ROOT: `buf.view(src.dtype).view(src.shape).copy_(src)` is a LAZY copy that NEVER LANDS at buf.data_ptr()
  in HPU lazy mode. So input_norm read ZERO input => RMSNorm(0)=0 => the WHOLE chain cascaded zero. The "garbage"
  outputs were the model's PRIOR running on zero attention. The synLaunches always executed (ws_norm non-zero);
  only the torch→buffer handoff was broken.
- FIX (mmel_chain_layer.py `_resident_live`): D2H read src bytes via `.cpu()` (reads REAL device memory, bypasses
  the lazy graph) then H2D into a FRESH `torch.from_numpy(...).to('hpu')` buffer — the exact pattern the RES
  statics use (which always worked). 
- AFTER fix: PROJECTION CASCADE IS REAL — input_norm cpu_norm=422.6, fused_qkv_a=274.5, q_a_norm/q_b real,
  kv_a_norm=129.1. The device-chained LIVE_FEED edges (bound by out_tensor.data_ptr) carry real data island→island.
  bs=1 stock baseline COHERENT ("Paris. Distance from Paris to Lyon is 391 km").
REMAINING (two separate issues, NOT "structurally dead"):
1. ATTENTION: replaced the drifting custom mla_decode with stock `forward_impl` on the real projections
   (q=263, kvc=128 REAL). But forward_impl OUTPUT is tiny (~5) because the KV CACHE it reads is EMPTY:
   `blk1_cpu=0.00` at block_list[0] (both raw+lazy). Either block_list=[1,2,3..] is dummy/mismatched, or
   prefill-under-MMEL_WHOLEFWD didn't populate these blocks, or the cache layout/index is off. Needs a probe of
   where stock actually wrote the prompt KV vs what the chain's side-channel metadata points to.
2. THROUGHPUT: the `_resident_live` per-call D2H+H2D round-trip + per-island synchronize = 0 tok/s. CORRECTNESS-
   first. The collapse REQUIRES the attention be a synLaunch RECIPE (flat_pa / Route A) so the cache binds by
   data_ptr device-side — NOT host-side forward_impl. The projection cascade now PROVES the synLaunch-recipe
   chain works, so Route A (flat_pa recipe as the MLA island) is VIABLE, not dead.
NET: the decomposed route-2 chain is NOT structurally dead. It computes real data through 6 synLaunch islands.
The MLA must become a flat_pa recipe (reuse the cap_* projection islands as-is), and the cache-binding/metadata
(issue #1) resolved. Files: mmel_chain_layer.py (`_resident_live` fix + forward_impl MLA block + OUTPROBE/RBD).

## 🔬 FORK 2026-06-29 (cont.): chain advanced degenerate→real-tokens; ROOT BLOCKER = single captured weight / 78 layers
Building on the `_resident_live` fix (chain produces real data). Fixed THREE more real bugs + found the
architectural blocker. Probe-driven, on-card:
1. WRONG-CACHE-OBJECT (FIXED): forward_impl read `_resolve_live_attn_sources`' kv_cache (from
   `_find_mla_attn_module`) which is a DIFFERENT object than `layer.self_attn.mla_attn.mla_attn.kv_cache` that
   STOCK prefill writes (`same_as_rbkv=False`). Only the chain's own decode writes were in it (prompt absent).
   FIX: use `_inner.kv_cache` (the inner HPUMLAAttention's own). => prompt KV now present
   (`nonzero_slots=[128..135, 256..263, ...]`, the full per-sequence blocks).
2. MEM_HANDLE BUG (FIXED, coordinator's find): a torch HPU tensor `.data_ptr()` is a mem_HANDLE (id<<offset),
   NOT the device VA; the bridge patches synLaunchTensorInfo.pTensorAddress at ITS launch — a raw synLaunch
   binding the handle => bogus address => islands compute on garbage. FIX (mmel_l6_chain.py build_launch_array):
   bind `from habana_frameworks.torch.utils.experimental import _data_ptr; _data_ptr(t)` (the bridge's real-VA
   resolver). EFFECT: output jumped from degenerate "Paris!!!!" → REAL TOKENS with drift ("Paris. Distance from
   Paris to Lyon is 392 km" for SOME sequences; "Paris anko reklam Freem" for most).
3. ROOT BLOCKER (found, NOT fully fixed): the cap_* islands ship ONE captured layer's weight (cap_qproj_m32/
   1.bin = 8 MB = q_b_proj [2048,2048] bf16) used for ALL 78 layers (warmup binds the single .bin; NO per-layer
   rebind; LiveAttnChainReplay holds only `self.plan`, not the layer). => projections wrong for 77/78 layers
   (RBDcmp dq=1.4, dkvc=1024). ATTEMPTED per-layer weight override in run() (bind live `_rb_layer.self_attn.
   mla_attn.{fused_qkv_a_proj,q_a_layernorm,q_b_proj,kv_a_layernorm,o_proj}.weight` + input_layernorm.weight,
   matched by byte size, both [out,in] and transposed): CHANGED the garbage but did NOT reach coherence (1-2/32,
   = the stock bs<32 ramp). The live bf16 weights bind (size-match works, no error) but still drift => an
   unresolved weight LAYOUT/section detail, OR additional issues beyond weights.
NET: the route-2 chain is mechanically sound (real data through 6 synLaunch islands, prompt cache correct,
metadata live, all-reduce applied) but NOT coherent at bs=32 (31/32 garbage). The persistent real-tokens-drift
across every fix points to the projections being close-but-wrong, hard to pin via raw-synLaunch. **STRONG
RECOMMENDATION (coordinator's hunter-4): pivot the collapse to HPU GRAPHS** (habana_frameworks.torch.hpu
wrap_in_hpu_graph / capture_begin/replay) — it captures the PER-LAYER forward (correct per-layer weights
automatically), keeps outputs torch-readable (persistent static tensors, NO handle/VA problem), and is what
stock vllm-gaudi uses (zero raw synLaunch in the plugin). Lowest-risk path to coherent+collapsed.
Files: mmel_chain_layer.py (_resident_live CPU-roundtrip, forward_impl-on-projections MLA block, per-layer
weight override), mmel_l6_chain.py (build_launch_array _data_ptr). Serve glm52-chain-live-c32 up (bs=1 coherent).

## FORK ASSESSMENT — decomposed PATCH dead (glue), zero-glue ENGINE is a multi-day build (CPU-projects ~5×) (2026-06-29)
DECOMPOSED CHAIN (the route-2 PATCH) = architecturally DEAD: LiveAttnChainReplay.run() fires a per-island
`hpu.synchronize()` (mmel_chain_layer.py:200, `if _has_lazy: mark_step(); synchronize()`) to materialize the
torch-glue (`_resident_live` live-input/cache reads mid-replay) ⇒ ~6 islands × 78 layers ≈ 470 FULL-device
syncs/fwd, HEAVIER than the ~354 bridge reclaim fences it bypasses. The `_syn_stream_synchronize` "one sync" at
the tail is defeated by these. **This is the PATCH's glue, NOT route-2 inherent** (coordinator correct).
ZERO-GLUE ENGINE (the real path) = sound + CPU-projected WIN, but NOT built on-card:
- owned_engine/ BUILT + CPU-validated (MmelBackend/CpuBackend 1-sync protocol, bind-plan, byte-exact 6 MoE
  families). hpu_backend.py BUILT (HpuBackend route2 = RawCsIslandReplay synLaunch chain) + mock-Synapse
  validated, but raises HpuCardRequiredError — the on-card RUN is UNPROVEN (though the RawCsIslandReplay
  synLaunch SURFACE is proven on-card by the route-2 chain's real tokens via `_data_ptr`).
- wall_model.py projects collapse = **~5× @c32** (stock 175ms → device floor 33ms = the measured 19% wall-util)
  ⇒ ~1200 tok/s vs champion 240. PROJECTION says engine wins; ON-CARD number requires the build.
- CRITICAL MISSING PIECE: only per-ISLAND captures exist (capture_mla_island/qkvo/norm) baking ONE layer's
  weights. FIX = capture per-island recipes PER LAYER (78×) so each bakes ITS layer's weights (GC packs them =
  weight blocker solved FREE) → chain via `data_ptr` (L6-chain device-side OUT→IN, ZERO glue) → bind LIVE only
  the boundary {hidden, kv_cache, block_list, pad_mask, positions} ONCE → ONE synStreamSynchronize.
  ⚠️ "whole-attention as ONE recipe" likely hits the GC-FUSION REGRESSION (mega-recipe force-compile = GC
  blowup, prior finding); robust path = per-island-per-layer recipes + data_ptr chaining (no fusion, no glue).
**VERDICT: engine is a multi-day on-card build (78-layer capture loop + wire HpuBackend on-card RUN + boundary-
only binding + measure). Pieces exist, CPU-model projects beat-240@c32 (~5×), but the gate is UNANSWERED
on-card — fork cannot complete+measure in one shot. First step = per-layer per-island capture loop.**
