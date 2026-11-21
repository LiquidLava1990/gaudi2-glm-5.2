# STACK_COLLAPSE_MAP — every wait in the GLM-5.2 serve stack, ranked by collapsible tok/s

**Date 2026-06-21. CARD-FREE synthesis** of the existing trace
(`/mnt/data1/recipe_cache/glm52-b1/decode_prof/glm_decode.json`, 75 MB, 278 041 events,
31 decode steps), the `_src`/`mmel`/`csengine`/`hpu-moe-ext` source, and every prior
agent's report. **No card touched** (3 agents hold/use it). Every load-bearing number
below is either re-derived directly from the trace *in this pass* (marked ⟐) or pulled
from a prior on-card/co-timestamped measurement (cited). **Measure-don't-model:** three
plausible stories have already been refuted (see §REFUTED); this map only ranks waits with
a measured basis.

---

## 0. THE ONE FACT THAT RANKS EVERYTHING — single-stream is DEVICE-SERIAL, not host-bound

The decode step at bs=1 = **68.6–68.8 ms = 14.5 tok/s** (step-timer, all 8 ranks, n=1100;
`decisive_v2_results.txt`, `RUN_CHAIN.md` §STEP-6). The step splits as:

| Term | per-step | how measured | on critical path? |
|---|---:|---|---|
| **Device union-busy (real HW work)** | **14.72 ms** ⟐ | merged device-event intervals in the 17.48 ms HW window (this pass) | **YES — it IS the floor** |
| device intra-engine idle (gaps <32 µs) | 2.76 ms ⟐ | window span 17.48 − union 14.72 | tiny; GC already overlaps MME‖TPC |
| host `ExecuteCachedGraph` (455/step, single TID 707) | 55.9 ms sum ⟐ | the host lazy thread **BLOCKED on device completion** | the *symptom* (blocked-wait), not CPU work |
| host actual aten/Python work | ~3.8 ms | `cpu_op` real spans (RUN_CHAIN §STEP-6) | NO (decode adds ~0 net host CPU) |
| `synchronizeEvent` fences (554/step) | **248 ms overlapping-sum** ⟐ | **3.6× the 68.8 ms wall ⇒ they OVERLAP each other + compute** | **NO — off the critical path** |
| `hcclAllReduce` (152/step, separate PID 17091) | 3.1 ms ⟐ | the TP all-reduce wire time, on the HCCL progress thread | mostly NO (~0.5%) |

**The decisive discriminator (the tiebreak the trace alone cannot give):** live
co-timestamped host-CPU-vs-AIP on the stock serve (`decisive_v2_results.txt`):
server-IDLE host-CPU = **942%** (pure spin), sustained-DECODE host-CPU = **805%
(≈/< idle)**. **Decode adds ~0 net host CPU** ⇒ the 55.9 ms `ExecuteCachedGraph` is the
host thread *blocked on the device*, not launching. If it were host-launch-bound a thread
would peg *above* idle; it does the opposite. Three independent confirmations converge:
(1) this CPU contrast; (2) AIP 17% ≈ 14.7 ms device-union ÷ 68.8 ms = 21%; (3) the
standalone FED chain with **all host fences already deleted is still 61.5 ms = 16.3 tok/s**
(`RUN_CHAIN.md` §STEP-4), not the 25–28 ms a host-fence story predicts.

⇒ **For bs=1 single-stream, the wall is the 78-layer device-serial dependency chain whose
floor is 14.72 ms of real device work (TPC-bound int4 dequant). Every host-side collapse
lever recovers ~0** (the fences it deletes already overlap). The single-stream prize is
**(a) shrink the 14.72 ms device floor** and **(b) amortize the one serial step across more
accepted/parallel tokens (MTP tree-verify)**. The host-collapse levers are **concurrency**
levers — they pay off where the step has parallel work to hide behind.

Device-work breakdown inside the 14.72 ms floor (this pass ⟐): **TPC dequant is the long
pole** — ~25 TPC engines each ~11.5 ms busy (int4→bf16 `fused_kernel_*`, the dominant
overlapping-sum); MME/GEMM only 18.2 ms *overlapping-sum* across 5428 kernels ⇒ at bs=1 the
**MME is ~idle (1-row GEMM), 32× headroom**; gather_fwd_i32 60/step; DMA 1.7 ms. This is
why MTP/tree-verify is "free on the device" up to K≈32 (it fills the idle MME under the
fixed dequant read).

---

## 1. THE COLLAPSE MAP — every layer → wait → lever → recovery → status

Recovery is split **SS** (single-stream bs=1) and **CONC** (aggregate throughput at the
concurrency knee). "✗0" = measured/proven to recover ~0 in that regime. Ranked within each
regime in §2.

| # | Layer | The wait (ms/step, source) | Collapse lever (engine) | SS recovery | CONC recovery | Status |
|---|---|---|---|---|---|---|
| **1** | **Host serve loop** (scheduler, sampling/argmax, detok/stream, per-step Python) | actual host aten ~3.8 ms; **idle-spin 942% host-CPU even at 0 requests** (HCCL-lazy + async-sched poll) ⟐ | the spin is *idle poll*, not decode work → **async-scheduling** overlaps prep_N+1/sample/output behind fwd_N; fold sampler into the captured graph | **✗0** (decode adds ~0 net host CPU — proven) | **MED** (fixed host cost amortized+hidden as batch grows; `--async-scheduling` in every champion config) | host loop = **designed** (`conc_async_overlap.py`); spin-is-idle = **measured** |
| **2** | **Recipe submission + host fences** | 455 `ExecuteCachedGraph`/step (55.9 ms blocked-sum); **554 `synchronizeEvent`/step = 248 ms OVERLAPPING-sum** ⟐ | csengine route-2 in-order stream → **1 host fence/step** (chain the GC recipes; W1/STEP-1..5 proven) | **✗0** (fences already overlap — L6 profile + FED-chain-61.5ms both confirm) | **HIGH** (at bs256 the step is 263 ms vs ≥116 ms device ⇒ device only ~44% util ⇒ fences/launch eat >half the *concurrency* step) | fence-deletion **BUILT+PROVEN** (1 fence for 7-island layer, byte-exact); SS wire-in **= dead**, CONC wire-in **= untested headroom** |
| **3** | **Device command-processor dispatch** | `enqueueWithExternalEventsExt` **30.5 µs each × 386/step = 11.78 ms overlapping-sum** ⟐ (NOT 83 µs × 471 = 39 ms) | fewer/fatter recipes (L3 fusion) → fewer enqueues; on-device chain hides them | **✗0** (the a55aa646 "83µs serial" is **over-counted** — enqueues overlap the GC thread; the 30.5µs dispatch is not a serial SS wall) | **LOW-MED** (composes with #2/#7 to cut the per-recipe host cost at batch) | **measured this pass** — the per-recipe device-dispatch is NOT the wall |
| **4** | **Intra-recipe kernel scheduling** (MME/TPC/DMA overlap) | device intra-engine idle **2.76 ms/step** (gaps all <32 µs) ⟐ | issue experts to parallel engines yourself | **✗ ~2.76 ms only** (GC **already** overlaps: MME‖TPC, MME 18.2 vs TPC ~11.5×25 already unioned to 14.72) | ✗ (same — GC already does it) | **GC already collapsed this** — do NOT build a custom multi-engine scheduler (idle-analysis Lever-4, confirmed ⟐) |
| **5** | **Memory** (int4 read, KV r/w, scale/zp) | int4 dequant **MBU 0.70–0.73 read+write**; native GEMM read **MBU 0.76–0.91** ⟐(MBU_DESIGN §8) | MBU tiling / K-major re-pack | **✗0 / NEGATIVE** (re-pack measured **x0.74 = 25% SLOWER**; reads already near-band; the "29% floor" was a `.sum()`+SRAM artifact) | ✗0 (same near-band) | **MBU tiling FALSIFIED on-card** — the int4 read is NOT the SS bottleneck (drop it) |
| **6** | **Collectives** (TP all-reduce ×2/layer + EP gather/scatter) | `hcclAllReduce` **3.1 ms/step, 152/step**, separate PID ⟐; the per-AR `mark_step` barrier | W7 on-device SOB/monitor gates AR completion (KEEP HCCL, delete the host barrier); fuse 3 dispatch all_gathers→1 | **~0.5% ceiling** (wire time is 3.1 ms; bound recoverable) | **MED** (the AR *fences* + the 3→1 gather fuse are the win; smooths latency-under-load, MMEL-coupled) | `HL_CS_FLAGS_COLLECTIVE_WAIT` = **DEAD on G2** (`-EINVAL` stub, `gaudi2.c:12139`); the supported plain-WAIT-on-collective-SOB path = **designed, mechanism-proven** (PART-B), on-card-untested |
| **7** | **Serial dependencies** (78-layer chain + intra-layer norm→attn→moe) | the **whole 14.72 ms device floor is paid serially** layer-by-layer at bs=1 ⟐ | nothing — layer N+1 RAW-depends on layer N's output; **truly serial at bs=1** | **IRREDUCIBLE at bs=1** (proven below) | **N/A** (amortizes to ~0 across a batch — the batch breaks the serial dep) | **PROVEN irreducible for SS**; the *only* SS escapes are #8 (fill the step) or #11 (amortize the step) |
| **8** | **Compute utilization** (1-token GEMM underutil) | MME ~idle at bs=1 (18.2 ms overlap-sum, mostly hidden), **32× headroom to K≈32** ⟐ | **MTP/tree-verify** (K candidate tokens in ONE forward) OR real batch fills the MME | **HIGH — the SS lever** (K≤4 free on device; rides #11) | **HIGH** (this IS concurrency — bs32–64 saturates the device, roofline ~1700–2200) | device-side **proven free** (idle-analysis K-table); blocked by the verify-forward path (#11) |
| **9** | **Sync** (fences/SOB/monitor, synchronizeEvent) | subsumed by #2; `eventRecord` 558/step (0.98 ms), `streamWaitEvent` 311/step (0.40 ms) ⟐ | on-device SOB/monitor (W1 PART-B) | **✗0** (these are the GC-thread-drained events of #2 — overlap) | (rolls into #2) | same verdict as #2 |
| **10** | **Warmup / recompile / bucketing** | SKIP_WARMUP bucket-recompile → client tok/s variance 3–14 (the ENGINE cadence 14.5 is bucket-stable) ⟐(decisive_results) | pre-register decode buckets / persist recipe cache (already cached on the timed serve) | **✗0 steady-state** (a cold-start/TTFT tax, not the steady decode wall) | **✗0 steady-state** (one-time per bucket) | not a steady-state wait; **a TTFT/first-token concern only** (recipes already cached) |
| **11** | **MTP / spec path** (the 4-forward serial drafts) | stock spec cycle ~141 ms for 2.26 tokens (serial drafts each pay the full step); int4-bs>1 verify fix → **gap 196→137 ms, 15.3 tok/s** (`glm52-single-stream-rootcause`) | **parallel TREE-verify** (verify K in ONE bs=K forward, not K serial) × higher-accept head | **HIGH — THE SS lever** (15.3 banked; head is the multiplier: accept 5≈36, 6≈44 tok/s) | **MED** (async+spec was DEAD at conc — per-stream 3.35<5; fp8 route-b is the conc lever instead) | bs>1 verify fix **BUILT** (needs the `_co` offset-clone, `BATCHED_MOE_FIX §5`); tree-verify+head = **untested headroom**; EAGLE-3 head **in training** |
| **12** | **KV / paging** (gather, cache mgmt) | gather_fwd_i32 **60/step, 2.0 ms** ⟐ (inside the device floor, the paged latent gather) | fp8 latent-KV (halve bytes) — a **context** play; gather is already 1 node in `mla_decode_paged` | **✗0 speed** (gather is 2 ms of the 14.7 device floor; fp8-KV is memory/context not speed) | **✗0 speed / context-only** (buys 2–4× context, relNorm floor 1.9e-2) | fp8-KV = **designed + CPU-oracle**; explicitly a memory play, gated on a HBM-KV-bound run |

---

## 2. RANKED COLLAPSE PLAN — by total tok/s impact, with build order

### A. SINGLE-STREAM (off 14.5 tok/s) — the device floor is the wall

| Rank | Lever | Mechanism | Recovery (honest) | Status / build order |
|---|---|---|---:|---|
| **SS-1** | **MTP parallel TREE-verify × higher-accept head** (#8 × #11) | verify K candidate tokens in ONE bs=K forward (fills the free MME under the fixed dequant read); accept-len multiplies tok/s for ~the same device floor | **15.3 banked → ~36–44** at accept 5–6 (tree_verify_estimate: CENTRAL knee ~30–38) | **build now.** bs>1 verify (`_co` clone, done-ish) → tree-verify in one forward → EAGLE-3 head (training). The ONE real SS path. |
| **SS-2** | **Shrink the device floor: cheaper per-expert kernel** (#8 floor) | the 14.72 ms is TPC-dequant-bound; a faster int4 dequant (or `bias_fused_weights` swiglu on a lazy image) cuts the floor toward ~8–10 ms | floor 14.7→~9 ⇒ ceiling lifts ~1.5×, **stacks under SS-1** | **after SS-1.** int4→fp8 DIRECT dequant (bf16-ban-clean) or the lazy-image fused swiglu; NOT a dispatch trick. |
| **SS-3** | (everything else) | host-loop / fences / dispatch / MBU / collectives / KV | **~0 each at bs=1** (all proven/measured above) | **do NOT build for SS.** Banked as concurrency levers. |

**Honest SS stacked ceiling:** 14.5 → **~36–44 tok/s** (SS-1 alone, head-accept dependent;
the autonomous-run 40 target sits at accept ≈ 5.5) → **~50–60** if SS-2 also lands (floor
shrink × accept). The fence-deletion / dispatch / MBU / intra-graph / collective levers add
**~0** to single-stream — this is triple-confirmed (decisive CPU contrast + FED-chain-61.5ms
+ AIP-21%) and is the corrected diagnosis vs the original "delete the fence wall → 35–45".

### B. CONCURRENCY (off ~972 tok/s @ bs256) — the host/launch wall IS live here

At bs256 the step is 263 ms but the device needs only ≥116 ms ⇒ **device ~44% utilized ⇒
the host fence/launch/collective wall eats >half the concurrency step** (idle-analysis §4,
arithmetic-consistent with the 972 number). So the host-collapse levers that are dead for SS
are **alive for concurrency:**

| Rank | Lever | Mechanism | Recovery (honest) | Status |
|---|---|---|---:|---|
| **C-1** | **on-the-fly int4→fp8 dequant (route-b)** | removes the per-token nibble-unpack serialization; native fp8 MME at ~2×; `max-num-seqs` becomes a live lever again | **3.6–5×** (M3-PROVEN: 39.9/63.4/90 @ c10/30/50 vs int4 10.6/17.4/17.6) — the one measured multiplier on this stack | **designed + fnuz-oracle** (`conc_fp8_dequant.py`); on-card sweep queued; HBM soft-spot (on-the-fly fits, fp8-resident OOMs) |
| **C-2** | **MMEL fence-deletion at concurrency** (#2 wired for bs>1) | the 554 fences/step are off the SS path but **on the concurrency path** (44% util); the device-replayed CB collapses them where there's parallel work to expose | **~2×** (design estimate; the 263→~140 ms half-step) — **untested headroom** | fence-deletion **proven**; the **bs>1 / MTP-verify wire-in is where it pays** (L6 §8 flags exactly this regime) |
| **C-3** | **async scheduling** (#1) | overlap prep_N+1 / sample / output-copy behind fwd_N; fixed host cost hidden as batch grows | **additive** on C-1 (in every qwen champion config; destabilizes c100/200 — find the stable knee) | wired knob (`--async-scheduling`, `HPU_ASYNC_REPLAY`); guard: async+spec asserted-off on stock |
| **C-4** | **EP gather fuse + collective fence-delete** (#6) | 3 sequential `all_gather`→1; on-device AR-completion SOB (KEEP HCCL) | **small** (collective wire = 0.5%; the win is the **fence count** drop, MMEL-coupled) | fused-gather designed; on-device-AR mechanism-proven, COLLECTIVE_WAIT dead → plain-WAIT path |
| **C-5** | **batched-MoE read amortization** (routed-K) | each activated expert read once/step | **✗0 at c≥16** (32 local experts/rank saturate the union by bs≈16; stock already reads per-step) — **small-batch/verify only** | **CPU-validated**; correctness fix (kills relNorm-1e11), not a c256 multiplier |

**Honest CONC stacked ceiling:** 972 → **~130–180 agg** (C-1 route-b 3.6–5× × async, the
`fp8-push-concurrency` ceiling) → stacking C-2 fence-deletion (the separate ~2×) → toward
the **~1700–2200 device roofline @ bs32–64** (compute-bound plateau; realistic 60–80%
efficiency = ~1300–1800). **Hard gate: fabric.** A flapping port-10/socket-0 link caps any
8-way collective at ~11–27 tok/s regardless (memory `gaudi-fabric-defect-rma`); the
concurrency sweep MUST run on a clean-idle box and log local_faults/toggles Δ.

---

## 3. WHERE EACH LAYER STANDS (the three honest buckets)

**ALREADY COLLAPSED (do not rebuild):**
- **#4 intra-graph engine parallelism** — GC already overlaps MME‖TPC (union 14.72 ms vs
  serialized 17.7 ms; intra-idle only 2.76 ms ⟐). The prompt's headline hypothesis; SMALL.
- **#5 memory/MBU** — int4 read already near-band (0.70–0.91 ⟐); the K-major re-pack is a
  25% *regression* on-card. FALSIFIED.
- **#3 device-dispatch** — 30.5 µs/enqueue, overlapping; the "83 µs × 471 serial" is
  over-counted ⟐. Not a wall.
- **#2/#9 host fences at bs=1** — already overlap (248 ms sum vs 68.8 ms wall ⟐); deleting
  them recovers ~0 for SS (the FED chain is BUILT and byte-exact, but profile-proven ~0-SS).

**UNTESTED HEADROOM (build + measure — the real plan):**
- **SS-1 MTP tree-verify × head** (#8×#11) — the single-stream path to 40+.
- **C-1 route-b fp8** — the concurrency 3.6–5× (M3-proven elsewhere, not yet on GLM here).
- **C-2 fence-deletion wired at bs>1/verify** — the concurrency ~2× the FED chain unlocks
  where parallel work exists (the regime the L6 seam is correct for).
- **C-4 on-device collective sequencing** — mechanism-proven (PART-B), on-card-untested.
- **SS-2 device-floor shrink** (fp8/lazy-swiglu dequant) — stacks under SS-1.

**GENUINELY IRREDUCIBLE (proven, not assumed):**
- **#7 the 78-layer serial chain at bs=1.** Proof: (a) layer N+1's RMSNorm RAW-depends on
  layer N's residual output — a true data dependency, nothing to overlap at batch=1; (b) the
  device floor is 14.72 ms of *real* work (union-busy ⟐), and the FED chain with **all host
  overhead deleted is still 61.5 ms** (`RUN_CHAIN §STEP-4`) ⇒ the residual is device-serial,
  not removable host time; (c) AIP 21% = device busy ~its whole serial window. The ONLY ways
  past it are to *fill* the serial step (more tokens/forward, #8) or *amortize* it (tree
  accept, #11) — both are SS-1, not a collapse of the dependency itself. At concurrency the
  batch breaks the serial dep (it amortizes to ~0), which is why concurrency is the other axis.
- **#6 collective wire time** — 3.1 ms/step is HCCL on the NIC; we keep HCCL (porting it is
  forbidden + would re-derive topology). Only its *host barrier* is collapsible (CONC win).
- **The 14.72 ms device floor's read component** — int4 weights are HBM-resident and read
  near-band; the read happens *during* compute (no prefetch win — STEP-5 proved D2D prefetch
  is copy-bound noise for resident weights). Only a cheaper *kernel* (SS-2) shrinks it.

---

## REFUTED stories (3 down — do not resurrect without a new measurement)

1. **"Delete the host fence wall → 35–45 tok/s single-stream"** (idle-analysis Lever-1).
   FALSIFIED by the live host-CPU contrast (decode CPU ≈/< idle) + the fence-free FED chain
   still at 61.5 ms. The 248 ms fence-sum overlaps; it is not serial host time.
2. **"int4 read is at 29% of peak → MBU tiling = 3.1×"** (MBU_DESIGN hypothesis).
   FALSIFIED on-card: reads are 0.70–0.91 MBU (near-band); the re-pack is x0.74 (slower).
   The 0.27 was a `.sum()`-reduce + SRAM-residency artifact.
3. **"Read amortization unlocks ~10× at bs256"** (batched-MoE brief premise). FALSIFIED:
   GLM's 32 local experts/rank saturate the union by bs≈16 and the stock op already reads
   per-step; the win is small-batch/verify only. (Bonus: the a55aa646 "83µs×471=39ms
   device-dispatch serial wall" is over-counted ⟐ — enqueues are 30.5µs and overlap.)

**The standing rule this enforces:** do not declare a speed win until measured on-card;
a count dropping (fences, dispatches) is NOT a tok/s win if the dropped thing overlaps.

---

## Grounding (every number traces here)
- Trace re-derived **this pass** (⟐): `/mnt/data1/recipe_cache/glm52-b1/decode_prof/glm_decode.json`
  — device window 17.48 ms / union-busy 14.72 ms / intra-idle 2.76 ms; per-step 455 ECG,
  554 synchronizeEvent (248 ms sum), 386 enqueue (30.5 µs ea), 152 hcclAllReduce, 60
  gather_fwd_i32, 174 GEMM; TPC ~11.5 ms × ~25 engines, MME/GEMM 18.2 ms overlap-sum.
- Live discriminator: `decisive_v2_results.txt`, `decisive_results.txt` (IDLE 942% vs DECODE
  805% host-CPU; AIP 17–19%; gap_med 68.5 ms).
- FED chain (fence-deletion BUILT+byte-exact, SS ~0): `RUN_CHAIN.md` STEP-1..6 (61.5 ms with
  fences deleted; 1 fence/7-island layer; L6 profile verdict).
- MBU falsified: `MBU_DESIGN.md` §8 / `mbu_v4_forced.json`.
- Batched-MoE: `BATCHED_MOE_FIX.md` (union saturation, `_co` fix, small-batch-only).
- Collectives: `COLLECTIVE_SEQ_DESIGN.md` (COLLECTIVE_WAIT `-EINVAL` stub, plain-WAIT path).
- Concurrency / route-b: `concurrency_design.md` (M3 39.9/63.4/90; async guard; EP gather fuse).
- MTP / head: `tree_verify_estimate.py` (accept→tok/s), `glm52-single-stream-rootcause`
  (15.3 banked, 137 ms verify), `head_factory/`.
- L6 seam: `L6_WIREIN_DESIGN.md` §8 (do-not-wire-for-SS; correct-for-bs>1-verify).
