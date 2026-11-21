> ## ⚠️ CORRECTED ON-CARD 2026-06-21 (the decisive live measurement) — this doc's load-bearing claim is REFUTED
> This analysis (a0052e88) and the L6 profile (aae7d96f) disagreed on the SAME trace.
> The disagreement was RESOLVED by a live, co-timestamped host-CPU-vs-AIP measurement on
> the stock `glm52-b1` serve (the Kineto trace CANNOT resolve it — its device HW window is
> on a separate clock, flushed ~51 ms AFTER the host trace ends, zero host↔device overlap; I
> verified this directly). **The L6 profile was RIGHT; this doc was WRONG on the load-bearing
> point.** The ~52 ms is NOT recoverable host launch+fence overhead — it is the **device-serial
> 78-layer dependency chain**. Measured discriminator (`mmel/decisive_v2_results.txt`):
>
> | state | AIP-util | host worker CPU |
> |---|---|---|
> | server IDLE (0 requests) | 0% | **942 % (~9.4 cores)** ← pure SPIN (HCCL-lazy + async-sched poll) |
> | sustained DECODE | 17% | **805 % (~8.0 cores)** |
>
> **DECODE host-CPU is LOWER than IDLE host-CPU.** Decode adds ~0 net host work. If the step
> were host-launch-bound, a launch thread would PEG above idle doing the 53 ms of
> `ExecuteCachedGraph`; it does the opposite ⇒ the 53 ms `ExecuteCachedGraph` is the host lazy
> thread **BLOCKED on device completion, not CPU-spinning**. The "~9 cores busy" that misled an
> earlier read is idle-spin, exposed only by the IDLE-vs-DECODE contrast.
>
> **Three independent confirmations of device-serial:** (1) this CPU contrast; (2) AIP 17% ≈
> 14.15 ms device-union ÷ 68.8 ms = 20.6% (device busy ~its full window, the rest is its own
> serial-dependency + HBM-read wait); (3) the **already-measured standalone FED chain with the
> host fences DELETED is still 61.5 ms = 16.3 tok/s** (`RUN_CHAIN.md` STEP-4), NOT the 25–28 ms
> (35–45 tok/s) this doc predicted. The "798 serial submits" headline was also an over-count:
> 798 = `getRecipeDebugInfo` probes; the real device-submit count is ~399 `enqueue` / ~471
> `ExecuteCachedGraph` host launches per step (this doc's §1 numbers otherwise hold).
>
> **Step-timer (all 8 ranks, n=200): gap_med 68.8 ms = 14.52 tok/s — unchanged, undisputed.**
> Net: do NOT wire the L6 chain for bs=1 single-stream (recovers ~0). The honest lever stays
> **MTP parallel-verify ×accept** (§3 Lever 3, the one this doc got right) + concurrency. The
> Lever-1 "delete fences → 35–45 tok/s" prediction below is **FALSIFIED** for single-stream.
> ────────────────────────────────────────────────────────────────────────────────────────

# Single-Stream Idle Analysis — where the ~52 ms/step goes and how to get it back

**Status:** CARD-FREE. Built entirely from the existing Kineto trace
`/mnt/data1/recipe_cache/glm52-b1/decode_prof/glm_decode.json` (78 MB, 278 041 events,
30 decode steps captured) + the model config + the mmel design corpus. No accelerator
touched. Date 2026-06-21.

**Bottom line up front:** The adversarial premise is **half right and half wrong**, and the
correction *opens* the path rather than closing it.
- **RIGHT:** the device is idle ~79 % of the step (not 83 %, but close) — a real ~5×
  opportunity. 14.5 tok/s with the device doing ~14.7 ms of work in a 68.8 ms step.
- **WRONG (the load-bearing correction):** the idle is **NOT** intra-device
  serial-dependency stalls and **NOT** recoverable by issuing independent kernels to
  parallel engines — **the Graph Compiler already overlaps MME and TPC inside each
  recipe** (measured: 74 % of MME time already hides under TPC; device-internal idle is
  only 3.3 ms of the step). The ~52 ms idle is **host-side inter-launch serialization**:
  471 `ExecuteCachedGraph` / 798 Synapse enqueues / **~573 host fences per step**, each
  blocking the device between recipes. **This is exactly the fence-wall the csengine
  (MMEL) rebuild already targets — the trace independently confirms it as the dominant
  term and quantifies it.**

So the real lever ranking is the *opposite* of the prompt's hypothesis: intra-graph
engine-parallelism is ~spent (3.3 ms headroom); the prize is **deleting the host fence /
launch wall** (≈52 ms) and **MTP parallel-verify** (which the device gets for free).

---

## 1. The measured per-step budget (warm steady-state, step = 68.8 ms = 14.5 tok/s)

Trace span 2367 ms, 30 decode steps, allgather→allgather mean 66.5 ms (warm tail settling
to 68.8 ms — matches the prompt's 68.8 ms / 14.5 tok/s exactly). Per warm step:

| Bucket | Time | % of 68.8 ms step | Evidence |
|---|---:|---:|---|
| **Host: `ExecuteCachedGraph`** (recipe launches) | **53.5 ms** | **77.7 %** | 471 launches × 113.5 µs avg |
| Host: inter-launch glue (`empty_hpu_lazy`, `copy_`, `as_strided`, lazy marshalling) | 3.5 ms | 5.1 % | 470 gaps, 7.5 µs mean |
| Host: worker-thread idle (blocked on device/fence) | 12.9 ms | 18.8 % | host-union-busy = 55.9 ms of 68.8 ms |
| **Device real work (MME+TPC+DMA union)** | **14.7 ms** | **21 %** | one-step device HW window |
| **Device IDLE during the step** | **~54 ms** | **~79 %** | 68.8 − 14.7 |

(Buckets overlap by construction — host-busy and device-busy are different timelines; the
device idle is *caused by* the host being busy/blocked launching, see §3.)

**Device-side detail (the one-step HW window, 17.5 ms of device events flushed at trace
end — see §2 for why it's a separate clock domain):**

| Engine | Busy (union, all dies) | % of device window | What it is |
|---|---:|---:|---|
| **TPC** (25 cores / 4 dies) | **12.9 ms** | **73.9 %** | int4 → bf16 **dequant** + activation (`fused_kernel_…_86/_85_bf16`) + MoE `gather_fwd` |
| **MME** (4 dies) | 4.8 ms | 27.6 % | the actual GEMMs |
| DMA (PDMA + internal) | 0.8 ms | 4.7 % | weight/activation moves |
| **MME∪TPC∪DMA** | **14.7 ms** | **84.2 %** | the device-busy floor |
| device-internal idle | 3.3 ms | 18.9 % | tiny inter-kernel gaps (all <32 µs) |

The binding device engine is **TPC (the int4 dequant), not the MME**. The MME at bs=1 is
nearly idle (28 %) and memory-bound (see §4/§5).

---

## 2. Attributing the ~54 ms device idle to a category (the core question)

**Method note (important):** the device HW-trace events (pid 0) are all clustered into a
single 17.5 ms window at the *end* of the trace, with **zero** host events overlapping it.
This is standard Synapse-profiler behavior: the per-engine HW timeline is captured for
**one representative step** and flushed at trace end on a **separate device clock**; it is
not co-timestamped with the 2167 ms host timeline. Consequence: I cannot read host↔device
overlap off raw timestamps — I infer it from the **fence structure** (below), which is
unambiguous.

The idle splits into exactly two categories, and the split is lopsided:

### (a) INTER-LAUNCH / host-fence idle — **~50–52 ms (the whole prize)**
- **798 `enqueueWithExternalEvents` (Synapse recipe submissions) / step** — matches the
  design doc's "~780 dispatches/forward" (78 layers × ~10 islands) exactly.
- **~573 `synchronizeEvent` (host-blocking fences) / step** (17 195 / 30) — matches the
  "~633 fences/step" memory note. **~577 `eventRecord`, ~321 `streamWaitEvent` / step.**
- A fence after ~every 1.4 recipes ⇒ the host submits a tiny recipe, **blocks** on its
  completion, then submits the next. The device finishes its ~31 µs of work and **sits
  idle** while the host does the ~82 µs of launch/fence overhead for the next recipe.
- Per launch: 113.5 µs host vs ~31 µs device work ⇒ **~82 µs/launch of pure host overhead
  × 471 launches ≈ 39 ms**, plus the 12.9 ms the worker spends *blocked* on fences ≈ the
  ~52 ms idle. **This is the term to kill.**

### (b) INTRA-DEVICE idle — **3.3 ms (essentially spent)**
- Within the device's own 17.5 ms window the engines are 84 % busy; the 2447 inter-kernel
  gaps are all <32 µs and sum to 3.3 ms. There is **no large within-layer serial-dependency
  stall** and **no memory stall blocking the MME** visible on the device timeline.

**Which engines are idle when:** at bs=1 the **MME is idle 72 %** of the device window
(it's a 1-row GEMM — trivial FLOPs), the **TPC is the long pole at 74 % busy**. DMA is
near-idle. So "device idle" at the engine level = *MME starved of work* (fixable only by
more tokens/batch, §4–5) + *everything starved by the host between launches* (§3).

---

## 3. Recovery levers, quantified and ranked

### Lever rank table (recoverable single-stream tok/s, independent of the head)

| # | Lever | Recoverable | Mechanism | Confidence |
|---|---|---:|---|---|
| **1** | **Delete host fences (csengine / device-replayed CB)** | **52 → ~50 ms** of the step | 573 fences/step → 1; device drains behind on-device SOB/monitor sync | HIGH (W0 proved 8→1 fences, 2.1–2.7× wall on PoC) |
| **2** | **Fusion (fewer/fatter recipes, design §L3)** | **~15–25 ms** (subset of #1's prize) | 798 → ~150–230 enqueues/step cuts per-launch host cost AND fence count | MED-HIGH (composes with #1; not additive — overlaps the same wall) |
| **3** | **MTP parallel-verify (K candidate tokens/step)** | **×~2.26** on top of #1/#2 | rides the free MME headroom (32×); device floor unchanged for K≤32 | HIGH device-side; blocker is the same fence wall |
| **4** | **Intra-graph engine parallelism** (the prompt's hypothesis) | **~3.3 ms** only | GC already overlaps MME‖TPC (74 %); only tiny gaps remain | HIGH — measured, and it's SMALL |
| **5** | **int4→fp8 / faster dequant** (shrink the TPC long pole) | device floor 14.7 → ~8–10 ms | TPC dequant is 74 %; halving it lowers the post-fence ceiling | MED (helps only AFTER #1 makes it device-bound) |
| **6** | **Memory-overlap / pipelining the int4 read** | ~0 ms | already overlapped (DMA 0.8 ms, no read-stall on MME) | n/a — not a lever here |

### Lever 1 — delete the host fence wall (the real prize: ~52 ms)
The device does 14.7 ms of work; the step is 68.8 ms; the 54 ms delta is host
launch+fence serialization (§2a). Collapsing 573 fences/step to ~1 (chain the
already-GC-compiled recipes behind on-device sync) targets nearly all of it.
- **Ceiling math:** device-bound step → 14.7 ms → **~68 tok/s** single-stream if the wall
  is fully removed (host fully overlapped behind the device). Realistic with residual
  per-launch host cost and the EP all-to-all collectives that *can't* be removed (HCCL
  is a host-visible sync): **~35–45 tok/s** single-stream (the design doc's "~40–50"
  is in range; I'd bank **~35–40** as the honest, fence-only number, since ~157
  `hcclAllReduce`/step remain as sync points).

### Lever 2 — fusion (design §L3 — already specced in `fused_layer_design.md`)
798 Synapse enqueues/step is the launch-count axis. Each `synLaunch` carries
tensor-info bind + SCAL enqueue + recipe-cache lookup that the chain (fence-deletion) does
**not** remove. Fusing the per-layer islands (10 → 2–3 recipes/layer) cuts enqueues to
~150–230/step. **This is not additive with Lever 1** — both attack the same ~52 ms wall
from different angles (1 removes the *waits between*, 2 removes the *boundaries*). Together
they reach the design's "~2–3 dispatches + 1 collective per layer" target; either alone
leaves the other's residue. Quantified contribution: fusion alone (fences intact) would cut
the ~3.5 ms inter-launch glue + reduce the 113.5 µs/launch host cost on the surviving
recipes — call it **15–25 ms** of the wall, heavily overlapping Lever 1's 52 ms.

### Lever 3 — MTP / bigger-work-per-pass (×~2.26, free on the device)
At bs=1 the MME is at 28 % and **memory-bound on the all-expert int4 read** (§5). Adding
K candidate tokens grows the GEMM but stays *under* the fixed read-floor until **K≈32**:

| K candidate tokens | extra GEMM time | device floor |
|---:|---:|---:|
| 1 | 0.01 ms | 18.5 ms (read-bound) |
| 4 | 0.06 ms | 18.5 ms (read-bound) |
| 32 | 0.45 ms | 18.5 ms (read-bound) |

⇒ **K≤4 MTP tokens are essentially free on the device.** The device already pays the full
all-expert read for one token; K tokens ride along. The value: verify K tokens/step,
GLM-5.2 native MTP accept ~2.26 ⇒ **~2.26× tok/s** for ~the same device floor — **but only
with PARALLEL/TREE verify** (verify K in ONE forward, bs=K). **Serial MTP loses** (each
draft pays the full host launch wall — already measured DEAD at concurrency in
MMEL_BUILD_STATUS). So MTP's blocker is the **same fence wall**: post-Lever-1, parallel
MTP stacks ~2.26×.

### Lever 4 — intra-graph engine parallelism (the prompt's headline hypothesis — SMALL)
**Measured, and it's the opposite of the hypothesis.** The 8 routed experts, gate/up vs
down, q/k/v projections — the prompt asks whether these run serially when they could run
concurrently on parallel engines. **The Graph Compiler already does this:**
- MME-busy 4.82 ms, TPC-busy 12.91 ms; if **serialized** they'd sum to 17.7 ms; the actual
  **union is 14.15 ms** ⇒ **3.6 ms of MME work (74 % of it) already overlaps TPC.**
- Device-internal idle is only **3.3 ms** (19 % of the device window), in <32 µs gaps.

⇒ Intra-recipe engine parallelism is **already exploited by GC**; recoverable headroom is
~3.3 ms/step (~5 % of the step). It is **not** where the 52 ms lives. Issuing the 8 experts
to 8 engines "concurrently" yourself buys little — GC already bundles them SRAM-resident
and overlaps the dequant (TPC) with the matmul (MME). **Do not build for this lever.**

### Lever 5 — shrink the TPC dequant long pole (matters only AFTER Lever 1)
TPC (int4 dequant) is 74 % of the device floor; MME only 28 %. Today this is invisible
(device is 21 % of the step). **Post-fence-deletion**, when the step becomes the ~14.7 ms
device floor, the TPC dequant becomes the new long pole. int4→fp8 (route-B) or a fatter
dequant kernel could cut the floor toward ~8–10 ms ⇒ lifts the device-bound ceiling from
~68 to ~100+ tok/s (academic until Lever 1 lands). **Sequence it after the fence fix.**

---

## 4. Concurrency device-fill math (verify the ceiling)

The "device-serial floor" amortizes across a batch. The floor is **memory-bound at small
batch** (int4 weights read once per active expert, reused across the batch's tokens), then
**compute-bound** past a crossover. Roofline (per card; int4 expert = 18.9 MB gate+up+down;
HBM ~2.45 TB/s; MME ~400 TFLOP/s bf16):

- **all-local-expert read floor** (32 experts/rank × 75 layers, the measured "all-expert
  dequant" behavior): **~18.5 ms predicted** vs **12.9 ms measured TPC** — same order
  (measured is lower partly because not every layer hits all 32, and attention shares the
  window). The all-expert-dequant diagnosis is **confirmed**.

| batch | GEMM compute | device floor = max(read, compute) | aggregate tok/s (ideal overlap) |
|---:|---:|---:|---:|
| 1 | 0.5 ms | 18.5 ms (read-bound) | ~54 |
| 8 | 3.6 ms | 18.5 ms | ~433 |
| **32** | 14.5 ms | 18.5 ms (**crossover**) | ~1731 |
| 64 | 29 ms | 29 ms (compute-bound) | ~2208 |
| 256 | 116 ms | 116 ms | ~2208 (plateau) |

- **Crossover ≈ batch 32** — beyond it, adding tokens stops being free; throughput
  plateaus around the compute-bound **~2200 tok/s** ideal ceiling (per the 8-card box).
- **Verifying the ~972 @ 256 claim:** 972 tok/s @ bs=256 ⇒ **263 ms/step**. My compute
  model says bs=256 needs ≥116 ms of *device* time; 263 ms means the device is still only
  ~44 % utilized at bs=256 — i.e. the **host fence wall is STILL eating >half the step even
  at high batch**. So **972 @ 256 is arithmetically consistent** and tells us concurrency is
  *also* fence-limited, not yet device-bound. **Deleting the fence wall lifts the
  concurrency ceiling too** (toward the ~2200 roofline), which is why MMEL_BUILD_STATUS
  notes the fence fix "also helps concurrency latency." The **fp8 route-B** lever (M3-proven
  3.6–5×) is the orthogonal concurrency multiplier (shrinks the read-floor → pushes the
  crossover and the plateau higher).

**Batch that saturates the device: ~32–64** (where compute catches the read-floor). Beyond
that you're trading latency for throughput with no efficiency gain.

---

## 5. Why the MME is idle at bs=1 (the engine-level root)

At bs=1 the MoE GEMM is a **1×6144 · 6144×2048** per expert — ~0.5 ms of MME FLOPs across
all 75 layers, but the **weight read is ~18 ms** (memory-bound). The MME finishes its row
and waits on the next weight tile / next recipe. This is structural to batch-1 decode and is
**only** filled by more tokens (MTP candidate tokens, Lever 3, or real batch, §4) — it is
**not** a scheduling bug and **not** recoverable by reordering kernels. The all-expert
dequant means the device pays a near-fixed ~14.7 ms whether it serves 1 token or ~32.

---

## 6. Honest revised ceilings

| Configuration | Single-stream | Basis |
|---|---:|---|
| **Today (measured)** | **14.5 tok/s** (68.8 ms) | trace |
| Fence wall deleted (Lever 1), device-bound, collectives remain | **~35–40 tok/s** (~25–28 ms) | 14.7 ms device floor + residual HCCL/launch; design's 40–50 is the optimistic end |
| + fusion (Lever 2) trims residual launch cost | **~40–45 tok/s** | overlaps Lever 1 |
| + faster dequant (Lever 5, int4→fp8) shrinks device floor | **~50–60 tok/s** | floor 14.7 → ~9 ms |
| **× MTP parallel-verify (Lever 3, ×2.26)** stacks on any of the above | **~80–100 tok/s** | accept-rate multiplier, free on device |
| **Intra-graph parallelism alone (prompt's lever)** | **~15.3 tok/s** (+3.3 ms recovered) | measured — SMALL, do not build for it |

| Concurrency | Aggregate | Basis |
|---|---:|---|
| **Today (claimed/consistent)** | ~972 tok/s @ bs256 | still fence-limited (44 % device util) |
| Fence wall deleted, device-bound (int4) | **~1700–2200 tok/s** @ bs32–64 | roofline plateau |
| + fp8 route-B (shrink read-floor) | **higher plateau + better latency** | M3-proven 3.6–5× small-batch; pushes crossover/plateau up |

**The real path off 14.5 is NOT intra-graph parallelism (that's ~spent at 3.3 ms). It is
(1) delete the ~52 ms host-fence/launch wall — the csengine/MMEL rebuild, which the trace
independently confirms as 77 % of the step — getting to ~35–45 tok/s device-bound; then
(2) stack MTP parallel-verify ×2.26 → ~80–100; with (3) faster dequant as the next floor.**
This is the same north-star as MMEL_BUILD_STATUS — the trace turns "we think it's the fence
wall" into "it is measurably 573 fences/step = 52 ms = 77 % of the step," and falsifies the
intra-graph-parallelism hypothesis with the MME‖TPC 74 %-overlap measurement.

---

## 7. On-card tests to confirm each lever (the chaining/serve agent runs these — I do not touch the card)

1. **Confirm the fence count & wall (Lever 1 target):** serve `glm52-b1` with
   `HPU_STEP_TIMER=1`, count `synchronizeEvent`/step (expect ~573) and ExecuteCachedGraph
   exec-vs-gap split (expect ~53 ms exec, ~13 ms gap). Triple-check: re-run + baseline.
2. **Lever 1 (fences→1):** run the `route2_chain*` / csengine M1 single-island on-card,
   `HPU_STEP_TIMER` step time vs 68.8 ms; gate = **1 wait/step** (RUN_CHAIN P1 already shows
   1 fence for N=2/4/8 + the 4-island layer — extend to the full layer × depth and measure
   tok/s, not just fence count).
3. **Lever 2 (fusion):** capture a fused 2–3-recipe layer (`fused_layer_skeleton.py`),
   count Synapse enqueues/step (expect 798 → ~150–230), byte-exact vs the per-island
   baseline (the build-quality bar: adversarial checker + on-card byte-exact).
4. **Lever 3 (MTP parallel-verify):** serve with
   `--speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3}'`, confirm
   bs=K verify is ONE forward (not K serial drafts) — measure device step stays ~flat
   (Lever-3 free-on-device prediction) and accept ≈2.26; gate tok/s vs no-spec.
5. **Lever 4 (intra-graph — expect SMALL):** re-arm the decode profiler, recompute
   MME‖TPC overlap and device-internal idle (expect ~74 % overlap, ~3.3 ms idle). If it
   confirms, **deprioritize** any custom multi-engine expert scheduler.
6. **Concurrency roofline (§4):** sweep bs ∈ {1,8,32,64,128,256} with the step timer;
   confirm crossover ≈32 and that pre-fence-fix device util at bs256 is ~44 % (the 263 ms
   step). Re-measure after Lever 1 to confirm the plateau moves toward ~2200.

**Caveats / what could move these numbers:** (a) the device HW window is one flushed step
on a separate clock — the 14.7 ms device floor is from that single step; confirm it's
representative with a multi-step HW capture if the profiler allows. (b) The ~35–45 tok/s
post-fence ceiling assumes the ~157 HCCL allreduces/step stay as sync points (we don't port
collectives) — if more of them can be made lazy/async (`PT_HPU_ENABLE_LAZY_COLLECTIVES` is
already on in the env), the ceiling rises. (c) The roofline uses nominal 2.45 TB/s / 400
TFLOP/s; real efficiencies (60–80 %) would scale the concurrency plateau down proportionally
(~1300–1800 realistic vs 2200 ideal).
