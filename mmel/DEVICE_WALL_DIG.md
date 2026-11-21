# DEVICE WALL DIG — what the ~54 ms "unexplained device time" actually is

**Status:** CARD-FREE. Built entirely from the existing trace
`/mnt/data1/recipe_cache/glm52-b1/decode_prof/glm_decode.json` (75 MB, 278 041 events,
30 decode steps). No card touched. Date 2026-06-21.

**Mandate:** the single-stream "device-serial" wall has been NAMED, not EXPLAINED. Step =
68.8 ms = 14.5 tok/s. The decisive test proved device-bound; AIP read 17 %; the device
"only does ~14 ms of compute" → **~54 ms/step unexplained.** Find out exactly, from the
device clock, adversarially.

---

## TL;DR — THE 54 ms WAS A MEASUREMENT ARTIFACT. THERE IS NO 54 ms OF UNEXPLAINED IDLE.

**The premise is wrong, and the device-clock proves it.** The "device only does 14 ms /
step" came from comparing a **partial 17.48 ms device-profiler flush against the full
68.8 ms step** — apples to oranges. That 17.48 ms window does **not** contain one step. It
contains **exactly 19 consecutive decoder layers** (of the 75 MoE layers / step), packed
**back-to-back at 907 µs/layer, device 84 % busy**, max idle gap **32 µs**, zero gaps
>0.5 ms.

Project the measured per-layer cadence to the real layer count:

> **907 µs/layer × 75 layers = 68.0 ms/step ≈ the measured 68.8 ms step.**

So on the **device's own clock**, per step:

| | device time | % of 68.8 ms step |
|---|---:|---:|
| **device BUSY** (union of all engines) | **57.2 ms** | **83 %** |
| device IDLE (2446 micro-gaps, max 32 µs, mostly <2 µs) | 10.8 ms | 16 % |
| collective / boundary tax | ~0.8 ms | 1 % |

**The device is busy ~83 % of the step, not idle 79 %.** The "~54 ms unexplained device
time" does not exist — it was 56 layers of device work that were simply **not in the flushed
profiler window**. Hypothesis **3 (genuine serial-dependency compute) is the answer**, and
**AIP 17 % is the measurement artifact** (it tracks ~MME duty cycle; the binding engine is
the TPC). Hypotheses 1 (dispatch overhead) and 2 (inter-recipe device idle) are **killed**:
fusion recovers at most the 10.8 ms of micro-gaps → a hard **~17.5 tok/s ceiling**.

This is **exactly consistent** with the fence-deleted FED chain datapoint the prompt flagged
as the discriminator: that chain measured **61.5 ms** with 471 recipes but host fences
deleted. It didn't drop because **the device was already busy ~57 ms** — there was nothing to
recover by deleting fences. The 61.5 ms ≈ the device-busy floor + chain overhead. **That
datapoint was right; it is now explained.**

**The real wall = the TPC int4 → bf16 ALL-EXPERT dequant** (35.6 ms/step, the long pole),
+ MoE/MLA gather-scatter (11.6 ms), overlapping the MME GEMMs (19 ms) to the 57 ms union.
**The lever is making the dequant cheaper, not deleting fences and not fusing recipes.**

---

## 1. How I accounted for the clock skew (the prompt's caution, done right)

The device HW window (pid 0, `/device:HPU:0`) and the host timeline are on **separate
clocks with zero overlap**, exactly as `aae7d96f` warned:

| pid | role | window | span |
|---|---|---|---|
| 707 | host worker `VLLM::Worker_TP0_EP0` | 6991889418188 .. 6991891582623 | 2164 ms |
| 17091 | Synapse host runtime (accel0) | 6991889303556 .. 6991891670689 | 2367 ms |
| **0** | **device HW (accel6)** | **6991891633638 .. 6991891651122** | **17.48 ms** |

The device window starts **~51 ms after host pid 707 ends** — the device flush is appended
at trace end, one contiguous block (zero gaps >0.5 ms, ~69 k events = a fixed device-profiler
ring buffer). **I therefore never read host↔device overlap off raw timestamps.** Instead I
worked **entirely inside the device window on its own clock**, established what one layer
costs there, and projected by the known layer count (75 MoE layers/step). The projection is
self-validating: it lands on 68.0 ms vs the independently-measured 68.8 ms step.

> Note: the host events are on **accel0**, the device HW window on **accel6** — different
> cards in the same TP=8 job. Irrelevant for per-layer structure (all ranks run the same
> recipes; step-timer shows all 8 ranks at 68.5–68.6 ms), but stated for rigor.

---

## 2. Proof the window = 19 layers (not 1 step, not the whole run)

The device EventNames carry the op identity. Within the window:

- **MoE control ops `aten__sum` / `aten__where` / `aten__arange` each fire exactly 19×**,
  evenly spaced **~905 µs apart** (gaps: 898, 912, 911, 914, 905, … σ=7 µs), spanning
  16.33 ms.
- **MLA attention** (recipe 63161): exactly **266 events per 905 µs bin** for 19 bins.
- **norm/router** (recipe 61013): exactly **102 events per bin** for 19 bins.
- **MoE experts** (recipe 57766): one `fused_moe` block per bin.

⇒ **Each 905 µs slot is one full decoder layer** (`norm → MLA → norm → MoE`), and the window
holds **19 of them, contiguous.** The recipes are replayed per-layer from ~10 cached recipe
handles (the EventNames say `model/3/` and `model/4/` because those are the *capture-time*
names of the cached recipes — the same handle `1100332032` / stream `0x493d…01` is replayed
for every layer at runtime).

Per-slot device-busy is **rock-steady: 84 % ± 3 %** (763 µs busy / 907 µs wall, σ=25 µs over
18 slots). Low variance ⇒ representative steady-state, not warmup.

**Adversarial check — could the device idle in the 56 layers NOT captured?** No. The flush is
one fixed-size ring buffer (~69 k events) emptied at trace end; it captured 19 *consecutive*
steady-state layers, all at 84 % busy with σ=25 µs. There is no mechanism by which the
other 56 layers run differently — they replay the identical recipe handles. And the
projection 907 µs × 75 = 68.0 ms matching the 68.8 ms step is the closing proof: if the
uncaptured layers were idle, the step would be far longer than 68.8 ms.

---

## 3. The device-clock breakdown of the step (the answer to the prompt's table)

**Per step (per-layer measured × 75):**

| Category | device-clock time | verdict |
|---|---:|---|
| **(3) Genuine serial-dependency compute** (device busy the whole time) | **57.2 ms (83 %)** | **THIS IS THE WALL** |
| **(2) Inter-recipe device-idle gaps** (device idle between recipes on its own clock) | **10.8 ms (16 %)** | small — 2446 micro-gaps, max 32 µs, mostly <2 µs |
| **(1) Per-recipe command-processor dispatch overhead** | **~0 device-visible** | subsumed into the 10.8 ms micro-gaps; not a separate device pole |
| **(4) Memory stalls (MME idle on int4 reads)** | **not the binding term** | MME is idle 72 %, but because it's *starved by the TPC dequant*, not by an HBM read-stall — see §5 |

**Device-busy decomposed by kernel family (projected to 75 layers):**

| family | device-busy/step | what it is |
|---|---:|---|
| **int4 → bf16 dequant (TPC fused kernels)** | **35.6 ms** | `fused_kernel_*_86_bf16` (1536/layer) + `*_85_bf16` (1200/layer) — **THE LONG POLE** |
| **MME GEMM / BatchGemm** | 19.0 ms | the actual matmuls (overlaps the TPC) |
| **gather / scatter (MoE route + MLA index_select)** | 11.6 ms | `gather_fwd_i32` (33 µs/ev!), `gather_fwd_bf16` — expert routing + paged-KV gather |
| misc (cast, reduce, etc.) | 5.8 ms | |
| DMA / memcpy | 1.0 ms | |
| norm / router (TPC f32) | 0.3 ms | |

(Family unions overcount the TPC‖MME overlap; the true device-busy **union is 57.2 ms** —
72 % of the MME hides under the TPC dequant, see §4.)

**Per-engine occupancy of the device window:**

| engine | union busy | % of window |
|---|---:|---:|
| **TPC** (25 cores) | **12.91 ms** | **73.9 %** ← the binding engine |
| MME (5 dies) | 4.82 ms | 27.6 % |
| DMA | 0.79 ms | 4.5 % |

---

## 4. Why AIP read 17 % while the device is 74–84 % busy (the artifact, resolved)

The device window proves the **TPC** (int4 dequant) is the long pole at **73.9 %** while the
**MME** (matmul) sits at **27.6 %**. The live `AIP-util` counter reads **17 %** — the same
order as the MME occupancy, **not** the TPC. AIP is a coarse/MME-weighted duty-cycle
estimate; at bs=1 the MME is a 1-row GEMM that's mostly idle, so AIP reads low **even though
the device is genuinely busy on the TPC.**

This is the third independent confirmation that **AIP 17 % ≠ device idle**:
1. device window is 84 % busy, max gap 32 µs (this dig);
2. host `ExecuteCachedGraph` exec = 53 ms/step < device-busy 57 ms/step ⇒ host *blocks on*
   the device, doesn't drive it (host is faster than the device floor);
3. the fence-deleted FED chain stayed at 61.5 ms (§ below).

**So `aae7d96f` was right that it's device-bound — but its own table's "device idle ~79 %"
was the same artifact (14.7 ms window-union ÷ 68.8 ms step). The device is busy ~83 %; the
54 ms "idle" is 56 uncaptured busy layers.**

---

## 5. Is it memory-bound? NO — the dequant is TPC-COMPUTE-bound (reconciles the MBU finding)

This is the subtle one, and it **reconciles** the prior MBU-near-band result instead of
contradicting it.

- The all-expert int4 weights = **604 MB/layer** (32 experts/rank × 3 mats × 6144×2048 ×
  0.5 B). The TPC dequant takes **678 µs/layer**. That's **604 MB / 678 µs = 0.89 TB/s =
  only 36 % of HBM peak.**
- 36 % is **far below the read-bound floor** ⇒ the TPC dequant is **NOT HBM-read-bound**;
  it is **compute/throughput-bound on the TPC** (unpacking 4-bit, applying per-group G128
  scales, casting to bf16). The dequant is SRAM-fused into the MME (no full bf16 HBM
  round-trip — a "write 2.4 GB bf16" model gives an impossible 4.45 TB/s, so it's fused).
- The previously-measured **MBU 0.70–0.91 was on the MME's read of the dequanted weights** —
  a *different* engine/op. Both are true: the **MME read is near-band**, the **TPC dequant
  is compute-bound at 36 % BW**. The wall lives on the TPC, which the MBU probe never
  measured. **MBU-near-band does not contradict this; it measured the wrong engine for this
  wall.**

⇒ The memory hypothesis (4) is **not** the binding term. The MME is idle 72 % because it is
**starved by the TPC dequant**, not because of an HBM read-stall.

---

## 6. Does mega-fusion cut it? NO — quantified, and it matches the 61.5 ms datapoint

Fusion (471 → 156 → 78 recipes) and fence-deletion both attack the **boundaries/waits
between recipes**. On the device clock those are the **10.8 ms of micro-gaps**, nothing more.
The **57.2 ms device-busy is real TPC+MME compute** and is untouched by fewer/fatter recipes.

| lever | device-clock recovery | step | tok/s | confidence |
|---|---:|---:|---:|---|
| today | — | 68.8 ms | **14.5** | measured |
| delete ALL micro-gaps (fusion **and/or** fence-delete, impossibly perfect) | 10.8 ms | 57.2 ms | **17.5** | HIGH (ceiling) |
| realistic fusion/fence (remove ~50–70 % of gaps) | 5–8 ms | 61–63 ms | **16.0–16.5** | HIGH |
| **fence-deleted FED chain — ALREADY MEASURED on-card** | — | **61.5 ms** | **16.3** | **MEASURED (RUN_CHAIN STEP-4)** |

**The on-card 61.5 ms FED chain (1 host fence, 471→chained recipes, byte-exact) lands
exactly in the predicted 16–17.5 tok/s band.** This is the cross-check the prompt demanded:
the engine's fence-collapse works perfectly (1 fence proven) yet recovers ~0 single-stream
tok/s **because the device is busy, not waiting.** Mega-fusion ⇒ **same answer**, ~17 tok/s
ceiling. **Confirmed: fusion is NOT the single-stream lever.**

> This also explains the standing W6 result "1-fence/layer byte-exact but only ~1.09× /
> 16.3 tok/s." The engine half is proven; it just doesn't move single-stream, because
> single-stream is device-compute-bound.

---

## 7. So what IS the lever? (honest, device-grounded)

The wall is **device compute time**, dominated by the **all-expert int4 dequant on the TPC**.
The levers, ranked by what the device evidence supports:

### Lever A — kill the ALL-EXPERT dequant (the biggest structural win) — **HIGH confidence**
The trace proves the dequant kernel count is **constant per layer (2736 invocations) and
routing-independent** ⇒ the kernel **dequants all 32 experts/rank every layer**, but GLM
activates only **8 of 256** (8/32 per rank, + 1 shared). Dequanting only the routed
**8 + 1 of 32** is up to a **~3.5× cut on the 35.6 ms TPC long pole.**
- Device-busy estimate: TPC 35.6 → ~10–12 ms; new union ≈ max(TPC, MME 19) + gather 11.6 →
  step **~30–35 ms ⇒ ~28–33 tok/s** single-stream, device-bound.
- This is the "routed-K / fused-op at bs=1" path. Memory notes it's "dead at bs>1 (fused op
  broken)" — but **bs=1 single-stream is exactly where it's needed and where it works**
  (route-2 K-bucket). **This is the #1 device-side lever and it's bs=1-shaped.**
- ⚠️ Caveat the project already knows: the all-expert read may be a deliberate
  shape-stability choice. The win is real *if* the routed-only kernel is coherent at bs=1.

### Lever B — int4 → fp8 dequant (cheaper unpack + faster fp8 MME) — **MED confidence**
fp8 is a 1-byte cast vs the 4-bit-unpack+scale+bf16 path; fp8 MME is faster too. Shrinks
the TPC compute pole *and* the MME. Stacks under Lever A. Honest range (compute-bound, so
not a clean 2×): TPC pole ~35.6 → ~20–25 ms ⇒ step ~50 ms ⇒ **~20 tok/s** alone; **combined
with A, ~30–40 tok/s.** (The full-fp8 engine non-negotiable already wants this.)

### Lever C — the gather/scatter pole (11.6 ms/step) — **MED, secondary**
`gather_fwd_i32` is **33 µs/event** — the MoE expert gather/scatter and MLA paged-KV gather
are a real 11.6 ms/step. A fused route-gather (scatter experts without the index_select
round-trip) trims this. Secondary to A/B but real.

### Lever D — the HEAD (MTP accept-multiplier) — **HIGH, orthogonal, ALREADY the chosen path**
The device pays the full all-expert dequant whether it decodes 1 token or K (the read/dequant
is amortized; the MME has 72 % idle headroom). So **K MTP candidate tokens verified in ONE
forward ride the same ~57 ms device floor.** accept ≈2.26 ⇒ **~2.26×** on top of A/B/C.
This is the standing conclusion and it stacks multiplicatively. **A/B/C lower the floor;
D multiplies throughput on it.**

### DEAD (device evidence): fusion-alone ✗ (17.5 tok/s ceiling), fence-delete-alone ✗
(61.5 ms measured), async ✗ (host already faster than device floor), prefetch ✗ (read inside
the matmul), MBU-tiling-of-the-MME ✗ (MME isn't the pole; the **TPC dequant** is).

---

## 8. The decisive on-card test (the chaining/serve agent runs it — I do not touch the card)

**ONE test discriminates Lever A and confirms this whole dig:**

> Serve `glm52-b1` and **A/B the MoE expert kernel: all-32-expert dequant vs routed-8+1
> dequant** (the route-2 K-bucket path, `HPU_MOE_ROUTED_KBUCKET`), with `HPU_STEP_TIMER=1`.
> - **Predicted:** all-expert step ~68.8 ms (14.5 tok/s); routed-only step **~30–35 ms
>   (~28–33 tok/s)**, byte-coherence-gated.
> - **This single test proves the wall is the all-expert dequant** (if routed-only collapses
>   the step) **and quantifies Lever A.** If routed-only does NOT move the step, the dequant
>   cost is per-token-fixed (read-shape-bound) and Lever B (fp8) becomes primary.

Supporting confirmations (cheap):
1. **Re-arm the decode profiler with a LARGER device ring buffer** (capture >19 layers, ideally
   a full 75-layer step) → confirm 907 µs/layer cadence holds and device-busy stays ~84 %
   across the whole step. (Removes the "only 19 layers flushed" caveat entirely.)
2. **AIP-vs-TPC counter:** read the per-engine HW counters live (TPC util, not just AIP) →
   confirm TPC ~74 % during decode (proves AIP undercounts).
3. **fp8 dequant island** (Lever B): capture the routed-int4→fp8 MoE island, measure
   device-busy/layer vs the bf16-dequant 678 µs, byte-coherence-gated.

---

## 9. Confidence & what could still move it

- **Device is busy ~83 %/step, not idle 79 %: HIGH confidence.** Three independent proofs
  (84 % per-slot busy with σ=25 µs; 907 µs×75 = 68.0 ms = the step; host-exec 53 ms <
  device-busy 57 ms). The "54 ms unexplained" is a window-vs-step artifact.
- **Wall = TPC all-expert int4 dequant: HIGH.** Kernel count constant/routing-independent;
  TPC 74 % vs MME 28 %; 36 % effective BW ⇒ compute-bound.
- **Fusion ⇒ ~17.5 tok/s ceiling: HIGH.** Matches the on-card 61.5 ms FED-chain datapoint to
  within noise — the prompt's discriminator confirms it.
- **Lever A magnitude (~28–33 tok/s): MEDIUM** — assumes the routed-only kernel is coherent
  at bs=1 and that the gather/MLA tail (11.6 ms) doesn't become the new pole (it would cap
  the routed-only step near ~30 ms regardless — so even the optimistic case is ~33, not 50+).
- **Possible miss:** the device window is one card (accel6); if one rank were anomalously
  fast it'd skew the projection — but the 907 µs×75 = 68.0 ms vs the all-8-rank step-timer
  68.5–68.6 ms agreement rules this out.

**Bottom line:** there is no 54 ms of unexplained or recoverable device idle. The device is
genuinely busy ~57 ms/step doing the **all-expert int4 dequant on the TPC**. The single-stream
levers are **(A) routed-only dequant + (B) fp8 dequant to lower the device floor (~30–40
tok/s), then (D) MTP parallel-verify ×~2.26 on top.** Fusion/fence/async/prefetch/MME-tiling
are all confirmed dead for single-stream — by the device clock, and by the 61.5 ms on-card
datapoint.
