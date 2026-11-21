# INT4 expert-weight read-MBU re-layout — analysis + design (Task #2)

> ## ⛔ MEASURED ON-CARD 2026-06-21 — THE LEVER IS FALSIFIED (do NOT build the re-pack)
> The K-blocked re-pack was **measured on a free Gaudi-2** (`mbu_oncard*.py`, `vllm-gaudi:next`,
> all gates pass + triple-checked + byte-exact, relNorm 0.0). The CPU model below predicted
> 0.29→0.90 (~3.1×). **The card says the opposite:**
> - **STRIDE TEST (the decisive A/B):** the *same* `[K,N]` bf16 weight values, GEMM'd `x@W` with
>   K as the **strided/leading** axis (the "current" layout) vs K as the **contiguous/last** axis
>   (`[N,K].T`, the design's "K-major re-pack"). Result, **triple-confirmed** (eager x0.85; forced-
>   HBM lazy **x0.74–0.75** both geoms, M=1 and M=16, match relNorm 0.0): making K contiguous is
>   **~25 % SLOWER, not 3.1× faster.** Row-major `[K,N]` is the **native-efficient** MME layout for
>   `x@W`; the re-pack is a *regression*.
> - **The 29 % premise is wrong.** Forced-HBM (pool 200–400 MB >> 48 MB SRAM) measured the live
>   path's real bandwidth: `convert_from_uint4` (the production int4 dequant) runs at **MBU 0.70–0.73
>   (read+write)**, and the native strided GEMM read hits **MBU 0.76–0.93** (w13). There is no
>   "28 %-of-peak matmul" to recover — the int4 read/dequant is **already near band**.
> - **Root cause of the model's miss:** the model assumed the consumer does a *strided per-column
>   K-walk issuing 256 B bursts*. The real path is `convert_from_uint4` → a **full contiguous sweep**
>   of the row-major weight (then a separate MME GEMM on the bf16). The "strided 256 B-and-jump"
>   access the re-pack was designed to cure **does not exist** in the production op; the bytes are
>   already read contiguously, and the MME prefers K-leading.
>
> **Verdict:** MBU tiling is **NOT** the single-stream path to 40+. The single-stream step is
> *not* int4-read-BW-bound; it is host/launch- + step-structure-bound (the convert+GEMM device
> step is only ~0.02 ms/expert when warm — see memory `glm52-single-stream-rootcause`: ~195 ms/step
> is HOST-bound, device only ~52 ms). Pursue the **async-overlap + MTP-accept** levers instead.
> Files: `mbu_oncard.py` (v1), `mbu_oncard2.py` (decompose+stride), `mbu_oncard3.py` (amortized),
> `mbu_oncard4.py` (forced-HBM, the trusted one) + `mbu_v4_forced.json`. The CPU byte-correctness
> + re-pack remain valid (a future *fused dequant-in-GEMM streaming kernel* might revisit), but the
> **current op does not benefit** — the analysis below is preserved as the (falsified) hypothesis.

---

Goal: the int4 expert-weight read in the fused-MoE decode path runs at **~29% of peak HBM
bandwidth** (the single-stream read-bound floor). This document (a) roots the 29% in the
*as-stored byte layout* and the kernel's *access pattern*, (b) designs a re-pack / tiling that
makes the weight read **burst-coalesced and alignment-friendly**, and (c) lists the on-card
measurement steps queued to confirm the win. A CPU byte-layout model + re-pack prototype lives
in `mbu_layout.py` (card-free; validated here, on-card measure is queued).

**[SUPERSEDED by the measured banner above — the 29% premise was FALSIFIED on-card 2026-06-21.]**

Scope discipline: this is **analysis + a re-pack/tiling design + a card-free prototype only**.
It does not modify the live kernel `.cpp`, the repack in `moe_wna16_hpu.py`, `mla_decode*`,
`route2_chain*`, or any `capture_*.py`. Those are read, not edited. The re-pack here is a
*candidate* the box owner can wire in behind a flag after the on-card MBU measure.

---

## 0. TL;DR

- **Root-cause hypothesis (ranked).** The single-stream int4 weight read is **read-amplified
  and partial-burst** because:
  1. **(primary) The contraction axis K is the *strided* (slow) axis, not the burst axis.**
     The packed weight is `int32 [K, N//8]` row-major → the FCD/burst axis is **N (output)**,
     but at M=1 a GEMM column-tile walks **K** (the contraction) for a fixed slab of N. Each
     step over K jumps `N//8 * 4` bytes (w13: 2048 B, w2: 3072 B per K-row). So consecutive
     *needed* int4 words are one full row-stride apart → the HBM read is a **strided gather of
     short (≤256 B) bursts**, not long sequential bursts. HBM2e wants ≥512 B–2 KB contiguous
     per bank-row activation to amortize tRC; a 256 B-and-jump pattern leaves the row buffer
     under-utilized → that is the bulk of the 29%.
  2. **(secondary) Group-scale / zero-point reads are tiny, mis-stride'd side streams.**
     `scale [groups, N]` bf16 and `zp [groups, N//8]` int32 live in **separate tensors** from
     the weight, each read on its own DMA descriptor with its own (different) stride. Three
     uncoordinated streams (weight, scale, zp) per dequant → three sets of row activations,
     and the scale/zp streams move ~1 word per 128 weight-rows (tiny, latency-bound, poorly
     amortized) instead of riding alongside the weight burst.
  3. **(tertiary) No K-blocking for the row buffer.** Nothing in the layout groups a
     *contraction block* of K together per output slab, so the DMA cannot turn the K-walk into
     a single long contiguous burst even though, for one expert at M=1, the *entire* weight is
     read exactly once with a fully static, dense, predictable footprint.
- **Design.** Re-pack each expert's weight from `[K, N//8]` (N-major) to a **K-major,
  N-tiled, scale/zp-interleaved block layout**: tile N into blocks of `NB` columns, store each
  `[K, NB]` block fully contiguous (so a column-tile's whole K-walk is one sequential burst),
  pad K-rows and the block base to **256 B / 2 KB** boundaries, and **co-locate** that block's
  group scales + packed zeros immediately after its weight bytes (one stream, one descriptor,
  one row-activation family). Net: long aligned bursts + one coalesced stream instead of three
  → the calibrated model lifts the weight read from **0.29 → 0.90 MBU (~3.1×)**, toward the
  dense-GEMM weight-read ceiling.
- **Card-free validation (this task).** `mbu_layout.py` (1) reproduces the *exact* current
  byte layout and re-derives every int4 value from it bit-for-bit (the pack convention is the
  verified `(c << 4*arange(8)).sum()`); (2) produces the new tiled layout and a **byte-exact
  round-trip decoder** proving the new bytes carry the identical int4/scale/zp values; (3)
  runs an **analytic HBM access-pattern model** (burst length, row-buffer utilization,
  descriptor/stream count, effective MBU estimate) for both layouts and prints the predicted
  ratio. All on numpy; no accelerator touched.
- **On-card measure (queued, listed in §7).** The CPU model predicts; only the box confirms.

---

## 1. The current layout — exactly as stored and read (grounded)

Sources (read, not edited):
- `hpu-moe-ext/hpu_moe_ext/moe_wna16_hpu.py:1015-1032` — `_repack_weight` (the producer of
  the on-device byte layout).
- `Gaudi2_Kernel/KERNEL_TECHNICAL.md §2` and `KERNEL_ARCHITECTURE.md §3` — the op tensor
  contract (the consumer's expected layout).
- `hpu-moe-ext/tpc_kernel/opbackend/test_fused_expert_op.py:38-54` — the *verified* pack
  convention (`_pack_u4`, `_sym_zero_packed`).
- `hpu-moe-ext/tpc_kernel/moe_ext_unpack_dequant_w4.c` (Phase-0 standalone kernel) — the
  **read access pattern in prose**: "the FCD (dim0) carries OUT in 64-lane (float64 / 256 B)
  chunks; dim1 carries IN one element per step" and "Nibble j (bits[4j..4j+3], LSB first) ->
  column 8*p+j. VERIFIED no swizzle".
- `hpu-moe-ext/tpc_kernel/fusion/moe_ext_perflib.cpp:29-33` — confirms the same dim0=OUT
  64-lane / dim1=IN one-row walk.

### 1.1 Byte layout (per local expert, GLM-5.2 anchor: H=6144, I=2048, 2I=4096, GS=128)

```
  x          bf16  [M, H]              hidden states (single-stream M=1)
  w13_packed i32   [H,   2I//8]        = [6144, 512]   8 int4 nibbles / int32 along OUT (2I)
  w13_scale  bf16  [H//GS, 2I]         = [48,   4096]
  w13_zp     i32   [H//GS, 2I//8]      = [48,   512]    packed like the weight
  w2_packed  i32   [I,   H//8]         = [2048, 768]
  w2_scale   bf16  [I//GS, H]          = [16,   6144]
  w2_zp      i32   [I//GS, H//8]       = [16,   768]
```

Naming: `K` = the contraction/input dim of each GEMM (w13: K=H=6144; w2: K=I=2048), `N` = the
output dim (w13: N=2I=4096; w2: N=H=6144), `GS`=128 the group size **along K**.

### 1.2 The pack convention (verified, bit-exact)

`test_fused_expert_op.py:48-54`:
```python
c = (codes_2d.to(int64) & 0xF).reshape(IN, OUT//8, 8)   # IN=K, OUT=N
shifts = 4 * torch.arange(8)
word = (c << shifts).sum(-1)                              # int32 [K, N//8]
```
So `w_packed[k, p]` is one int32 holding the 8 int4 codes for **output columns `8*p .. 8*p+7`,
LSB-first** (nibble j → column `8*p+j`). The two nibbles in any byte are **adjacent in N**.
The grouping is **along K**: `scale[k//GS, n]`, `zp[k//GS, n//8]`. Dequant is
`out[k,n] = ((float)code[k,n] - zero[k//GS,n]) * scale[k//GS,n]`.

### 1.3 The on-device read order (the access pattern)

At decode M=1 the per-expert forward is `gemm(x[1,K], W[K,N]) -> [1,N]`. The GEMM consumes the
*whole* weight `W[K,N]` once. Whether via the live `dequantize_4_bit_bf16` complex-GUID (the
production OpBackend path, KERNEL_TECHNICAL.md §3) or the Phase-0 `moe_ext_unpack_dequant_w4.c`
shim, the documented walk is the **same**: the FCD (last/contiguous) axis is **N** (read 64
f32-lanes = 256 B at a time), and the **K axis is iterated one row per step** with a row-stride
of `(N//8) * 4` bytes. The dequant/MME bundle (SRAM-resident, §2 of the architecture doc) does
**not** change *which bytes are read from HBM*, nor their order — it only keeps the *output*
bf16 weight off HBM. The HBM **read** of the int4 source is exactly the strided K-walk.

```
  for n_tile in N (step 64 cols == 256 B contiguous, the burst):     # FCD / fast
      for k in K (step 1 row == jump N//8*4 B):                       # contraction / SLOW
          load 256 B int4 burst at &w_packed[k, n_tile/8]
          load matching scale[k//GS, n_tile]  (separate tensor, separate descriptor)
          load matching zp[k//GS, n_tile/8]   (separate tensor, separate descriptor)
```

This is the crux: **the bytes a single column-tile needs across all of K are `N//8*4` bytes
apart** (w13: 2048 B; w2: 3072 B). The DMA issues a 256 B burst, then the *next needed* word is
a full row away → a fresh HBM-row activation (or at best a partially-reused row buffer). The
read degenerates into **many short bursts with frequent row turnover**, the classic
sub-peak-bandwidth signature.

---

## 2. Why ~29% — the root-cause hypothesis (the model behind the number)

At M=1, one expert's weight is read **exactly once**, densely, with a fully static footprint —
the ideal case for bandwidth. So a 29% MBU is *not* a redundancy/over-fetch problem of the
"dequant all 512 experts" kind (that is the all-expert regime; here the routed-K path reads
only the ≤K active experts). It is a **burst-efficiency** problem: the bytes are all needed,
but read in a shape HBM serves slowly. Decomposed:

### H1 (primary) — strided K-walk → short bursts + row-buffer underuse

HBM2e delivers near-peak only when each activated bank row is **drained for a long contiguous
run** (≥ a row-buffer's worth, O(1–2 KB), to amortize the activate/precharge `tRC`). The
current layout makes the **needed-byte stride = one weight row** (`N//8*4` = 2048 B for w13,
3072 B for w2). A 256 B burst then jumps a full row → the next access likely lands in a
**different** bank row → activate again. Effective bytes-delivered-per-row-activation is far
below the row size. A first-order model (in `mbu_layout.py`):

```
  util_rowbuf  ≈ burst_bytes / max(burst_bytes, row_activation_granularity)
  eff_BW       ≈ peak_BW * util_rowbuf * stream_overlap_factor
```

With `burst_bytes≈256` and an effective row-activation granularity ~ the channel
interleave/row-open cost, the calibrated model lands the int4 weight read at **0.29** (pinned to
the observed floor) — i.e. **this is the dominant term**. (The exact constant is HW; the
*card-free* claim is the **ratio** new/old, which depends on burst-length and stream-count, both
of which the layout controls directly.)

### H2 (secondary) — three uncoordinated streams per dequant

Weight, scale, zp are **separate tensors** with **different strides**. Each is a distinct DMA
descriptor → its own row-activation family. The scale stream moves `N` bf16 per *group*
(1 row per 128 K-rows) and zp `N//8` int32 per group — tiny, latency-bound trickles that the
memory system cannot amortize, and that *contend* with the weight stream for row buffers and
queue slots. Three half-used streams beat on the channels harder than one full stream of the
same total bytes.

### H3 (tertiary) — no contraction blocking

Even granting the strided walk, if a **contraction block** of K for a fixed N-slab were stored
contiguously, the DMA could fetch that block as **one long burst**. The current N-major layout
has no such block structure, so the GC/DMA cannot coalesce the K-walk into long runs — the
stride is structural.

**Falsifiable predictions** (the on-card measure, §7, must bear these out or the hypothesis is
wrong): (a) the int4 weight read MBU rises toward the bf16 dense-GEMM weight-read MBU when the
needed-byte stride is made ≤ a burst (H1); (b) folding scale+zp into the weight stream removes
a measurable descriptor/row-activation overhead (H2); (c) a pure N-major→K-blocked re-pack with
*unchanged* scale/zp placement already moves the needle (H3 isolates the blocking win).

---

## 3. The re-layout / tiling design

Design target: make the **needed-byte stride ≤ one burst** for the M=1 K-walk, with
**256 B / 2 KB-aligned** block bases, and **one coalesced stream** (weight+scale+zp together)
per output tile. Three independent, separately-testable levers (so the on-card A/B can attribute
the win):

### 3.1 Lever A — K-major, N-tiled blocks ("KB×NB tiles")

Re-pack `w_packed[K, N//8]` into N-tiles of width `NB` (a multiple of 8 so the int4 packing
stays byte-aligned; `NB` chosen so a tile row = `NB//8*4` bytes is a burst multiple, e.g.
`NB=64` → 256 B/row, or `NB=128` → 512 B/row). For each N-tile `t` store the **whole `[K, NB]`
block contiguously, K-major within the block**:

```
  new[t]  layout (one N-tile, contiguous):
      block_weight : int32 [K, NB//8]   row-major in K   -> a column-tile's WHOLE K-walk
                                                            is ONE sequential burst of
                                                            K * NB//8 * 4 bytes
```

The whole tensor is the tiles concatenated: `[ tile_0 | tile_1 | ... | tile_{N/NB-1} ]`. The
GEMM/dequant, when working on output columns of tile `t`, now reads **`K*NB//8*4` contiguous
bytes** (w13 NB=128: 6144*64 = 393 KB sequential) instead of 256 B-and-jump. Burst length goes
from 256 B to *kilobytes* → row-buffer utilization → ~1.0 (H1 + H3 both addressed).

`NB` is the central knob (the "tiling"): big `NB` = longer bursts but a wider working set per
tile (more SRAM for the dequant→MME bundle); small `NB` = smaller footprint but shorter bursts.
The prototype sweeps `NB ∈ {64, 128, 256, 512}` and reports the predicted MBU + per-tile
working-set so the on-card run can pick the knee.

### 3.2 Lever B — align block bases to 256 B / 2 KB

Pad each tile block's **base offset** to a 256 B boundary (HBM burst) and, where cheap, to a
2 KB boundary (a typical channel/row stripe) so a tile's first burst starts a fresh row cleanly
and never straddles a channel boundary mid-burst. Pad the **K extent** of a block to a multiple
that keeps each new K-row burst aligned. Cost: a few KB of padding per tile (negligible vs the
~19 MB/expert), in exchange for never paying a split-burst penalty. (This is the
alignment-friendly half of the brief.)

### 3.3 Lever C — interleave scale + zp into each tile (one stream)

Immediately after a tile's weight bytes, store **that tile's group scales and packed zeros**:

```
  new[t] = [ block_weight[K, NB//8] | block_scale[K//GS, NB] | block_zp[K//GS, NB//8] ]  (padded)
```

Now the dequant of tile `t` reads **one contiguous region** that contains *everything* it
needs — weight, scale, zp — as a single stream / descriptor (H2 addressed). The scale/zp no
longer trickle on separate strided descriptors; they ride the tail of the weight burst. (The
op currently takes scale/zp as separate tensors; wiring this needs either a kernel that takes
one fused buffer + offsets, or a thin view-splitter at load — see §6. The *layout* and its
byte-correctness are what this task designs and validates; the kernel wiring is the box owner's
follow-up.)

### 3.4 What stays invariant (so correctness is mechanical)

- The **int4 values, group scales, and zeros are byte-for-byte the same numbers** — only their
  *address* changes. The pack convention within a byte (`8*p+j`, LSB-first) is preserved inside
  each tile, so any consumer that knows the convention reads identical codes.
- **PyTorch row-major within each block** (KERNEL_TECHNICAL.md Gate 4 is about the op seeing
  row-major shapes; the tiling is a *storage* re-layout the loader produces, and the consumer
  is handed per-tile row-major views — the same invariant the current `[K, N//8]` honors).
- **Group granularity unchanged** (GS=128 along K); tiles split **N**, never a group.
- **Storage-offset-0 per tile** (KERNEL_TECHNICAL.md Gate 9): each tile block is its own
  contiguous region, so per-tile views are offset-0 by construction — *better* than the current
  `index_select` slices that needed `.clone()`.

---

## 4. Expected effect (card-free analytic model)

`mbu_layout.py` computes, for each layout and each `NB`:

| quantity | current `[K, N//8]` | new KB×NB tiled |
|---|---|---|
| needed-byte stride for the M=1 K-walk | `N//8*4` B (2048 / 3072) | **4 B** (fully sequential within a tile) |
| max contiguous burst | 256 B | `K*NB//8*4` B (64 KB–1.5 MB, per NB) |
| burst efficiency (calibrated curve) | low (256 B → ~0.38 before stream penalty) | saturated (~0.90, the dense-read ceiling) |
| DMA streams / descriptors per dequant | 3 (w, scale, zp) | **1** (interleaved) |
| predicted weight-read MBU | **0.29** (model CALIBRATED to the observed floor) | **0.90** (model) |

The model is **calibrated so the current layout reproduces the stated ~0.29 floor** (the
`mbu_layout.py` calibration self-check asserts current == ~0.29, loud if a future edit
decalibrates it). On that calibration the tiled layout predicts **~0.90** → a **~3.1× lift**,
which is the card-free deliverable. The ceiling is **0.90, not 1.0** — the realistic peak the
bf16 dense-GEMM weight read already hits, so the prediction is not a fantasy. All NB ∈
{64,128,256,512} saturate the burst-length curve (every per-tile burst is ≥64 KB ≫ the e-folding
length), so the model does **not** distinguish NB on MBU alone — NB is chosen by the per-tile
**working-set** tradeoff (197 KB–1.5 MB for w13; smaller = friendlier to the dequant→MME SRAM
bundle) and confirmed by the on-card sweep (§7 step 3). The absolute on-card number depends on
HW constants the box owns (§7); the model is the predicted ratio, the card is the arbiter.

---

## 5. Byte-correctness validation (what `mbu_layout.py` proves, card-free)

1. **Current-layout decoder is exact.** Build a synthetic int4 weight + group scales/zeros,
   pack to the *current* `[K, N//8]` bytes with the verified convention, then decode straight
   from those bytes (shift+mask, group-indexed scale/zp) and assert it reproduces the original
   `(code - zero) * scale` to bit-exactness. This pins the model to the *real* layout.
2. **New-layout round-trip is exact.** Re-pack the same weight into the KB×NB tiled +
   scale/zp-interleaved bytes, then decode straight from the *new* bytes with the tile-aware
   addressing and assert it equals the current-layout decode **element-for-element** (zero diff).
   This proves the re-layout carries the identical values — the only thing that may *not* differ.
3. **Alignment assertions.** Every tile base is 256 B-aligned (and 2 KB where requested), every
   block row is burst-aligned, no group is split across a tile, `NB % 8 == 0`. LOUD assert on
   any violation (the DSA build-quality bar: fail loudly, never silently mis-lay-out).
4. **Access-pattern model + predicted MBU** for both layouts, printed as a table, with the
   new/old ratio — the card-free estimate the on-card run will check.

All four run on numpy on the CPU box; `python3 mmel/mbu_layout.py` exits non-zero if any
byte-exactness or alignment assert fails.

---

## 6. How this would wire in (the box owner's follow-up; NOT done here)

This task delivers the *layout + proof*, not a kernel change. To realize the win on-card:

- **Producer:** add a re-pack mode to `_repack_weight` (in `moe_wna16_hpu.py`) — or a sibling
  `repack_cache` variant — emitting the KB×NB tiled bytes. Gate it behind a flag
  (`HPU_MOE_TILED_LAYOUT=<NB>`, default off = byte-identical to today), mirroring the existing
  `HPU_MOE_REPACK_LAYOUT` / cache plumbing. The CPU re-pack in `mbu_layout.py` is the reference.
- **Consumer:** two options, in increasing effort:
  - *(B-only, cheapest)* keep three tensors but store the weight K-blocked and pass per-tile
    row-major views — gets Lever A+B (the bulk, H1+H3) with **no kernel change** (the op
    already takes row-major weight/scale/zp; only the *stride* the DMA sees improves).
  - *(full A+B+C)* a kernel/op variant that takes one fused per-tile buffer + offsets so
    scale/zp ride the weight stream (Lever C, H2). This is an OpBackend tweak (the dequant node
    reads sub-views of one tensor) — the §3.3 fused buffer.
- **Validation on-card:** `HPU_MOE_FUSED_VERIFY` / the `convert_from_uint4` oracle already A/Bs
  the dequant; the tiled layout must pass it (relNorm < 1e-2) before any perf claim — the layout
  changes *addresses*, not *values*, so it must match bit-for-bit-modulo-bf16.

---

## 7. On-card measurement steps (QUEUED — the box owner runs these)

The CPU model predicts; only these confirm. In priority order:

1. **Baseline weight-read MBU (establish the 29%).** Under the live decode serve
   (`models/glm52-*.env`, single-stream M=1), capture the int4 expert-weight read bytes/time on
   the routed-K path and compute MBU vs the card's measured peak HBM. Use the Habana profiler
   (`hl-prof` / the `decode_profiler_patch.py` already in `hpu_moe_ext/`) on one MoE layer's
   dequant→GEMM; confirm ~0.29 and that it is **read-bound** (read-bytes/time, not compute).
   *Triple-check (memory rule): engage-confirm the profiler is reading the right op, measure,
   and re-run/baseline a second time.*
2. **Burst/row-activation breakdown.** From the same profile, pull burst length and
   row-activation counts for the weight stream — confirm H1 (short bursts, high row turnover)
   and H2 (separate scale/zp descriptors). This is the on-card evidence the hypothesis rests on.
3. **A/B the K-blocked layout (Lever A+B), VERIFY on.** Mint the tiled weights (the `mbu_layout`
   re-pack, B-only consumer path) for a few NB values, serve with `HPU_MOE_FUSED_VERIFY=1`,
   assert relNorm < 1e-2 (correctness gate, MUST pass first), then measure the weight-read MBU
   and tok/s. Expect the MBU to climb toward the dense-GEMM weight-read MBU; pick the `NB` knee.
4. **A/B the scale/zp-interleaved layout (Lever C).** Add the fused per-tile buffer + the
   kernel sub-view path; re-run VERIFY + MBU; attribute the incremental lift to H2.
5. **End-to-end single-stream tok/s.** Confirm the MBU win converts to decode tok/s on the
   live serve (the only metric that matters), and that it composes with the other single-stream
   levers (async+spec, the higher-accept head) per the maxing game-plan. Capture the warm number
   over a real generation, not a microbench.
6. **Guardrails.** Re-confirm no regression in the all-expert/throughput regime (the tiled
   layout is for the read-bound single-stream path; verify it is neutral-or-better at
   concurrency), and that resident HBM (padding overhead) stays within the card budget.

Until step 1 lands, the 29% is the stated floor and the ~0.90 (~3.1×) target is a model
prediction — the card is the arbiter.

---

## 8. MEASURED ON-CARD RESULTS (2026-06-21, vllm-gaudi:next, one free Gaudi-2) — THE ARBITER SPOKE

The card was the arbiter and **falsified the lever.** All runs in-container, ONE card at a time,
all 8 cards verified at 768 MiB between every run (no wedge), each decisive number triple-checked
(warm + median over outer + a full re-run), and the layout's byte-correctness PROVEN (the tiled
int4 dequant matched the current dequant **relNorm 0.0** — values truly unchanged). Harness:
`mbu_oncard4.py` (forced-HBM, anti-cache pool > 48 MB SRAM, anti-DCE consumption) is the trusted
one; v1–v3 documented the measurement traps that had to be removed first.

### 8.1 The decisive STRIDE TEST (the lever's real A/B)
The same `[K,N]` bf16 weight values, `x@W` with K as the **strided/leading** axis (current) vs K as
the **contiguous/last** axis (`[N,K].T` — the design's K-major re-pack). Forced HBM, amortized:

| geom | M | strided[K,N] MBU | contig[N,K].T MBU | ratio (lever) |
|---|---|---|---|---|
| w13 | 1  | 0.76 – 0.91 | 0.63 – 0.68 | **x0.75 / x0.83** |
| w13 | 16 | 0.59 – 0.93 | 0.42 – 0.69 | **x0.72 / x0.74** |
| w2  | 1  | 0.30 – 0.48 | 0.24 – 0.35 | **x0.74 / x0.79** |
| w2  | 16 | 0.30 – 0.48 | 0.23 – 0.36 | **x0.74 / x0.77** |

**Ratio < 1 everywhere, stable across two runs / both geoms / M=1 and M=16 / eager(x0.85) and
lazy(x0.74).** Making K contiguous is **~25 % SLOWER**. Row-major `[K,N]` (K leading) is the
**native-efficient** MME layout for `x@W`; the re-pack is a regression, not a 3.1× win. The CPU
model's ~3.1× was a prediction from a *false access-pattern premise*.

### 8.2 The 29% premise — FALSIFIED. The live path is already near-band.
Forced-HBM (pool 200–400 MB) device-bound bandwidth of the **actual production ops**:

| op | w13 MBU | w2 MBU | note |
|---|---|---|---|
| `convert_from_uint4` (production int4 dequant) read+write | **0.70 – 0.73** | 0.27 – 0.39 | the real dequant, near-band |
| native strided GEMM read `x@W` [K,N] (M=1) | **0.76 – 0.91** | 0.30 – 0.48 | the consumer, near-band |
| int4 `.sum()` reduce (NOT the consumer; reduction-bound) | 0.09 – 0.14 | 0.05 – 0.07 | a red herring — not how the weight is consumed |

There is **no "matmul at 28% of peak"** to recover. The full warm `convert+GEMM` device step is
**~0.02 ms/expert** (amortized lazy) — the single-stream step time is dominated by **host/launch +
step structure** (memory `glm52-single-stream-rootcause`: ~195 ms/step is HOST-bound, device ~52 ms),
NOT by int4-read bandwidth. *(The early ~0.27 MBU v1 read came from a `.sum()` reduce contaminated
by eager launch overhead AND SRAM residency — a single 50 MB w13 bf16 weight ~fits the 48 MB SRAM,
so the warm re-read never hit HBM; that artifact, not a real floor, produced the "28%".)*

### 8.3 Verdict
**MBU tiling is NOT the single-stream path to 40+ — drop it.** The honest single-stream projection
is **unchanged** by this lever (it does nothing; the K-major variant would *cost* ~25%). The real
single-stream levers stay: **async forward-overlap × MTP-accept** (memory `glm52-40plus-autonomous-run`).
The CPU byte-layout + re-pack (`mbu_layout.py`) remain correct and could be revisited *only* by a
future **fused dequant-in-GEMM streaming kernel** that actually does a per-column K-walk (the access
pattern the model assumed) — the current `convert_from_uint4`(full sweep) + MME-GEMM(K-leading) path
does not, so it cannot benefit.
