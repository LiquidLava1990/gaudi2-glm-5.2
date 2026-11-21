# LEVER 6 — the 2 expensive expert-gather sites (relayout): READY

**Task:** SINGLESTREAM_FORWARD_LEVERS.md §7 / Lever 6 — shrink the 2 hot int4-packed
expert-gather sites (`gather_fwd_i32`, the `index_select`) measured at **90.3 µs + 43.1 µs
/event**. The proposed mechanism: a **weight RELAYOUT** (pre-transpose so the gathered/expert
axis is FCD-contiguous, or pre-gather K rows into a tight buffer) to cut the per-event cost ~2×.

**Status: CARD-FREE. Built + CPU-byte-exact-validated + on-card A/B staged. No card touched.**
Date 2026-06-22. Per the hard-safety mandate: no Gaudi cards, no vLLM serve, no `--device`.

> **HEADLINE (triple-checked, two independent CPU oracles):** the **relayout hypothesis as
> stated (transpose/FCD-align) is FALSIFIED** — the gather is **HBM-bandwidth-bound at ~91–95%
> of the Gaudi2 peak** (2.23–2.33 TB/s of 2.45), running as a *contiguous* copy with zero waste;
> a transpose cannot cut it (it makes the gather *strided*, 1.84× **slower** on CPU). The
> **genuine** byte-reducing lever is an **on-device gather** (emit the `index_select` inside the
> op recipe, dequant reads the K experts straight from the persistent `[E,…]` weight, no
> materialized K-copy) — **byte-exact-proven**, deletes ~10 ms/step of TPC gather work + 22.6
> GB/step HBM traffic. **BUT** the on-card `ab_KBUCKET.txt` discriminator already shows cutting
> the gather (all-32→routed-9) lands **FLAT at 68.8 ms** ⇒ bs=1 is **structure-bound**, the
> gather **overlaps the serial wall**, so the on-device-gather op is expected to recover **~0 of
> the served single-stream step** (bank it for **throughput**). The staged on-card A/B settles it.

---

## 1. What the 2 gather sites actually are (ground truth from source + trace)

The routed int4 MoE wrapper (`hpu-moe-ext/hpu_moe_ext/fused_expert_routed.py:439-444`) gathers
the K routed experts' **int4-packed** weights from the layer's persistent stacked `[E,…]`
tensors via `index_select(0, active)` **on the Python side**, then `.unbind(0)`-feeds them to the
single-recipe op (`moe_fused_expert_routed_backend_shared.h`), which dequants each on device:

```python
w13p = w13_packed.index_select(0, active)   # [E,H,2I/8] i32 -> [K,H,2I/8]   <- HOT SITE 1
w2p  = w2_packed.index_select(0, active)    # [E,I,H/8]  i32 -> [K,I,H/8]     <- HOT SITE 2
s13,s2,z13,z2 = ...index_select(0, active)  # the small scale/zp gathers (negligible)
```

**Real GLM-5.2-int4-experts-AutoRound dims (config.json), TP=8:** `H=6144, I=2048, 2I=4096,
GS=128, E=256/8=32 local/rank, top_k=8, K=8` (bs=1: `T*top_k=8`). Packed last-dims: `2I/8=512`,
`H/8=768`.

| site | tensor | per-expert | K=8 gather (1-way) | r+w | device µs (trace) |
|---|---|---:|---:|---:|---:|
| 1 | `w13_packed [E,H,2I/8]` i32 | 12.58 MB | 100.7 MB | 201.3 MB | **90.35 µs** |
| 2 | `w2_packed  [E,I,H/8 ]` i32 |  6.29 MB |  50.3 MB | 100.7 MB | **43.14 µs** |
| — | s13/s2/z13/z2 (scale+zp) | tiny | — | — | ~1.08 µs each (950 evts) |

**Trace re-derivation** (`/mnt/data1/recipe_cache/glm52-b1/decode_prof/glm_decode.json`,
re-parsed this pass): 1862 `gather_fwd_i32` events, all `model/3/mlp/experts/aten__index_select`
(the captured window holds only layer 3; the ×75/19 projection is the doc's). Core-deduped: **456
w13 events @ mean 90.35 µs** + **456 w2 events @ mean 43.14 µs** — **exactly the doc's
"90.3 µs + 43.1 µs/event."** The events fan across up to 15 TPC cores at one timestamp (already
parallelized); 90.35/43.14 µs is the **wall-clock of the bandwidth-bound copy**, not a per-core
serialization.

---

## 2. The relayout design — and why the transpose form is FALSIFIED

**CPU oracle:** `mmel/gather_relayout_oracle.py` (run with `$HOME/.venvs/m3calib/bin/python`).
Three byte-exact-gated tests on the **real shapes**:

### TEST A — byte-exact identity (the safety gate): **PASS**
Both candidate relayouts dequant **BIT-IDENTICAL** to the baseline row-major gather:
- **Transpose** (`w13_packed.permute(1,2,0)` → `[H,2I/8,E]` expert-FCD, gather along `-1`, permute
  back): gathered packed bytes == baseline AND **W13/W2 dequant bf16 bit-identical** (`torch.equal`
  on the `int16` view). ✅
- **Tight-buffer pre-gather** (alloc `[K,…]`, copy K rows): bit-identical (it *is* what
  `index_select` already produces). ✅

⇒ **A layout change is SAFE** — the dequant read is byte-exact under either relayout. The §7
correctness risk ("LOW, re-validate dequant read") is cleared.

### TEST B — byte-volume invariance + bandwidth ceiling (load-bearing): **PASS → FALSIFIES the transpose**
- The gather's byte volume is **invariant** under any layout that keeps all K experts' full int4
  weight: row-major `index_select(0)` already copies exactly K contiguous expert blocks with
  **zero waste**.
- **The device gather already runs at the HBM wall:** W13 = 201.3 MB (r+w) / 90.3 µs = **2.23 TB/s
  = 91 %** of the 2.45 TB/s Gaudi2 peak; W2 = 100.7 MB / 43.1 µs = **2.33 TB/s = 95 %**.
- A transpose does **not** reduce bytes; it makes the gather **strided** (read K of every E along
  the FCD), which **touches ≥ the contiguous baseline**. There is **no access-pattern slack** for a
  relayout to recover.

### TEST C — CPU copy timing (corroboration): **PASS**
Row-major `index_select(0)+clone` = **19.7 ms/call**; transposed `index_select(-1)+permute` =
**36.3–37.4 ms/call** — the transpose is **1.84× SLOWER** (strided gather + back-permute).

> **Verdict:** Lever 6's *transpose/FCD-align the packed weight* mechanism is **FALSIFIED on these
> shapes.** The 90.3+43.1 µs is the irreducible cost of *moving the bytes*, which row-major already
> does contiguously at the bandwidth ceiling. **The only way to cut these sites is to move FEWER
> bytes** — gather fewer experts (KBUCKET/routed-K, Lever 1), or **don't materialize the K-copy at
> all** (the on-device gather, §3).

---

## 3. The GENUINE lever — on-device gather (no materialized K-copy)

"Always find a way": the falsification of the *transpose* does not close the *site*. The real
cost the current path pays is the **materialized K-copy round-trip**:

- **Current (Python `index_select`):** read K source rows (100 MB) + **write the `[K,…]` copy to
  HBM** (100 MB) + the dequant **re-reads** that copy (100 MB) = **~300 MB/layer for w13** (3× the
  useful 100 MB). The 90.3 µs gather event *is* that write (and the read of the source).
- **On-device gather:** emit the `index_select` **inside the op recipe** (the op takes the full
  persistent `[E,…]` weight + the `active` index tensor; its gather output is a **NON-PERSISTENT
  SRAM-resident edge** feeding the dequant **directly**). The dequant reads the K experts **once**
  from HBM — **no copy write, no reread**. The 90.3+43.1 µs gather *events* fold into the dequant's
  read (which the kernel pays anyway). This is **exactly** the proven mechanism the **monolithic
  op already uses** (`moe_fused_monolithic_emit.h::emit_chunk_slice` slices the full `[E,…]`
  on-device into the dequant; "the slice output is a view into the recipe input, NOT a freed python
  intermediate" — `moe_fused_monolithic_backend_shared.h:22-25`), just with an `index_select`
  (arbitrary `active`) instead of a contiguous chunk slice.

**CPU oracle:** `mmel/gather_indevice_oracle.py`:
- **TEST A — byte-exact: PASS.** On-device gather → dequant is **BIT-IDENTICAL** to
  materialize-then-dequant for both W13 and W2 (it is the same `index_select`; the only change is
  *where* it executes — in-recipe vs Python — which does not touch the bytes).
- **TEST B — HBM traffic model:** per layer the on-device gather saves **201.3 MB (w13) + 100.7 MB
  (w2) = 302 MB**; ×75 MoE layers = **22.65 GB/step** of HBM traffic and **~10.0 ms/step** of TPC
  gather work (the 133.5 µs/layer gather events) **deleted**.

This is a real, byte-exact, banked design. Its build is the **TODO sibling op** the wrapper itself
scaffolds (`fused_expert_routed.py:622-681`): a `fused_moe` variant taking the full `[E,…]` +
`active`, emitting the gather + K expert subgraphs + weighted-sum as one recipe. The `_co()`
offset-0-clone hazard (`fused_expert_routed.py:452-463`, the relNorm-1e11 reinterpret risk) is
**moot** for the on-device path — there is no per-slice Python view to offset; the gather feeds the
dequant in-graph.

---

## 4. The HONEST reckoning — bs=1 is structure-bound (the on-card discriminator)

The doc's §2 files the gather as **"11.4 ms EXPOSED, almost fully exposed, a prime co-equal pole."**
The **on-card data already contradicts that for the served step:**

| on-card run | gather work | gap_med | tok/s | file |
|---|---|---:|---:|---|
| BASE2 / TOPK8 (served, all-32 gather) | 8 routed, 32 gathered | **68.8 ms** | 14.5 | `ab_BASE2.txt` |
| **KBUCKET=1:8** (routed-9 gather — cuts the gather ~3.5×) | 9 gathered | **68.8 ms** | 14.5 | `ab_KBUCKET.txt` |
| TOPK4 (half the dequant) | 4 routed | 73.4 ms | 13.6 | `ab_TOPK4.txt` |

**Cutting the gather all-32→routed-9 moved the served step by 0.0 ms.** Combined with TOPK4 (half
the dequant) being *slower*, this is the `L6_BUILD_PLAN.md §0` finding: **at bs=1 the 68.8 ms step
is structure-bound (the 78-layer serial-dependency + per-step issue), NOT gather/dequant-compute-
bound.** The gather is a large *device-busy* pole in the trace, but it **overlaps the serial wall**
(AIP ~17 % — the device idles *within* its own dependency chain at bs=1; the gather fills some of
that idle, so removing it just lengthens the idle, not the step).

⇒ **The on-device-gather op is expected to recover ~0 of the SERVED bs=1 step.** It is **not** a
single-stream lever. It is banked as:
1. **A throughput / concurrency lever** — at batch the gather copy **is** on the critical path
   (the device is busy, not idle-within-chain), so deleting the 22.6 GB/step + 10 ms/step gather
   work pays. (The monolithic/batched ops already chase this regime.)
2. **A recipe-segment reduction** — folding the Python `index_select` + `.unbind` into the op
   recipe removes a host op + a capture surface (helps the MMEL fence-collapse story, L6_BUILD_PLAN).

**Do not spend a custom-op build on this for single-stream** unless the on-card A/B (§5) shows the
gather *does* move the bs=1 step — which `ab_KBUCKET.txt` predicts it will not.

---

## 5. THE ORCHESTRATOR'S ON-CARD A/B (staged, NOT run here)

**Script:** `mmel/l6_gather_ab.sh` (syntax-checked; reuses the proven churn-safe `ab_arm.sh`).
**This is the cheap, NO-NEW-BUILD discriminator that decides the custom-op investment.**

```bash
# on the box, one card-acquiring container at a time (verify 8x768 before/after; no reboot):
bash mmel/ab_arm.sh glm52-b1timed   L6_GATHER_ALL32     # ARM A: served all-32 gather (baseline)
#   wait for 8x768, double-check
bash mmel/ab_arm.sh glm52-b1kbucket L6_GATHER_KBUCKET   # ARM B: routed-9 gather (KBUCKET=1:8)
```

Both env keys exist and are correctly wired (verified): `glm52-b1kbucket.env` has
`HPU_MOE_ROUTED_KBUCKET=1:8` + `HPU_STEP_TIMER=1`; `glm52-b1timed.env` has `HPU_STEP_TIMER=1` and no
KBUCKET (all-32). `ab_arm.sh` dumps the `[step-timer]` gap_med (all 8 ranks) + the MoE-path
engagement log.

**Q1 — gather-union re-profile (tests the doc's "11.4 ms exposed" claim).** Arm the decode
profiler on one short decode per arm, then parse card-free (the parse is in
`l6_gather_ab_SUMMARY.txt`):
```python
# per arm: count core-deduped w13(~90us)/w2(~43us) gather invocations from glm_decode.json
# GATE: KBUCKET arm should gather 9 (not 32) experts; per-event us stays ~90/43 (bandwidth-bound)
```
**Q2 — the decision (does the served step move?).** Diff ARM_A vs ARM_B steady-state gap_med:
- **Both ~68.8 ms** (the `ab_KBUCKET.txt` prior) → gather NOT on the bs=1 critical path →
  **DO NOT build the on-device-gather op for single-stream**; bank it for throughput. *(expected)*
- **ARM_B < ARM_A by >~3 ms** → the gather *does* expose on the bs=1 wall → build the
  on-device-gather op (`gather_indevice_oracle.py`'s byte-exact design), ~10 ms/step ceiling.

---

## 6. BLOCKERS / honest gaps (dig deeper)

| item | severity | the way through |
|---|---|---|
| **The relayout-as-stated (transpose) is FALSIFIED** | (resolved) | proven HBM-BW-bound by 2 CPU oracles + the trace; the transpose is strictly worse (strided). State it loudly; pivot to the on-device gather. **Done.** |
| **The genuine on-device-gather lever is expected ~0 for single-stream** | MED (caps the bs=1 win) | the `ab_KBUCKET.txt` flat result is the evidence; the staged A/B (§5) confirms on-card before any build. If confirmed, the lever is real for **throughput**, not single-stream — say so, don't overclaim. |
| **Building the on-device-gather op is a real C++ OpBackend effort** | MED (only if Q2 says build) | the scaffold exists (`fused_expert_routed.py:622-681`) and the mechanism is proven (`emit_chunk_slice` in the monolithic op) — an `index_select` node + the existing `emit_one_expert` K-fold. Byte-exactness is **already CPU-proven here**. Gate the build on Q2 (don't build a single-stream win that `ab_KBUCKET` says is ~0). |
| **Trace window is layer-3-only (×75/19 projection)** | LOW | the doc's standing caveat; the gather union is routing-independent in the all-32 baseline, so the per-layer site cost (90/43 µs) is the trustworthy number. The Q1 re-profile re-confirms on a fresh trace. |

**No blocker is final.** The transpose-relayout is dead, but that *clarifies* the site: it is a
bandwidth-bound copy, the only lever is fewer bytes, and the byte-reducing form (on-device gather)
is byte-exact-proven and banked — **for the regime where the gather is actually on the critical
path (throughput), not bs=1 single-stream where it overlaps the structural wall.** The on-card A/B
(`l6_gather_ab.sh`) is the cheap discriminator; **measure, don't model.**

---

## 7. FILES

- `mmel/gather_relayout_oracle.py` — **NEW.** CPU oracle: FALSIFIES the transpose relayout (3 tests,
  byte-exact + bandwidth-ceiling + CPU timing). ALL PASS, reproduced across seeds.
- `mmel/gather_indevice_oracle.py` — **NEW.** CPU oracle: the genuine on-device-gather design
  (byte-exact + HBM-traffic model + honest structure-bound reckoning). PASS.
- `mmel/l6_gather_ab.sh` — **NEW.** The orchestrator's staged on-card A/B (reuses `ab_arm.sh`;
  syntax-checked; both env keys verified wired). NOT run here.
- `mmel/GATHER_RELAYOUT_READY.md` — this doc. **NEW.**
- Read / grounded (UNCHANGED): `hpu-moe-ext/hpu_moe_ext/fused_expert_routed.py` (the gather sites
  + the on-device-gather TODO scaffold), `hpu-moe-ext/tpc_kernel/opbackend/moe_fused_expert_emit.h`
  (the dequant read of the packed weight), `…/moe_fused_expert_routed_backend_shared.h` (the K-fold
  op), `…/moe_fused_monolithic_emit.h` + `…_backend_shared.h` (`emit_chunk_slice` — the proven
  on-device-slice mechanism), `hpu_moe_ext/moe_wna16_hpu.py` (KBUCKET gate),
  `SINGLESTREAM_FORWARD_LEVERS.md §2/§7`, `L6_BUILD_PLAN.md §0` (structure-bound), `ab_KBUCKET.txt`
  / `ab_TOPK4.txt` / `ab_BASE2.txt` (the on-card discriminators),
  `/mnt/data1/recipe_cache/glm52-b1/decode_prof/glm_decode.json` (the gather trace).
