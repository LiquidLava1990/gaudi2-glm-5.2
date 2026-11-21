# MMEL Task #8 — Concurrency Multipliers: Design + Card-Free Code Prep

**Date:** 2026-06-21 · **Author:** card-free design pass (no accelerator; on-card sweep queued)
**Scope:** design + prototype the three concurrency multipliers for the Gaudi-2 giant-MoE serve and
validate everything that can be validated *without a card*. The on-card measurement is queued (§7);
nothing here is claimed measured.

Three multipliers, in priority order (highest measured leverage first):

1. **(a) On-the-fly int4→fp8 dequant for the MME at batch** — the route-b win (M3-measured 3.6–5×),
   NEVER fp8-resident (fp8-resident OOMs the KV at 753B).
2. **(c) Async scheduling** — overlap host scheduling/sampling with device compute.
3. **(b) EP all-to-all (dispatch/combine) overlap with compute.**

> Ordering rationale: route-b is the **only one with a measured multiplier on this stack** (M3:
> 39.9/63.4/90 tok/s @ c=10/30/50 vs int4 10.6/17.4/17.6 — `minimax-m3/notes/reviews/fp8-push-concurrency.md`).
> Async scheduling is a *real, wired knob* (`--async-scheduling`, `HPU_ASYNC_REPLAY`) but its
> single-stream effect is gated on lazy capture; at concurrency it is additive on top of (a).
> EP-overlap is the smallest and riskiest: on **this** stack the "all-to-all" is actually a DP
> all-gather (dispatch) + reduce-scatter (combine), and the all-reduce wire time is **~0.5% of the
> step** (`hpu_communicator.py:56-59` leakmap) — so EP-overlap's *theoretical* ceiling is small and it
> is included mainly to (i) keep the collective off the critical path under deep concurrency and
> (ii) document why the bigger overlap knobs (`VLLM_ROW_PARALLEL_CHUNKS`) do NOT apply to the MoE.

---

## 0. Grounding (every claim below traces to one of these)

| Source | What it pins |
|---|---|
| `hpu-moe-ext/hpu_moe_ext/fp8_routed_moe.py` | the fp8 cast/gemm convention; fn-vs-fnuz 2× trap; `_quant_act_fp8`/`_quant_weight_fp8`; per-token act / per-tensor & per-channel weight scales |
| `hpu-moe-ext/tpc_kernel/opbackend/moe_fused_expert_fp8_backend.cpp` | the in-graph fp8 node graph (§6); per-channel weight (`reduce_max dim=0 /240`) + per-token act (`/240`); DIRECT (precomputed `s_fp8`) vs TWO-HOP (in-graph amax) paths |
| `Gaudi2_Kernel/KERNEL_ARCHITECTURE.md` §6 | fnuz max **240** not 448; double-quant relNorm floor (per-tensor ~6.4e-2); fp8 is a memory/throughput option |
| `minimax-m3/int4_to_fp8_load.py` | the **per-output-channel** int4→fp8 load transform; its CPU mirror proves added error sits *at the fp8 floor*, ~2× below the per-tensor floor |
| `minimax-m3/m3_expert_runtime_patch.py` | route-b runtime: routed-K (decode) vs all-expert (prefill) loops; `index_select(0, active)`; `_co` clone discipline |
| `minimax-m3/notes/reviews/fp8-push-concurrency.md` | the measured 39.9/63.4/90; what caps the climb (mns, serialized prefill); fp8 trades context for concurrency |
| `minimax-m3/notes/reviews/fp8-moe-gate.md` | the **stock NATIVE fp8 MoE path** exists: `VllmMixtureOfExpertsOpFP8PerChannel` → `mixture_of_experts.fp8` (no dequant); `VLLM_HPU_FORCE_CHANNEL_FP8=true` default |
| `_src/vllm_gaudi/distributed/device_communicators/hpu_communicator.py` | EP `dispatch` (no-op pass-through) + `combine` (reduce_scatter + pre-mark_step); AR mark_step lever (`HPU_AR_COMM_MARKSTEP`); leakmap fence numbers |
| `_src/vllm_gaudi/v1/worker/hpu_dp_utils.py` | `dispatch_tensor` = `all_gather_into_tensor` across DP/EP group |
| `_src/vllm_gaudi/ops/hpu_fp8.py:235-256` | the dispatch→moe_op→(combine) sequence the MoE forward takes under DP/EP |
| `_src/vllm_gaudi/v1/worker/hpu_model_runner.py` | `use_async_scheduling` (`:1250`), async-output buffer (`:1255-1262`), async-spec gate (`:1260-1262`) |
| `_src/_vllm_gaudi_asyncsnap/.../hpu_model_runner.py:855-863` | `HPU_ASYNC_REPLAY` → `wrap_in_hpu_graph(asynchronous=True)` (the device-side async replay knob) |
| `Gaudi2_Kernel/Gaudi2_Optimization_Guide.md` §A | host-dispatch root cause (91K launches/tok); `--async-scheduling` is the V1 overlap path; `VLLM_ROW_PARALLEL_CHUNKS` overlaps RowParallel AR but **NOT MoE experts** |
| `Gaudi2_Kernel/PROJECT_FINDINGS.md` | EP all-to-all cost in the giant-MoE context; fabric is the deep-concurrency wall |

**The bf16 ban (PROJECT_FINDINGS):** storage int4/fp8 only; compute **fp8 always**; bf16 banned as
storage and as a *dequant intermediate of record*. The one tolerated bf16 is the **transient**
int4→bf16 dequant *inside* the fp8 cast round-trip (the only proven `convert_from_uint4` out_dtype),
freed in the same recipe — that is not a stored/resident bf16 weight.

---

## (a) On-the-fly int4→fp8 dequant for the MME at batch

### a.1 What "on-the-fly, NEVER resident" means and why

Three places an int4 expert can become fp8:

| Mode | When fp8 made | HBM footprint | Status |
|---|---|---|---|
| **fp8-resident** | once at load; fp8 weights stored | **~471 GB (M3) / ~1 TB (1T)** — *OOMs the KV at 753B* | **REJECTED** (brief; `giant-moe-serving.md` §4/§6) |
| **int4-resident + on-the-fly fp8** | per step, per *routed/active* expert | int4 (~285 GB M3) resident; fp8 is a **transient** per-expert tensor freed each step | **CHOSEN** |
| **int4→bf16 (stock WNA16)** | per step, per expert, bf16 MME | int4 resident; bf16 transient; **no fp8** | the slow baseline (≈98% decode = the dequant tax) |

The brief's hard constraint: **fp8-resident OOMs**. So the win must keep **int4 resident** and
materialize fp8 only transiently, per expert, per step. That is exactly route-b's structure and
exactly `int4_to_fp8_load.py`'s numerics — except the conversion happens *in the forward* (on-the-fly)
rather than at load. Two on-the-fly shapes, both already prototyped:

- **DIRECT int4→fp8** (the cheapest): fold `1/s_fp8` (precomputed per-channel at load, a tiny
  `[2I]`/`[H]` f32 vector — *not* a weight) into the int4 group scale so the dequant emits fp8 in
  ONE hop, no bf16 weight ever formed. This is the `_direct` path in `fp8_routed_moe.py:706` and the
  DIRECT path in `moe_fused_expert_fp8_backend.cpp:84-97`.
- **TWO-HOP int4→bf16→fp8** (the robust fallback): `convert_from_uint4(out_dtype=bf16)` (the only
  proven out_dtype) → in-graph amax → `cast_to_fp8_v2(1/s)`. bf16 is transient, freed by the
  per-expert `mark_step`. This is the default path in both files.

> Only the **DIRECT** path satisfies the strict bf16 ban with zero bf16-of-record. TWO-HOP forms a
> transient bf16 weight; it stays as the *fallback* until DIRECT is on-card-validated against the
> fused fp8 .so (the gate). The on-the-fly fp8 tensor itself is `[in,out]` per expert — for GLM
> w13 `[6144,4096]` fp8 = 24 MiB, w2 `[2048,6144]` = 12 MiB; at K=8 routed that is ~288 MiB peak,
> dwarfed by KV. *That* is why on-the-fly fits where resident does not.

### a.2 The scale convention (the load-bearing correctness fact — fn-vs-fnuz)

This is the single thing most likely to silently corrupt the model, so it is restated exactly as the
proven path encodes it (`fp8_routed_moe.py:43-94`, `KERNEL_ARCHITECTURE.md` §6):

- HW fp8 element = `float8_e4m3**fnuz**` (exponent bias 8, **max 240**). The dtype handed to the ops
  is `float8_e4m3**fn**` (bias 7, max 448). The HW maps fn→fnuz internally.
- `FP8_MAX = 240` (fnuz), **never 448** — using 448 lets the cast push reals past the true e4m3
  range → NaN/inf.
- **FORWARD (recovery) scale** `s` such that `real ≈ fp8 * s`, with `s = (|data|.max + eps) / 240`.
- The **cast** packs with `1/s`: `cast_to_fp8_v2(data, 1/s)`. The **gemm** recovers with `s`:
  `fp8_gemm_v2(..., A_scale_inv=s_x, B_scale_inv=s_w)`. Despite the `_inv` name, the live call sites
  pass the FORWARD `s`. The `1/s` (cast) and `s` (gemm) **cancel the fn↔fnuz 2× factor** — that is
  the whole reason the proven `apply_fp8_linear_hpu`/`dynamic_quant` path is correct.
- **NEVER** `convert_from_uint4(out_dtype=fp8)` directly: it WRITES fp8 bits from the int4 math and
  the next read reinterprets them at the 2× factor with nothing to cancel → the historical
  `fp8_norm ≈ 2.06 × ref_norm` bug. (DIRECT path avoids this differently — it folds `1/s_fp8` into
  the *group scale* so the dequant's fp8 write is already pre-divided by `s_fp8`, and the gemm's
  `scaleB=s_fp8` recovers it; the cast/gemm round-trip is preserved.)

Scale **granularity** (matters for accuracy, and is the difference between route-b and the
per-tensor toggle):

| Operand | Granularity | Shape | Source |
|---|---|---|---|
| activation `x` | **per-token** (per row) | `[T,1]` f32 | `_quant_act_fp8` / cpp `(Xa)` |
| weight (route-b/native) | **per-output-channel** | `[1,2I]` / `[1,H]` f32 | `int4_to_fp8_load.py`; cpp `(1b)/(5b)` |
| weight (cheap toggle) | per-tensor | `[1]` f32 | `_quant_weight_fp8` (looser, ~6.4e-2 floor) |

The native stock op (`mixture_of_experts.fp8`) consumes **per-channel** weight scales; route-b's
on-the-fly path must produce per-channel to match it (and to stay below the per-tensor floor).
`conc_fp8_dequant.py` validates BOTH granularities card-free and reports the gap.

### a.3 Where on-the-fly fp8 plugs in — two serve paths

1. **Stock native path (preferred, no kernel build):** keep int4 on disk, convert int4→fp8
   **per-channel at load** into the layer's fp8 weight stacks, and let
   `VllmMixtureOfExpertsOpFP8PerChannel.forward` run `mixture_of_experts.fp8` — *but that is
   fp8-resident and OOMs at 753B.* So at 753B the native op must be fed **on-the-fly**: gather the K
   routed (decode) or all-E (prefill) int4 experts, DIRECT-dequant to fp8 per expert, and call the
   native fp8 GEMM. This is `m3_expert_runtime_patch.py`'s route-b structure applied to GLM/giants.
2. **Fused fp8 op (`hpu_moe_ext_fp8`, the .so):** `fp8_fused_moe` does the whole expert in ONE
   captured recipe against the live int4 weights (DIRECT or TWO-HOP), zero per-step fp8 Python. This
   is the lowest-overhead on-the-fly path *if* the .so validates on-card (the gate;
   `KERNEL_ARCHITECTURE.md` §6 ships it as a "compile-ready scaffold").

`conc_fp8_dequant.py` is the **driver/dispatcher prototype**: it picks routed-K vs all-expert from
`(T, top_k, K)`, picks DIRECT vs TWO-HOP from whether per-channel `s_fp8` was precomputed, and
defines the exact tensor handoff (shapes/dtypes/scale slots) for both the native op and the fused op,
*without* importing torch. It is the place the on-card wiring reads from.

### a.4 Concurrency mechanism — WHY this is the multiplier

At **batch=1** fp8 buys ≈0 (host-bound; MoE is ~0.16 ms of a ~127 ms step — `kimi-maximize-strategy.md`
§52). The win is **at concurrency**: int4 *serializes* the expert stage (every token, every step,
ALL local experts dequant int4→bf16 — the measured ~98% decode tax — so `max-num-seqs` was **inert**
past 64 on int4). On-the-fly fp8 removes that per-token nibble-unpack: the native fp8 MME consumes
the (transiently-built) fp8 weight at ~2× and **batch capacity becomes a live lever again**
(`fp8-push-concurrency.md` §2). The decode path is cheap routed-K(=top_k); the **all-expert prefill
loop** is the remaining tax, so the concurrency sweep (§7) raises `max-num-seqs` and trades
`max-model-len` for batch (fp8's smaller weight footprint costs KV, so context↓ buys concurrency↑).

---

## (c) Async scheduling — overlap host scheduling with device compute

### c.1 The problem it attacks

Single-stream decode is **host-dispatch bound**: 91,020 kernel launches/token, device idle ~85–98%
of every step waiting on the host to (i) prepare the next step's inputs and (ii) run the sampler/
output path *after* the forward (`Gaudi2_Optimization_Guide.md` §A; PROJECT_FINDINGS root cause).
Two distinct host serializations:

- **Pre-forward:** `_prepare_inputs` builds positions/slot_mapping/block tables on the host *before*
  the forward can launch.
- **Post-forward:** the sampler + `output.synchronize()+.tolist()` (GIL block, ~4.2 ms/tok §C) run
  *after* the forward, on the critical path.

### c.2 The wired knobs (both already exist — this is wiring + sweep, not new kernels)

1. **`--async-scheduling`** (V1 path; `hpu_model_runner.py:1250 use_async_scheduling`). When on:
   - the model-runner keeps an **async-output buffer** (`:1255-1257`, pinned) so the previous step's
     output copy/materialization is deferred off the critical path;
   - input prep for step N+1 can overlap step N's device work (the scheduler issues N+1 while N runs).
   This is the **host-overlap** half. Default-on in the qwen champion configs; the EP-s256 run shows
   it can *destabilize* at very high concurrency (c100/200 → 0 tok/s in
   `qwen36_tp8_ep_s256_*.md`), so the sweep must find the stable ceiling, not assume it.

2. **`HPU_ASYNC_REPLAY=1`** (`_vllm_gaudi_asyncsnap/...:855-863`). Flips the captured HPU-graph replay
   from **synchronous** (worker blocks in `replayV3` until the whole forward drains on device — the
   190 ms MTP floor, 82% idle) to **asynchronous** (`wrap_in_hpu_graph(asynchronous=True)`: replay
   queues and returns, so the worker issues forward N+1 while N runs on device). This is the
   **device-side** async half and is the one that directly attacks the "device starves between
   replays" floor. Gated; default-off = byte-identical.

3. **Async-spec interaction (a hard gate, must not be violated):**
   `use_async_spec_decode = use_async_scheduling and speculative_config is not None`
   (`:1260`), and there is an `assert not self.use_async_spec_decode` guard (`:1262`) in stock —
   i.e. **async scheduling + spec decode together is asserted-off** unless the asyncsnap variant's
   deferred-host-materialization machinery (`_async_spec_*`, `:1329-1352`) is the one running. The
   memory note `glm52-single-stream-rootcause` says async+spec is the *chosen* path and the
   Step-a device-rejection-sampler is done+validated. So: **on the asyncsnap image** async+spec is
   intended; **on stock** it is asserted-off. The design must read which image is live before
   enabling both (§7 step lists the guard check first).

### c.3 Dependency analysis (what may overlap, what must not)

The single per-step dependency chain that async scheduling reshapes:

```
   step N:   prep_inputs_N  →  forward_N (device)  →  sample_N  →  output_copy_N (→ host)
                                                          │
   step N+1:                    prep_inputs_(N+1)  ──overlap with forward_N (async-sched)
   step N:   output_copy_N  ──overlap with forward_(N+1) (async-output buffer)
```

- **SAFE to overlap (async-sched):** `prep_inputs_(N+1)` with `forward_N`. Inputs for N+1 do **not**
  depend on N's *device output* for greedy steady-state decode in vLLM V1 — the next token is the
  sampled id, but the block tables / positions / slot mapping are scheduler-side and known once N's
  request set is fixed. (Spec decode breaks this: the *accepted count* of N feeds N+1's grid — hence
  the async-spec guard and the deferred-materialization in asyncsnap.)
- **SAFE to overlap (async-output / async-replay):** `output_copy_N` (D2H) with `forward_(N+1)`
  device work — different engines (PDMA vs MME/TPC), classic copy/compute overlap.
- **MUST NOT overlap / ordering hazards:**
  - `sample_N` reads `forward_N`'s logits → hard RAW dep, no overlap (but can be folded into the
    captured graph — lever C in the guide — to remove its host launches).
  - **fp8-KV store→bf16 readback** is per-step dynamic-scale dependent (§B) — a hidden serialization;
    static KV scale removes the readback dep (orthogonal but stacks).
  - the async-output buffer is **pinned** and single-deep: step N+2 cannot start its copy until N's
    is consumed → the buffer depth bounds how far ahead the host may run. (vLLM uses depth-1; deeper
    needs more pinned buffers — a knob, not a redesign.)

### c.4 Why async-scheduling is a *concurrency* multiplier (not just single-stream)

At concurrency the host critical path (prep + sample + output) is paid **once per step for the whole
batch**, but it does not shrink with batch — so as the batch widens, the *device* work per step grows
while the *host* serial work stays fixed. Overlapping the host work behind the device forward is
therefore worth **more** as concurrency rises (the fixed host cost is amortized AND hidden). This is
why `--async-scheduling` is in every qwen champion config. The risk is the c100/200 instability
(buffer/scheduler pressure) — the sweep brackets it.

`conc_async_overlap.py` is the prototype: a pure-Python **dependency-graph model** of the per-step
pipeline that (i) encodes the SAFE/UNSAFE edges above as data, (ii) simulates the overlapped vs
serial wall for given (host_ms, device_ms, buffer_depth, spec_on) to **predict** the speedup and the
break-even, and (iii) asserts the async-spec guard so a bad config is caught card-free.

---

## (b) EP all-to-all (dispatch/combine) overlap with compute

### b.1 What the "all-to-all" actually IS on this stack (decisive)

On vllm-gaudi the EP MoE collective is **NOT** a token-permuting all-to-all. It is
(`hpu_communicator.py` + `hpu_dp_utils.py` + `hpu_fp8.py:235-256`):

```
   dispatch:  x, topk_ids, topk_weights  ──all_gather_into_tensor──►  [dp_world*T, ...]   (every rank gets ALL tokens)
   compute :  moe_op(all gathered tokens, LOCAL experts)            (each rank runs its local experts on all tokens)
   combine :  reduce_scatter_tensor(per-rank-summed hidden)         (sum across ranks, scatter back to this rank's tokens)
```

- `dispatch` in `HpuCommunicator` is a **no-op pass-through** (`:130-140`); the real gather is
  `dispatch_tensor → all_gather_into_tensor` invoked inside the MoE method
  (`hpu_fp8.py:239/242/245`). So "dispatch" = **all_gather**.
- `combine` = **reduce_scatter** (`hpu_communicator.py:158-161`) with a `mark_step()` *before* it
  (`:143-144`).
- This is the "naive/replicated" EP: each rank holds all local experts and computes them on the full
  (gathered) token set. There is no per-expert token routing across the wire.

**Cost reality (from the leakmap, `hpu_communicator.py:56-59`):** on live GLM-5.2 TP8 decode the
*all-reduce wire/kernel* time is **3.2 ms/step (~0.5%)**; the floor is the **~633 per-recipe reclaim
fences (synchronizeEvent, 319 ms/step, 50.6%)**. So the collective **bytes** are cheap; the host
**fences** are the wall. → **EP-overlap of the collective compute has a small ceiling** (you can hide
at most ~0.5% of the step), and the *real* EP-related win is **deleting the mark_step fences around
the collective**, which is what MMEL (the device command buffer) is for, and what
`HPU_AR_COMM_MARKSTEP=0` partially probes. This is the honest framing — EP-overlap is a latency-under-
load smoother, not a throughput multiplier on its own.

### b.2 Dependency analysis (the overlap opportunities and the hazards)

Per MoE layer, the dependency chain is:

```
   router_logits ─► topk(ids,weights) ─► dispatch(all_gather x,ids,weights) ─► moe_op(experts) ─► combine(reduce_scatter) ─► residual_add
```

Overlap opportunities (what CAN be hidden), ranked:

1. **all_gather(topk_ids) ∥ all_gather(topk_weights) ∥ all_gather(x):** these three dispatches are
   **independent** (no data dep among them) and currently issued **sequentially**
   (`hpu_fp8.py:239,242,245`). They can be (a) issued back-to-back so their wire transfers pipeline,
   or (b) **fused into one all_gather** of a concatenated `[x | ids_as_x | weights_as_x]` buffer (one
   collective instead of three → one fence instead of three — and fence-count is the real cost).
   *This is the single most concrete EP-overlap lever on this stack* and it attacks the fence wall,
   not just the bytes.
2. **all_gather(x) ∥ router/topk of the gathered tokens?** No — topk is computed *before* dispatch
   on local tokens, then the ids are gathered. The gather of x can, however, overlap the **tail of
   the previous op** (e.g. the attention all-reduce of the same layer) since x is ready before the
   experts run.
3. **combine(reduce_scatter) ∥ next layer's input prep / norm:** the reduce_scatter output feeds the
   residual add; the *next* layer's RMSNorm of the residual is the consumer. The reduce_scatter can
   overlap any host-side prep that does not read its result.

Hazards / MUST-NOT:

- **moe_op depends on ALL three dispatches** (x, ids, weights) — it is a join; compute cannot start
  until the gather completes. So you cannot overlap the experts with their *own* dispatch; you can
  only overlap dispatch with *upstream* work and shrink the dispatch to one collective.
- **combine depends on moe_op** (RAW) — no overlap of combine with its own experts.
- **`mark_step()` before reduce_scatter** (`:143-144`) and **before all_reduce** (`:85-86`) are
  recipe **segmenters**; removing them (`HPU_AR_COMM_MARKSTEP=0`) changes only segmentation, not
  values (greedy byte-exact preserved — `:64-65`), but **only pays off once the MoE-monolithic and
  layer-boundary breakers are also gone** (`:62-63`). So EP-fence-deletion is **coupled to MMEL**,
  not a standalone Python win.
- **Fabric is the deep-concurrency wall** (PROJECT_FINDINGS: degraded fabric caps ~11–27 tok/s
  regardless of concurrency; clean ~366 agg). EP-overlap cannot beat a flapping link — the
  port-10/socket-0 defect (memory `gaudi-fabric-defect-rma`) gates any 8-way collective number. The
  sweep must run **only on a clean-fabric idle box** and record `local_faults`/toggles deltas.

### b.3 The overlap design (what `conc_ep_overlap.py` encodes)

A pure-Python **dependency-graph + collective-cost model** that:
1. encodes the dispatch/compute/combine DAG with the edges above as data (nodes = {topk, gather_x,
   gather_ids, gather_w, moe_op, reduce_scatter, residual}, edges = the RAW deps);
2. computes, for a given (n_layers, gather_bytes, rs_bytes, moe_compute_ms, fence_ms, dp_world), the
   **critical path** under three policies — (P0) stock sequential+fenced, (P1) fused-gather (3→1
   collective, 3→1 fence), (P2) fused-gather + fence-deleted (the MMEL-coupled ceiling) — and reports
   the predicted per-step wall and the **fence count** for each (fence count is the decisive metric);
3. **validates the DAG is acyclic and the join/RAW invariants hold** (the card-free correctness
   check — a bad overlap policy that violates a RAW edge is caught here, not on the card).

---

## 6. Card-free validation performed (what is proven here, with no accelerator)

Two validators, both runnable now (`python3 mmel/conc_fp8_dequant.py --validate` and
`python3 mmel/conc_ep_overlap.py --validate`; the async model is `--validate` on `conc_async_overlap.py`):

### V1 — fp8 fnuz round-trip math vs the kernel's convention (`conc_fp8_dequant.py`)
A self-contained **pure-numpy `float8_e4m3fnuz` emulator** (bias 8, max 240, 3 mantissa bits,
round-to-nearest-even, no torch / no ml_dtypes) reproduces exactly what the proven kernel does:
- **fn-vs-fnuz cancellation:** `dequant(cast(W, 1/s)) * s ≈ W` for a per-tensor, per-channel, and
  per-token `s = |.|.max/240`. Proves the cast(`1/s`)↔gemm(`s`) round-trip cancels the 2× factor and
  that **240 (not 448)** is the value that keeps values in-range (the 448 variant is shown to clip/inf).
- **DIRECT == TWO-HOP:** folding `1/s_fp8` into the group scale (DIRECT) gives byte-identical fp8 codes
  to dequant→bf16→cast (TWO-HOP) — proving the on-the-fly DIRECT path is numerically the proven path.
- **double-quant floor:** int4→fp8 added relNorm is measured per-tensor (~6e-2, matching the §6
  ~6.4e-2 floor) and **per-channel** (≪, ~few e-3, matching `int4_to_fp8_load.py`) — proving route-b's
  per-channel scale is mandatory to stay below the floor.
- **the historical 2× bug reproduced:** the asymmetric `int4→fp8-directly` path is shown to inflate
  the down-proj output ~2× (the `fp8_norm ≈ 2.06×` failure), confirming the "never out_dtype=fp8" rule.

### V2 — EP-overlap dependency analysis (`conc_ep_overlap.py`)
- builds the dispatch/compute/combine DAG, asserts it is **acyclic** and that the **join** (moe_op ←
  {x,ids,w}) and **RAW** (combine ← moe_op) invariants hold;
- proves policy P1 (fused gather) reduces the **fence/collective count 3→1** with the **same**
  reachability (no dropped dependency), and that P2 (fence-deleted) preserves the DAG edges (only the
  `mark_step` segmenters are removed) — i.e. the overlap is *legal*, not just faster on paper;
- reports the predicted critical-path wall + fence count per policy from the leakmap numbers
  (collective ~0.5%, fences ~50%) so the on-card sweep has a quantitative prior.

### V3 — async-scheduling dependency model (`conc_async_overlap.py`)
- encodes the per-step pipeline DAG (prep_N → fwd_N → sample_N → copy_N; prep_(N+1) ∥ fwd_N;
  copy_N ∥ fwd_(N+1)) and the **async-spec guard** (asserts spec+async is rejected unless the
  deferred-materialization flag is set);
- simulates overlapped vs serial wall for (host_ms, device_ms, buffer_depth, spec_on) and reports
  the predicted speedup + break-even + buffer-depth bound — a card-free prior for the §7 sweep.

> **What is NOT proven card-free (and is honest about it):** absolute tok/s, the real fence count on
> *this* model, whether `--async-scheduling` destabilizes at c100/200 here, whether the fused-gather
> actually drops the on-card fence count, and whether the fused fp8 .so's param structs are correct.
> All four are §7 on-card steps.

---

## 7. ON-CARD CONCURRENCY-SWEEP STEPS (queued — run on a clean-fabric idle box, one config at a time)

> **Hard gates first (memory rules):** (i) `vllm-active` must be drained + cards idle (affinity-deadlock
> rule); (ii) confirm clean fabric — idle×2 with `local_faults`/toggles Δ≈0 on socket-0 ports
> (gaudi-fabric-defect-rma); (iii) triple-check every run (engage-confirm + measure + re-run/baseline)
> and every change (build + adversarial checker + on-card byte-exact) per the triple-check rule.
> **Decisive metric throughout = aggregate tok/s at the concurrency knee AND the per-step fence count**
> (not just wall) — the leakmap says fences are 50% of the step.

### Step 0 — baselines (no change) — *establishes the control*
- 0a. int4 control sweep: `max-num-seqs` {16,64,128} × `gpu-mem-util` {0.90,0.94}, concurrency
  {1,10,30,50}. Expect mns **inert** past 64 (reproduces the M3 int4 curve 10.6/17.4/17.6). This is
  the number on-the-fly fp8 must beat.
- 0b. record per-step fence count (`HPU_AR_FENCE_COUNT=1`) and util at each concurrency.

### Step 1 — (a) on-the-fly int4→fp8, the route-b multiplier — *the headline*
- 1a. **TWO-HOP first (robust):** enable the route-b on-the-fly path (decode routed-K, prefill
  all-expert), per-channel weight scale, per-token act. Sweep concurrency {1,10,30,50}; expect the
  M3-shaped 3.6–5× lift (~40/63/90-class *relative to the int4 control*, model-scaled). Gate: coherent
  output (3 canary prompts byte-stable), relNorm sane.
- 1b. **DIRECT next (the bf16-ban-clean, cheapest):** precompute per-channel `s_fp8` at load, fold
  `1/s_fp8` into the group scale, on-the-fly DIRECT dequant. A/B vs 1a: must be **≥** 1a tok/s
  (one fewer hop) and byte-near (relNorm within a few e-3). Gate: DIRECT==TWO-HOP coherence.
- 1c. **fused fp8 .so (`hpu_moe_ext_fp8`):** validate the param structs on-card (the §6 scaffold
  gate), then A/B `fp8_fused_moe` (one captured recipe/expert) vs the Python route-b loop. Expect the
  loop's per-expert dispatch/mark_step overhead gone. Gate: relNorm ~6e-3, lazy capture confirmed.
- 1d. **config sweep on the winning fp8 path** (the actual concurrency lever): `max-num-seqs`
  64→128, `VLLM_DECODE_BS_BUCKET_MAX=128`, trade `max-model-len` (8192→4096→3072) for batch, util
  0.94. Target the c≈80–100 knee. Set `max_model_len × max_num_seqs ≲ KV_pool_toks`. Expect the
  climb to flatten at **serialized 2K prefill**, not KV — confirm by watching prefill-stream gaps.

### Step 2 — (c) async scheduling — *additive on top of the fp8 batch*
- 2a. **guard check FIRST:** read the live image — if stock, `assert not use_async_spec_decode` is
  active → async+spec is OFF; if asyncsnap, the deferred-materialization path is available. Do NOT
  enable both on stock.
- 2b. `--async-scheduling` on the winning fp8 config; sweep concurrency {30,50,100,200}. Watch for the
  EP-s256 instability (c100/200 → 0 tok/s in the qwen report) — find the **stable** ceiling. A/B vs
  async-off at each concurrency.
- 2c. `HPU_ASYNC_REPLAY=1` (asyncsnap image, lazy capture): A/B the synchronous→asynchronous replay.
  Expect the device-starve floor to lift (the 190 ms MTP-style idle). Byte-exact gate (default-off is
  byte-identical, so any divergence = bug).
- 2d. async-output buffer depth: if c100+ is buffer-bound (host outrunning a depth-1 pinned buffer),
  probe depth-2. Gate: no stale-output corruption.

### Step 3 — (b) EP dispatch/combine overlap — *the fence smoother (smallest, MMEL-coupled)*
- 3a. **fused gather (P1):** replace the three sequential `dispatch_tensor` all_gathers
  (`hpu_fp8.py:239/242/245`) with ONE all_gather of a packed `[x|ids|weights]` buffer. Measure the
  per-step **fence count** (must drop by ~2/layer) and aggregate tok/s. Gate: byte-exact (same
  gathered values, just one collective).
- 3b. **fence deletion (P2, MMEL-coupled):** `HPU_AR_COMM_MARKSTEP=0` *together with* the MoE-monolithic
  (#4) and layer-boundary (#8) breakers removed (per `:62-63` this only pays off jointly). Measure the
  fence count drop and wall. Gate: greedy byte-exact (segmentation-only change).
- 3c. fabric attribution: at the deep-concurrency knee, log `local_faults`/`pcs_link_toggles` deltas
  (180 s window — delayed-onset flap rule). If the climb is fabric-capped (~11–27 plateau), STOP and
  flag hardware — no software beats a flapping 8-way collective.

### Step 4 — stacked ceiling — *the combined number*
- 4a. on-the-fly fp8 (Step 1 winner) × async-scheduling (Step 2) × fused-gather (Step 3a), at the
  c≈80–100 knee. Predicted territory: route-b 3.6–5× × async overlap × fewer fences → the
  ~130–180 agg `fp8-push-concurrency.md` ceiling, stacking with MMEL fence-deletion (the separate 2×).
- 4b. record the decisive trio per concurrency: **aggregate tok/s, per-step fence count, fabric Δ.**
  Triple-check the winning config (re-run, baseline, byte-exact canaries) before recording as the
  serve config.

---

## 8. Files in this prep

| File | What it is | Card-free check |
|---|---|---|
| `mmel/concurrency_design.md` | this design | — |
| `mmel/conc_fp8_dequant.py` | on-the-fly int4→fp8 driver/dispatcher spec + **pure-numpy fnuz validator** (V1) | `--validate` |
| `mmel/conc_async_overlap.py` | async-scheduling **dependency model + simulator** (V3) + the guard | `--validate` |
| `mmel/conc_ep_overlap.py` | EP dispatch/combine **DAG + collective-cost model** (V2) | `--validate` |

None of these touch `mla_decode*`, `route2_chain*`, or `capture_*.py` (per the brief). They import
torch **lazily** (only inside the on-card-only functions) so they run on this host with numpy alone.
