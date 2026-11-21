# GLM-5.2 decode "host tail" profile @ c32 — MEASURED on-box 2026-06-26

Serve: `glm52-autoroute-w4a8` (W4A8 monolithic int4→fp8 MoE, `MoE=ROUTED-FUSED-op(K=8)`,
all-expert at bs>1), TP=8, vocab 154,880, `--async-scheduling`, greedy (driver `temperature=0`),
no MTP. Engine **Running: 32 reqs** (c32 saturated server-side), gen ~89.6 tok/s.
Instrumentation: extended `hpu-moe-ext/.../decode_profiler_patch.py` step-timer with
`HPU_STEP_SPLIT=1` (per-method `perf_counter` on `_execute_model_generic` / `_run_sampling` /
`execute_model`), `HPU_PROFILE_DECODE` device-op trace, AIP/power telemetry, and py-spy
process/thread sampling. All numbers reproduced across two independent serves.

## 1. Per-step breakdown at c32  (step = 175.3 ms, 5.71 steps/s — rock-steady)

| component | value | how measured | notes |
|---|---|---|---|
| **device-forward (compute)** | **~30 ms** (≤32) | AIP 15–18% × 175ms; power 83–115W (≈idle ~90W) | compute-engine busy only ~17%; device is NOT compute/bandwidth-saturated |
| forward **host dispatch** | **43.3 ms** | step-split `_execute_model_generic` (all 8 ranks identical) | host enqueue of the whole forward incl. `compute_logits` + TP logits all-gather |
| sampler | **0.6 ms** | step-split `_run_sampling` | greedy argmax; device SAMPLER = 1 op/fwd |
| pre-step (`_update_states`+`_prepare_inputs`) | **0.1 ms** | step-split `execute_model` | negligible |
| output→host token copy (`.cpu()`/`.tolist()`) | **off critical path** | py-spy: `WorkerAsyncOutputCopy` thread idle in `queue.get()` | deferred to side stream + bg thread |
| **un-attributable host/sync tail** | **~130 ms** | step − (dispatch+device overlap) | see below — this IS the wall |

**The tail is NOT host-CPU-busy and NOT a single hot process.** py-spy (one-shot dumps,
all sample idle): API-server (pid 1) idle in uvloop; EngineCore (499) idle in
`_process_input_queue` `queue.get()`; all 8 workers idle in `shm_broadcast.dequeue()` poll;
async-copy thread idle. Device AIP 15–18%, power ≈ idle.

**What the ~130 ms actually is — launch/sync fragmentation (the wall):** the device-op trace
(`HPU_PROFILE_DECODE`, 40 fwd) shows per **forward**:
- **152,383 kernel invocations** (mostly tiny `fused_kernel_*` TPC elementwise: 50k+14k+11k+11k+8k…)
- **497 `synchronizeEvent` + 316 `enqueueWithExternalEventsExt`** = ~813 host↔device sync/enqueue points
- 10,584 GEMM, 3,160 MoE/gather, 3,125 collective ops (only **0.2%** device-time), 1 sampler op

497 syncs × ~0.25 ms host-launch latency ≈ **124 ms ≈ the tail**. The forward is dispatched in
43 ms but *executes* on-device spread over ~130 ms WALL at ~17% utilization because the
fragmented graph forces a host round-trip between kernel groups — the device can't run ahead
and the host is busy launching/syncing, so every process samples in a brief sync-wait.

**Gap split (sampler / output+detok / scheduler / sync-wait):**
- sampler = 0.6 ms (measured) · output-copy/detok = off-path, bg-thread (measured idle) ·
  scheduler/`_update_states` = 0.1 ms (measured) · **sync-wait = ~130 ms (the 497-sync forward wall + IPC) — DOMINANT.**

> The step-timer's `exec_med=174.9ms` on the output rank (TP0) is a **wrap-boundary artifact**,
> NOT 174.9 ms of sample_tokens work: py-spy shows TP0 idle in `dequeue` 30/30, and step-split
> shows only 43.3+0.6 ms of real sub-work. Ranks 1–7 read `exec=46.6 / gap=128.7`. Both views
> agree the worker does ~46 ms of work and waits ~129 ms.

## 2. The four suspects

1. **Async-overlap trap (#4442) — REAL IN EFFECT, but not the named mechanism.**
   Depth-2 batch queue IS wired (`max_concurrent_batches=2`, `step_with_batch_queue`,
   `WorkerAsyncOutputCopy` thread running). The *specific* #4442 trap (sample_tokens doing
   output/payload work on the critical path) is **NOT present** — the token `.cpu()` is deferred
   to a side stream + idle bg thread (img_runner.py:312/326). BUT depth-2 delivers ~1× not ~2×:
   step 175 ms vs ~46 ms worker work + ~30 ms device, device idle 82%, workers idle 74% → the
   pipeline does **not** overlap consecutive steps (EngineCore samples idle with an empty
   `batch_queue`). Evidence: vllm/v1/engine/core.py:534-553; py-spy all-idle; 175 ≫ 76.

2. **Per-step device→host sync (`.cpu`/`.item`/`.tolist`) — NOT REAL (mitigated).**
   `use_async_scheduling` path keeps tokens on HPU (`prev_sampled_token_ids`) and defers the
   host copy to `AsyncHPUModelRunnerOutput` (img_runner.py:292-334): `.to('cpu',
   non_blocking=True)` on `async_output_copy_stream`, blocking `.tolist()` in the
   `WorkerAsyncOutputCopy` bg thread — **py-spy shows that thread idle in `queue.get()`**, not
   in `synchronize`/`tolist`. Not on the critical path.

3. **TP all-reduce outside the captured graph — NOT REAL.**
   `PT_HPU_ENABLE_LAZY_COLLECTIVES=true` → collectives captured in-graph. Device trace: 3,125
   collective ops/fwd but only **0.2%** of device-time. Per-layer all-reduces + the
   `tensor_model_parallel_all_gather(logits)` (logits_processor.py:83, assembles [32,154880] on
   all ranks) are in-graph and cheap on-device.

4. **Sampler [B,154880] softmax/top-k/top-p + vocab all-gather — NOT REAL (this workload).**
   `_run_sampling` = 0.6 ms; device SAMPLER = 1 op/fwd (argmax). Driver is `temperature=0`
   greedy → the heavy [32,154880] sort is skipped. The logits all-gather happens every step but
   folds into the 43 ms dispatch / 0.2% device collective time.
   **CAVEAT:** a `temp>0` / top-p workload would add the [32,154880] sort — untested here.

## 3. Single highest-leverage fix

**Collapse the per-forward launch/sync fragmentation — full-forward HPU-graph capture +
kernel consolidation** (the "own-the-forward / whole-forward replay" already scaffolded in
`mmel/` Phase-1, proven coherent on-card).

- **Target:** `vllm_gaudi/v1/worker/hpu_model_runner.py::_execute_model_generic` (the
  `self.model.forward(...)` at ~img-line 3344 + `compute_logits`) and the graph wrap
  `_maybe_wrap_in_hpu_graph` / `HpuModelAdapter`, plus the per-step `htorch.core.mark_step()`
  fences inside `sample_tokens` (decode path ~img-lines 4196-4268) that break the forward into
  separately-launched islands. Goal: replay the entire decode forward (attention + all MoE
  layers + logits) as **one** captured graph so the **152,383 kernel launches and 497
  `synchronizeEvent`/fwd** collapse to a handful, letting the device run ahead instead of
  stalling for a host launch between every tiny kernel.
- **Why this and not the async-pipeline knob:** the ~130 ms tail is dominated by the 497-sync
  forward wall (124 ms estimate), and the device has 82% idle headroom — removing the
  per-kernel host round-trips lets the existing depth-2 async pipeline finally overlap.
- **Expected recovery:** each eliminated sync ≈ 0.25 ms; taking ~497 syncs → low-hundreds (or a
  single replay) targets **~50–100 ms/step** (175 ms → ~90–125 ms, ~1.4–1.9×). Honest bound:
  partial consolidation recovers proportionally; a full single-graph replay approaches the
  ~30 ms device-compute floor (~2×+). This is the same wall as `glm52-kernel-fragmentation-wall`
  / `vllm-banz-phase1-progress` and is the on-ramp that also unblocks suspect #1.

## Honesty notes / what is measured vs inferred
- MEASURED: step 175.3 ms; forward-dispatch 43.3 ms; sampler 0.6 ms; pre-step 0.1 ms; AIP
  15–18% + power 83–115 W; 152,383 kernels + 497 sync + 316 enqueue + 3,125 collective per fwd;
  all host processes idle in py-spy; async-copy thread idle; engine `Running:32`.
- INFERRED: device-compute ~30 ms (from AIP×step + idle power); the ~130 ms tail = the 497-sync
  forward wall (124 ms) + residual IPC — could not be split finer because EVERY host process
  samples idle (the latency is distributed across thousands of brief sync waits, not one hot
  frame), and `torch.profiler`'s chrome-trace export hangs on this 753B/HPU async path (ops.json
  per-op aggregation works; absolute ms is sum-of-overlapping-durations, used only for op COUNTS).
- The `_execute_model_generic` 43.3 ms is host DISPATCH wall (lazy mode), not pure device-busy.
