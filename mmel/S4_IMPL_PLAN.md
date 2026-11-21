# S4 — async layer-pipeline over the MMEL static-chain MoE tail (design + draft, DO NOT edit live mmel_*.py)

**Date 2026-06-23. Card-free DESIGN ONLY.** A serve is actively using the live
`vllm-gaudi-patch/v1/worker/mmel_*.py`; this file does NOT edit them. It is the
implement-from plan for **S4 = overlap consecutive decoder layers' MoE-tail compute
on a SECOND Synapse stream, ordered by an on-device event**, turning the byte-exact-
but-flat static-chain substrate (`MMEL_CHAIN_STATIC=1`) into a real speedup.

Every claim below cites the live source by `file:line` (absolute paths). The reader
implements directly from §2's diff sketch behind the new gate `MMEL_S4_PIPELINE=1`.

---

## 0. THE BRUTAL HONEST FRAME — read this before building (what S4 can and cannot win)

`mmel/STACK_COLLAPSE_MAP.md` §0/§7 is the load-bearing constraint and it is
triple-confirmed (live CPU contrast + FED-chain-61.5 ms + AIP-21 %):

- **Single-stream (bs=1) is DEVICE-SERIAL-bound**, NOT host-fence-bound. The 68.8 ms/step
  (`RUN_CHAIN.md:545`) splits to a **14.72 ms device-union-busy floor paid serially,
  layer-by-layer** (`STACK_COLLAPSE_MAP.md:21,68,138-145`). The 554 `synchronizeEvent`/step
  sum to 248 ms **overlapping** — they are already off the critical path (`STACK_COLLAPSE_MAP.md:25`).
- **Layer k+1 RAW-depends on layer k's output** at bs=1 (`STACK_COLLAPSE_MAP.md:68,138`).
  In `MMEL_CHAIN_STATIC` the MoE tail of layer k+1 consumes that layer's *attention output*,
  which is computed by the **stock** attention on the **bridge compute stream**, which is
  itself fed by layer k's hidden. **There is NO cross-layer MoE↔MoE overlap to harvest at
  bs=1** — the chain is a true serial dependency.

**Therefore the precise, defensible S4 thesis is NOT "overlap layer k's MoE with layer
k+1's MoE" (impossible at bs=1 — RAW dep).** It is the narrower, real win named in
`RUN_CHAIN.md:215-218,235` and `CSENGINE_STATIC_CHAIN.md:146`:

> **S4 = overlap the int4 TPC *dequant* of the MoE tail with the host-side issue /
> attention compute of the SAME step, by moving the MoE-tail launch + its host
> completion OFF the bridge compute stream onto a 2nd Synapse stream, ordered by an
> on-device event — so the bridge stream is freed to run the next layer's stock
> attention while the MoE TPC dequant of THIS layer is still draining on stream-2.**

The harvestable gap is the **2.76 ms/step intra-engine device idle**
(`STACK_COLLAPSE_MAP.md:22`) PLUS the per-layer host-completion serialization the
current single-tail path imposes: today `MoeBlockIslandReplay.run()` does ONE
`synLaunch` THEN BLOCKS on `synStreamSynchronize` **before returning to the seam**
(`mmel_moe_island.py:574-575`), so the seam cannot start the next layer's stock
attention until this layer's MoE host-fence returns. S4 removes that per-layer host
block from the critical path by deferring the wait one layer (double-buffer) and
letting the on-device event carry the dependency.

**Honest expected gain (§4):** small but real. The single-tail baseline is ~68.8 ms.
The recoverable surface is the 2.76 ms device-idle + the per-layer
host-fence-on-the-critical-path it currently re-serializes (≈78 × the gap between
`synLaunch`-return and `synStreamSynchronize`-return). A realistic single-stream win is
**~3–8 % (≈ 68.8 → 64–66 ms, ≈ 14.5 → 15.1–15.6 tok/s)** — NOT the "2×" fence-deletion
number (that was already falsified for SS, `STACK_COLLAPSE_MAP.md:156`). The 2× lives at
**concurrency** (`STACK_COLLAPSE_MAP.md:103`, C-2), where the step is 44 % device-utilized
and the freed bridge stream has real parallel work to hide behind — S4 is the substrate
for that too. **Gate the win on measurement; do not declare it from the count.**

If even the 3–8 % does not materialize on-card (because the bridge already async-drains
the single tail via its GC thread), S4 still lands the **multi-stream + on-device-event
substrate** that W5/W7 (collective-seq) and the concurrency C-2 wire-in ride. That is an
acceptable, honest floor — but it MUST be reported as "substrate landed, SS gain ≈ 0",
never as a flat that masquerades as engaged.

---

## 1. THE EXACT OVERLAP MECHANISM

### 1.1 What IS present vs what ISN'T (cited)

The ctypes libSynapse surface is built once in
`vllm-gaudi-patch/v1/worker/mmel_l6_chain.py:1355-1403` (`_make_ctypes_syn_surface`).
It declares signatures for **exactly five** entry points (`mmel_l6_chain.py:1390-1402`):

| symbol | present? | line |
|---|---|---|
| `synDeviceGetCount` | ✅ present | `mmel_l6_chain.py:1390` |
| `synRecipeDeSerialize` | ✅ present | `mmel_l6_chain.py:1392` |
| `synWorkspaceGetSize` | ✅ present | `mmel_l6_chain.py:1394` |
| `synLaunch` | ✅ present | `mmel_l6_chain.py:1396` |
| `synStreamSynchronize` | ✅ present | `mmel_l6_chain.py:1401` |
| `synStreamCreateGeneric` | ❌ **MISSING — S4 must add** | — |
| `synEventCreate` | ❌ **MISSING — S4 must add** | — |
| `synEventRecord` | ❌ **MISSING — S4 must add** | — |
| `synStreamWaitEvent` | ❌ **MISSING — S4 must add** | — |
| `synEventSynchronize` | ❌ **MISSING — S4 must add** | — |
| `synEventDestroy` / `synStreamDestroy` | ❌ **MISSING — S4 must add** | — |

The only stream the engine uses today is the **bridge's own compute stream**, read (not
created) via `reuse_bridge_device_and_stream()` →
`int(habana_frameworks.torch.hpu.current_stream().hpu_stream)`
(`mmel_l6_chain.py:1406-1436`, the handle at `:1430`). There is **no 2nd stream and no
event object anywhere** in the live tree (verified: `current_stream`/`hpu_stream` are the
only stream refs; zero `synEvent*`/`synStreamWaitEvent`/`synStreamCreate*` matches across
`mmel_l6_chain.py`, `mmel_moe_island.py`, `mmel_chain_layer.py`).

**csengine note (why we do NOT reuse W1's event surface here):** the csengine W1 core
(`csengine/libcsengine.{c,h}`) proved on-device SOB/monitor/FENCE sync at the **raw-CS /
HL_CS-ioctl** layer (`cseng_submit_signal`/`cseng_submit_wait_on`,
`csengine/libcsengine.h:154-166`; W1 PART-B PASS, `W1_BUILD_TEST.md:64-70`). But the W2
verdict (`W2_SCOPE.md` §C/§D, the committed route-2) is that the GC recipes are submitted
**through SCAL**, which owns the SO/monitor pools and has **no public header** — so we
**cannot** wrap a SCAL-launched recipe with a csengine raw-CS SOB. S4's cross-stream
ordering MUST therefore use the **Synapse `syn*` event API** (`synEventRecord` /
`synStreamWaitEvent`), which is the same family the bridge itself uses
(`W2_SCOPE.md:126-135` shows the bridge's `synEventSynchronize` drain). csengine's
*contribution* to S4 is the **proof that an on-device event/wait + multi-stream submit
collapses to 1 host wait/step on silicon** (W1 PART-B: "host WAIT_CS/step = 1, on-device
waits armed/step > 0", `W1_BUILD_TEST.md:64-69`) — i.e. the mechanism is sound; S4 applies
it through the supported door.

### 1.2 Streams, event, record/wait points

Add ONE second Synapse stream + a SMALL ring of events (one per in-flight layer; §3
shows N=2 is the smallest correct ring). Per decode step, per layer k:

```
                bridge compute stream  (S0, torch's current_stream)
   layer k stock attention/norms ──┐                         ┌── layer k+1 stock attn ...
   (run BY THE SEAM on S0)         │                         │   (free to start while S2 drains k)
                                   ▼                         │
                       [synLaunch MoE-tail recipe ─────────► onto S2 (the 2nd stream)]
                                   │  ws_ptr, live attn-out bound by address
                                   ▼
                       [synEventRecord(ev[k % N], S2)]   ← record AFTER the launch, ON S2
                                   │
   ── the seam returns layer k's MoE OUT (resident buf k%N) and proceeds ──
   ── the NEXT layer's stock attention runs on S0 while S2 drains k ──
                                   ▼
   before re-using buffer slot (k - N + 1): host-wait the OLDEST event:
                       [synEventSynchronize(ev[(k+1) % N])]  ← ONE host fence, deferred 1 layer
```

Decoupling, exactly:
- **WHERE the launch goes:** `MoeBlockIslandReplay.run()` currently launches on the
  bridge stream (`mmel_moe_island.py:574`, `self._replay.launch(self._stream_handle,...)`).
  S4 launches on **S2** (`self._s4_stream`) instead.
- **WHERE the event is recorded:** immediately AFTER the `synLaunch` on S2 —
  `synEventRecord(ev_slot, S2)`. This event fires on-device when the MoE TPC dequant of
  layer k *completes on S2*. Replaces today's immediate `synStreamSynchronize`
  (`mmel_moe_island.py:575`).
- **WHERE the wait happens — the decoupling:** instead of `synStreamSynchronize(S2)`
  right now (which would re-serialize), S4 host-waits the **OLDEST** in-flight event
  (`synEventSynchronize(ev[(k+1) % N])`) — i.e. layer (k − N + 1)'s completion — so the
  host blocks at most N−1 layers behind. With N=2 the host fence for layer k is paid at
  layer k+1, AFTER the seam has already issued layer k+1's stock attention onto S0. The
  per-layer host-completion is thus **off the critical path by one layer**, and the MoE
  TPC dequant of layer k overlaps the stock-attention issue of layer k+1.
- **Cross-stream order (correctness):** S2's launch of layer k+1's MoE tail must not start
  before its input (layer k+1's attention output on S0) is ready. The bridge already
  enforces S0→S0 ordering for the *input tensor's* producer; to make S2 wait for the S0
  producer of the live `attn_out`, S4 issues `synStreamWaitEvent(S2, ev_in)` where `ev_in`
  is recorded on S0 right before the seam hands `attn_out` to `run()`. (§3.2 — the input
  fence — this is the data-dep that keeps it byte-exact.)

**Net per step:** the bridge stream S0 runs all 78 stock attentions back-to-back without
blocking on each layer's MoE host fence; S2 runs the 78 MoE-tail dequants overlapped one
layer behind; the host pays **≈1 deferred `synEventSynchronize` per layer** instead of
**1 inline `synStreamSynchronize` per layer**, and the 2.76 ms device-idle is squeezed by
letting S2's dequant fill the bridge's between-attention gaps.

---

## 2. FUNCTION-BY-FUNCTION DIFF SKETCH (keep the 1-sync path as default-off fallback)

All edits are **additive and gated** by a NEW flag `MMEL_S4_PIPELINE=1` so the existing
single-tail path (`mmel_moe_island.py:522-591`) is the untouched default. The gate is in
the `MMEL_*` glob so the env-knob recipe-cache guard already covers it
(`CSENGINE_STATIC_CHAIN.md:54`, `mmel/RECIPE_CACHE_GUARD_FIX.md`) — **no regex edit needed**.

### 2.1 `mmel_l6_chain.py` — extend the ctypes surface (the ONLY ABI change)

`mmel_l6_chain.py: _make_ctypes_syn_surface` (`:1355-1403`): after the existing five
signatures (`:1390-1402`), ADD the event/stream signatures. Signatures are from the
Synapse public API as cited in `W2_SCOPE.md` (`synapse_api.h`) and the standard
`synapse_api.h` ABI:

```python
    # --- S4: 2nd-stream + on-device-event surface (additive; only used when
    #         MMEL_S4_PIPELINE=1). Signatures mirror synapse_api.h. ---
    lib.synStreamCreateGeneric.restype = ctypes.c_int
    lib.synStreamCreateGeneric.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),  # synStreamHandle* pStreamHandle
        ctypes.c_void_p,                  # synDeviceId   (device 0; pass as c_void_p(0))
        ctypes.c_uint32,                  # flags (0)
    ]
    lib.synEventCreate.restype = ctypes.c_int
    lib.synEventCreate.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),  # synEventHandle* pEventHandle
        ctypes.c_void_p,                  # synDeviceId
        ctypes.c_uint32,                  # flags (0)
    ]
    lib.synEventRecord.restype = ctypes.c_int
    lib.synEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]   # (event, stream)
    lib.synStreamWaitEvent.restype = ctypes.c_int
    lib.synStreamWaitEvent.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]            # (stream, event, flags=0)
    lib.synEventSynchronize.restype = ctypes.c_int
    lib.synEventSynchronize.argtypes = [ctypes.c_void_p]              # (event)
    lib.synEventDestroy.restype = ctypes.c_int
    lib.synEventDestroy.argtypes = [ctypes.c_void_p]
    lib.synStreamDestroy.restype = ctypes.c_int
    lib.synStreamDestroy.argtypes = [ctypes.c_void_p]
```

> **ABI caveat (LOUD, on-card-verify before trust):** the exact `synDeviceId` /
> `synStreamHandle` widths and the `synStreamCreateGeneric` arg order must be byte-verified
> against the in-container `synapse_api.h` the way the launch struct was
> (`mmel_l6_chain.py:1380` "byte-exact vs syn_min.h"). If `synStreamCreateGeneric` is
> absent in this Synapse version, fall back to `synStreamCreate` (older 3-arg form) — the
> warmup probe (§2.2) selects whichever the loaded `.so` exports and RAISES LOUD if
> neither is present. Do NOT guess the ABI; the warmup MUST `getattr(lib, name)` and fail
> loud on a missing symbol, never silently no-op.

Add a NEW gate predicate next to `_moe_island_replay_enabled` / `_chain_static_enabled`
(`mmel_l6_chain.py:360`):

```python
def _s4_pipeline_enabled() -> bool:
    return os.environ.get("MMEL_S4_PIPELINE", "").strip().lower() in (
        "1", "true", "yes", "on", "pipeline")
```

Add a NEW helper `make_s4_stream_and_events(n_slots)` near
`reuse_bridge_device_and_stream` (`mmel_l6_chain.py:1406`) that creates the 2nd stream +
the N-event ring once and returns `(s2_handle, [ev0..evN-1])`. This is the single place
that owns the S4 syn objects; it is process-global (one S2 per worker), built lazily on
first covered decode step, destroyed at process exit via an `atexit` LOUD-cleanup.

### 2.2 `mmel_moe_island.py` — the run-path fork (the load-bearing change)

`MoeBlockIslandReplay` (`mmel_moe_island.py:413-591`) gains S4 state + an S4 run branch.
**The existing `run()` body stays byte-for-byte as the default-off path.**

`MoeBlockIslandReplay.warmup_once` (`:435-519`): after acquiring the bridge stream
(`:457`), if `_s4_pipeline_enabled()`, ALSO acquire the process-global S2 + event ring:

```python
        # S4 (default OFF): acquire the shared 2nd stream + the N-event ring ONCE.
        if _s4_pipeline_enabled():
            from vllm_gaudi.v1.worker.mmel_l6_chain import make_s4_stream_and_events
            self._s4_stream, self._s4_events = make_s4_stream_and_events(S4_RING_N)
            self._s4_slot = 0          # next event slot to record into
            self._s4_inflight = 0      # how many launches are outstanding (<= N)
```

(N output buffers: see §3 — `warmup_once` must allocate **N** resident out buffers when S4
is on, not the single `self._out_tensor` at `:481`. Add `self._out_ring = [torch.empty(...)
for _ in range(S4_RING_N)]` and bind by slot in `run`.)

`MoeBlockIslandReplay.run` (`:522-591`): add the S4 fork. The DEFAULT path (`:574-575`,
`launch` then `_syn_stream_synchronize`) is unchanged. The S4 path:

```python
        if not getattr(self, "_s4_stream", 0):
            # ── DEFAULT single-tail path (unchanged) ──
            self._replay.launch(self._stream_handle, launch_arr, ws_ptr=self._ws_dev_va)
            _syn_stream_synchronize(self._stream_handle)
            out = self._out_tensor.view(torch.bfloat16).view(self.manifest.M, self.manifest.H)
        else:
            # ── S4 pipelined path (MMEL_S4_PIPELINE=1) ──
            slot = self._s4_slot
            out_buf = self._out_ring[slot]            # this layer's resident OUT (slot)
            # (re-bind name_to_tensor[out_name] = out_buf BEFORE build_launch_array — §3)
            # (1) order S2 behind the S0 producer of `live` (the input fence — §3.2):
            _syn_record_event(self._s4_in_ev, self._stream_handle)     # ev on S0
            _syn_stream_wait_event(self._s4_stream, self._s4_in_ev)    # S2 waits S0
            # (2) launch the MoE tail on S2 (NOT the bridge stream):
            self._replay.launch(self._s4_stream, launch_arr, ws_ptr=self._ws_dev_va)
            # (3) record THIS layer's completion event on S2:
            _syn_record_event(self._s4_events[slot], self._s4_stream)
            self._s4_inflight += 1
            # (4) deferred host wait: once the ring is full, drain the OLDEST slot
            #     before its buffer/event is reused (keeps host <= N-1 layers behind):
            if self._s4_inflight >= S4_RING_N:
                oldest = (slot + 1) % S4_RING_N
                _syn_event_synchronize(self._s4_events[oldest])
                self._s4_inflight -= 1
            self._s4_slot = (slot + 1) % S4_RING_N
            out = out_buf.view(torch.bfloat16).view(self.manifest.M, self.manifest.H)
```

Add the three small ctypes wrappers next to `_syn_stream_synchronize`
(`mmel_moe_island.py:594-606`), each reusing `_make_ctypes_syn_surface()` and raising
`MmelIslandError` LOUD on non-zero status (same pattern as `:602-606`):
`_syn_record_event(event, stream)`, `_syn_stream_wait_event(stream, event)`,
`_syn_event_synchronize(event)`.

> **CRITICAL ORDERING NOTE on `out`'s consumer.** The seam consumes the returned `out`
> (binds it into the next layer's stock attention input on S0). With S4, `out_buf` for
> slot k is only VALID after `ev[k]` fires. The default path guaranteed that with the
> inline `synStreamSynchronize`. The S4 path defers the wait — so the seam MUST NOT read
> `out_buf`'s bytes on the host before `ev[k]`. It doesn't: the next op is a **device** op
> on S0 (the next layer's attention reads `out_buf` as a device tensor), and S4 inserts
> `synStreamWaitEvent(S0, ev[k])` so the BRIDGE stream waits for slot k's MoE event before
> the consumer reads it. **This is the second event fence and it is mandatory** — without
> it the device could read a half-written buffer. See §3.3.

### 2.3 `mmel_chain_layer.py` — `SubChainBReplay` parity (optional, same shape)

If/when `SubChainBReplay.run` (`mmel_chain_layer.py:1160-1219`) becomes the live MoE-tail
driver (it shares the single-`synStreamSynchronize` shape at `:1201`), apply the IDENTICAL
fork there: launch the 3-island spine on S2 (`:1196-1198` loop), record the completion
event after the tail launch, defer the wait, ring the OUT buffers. The N-buffer ring
applies to the **tail island's** OUT only (`tail.out_tensor`, `:1203`); the o_proj/post_norm
intermediate OUTs stay single-buffer because they are consumed within the same S2 launch
sequence before the next layer's spine starts (they are not held across the deferred wait).
**This is a follow-on; land S4 on `mmel_moe_island.MoeBlockIslandReplay` first** (the live
`MMEL_CHAIN_STATIC` path routes through `_run_routed_moe_via_island_replay` →
`mmel_moe_island`, `mmel_l6_chain.py:1215,552-571`).

### 2.4 No seam edit required

The seam already routes the covered M=1 MoE block through `_run_routed_moe_via_island_replay`
(`mmel_l6_chain.py:1215`), which calls `replay.run(hidden_states)` per layer
(`mmel_moe_island.py:657`). S4 lives ENTIRELY inside `MoeBlockIslandReplay` + the one new
helper in `mmel_l6_chain.py`. The consumer-side `synStreamWaitEvent(S0, ev[k])` (§2.2 note,
§3.3) is the ONE thing that must be issued where the seam binds `out` into the next op —
it is done inside `run()` right before returning `out` (record-on-S2 already done; the
S0-wait-on-ev[k] is issued so the bridge stream's next consumer is ordered). No change to
`mmel_l6_exec.py` / `run_chained_decoder_layer`.

---

## 3. THE CORRECTNESS GATE — byte-exactness under overlap

Byte-exactness is preserved iff every **data dependency** that the single-tail
`synStreamSynchronize` enforced implicitly is re-expressed as an **explicit on-device
event edge**. There are exactly three, and an **N-buffer ring** for the MoE OUT.

### 3.1 The data deps the single sync used to cover

In the default path (`mmel_moe_island.py:574-575`) the inline `synStreamSynchronize(S0)`
guaranteed: (a) the MoE recipe finished writing `self._out_tensor` before the seam read it;
(b) the next layer's ops (issued after `run()` returns, on S0) saw a settled buffer; (c) the
LIVE input `live` (`:543`) — already committed by the `mark_step` at `:542` — was stable.
S4 must reproduce (a) and (b) across the stream boundary, and add an INPUT edge for (c)→S2.

### 3.2 Edge 1 — INPUT fence (S0 producer → S2 consumer): `synStreamWaitEvent(S2, ev_in)`

`live` is the live attention output, produced on S0 (stock attention) and committed by the
`mark_step` clone at `mmel_moe_island.py:542-543`. The MoE recipe runs on S2 and READS
`live` by address. So before the S2 launch, record `ev_in` on S0 and make S2 wait it
(§2.2 step 1). Under lazy this is belt-and-braces on top of the existing `mark_step`
(`:542`) — the `mark_step` flushes the producer graph; `ev_in`/`synStreamWaitEvent` makes
the cross-stream order EXPLICIT so a future async bridge can't reorder it. **Without this,
S2 could read `live` before S0 finished writing it → garbage. Mandatory.**

### 3.3 Edge 2 — OUTPUT fence (S2 producer → S0 consumer): `synStreamWaitEvent(S0, ev[k])`

After the S2 launch writes `out_buf[k]`, the SEAM's next op (the next layer's stock
attention, on S0) reads `out_buf[k]` by address. So `run()` records `ev[k]` on S2 (§2.2
step 3) AND issues `synStreamWaitEvent(S0, ev[k])` so the bridge stream stalls on-device
until slot k's MoE completes — BEFORE returning `out`. This is the edge that makes the
deferred host wait safe: the **host** doesn't block (the `synEventSynchronize` is deferred
N−1 layers), but the **device** consumer on S0 is correctly ordered by the on-device event.
**Without this the next layer's attention could read a half-written `out_buf[k]` → garbage.
Mandatory.** (This is exactly the csengine W1 PART-B primitive — a monitor carries the
cross-stream dep, host wait collapses — `W1_BUILD_TEST.md:64-69`.)

### 3.4 Edge 3 — BUFFER-REUSE fence (the host-side ring drain): `synEventSynchronize(ev[oldest])`

Slot k's `out_buf` and `ev[k]` are reused at layer k+N. Before reuse, the host must KNOW
slot (k+1)%N's prior launch fully retired (else we'd overwrite a buffer the device still
reads, or re-record a still-pending event). The deferred `synEventSynchronize(ev[oldest])`
when `inflight >= N` (§2.2 step 4) is that drain. With **N=2** the host waits layer k−1's
event at layer k — one layer of slack, the minimum that lets layer k+1's attention-issue
overlap layer k's MoE dequant.

### 3.5 Do we need N output buffers? YES — N=2 minimum (double-buffer)

The single `self._out_tensor` (`mmel_moe_island.py:481`) is INSUFFICIENT under overlap: if
layer k's MoE is still draining on S2 while layer k+1's MoE wants to launch, they'd write
the SAME buffer → corruption. So allocate **N resident OUT buffers** (`self._out_ring`,
§2.2). N = (max layers the host stays behind) + 1.

- **N=2 (double-buffer):** host is ≤1 layer behind; buffer k and buffer k+1 alternate;
  while the seam consumes buffer k (via the S0 wait-event edge), buffer k+1 is being
  written. **This is the smallest correct ring and the recommended first increment (§5).**
- **N=3–4:** deeper queue, more device-idle filled, but more HBM (each buf is M·H·2 =
  12288 B — trivial, so HBM is NOT the limiter; the limiter is that N>2 only helps if the
  bridge stream actually has >1 layer of independent work queued, which at bs=1 it does NOT
  beyond the immediate next attention — so **N=2 captures essentially the whole SS win**;
  N>2 is a concurrency-regime knob). The workspace (`self._ws_dev_va`, `:485-490`) must
  ALSO be ringed if `_ws_size > 0` and the recipe writes scratch across the deferred
  window — allocate `ws_ring[N]` symmetrically. The `_scratch_tensors` (`:496-499`) are
  per-recipe OUT_SCRATCH and must likewise be N-ringed if non-empty (bind the slot's
  scratch in the slot's launch).

### 3.6 The byte-exact arbiter (unchanged, plus an S4-specific check)

- The existing G-byte gate stands: S4's `out` must be byte-IDENTICAL to the default
  single-tail `out`, which is already A/B'd vs `layer.mlp` (the seam's `MmelGreedyABHarness`,
  `mmel_moe_island.py:46-51`; the o_proj card-free proof `CSENGINE_STATIC_CHAIN.md:67-79`).
  Math is unchanged (SAME recipe, SAME bound addresses) — ONLY the stream + completion
  topology changed. So a mismatch ⇒ a missing/misordered event edge (§3.2–3.4), not a math
  bug. The byte-exact A/B is the definitive gate: **S4 greedy MUST match the default
  single-tail greedy token-for-token**, and BOTH must match `MMEL_CHAIN_STATIC` ARM_OFF
  (`CSENGINE_STATIC_CHAIN.md:118`, G-byte-vs-STOCK).
- **New S4 race-detector gate:** run the S4 A/B with the OVERRIDE-PROOF poison
  (`MMEL_CHAIN_POISON=1`, `mmel_moe_island.py:584-590`) — greedy MUST garble (proves the S2
  device output is what's served, not an OEM/stock override). AND run a **drain-stress**:
  set `S4_RING_N=2` and force a deferred-wait every layer; if any token flips vs the
  single-tail run, an event edge is missing — HARD-fail, do not ship.

---

## 4. THE ON-CARD A/B — measure the speedup, prove engagement, expected gain

### 4.1 Baseline + arms (reuse the static-chain harness `mmel/static_chain_ab.sh`)

Add an `ARM_S4` arm to the existing `static_chain_ab.sh` (`CSENGINE_STATIC_CHAIN.md:107-109`,
8×768-gated, override-proof gates). The A/B ladder:

| arm | env | what it measures |
|---|---|---|
| `ARM_OFF` | (all MMEL flags unset) | stock baseline, **68.8 ms/step** (`RUN_CHAIN.md:545`) |
| `ARM_STATIC` | `MMEL_CHAIN_STATIC=1` | the single-tail substrate (S4 OFF) — the **direct S4 baseline** |
| `ARM_S4` | `MMEL_CHAIN_STATIC=1 MMEL_S4_PIPELINE=1 S4_RING_N=2` | the pipelined tail |

The decisive comparison is **ARM_S4 vs ARM_STATIC** (both drive the device MoE tail; the
only delta is the 2nd-stream + deferred wait). ARM_OFF anchors absolute tok/s + byte-exact.

### 4.2 Engagement proof (override-proof — the box owner's bar, the 2026-06-22 false-null lesson)

S4 has NOT engaged unless ALL of:
1. **G-warm (HARD ≥8):** ARM_S4 logs `WARMED routed-island replay`
   (`mmel_moe_island.py:514-518`) AND a NEW one-shot breadcrumb
   `[mmel.moe_island][S4] 2nd-stream pipeline ARMED: stream=0x.. ring=N events=N` on ALL 8
   ranks. `<8` HARD-aborts (a 0-WARMED is the false-flat, not a null).
2. **G-stream (NEW):** strace/log proves a **distinct `synStreamCreateGeneric` handle** was
   created (S2 ≠ S0) and that `synStreamWaitEvent`/`synEventRecord` fire per layer. Count
   per step: ≥78 `synEventRecord` (one per covered layer on S2) + ≥78 `synStreamWaitEvent`
   (the S0-consumer edge) + ~78 deferred `synEventSynchronize`. If the event-count is ~0,
   S4 is inert (flat = false-null).
3. **G-count (the host-fence collapse, the real structural signal):** ARM_S4 must show the
   per-step **host `synStreamSynchronize` count on S0 DROP toward 0** (the inline per-layer
   sync at `mmel_moe_island.py:575` is GONE; the only host fences are the deferred
   `synEventSynchronize`). Measured at the kernel ioctl boundary
   (`DRM_IOCTL_HL_WAIT_CS = 0xc0386443`, `mmel/chain_layer_gcount.sh`,
   `CSENGINE_STATIC_CHAIN.md:122-124`) so no library can fake it. **The host-wait count
   moving from inline-per-layer to deferred-per-layer is the engagement signature.**
4. **G-poison:** `MMEL_CHAIN_POISON=1` on ARM_S4 → greedy garbles (the S2 device output IS
   served). Coherent-identical-to-OFF ⇒ an OEM/stock path overrode S2 ⇒ false-flat.

### 4.3 Speedup measurement + expected gain

- **B4.2 tok/s:** `gap_med` of ARM_S4 vs ARM_STATIC vs ARM_OFF (step-timer, n≥1100, all 8
  ranks — the same method that pinned 68.8 ms, `RUN_CHAIN.md:545`).
- **Device-idle delta:** capture the decode profile under ARM_S4 and re-derive the
  intra-engine idle (the 2.76 ms in ARM_STATIC, `STACK_COLLAPSE_MAP.md:22`). S4 wins iff
  that idle SHRINKS (S2's dequant filled it).
- **Realistic expected gain (single-stream):** **3–8 %** (≈ 68.8 → 64–66 ms ≈ 15.1–15.6
  tok/s). Rationale (§0): the recoverable surface is the 2.76 ms device-idle + the
  per-layer host-completion that ARM_STATIC currently re-serializes inline; at bs=1 there is
  NO cross-layer MoE↔MoE overlap (RAW dep), so this is a "fill the gaps + defer the fence"
  win, not a "delete the wall" win. **If the bridge already async-drains the single tail,
  the SS gain is ≈ 0 and S4's deliverable is the substrate** (report honestly, §0).
- **Where the 2× lives:** ARM_S4 at **concurrency** (add a `--conc 128` arm). At bs128 the
  step is device-44 %-utilized (`STACK_COLLAPSE_MAP.md:95,103`) and the freed bridge stream
  has real parallel attention work to hide S2's dequant behind → the C-2 "~2×" headroom.
  This is the regime to measure the big number; SS is the correctness + substrate gate.

### 4.4 Triple-check (the standing rule)

Per `triple-check-tests-and-changes`: (1) engage-confirm (G-warm + G-stream + G-poison all
pass); (2) measure (gap_med + device-idle delta, n≥1100, 8 ranks); (3) re-run ARM_S4 twice
and confirm gap_med is stable AND byte-exact-identical to ARM_STATIC across both runs. One
run is never trustworthy. AND the env-knob cache guard must show a fingerprint change
between ARM_STATIC and ARM_S4 (else the "exactly flat" is a stale-replay artifact,
`mmel/RECIPE_CACHE_GUARD_FIX.md`, `CSENGINE_STATIC_CHAIN.md:54`).

---

## 5. RISKS + THE SMALLEST FIRST INCREMENT

### 5.1 Risks (ranked) + mitigation

1. **No SS win (the most likely outcome).** Single-stream is device-serial-bound
   (`STACK_COLLAPSE_MAP.md:68,138`); the host fences already overlap; if the bridge already
   drains the single MoE tail on its GC thread, S4's deferred-wait recovers ~0.
   **Mitigation:** frame S4 as substrate (§0); gate the SS claim on the device-idle-delta
   measurement (§4.3); pursue the win where it lives — concurrency (§4.3) — and W7
   collective-seq, which rides the same 2nd-stream surface.
2. **Cross-stream race → silent corruption.** A missing event edge (§3.2/3.3) yields garbage
   that the coherent wrapper might mask. **Mitigation:** the byte-exact A/B vs ARM_STATIC is
   HARD (token-for-token); the drain-stress + poison gates (§3.6, §4.2) are mandatory before
   any trust; a mismatch is a no-ship.
3. **ABI drift in the new syn symbols.** `synStreamCreateGeneric`/`synEventCreate` arg
   widths/order may differ across Synapse versions. **Mitigation:** the warmup probe
   `getattr`s each symbol and RAISES LOUD on absence (§2.1), with a `synStreamCreate`
   fallback; byte-verify against the in-container header like the launch struct
   (`mmel_l6_chain.py:1380`).
4. **The 2nd stream is not truly concurrent (SCAL serialization).** SCAL owns submission
   (`W2_SCOPE.md` §C); a "2nd Synapse stream" may still serialize through one SCAL scheduler
   queue, giving no real overlap. **Mitigation:** G-stream proves the events fire, but the
   device-idle-delta (§4.3) is the ONLY proof of actual overlap — if idle doesn't shrink,
   SCAL serialized it; that is a measured negative, not a bug (W2_SCOPE's "honest caveat",
   `:168-174`). This is exactly why S4 must be measured, not declared.
5. **Lazy-mode interaction.** The live path already clones the input under lazy
   (`mmel_moe_island.py:541-543`); the cross-stream events must not be invalidated by a
   `mark_step` between record and wait. **Mitigation:** record `ev_in` AFTER the existing
   `mark_step` (`:542`); keep all S4 event ops inside `run()` (no `mark_step` between
   record and the matching wait).
6. **Recipe-cache stale-replay masking the A/B** (the recurring trap). **Mitigation:** the
   env-knob fingerprint guard (§4.4) MUST show a change `MMEL_S4_PIPELINE` flips.

### 5.2 The smallest first increment that PROVES the overlap (do this first)

**Increment S4-α: 2-layer double-buffer, N=2, on `MoeBlockIslandReplay` only.** Scope:
- Add the 7 ctypes signatures (§2.1) + the warmup probe + LOUD-on-missing (§2.1 caveat).
- `make_s4_stream_and_events(2)` — ONE S2 + a 2-event ring (§2.1).
- `MoeBlockIslandReplay`: N=2 out-ring (`_out_ring[2]`), the S4 run fork (§2.2), the three
  event edges (§3.2–3.4), the deferred `synEventSynchronize` at `inflight>=2`.
- Gate: `MMEL_S4_PIPELINE=1`; default OFF leaves `mmel_moe_island.py:574-575` untouched.

**The S4-α PROOF (before any tok/s claim):**
1. Card-free: extend the `mmel_moe_island.py` self-test (`:838-859`) with a D8 that asserts
   the N=2 ring bind-map covers exactly the recipe tensors per slot, the slot rotation is
   correct, and the gate predicate (`MMEL_S4_PIPELINE` on/off) routes right — all pure
   logic, no card. Must keep 7/7 → 8/8.
2. On-card minimal: a 2-iteration micro-harness (NOT the full serve) that calls
   `replay.run(x)` twice with S4 on, asserts: (a) two distinct S2 events recorded, (b) the
   2nd call's output buffer ≠ the 1st (ring rotated), (c) BOTH outputs byte-identical to two
   default-path `run(x)` calls (same inputs). This proves the double-buffer + event edges
   are byte-exact with overlap, on TWO layers, BEFORE wiring the 78-layer serve.
3. Only then: ARM_S4 full serve A/B (§4) and the device-idle-delta measurement.

If S4-α's 2-layer byte-exact + event-fire proof passes, scale N and wire the full pipeline.
If the device-idle-delta is ~0 at bs=1 (likely, §0/risk-1), pivot the measurement to the
concurrency arm (§4.3) where the freed bridge stream has work to hide behind — and bank S4
as the proven substrate for C-2 and W7.

---

## Appendix — file:line index (everything cited above)

- Single-tail run (1 synLaunch + 1 synStreamSynchronize): `vllm-gaudi-patch/v1/worker/mmel_moe_island.py:574-575`; the resident single OUT buffer `:481`; the lazy input clone `:541-543`; the poison `:584-590`; warmup `:435-519`; self-test `:838-859`.
- ctypes surface (the 5 present symbols; S4 adds 7): `vllm-gaudi-patch/v1/worker/mmel_l6_chain.py:1355-1403` (signatures `:1390-1402`).
- Bridge stream reuse (the ONLY stream today): `vllm-gaudi-patch/v1/worker/mmel_l6_chain.py:1406-1436` (handle `:1430`).
- Static-tail engagement (where the live MoE tail is driven): `vllm-gaudi-patch/v1/worker/mmel_l6_chain.py:1192-1215,552-571`; gate `:360`.
- `SubChainBReplay` (parity target, follow-on): `vllm-gaudi-patch/v1/worker/mmel_chain_layer.py:1160-1219` (sync `:1201`, tail OUT `:1203`).
- csengine W1 on-device event/multi-stream PROOF (1 host wait/step): `csengine/W1_BUILD_TEST.md:64-70`; raw-CS API `csengine/libcsengine.h:154-166`.
- W2 route-2 verdict (SCAL owns submission → use syn* events, not raw-CS; honest serialization caveat): `mmel/W2_SCOPE.md` §C/§D/§168-174.
- The device-serial single-stream constraint (the honest frame): `mmel/STACK_COLLAPSE_MAP.md` §0 (`:21-36`), §7 (`:68,138-145`), fences-overlap (`:25,156`), concurrency C-2 2× (`:95,103`).
- S4 intent (overlap layer k+1 launch under layer k compute, 2nd stream + synStreamWaitEvent): `mmel/RUN_CHAIN.md:215-218,235`; `mmel/CSENGINE_STATIC_CHAIN.md:131-147`.
- Baseline 68.8 ms/step, 14.72 ms device floor, 2.76 ms intra-idle: `mmel/RUN_CHAIN.md:545`; `mmel/STACK_COLLAPSE_MAP.md:21-22`.
- On-card A/B harness + override-proof gates: `mmel/static_chain_ab.sh` (`CSENGINE_STATIC_CHAIN.md:107-127`); ioctl-boundary count `mmel/chain_layer_gcount.sh`; env-knob cache guard `mmel/RECIPE_CACHE_GUARD_FIX.md`.
</content>
</invoke>
