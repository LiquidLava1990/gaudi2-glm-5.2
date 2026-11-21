# COLLECTIVE_SEQ_DESIGN — W7 on-device collective sequencing (TP=8)

**Task #5 of the mega engine (MMEL).** Sequence the HCCL all-reduce **COMPLETION**
on-device (SOB / monitor / FENCE — the same on-device-sync mechanism libcsengine's
W1 PART-B proved on silicon) so the per-layer TP=8 all-reduce overlaps compute with
**NO host `mark_step` barrier**.

**KEEP HCCL.** We do NOT port the collective to raw command-submission. The all-reduce
keeps running through HCCL on the NIC QPs exactly as today. The only thing this design
changes is **how the consumer compute op learns the collective finished**: today =
a host `htorch.core.mark_step()` barrier (`hpu_communicator.py:85`); here = an
on-device monitor armed on a sync-object that HCCL's completion increments.

Status: **CARD-FREE design + code.** Compile-checked against libcsengine; design-reviewed
vs the W1 PART-B monitor pattern and W2_SCOPE.md. On-card test steps are queued below
(another agent holds the card).

---

## 0. TL;DR + the decisive new finding

The W7 "collective-wait hook = -EINVAL stub" is **not** an MMEL omission to be filled —
**it is the KERNEL.** On this exact box (`habanalabs-1.24.0-1007`), the Gaudi-2 ASIC
implementation of the in-kernel collective-wait path is a hard stub:

```c
/* /usr/src/habanalabs-1.24.0-1007/.../gaudi2/gaudi2.c:12139 */
int gaudi2_collective_wait_create_jobs(struct hl_device *hdev, struct hl_ctx *ctx,
                    struct hl_cs *cs, u32 wait_queue_id,
                    u32 collective_engine_id, u32 encaps_signal_offset)
{
    return -EINVAL;          /* <-- THIS is the -EINVAL the W7 hook hits */
}
```
…and it is wired live into the Gaudi-2 ASIC funcs table (`gaudi2.c:12725`,
`.collective_wait_create_jobs = gaudi2_collective_wait_create_jobs`). Goya
(`goya.c:5328`) and Gaudi-1 (`gaudi.c:1599`) have **real** implementations; **Gaudi-2
does not.** So `HL_CS_FLAGS_COLLECTIVE_WAIT` (0x8) + `chunk.collective_engine_id`
(`habanalabs_accel.h:1543/1553`) — the path ARCHITECTURE.md §3.4 / §5.4 floated — is a
**dead end on our silicon.** Any CS with that flag returns `-EINVAL` from
`cs_ioctl_signal_wait → collective_wait_create_jobs` (`command_submission.c:2431-2433`).

**Therefore the design does NOT use `HL_CS_FLAGS_COLLECTIVE_WAIT`.** Instead it reaches
the identical end-state — an on-device monitor/FENCE gating the consumer on the
collective's completion — using ONLY the W1-proven, supported primitives:

> **HCCL all-reduce → (its completion increments an ordinary SOB) → a plain
> `HL_CS_FLAGS_WAIT` CS on the consumer compute queue arms a monitor on that SOB and
> ends in a QMAN FENCE that stalls the consumer's CP on-device until the SOB hits
> target.** No host barrier; one host doorbell to kick HCCL, zero host waits to
> sequence its completion into compute.

This is exactly W1 PART-B (`cseng_submit_signal` on producer queue →
`cseng_submit_wait_on` on a *different-family* consumer queue → ONE host wait drained
the whole cross-family chain) — with the "producer" being the collective-completion
queue instead of a PDMA SIGNAL CS. PART-B already proved the monitor carries a
**cross-family** dependency on this box (PDMA→MME→TPC, armed > 0, 1 host wait/step).

---

## 1. What we are deleting and why a host barrier is there today

`HpuCommunicator.all_reduce` (`vllm_gaudi/.../hpu_communicator.py:43-90`):

```python
if os.environ.get("HPU_AR_COMM_MARKSTEP", "1") != "0":
    htorch.core.mark_step()          # <-- the host barrier we delete
dist.all_reduce(input_, group=self.device_group)
```

The in-method comment (its own LEAKMAP) is the ground truth for the *shape* of the
problem:

- `synchronizeEvent (accel0) = 319 ms/step (50.6%, ~633 fences/step)`
- `hcclAllReduce = 3.2 ms/step (0.5%, ~166 calls/step)`

i.e. **the all-reduce wire/kernel time is ~0.5% of the step; the wall is the
per-recipe-island host FENCES** (`synEventSynchronize`, drained by the per-stream GC
thread `stream.cpp:72-108`). GLM-5.2 TP=8 = 78 layers × 2 all-reduce = **156
all-reduce/step** (+MTP), and each is a recipe-island boundary that records an event
the host later fences on.

The `mark_step()` before `dist.all_reduce` exists for a real reason: it is the
workaround for the Habana PT-bridge bug under `PT_HPU_ENABLE_LAZY_COLLECTIVES=true`
(required for TP HPUGraph capture) — it forces a recipe boundary so the collective is
its own island. **In-graph HCCL capture is ABI-dead** (MMEL_BUILD_STATUS.md: "capture
replays N recipes with N synLaunch/N event-records — measured FLAT, slices 2/14/16";
and W2_SCOPE.md §F: the per-island event model cannot be removed from above the
bridge). So the only place to delete the per-collective host fence is **below** the
bridge, at the CS/SOB layer — which is what MMEL owns.

**This design does not touch `hpu_communicator.py`.** It is the W7 piece of the
*MMEL execution path* — the static-CB-per-token engine (ARCHITECTURE.md §3) where the
forward is one device-replayed chain with on-device sync between engine handoffs. The
all-reduce is one of those handoffs; `collective_seq` is the handoff's on-device gate.

---

## 2. The mechanism (grounded, primitive-by-primitive)

### 2.1 The shape, per all-reduce, inside the MMEL forward chain

```
device timeline (one TP=8 all-reduce handoff, NO host in the loop):

  [compute produces the pre-AR tensor] --SIGNAL SOB_pre-->
        HCCL all-reduce on NIC QPs (UNCHANGED: hcclAllReduce, the 0.5%)
            ... reads SOB_pre as its start gate (or is enqueued right after) ...
        on HCCL completion: completion-EDMA/PDMA queue runs a 1-packet SIGNAL CB
            that increments SOB_ar   <-- "collective done" expressed as a SOB
  [consumer compute op] --WAIT on SOB_ar--> (monitor GEQ target + QMAN FENCE)
        the consumer CP is BLOCKED ON-DEVICE until SOB_ar >= target, then runs
```

Host round-trips to sequence this handoff: **0.** (The whole forward still takes the
MMEL engine's one doorbell + one mapped-CQ poll per token — ARCHITECTURE.md §3.1.)

### 2.2 Why this keeps HCCL exactly as-is

HCCL still owns the collective: the reduce-scatter/all-gather/ring DMA over the NIC
QPs, the data movement, the byte-for-byte result. We do **not** re-implement the
all-reduce as raw LIN_DMA (that would be porting collectives to raw-CS — forbidden,
and it would re-derive HCCL's topology/algorithm selection, scaleout routing, and the
NIC QP/CQ management). We only **observe its completion via a sync-object** and gate
the next compute op on that sync-object on-device.

The collective's completion → SOB increment is produced by a tiny **SIGNAL CB on the
queue HCCL drains its completion to** (an internal completion EDMA/PDMA the NIC
descriptors already post to). Two supported ways to get that SOB increment, in
preference order:

  - **(P1) Synapse external-event → SOB (production path).** The bridge already wraps
    every HCCL op in a `synapse_helpers::event` with an `event_done_callback`
    (`collective_kernel_info.h:64-65`; the collective is launched
    async with a completion event). On Synapse, an event maps to a sync-object the
    device signals. The MMEL forward, built via route-2 (`synLaunchWithExternalEvents`,
    W2_SCOPE.md §C/§E), hands the all-reduce an **external event** whose backing SOB is
    one **we** allocated/know (HL_INFO_SYNC_MANAGER first-free SOB, +N). HCCL's
    completion increments that SOB; our WAIT CS monitors it. **No extra CB** — the SOB
    increment is the collective's own completion-event signal, just routed to our SOB.

  - **(P2) Chained SIGNAL CB on the completion queue (raw-CS fallback / W1-pure).**
    If the external-event→SOB binding cannot be pinned to a SOB we own (P1 must be
    PROVEN — see §5), submit a 1-packet `cseng_submit_signal`-style SIGNAL CS on the
    collective-completion **internal EDMA/PDMA queue** (the queue HCCL's completion
    descriptor lands on), ordered *after* the collective on that queue. The queue's CP
    runs the collective-completion work, then runs our SIGNAL CB, incrementing SOB_ar.
    This is byte-identical to W1's kernel-built SIGNAL CS (`gaudi2_gen_signal_cb`,
    `gaudi2.c:11967`) — the exact primitive PART-B used — just on the completion queue.

In BOTH cases the consumer side is identical and is the load-bearing, already-proven
half:

  - **Consumer WAIT** = `HL_CS_FLAGS_WAIT` CS on the consumer compute queue
    (`cseng_submit_wait_on`), arming a monitor on SOB_ar (mode GREATER_OR_EQUAL,
    `gaudi2_gen_wait_cb`, `gaudi2.c:12060`) ending in a QMAN FENCE. This is **W1 PART-B
    verbatim**, and PART-B proved on silicon that a WAIT on one engine family blocks
    on-device on a SOB another family signals, with armed > 0 and **1 host wait/step**.

### 2.3 Why NOT `HL_CS_FLAGS_COLLECTIVE_WAIT`

It is the obvious-looking primitive (it literally says "the wait described by this job
will sync with this engine and with all NICs before completion",
`habanalabs_accel.h:1539-1543`) — and it is **dead on Gaudi-2** (§0:
`gaudi2_collective_wait_create_jobs` returns `-EINVAL`). Using it would reproduce the
W7 stub's failure. The plain-WAIT-on-a-collective-signaled-SOB construction above gives
the **same on-device monitor/FENCE end-state** using the path the ASIC *does*
implement (`init_signal_cs`/`init_wait_cs` → `gen_signal_cb`/`gen_wait_cb`), which
PART-B exercised and passed.

**Honest caveat (the residual risk this design names loudly):** the all-reduce runs on
**NIC** queues, and NIC queues are NOT sync-stream queues on Gaudi-2
(`gaudi2.c:2782-2787` — only non-NIC queues get `supports_sync_stream=1`; the W1 header
already notes this, `libcsengine.h:90`). So we cannot put a SIGNAL CS *directly on a NIC
queue*. The design's answer is exactly §2.2: the SOB is incremented by the **internal
completion EDMA/PDMA** the NIC posts to (a sync-stream queue) — NOT by the NIC queue
itself — OR by the Synapse completion event (P1). This is the same indirection
ARCHITECTURE.md §3.4 anticipated ("the collective completion is signaled to an
EDMA/PDMA SOB that the next compute waits on"). **Which exact completion queue HCCL
drains to is the one fact this design cannot verify card-free** — it is the first thing
the on-card test pins (§6, T2). Until pinned, P1 (external-event→SOB, no queue choice
needed) is the primary and P2 is gated behind T2.

---

## 3. API (collective_seq.h) — what the engine calls

`collective_seq` is a thin layer ON TOP of libcsengine (it does not duplicate any
ioctl). It owns the SOB bookkeeping for the collective handoff and emits the
producer-signal / consumer-wait pair. It is `cseng_ctx`-based: same single compute ctx,
same submit thread (W1 threading model).

```c
colseq *colseq_create(cseng_ctx *c, int n_slots);   /* reserve N AR-handoff SOB slots */
void    colseq_destroy(colseq *cs);

/* PER-TOKEN, PER-ALL-REDUCE: arm the consumer to wait on AR slot `slot` on-device. */
int colseq_consumer_wait(colseq *cs, int slot, int consumer_queue, uint64_t *out_wseq);

/* P2 fallback: emit the SIGNAL that marks AR slot `slot` done, on the completion queue.
   (P1 binds the SOB to a Synapse external event instead — see colseq_slot_sob.) */
int colseq_producer_signal(colseq *cs, int slot, int completion_queue, cseng_signal *out);

/* P1: the device cfg address + id of slot `slot`'s SOB, to hand to the Synapse
   external-event binding so HCCL's completion increments THIS sob. */
int colseq_slot_sob(colseq *cs, int slot, uint32_t *sob_id, uint64_t *sob_cfg_addr);

/* decisive on-device-sync assertions (mirrors W1 cseng_get_armed_counters). */
void colseq_get_counters(const colseq *cs, long *armed, long *already, long *signals);
```

Each AR slot uses ONE SOB from the sync-manager's user range
(`HL_INFO_SYNC_MANAGER.first_available_sync_object`, read via `cseng_sync_manager`).
156 all-reduce/step ⇒ either 156 slots (one SOB each, distinct targets) or a small
ring reused per layer with per-token target advance — the engine picks; the API
supports both via the `slot` index + monotonic SOB targets (`colseq` tracks the
expected target per slot exactly like the encaps-signal target advance the UAPI
documents, `habanalabs_accel.h:1562-1605`).

---

## 4. Design review vs W1 PART-B monitor pattern + W2_SCOPE.md

| W1 PART-B element | collective_seq mapping | same? |
|---|---|---|
| producer `cseng_submit_signal(q)` → SOB++ on drain (`gen_signal_cb`) | `colseq_producer_signal` on the completion queue (P2), OR HCCL's external-event signal to the same SOB (P1) | **yes** (P2 is the identical call; P1 routes the collective's own completion to that SOB) |
| consumer `cseng_submit_wait_on(q', prev_seq)` → monitor GEQ + FENCE (`gen_wait_cb`) | `colseq_consumer_wait(slot, consumer_q)` → `cseng_submit_wait_on` on SOB_ar | **identical** |
| cross-FAMILY dependency carried on-device (PDMA→MME→TPC) | completion-EDMA/PDMA → MME/TPC consumer | **same kind** (PART-B already proved cross-family; the consumer family is a compute queue exactly as PART-B) |
| gate: `host WAIT_CS/step == 1` AND `armed > 0` | T3 gate (§6): host WAIT_CS/handoff == the consumer-wait only (no `mark_step`), armed > 0 | **same gate** |
| `cseng_get_armed_counters` decisive assert | `colseq_get_counters` | **mirrored** |

**W2_SCOPE.md alignment:**
- §A/§B/§C/§D — recipe packets are opaque; SCAL owns submission; no scal.h. ⇒ We do
  NOT touch the all-reduce's packets (we don't even own them — HCCL does). We only
  add a producer-signal + consumer-wait *around* it. P1 uses the supported
  `synLaunchWithExternalEvents` external-event surface; P2 uses W1's own SIGNAL/WAIT
  CSs. **No packet extraction, no SCAL reverse-engineering.** ✓
- §E — per-token addresses bind via `synLaunchTensorInfo`, not packet patching. The
  collective's data tensor (the AR buffer) is bound that way; `collective_seq` only
  manages the *sync* SOB, not the data buffer. ✓
- §F — the 633 fences are GC-thread `synEventSynchronize`; route-2 collapses them by
  taking ONE completion. The per-all-reduce `synEventSynchronize` (one of the ~156
  collective-island events) is exactly what the on-device WAIT replaces: the consumer
  no longer needs the host to have fenced the collective's recorded event; the monitor
  on SOB_ar carries it. ✓
- §G — same context, the engine lives in the worker process. `colseq` takes the
  `cseng_ctx` the engine already holds (M4: `cseng_attach(int fd)` to the worker's
  fd). ✓

**Adversarial review (trying to prove it WON'T work):**
1. *"COLLECTIVE_WAIT is the right primitive."* — FALSE on G2 (§0, `-EINVAL` stub). The
   plain-WAIT-on-collective-SOB construction is the supported equivalent. ✓ disproven.
2. *"You can't SIGNAL on a NIC queue."* — TRUE, and the design never does (§2.3). The
   SOB is incremented by the completion EDMA/PDMA (sync-stream queue) or the Synapse
   event. **Residual:** which completion queue — pinned by T2. Loudly flagged.
3. *"HCCL insists on host coordination for completion."* — The bridge launches the
   collective **async with a completion callback** (`collective_kernel_info.h:64`,
   `bool async` + `event_done_callback`), i.e. completion is already an event/SOB, not
   a forced host call. The host *currently chooses* to fence it (the `mark_step` +
   GC-thread `synEventSynchronize`); nothing in HCCL forces that fence to be on the
   host. P1 redirects that same completion event's SOB to ours. **Residual:** P1's
   SOB-binding must be PROVEN (T4); P2 is the fallback that needs no HCCL cooperation.
4. *"156 SOBs exhausts the user SOB pool."* — The Gaudi-2 user SOB range is large
   (`GAUDI2_RESERVED_SOB_NUMBER`+; thousands). A small ring (e.g. 16) reused per layer
   with monotonic targets is the default; the API supports it. **Residual:** target
   wrap handled by the engine (re-base at token boundary); noted.
5. *"The win is GC-thread-drained, so wall-clock won't move."* — Same objection as
   ARCHITECTURE.md §5.6. The collective's *critical-path* fence (the consumer can't
   start until the host has fenced the AR event) IS on the wall clock; replacing it
   with an on-device monitor removes that serialization point and its ~1.78 ms IRQ
   wake. The exact recoverable fraction is MEASURED at T3/T5, not assumed. ✓ honest.

---

## 5. Feasibility verdict (yes / partial / no, with evidence)

| claim | verdict | evidence |
|---|---|---|
| `HL_CS_FLAGS_COLLECTIVE_WAIT` works on G2 | **NO** | `gaudi2_collective_wait_create_jobs` returns `-EINVAL` (`gaudi2.c:12139`), live in the funcs table (`:12725`). This is the W7 stub's root. |
| consumer can wait on a collective-signaled SOB on-device (no host fence) | **YES** | this is W1 PART-B with a different producer queue; PART-B passed on silicon (1 host wait/step, armed > 0). `init_wait_cs`/`gen_wait_cb` (`gaudi2.c:12060`) are the same path. |
| HCCL completion can increment a SOB we own (P1) | **PARTIAL→PROVE** | HCCL is launched async-with-completion-event (`collective_kernel_info.h:64`); Synapse events map to SOBs; `synLaunchWithExternalEvents` is the external-event surface (W2_SCOPE §C). **Binding that event's SOB to one WE allocate is the unproven link — T4.** |
| collective completion → SOB via a completion-queue SIGNAL CB (P2) | **YES (mechanism)** | identical to `cseng_submit_signal` (`gaudi2_gen_signal_cb`). **Which queue HCCL drains completion to is unverified card-free — T2.** |
| keeps HCCL (no raw-CS collective) | **YES, by construction** | the all-reduce is untouched; only a producer-signal + consumer-wait wrap it. No LIN_DMA collective, no SCAL surgery (W2_SCOPE §A-D). |
| deletes the per-all-reduce host barrier | **YES (the consumer side)** | the consumer no longer needs `mark_step` + the GC-thread `synEventSynchronize` of the AR event; the on-device monitor carries it. Net wall-clock win MEASURED at T5. |

**Bottom line:** the on-device collective-completion *sequencing* is **YES, mechanism-
proven** (it is PART-B with the collective as producer). The two unverified links are
both card-only and both flagged: **(T2)** which internal queue carries HCCL's completion
(needed only for P2), and **(T4)** can a Synapse external event's SOB be pinned to one
we allocate (P1, the production path). The design ships P1-primary with P2 fallback so
neither single risk is a gate.

---

## 6. ON-CARD TEST STEPS (queued — needs a FREE card; another agent holds it now)

Build is **off-card** (this file's code compiles with plain gcc against libcsengine).
The tests run on a card with NO active compute ctx (EBUSY ⇒ skip), same envelope as
`w1_test`. Run after the on-card agent frees the card (`containers.sh off`).

- **T0 — build (off-card, runs now):**
  `cd $HOME/AI/mmel && cc -O2 -Wall -Wextra -std=gnu11 -I../csengine -c collective_seq.c`
  then link the test against `../csengine/libcsengine.a`. Gate: clean compile (DONE,
  see report).

- **T1 — NEGATIVE CONTROL (proves the -EINVAL root):** submit one CS with
  `HL_CS_FLAGS_COLLECTIVE_WAIT` + a NIC `collective_engine_id` on an
  `HL_COLLECTIVE_MASTER` queue. **Expect `-EINVAL`** from the kernel (confirms
  `gaudi2_collective_wait_create_jobs` is the stub, on THIS box, not just in source).
  This is the card-truth for §0. (collective_seq exposes `colseq_probe_collective_wait`
  for exactly this; it NEVER uses the flag in the real path.)

- **T2 — pin the completion queue (for P2):** enumerate sync-stream queues
  (`supports_sync_stream`) and identify the internal EDMA/PDMA HCCL drains completion
  to. Method: with the serve running on the OTHER cards, read which internal queue's CI
  advances per all-reduce (or inspect HCCL/SCAL completion-group queue id). Gate: a
  concrete queue index. (If unfindable, P2 is shelved and P1 is the sole path.)

- **T3 — the PART-B-shaped proof (the decisive gate), card-free of HCCL:** mimic PART-B
  but cast the producer as "the collective": SIGNAL on the (T2) completion queue (or any
  sync-stream EDMA/PDMA as a stand-in), WAIT on it from MME/TPC. Gate (identical to
  PART-B): `host WAIT_CS/handoff == 1` (the consumer wait only — NO extra host fence)
  AND `armed > 0` AND device OPERATIONAL. This proves the on-device collective-completion
  gate works on silicon using only supported primitives. **This is the load-bearing
  test and it needs no HCCL** (the producer SOB stands in for the collective signal).

- **T4 — P1 external-event→SOB binding (production path):** in a Synapse harness, launch
  a real `dist.all_reduce` via `synLaunchWithExternalEvents` with an external event, and
  verify its completion increments a SOB at the cfg address `colseq_slot_sob` reports
  (read the SOB value before/after). Gate: SOB advanced by the collective's completion,
  no host fence in between. (Off the critical path if T3 + P2 hold.)

- **T5 — end-to-end measure (the win):** in the MMEL forward chain, replace the
  per-all-reduce `mark_step` handoff with `colseq_consumer_wait` and measure
  `synEventSynchronize`/step (via `mmel/libsynfence.so` LD_PRELOAD) and tok/s vs the
  stock path. Gate: AR-attributed host fences/step drop toward ~0 (greedy byte-exact
  preserved), tok/s ≥ baseline. Triple-check: build + independent
  `libsynfence` fence count + on-card byte-exact logits.

**Safety (same as w1_test):** opens only a FREE card; T1 submits exactly one COLLECTIVE_WAIT
CS and expects it to be REJECTED (validation drop, device stays OPERATIONAL — it is a
`-EINVAL` at validation, `command_submission.c:2284`, not a fault); T3 uses only
kernel-built SIGNAL/WAIT CSs (no user CB on a CP, the safest path — PART-B's exact
envelope). No EDMA LIN_DMA. The library never calls `exit()`.

---

## 7. Files
- `collective_seq.h` — the W7 collective-sequencing API (on top of libcsengine).
- `collective_seq.c` — the implementation: producer-signal / consumer-wait wrap, the
  COLLECTIVE_WAIT negative-control probe, SOB-slot bookkeeping, armed counters.
- `COLLECTIVE_SEQ_DESIGN.md` — this file.

## 8. Grounding (every load-bearing fact)
- Gaudi-2 collective-wait stub: `/usr/src/habanalabs-1.24.0-1007/.../gaudi2/gaudi2.c:12139`
  (`return -EINVAL`), funcs-table `:12725`. Goya real: `goya.c:5328`; Gaudi-1: `gaudi.c:1599`.
- `cs_ioctl_signal_wait` COLLECTIVE_WAIT validation + dispatch:
  `.../common/command_submission.c:2278-2298, 2431-2433` (calls the stub).
- on-device SIGNAL/WAIT/monitor/FENCE: `gaudi2.c:11967` (`gaudi2_gen_signal_cb`),
  `gaudi2.c:12060` (`gen_wait_cb`); kernel SIGNAL/WAIT CS init `hw_queue.c:415/474`.
- NIC queues not sync-stream: `gaudi2.c:2782-2787` (only non-NIC get `supports_sync_stream`).
- UAPI: `HL_CS_FLAGS_COLLECTIVE_WAIT 0x8` + `chunk.collective_engine_id`
  (`/usr/include/drm/habanalabs_accel.h:1539-1553`); engine-id enum
  (`include/uapi/.../habanalabs_accel.h:725 GAUDI2_ENGINE_ID_NIC0_0 ..753 _SIZE`).
- the host barrier we delete: `vllm_gaudi/.../hpu_communicator.py:85` (`mark_step`),
  LEAKMAP in the method comment `:56-83`; 156 AR/step `:99`.
- HCCL launched async-with-completion-event:
  `.../bridge/backend/helpers/collective_kernel_info.h:64-65` (`bool async`,
  `event_done_callback`); HCCL types `collective_utils.h:19-38`.
- in-graph HCCL ABI-dead / per-island event model: MMEL_BUILD_STATUS.md (capture FLAT),
  csengine/W2_SCOPE.md §F.
- W1 PART-B proof: csengine/w1_test.c:110-157; csengine/W1_BUILD_TEST.md §2 PART B;
  primitives `csengine/libcsengine.{h,c}` (`cseng_submit_signal`,
  `cseng_submit_wait_on`, `cseng_get_armed_counters`).
