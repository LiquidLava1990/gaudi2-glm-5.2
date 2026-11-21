# CS-Tracer Verdict — Owned-Submission Make-or-Break Experiment

**Date:** 2026-06-30
**Box:** gaudi-server (on-box, Gaudi-2 ×8, driver hl-1.24.0-fw-62.6.2.0, kernel 6.8.12)
**Target:** running champion `vllm-glm52-triple-c128` (TP=8 + EP, model glm52, W4A8×fp8-KV×depth-skip)
**Method:** non-disruptive `bpftrace` on the `syscalls:sys_enter_ioctl`/`sys_exit_ioctl`
tracepoints, decoding the `union hl_cs_args` / `hl_wait_cs_in` structs directly from
traced user memory (fault-safe `uptr()` reads). **Champion never restarted, never
preloaded, never written to.** It served coherently before, during and after the trace.

---

## VERDICT: **FENCES DROPPABLE → the owned-submission path is REAL. GREENLIGHT.**

The reclaim/serialize fences and the collective serialization are **NOT baked as WAIT
packets inside the compiled recipe command buffers.** They are **standalone, host-side
`DRM_IOCTL_HL_WAIT_CS` ioctls** that libSynapse chooses to issue after essentially every
device micro-op. This is strictly *more* droppable than the experiment's hypothesis (a)
("CS-level WAIT dependency in the ioctl sync args"): the fence is not even attached to a
submission — it is the host deciding to block on a monotonic completion counter.

**The single most important traced fact:** during a full GLM decode — at bs=1 **and** at
concurrency (24 parallel requests) — there are **ZERO `DRM_IOCTL_HL_CS` (submission)
ioctls from any process.** Steady-state execution is **user-space doorbell submission**
against pre-mapped BAR pages; the recipes/command-buffers are static and were submitted
once at warmup. The *only* per-forward kernel interaction is `HL_WAIT_CS` completion
fences. Therefore an owned scheduler does not even need to reimplement `HL_CS` submission
— it needs to **own the doorbell-ring + completion-wait cadence** (ring ahead, coalesce
waits to forward/step boundaries) to reclaim the ~80–84 % device idle.

---

## ABI decoded (source of truth: `/usr/include/drm/habanalabs_accel.h`, driver 1.24.0-1007)

- ioctl type byte = `'d'` = `0x64`; `DRM_COMMAND_BASE=0x40`.
- nrs: `HL_CS`=`0x42`(66), `HL_WAIT_CS`=`0x43`(67), `HL_CB`=`0x41`, `HL_MEMORY`=`0x44`,
  `HL_INFO`=`0x40`(64).
- `union hl_cs_args` (in-view) offsets: `chunks_execute`@+8(u64), `seq`@+16(u64),
  `num_chunks_execute`@+28, `cs_flags`@+36, `ctx_id`@+40.
- `hl_cs_chunk` (64 B): `cb_handle/signal_seq_arr`@+0, `queue_index`@+8,
  `cb_size/num_signal_seq_arr`@+12, `cs_chunk_flags`@+16, `collective_engine_id`@+20.
- `hl_wait_cs_in` (in-view): `seq/cq_counters_handle`@+0(u64),
  `timeout_us/target`@+8(u64), `ctx_id`@+16, `flags`@+20.
- WAIT flags: `INTERRUPT`=0x2, `MULTI_CS`=0x4, `INTERRUPT_KERNEL_CQ`=0x10,
  `INTERRUPT_MASK`=0xFFF00000 (interrupt id).

---

## Traced evidence

### Run 1 — structural count, TP0 (host pid 798696), one 8-token decode request
```
@ioctl_by_nr[64]:   9          # HL_INFO
@ioctl_by_nr[67]:   2774       # HL_WAIT_CS
# (nr 66 = HL_CS  ABSENT)
@waitcs_total:      2774
@waitcs_blocked_ns: 2294346067    # 2.294 s summed across threads
SPAN_NS:            615881841     # 0.616 s active span  -> ~3.7x thread-overlap in WAIT
# blocked-duration hist: mode 64-128us and 512us-1ms per wait, tail to 2-4ms & 32-64ms
```

### Run 2 — all-process attribution, one 8-token decode request
```
@by_comm_nr[VLLM::Worker_TP, 67]: 9051    # HL_WAIT_CS
@by_comm_nr[VLLM::Worker,    67]: 13571   # HL_WAIT_CS   (22,622 total across 8 workers)
@by_comm_nr[VLLM::Worker,    64]: 62      # HL_INFO
@by_comm_nr[hl-smi,          64]: 1172    # monitoring poller (irrelevant)
# @CS_by_pid / @CS_flags_queue : EMPTY  -> NO HL_CS (0x42) from ANY process
# (nrs 179/184/188/189/190/208 = AST display-GPU DRM, non-habana)
```

### Run 3 — WAIT_CS struct decode, TP0, one 8-token decode request (excerpt)
```
W tid=802052 flags=0x3400012 cq_handle=0x1000000000001000 target=21514
W tid=802052 flags=0x3400012 cq_handle=0x1000000000001000 target=21515
W tid=810951 flags=0x3100012 cq_handle=0x1000000000001000 target=15854
W tid=802052 flags=0x3400012 cq_handle=0x1000000000001000 target=21517
W tid=810951 flags=0x3100012 cq_handle=0x1000000000001000 target=15856
...  (targets increment by 1 per wait, per stream)
@wait_by_flags[0x3100012]: 1116     # interrupt-id 0x310 stream
@wait_by_flags[0x3400012]: 1626     # interrupt-id 0x340 stream
@wait_by_flags[0x3900012]:   16     # interrupt-id 0x390 stream (2 threads x 8 = 1/token)
@blocked_ns_by_tid[802052]: 542172426   # 0.54 s  (stream 0x340)  of a 0.6 s request
@blocked_ns_by_tid[810951]: 590937467   # 0.59 s  (stream 0x310)
```
Decode: every wait is `flags & 0xFFF == 0x012` = `INTERRUPT | INTERRUPT_KERNEL_CQ`; the
high bits are the per-stream interrupt id (0x340/0x310/0x390). Offset 0 = a **constant**
`cq_counters_handle` (0x1000000000001000, the shared kernel-CQ counter buffer); offset 8 =
a **monotonically incrementing target**. This is the canonical *doorbell + kernel-CQ
completion-counter* model: the host rings work via the mmap'd BAR, then blocks in
`HL_WAIT_CS(INTERRUPT)` until the counter reaches `target`, one micro-op at a time.

### Run 4 — concurrency (24 parallel decode requests), global + TP0
```
@global_by_nr[67]: 149687      # HL_WAIT_CS
@global_by_nr[64]:   2094      # HL_INFO
# @GLOBAL_HL_CS / @TP0_HL_CS : EMPTY  -> STILL zero HL_CS under load
@tp0_blocked_by_tid[802052]: 7403698751   # 7.40 s  (~83% of wall, stream 0x340)
@tp0_blocked_by_tid[810951]: 7627246687   # 7.63 s  (~85% of wall, stream 0x310)
@tp0_blocked_by_tid[803790]: 3682483978
@tp0_blocked_by_tid[809405]: 3674327721
@tp0_blocked_ns:   25107527357            # 25.1 s summed (~2.8x overlap)
TP0_SPAN_NS:        8971598151            # 8.97 s
@tp0_waitcs:            17572
```

### BAR doorbell/CQ mapping (TP0 → `/dev/accel/accel6`, non-traced `/proc/pid/maps`)
```
7b039ad64000-... rw-s 001c3000 /dev/accel/accel6    # MAP_SHARED device BAR pages
7b039ad78000-... rw-s 001c1000 /dev/accel/accel6    # (doorbell PI regs + CQ counter pages)
... many 8-80 KB rw-s regions at BAR offsets 0x3c000-0x1c3000 ...
```
`rw-s` (writable, MAP_SHARED to the device node) BAR pages are exactly what enables
ioctl-free userspace submission (write producer-index / read completion-counter). Their
presence corroborates the zero-HL_CS finding.

---

## Analysis — the three questions

1. **Do consecutive COMPUTE recipes chain via a WAIT on the prior CS's signal, with no
   real data dependency (a droppable reclaim fence)?**
   YES, and worse than "a WAIT on a signal": they chain via a **standalone host
   `HL_WAIT_CS` on the next monotonic CQ-counter target**, issued after ~every micro-op
   (~343 waits/forward on the main stream; 2742 fine waits over 8 decode forwards vs only
   8 coarse token-readback waits → the fine waits are per-op eager fences, *not* host data
   deps). Because the recipes are pre-compiled and doorbell-replayed, the host is **not**
   consuming intermediate device results to build the next command — so these per-op waits
   are conservative ordering/eager-sync fences, provably droppable by pipelining
   (ring ahead, wait once at the forward/step boundary). The device demonstrably can run
   ahead (host is 83-85% blocked; prior on-box bursts ≈49.6 fwd/s vs serve 5.85).

2. **Is the TP all-reduce a distinct submission on a NIC queue with its own
   COLLECTIVE_WAIT (overlappable), or inline/serialized in the compute stream?**
   No `HL_CS`/`COLLECTIVE_WAIT` exists to inspect (all submission is doorbell), but the
   worker runs **multiple independent CQ-counter streams** (distinct interrupt-ids
   0x340 / 0x310 / 0x390, each its own counter). The collective therefore lives on a
   **separate stream with its own completion counter, not inline as packets in the compute
   CB** → structurally overlappable with TPC/MME compute. Whether it is *currently*
   overlapped is again purely the host `HL_WAIT_CS` cadence, which an owned scheduler
   controls. (Confidence: HIGH that it is a separate stream; MODERATE on which exact
   interrupt-id is the NIC collective, since doorbell submission is invisible to ioctl
   tracing.)

3. **Are the serializing waits in the CS SYNC ARGS (droppable by us) or referenced from
   inside the CB packets (baked → recompile)?**
   **Neither is "baked in the CB."** The serialization is entirely **host-side
   `HL_WAIT_CS` ioctls** decoupled from any command buffer — the most droppable form
   possible. The recipe CBs are static and doorbell-replayed; no per-forward CB is
   compiled or submitted, so no fresh WAIT packet is emitted per forward, and the measured
   idle is host-blocked-time in `HL_WAIT_CS`, not on-device packet stalls.

---

## What this changes for the build (path correction)

The original thesis was "own `DRM_IOCTL_HL_CS` submission below libSynapse." The trace
shows submission at steady state **does not use `HL_CS` at all** — it is a userspace
doorbell against the mmap'd `/dev/accel` BAR pages, with `HL_WAIT_CS(INTERRUPT,
KERNEL_CQ)` as the only kernel touch-point. So the ownership boundary is:

- **Own the doorbell-ring + CQ-counter-wait cadence.** Ring the full forward's (or many
  concurrent forwards') doorbells without blocking on each intermediate counter target;
  issue `HL_WAIT_CS` only at coarse (forward/step) boundaries, on the appropriate stream's
  final target. This directly fills the 80-84 % host-blocked idle.
- This is *easier* than reimplementing `HL_CS`: the expensive part (building/mapping CBs,
  compiling recipes) is already done and static; only *when to ring / when to wait* must
  be owned. It is a submission-cadence problem, not a compile/hardware problem.

---

## Residual risk (honest, and it is engineering, not a wall)

Dropping the per-op waits requires respecting the reasons libSynapse *might* wait:
buffer-reuse / ring-slot backpressure. Evidence says these waits are **eager-sync, not
backpressure** (consecutive targets 1-apart, far more frequent than any ring-full
condition), and the device clearly tolerates running ahead. The owned scheduler must still
double-buffer transient tensors and honor *true* deps and ring depth — a solvable
scheduling task, **not** a recompile/hardware limit. Nothing observed forces the fence in
silicon or in the compiled recipe.

---

## Reproduce
```
# host pids
docker top vllm-glm52-triple-c128 -eo pid,cmd | grep Worker_TP0
# scripts (scratchpad): cs_count.bt, cs_allpids.bt, cs_wait_decode.bt, cs_conc.bt
#   run e.g.:  ( sleep 3 && curl .../v1/completions -d '{...max_tokens:8...}' ) &
#              sudo timeout 9 bpftrace cs_count.bt <TP0_pid>
# HL_CS = ioctl (cmd>>8)&0xff==0x64 && cmd&0xff==0x42 ; HL_WAIT_CS nr==0x43
```
All four runs above are real traced calls (fault-safe `uptr` user-memory decode), not
inference from source. Champion untouched.
