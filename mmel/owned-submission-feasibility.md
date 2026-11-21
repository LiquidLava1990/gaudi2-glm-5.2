# Below-libSynapse owned-submission — feasibility (2026-06-30)

Scope: can we bypass libSynapse's SUBMISSION layer (reclaim fences + serialized all-reduce) by
owning command submission via the open habanalabs driver CS ioctl? Source: DKMS
/usr/src/habanalabs-1.24.0-1007. Not run on-card.

## VERDICT: driver-side REAL and unblocked; gated on ONE unresolved unknown (recipe CB access).
The open driver exposes every primitive needed. Whether we can drive it hinges on a single
question that can't be answered from the host (libSynapse/hlthunk live in the container image),
but IS answerable with one cheap on-card experiment.

## What's PROVEN feasible (open driver, cited)
uapi: include/uapi/drm/habanalabs_accel.h
- CS ioctl = DRM_IOCTL_HL_CS (HL_IOCTL_CS 0x02), WAIT_CS 0x03.
- `struct hl_cs_chunk`: caller supplies `cb_handle` (host CB handle OR mapped device addr — Gaudi2
  "onwards" comment), `queue_index` (caller picks the HW queue), `cb_size`. So we submit OUR
  command buffer to OUR chosen queue. HL_CS_CHUNK_FLAGS_USER_ALLOC_CB=0x1 = user-owned CB.
- Sync is caller-controlled and SEPARATE from the CB: HL_CS_FLAGS_SIGNAL/WAIT/COLLECTIVE_WAIT,
  signal_seq_arr (wait on specific prior-CS seqs), RESERVE_SIGNALS_ONLY, ENCAP_SIGNALS,
  STAGED_SUBMISSION(_FIRST/_LAST). => the "reclaim fence" is just a WAIT dependency WE would choose
  to emit or omit; the driver does not force it.
- Queues include compute + the NIC queues (GAUDI_QUEUE_ID_NIC_*). COLLECTIVE_WAIT + collective_engine_id
  syncs a job "with this engine and all NICs."
- Driver collective/SOB machinery present (common/command_submission.c): hl_gen_sob_mask (monitor
  arm), collective_wait_init_cs, encaps_signals, sob_id/sob_val, reserve-signals. These are exactly
  the primitives to (a) issue an all-reduce on a NIC queue and (b) have a *later* consumer wait on its
  SOB while unrelated compute proceeds — i.e., build our own OVERLAPPING collective.

Conclusion: the HW/driver already support fence-free, cross-queue, overlapped submission. The
earlier driver scout was right that the HW overlaps; this shows the *submission API* to drive it is
open too. (And confirms the raw-synLaunch attempt was NOT the bypass — synLaunch is libSynapse's own
submit, above this layer, so it re-imposes the fences.)

## The make-or-break UNKNOWN (can't resolve from host)
To submit compute, we need COMMAND BUFFERS with valid MME/TPC/DMA packets. Two ways:
- (A) reuse libSynapse-compiled recipe CBs (the recipe already contains them; synLaunch patches+submits
  them). Needs: extract the recipe's cb_handles in re-submittable form, OR intercept hlthunk's CS calls.
- (B) generate CBs ourselves = re-implement code-gen. Effectively impossible; discard.
So the whole path lives or dies on (A), which reduces to ONE question:

  **Are the reclaim fences + the collective serialization expressed as CS-LEVEL sync dependencies
  (WAIT seqs / SOB arms we can drop or reorder), or are they BAKED as packets inside the recipe CBs?**

- CS-level  => intercept hlthunk / re-drive the CS ioctl, drop the inter-recipe reclaim WAITs,
              micro-pipeline the collective. HARD but real (multi-week).
- baked-in-CB => needs recipe recompilation/CB surgery. Near-impossible.

## The cheap experiment that decides it (do FIRST, ~1-2 days, no reimplementation)
LD_PRELOAD a shim over hlthunk (open source: HabanaAI/hl-thunk; symbol hlthunk_command_submission and
the CB-alloc calls) OR strace the DRM_IOCTL_HL_CS on one decode forward. Log per CS: queue_index, cb
size, cs_flags, signal_seq_arr (the WAIT graph). Then read off:
1. Do consecutive MoE/attn recipes chain via WAIT-on-prior-seq with no real data dep between them?
   (= droppable reclaim fences, CS-level => path A open).
2. Is the all-reduce a distinct COLLECTIVE_WAIT CS on a NIC queue whose only consumer is the next
   layer? (= overlappable via microbatch reorder).
If yes to both: the ~80% idle is reclaimable by an owned CS scheduler. If the fences are inside the
CBs (no WAIT-graph slack): wall, stop.

## Difficulty ranking
1. hlthunk CS-tracer experiment — EASY/MED, decisive. (the gate; do this before anything)
2. owned micro-pipeline CS scheduler (bs32 split, SOB-managed overlapped all-reduce, double-buffered
   workspaces to kill the WAR reclaim) — HARD, multi-week, ONLY if #1 is favorable.
3. self-generated CBs — do not attempt.

## Biggest single unknown
Recipe CB re-submittability / fence-location. Settle with #1. Everything else is engineering we own,
on an open driver — but this gate is unresolved and could still be a wall.
