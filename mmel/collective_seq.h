/* collective_seq.h — MMEL W7: on-device collective sequencing (TP=8).
 * =============================================================================
 * Sequence the HCCL all-reduce COMPLETION on-device (SOB / monitor / FENCE) so
 * the consumer compute op overlaps the collective with NO host barrier. This is
 * the W7 piece of the MMEL static-CB engine; today the per-layer all-reduce is a
 * host mark_step barrier (hpu_communicator.py:85), and the in-kernel
 * collective-wait hook (HL_CS_FLAGS_COLLECTIVE_WAIT) is a -EINVAL stub on
 * Gaudi-2 (gaudi2.c:12139 gaudi2_collective_wait_create_jobs -> -EINVAL). See
 * COLLECTIVE_SEQ_DESIGN.md for the full design + the on-card test plan.
 *
 * KEEP HCCL: this layer does NOT port the collective to raw-CS. The all-reduce
 * keeps running through HCCL on the NIC QPs. We only (a) observe its completion
 * via an ordinary sync-object (P1 = a Synapse external event bound to a SOB we
 * own; P2 = a 1-packet SIGNAL CB on the internal completion EDMA/PDMA queue),
 * and (b) gate the next compute op on that SOB with a plain HL_CS_FLAGS_WAIT CS
 * (the W1 PART-B monitor/FENCE primitive, silicon-proven). We do NOT use
 * HL_CS_FLAGS_COLLECTIVE_WAIT (dead on G2) on the real path.
 *
 * BUILD: off-card, plain gcc, links libcsengine (-I../csengine). Compiling needs
 * NO card. On-card tests need a FREE card (see COLLECTIVE_SEQ_DESIGN.md §6).
 *
 * THREADING/CTX: a colseq wraps an EXISTING cseng_ctx (the engine's single
 * compute ctx, one submit thread — same model as libcsengine). It opens no
 * device and no second ctx; it owns only SOB bookkeeping for the AR handoffs.
 *
 * ERROR MODEL: same as libcsengine — 0 / non-negative on success, negative on
 * failure with errno set and the reason captured in colseq_last_error(). Never
 * calls exit(); LOUD failures. All ioctl work is delegated to libcsengine.
 * =============================================================================
 */
#ifndef MMEL_COLLECTIVE_SEQ_H
#define MMEL_COLLECTIVE_SEQ_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#include "libcsengine.h"   /* cseng_ctx, cseng_signal, cseng_submit_* (W1 core) */

#ifdef __cplusplus
extern "C" {
#endif

#define COLSEQ_API_VERSION_MAJOR 1
#define COLSEQ_API_VERSION_MINOR 0

/* Max AR-handoff slots a colseq tracks. GLM-5.2 TP=8 = 156 all-reduce/step, but
 * the engine reuses a small ring per layer with monotonic SOB targets, so the
 * default ring is small. This caps the slot table; pick n_slots <= this. */
#define COLSEQ_MAX_SLOTS 256

/* opaque handle (owns per-slot SOB ids/targets + armed counters). */
typedef struct colseq colseq;

/* ============================ create / destroy ========================== */
/* Create a collective-sequencer over an EXISTING cseng_ctx. Reserves `n_slots`
 * SOB slots from the device's user sync-object range (read via the ctx's
 * cseng_sync_manager: first_available_sync_object + i). Returns a handle or NULL
 * (errno set, reason in colseq_global_last_error). Does NOT open a card. */
colseq *colseq_create(cseng_ctx *c, int n_slots);

/* Destroy: frees bookkeeping only (no device frees — the ctx owns the card). */
void colseq_destroy(colseq *cs);

const char *colseq_last_error(const colseq *cs);
const char *colseq_global_last_error(void);

/* ===================== the consumer gate (load-bearing) ================= */
/* PER-TOKEN, PER-ALL-REDUCE: arm the consumer compute queue to wait ON-DEVICE
 * for AR slot `slot`'s completion. This is the W1 PART-B consumer-wait: it
 * submits an HL_CS_FLAGS_WAIT CS on `consumer_queue` that arms a monitor on the
 * slot's SOB (GREATER_OR_EQUAL the slot's current target) ending in a QMAN
 * FENCE that stalls the consumer's CP until the collective's completion has
 * incremented the SOB. NO host fence is involved.
 *
 * `slot`           : 0..n_slots-1 (the AR handoff this consumer depends on).
 * `consumer_queue` : a sync-stream compute queue (CSENG_Q_MME_0_0 / _TPC_0_0).
 *
 * The dependency is referenced by the slot's PRODUCER seq (set by P1's external
 * event having been wired to this SOB, or by colseq_producer_signal for P2);
 * colseq tracks the last producer seq per slot. If the producer seq is not yet
 * known for `slot`, returns -1 with EINVAL.
 *
 * Returns: 1 = monitor ARMED on-device (*out_wseq = the WAIT CS's own seq),
 *          0 = the collective had ALREADY completed (dependency met, nothing
 *              armed; libcsengine convention, see cseng_submit_wait_on),
 *         <0 = error (errno set). */
int colseq_consumer_wait(colseq *cs, int slot, int consumer_queue,
                         uint64_t *out_wseq);

/* ===================== P2 producer (raw-CS fallback) ==================== */
/* P2 path: emit the SIGNAL that marks AR slot `slot` done, as a kernel-built
 * SIGNAL CS on `completion_queue` (the internal EDMA/PDMA HCCL drains its
 * completion to — pinned by on-card test T2). Ordered after the collective on
 * that queue, it increments the slot's SOB when the collective's completion work
 * drains. Records the slot's producer seq (used by colseq_consumer_wait) and
 * advances the slot's expected target.
 *
 * NOTE: do NOT pass a NIC queue here — NIC queues are not sync-stream on Gaudi-2
 * (gaudi2.c:2782-2787); the SOB is incremented by the completion EDMA/PDMA, not
 * the NIC. `completion_queue` must be a sync-stream queue. (P1 needs no producer
 * call: HCCL's own completion event increments the SOB — see colseq_slot_sob.)
 *
 * Returns 0 / <0; fills *out if non-NULL (the SIGNAL's seq + sob_off). */
int colseq_producer_signal(colseq *cs, int slot, int completion_queue,
                           cseng_signal *out);

/* ===================== P1 external-event SOB binding =================== */
/* P1 path (production): report slot `slot`'s SOB id + absolute cfg address so the
 * caller can bind it as the backing SOB of HCCL's Synapse completion event
 * (synLaunchWithExternalEvents). HCCL's completion then increments THIS SOB and
 * colseq_consumer_wait gates on it — no producer CB, HCCL untouched.
 *
 * After binding, the caller tells colseq the producer seq for the slot (the
 * external-event/collective CS seq) via colseq_set_producer_seq so the consumer
 * wait can reference it. (sob_cfg_addr is resolved from the sync-manager block;
 * if the ctx has not provided the sync-mngr base, returns -1.)
 *
 * Returns 0 / <0; fills *sob_id and *sob_cfg_addr. */
int colseq_slot_sob(colseq *cs, int slot, uint32_t *sob_id,
                    uint64_t *sob_cfg_addr);

/* Record the producer (collective/external-event) seq for `slot` (P1), so a
 * later colseq_consumer_wait references it. Also bumps the slot's expected
 * target. Returns 0 / <0. */
int colseq_set_producer_seq(colseq *cs, int slot, uint64_t producer_seq);

/* ===================== negative control (the -EINVAL root) ============== */
/* T1 on-card NEGATIVE CONTROL: submit ONE CS with HL_CS_FLAGS_COLLECTIVE_WAIT +
 * `collective_engine_id` on `master_queue`, to CONFIRM the kernel rejects it on
 * THIS box (gaudi2_collective_wait_create_jobs -> -EINVAL). This is the ONLY
 * place collective_seq touches that flag, and it EXPECTS failure — it proves why
 * the real path uses plain WAIT instead. The device stays OPERATIONAL (it is a
 * validation drop, not a fault).
 *
 * Returns:  1 = the kernel REJECTED it (errno==EINVAL) — EXPECTED, the stub is
 *               confirmed live on this card,
 *           0 = the kernel ACCEPTED it (UNEXPECTED on G2 — flag the surprise),
 *          <0 = a DIFFERENT error (errno set; e.g. EBUSY/EPERM = dirty/no ctx).
 * `*out_errno` (optional) returns the raw errno seen. */
int colseq_probe_collective_wait(colseq *cs, int master_queue,
                                 uint32_t collective_engine_id, int *out_errno);

/* ============================== counters =============================== */
/* Decisive on-device-sync assertion (mirrors cseng_get_armed_counters):
 *   armed   = consumer WAITs that armed an on-device monitor (a correct run > 0),
 *   already = WAITs that found the collective already done,
 *   signals = P2 producer SIGNALs emitted.
 * Reset with colseq_reset_counters. */
void colseq_get_counters(const colseq *cs, long *armed, long *already, long *signals);
void colseq_reset_counters(colseq *cs);

/* The underlying ctx (for callers that interleave libcsengine calls). */
cseng_ctx *colseq_ctx(const colseq *cs);

#ifdef __cplusplus
}
#endif
#endif /* MMEL_COLLECTIVE_SEQ_H */
