/* collective_seq.c — MMEL W7 on-device collective sequencing (TP=8).
 * =============================================================================
 * Implements collective_seq.h on top of the W1 libcsengine submit core. Every
 * device interaction is delegated to libcsengine's public API (cseng_submit_
 * signal / cseng_submit_wait_on / cseng_sync_manager / ...), EXCEPT the single
 * negative-control probe (colseq_probe_collective_wait), which issues ONE raw
 * HL_CS with HL_CS_FLAGS_COLLECTIVE_WAIT to confirm the kernel rejects it on
 * Gaudi-2 (gaudi2_collective_wait_create_jobs -> -EINVAL, gaudi2.c:12139). That
 * is the ONLY place this file touches the dead flag, and it EXPECTS -EINVAL.
 *
 * The real path is the W1 PART-B mechanism: a plain HL_CS_FLAGS_WAIT CS on the
 * consumer compute queue arms an on-device monitor on a SOB that the collective's
 * completion increments (P1 = HCCL's Synapse external event bound to that SOB;
 * P2 = a kernel-built SIGNAL CS on the internal completion EDMA/PDMA queue). No
 * host barrier. HCCL is untouched.
 *
 * Build: off-card, plain gcc, links libcsengine. See COLLECTIVE_SEQ_DESIGN.md.
 * =============================================================================
 */
#define _GNU_SOURCE
#include "collective_seq.h"

/* csengine's verified UAPI mirror — for the negative-control probe ONLY. It
 * defines struct hl_cs_*, the HL_CS_FLAGS_*, and DRM_IOCTL_HL_CS, all pinned to
 * the on-box 1.24.0-1007 header and cross-checked by csengine/abi_check. */
#include "hl_uapi.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <errno.h>
#include <sys/ioctl.h>

/* csengine/hl_uapi.h mirrors only the flags W1 used; it deliberately omits
 * COLLECTIVE_WAIT (the dead flag). Define it here, pinned to the on-box UAPI
 * /usr/include/drm/habanalabs_accel.h:1553 (HL_CS_FLAGS_COLLECTIVE_WAIT 0x8).
 * Used ONLY by the negative-control probe, which EXPECTS the kernel to -EINVAL
 * it (gaudi2_collective_wait_create_jobs stub, gaudi2.c:12139). */
#ifndef HL_CS_FLAGS_COLLECTIVE_WAIT
#define HL_CS_FLAGS_COLLECTIVE_WAIT 0x8
#endif

/* ------------------------------------------------------------- bookkeeping */
typedef struct {
	uint32_t sob_id;        /* user SOB id for this AR handoff slot           */
	uint64_t producer_seq;  /* last producer (collective/external-event/P2)   */
	uint32_t target;        /* current expected SOB target (GEQ in the WAIT)  */
	bool     has_producer;  /* a producer seq has been set for this slot      */
} colseq_slot;

struct colseq {
	cseng_ctx  *ctx;            /* the engine's single compute ctx (not owned) */
	int         n_slots;
	colseq_slot slots[COLSEQ_MAX_SLOTS];
	uint32_t    first_sob;      /* first_available_sync_object (sync-mngr)     */
	bool        have_sync_mgr;  /* sync-manager info was readable              */
	/* decisive on-device-sync counters (mirror cseng armed counters). */
	long armed, already, signals;
	char err[256];
};

static char g_global_err[256] = "";

static void cs_set_err(colseq *cs, const char *fmt, ...) {
	int e = errno;
	char buf[160];
	va_list ap; va_start(ap, fmt);
	vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	if (cs) snprintf(cs->err, sizeof cs->err, "%s (errno=%d %s)", buf, e, strerror(e));
	snprintf(g_global_err, sizeof g_global_err, "%s (errno=%d %s)", buf, e, strerror(e));
	errno = e;
}

const char *colseq_last_error(const colseq *cs){ return cs ? cs->err : g_global_err; }
const char *colseq_global_last_error(void){ return g_global_err; }
cseng_ctx  *colseq_ctx(const colseq *cs){ return cs ? cs->ctx : NULL; }

/* ============================ create / destroy ========================== */
colseq *colseq_create(cseng_ctx *c, int n_slots) {
	if (!c || n_slots <= 0 || n_slots > COLSEQ_MAX_SLOTS) {
		errno = EINVAL;
		snprintf(g_global_err, sizeof g_global_err,
		         "colseq_create: bad args (ctx=%p n_slots=%d, max=%d)",
		         (void*)c, n_slots, COLSEQ_MAX_SLOTS);
		return NULL;
	}
	colseq *cs = calloc(1, sizeof *cs);
	if (!cs) { errno = ENOMEM; snprintf(g_global_err, sizeof g_global_err, "colseq_create: OOM"); return NULL; }
	cs->ctx = c;
	cs->n_slots = n_slots;

	/* Reserve SOB ids from the device user range. cseng_sync_manager reads
	 * HL_INFO_SYNC_MANAGER (first_available_sync_object). If it fails (e.g. no
	 * card yet in an off-card unit test), we keep going with have_sync_mgr=false:
	 * the SOB ids stay 0 and the real on-card path requires the sync-mgr read to
	 * have succeeded (consumer_wait/slot_sob check have_sync_mgr). */
	uint32_t first_sob = 0, first_mon = 0, first_cq = 0;
	if (cseng_sync_manager(c, &first_sob, &first_mon, &first_cq) == 0) {
		cs->first_sob = first_sob;
		cs->have_sync_mgr = true;
	} else {
		cs->have_sync_mgr = false;   /* off-card / no ctx: defer; flagged on use */
	}

	for (int i = 0; i < n_slots; i++) {
		cs->slots[i].sob_id = cs->have_sync_mgr ? (cs->first_sob + (uint32_t)i) : 0;
		cs->slots[i].producer_seq = 0;
		cs->slots[i].target = 0;
		cs->slots[i].has_producer = false;
	}
	cs->err[0] = '\0';
	return cs;
}

void colseq_destroy(colseq *cs) {
	if (!cs) return;
	/* No device frees: the ctx owns the card; SOB ids are just indices into the
	 * device's user range, nothing to release. */
	free(cs);
}

/* --------------------------------------------------------- slot validation */
static int slot_ok(colseq *cs, int slot) {
	if (!cs) { errno = EINVAL; return -1; }
	if (slot < 0 || slot >= cs->n_slots) {
		errno = EINVAL;
		cs_set_err(cs, "slot %d out of range [0,%d)", slot, cs->n_slots);
		return -1;
	}
	return 0;
}

/* ===================== the consumer gate (load-bearing) ================= */
/* W1 PART-B consumer-wait, cast for the collective: arm an on-device monitor on
 * the slot's SOB via a plain HL_CS_FLAGS_WAIT CS on the consumer compute queue.
 * The dependency is the slot's recorded producer seq (P1 external event or P2
 * SIGNAL). No host fence. */
int colseq_consumer_wait(colseq *cs, int slot, int consumer_queue, uint64_t *out_wseq) {
	if (slot_ok(cs, slot) != 0) return -1;
	if (!cs->have_sync_mgr) {
		errno = EINVAL;
		cs_set_err(cs, "consumer_wait: sync-manager info unavailable (need a live ctx)");
		return -1;
	}
	colseq_slot *s = &cs->slots[slot];
	if (!s->has_producer) {
		errno = EINVAL;
		cs_set_err(cs, "consumer_wait: slot %d has no producer seq yet "
		               "(call colseq_producer_signal (P2) or colseq_set_producer_seq (P1) first)",
		           slot);
		return -1;
	}

	uint64_t wseq = 0;
	/* This is exactly cseng_submit_wait_on: HL_CS_FLAGS_WAIT on the consumer
	 * queue, arming a monitor (GREATER_OR_EQUAL) on the producer's SOB and a
	 * QMAN FENCE that stalls the consumer CP on-device until the SOB is reached.
	 * The kernel resolves the SOB from the producer seq's signal CS — NOT
	 * COLLECTIVE_WAIT (dead on G2). */
	int r = cseng_submit_wait_on(cs->ctx, consumer_queue, s->producer_seq, &wseq);
	if (r < 0) {
		int e = errno;
		cs_set_err(cs, "consumer_wait: cseng_submit_wait_on q=%d on producer_seq=%llu failed: %s",
		           consumer_queue, (unsigned long long)s->producer_seq, cseng_last_error(cs->ctx));
		errno = e;
		return -1;
	}
	if (r == 0) {
		/* collective already completed: dependency met, nothing armed. */
		cs->already++;
		if (out_wseq) *out_wseq = 0;
		return 0;
	}
	cs->armed++;
	if (out_wseq) *out_wseq = wseq;
	return 1;
}

/* ===================== P2 producer (raw-CS fallback) ==================== */
/* Mark slot `slot` done with a kernel-built SIGNAL CS on the completion queue
 * (the internal EDMA/PDMA HCCL drains its completion to — pinned by T2). Records
 * the producer seq + advances the target. Delegates to cseng_submit_signal —
 * byte-identical to gaudi2_gen_signal_cb. */
int colseq_producer_signal(colseq *cs, int slot, int completion_queue, cseng_signal *out) {
	if (slot_ok(cs, slot) != 0) return -1;
	cseng_signal sg; memset(&sg, 0, sizeof sg);
	int r = cseng_submit_signal(cs->ctx, completion_queue, &sg);
	if (r != 0) {
		int e = errno;
		cs_set_err(cs, "producer_signal: cseng_submit_signal q=%d failed: %s",
		           completion_queue, cseng_last_error(cs->ctx));
		errno = e;
		return -1;
	}
	colseq_slot *s = &cs->slots[slot];
	s->producer_seq = sg.seq;
	s->has_producer = true;
	s->target++;            /* each signal bumps the SOB once (gen_signal_cb inc=1) */
	cs->signals++;
	if (out) *out = sg;
	return 0;
}

/* ===================== P1 external-event SOB binding =================== */
/* Report slot `slot`'s SOB id + absolute cfg address so the caller can bind it
 * as HCCL's Synapse completion-event backing SOB. The cfg address is the SOB's
 * config-register address inside the sync-manager block; we resolve it from the
 * SOB id using the Gaudi-2 convention gaudi2_gen_signal_cb encodes
 * (ctl ADDR = sob_id*4, SOB base) — i.e. the per-SOB stride is 4 bytes within
 * the SOB cfg base. The absolute base (sob_cfg_base) is a device constant the
 * caller resolves from the mapped sync-mngr block (HL_CB get-hw-block); here we
 * return the SOB id and the byte offset (sob_id*4), and the absolute address as
 * (offset) for the caller to add its base to. We expose the id explicitly so the
 * caller (Synapse external-event binding) can address it either way. */
int colseq_slot_sob(colseq *cs, int slot, uint32_t *sob_id, uint64_t *sob_cfg_addr) {
	if (slot_ok(cs, slot) != 0) return -1;
	if (!cs->have_sync_mgr) {
		errno = EINVAL;
		cs_set_err(cs, "slot_sob: sync-manager info unavailable (need a live ctx)");
		return -1;
	}
	colseq_slot *s = &cs->slots[slot];
	if (sob_id) *sob_id = s->sob_id;
	/* byte offset of this SOB within the SOB cfg block (gaudi2_gen_signal_cb:
	 * ctl ADDR = sob_id*4). The caller adds the mapped sync-mngr SOB base. */
	if (sob_cfg_addr) *sob_cfg_addr = (uint64_t)s->sob_id * 4u;
	return 0;
}

int colseq_set_producer_seq(colseq *cs, int slot, uint64_t producer_seq) {
	if (slot_ok(cs, slot) != 0) return -1;
	colseq_slot *s = &cs->slots[slot];
	s->producer_seq = producer_seq;
	s->has_producer = true;
	s->target++;   /* the bound external event increments the SOB once per AR */
	return 0;
}

/* ===================== negative control (the -EINVAL root) ============== */
/* Submit ONE HL_CS with HL_CS_FLAGS_COLLECTIVE_WAIT on master_queue and CONFIRM
 * the kernel rejects it (gaudi2_collective_wait_create_jobs -> -EINVAL). This
 * proves on the card why the real path uses plain WAIT. We build the chunk the
 * same way cseng_submit_wait_on does (signal_seq_arr present, as the WAIT path
 * requires), set collective_engine_id, and flip the flag to COLLECTIVE_WAIT.
 *
 * We use the raw ioctl here (via cseng_fd) on purpose: libcsengine deliberately
 * has no COLLECTIVE_WAIT entry point (it is dead), and this probe must hit the
 * kernel path directly to read its errno. It submits exactly one CS and expects
 * it to be REJECTED at validation (device stays OPERATIONAL). */
int colseq_probe_collective_wait(colseq *cs, int master_queue,
                                 uint32_t collective_engine_id, int *out_errno) {
	if (!cs) { errno = EINVAL; return -1; }
	int fd = cseng_fd(cs->ctx);
	if (fd < 0) {
		errno = EBADF;
		cs_set_err(cs, "probe_collective_wait: no fd (ctx not open)");
		return -1;
	}

	/* A WAIT-class CS needs a signal_seq_arr; provide a dummy 1-entry array so we
	 * exercise the COLLECTIVE_WAIT validation/dispatch (not the seq-extract
	 * error). The kernel reaches collective_wait_create_jobs which returns
	 * -EINVAL on G2 regardless of the seq value. */
	uint64_t seqarr[1] = { 0 };
	struct hl_cs_chunk chunk; memset(&chunk, 0, sizeof chunk);
	chunk.queue_index = (uint32_t)master_queue;
	chunk.signal_seq_arr = (uint64_t)(uintptr_t)seqarr;
	chunk.num_signal_seq_arr = 1;
	chunk.collective_engine_id = collective_engine_id;  /* the NIC engine id */

	union hl_cs_args csargs; memset(&csargs, 0, sizeof csargs);
	csargs.in.chunks_execute = (uint64_t)(uintptr_t)&chunk;
	csargs.in.num_chunks_execute = 1;
	csargs.in.cs_flags = HL_CS_FLAGS_COLLECTIVE_WAIT;   /* 0x8 — the dead flag */

	int rc = ioctl(fd, DRM_IOCTL_HL_CS, &csargs);
	int e = errno;
	if (out_errno) *out_errno = (rc == 0) ? 0 : e;

	if (rc == 0) {
		/* Kernel ACCEPTED it — UNEXPECTED on Gaudi-2. Flag the surprise loudly:
		 * it would mean this box's driver implements the collective-wait path
		 * (contradicting gaudi2.c:12139) — re-examine before relying on it. */
		cs_set_err(cs, "probe_collective_wait: kernel ACCEPTED COLLECTIVE_WAIT "
		               "(UNEXPECTED on G2 — gaudi2_collective_wait_create_jobs should -EINVAL)");
		return 0;
	}
	if (e == EINVAL) {
		/* EXPECTED: the stub is confirmed live on this card. */
		errno = e;
		cs_set_err(cs, "probe_collective_wait: kernel REJECTED COLLECTIVE_WAIT with EINVAL "
		               "(EXPECTED — confirms gaudi2 collective_wait_create_jobs stub; "
		               "real path uses plain WAIT on a collective-signaled SOB)");
		return 1;
	}
	/* A different error (EBUSY/EPERM = dirty/no ctx, EFAULT = arg bug, ...). */
	errno = e;
	cs_set_err(cs, "probe_collective_wait: COLLECTIVE_WAIT failed with a NON-EINVAL errno "
	               "(expected EINVAL; got %d %s) — check device state / args", e, strerror(e));
	return -1;
}

/* ============================== counters =============================== */
void colseq_get_counters(const colseq *cs, long *armed, long *already, long *signals) {
	if (!cs) return;
	if (armed)   *armed   = cs->armed;
	if (already) *already = cs->already;
	if (signals) *signals = cs->signals;
}
void colseq_reset_counters(colseq *cs) {
	if (!cs) return;
	cs->armed = cs->already = cs->signals = 0;
}
