/* syn_sync_delay.c — the SYNC-CRITICALITY probe (LD_PRELOAD, serve-safe)
 * =============================================================================
 * THE QUESTION THIS KILLS-OR-PROVES (in ONE on-card c32 run, no serve edit, no
 * new capture): the whole csengine raw-CS chain rests on the C40_TAIL_PROFILE
 * claim that the ~497 synStreamSynchronize/synchronizeEvent per forward are ON
 * the decode critical path ("497 x ~0.25ms ~= 124ms reclaimable"). BANZ_PHASE2
 * called that an INFERENCE and falsified its proxy (mark_step removal = FLAT).
 * This probe measures the claim DIRECTLY: charge a KNOWN host-serial cost into
 * each host fence and watch the live c32 step.
 *
 *   step(delay) grows ~ (syncs/fwd) * delay   => syncs ARE on the critical path
 *                                                => raw-CS sync-collapse WOULD help => BUILD-IT
 *   step(delay) ~ FLAT as delay rises          => syncs are overlapped behind device
 *                                                exec => collapsing them frees nothing
 *                                                => raw-CS is the flat prior => DROP-IT
 *
 * WHY THIS AND NOT A 2-LAYER LIVE CHAIN: the on-device island chain is M=1-gated
 * (chain_layer_covers: live nbytes must == the 12288 B [1,6144] capture; at c32
 * the bucket is M>1 so it DELEGATES to stock and never runs). Proving the claim
 * via a live chain at c32 needs M=32 captures + a per-step-correct batched MLA =
 * the weeks-long build the lever is supposed to justify FIRST. This probe needs
 * none of it: it charges the REAL c32 forward's REAL syncs and reads the slope.
 *
 * WHY SYNC-ONLY (does NOT wrap synLaunch): the launch-wrapping libsynfence.so is
 * documented to ZERO eager-op output on this build (RUN_CHAIN.md:120). synLaunch
 * interposition is the implicated path. This shim wraps ONLY the two host WAITS
 * (synStreamSynchronize / synEventSynchronize) — pure host blocks that touch NO
 * device memory, NO launch, NO buffer. Adding a host nanosleep AFTER the real
 * wait returns can only delay the host thread; it provably cannot change any
 * device output. Safe to LD_PRELOAD into the live serve.
 *
 * USE
 *   build:   cc -O2 -Wall -fPIC -shared -o libsynsyncdelay.so syn_sync_delay.c -ldl -lpthread -lrt
 *   serve:   LD_PRELOAD=$HOME/AI/mmel/libsynsyncdelay.so \
 *            SYN_FENCE_DELAY_US=<0|50|100|200> SYN_FENCE_DELAY_WHICH=stream \
 *            SYN_FENCE_OUT=/tmp/syncdelay.$RANK.log  <the serve cmd>
 *   read:    each worker prints HOST_FENCES + total INJECTED ms at exit (and on
 *            the 'P'/'M' CTL markers / synfence_snapshot()). Per-forward syncs =
 *            stream_sync / (#decode forwards). Compare step_med (server step-timer)
 *            across delay values: slope = d(step)/d(injected/fwd).
 *
 * ENV
 *   SYN_FENCE_DELAY_US     microseconds to hold the host INSIDE each charged fence
 *                          (after the real wait returns). 0 (default) = pure
 *                          pass-through (byte-identical to no preload).
 *   SYN_FENCE_DELAY_WHICH  stream | event | both   (default stream — route-2's
 *                          synStreamSynchronize is exactly what the chain collapses)
 *   SYN_FENCE_DELAY_SKIP   skip charging the first N fences (warmup); default 0
 *   SYN_FENCE_OUT          append snapshots here (default stderr)
 *   SYN_FENCE_CTL          optional FIFO/file; one byte 'R'/'P'/'M' = reset/print/mark
 *
 * SAFETY: every wrapper resolves the real symbol via dlsym(RTLD_NEXT) and forwards
 * verbatim; it changes NO arguments and NO return values. The only added effect is
 * an OPTIONAL host nanosleep (off unless SYN_FENCE_DELAY_US>0). Weak no-op exported
 * hooks let the SAME harness run with or without the preload.
 * =============================================================================
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdatomic.h>
#include <pthread.h>
#include <time.h>
#include <errno.h>

typedef int   synStatus_i;
typedef void *synStreamHandle_i;
typedef void *synEventHandle_i;

/* ----------------------------- counters ----------------------------------- */
typedef struct {
    atomic_long event_sync;     /* synEventSynchronize   (GC-thread drain fence) */
    atomic_long stream_sync;    /* synStreamSynchronize  (stream host fence)     */
    atomic_long charged;        /* fences that actually got a delay charged      */
    atomic_long injected_ns;    /* MEASURED injected host-ns (sum, all charges)  */
} sync_counters;

static sync_counters G = {0};

/* ----------------------------- delay config ------------------------------- */
#define WHICH_STREAM 1
#define WHICH_EVENT  2
static long g_delay_ns   = 0;          /* per-fence host hold, ns (0 = off)      */
static int  g_which      = WHICH_STREAM;
static long g_skip       = 0;          /* skip charging the first N fences       */
static atomic_long g_seen = 0;         /* total fences seen (for the skip gate)  */
static char g_label[128] = "";
static pthread_once_t g_once = PTHREAD_ONCE_INIT;

static synStatus_i (*real_event_sync)(synEventHandle_i)  = NULL;
static synStatus_i (*real_stream_sync)(synStreamHandle_i) = NULL;

static long env_long(const char *k, long dflt) {
    const char *v = getenv(k);
    if (!v || !*v) return dflt;
    char *end = NULL;
    long x = strtol(v, &end, 10);
    if (end == v) return dflt;
    return x;
}

static void init_once(void) {
    *(void **)(&real_event_sync)  = dlsym(RTLD_NEXT, "synEventSynchronize");
    *(void **)(&real_stream_sync) = dlsym(RTLD_NEXT, "synStreamSynchronize");

    long us = env_long("SYN_FENCE_DELAY_US", 0);
    g_delay_ns = (us > 0) ? us * 1000L : 0;
    g_skip     = env_long("SYN_FENCE_DELAY_SKIP", 0);
    const char *w = getenv("SYN_FENCE_DELAY_WHICH");
    if (w && *w) {
        if      (!strcmp(w, "event")) g_which = WHICH_EVENT;
        else if (!strcmp(w, "both"))  g_which = WHICH_STREAM | WHICH_EVENT;
        else                          g_which = WHICH_STREAM;   /* default/"stream" */
    }
    fprintf(stderr,
        "[syncdelay] LD_PRELOAD active. wrapping synStreamSynchronize=%p "
        "synEventSynchronize=%p | DELAY_US=%ld which=%s skip=%ld\n",
        (void *)real_stream_sync, (void *)real_event_sync, us,
        (g_which == (WHICH_STREAM|WHICH_EVENT)) ? "both" :
        (g_which == WHICH_EVENT) ? "event" : "stream", g_skip);
}

/* Hold the host for ~g_delay_ns, MEASURING the real elapsed (nanosleep can
 * over-sleep; we accumulate the measured time so the slope uses real injected
 * cost, not nominal). Only charges if this fence matches the WHICH mask and we
 * are past the skip warmup. */
static void maybe_delay(int which_bit) {
    if (g_delay_ns <= 0 || !(g_which & which_bit)) return;
    long seen = atomic_fetch_add(&g_seen, 1) + 1;
    if (seen <= g_skip) return;
    struct timespec t0, t1, req = { g_delay_ns / 1000000000L,
                                    g_delay_ns % 1000000000L };
    clock_gettime(CLOCK_MONOTONIC, &t0);
    while (nanosleep(&req, &req) == -1 && errno == EINTR) { /* restart remainder */ }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    long el = (t1.tv_sec - t0.tv_sec) * 1000000000L + (t1.tv_nsec - t0.tv_nsec);
    atomic_fetch_add(&G.charged, 1);
    atomic_fetch_add(&G.injected_ns, el);
}

/* ---------------------------- snapshot / ctl ------------------------------ */
static FILE *out_stream(void) {
    const char *p = getenv("SYN_FENCE_OUT");
    if (p && *p) { static FILE *f = NULL; if (!f) f = fopen(p, "a"); if (f) return f; }
    return stderr;
}

static void snapshot(const char *label) {
    long es = atomic_load(&G.event_sync);
    long ss = atomic_load(&G.stream_sync);
    long ch = atomic_load(&G.charged);
    long inj = atomic_load(&G.injected_ns);
    FILE *f = out_stream();
    fprintf(f,
        "[syncdelay][%s] HOST_FENCES=%ld (synEventSynchronize=%ld + "
        "synStreamSynchronize=%ld) | charged=%ld injected_ms=%.3f "
        "(avg_us/charge=%.2f)\n",
        label ? label : "", es + ss, es, ss, ch, inj / 1e6,
        ch > 0 ? (double)inj / 1000.0 / (double)ch : 0.0);
    fflush(f);
}

static void reset_all(void) {
    atomic_store(&G.event_sync, 0);
    atomic_store(&G.stream_sync, 0);
    atomic_store(&G.charged, 0);
    atomic_store(&G.injected_ns, 0);
    atomic_store(&g_seen, 0);
}

/* exported hooks (strong here; harness declares them weak so it runs without the
 * preload too — same surface as syn_fence_count.c). */
void synfence_reset(void) { reset_all(); }
void synfence_snapshot(const char *label) { snapshot(label); }
void synfence_get(long *host_fences, long *charged, long *event_sync,
                  long *stream_sync) {
    long es = atomic_load(&G.event_sync), ss = atomic_load(&G.stream_sync);
    if (host_fences) *host_fences = es + ss;
    if (charged)     *charged     = atomic_load(&G.charged);
    if (event_sync)  *event_sync  = es;
    if (stream_sync) *stream_sync = ss;
}

/* ------------------------------ wrappers ---------------------------------- */
synStatus_i synStreamSynchronize(synStreamHandle_i s) {
    pthread_once(&g_once, init_once);
    atomic_fetch_add(&G.stream_sync, 1);
    synStatus_i st = real_stream_sync ? real_stream_sync(s) : 0;
    maybe_delay(WHICH_STREAM);       /* charge AFTER the real wait: pure host-serial add */
    return st;
}

synStatus_i synEventSynchronize(synEventHandle_i e) {
    pthread_once(&g_once, init_once);
    atomic_fetch_add(&G.event_sync, 1);
    synStatus_i st = real_event_sync ? real_event_sync(e) : 0;
    maybe_delay(WHICH_EVENT);
    return st;
}

__attribute__((destructor)) static void on_unload(void) {
    snapshot(g_label[0] ? g_label : "AT_EXIT");
}
