/* syn_fence_count.c — MMEL W3 host-fence tally (LD_PRELOAD interposer)
 * =============================================================================
 * The W0-style ioctl tally, raised to the SYNAPSE host-fence layer. cs_poc/W1
 * counted DRM `HL_WAIT_CS` ioctls; route-2 rides Synapse, so the fence that
 * matters is the *Synapse host wait* — `synEventSynchronize` (the per-recorded-
 * event GC-thread drain, device.cpp:837) and `synStreamSynchronize` (the
 * stream-level host fence, stream.cpp:113). This shim wraps those symbols (plus
 * the launch + event lifecycle) and tallies each call, partitioned into phases
 * the harness marks via a tiny control file, so we can answer the W3 question
 * DIRECTLY ON A REAL RECIPE:
 *
 *     host fences per launch-group  =  (synEventSynchronize + synStreamSynchronize)
 *                                       counted during the measured phase
 *                                      ----------------------------------------
 *                                                  N launches
 *
 * The W0 thesis generalized: if route-2 collapses the per-launch fence, this
 * ratio -> ~1/launch-group (one stream-sync for the whole N-launch run), NOT
 * ~1..2 per launch (the bridge's per-recipe-island recorded-event model).
 *
 * HOW IT IS USED
 *   LD_PRELOAD=$HOME/AI/mmel/libsynfence.so <the harness binary/python>
 * The harness (C or Python) signals phase boundaries by writing one byte to the
 * FIFO/file named in $SYN_FENCE_CTL (default /tmp/syn_fence_ctl):
 *     'R' = reset all counters to 0          (call once at the start of a phase)
 *     'P' = print + freeze a snapshot to     $SYN_FENCE_OUT (default stderr)
 *     'M' = mark: print a one-line counter snapshot tagged with the marker text
 * Simpler: the harness can just call the exported C hooks (synfence_reset(),
 * synfence_snapshot(label), synfence_get(...)) — they are weak no-ops if the
 * shim is NOT preloaded, so the SAME harness source runs with or without it.
 *
 * WHY AN INTERPOSER (not the bridge's own counters): the decisive proof must be
 * INDEPENDENT of the bridge — the standalone C harness (w3_route2.c) does not
 * use the bridge at all, it calls libSynapse directly. The interposer counts the
 * real libSynapse entry points either way (bridge-driven Python OR standalone C),
 * so the SAME instrument measures both proof layers. It is also adversarial: it
 * cannot be fooled by a code path that *thinks* it took one wait — it counts the
 * actual syscalls into Synapse.
 *
 * BUILD (off-card, no Habana libs needed — it only needs dlsym):
 *   cc -O2 -fPIC -shared -o libsynfence.so syn_fence_count.c -ldl
 *
 * SAFETY: pure pass-through. Every wrapper resolves the real symbol via
 * dlsym(RTLD_NEXT, ...) and forwards verbatim; it only increments a counter and
 * (optionally) prints. It changes NO arguments and NO return values, so it
 * cannot alter device behavior or correctness. If a symbol is absent in the
 * loaded libSynapse, the wrapper is simply never called.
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

/* ---- the synStatus type is just an int enum in synapse_common_types; we do not
 * include the header (keep the shim header-free) and treat returns as the
 * underlying int. The real prototypes use opaque pointer handles. ---- */
typedef int synStatus_i;
typedef void *synStreamHandle_i;
typedef void *synEventHandle_i;
typedef void *synRecipeHandle_i;

/* ----------------------------- the counters ------------------------------- */
typedef struct {
    atomic_long event_sync;     /* synEventSynchronize         (the GC-thread drain fence)  */
    atomic_long stream_sync;    /* synStreamSynchronize        (the stream host fence)      */
    atomic_long event_query;    /* synEventQuery               (non-blocking poll)          */
    atomic_long stream_query;   /* synStreamQuery                                            */
    atomic_long launch;         /* synLaunch                                                 */
    atomic_long launch_ext;     /* synLaunchWithExternalEvents(+Ext)                         */
    atomic_long event_record;   /* synEventRecord                                            */
    atomic_long stream_wait_ev; /* synStreamWaitEvent          (on-device cross-stream dep)  */
} synfence_counters;

static synfence_counters G = {0};

/* Phase label for snapshots (set via 'M' marker or synfence_snapshot). */
static char g_label[128] = "";
static pthread_once_t g_once = PTHREAD_ONCE_INIT;

/* resolved real symbols */
static synStatus_i (*real_recipe_serialize)(synRecipeHandle_i, const char *) = NULL;
static synStatus_i (*real_event_sync)(synEventHandle_i) = NULL;
static synStatus_i (*real_stream_sync)(synStreamHandle_i) = NULL;
static synStatus_i (*real_event_query)(synEventHandle_i) = NULL;
static synStatus_i (*real_stream_query)(synStreamHandle_i) = NULL;
static synStatus_i (*real_launch)(synStreamHandle_i, const void *, uint32_t,
                                  uint64_t, synRecipeHandle_i, uint32_t) = NULL;
static synStatus_i (*real_launch_ext)(synStreamHandle_i, const void *, uint32_t,
                                      uint64_t, synRecipeHandle_i,
                                      synEventHandle_i *, uint32_t, uint32_t) = NULL;
static synStatus_i (*real_launch_ext2)(synStreamHandle_i, const void *, uint32_t,
                                       uint64_t, synRecipeHandle_i,
                                       synEventHandle_i *, uint32_t, uint32_t) = NULL;
static synStatus_i (*real_event_record)(synEventHandle_i, synStreamHandle_i) = NULL;
static synStatus_i (*real_stream_wait_ev)(synStreamHandle_i, synEventHandle_i, uint32_t) = NULL;

#define RESOLVE(slot, name) \
    do { if (!(slot)) { *(void **)(&(slot)) = dlsym(RTLD_NEXT, name); } } while (0)

static void resolve_all(void) {
    RESOLVE(real_recipe_serialize, "synRecipeSerialize");
    RESOLVE(real_event_sync,   "synEventSynchronize");
    RESOLVE(real_stream_sync,  "synStreamSynchronize");
    RESOLVE(real_event_query,  "synEventQuery");
    RESOLVE(real_stream_query, "synStreamQuery");
    RESOLVE(real_launch,       "synLaunch");
    RESOLVE(real_launch_ext,   "synLaunchWithExternalEvents");
    RESOLVE(real_launch_ext2,  "synLaunchWithExternalEventsExt");
    RESOLVE(real_event_record, "synEventRecord");
    RESOLVE(real_stream_wait_ev, "synStreamWaitEvent");
}

static void init_once(void) {
    resolve_all();
    fprintf(stderr,
            "[synfence] LD_PRELOAD active. Wrapping synEventSynchronize / "
            "synStreamSynchronize / synLaunch* / synEventRecord / synStreamWaitEvent.\n"
            "[synfence]   resolved: evsync=%p strsync=%p launch=%p launchExt=%p\n",
            (void *)real_event_sync, (void *)real_stream_sync,
            (void *)real_launch, (void *)real_launch_ext);
}

/* --------------------------- snapshot / control --------------------------- */
static FILE *out_stream(void) {
    const char *p = getenv("SYN_FENCE_OUT");
    if (p && *p) {
        static FILE *f = NULL;
        if (!f) f = fopen(p, "a");
        if (f) return f;
    }
    return stderr;
}

/* The decisive line. host_fences = the host WAITS only (event+stream sync), which
 * is the W0 "host WAIT_CS/step" generalized to Synapse. */
static void snapshot(const char *label) {
    long es = atomic_load(&G.event_sync);
    long ss = atomic_load(&G.stream_sync);
    long eq = atomic_load(&G.event_query);
    long sq = atomic_load(&G.stream_query);
    long la = atomic_load(&G.launch);
    long lae = atomic_load(&G.launch_ext);
    long er = atomic_load(&G.event_record);
    long swe = atomic_load(&G.stream_wait_ev);
    long host_fences = es + ss;
    long launches = la + lae;
    FILE *f = out_stream();
    fprintf(f,
        "[synfence][%s] HOST_FENCES=%ld (synEventSynchronize=%ld + synStreamSynchronize=%ld) | "
        "launches=%ld (synLaunch=%ld synLaunchExt=%ld) | "
        "queries: ev=%ld str=%ld | eventRecord=%ld streamWaitEvent=%ld",
        label ? label : "", host_fences, es, ss, launches, la, lae, eq, sq, er, swe);
    if (launches > 0)
        fprintf(f, " | HOST_FENCES_PER_LAUNCH=%.3f", (double)host_fences / (double)launches);
    fprintf(f, "\n");
    fflush(f);
}

static void reset_all(void) {
    atomic_store(&G.event_sync, 0);
    atomic_store(&G.stream_sync, 0);
    atomic_store(&G.event_query, 0);
    atomic_store(&G.stream_query, 0);
    atomic_store(&G.launch, 0);
    atomic_store(&G.launch_ext, 0);
    atomic_store(&G.event_record, 0);
    atomic_store(&G.stream_wait_ev, 0);
}

/* ---- exported hooks the harness can call directly (strong defs here; the
 *      harness declares them __attribute__((weak)) so it links + runs even when
 *      the shim is NOT preloaded). ---- */
void synfence_reset(void) { reset_all(); }
void synfence_snapshot(const char *label) { snapshot(label); }
void synfence_get(long *host_fences, long *launches, long *event_sync,
                  long *stream_sync) {
    long es = atomic_load(&G.event_sync), ss = atomic_load(&G.stream_sync);
    long la = atomic_load(&G.launch), lae = atomic_load(&G.launch_ext);
    if (host_fences) *host_fences = es + ss;
    if (launches) *launches = la + lae;
    if (event_sync) *event_sync = es;
    if (stream_sync) *stream_sync = ss;
}

/* ============================= the wrappers ============================== */
synStatus_i synEventSynchronize(synEventHandle_i e) {
    pthread_once(&g_once, init_once);
    atomic_fetch_add(&G.event_sync, 1);
    return real_event_sync ? real_event_sync(e) : 0;
}

synStatus_i synStreamSynchronize(synStreamHandle_i s) {
    pthread_once(&g_once, init_once);
    atomic_fetch_add(&G.stream_sync, 1);
    return real_stream_sync ? real_stream_sync(s) : 0;
}

synStatus_i synEventQuery(synEventHandle_i e) {
    pthread_once(&g_once, init_once);
    atomic_fetch_add(&G.event_query, 1);
    return real_event_query ? real_event_query(e) : 0;
}

synStatus_i synStreamQuery(synStreamHandle_i s) {
    pthread_once(&g_once, init_once);
    atomic_fetch_add(&G.stream_query, 1);
    return real_stream_query ? real_stream_query(s) : 0;
}

/* ---- launch-tensor-info dumper (ground-truth name<->device-address mapping) ----
 * When $SYN_DUMP_LAUNCH_TENSORS=<path> is set, the FIRST launch writes one line per
 * launch tensor:  <tensorName>\t<pTensorAddress>\n  to <path>. This is the bridge's
 * OWN binding (the array it passes to synLaunch), so a capture helper can join it to
 * its tensors' data_ptr() and learn EXACTLY which staged tensor the recipe expects at
 * each opaque numeric name -- no order guessing. Layout mirrors synLaunchTensorInfo
 * (syn_min.h:107): {const char* name; uint64_t addr; uint32_t type; uint64_t
 * size[25]; uint64_t id;} -> sizeof == 8+8+4(+4 pad)+8*25+8 = 232 bytes, name at +0,
 * addr at +8 (verified against synapse_api_types.h:91). */
typedef struct {
    const char *tensorName;
    uint64_t    pTensorAddress;
    uint32_t    tensorType;
    uint64_t    tensorSize[25];
    uint64_t    tensorId;
} synLaunchTensorInfo_i;

static atomic_int g_launch_seq = 0;

/* ---- recipe serializer (door B for the eager-only custom op) ----
 * When $SYN_DUMP_RECIPE=<prefix> is set, serialize EACH DISTINCT recipe handle
 * seen at synLaunch ONCE, to <prefix>.<n>.recipe (n = the order the distinct handle
 * first appears). The eager fp8 op's recipe never lands in the disk-cache on this
 * eager-pipeline build (the recipe is in-memory only), but the handle IS passed to
 * synLaunch -- so the live handle's synRecipeSerialize is the supported way to get
 * the opaque blob. A process compiles several recipes (the fp8 op + the oracle's
 * convert_from_uint4 sub-ops); we serialize them all and the capture helper picks
 * the fp8 one by deserializing + matching the tensor signature. Idempotent per
 * handle (a small fixed table; the capture has <~16 distinct recipes). */
#define MAX_SEEN_RECIPES 64
static void *g_seen_recipe[MAX_SEEN_RECIPES];
static int   g_seen_n = 0;
static pthread_mutex_t g_recipe_mtx = PTHREAD_MUTEX_INITIALIZER;

static void maybe_serialize_recipe(synRecipeHandle_i r) {
    const char *prefix = getenv("SYN_DUMP_RECIPE");
    if (!prefix || !*prefix || !r || !real_recipe_serialize) return;
    pthread_mutex_lock(&g_recipe_mtx);
    int seen = 0;
    for (int i = 0; i < g_seen_n; ++i) if (g_seen_recipe[i] == r) { seen = 1; break; }
    if (!seen && g_seen_n < MAX_SEEN_RECIPES) {
        int idx = g_seen_n;
        g_seen_recipe[g_seen_n++] = r;
        pthread_mutex_unlock(&g_recipe_mtx);
        char path[1024];
        snprintf(path, sizeof(path), "%s.%d.recipe", prefix, idx);
        synStatus_i st = real_recipe_serialize(r, path);
        fprintf(stderr, "[synfence] serialized recipe handle %p -> %s (synStatus=%d)\n",
                (void *)r, path, (int)st);
        return;
    }
    pthread_mutex_unlock(&g_recipe_mtx);
}

/* Append EVERY launch's tensor array to $SYN_DUMP_LAUNCH_TENSORS, each block led by
 * a header '# launch <seq> tensors=<n>' then '<name>\t<addr>' lines. A process
 * compiles several recipes (the fused op + oracle sub-ops); the capture helper picks
 * the block whose NAME SET equals the deserialized routed recipe's -> the exact
 * (name->buffer) map the bridge used for THAT recipe. We never truncate (append),
 * so concurrent recipes are all recorded. */
static void dump_launch_tensors(const void *ti, uint32_t n) {
    const char *path = getenv("SYN_DUMP_LAUNCH_TENSORS");
    if (!path || !*path) return;
    int seq = atomic_fetch_add(&g_launch_seq, 1);
    FILE *f = fopen(path, "a");
    if (!f) return;
    const synLaunchTensorInfo_i *a = (const synLaunchTensorInfo_i *)ti;
    fprintf(f, "# launch %d tensors=%u\n", seq, n);
    for (uint32_t i = 0; i < n; ++i) {
        const char *nm = a[i].tensorName ? a[i].tensorName : "(null)";
        /* name<TAB>addr<TAB>tensorId : tensorId is the STABLE join key to the
         * recipe's synTensorRetrieveLaunchInfoById (the launch tensorName and the
         * recipe-retrieved tensorName use different name spaces in this bridge, but
         * the tensorId matches). */
        fprintf(f, "%s\t%llu\t%llu\n", nm,
                (unsigned long long)a[i].pTensorAddress,
                (unsigned long long)a[i].tensorId);
    }
    fclose(f);
    if (seq < 64)
        fprintf(stderr, "[synfence] dumped launch #%d (%u tensors) -> %s\n", seq, n, path);
}

synStatus_i synLaunch(synStreamHandle_i s, const void *ti, uint32_t n,
                      uint64_t ws, synRecipeHandle_i r, uint32_t flags) {
    pthread_once(&g_once, init_once);
    atomic_fetch_add(&G.launch, 1);
    dump_launch_tensors(ti, n);
    maybe_serialize_recipe(r);
    return real_launch ? real_launch(s, ti, n, ws, r, flags) : 0;
}

synStatus_i synLaunchWithExternalEvents(synStreamHandle_i s, const void *ti,
                                        uint32_t n, uint64_t ws,
                                        synRecipeHandle_i r,
                                        synEventHandle_i *ev, uint32_t nev,
                                        uint32_t flags) {
    pthread_once(&g_once, init_once);
    atomic_fetch_add(&G.launch_ext, 1);
    dump_launch_tensors(ti, n);
    maybe_serialize_recipe(r);
    return real_launch_ext ? real_launch_ext(s, ti, n, ws, r, ev, nev, flags) : 0;
}

synStatus_i synLaunchWithExternalEventsExt(synStreamHandle_i s, const void *ti,
                                           uint32_t n, uint64_t ws,
                                           synRecipeHandle_i r,
                                           synEventHandle_i *ev, uint32_t nev,
                                           uint32_t flags) {
    pthread_once(&g_once, init_once);
    atomic_fetch_add(&G.launch_ext, 1);
    dump_launch_tensors(ti, n);
    maybe_serialize_recipe(r);
    return real_launch_ext2 ? real_launch_ext2(s, ti, n, ws, r, ev, nev, flags) : 0;
}

synStatus_i synEventRecord(synEventHandle_i e, synStreamHandle_i s) {
    pthread_once(&g_once, init_once);
    atomic_fetch_add(&G.event_record, 1);
    return real_event_record ? real_event_record(e, s) : 0;
}

synStatus_i synStreamWaitEvent(synStreamHandle_i s, synEventHandle_i e,
                               uint32_t flags) {
    pthread_once(&g_once, init_once);
    atomic_fetch_add(&G.stream_wait_ev, 1);
    return real_stream_wait_ev ? real_stream_wait_ev(s, e, flags) : 0;
}

/* print a final snapshot at unload so a run that forgets to snapshot still
 * reports its totals. */
__attribute__((destructor)) static void on_unload(void) {
    snapshot(g_label[0] ? g_label : "AT_EXIT");
}
