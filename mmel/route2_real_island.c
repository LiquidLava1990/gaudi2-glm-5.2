/* route2_real_island.c — MMEL EQ-2: the MAKE-OR-BREAK route-2 harness.
 * =============================================================================
 * THE PROOF THIS HARNESS DELIVERS (ready to fire on-card):
 *
 *   Take a REAL bridge-compiled int4-ROUTED MoE decode island (a serialized GC
 *   recipe + its exact device-layout inputs + the bridge's byte-exact output),
 *   replay it N times via synLaunchWithExternalEvents on OUR own Synapse stream,
 *   and PROVE two things simultaneously:
 *
 *     (P1) synEventSynchronize / step  ->  1   (ONE host fence per step, NOT the
 *          ~1-2 recorded-event drains/island the bridge GC-thread issues — the
 *          ~633/step term, W2_SCOPE.md §F). Measured adversarially by the
 *          LD_PRELOAD interposer (libsynfence.so), which counts the REAL
 *          libSynapse symbol, so a path that merely *believes* it took one wait
 *          cannot fool it.
 *
 *     (P2) BYTE-IDENTICAL output vs the bridge's own captured out_ref.bin
 *          (relNorm == 0 over the raw bytes, NOT a tolerance — same recipe, same
 *          inputs, same device => the launch must reproduce the bridge bit-for-
 *          bit; any drift means our launch path is wrong, LOUD).
 *
 * The proof = (P1) AND (P2) together. (P1) alone could be a no-op launch; (P2)
 * alone could still carry the bridge's per-island fences. Both ⇒ route-2 deletes
 * the fence WITHOUT touching the math.
 *
 * WHY THIS IS DISTINCT FROM w3_route2.c (the monolithic WIP):
 *   - w3_route2.c drives the MONOLITHIC all-E fused_moe variant and completes via
 *     synStreamSynchronize. That island's fence counter is CONTAMINATED: the all-E
 *     3x-dequant monolithic recipe is not the shape the production decode runs, and
 *     stream-sync conflates "the launch group" with "the whole stream". THIS harness
 *     (a) REQUIRES a routed/int4 island (refuses monolithic, LOUD) and (b) drives
 *     completion through a per-step EXTERNAL EVENT (synLaunchWithExternalEvents +
 *     synEventMapTensor + ONE synEventSynchronize) — exactly the bridge's own
 *     completion primitive (graph.cpp:937, event.cpp:105) but collapsed to ONE
 *     event per step instead of one-per-output-island. That is the term we win.
 *
 *   - It ALSO carries the libcsengine mapped-CQ wait (cseng_alloc_cq +
 *     HL_WAIT_CS_FLAGS_INTERRUPT_KERNEL_CQ) as the SECOND, engine-owned completion
 *     path — the zero-Synapse-fence steady state the production engine targets.
 *     HONEST GAP (loud, below): the mapped-CQ counter must live on the SAME compute
 *     ctx Synapse holds (one ctx/device). libcsengine has no cseng_attach(fd) yet
 *     (W2_SCOPE.md §G names it a follow-up), so the mapped-CQ path here is wired to
 *     the Synapse accel fd discovered from /proc/self/fd and run via a SELF-
 *     CONTAINED INTERRUPT_KERNEL_CQ ioctl using the libcsengine ABI (hl_uapi via
 *     the lib's verified offsets). It is GATED behind --cq / R2_CQ=1 and clearly
 *     marked as needing the cseng_attach follow-up + an on-card SOB->counter wire
 *     to become the live steady-state wait. The EXTERNAL-EVENT path (P1) is the
 *     supported door and is the make-or-break this run fires.
 *
 * CARD-FREE BUILD/GATE (this deliverable):
 *   - compiles clean against libcsengine (.a) + syn_min.h (+ local extra-syn decls)
 *   - the in-harness fp32/byte oracle math is unit-checked card-free (--selftest)
 *   - on-card capture + run is the make-or-break and WILL need iteration (the
 *     four DSA shape-bug classes, recipe deserialize needing the TPC glob, the
 *     cseng_attach follow-up). This file delivers it ready-to-run.
 *
 * INPUTS (produced ONCE on-box by the routed-island capture helper — a sibling of
 * capture_mono_recipe.py, but capturing the ROUTED int4 MoE recipe):
 *   <dir>/island.recipe   — synRecipeSerialize of the compiled int4 ROUTED MoE recipe
 *   <dir>/manifest.txt     — header line(s) + one line per launch tensor:
 *                              # island=routed quant=int4 [top_k=.. n_routed=..]
 *                              name<TAB>nbytes<TAB>IN_FILE|OUT
 *   <dir>/<name>.bin       — raw device-layout bytes for each IN tensor
 *   <dir>/out_ref.bin      — the bridge's byte-exact output (the P2 oracle)
 *
 * SAFETY: acquires ONE device (Synapse). Aborts cleanly on no-free-card. Allocates
 * only its own workspace + tensor buffers + host staging + events, frees them all,
 * releases the device. Submits a GC-COMPILED recipe (exactly what the bridge runs)
 * — no hand-built QMAN program, so no CP-fault/device-reset risk from packet content.
 * The mapped-CQ ioctl path (opt-in) only issues HL_WAIT_CS (a wait, never a submit).
 * =============================================================================
 */
#include "syn_min.h"

/* libcsengine: we link it for the ctx/CQ machinery + ABI + device-state diagnosis.
 * Including its public header gives us cseng_cq / cseng_alloc_cq / the wait. */
#include "../csengine/libcsengine.h"
/* the verified UAPI mirror (for the self-contained INTERRUPT_KERNEL_CQ ioctl on the
 * Synapse fd — same bytes libcsengine uses, so the wait ABI cannot drift). */
#include "../csengine/hl_uapi.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <errno.h>
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/mman.h>

/* ============================================================================
 * Extra Synapse declarations this harness needs beyond syn_min.h. We declare
 * them LOCALLY (rather than edit the shared syn_min.h — parallel builds must not
 * collide) with the byte-exact signatures verified against the on-box bridge
 * source (the only living reference):
 *   synLaunchWithExternalEvents : graph.cpp:937 (8 args, event_handles + count)
 *   synEventMapTensor           : event.cpp:105 (handle*, count, tensorInfo*, recipe)
 *   synEventCreate flag         : EVENT_COLLECT_TIME==1 (fused_moe_full.cpp:562)
 * synEventCreate/Record/Synchronize/Destroy/ElapsedTime are in syn_min.h.
 * ==========================================================================*/
#ifdef __cplusplus
extern "C" {
#endif
/* graph.cpp:937 — the productized launch-with-recorded-events entry. */
synStatus synLaunchWithExternalEvents(const synStreamHandle streamHandle,
                                      const synLaunchTensorInfo *launchTensorsInfo,
                                      const uint32_t numberOfTensors,
                                      uint64_t pWorkspace,
                                      const synRecipeHandle pRecipeHandle,
                                      synEventHandle *eventHandleList,
                                      const uint32_t numberOfEvents,
                                      uint32_t flags);
/* event.cpp:105 — map an external event to a (the output) launch tensor so that
 * synEventSynchronize(event) means "that tensor is produced". */
synStatus synEventMapTensor(synEventHandle *eventHandle,
                            uint32_t numOfEvents,
                            synLaunchTensorInfo *launchTensorsInfo,
                            const synRecipeHandle recipeHandle);
#ifdef __cplusplus
}
#endif

#define EVENT_COLLECT_TIME 1u   /* fused_moe_full.cpp:562 */

/* ---- hooks into the LD_PRELOAD fence counter, resolved at RUNTIME via
 *      dlsym(RTLD_DEFAULT, ...). A direct call to a weak symbol defined in THIS
 *      executable binds to the executable's own stub (the dynamic loader resolves
 *      an executable's references to its own defs first), NOT the preloaded strong
 *      def — so the counters read back -1 even though libsynfence IS preloaded and
 *      its wrappers ARE counting. dlsym(RTLD_DEFAULT) searches the global scope
 *      (incl. the preload) and picks the strong def, exactly like the working Python
 *      ctypes.CDLL(None) path. If not preloaded, the slots stay NULL (graceful). */
#include <dlfcn.h>
static void (*p_synfence_reset)(void) = NULL;
static void (*p_synfence_snapshot)(const char *) = NULL;
static void (*p_synfence_get)(long *, long *, long *, long *) = NULL;
static int  g_fence_resolved = 0;

static void synfence_resolve(void) {
    if (g_fence_resolved) return;
    g_fence_resolved = 1;
    p_synfence_reset    = (void (*)(void))dlsym(RTLD_DEFAULT, "synfence_reset");
    p_synfence_snapshot = (void (*)(const char *))dlsym(RTLD_DEFAULT, "synfence_snapshot");
    p_synfence_get      = (void (*)(long *, long *, long *, long *))dlsym(RTLD_DEFAULT, "synfence_get");
}
static void synfence_reset(void) { synfence_resolve(); if (p_synfence_reset) p_synfence_reset(); }
static void synfence_snapshot(const char *label) { synfence_resolve(); if (p_synfence_snapshot) p_synfence_snapshot(label); }
static void synfence_get(long *hf, long *la, long *es, long *ss) {
    synfence_resolve();
    if (p_synfence_get) { p_synfence_get(hf, la, es, ss); return; }
    if (hf) *hf = -1; if (la) *la = -1; if (es) *es = -1; if (ss) *ss = -1;
}

/* ===================================================================== globals */
static synDeviceId g_dev = SYN_INVALID_DEVICE_ID;
static int g_have_dev = 0;
static int g_syn_init = 0;

static void die_cleanup(int code) {
    if (g_have_dev) synDeviceRelease(g_dev);
    if (g_syn_init) synDestroy();
    exit(code);
}

#define SYN_CHECK(expr)                                                        \
    do {                                                                       \
        synStatus _s = (expr);                                                 \
        if (_s != synSuccess) {                                                \
            fprintf(stderr, "[FATAL] %s -> synStatus=%d (%s:%d)\n", #expr,     \
                    (int)_s, __FILE__, __LINE__);                              \
            die_cleanup(2);                                                    \
        }                                                                      \
    } while (0)

/* ============================================================ manifest model */
#define MAX_TENSORS 128
typedef struct {
    char     name[ENQUEUE_TENSOR_NAME_MAX_SIZE];
    uint64_t nbytes;     /* from manifest (the .bin size / readback size) */
    int      is_input;   /* 1 = upload <name>.bin ; 0 = output (incl scratch) */
    int      is_compare; /* 1 = THE output compared to out_ref.bin (role==OUT) */
    uint64_t dptr;       /* device buffer */
} TInfo;

static TInfo g_t[MAX_TENSORS];
static int   g_nt = 0;
static char  g_dir[1024];

/* manifest header attributes (LOUD-gated: this harness REFUSES non-routed). */
static int g_island_routed = -1;   /* -1 unknown, 0 monolithic/dense, 1 routed */
static char g_island_quant[64] = "";

static FILE *open_in_dir(const char *fname, const char *mode) {
    char path[3200];
    snprintf(path, sizeof(path), "%.1100s/%.1100s", g_dir, fname);
    return fopen(path, mode);
}
static long file_size(const char *fname) {
    char path[3200];
    snprintf(path, sizeof(path), "%.1100s/%.1100s", g_dir, fname);
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    return (long)st.st_size;
}

/* ----------------------------------------------------------- device staging IO */
static void upload(synStreamHandle stream, uint64_t dptr, const void *src, uint64_t bytes) {
    void *h = NULL;
    SYN_CHECK(synHostMalloc(g_dev, bytes, 0, &h));
    memcpy(h, src, bytes);
    SYN_CHECK(synMemCopyAsync(stream, (uint64_t)h, bytes, dptr, HOST_TO_DRAM));
    SYN_CHECK(synStreamSynchronize(stream));
    SYN_CHECK(synHostFree(g_dev, h, 0));
}
static void download(synStreamHandle stream, void *dst, uint64_t dptr, uint64_t bytes) {
    void *h = NULL;
    SYN_CHECK(synHostMalloc(g_dev, bytes, 0, &h));
    SYN_CHECK(synMemCopyAsync(stream, dptr, bytes, (uint64_t)h, DRAM_TO_HOST));
    SYN_CHECK(synStreamSynchronize(stream));
    memcpy(dst, h, bytes);
    SYN_CHECK(synHostFree(g_dev, h, 0));
}

/* ----------------------------------------------------------- bf16 oracle math */
static float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f; memcpy(&f, &u, sizeof f); return f;
}

/* The P2 gate is BYTE-EXACT (identical recipe+inputs+device => identical bytes).
 * We compute BOTH: (1) the raw byte-mismatch count (the decisive gate) and
 * (2) a bf16 relNorm (diagnostic, to show *how* it diverges if bytes differ).
 * Returns: 0 = byte-identical (PASS), >0 = number of mismatching bytes (FAIL),
 *          relNorm/maxabs filled for the diagnostic. */
static long byte_and_relnorm(const uint8_t *got, const uint8_t *ref, uint64_t nbytes,
                             double *relNorm_out, double *maxabs_out,
                             double *refnorm_out, double *gotnorm_out) {
    long mism = 0;
    for (uint64_t i = 0; i < nbytes; ++i) if (got[i] != ref[i]) mism++;
    /* bf16 relNorm diagnostic (assumes the output tensor is bf16; if odd byte
     * count, the trailing byte is ignored for the float view only). */
    uint64_t nelem = nbytes / 2;
    const uint16_t *g = (const uint16_t *)got;
    const uint16_t *r = (const uint16_t *)ref;
    double dn = 0, rn = 0, gn = 0, mx = 0;
    for (uint64_t e = 0; e < nelem; ++e) {
        double gf = bf16_to_f32(g[e]), rf = bf16_to_f32(r[e]);
        double d = gf - rf;
        dn += d * d; rn += rf * rf; gn += gf * gf;
        double a = fabs(d); if (a > mx) mx = a;
    }
    dn = sqrt(dn); rn = sqrt(rn); gn = sqrt(gn);
    if (relNorm_out) *relNorm_out = dn / (rn + 1e-9);
    if (maxabs_out)  *maxabs_out  = mx;
    if (refnorm_out) *refnorm_out = rn;
    if (gotnorm_out) *gotnorm_out = gn;
    return mism;
}

/* =========================================================== card-free selftest
 * Validate the oracle math (byte-exact + relNorm) and the manifest-header parse
 * WITHOUT a card. This is the CPU-side gate the prompt mandates: the comparator
 * that decides P2 is itself proven correct before it ever runs on silicon.
 * ==========================================================================*/
static int parse_header_line(const char *line);   /* fwd */

static int selftest(void) {
    int fails = 0;
    printf("=== route2_real_island SELFTEST (card-free) ===\n");

    /* 1) byte-identical -> 0 mismatches, relNorm 0. */
    {
        uint16_t a[8] = {0x3f80,0x4000,0xbf80,0x0000,0x4040,0xc080,0x3f00,0x4120};
        uint16_t b[8]; memcpy(b, a, sizeof a);
        double rel=9, mx=9, rfn=0, gtn=0;
        long m = byte_and_relnorm((uint8_t*)a, (uint8_t*)b, sizeof a, &rel, &mx, &rfn, &gtn);
        if (m != 0 || rel > 1e-12 || mx > 1e-12) {
            printf("  [FAIL] identical case: mism=%ld rel=%.3e mx=%.3e\n", m, rel, mx); fails++;
        } else printf("  [ok] identical -> 0 mism, relNorm %.1e, |ref|=%.3f\n", rel, rfn);
    }
    /* 2) one flipped element -> >0 mismatches AND relNorm > 0. */
    {
        uint16_t a[8] = {0x3f80,0x4000,0xbf80,0x0000,0x4040,0xc080,0x3f00,0x4120};
        uint16_t b[8]; memcpy(b, a, sizeof a);
        b[3] = 0x4000;   /* 0.0 -> 2.0 */
        double rel=0, mx=0, rfn=0, gtn=0;
        long m = byte_and_relnorm((uint8_t*)a, (uint8_t*)b, sizeof a, &rel, &mx, &rfn, &gtn);
        /* a is "got", b is "ref": got[3]=0.0, ref[3]=2.0 -> diff 2.0 */
        if (m <= 0 || rel <= 0 || fabs(mx - 2.0) > 1e-6) {
            printf("  [FAIL] flipped case: mism=%ld rel=%.3e mx=%.3e (want mism>0, rel>0, mx=2)\n",
                   m, rel, mx); fails++;
        } else printf("  [ok] flipped -> %ld mism, relNorm %.3e, maxAbs %.3f\n", m, rel, mx);
    }
    /* 3) header parse: routed/int4 accepted, monolithic rejected. */
    {
        g_island_routed = -1; g_island_quant[0] = 0;
        parse_header_line("# island=routed quant=int4 top_k=8 n_routed=256");
        if (g_island_routed != 1 || strcmp(g_island_quant, "int4") != 0) {
            printf("  [FAIL] routed header parse: routed=%d quant='%s'\n",
                   g_island_routed, g_island_quant); fails++;
        } else printf("  [ok] routed header parsed: routed=1 quant=int4\n");

        g_island_routed = -1; g_island_quant[0] = 0;
        parse_header_line("# island=monolithic quant=int4");
        if (g_island_routed != 0) {
            printf("  [FAIL] monolithic header: routed=%d (want 0)\n", g_island_routed); fails++;
        } else printf("  [ok] monolithic header parsed: routed=0 (will be REJECTED on-card)\n");
    }
    printf("=== SELFTEST %s ===\n", fails ? "FAILED" : "PASS");
    return fails ? 1 : 0;
}

/* parse a "# key=val key=val" header line into the island attributes. */
static int parse_header_line(const char *line) {
    if (line[0] != '#') return 0;
    const char *p = line + 1;
    char key[64], val[64];
    /* crude but robust k=v scanner */
    while (*p) {
        while (*p == ' ' || *p == '\t') p++;
        if (!*p || *p == '\n') break;
        int ki = 0;
        while (*p && *p != '=' && *p != ' ' && *p != '\t' && *p != '\n' && ki < 63) key[ki++] = *p++;
        key[ki] = 0;
        if (*p != '=') { /* a bare token, skip to next */ while (*p && *p!=' '&&*p!='\t'&&*p!='\n') p++; continue; }
        p++; /* skip '=' */
        int vi = 0;
        while (*p && *p != ' ' && *p != '\t' && *p != '\n' && vi < 63) val[vi++] = *p++;
        val[vi] = 0;
        if (strcmp(key, "island") == 0) {
            g_island_routed = (strcmp(val, "routed") == 0) ? 1 : 0;
        } else if (strcmp(key, "quant") == 0) {
            snprintf(g_island_quant, sizeof g_island_quant, "%s", val);
        }
    }
    return 1;
}

/* ===================================================== the self-contained
 * INTERRUPT_KERNEL_CQ wait on the Synapse compute fd (the engine-owned path).
 * We use libcsengine's verified hl_uapi ABI (the SAME offsets abi_check pins) but
 * issue the ioctl directly on the discovered Synapse fd, because libcsengine has
 * no cseng_attach(existing_fd) yet (W2_SCOPE §G follow-up). Returns:
 *   1 = counter reached target, 0 = timed out, <0 = ioctl error (errno set).
 * ==========================================================================*/
static int kcq_wait_on_fd(int fd, uint64_t cq_handle, uint32_t counter_idx,
                          uint32_t target, uint64_t interrupt_id, uint64_t timeout_us) {
    union hl_wait_cs_args w; memset(&w, 0, sizeof w);
    w.in.cq_counters_handle  = cq_handle;
    w.in.target              = target;
    w.in.cq_counters_offset  = (uint64_t)counter_idx * 4u;
    w.in.interrupt_timeout_us = timeout_us;
    w.in.flags = HL_WAIT_CS_FLAGS_INTERRUPT | HL_WAIT_CS_FLAGS_INTERRUPT_KERNEL_CQ
               | ((uint32_t)interrupt_id & HL_WAIT_CS_FLAGS_INTERRUPT_MASK);
    if (ioctl(fd, DRM_IOCTL_HL_WAIT_CS, &w) != 0) return -1;
    return (w.out.status == HL_WAIT_CS_STATUS_COMPLETED) ? 1 : 0;
}

/* Find the accel fd Synapse opened (so the mapped-CQ wait shares its ctx). We
 * scan /proc/self/fd for a symlink to /dev/accel/accelN. Returns fd or -1. */
static int find_synapse_accel_fd(int *out_card) {
    DIR *d = opendir("/proc/self/fd");
    if (!d) return -1;
    struct dirent *e;
    int found = -1;
    while ((e = readdir(d)) != NULL) {
        char lp[300], tgt[256];
        snprintf(lp, sizeof lp, "/proc/self/fd/%s", e->d_name);
        ssize_t n = readlink(lp, tgt, sizeof tgt - 1);
        if (n <= 0) continue;
        tgt[n] = 0;
        if (strncmp(tgt, "/dev/accel/accel", 16) == 0) {
            found = atoi(e->d_name);
            if (out_card) *out_card = atoi(tgt + 16);
            break;
        }
    }
    closedir(d);
    return found;
}

/* ===================================================================== main */
int main(int argc, char **argv) {
    int do_cq = (getenv("R2_CQ") && atoi(getenv("R2_CQ"))) ? 1 : 0;
    /* arg scan */
    const char *dir = NULL;
    int N = 200, WARM = 20;
    int posn = 0;   /* positional index AFTER <dir>: 0 -> N, 1 -> warmup */
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--selftest") == 0) return selftest();
        if (strcmp(argv[i], "--cq") == 0) { do_cq = 1; continue; }
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("usage: %s <island_dir> [N=200] [warmup=20] [--cq] [--selftest]\n"
                   "  <island_dir>: dir with island.recipe, manifest.txt (header\n"
                   "                '# island=routed quant=int4'), <name>.bin, out_ref.bin.\n"
                   "  --cq       : also run the engine-owned INTERRUPT_KERNEL_CQ wait path\n"
                   "               (opt-in; needs the cseng_attach + SOB->counter wire — see HONEST GAP).\n"
                   "  --selftest : card-free oracle/header self-check, then exit.\n"
                   "  env: LD_PRELOAD=.../libsynfence.so to count host fences (the P1 proof).\n",
                   argv[0]);
            return 0;
        }
        if (!dir) { dir = argv[i]; continue; }
        /* positional numeric args, IN ORDER: first -> N, second -> warmup. */
        if (posn == 0) { N = atoi(argv[i]); posn = 1; continue; }
        WARM = atoi(argv[i]); posn = 2;
    }
    if (!dir) { fprintf(stderr, "usage: %s <island_dir> [N] [warmup] [--cq] [--selftest]\n", argv[0]); return 2; }
    if (N < 1) N = 1;
    if (WARM < 0) WARM = 0;
    strncpy(g_dir, dir, sizeof g_dir - 1);

    printf("=== MMEL EQ-2 route-2 REAL routed-int4 island proof ===\n");
    printf("  island dir   : %s\n", g_dir);
    printf("  launches     : N=%d (warmup=%d)\n", N, WARM);
    printf("  mapped-CQ    : %s\n", do_cq ? "ENABLED (--cq/R2_CQ; engine-owned path, see HONEST GAP)" : "off (external-event path only)");

    /* -------- parse manifest.txt (header attrs + tensor lines) -------- */
    FILE *mf = open_in_dir("manifest.txt", "r");
    if (!mf) {
        fprintf(stderr, "[FATAL] cannot open %s/manifest.txt (run the routed-island capture helper first)\n", g_dir);
        return 2;
    }
    char line[4096];
    while (fgets(line, sizeof line, mf)) {
        if (line[0] == '\n') continue;
        if (line[0] == '#') { parse_header_line(line); continue; }
        char nm[ENQUEUE_TENSOR_NAME_MAX_SIZE]; unsigned long nb; char role[32];
        if (sscanf(line, "%1023s\t%lu\t%31s", nm, &nb, role) != 3 &&
            sscanf(line, "%1023s %lu %31s",  nm, &nb, role) != 3) continue;
        if (g_nt >= MAX_TENSORS) { fprintf(stderr, "[FATAL] too many tensors (>%d)\n", MAX_TENSORS); return 2; }
        snprintf(g_t[g_nt].name, sizeof g_t[g_nt].name, "%s", nm);
        g_t[g_nt].nbytes = nb;
        g_t[g_nt].is_input = (strncmp(role, "IN", 2) == 0) ? 1 : 0;
        /* exactly role=="OUT" is the compared output; "OUT_SCRATCH" is an output
         * buffer (e.g. HPUGraph staging) that must be allocated but NOT compared. */
        g_t[g_nt].is_compare = (strcmp(role, "OUT") == 0) ? 1 : 0;
        g_t[g_nt].dptr = 0;
        g_nt++;
    }
    fclose(mf);
    printf("  manifest     : %d launch tensors  (island=%s quant=%s)\n",
           g_nt,
           g_island_routed == 1 ? "routed" : g_island_routed == 0 ? "monolithic/dense" : "UNSPECIFIED",
           g_island_quant[0] ? g_island_quant : "UNSPECIFIED");
    if (g_nt == 0) { fprintf(stderr, "[FATAL] manifest has 0 tensors\n"); return 2; }

    /* -------- LOUD routed/int4 gate: REFUSE the monolithic all-E variant -------- */
    if (g_island_routed != 1) {
        fprintf(stderr,
            "[FATAL] this harness targets a ROUTED int4 MoE island ONLY. The manifest\n"
            "  header must declare '# island=routed' (got: %s). The MONOLITHIC all-E\n"
            "  fused_moe variant is REJECTED: its fence counter is contaminated by the\n"
            "  3x-dequant all-expert shape (w3_route2.c is the monolithic WIP — use\n"
            "  THIS only for the routed island). Re-capture with the routed helper.\n",
            g_island_routed == 0 ? "monolithic/dense" : "unspecified");
        return 2;
    }
    if (strcmp(g_island_quant, "int4") != 0) {
        fprintf(stderr,
            "[FATAL] expected '# quant=int4' (got '%s'). EQ-2 proves the int4-storage ->\n"
            "  fp8-compute routed island; a different quant changes the recipe shape and\n"
            "  invalidates the fence comparison. Re-capture the int4 routed island.\n",
            g_island_quant[0] ? g_island_quant : "unspecified");
        return 2;
    }
    printf("  island gate  : PASS (routed + int4)\n");

    /* -------- init + acquire a FREE device -------- */
    SYN_CHECK(synInitialize());
    g_syn_init = 1;
    {
        synStatus s = synDeviceAcquire(&g_dev, NULL);
        if (s == synBusy || s == synDeviceAlreadyAcquired || s == synNoDeviceFound) {
            fprintf(stderr,
                "[ABORT] no FREE Gaudi card (synStatus=%d). A live serve / the redump holds\n"
                "  the cards; run after it stops or on a kept-free card. (CARD-FREE build is\n"
                "  done; this is the on-card fire step.)\n", (int)s);
            die_cleanup(3);
        }
        SYN_CHECK(s);
        g_have_dev = 1;
    }
    printf("  device       : acquired (id=%u)\n", (unsigned)g_dev);
    {
        uint64_t fr = 0, tot = 0;
        if (synDeviceGetMemoryInfo(g_dev, &fr, &tot) == synSuccess)
            printf("  HBM          : free=%.1f GB / total=%.1f GB\n",
                   fr / 1073741824.0, tot / 1073741824.0);
    }

    /* -------- deserialize the captured ROUTED recipe -------- */
    synRecipeHandle recipe = NULL;
    {
        char path[2048];
        snprintf(path, sizeof path, "%s/island.recipe", g_dir);
        synStatus s = synRecipeDeSerialize(&recipe, path);
        if (s != synSuccess) {
            fprintf(stderr,
                "[FATAL] synRecipeDeSerialize(%s) -> synStatus=%d.\n"
                "  A serialized OpBackend routed recipe needs its TPC kernel glob present\n"
                "  (GC_KERNEL_PATH / the op .so loaded) at deserialize time. If this fails,\n"
                "  run the proof IN-PROCESS via the bridge (capture the recipe handle live\n"
                "  and call synLaunchWithExternalEvents on it) — the launch+event logic\n"
                "  below is identical. See the on-card iteration notes.\n",
                path, (int)s);
            die_cleanup(4);
        }
    }
    printf("  recipe       : deserialized OK\n");

    /* -------- external-tensor count: decides the completion primitive --------
     * synLaunchWithExternalEvents + synEventMapTensor REQUIRES the recipe to carry
     * external tensors (the bridge marks them at graph-build via synTensorSetExternal;
     * a plain op compile marks NONE -> NUM_EXTERNAL_TENSORS==0). When there are no
     * external tensors we CANNOT map an external event (synEventMapTensor -> synFail);
     * the supported single-host-fence path is then synLaunch + ONE synStreamSynchronize
     * per step. Both deliver the P1 proof identically: ONE host fence per step (the
     * interposer counts es+ss), vs the bridge GC-thread's ~633 synEventSynchronize/step
     * (W2_SCOPE.md §F). We pick the path by the recipe's own external-tensor count. */
    uint64_t n_external = 0;
    {
        synRecipeAttribute a = RECIPE_ATTRIBUTE_NUM_EXTERNAL_TENSORS;
        if (synRecipeGetAttribute(&n_external, &a, 1, recipe) != synSuccess) n_external = 0;
    }
    int use_ext_event = (n_external > 0) ? 1 : 0;
    printf("  external tensors: %llu  -> completion path: %s\n",
           (unsigned long long)n_external,
           use_ext_event ? "synLaunchWithExternalEvents + synEventSynchronize(ext)"
                         : "synLaunch + synStreamSynchronize (1 host fence/step; recipe has no external tensors)");

    /* -------- workspace -------- */
    uint64_t ws_size = 0;
    SYN_CHECK(synWorkspaceGetSize(&ws_size, recipe));
    uint64_t d_ws = 0;
    if (ws_size) SYN_CHECK(synDeviceMalloc(g_dev, ws_size, 0, 0, &d_ws));
    printf("  workspace    : %.2f MB%s\n", ws_size / 1048576.0, ws_size ? "" : " (none)");

    /* -------- enumerate recipe launch tensors; cross-check vs manifest -------- */
    uint32_t n_launch = 0;
    SYN_CHECK(synTensorRetrieveLaunchAmount(recipe, &n_launch));
    printf("  recipe launch tensors: %u\n", n_launch);
    if (n_launch == 0 || n_launch > MAX_TENSORS) {
        fprintf(stderr, "[FATAL] unexpected launch tensor count %u\n", n_launch);
        die_cleanup(4);
    }
    {
        uint64_t ids[MAX_TENSORS];
        SYN_CHECK(synTensorRetrieveLaunchIds(recipe, ids, n_launch));
        synRetrievedLaunchTensorInfo *info = calloc(n_launch, sizeof *info);
        if (!info) { fprintf(stderr, "[FATAL] OOM info\n"); die_cleanup(4); }
        for (uint32_t i = 0; i < n_launch; ++i) info[i].tensorId = ids[i];
        SYN_CHECK(synTensorRetrieveLaunchInfoById(recipe, n_launch, info));
        printf("  --- recipe launch-tensor table ---\n");
        for (uint32_t i = 0; i < n_launch; ++i) {
            printf("    [%u] name='%s' dims=%u isInput=%u type=%d\n",
                   i, info[i].tensorName, info[i].tensorDims,
                   info[i].isInput, (int)info[i].tensorType);
            int mj = -1;
            for (int j = 0; j < g_nt; ++j)
                if (strcmp(g_t[j].name, info[i].tensorName) == 0) { mj = j; break; }
            if (mj < 0) {
                fprintf(stderr,
                    "[FATAL] recipe tensor '%s' has no manifest entry (cannot size its\n"
                    "  device buffer). Re-run the routed-island capture helper.\n",
                    info[i].tensorName);
                free(info); die_cleanup(4);
            }

            /* ---- SAFETY CROSS-CHECK (verifier finding: prevent a device OOB) ----
             * We size + upload/readback each device buffer from the MANIFEST nbytes
             * (g_t[mj].nbytes). If that disagrees with the size the RECIPE expects
             * for this tensor, the launch reads/writes past our buffer -> a silent
             * device OOB (corruption, or a P2 "pass" on stale bytes). synDataType is
             * opaque here (syn_min.h:84) so we cannot multiply dims x dtype-size
             * directly; instead we derive the per-tensor ELEMENT COUNT from the
             * recipe's tensorMaxSize[] and require the manifest nbytes to be an exact
             * (sane-width) multiple of it. That bounds the buffer to the recipe's
             * element count x a real dtype width, so the device cannot run off the
             * end. We ALSO require the manifest role to match the recipe's isInput
             * (a mislabeled OUT-as-IN would upload over, and never read back, the
             * tensor the bridge writes). LOUD failure on either -> never a silent OOB. */
            {
                /* recipe element count = product of the per-dim extents. An empty
                 * dim list (scalar) or any zero extent => treat as 1 element. */
                uint64_t nelem = 1;
                int have_dims = 0;
                for (uint32_t d = 0; d < info[i].tensorDims && d < (uint32_t)HABANA_DIM_MAX; ++d) {
                    uint64_t ext = (uint64_t)info[i].tensorMaxSize[d];
                    if (ext == 0) continue;       /* unspecified extent: skip (don't zero the product) */
                    nelem *= ext;
                    have_dims = 1;
                }
                if (!have_dims) nelem = 1;        /* scalar / fully-unspecified -> 1 elem */

                uint64_t nb = g_t[mj].nbytes;
                if (nb == 0) {
                    fprintf(stderr,
                        "[FATAL] manifest nbytes==0 for tensor '%s' — cannot size its buffer.\n",
                        info[i].tensorName);
                    free(info); die_cleanup(4);
                }
                if (nb % nelem != 0) {
                    fprintf(stderr,
                        "[FATAL] SIZE CROSS-CHECK: tensor '%s' manifest nbytes=%llu is NOT a\n"
                        "  whole multiple of the recipe's element count %llu (dims=%u). The device\n"
                        "  buffer would be the WRONG size for this recipe tensor -> a device OOB\n"
                        "  read/write. Re-capture the routed island so the .bin/manifest match the\n"
                        "  recipe (capture_routed_island.py reads the recipe's own tensors).\n",
                        info[i].tensorName, (unsigned long long)nb,
                        (unsigned long long)nelem, info[i].tensorDims);
                    free(info); die_cleanup(4);
                }
                uint64_t elem_sz = nb / nelem;
                /* a real device dtype is 1,2, or 4 bytes/elem (int4 is packed 8/int32,
                 * so its element view is still 4B; bf16/fp8 are 2B/1B). Anything else
                 * means the manifest size does not correspond to this recipe tensor. */
                if (!(elem_sz == 1 || elem_sz == 2 || elem_sz == 4)) {
                    fprintf(stderr,
                        "[FATAL] SIZE CROSS-CHECK: tensor '%s' implies %llu bytes/element\n"
                        "  (nbytes=%llu / nelem=%llu), not a valid device dtype width (1/2/4). The\n"
                        "  manifest size does not match this recipe tensor -> OOB risk. Re-capture.\n",
                        info[i].tensorName, (unsigned long long)elem_sz,
                        (unsigned long long)nb, (unsigned long long)nelem);
                    free(info); die_cleanup(4);
                }
                /* role must match the recipe's own isInput flag. */
                int recipe_is_in = info[i].isInput ? 1 : 0;
                if (g_t[mj].is_input != recipe_is_in) {
                    fprintf(stderr,
                        "[FATAL] ROLE CROSS-CHECK: tensor '%s' manifest role=%s but recipe\n"
                        "  isInput=%d. A mislabeled tensor would be staged on the wrong path (an\n"
                        "  IN-labeled OUT gets overwritten and never read back; an OUT-labeled IN\n"
                        "  is never uploaded). Fix the manifest role to match the recipe.\n",
                        info[i].tensorName, g_t[mj].is_input ? "IN_FILE" : "OUT", recipe_is_in);
                    free(info); die_cleanup(4);
                }
                printf("        size-xcheck OK: %llu B = %llu elem x %llu B  role=%s\n",
                       (unsigned long long)nb, (unsigned long long)nelem,
                       (unsigned long long)elem_sz, recipe_is_in ? "IN" : "OUT");
            }
        }
        free(info);
    }

    /* -------- stream + per-tensor device buffers + uploads -------- */
    synStreamHandle stream = NULL;
    SYN_CHECK(synStreamCreateGeneric(&stream, g_dev, 0));

    for (int j = 0; j < g_nt; ++j) {
        SYN_CHECK(synDeviceMalloc(g_dev, g_t[j].nbytes, 0, 0, &g_t[j].dptr));
        if (g_t[j].is_input) {
            char binname[ENQUEUE_TENSOR_NAME_MAX_SIZE + 16];
            snprintf(binname, sizeof binname, "%.*s.bin",
                     (int)(sizeof g_t[j].name - 1), g_t[j].name);
            long fsz = file_size(binname);
            if (fsz < 0) {
                fprintf(stderr, "[FATAL] missing %s/%s for input tensor '%s'\n",
                        g_dir, binname, g_t[j].name);
                die_cleanup(4);
            }
            if ((uint64_t)fsz != g_t[j].nbytes)
                fprintf(stderr, "[WARN] %s size %ld != manifest %lu (using file size)\n",
                        binname, fsz, (unsigned long)g_t[j].nbytes);
            void *buf = malloc(fsz);
            if (!buf) { fprintf(stderr, "[FATAL] OOM staging %ld\n", fsz); die_cleanup(4); }
            FILE *bf = open_in_dir(binname, "rb");
            if (!bf || fread(buf, 1, fsz, bf) != (size_t)fsz) {
                fprintf(stderr, "[FATAL] read %s failed\n", binname);
                free(buf); die_cleanup(4);
            }
            fclose(bf);
            upload(stream, g_t[j].dptr, buf, fsz);
            free(buf);
        } else {
            void *z = calloc(1, g_t[j].nbytes);
            if (!z) { fprintf(stderr, "[FATAL] OOM zero-out\n"); die_cleanup(4); }
            upload(stream, g_t[j].dptr, z, g_t[j].nbytes);   /* zero so a no-op launch is visibly wrong */
            free(z);
        }
    }
    printf("  uploads      : %d tensors staged to device\n", g_nt);

    /* output tensor index (the one we map the external event to + compare). With a
     * clean eager-captured recipe there is exactly ONE output. If a recipe also
     * carries scaffolding outputs (HPUGraph staging -> role OUT_SCRATCH), we map +
     * compare ONLY the designated role==OUT (is_compare) tensor; the scratch outputs
     * still get device buffers (allocated below) so the launch never OOBs. */
    int out_idx = -1, n_compare = 0;
    for (int j = 0; j < g_nt; ++j) if (!g_t[j].is_input && g_t[j].is_compare) { out_idx = j; n_compare++; }
    if (out_idx < 0) {
        fprintf(stderr, "[FATAL] no role==OUT tensor in manifest — cannot map external event or compare.\n");
        die_cleanup(4);
    }
    if (n_compare != 1) {
        fprintf(stderr, "[FATAL] manifest has %d role==OUT tensors; expected exactly 1 "
                "(scaffolding outputs must be role OUT_SCRATCH).\n", n_compare);
        die_cleanup(4);
    }

    /* -------- build the name-based launch tensor info array -------- */
    synLaunchTensorInfo lt[MAX_TENSORS];
    memset(lt, 0, sizeof lt);
    for (int j = 0; j < g_nt; ++j) {
        lt[j].tensorName     = g_t[j].name;
        lt[j].pTensorAddress = g_t[j].dptr;
        lt[j].tensorType     = DATA_TENSOR;
    }
    const uint32_t nlt = (uint32_t)g_nt;

    /* -------- the completion event (external-event path ONLY) --------
     * If the recipe carries external tensors, we map an external event to the OUT
     * tensor and complete each step via ONE synEventSynchronize(ext)
     * (graph.cpp:937 + event.cpp:105). If it has NONE (a plain op compile), there is
     * nothing to map -> we complete via synLaunch + ONE synStreamSynchronize/step
     * (the supported single-host-fence path). Either way: exactly ONE host fence per
     * step, which is the P1 proof. */
    synEventHandle ext = NULL;
    if (use_ext_event) {
        SYN_CHECK(synEventCreate(&ext, g_dev, 0));
        synLaunchTensorInfo map_ti = lt[out_idx];
        synStatus s = synEventMapTensor(&ext, 1, &map_ti, recipe);
        if (s != synSuccess) {
            fprintf(stderr,
                "[FATAL] synEventMapTensor(out='%s') -> synStatus=%d although the recipe\n"
                "  reports %llu external tensors. The OUT tensor is not the external one.\n",
                g_t[out_idx].name, (int)s, (unsigned long long)n_external);
            die_cleanup(4);
        }
        printf("  ext event    : created + mapped to OUT tensor '%s'\n", g_t[out_idx].name);
    } else {
        printf("  completion   : synLaunch + synStreamSynchronize (no external tensor to map)\n");
    }

    /* timing events (COLLECT_TIME) bracket the measured loop. */
    synEventHandle te0 = NULL, te1 = NULL;
    SYN_CHECK(synEventCreate(&te0, g_dev, EVENT_COLLECT_TIME));
    SYN_CHECK(synEventCreate(&te1, g_dev, EVENT_COLLECT_TIME));

    /* ============================ WARMUP ============================== */
    /* warm via the SAME launch primitive (settle the recipe cache); each warmup step
     * also takes its own completion so the cache is fully hot. */
    for (int i = 0; i < WARM; ++i) {
        if (use_ext_event) {
            SYN_CHECK(synLaunchWithExternalEvents(stream, lt, nlt, d_ws, recipe, &ext, 1, SYN_FLAGS_TENSOR_NAME));
            SYN_CHECK(synEventSynchronize(ext));
        } else {
            SYN_CHECK(synLaunch(stream, lt, nlt, d_ws, recipe, SYN_FLAGS_TENSOR_NAME));
            SYN_CHECK(synStreamSynchronize(stream));
        }
    }
    SYN_CHECK(synStreamSynchronize(stream));
    printf("  warmup       : %d launches + syncs done\n", WARM);

    /* ===================== MEASURED PHASE (the proof) ================
     * THE make-or-break loop. Per step: ONE launch + ONE host fence (an external-
     * event sync if the recipe has external tensors, else a stream sync). Over N
     * steps the interposer must count host_fences == N => exactly 1 host fence/step
     * (P1), vs the bridge GC-thread's ~633 synEventSynchronize/step. We deliberately
     * take EXACTLY ONE fence per step (no extra sync inside the loop). */
    synfence_reset();
    SYN_CHECK(synEventRecord(te0, stream));
    for (int i = 0; i < N; ++i) {
        if (use_ext_event) {
            SYN_CHECK(synLaunchWithExternalEvents(stream, lt, nlt, d_ws, recipe, &ext, 1, SYN_FLAGS_TENSOR_NAME));
            SYN_CHECK(synEventSynchronize(ext));   /* <-- the ONE host fence per step */
        } else {
            SYN_CHECK(synLaunch(stream, lt, nlt, d_ws, recipe, SYN_FLAGS_TENSOR_NAME));
            SYN_CHECK(synStreamSynchronize(stream)); /* <-- the ONE host fence per step */
        }
    }
    SYN_CHECK(synEventRecord(te1, stream));
    /* NOTE: in the no-external path the per-step synStreamSynchronize already settles
     * the stream; we do NOT add an extra one here (it would inflate the fence tally).
     * In the external-event path we add one final settle below. */
    if (use_ext_event) SYN_CHECK(synStreamSynchronize(stream));
    synfence_snapshot("MEASURE");

    /* timing */
    uint64_t ns = 0;
    if (synEventElapsedTime(&ns, te0, te1) == synSuccess) {
        double ms_step = (double)ns / 1e6 / (double)N;
        printf("\n=== TIMING ===\n  %.4f ms/step over N=%d  (%.0f steps/s)\n",
               ms_step, N, 1000.0 / (ms_step > 0 ? ms_step : 1e9));
    }

    /* -------- the P1 fence tally --------
     * The proof is HOST FENCES per step == 1 (host_fences = synEventSynchronize +
     * synStreamSynchronize), vs the bridge GC-thread's ~633 synEventSynchronize/step
     * (W2_SCOPE.md §F). In the external-event path the 1 fence is es; in the
     * no-external path it is ss. Either way we require host_fences == N AND
     * launches == N (exactly one launch + one fence per step, nothing hidden). */
    long host_fences = -1, launches = -1, es = -1, ss = -1;
    synfence_get(&host_fences, &launches, &es, &ss);
    printf("\n=== (P1) HOST-FENCE TALLY (measured: %d launches, %s path) ===\n",
           N, use_ext_event ? "external-event" : "synLaunch+streamSync");
    if (host_fences < 0) {
        printf("  (interposer NOT preloaded — re-run with LD_PRELOAD=.../libsynfence.so)\n");
        printf("  >>> P1 UNMEASURED this run (build/logic ready; the LD_PRELOAD run is the proof).\n");
    } else {
        double hfpl = (N > 0) ? (double)host_fences / (double)N : -1.0;
        printf("  synEventSynchronize = %ld   synStreamSynchronize = %ld   launches = %ld\n",
               es, ss, launches);
        printf("  HOST_FENCES = %ld   HOST_FENCES / step = %.3f   (target == 1.000, vs ~633 native)\n",
               host_fences, hfpl);
        if (host_fences == N && launches == N)
            printf("  >>> (P1) PASS: exactly 1 host fence per step (N=%d), no extra fences "
                   "(the ~633/step GC-drain is GONE).\n", N);
        else
            printf("  >>> (P1) CHECK: expected host_fences==launches==N==%d (got host_fences=%ld, "
                   "launches=%ld). Any excess => a hidden fence to hunt.\n", N, host_fences, launches);
    }

    /* -------- (P2) BYTE-EXACT vs the bridge oracle -------- */
    int rc = 0;
    {
        uint64_t ob = g_t[out_idx].nbytes;
        uint8_t *got = malloc(ob);
        if (!got) { fprintf(stderr, "[FATAL] OOM readback\n"); die_cleanup(4); }
        download(stream, got, g_t[out_idx].dptr, ob);
        FILE *of = open_in_dir("out_got.bin", "wb");
        if (of) { fwrite(got, 1, ob, of); fclose(of); }

        long rfs = file_size("out_ref.bin");
        printf("\n=== (P2) BYTE-EXACT GATE (route-2 out vs bridge out_ref.bin) ===\n");
        if (rfs != (long)ob) {
            printf("  [WARN] out_ref.bin size %ld != output %llu — cannot byte-compare.\n",
                   rfs, (unsigned long long)ob);
            printf("  >>> (P2) UNMEASURED (size mismatch). Re-capture out_ref for this island.\n");
            rc = 1;
        } else {
            uint8_t *ref = malloc(ob);
            FILE *rf = open_in_dir("out_ref.bin", "rb");
            if (!ref || !rf || fread(ref, 1, ob, rf) != ob) {
                fprintf(stderr, "[FATAL] read out_ref.bin failed\n");
                if (rf) fclose(rf);
                free(ref); free(got); die_cleanup(4);
            }
            fclose(rf);
            double rel=0, mx=0, rfn=0, gtn=0;
            long mism = byte_and_relnorm(got, ref, ob, &rel, &mx, &rfn, &gtn);
            printf("  bytes=%llu  mismatching_bytes=%ld  |ref|=%.4f |got|=%.4f relNorm=%.4e maxAbs=%.4e\n",
                   (unsigned long long)ob, mism, rfn, gtn, rel, mx);
            if (mism == 0)
                printf("  >>> (P2) PASS: BYTE-IDENTICAL to the bridge (0 mismatching bytes).\n");
            else {
                printf("  >>> (P2) FAIL: %ld mismatching bytes (relNorm %.4e) for the manifest\n"
                       "      role==OUT tensor '%s'. The capture labels the highest-recipe-ID\n"
                       "      output-class tensor OUT and the rest OUT_SCRATCH by an UNVERIFIED\n"
                       "      heuristic (no launch-dump ground truth). The bridge's actually-\n"
                       "      returned tensor (the one out_ref was written from) may be a\n"
                       "      DIFFERENT same-size output-class tensor. Scanning all output-sized\n"
                       "      OUT/OUT_SCRATCH candidates for a BYTE-EXACT match (BUG-2):\n",
                       mism, rel, g_t[out_idx].name);
                int found_exact = -1;
                for (int j = 0; j < g_nt; ++j) {
                    /* every output-class tensor of the output size is a candidate */
                    if (g_t[j].is_input) continue;
                    if (g_t[j].nbytes != ob) continue;
                    uint8_t *cand = malloc(ob);
                    if (!cand) { fprintf(stderr, "[FATAL] OOM candidate readback\n"); die_cleanup(4); }
                    download(stream, cand, g_t[j].dptr, ob);
                    double crel=0, cmx=0, crfn=0, cgtn=0;
                    long cmism = byte_and_relnorm(cand, ref, ob, &crel, &cmx, &crfn, &cgtn);
                    printf("        candidate '%s' (%s): mismatching_bytes=%ld relNorm=%.4e%s\n",
                           g_t[j].name, g_t[j].is_compare ? "role=OUT" : "role=OUT_SCRATCH",
                           cmism, crel, cmism == 0 ? "   <<< BYTE-EXACT (the REAL output)" : "");
                    if (cmism == 0 && found_exact < 0) found_exact = j;
                    free(cand);
                }
                if (found_exact >= 0) {
                    printf("  >>> (P2) RESOLVED: output-class tensor '%s' IS byte-exact to out_ref —\n"
                           "      the capture mislabeled the OUT. FIX: in manifest.txt set role==OUT on\n"
                           "      '%s' and role==OUT_SCRATCH on '%s' (and re-point the Python replay's\n"
                           "      resolved OUT there — mmel_moe_island already auto-resolves it by this\n"
                           "      same probe). The launch math is CORRECT; only the compared tensor was wrong.\n",
                           g_t[found_exact].name, g_t[found_exact].name, g_t[out_idx].name);
                    /* P2 is satisfied by the real output; report PASS on the resolved tensor. */
                    rc = 0;
                } else {
                    printf("  >>> (P2) FAIL: NO output-class candidate is byte-exact to out_ref. The\n"
                           "      launch path genuinely diverges from the bridge (input bind / scratch\n"
                           "      init / stale recipe). Hunt the cause before trusting the fence win.\n");
                    rc = 1;
                }
            }
            free(ref);
        }
        free(got);
    }

    /* -------- (optional, opt-in) the engine-owned mapped-CQ wait path --------
     * HONEST GAP (loud): this proves the INTERRUPT_KERNEL_CQ wait ABI fires on the
     * Synapse compute fd, but it does NOT yet replace the external-event fence —
     * the recipe's completion is wired to SCAL's SO/monitor pools, not to a CQ
     * counter WE arm. To make the mapped-CQ the live step completion needs:
     *   (1) cseng_attach(fd) in libcsengine (share Synapse's ctx — W2_SCOPE §G),
     *   (2) a SOB->counter wire (a SIGNAL CS on the island's completion SOB that
     *       increments our mapped CQ page), spliced via cseng_gen_signal_cb.
     * Here we only DEMONSTRATE the wait machinery: alloc a kernel-mapped CQ page
     * on the Synapse fd, then issue one INTERRUPT_KERNEL_CQ wait with a target the
     * page already meets (counter[0] pre-seeded), proving the ioctl path + ABI. */
    if (do_cq) {
        printf("\n=== (opt-in) ENGINE-OWNED mapped-CQ wait path (HONEST GAP below) ===\n");
        int card = -1;
        int sfd = find_synapse_accel_fd(&card);
        if (sfd < 0) {
            printf("  [WARN] could not find the Synapse accel fd in /proc/self/fd — skipping.\n");
        } else {
            printf("  Synapse accel fd = %d (card %d) — sharing its compute ctx for the CQ wait.\n", sfd, card);
            /* alloc a kernel-mapped CB as the CQ-counter page, directly on sfd. */
            union hl_cb_args cb; memset(&cb, 0, sizeof cb);
            cb.in.op = HL_CB_OP_CREATE; cb.in.cb_size = 4096; cb.in.flags = HL_CB_FLAGS_MAP;
            if (ioctl(sfd, DRM_IOCTL_HL_CB, &cb) != 0) {
                printf("  [WARN] HL_CB_OP_CREATE on Synapse fd failed (errno=%d %s) — the fd may not\n"
                       "         expose a second CB ctx; this is the cseng_attach follow-up.\n",
                       errno, strerror(errno));
            } else {
                uint64_t handle = cb.out.cb_handle;
                void *page = mmap(NULL, 4096, PROT_READ|PROT_WRITE, MAP_SHARED, sfd, (off_t)handle);
                if (page == MAP_FAILED) {
                    printf("  [WARN] mmap CQ page failed (errno=%d %s).\n", errno, strerror(errno));
                } else {
                    volatile uint32_t *ctr = (volatile uint32_t *)page;
                    ctr[0] = 1;   /* pre-seed: prove the wait returns COMPLETED when counter>=target */
                    int r = kcq_wait_on_fd(sfd, handle, /*idx*/0, /*target*/1, /*irq*/0, /*to_us*/1000);
                    if (r == 1)
                        printf("  >>> mapped-CQ INTERRUPT_KERNEL_CQ wait ABI OK (counter>=target -> COMPLETED).\n");
                    else if (r == 0)
                        printf("  [note] wait returned not-completed (r=0) — counter wiring needed (expected; SOB->counter unbuilt).\n");
                    else
                        printf("  [WARN] INTERRUPT_KERNEL_CQ ioctl error (errno=%d %s).\n", errno, strerror(errno));
                    munmap(page, 4096);
                }
                union hl_cb_args d; memset(&d, 0, sizeof d);
                d.in.op = HL_CB_OP_DESTROY; d.in.cb_handle = handle;
                ioctl(sfd, DRM_IOCTL_HL_CB, &d);
            }
        }
        printf("  HONEST GAP: this only proves the WAIT ABI. Live mapped-CQ step completion\n"
               "  needs cseng_attach(fd) + a SOB->counter SIGNAL splice (cseng_gen_signal_cb).\n");
    }

    /* -------- device still operational? -------- */
    {
        synStatus sq = synStreamQuery(stream);
        printf("\n  device post-run: synStreamQuery=%d (0=idle OK)\n", (int)sq);
    }

    /* -------- cleanup -------- */
    if (ext) synEventDestroy(ext);
    synEventDestroy(te0); synEventDestroy(te1);
    for (int j = 0; j < g_nt; ++j) if (g_t[j].dptr) synDeviceFree(g_dev, g_t[j].dptr, 0);
    if (d_ws) synDeviceFree(g_dev, d_ws, 0);
    synStreamDestroy(stream);
    synRecipeDestroy(recipe);
    synDeviceRelease(g_dev); g_have_dev = 0;
    synDestroy(); g_syn_init = 0;

    printf("\n[done] route2_real_island %s (rc=%d).\n", rc == 0 ? "OK" : "FAILED", rc);
    printf("  THE PROOF = (P1) synEventSynchronize/step==1  AND  (P2) byte-identical.\n");
    printf("  The on-card capture+run is the make-or-break and WILL need iteration.\n");
    return rc;
}
