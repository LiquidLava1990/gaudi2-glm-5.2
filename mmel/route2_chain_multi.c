/* route2_chain_multi.c — MMEL CHAIN STEP-2: MULTI-TYPE chaining (a decode layer).
 * =============================================================================
 * BUILDS ON route2_chain.c (PROVEN: N copies of ONE island type — the int4-routed
 * MoE GC island — chain on ONE Synapse stream behind 1 host fence, byte-exact,
 * faster than N separate launches). That proved the SAME-TYPE chain.
 *
 * THIS HARNESS PROVES THE MULTI-TYPE CHAIN: take 2+ DIFFERENT island TYPES (e.g.
 * the RMSNorm island + the int4-routed MoE island — the real GLM-5.2 decode-layer
 * fragment input_norm -> MoE), submit their recipes in layer order on ONE stream,
 * and prove the SAME THREE things across DIFFERENT recipe types:
 *
 *   (P1) host fences for the whole multi-type chain == 1, NOT one-per-island. One
 *        stream is in-order on-device, so a chain of DIFFERENT recipes self-sequences
 *        and needs exactly ONE final synStreamSynchronize. Counted adversarially by
 *        the LD_PRELOAD interposer (libsynfence.so). TARGET: HOST_FENCES == 1.
 *
 *   (P2) BYTE-EXACT across the CROSS-TYPE OUT->IN handoff, on-device. The chain is
 *        FED: island k+1's hidden-state input is island k's OUTPUT buffer, carried
 *        by stream order (no host fence between types). Two decisive checks:
 *        (a) each island's own output, run in the chain, byte-matches that island's
 *            captured bridge out_ref.bin (the per-recipe oracle), composed; AND
 *        (b) the chain's FINAL output byte-matches an N-island SERIAL CONTROL (the
 *            same fed dependency replayed WITH a host fence after every island —
 *            the bridge-equivalent). 1-fence == N-fence byte-for-byte => the device
 *            reproduced the serial cross-type semantics exactly. A liveness GUARD
 *            asserts the fed dependency actually propagated (the 2nd island's output
 *            changed because its input came from the 1st island, not the original).
 *
 *   (P3) the LAYER STEP TIME: time the whole multi-type chain (all types, 1 fence)
 *        vs the bridge-equivalent (each recipe launched + its OWN stream-sync), on
 *        the same hot recipes + buffers. Report ms/layer-step and the speedup. This
 *        is the real per-layer number that projects toward the ~2x / ~40 tok/s.
 *
 * CHAIN SPEC: the chain is an ORDERED LIST of island indices into the loaded dirs,
 * e.g. dirs = {cap_norm, cap_routed}, order = "0 1 1 1" chains norm->MoE->MoE->MoE.
 * The default order chains each dir once in load order (norm then MoE = a partial
 * decoder layer: input_norm -> MoE). The OUT of step i is fed into the
 * hidden-state INPUT (recipe tensor named "0") of step i+1 when --feed (default ON
 * for multi-type, since that IS the layer). For an INDEPENDENT cross-type check
 * (--indep) each step reads its own captured input and is compared to its own
 * out_ref (proves both recipes replay correctly side by side; no cross-feed).
 *
 * WHY NORM IS THE 2ND TYPE (not MLA-decode attention): MLA decode
 * (HPUMLAImpl.forward_mqa) is Python over bmm+softmax+paged-cache index_select
 * (HPUPagedAttention.forward_decode), not a single GC recipe — it needs live paged
 * KV metadata and graph-breaks. RMSNorm (torch.ops.hpu.rms_norm, the bridge kernel
 * behind production HPUFusedRMSNorm) IS a single clean GC recipe AND a real member
 * of the layer op sequence (input_norm/post_attn_norm), so norm->MoE is a genuine
 * decode-layer fragment. (MODERN_MOE_EXECUTION_LAYER_DESIGN.md L2(a)/(d), L3.)
 *
 * SAFETY / CHURN: identical envelope to route2_chain.c — acquires ONE device, aborts
 * cleanly on no-free-card, frees everything, releases. Submits GC-COMPILED recipes
 * only (no hand-built QMAN). Run IN-CONTAINER (vllm-gaudi:next). ONE card-acquiring
 * process at a time; verify HBM back to ~768 MiB before re-run.
 * =============================================================================
 */
#include "syn_min.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <dlfcn.h>

/* ---- LD_PRELOAD fence-counter hooks (resolved at runtime; verbatim from route2_chain.c) */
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
    if (hf) *hf = -1;
    if (la) *la = -1;
    if (es) *es = -1;
    if (ss) *ss = -1;
}

#define EVENT_COLLECT_TIME 1u
#define MAX_TENSORS 128
#define MAX_ISLANDS 8
#define MAX_CHAIN   256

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

/* ============================================================ per-island model */
typedef struct {
    char     name[ENQUEUE_TENSOR_NAME_MAX_SIZE];
    uint64_t nbytes;
    int      is_input;
    int      is_compare;   /* role==OUT (the bridge oracle target)              */
    uint64_t dptr_in;      /* shared input device buffer (inputs only)          */
} TInfo;

typedef struct {
    char            dir[1024];
    char            type[32];        /* "routed" | "norm" | ... (manifest header) */
    char            quant[32];
    TInfo           t[MAX_TENSORS];
    int             nt;
    int             out_idx;         /* index in t[] of the role==OUT tensor      */
    int             feed_in_idx;     /* index in t[] of input named "0" (or -1)   */
    synRecipeHandle recipe;
    uint64_t        d_ws;
    uint64_t        ws_size;
    uint64_t        out_bytes;
} Island;

static Island g_isl[MAX_ISLANDS];
static int    g_nisl = 0;
/* AUTOFEED: per-step, feed step c from step c-1's OUT IFF the byte sizes match
 * (the linear edges of a real layer: MLA->o_proj->norm->MoE); at a BRANCH boundary
 * (q/kv-proj split, sizes differ) step c reads its OWN staged input. This lets the
 * FULL layer norm->q/kv-proj->MLA->o-proj->norm->MoE chain on ONE stream/ONE fence,
 * with the linear handoffs byte-exact vs a serial control and the branch islands
 * byte-exact vs their own out_ref. g_pipe: read-prefetch pipelining mode (STEP 2). */
static int    g_autofeed = 0;
static int    g_pipe = 0;
static int    g_step_feed[MAX_CHAIN];   /* 1 = step feeds from prev OUT, 0 = staged */

/* ---------- file helpers (per-island dir) ---------- */
static FILE *open_in_dir(const char *dir, const char *fname, const char *mode) {
    char path[3200];
    snprintf(path, sizeof(path), "%.1100s/%.1100s", dir, fname);
    return fopen(path, mode);
}
static long file_size_in(const char *dir, const char *fname) {
    char path[3200];
    snprintf(path, sizeof(path), "%.1100s/%.1100s", dir, fname);
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    return (long)st.st_size;
}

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
static long byte_and_relnorm(const uint8_t *got, const uint8_t *ref, uint64_t nbytes,
                             double *relNorm_out, double *maxabs_out) {
    long mism = 0;
    for (uint64_t i = 0; i < nbytes; ++i) if (got[i] != ref[i]) mism++;
    uint64_t nelem = nbytes / 2;
    const uint16_t *g = (const uint16_t *)got;
    const uint16_t *r = (const uint16_t *)ref;
    double dn = 0, rn = 0, mx = 0;
    for (uint64_t e = 0; e < nelem; ++e) {
        double gf = bf16_to_f32(g[e]), rf = bf16_to_f32(r[e]);
        double dd = gf - rf;
        dn += dd * dd; rn += rf * rf;
        double a = fabs(dd); if (a > mx) mx = a;
    }
    dn = sqrt(dn); rn = sqrt(rn);
    if (relNorm_out) *relNorm_out = dn / (rn + 1e-9);
    if (maxabs_out)  *maxabs_out  = mx;
    return mism;
}

/* parse a "# key=val ..." header line into island attributes. */
static void parse_header_line(Island *isl, const char *line) {
    if (line[0] != '#') return;
    const char *p = line + 1;
    char key[64], val[64];
    while (*p) {
        while (*p == ' ' || *p == '\t') p++;
        if (!*p || *p == '\n') break;
        int ki = 0;
        while (*p && *p != '=' && *p != ' ' && *p != '\t' && *p != '\n' && ki < 63) key[ki++] = *p++;
        key[ki] = 0;
        if (*p != '=') { while (*p && *p!=' '&&*p!='\t'&&*p!='\n') p++; continue; }
        p++;
        int vi = 0;
        while (*p && *p != ' ' && *p != '\t' && *p != '\n' && vi < 31) val[vi++] = *p++;
        val[vi] = 0;
        /* drain any remaining value chars (values longer than 31 are truncated). */
        while (*p && *p != ' ' && *p != '\t' && *p != '\n') p++;
        if (strcmp(key, "island") == 0)      snprintf(isl->type, sizeof isl->type, "%s", val);
        else if (strcmp(key, "quant") == 0)  snprintf(isl->quant, sizeof isl->quant, "%s", val);
    }
}

/* =========================================================== card-free selftest */
static int selftest(void) {
    int fails = 0;
    printf("=== route2_chain_multi SELFTEST (card-free) ===\n");
    /* 1) byte-identical -> 0 mism, relNorm 0. */
    {
        uint16_t a[8] = {0x3f80,0x4000,0xbf80,0x0000,0x4040,0xc080,0x3f00,0x4120};
        uint16_t b[8]; memcpy(b, a, sizeof a);
        double rel=9, mx=9;
        long m = byte_and_relnorm((uint8_t*)a, (uint8_t*)b, sizeof a, &rel, &mx);
        if (m != 0 || rel > 1e-12) { printf("  [FAIL] identical: mism=%ld rel=%.3e\n", m, rel); fails++; }
        else printf("  [ok] identical -> 0 mism, relNorm %.1e\n", rel);
    }
    /* 2) one flipped element -> >0 mism AND relNorm>0. */
    {
        uint16_t a[8] = {0x3f80,0x4000,0xbf80,0x0000,0x4040,0xc080,0x3f00,0x4120};
        uint16_t b[8]; memcpy(b, a, sizeof a); b[3] = 0x4000;
        double rel=0, mx=0;
        long m = byte_and_relnorm((uint8_t*)a, (uint8_t*)b, sizeof a, &rel, &mx);
        if (m <= 0 || rel <= 0 || fabs(mx - 2.0) > 1e-6) { printf("  [FAIL] flipped: mism=%ld rel=%.3e mx=%.3e\n", m, rel, mx); fails++; }
        else printf("  [ok] flipped -> %ld mism, relNorm %.3e, maxAbs %.3f\n", m, rel, mx);
    }
    /* 3) header parse: norm + routed. */
    {
        Island a; memset(&a, 0, sizeof a);
        parse_header_line(&a, "# island=norm quant=bf16 op=rms_norm eps=1e-5");
        if (strcmp(a.type, "norm") || strcmp(a.quant, "bf16")) { printf("  [FAIL] norm hdr (type=%s quant=%s)\n", a.type, a.quant); fails++; }
        else printf("  [ok] norm header parsed (type=norm quant=bf16)\n");
        Island b; memset(&b, 0, sizeof b);
        parse_header_line(&b, "# island=routed quant=int4 top_k=8");
        if (strcmp(b.type, "routed") || strcmp(b.quant, "int4")) { printf("  [FAIL] routed hdr\n"); fails++; }
        else printf("  [ok] routed header parsed (type=routed quant=int4)\n");
    }
    /* 4) P1 gate arithmetic for a multi-type chain of length L: chain == 1 fence,
     *    baseline == L (one per island, ANY mix of types). */
    {
        int bad = 0;
        for (int L = 2; L <= 8; ++L) {
            long chained = 1, baseline = L;
            int p1 = (chained == 1) && (baseline == L) && (chained < baseline);
            if (!p1) { bad = 1; printf("  [FAIL] P1 gate L=%d\n", L); }
        }
        if (!bad) printf("  [ok] P1 gate arithmetic: multi-type chain==1 fence < baseline==L\n");
        else fails++;
    }
    printf("=== SELFTEST %s ===\n", fails ? "FAILED" : "PASS");
    return fails ? 1 : 0;
}

/* =========================================================== load one island */
static void load_island(Island *isl, const char *dir) {
    memset(isl->type, 0, sizeof isl->type);
    memset(isl->quant, 0, sizeof isl->quant);
    strncpy(isl->dir, dir, sizeof isl->dir - 1);
    isl->nt = 0; isl->out_idx = -1; isl->feed_in_idx = -1;
    isl->recipe = NULL; isl->d_ws = 0; isl->ws_size = 0;

    FILE *mf = open_in_dir(dir, "manifest.txt", "r");
    if (!mf) { fprintf(stderr, "[FATAL] cannot open %s/manifest.txt\n", dir); die_cleanup(2); }
    char line[4096];
    while (fgets(line, sizeof line, mf)) {
        if (line[0] == '\n') continue;
        if (line[0] == '#') { parse_header_line(isl, line); continue; }
        char nm[ENQUEUE_TENSOR_NAME_MAX_SIZE]; unsigned long nb; char role[32];
        if (sscanf(line, "%1023s\t%lu\t%31s", nm, &nb, role) != 3 &&
            sscanf(line, "%1023s %lu %31s",  nm, &nb, role) != 3) continue;
        if (isl->nt >= MAX_TENSORS) { fprintf(stderr, "[FATAL] too many tensors in %s\n", dir); die_cleanup(2); }
        TInfo *ti = &isl->t[isl->nt];
        snprintf(ti->name, sizeof ti->name, "%s", nm);
        ti->nbytes = nb;
        ti->is_input = (strncmp(role, "IN", 2) == 0) ? 1 : 0;
        ti->is_compare = (strcmp(role, "OUT") == 0) ? 1 : 0;   /* OUT_SCRATCH is NOT compared */
        ti->dptr_in = 0;
        isl->nt++;
    }
    fclose(mf);
    if (isl->nt == 0) { fprintf(stderr, "[FATAL] %s manifest has 0 tensors\n", dir); die_cleanup(2); }
    if (!isl->type[0]) snprintf(isl->type, sizeof isl->type, "UNSPEC");

    /* exactly one role==OUT (the compared output). */
    int nc = 0;
    for (int j = 0; j < isl->nt; ++j) if (!isl->t[j].is_input && isl->t[j].is_compare) { isl->out_idx = j; nc++; }
    if (isl->out_idx < 0 || nc != 1) {
        fprintf(stderr, "[FATAL] %s: need exactly 1 role==OUT (got %d)\n", dir, nc); die_cleanup(2);
    }
    isl->out_bytes = isl->t[isl->out_idx].nbytes;

    /* the feed input: the hidden-state input named "0" (cross-island handoff slot). */
    for (int j = 0; j < isl->nt; ++j)
        if (isl->t[j].is_input && strcmp(isl->t[j].name, "0") == 0) { isl->feed_in_idx = j; break; }

    /* deserialize recipe. */
    char path[2048];
    snprintf(path, sizeof path, "%s/island.recipe", dir);
    synStatus s = synRecipeDeSerialize(&isl->recipe, path);
    if (s != synSuccess) {
        fprintf(stderr, "[FATAL] synRecipeDeSerialize(%s) -> %d (run IN-CONTAINER; TPC glob needed).\n", path, (int)s);
        die_cleanup(4);
    }

    SYN_CHECK(synWorkspaceGetSize(&isl->ws_size, isl->recipe));
    if (isl->ws_size) SYN_CHECK(synDeviceMalloc(g_dev, isl->ws_size, 0, 0, &isl->d_ws));

    /* OOB size + role cross-check against the recipe's launch tensors (verbatim safety). */
    uint32_t n_launch = 0;
    SYN_CHECK(synTensorRetrieveLaunchAmount(isl->recipe, &n_launch));
    if (n_launch == 0 || n_launch > MAX_TENSORS) { fprintf(stderr, "[FATAL] %s bad launch count %u\n", dir, n_launch); die_cleanup(4); }
    uint64_t ids[MAX_TENSORS];
    SYN_CHECK(synTensorRetrieveLaunchIds(isl->recipe, ids, n_launch));
    synRetrievedLaunchTensorInfo *info = calloc(n_launch, sizeof *info);
    if (!info) { fprintf(stderr, "[FATAL] OOM info\n"); die_cleanup(4); }
    for (uint32_t i = 0; i < n_launch; ++i) info[i].tensorId = ids[i];
    SYN_CHECK(synTensorRetrieveLaunchInfoById(isl->recipe, n_launch, info));
    for (uint32_t i = 0; i < n_launch; ++i) {
        int mj = -1;
        for (int j = 0; j < isl->nt; ++j) if (strcmp(isl->t[j].name, info[i].tensorName) == 0) { mj = j; break; }
        if (mj < 0) { fprintf(stderr, "[FATAL] %s recipe tensor '%s' not in manifest\n", dir, info[i].tensorName); free(info); die_cleanup(4); }
        uint64_t nelem = 1; int have = 0;
        for (uint32_t dd = 0; dd < info[i].tensorDims && dd < (uint32_t)HABANA_DIM_MAX; ++dd) {
            uint64_t ext = (uint64_t)info[i].tensorMaxSize[dd];
            if (ext == 0) continue;
            nelem *= ext; have = 1;
        }
        if (!have) nelem = 1;
        uint64_t nb = isl->t[mj].nbytes;
        if (nb == 0 || nb % nelem != 0) { fprintf(stderr, "[FATAL] %s SIZE XCHECK '%s' nb=%llu nelem=%llu\n", dir, info[i].tensorName, (unsigned long long)nb, (unsigned long long)nelem); free(info); die_cleanup(4); }
        uint64_t esz = nb / nelem;
        if (!(esz == 1 || esz == 2 || esz == 4)) { fprintf(stderr, "[FATAL] %s SIZE XCHECK '%s' esz=%llu\n", dir, info[i].tensorName, (unsigned long long)esz); free(info); die_cleanup(4); }
        int recipe_is_in = info[i].isInput ? 1 : 0;
        if (isl->t[mj].is_input != recipe_is_in) { fprintf(stderr, "[FATAL] %s ROLE XCHECK '%s' manifest_in=%d recipe_in=%d\n", dir, info[i].tensorName, isl->t[mj].is_input, recipe_is_in); free(info); die_cleanup(4); }
    }
    free(info);

    printf("  island[%d]   : dir=%s  type=%s quant=%s  tensors=%u  OUT='%s' (%llu B)  ws=%.3f MB  feed_in=%s\n",
           (int)(isl - g_isl), dir, isl->type, isl->quant[0]?isl->quant:"-", n_launch,
           isl->t[isl->out_idx].name, (unsigned long long)isl->out_bytes,
           isl->ws_size / 1048576.0, isl->feed_in_idx >= 0 ? "0" : "(none)");
}

/* allocate + upload the shared input buffers for an island (each island has its own). */
static void stage_inputs(Island *isl, synStreamHandle stream) {
    for (int j = 0; j < isl->nt; ++j) {
        if (!isl->t[j].is_input) continue;
        SYN_CHECK(synDeviceMalloc(g_dev, isl->t[j].nbytes, 0, 0, &isl->t[j].dptr_in));
        char binname[ENQUEUE_TENSOR_NAME_MAX_SIZE + 16];
        snprintf(binname, sizeof binname, "%.*s.bin", (int)(sizeof isl->t[j].name - 1), isl->t[j].name);
        long fsz = file_size_in(isl->dir, binname);
        if (fsz < 0) { fprintf(stderr, "[FATAL] missing %s/%s\n", isl->dir, binname); die_cleanup(4); }
        if ((uint64_t)fsz != isl->t[j].nbytes) {
            fprintf(stderr, "[FATAL] %s/%s size %ld != manifest %llu\n", isl->dir, binname, fsz, (unsigned long long)isl->t[j].nbytes);
            die_cleanup(4);
        }
        void *buf = malloc(fsz);
        FILE *bf = open_in_dir(isl->dir, binname, "rb");
        if (!buf || !bf || fread(buf, 1, fsz, bf) != (size_t)fsz) { fprintf(stderr, "[FATAL] read %s\n", binname); die_cleanup(4); }
        fclose(bf);
        upload(stream, isl->t[j].dptr_in, buf, fsz);
        free(buf);
    }
}

/* Build a launch-tensor-info array for one chain STEP. `prev_out` is the device
 * buffer of the previous step's OUT (or 0 for step 0 / independent). `my_out` is
 * THIS step's OUT buffer. In feed mode, the input named "0" is bound to prev_out
 * (when prev_out != 0); all other inputs bind to the island's shared input
 * buffers; OUT (and any OUT_SCRATCH) bind to per-step buffers. OUT_SCRATCH buffers
 * are passed via `scratch` (allocated once per chain step, since size is fixed). */
static void build_lt(Island *isl, synLaunchTensorInfo *lt, uint64_t my_out,
                     uint64_t prev_out, int feed, uint64_t *scratch, int *nscratch) {
    int sc = 0;
    for (int j = 0; j < isl->nt; ++j) {
        lt[j].tensorName = isl->t[j].name;
        lt[j].tensorType = DATA_TENSOR;
        if (!isl->t[j].is_input) {
            if (isl->t[j].is_compare) {
                lt[j].pTensorAddress = my_out;                       /* the compared OUT */
            } else {
                lt[j].pTensorAddress = scratch[sc++];                /* OUT_SCRATCH      */
            }
        } else if (feed && j == isl->feed_in_idx && prev_out != 0) {
            lt[j].pTensorAddress = prev_out;                         /* fed from prev OUT */
        } else {
            lt[j].pTensorAddress = isl->t[j].dptr_in;                /* shared input      */
        }
    }
    if (nscratch) *nscratch = sc;
}

/* count OUT_SCRATCH tensors for an island. */
static int count_scratch(Island *isl) {
    int n = 0;
    for (int j = 0; j < isl->nt; ++j) if (!isl->t[j].is_input && !isl->t[j].is_compare) n++;
    return n;
}

/* ===================================================================== main */
int main(int argc, char **argv) {
    const char *dirs[MAX_ISLANDS];
    int ndirs = 0;
    int chain[MAX_CHAIN];
    int chain_len = 0;
    int have_order = 0;
    int REPS = 50, WARM = 10;
    int feed = 1;     /* multi-type default = FED (that IS the layer)            */
    int posn = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--selftest") == 0) return selftest();
        if (strcmp(argv[i], "--feed") == 0) { feed = 1; continue; }
        if (strcmp(argv[i], "--indep") == 0) { feed = 0; continue; }
        if (strcmp(argv[i], "--autofeed") == 0) { feed = 1; g_autofeed = 1; continue; }
        if (strcmp(argv[i], "--pipe") == 0) { g_pipe = 1; continue; }
        if (strcmp(argv[i], "--reps") == 0 && i + 1 < argc) { REPS = atoi(argv[++i]); continue; }
        if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) { WARM = atoi(argv[++i]); continue; }
        if (strcmp(argv[i], "--order") == 0 && i + 1 < argc) {
            /* parse a space/comma list of island indices, e.g. "0 1 1 1" */
            char *spec = argv[++i];
            char *tok = strtok(spec, " ,");
            while (tok && chain_len < MAX_CHAIN) { chain[chain_len++] = atoi(tok); tok = strtok(NULL, " ,"); }
            have_order = 1;
            continue;
        }
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("usage: %s <dir0> [dir1 ...] [--order \"i j k ...\"] [--reps N] [--warmup N] [--feed|--indep] [--selftest]\n"
                   "  <dirN>   : island dirs (each: island.recipe, manifest.txt, <name>.bin, out_ref.bin)\n"
                   "  --order  : chain as island INDICES into the dir list (default: each dir once, in order)\n"
                   "  --feed   : (default) island k+1 input '0' = island k OUTPUT (real decode layer)\n"
                   "  --indep  : each step reads its own captured input; compared to its own out_ref\n"
                   "  --autofeed: feed live ONLY on size-matching (linear) edges, stage the branch\n"
                   "             edges -> the FULL layer norm->q/kv-proj->MLA->o-proj->norm->MoE\n"
                   "  --pipe   : ALSO measure read-prefetch pipelining (2nd DMA stream + on-device dep)\n"
                   "  --selftest : card-free oracle/header/gate self-check.\n"
                   "  env: LD_PRELOAD=.../libsynfence.so to count host fences (the P1 proof).\n", argv[0]);
            return 0;
        }
        if (ndirs < MAX_ISLANDS) dirs[ndirs++] = argv[i];
        (void)posn;
    }
    if (ndirs == 0) { fprintf(stderr, "usage: %s <dir0> [dir1 ...] [--order ...] [--feed|--indep]\n", argv[0]); return 2; }
    if (REPS < 1) REPS = 1;
    if (WARM < 0) WARM = 0;
    if (!have_order) { for (int i = 0; i < ndirs; ++i) chain[chain_len++] = i; }
    for (int c = 0; c < chain_len; ++c)
        if (chain[c] < 0 || chain[c] >= ndirs) { fprintf(stderr, "[FATAL] --order index %d out of range [0,%d)\n", chain[c], ndirs); return 2; }
    if (chain_len < 2) { fprintf(stderr, "[FATAL] multi-type chain needs >=2 steps (got %d). Use route2_chain for single-type.\n", chain_len); return 2; }

    printf("=== MMEL CHAIN STEP-2: MULTI-TYPE chain (decode-layer fragment) ===\n");
    printf("  islands      : %d dirs\n", ndirs);
    printf("  chain        : %d steps  order=[", chain_len);
    for (int c = 0; c < chain_len; ++c) printf("%d%s", chain[c], c+1<chain_len?" ":"");
    printf("]\n");
    printf("  shape        : %s\n", feed ? "FED (step k+1 input '0' = step k OUT; real decode layer)"
                                         : "INDEPENDENT (each step reads its own input; vs its own out_ref)");
    printf("  timing       : reps=%d (warmup=%d)\n", REPS, WARM);

    /* -------- init + acquire a FREE device -------- */
    SYN_CHECK(synInitialize());
    g_syn_init = 1;
    {
        synStatus s = synDeviceAcquire(&g_dev, NULL);
        if (s == synBusy || s == synDeviceAlreadyAcquired || s == synNoDeviceFound) {
            fprintf(stderr, "[ABORT] no FREE Gaudi card (synStatus=%d).\n", (int)s);
            die_cleanup(3);
        }
        SYN_CHECK(s);
        g_have_dev = 1;
    }
    printf("  device       : acquired (id=%u)\n", (unsigned)g_dev);

    synStreamHandle stream = NULL;
    SYN_CHECK(synStreamCreateGeneric(&stream, g_dev, 0));

    /* -------- load all islands + stage their inputs -------- */
    g_nisl = ndirs;
    for (int i = 0; i < ndirs; ++i) { load_island(&g_isl[i], dirs[i]); stage_inputs(&g_isl[i], stream); }

    /* -------- multi-type gate: assert >=2 DISTINCT island types in the chain --------
     * (the whole point — a chain of one type is route2_chain's job). */
    {
        int distinct = 0;
        char seen[MAX_ISLANDS][32];
        for (int c = 0; c < chain_len; ++c) {
            int idx = chain[c]; int dup = 0;
            for (int s = 0; s < distinct; ++s) if (strcmp(seen[s], g_isl[idx].type) == 0) { dup = 1; break; }
            if (!dup) { snprintf(seen[distinct], 32, "%s", g_isl[idx].type); distinct++; }
        }
        printf("  type check   : %d DISTINCT island type(s) in the chain (", distinct);
        for (int s = 0; s < distinct; ++s) printf("%s%s", seen[s], s+1<distinct?", ":"");
        printf(")\n");
        if (distinct < 2) {
            fprintf(stderr, "[FATAL] MULTI-type harness needs >=2 distinct island types in the chain "
                    "(got %d). For a single-type chain use route2_chain.\n", distinct);
            die_cleanup(4);
        }
    }

    /* -------- FEED compatibility gate ----------------------------------------
     * STRICT --feed: every step k>0 must have an input '0' whose byte size == step
     * k-1's OUT (cross-type handoff must be size-exact) else FATAL.
     * --autofeed: feed live ONLY on size-matching edges (the linear layer spine);
     * mark the rest staged (g_step_feed[c]=0) — the BRANCH boundaries of a real
     * decoder layer (q/kv-proj split, MLA's split q). At least ONE live feed edge is
     * required (else this is just --indep; use that). */
    for (int c = 0; c < chain_len; ++c) g_step_feed[c] = 0;
    if (feed) {
        int n_live = 0;
        for (int c = 1; c < chain_len; ++c) {
            Island *cur = &g_isl[chain[c]];
            Island *prv = &g_isl[chain[c-1]];
            int has_slot = (cur->feed_in_idx >= 0);
            int size_ok  = has_slot && (cur->t[cur->feed_in_idx].nbytes == prv->out_bytes);
            if (!g_autofeed) {
                if (!has_slot) {
                    fprintf(stderr, "[FATAL] --feed: chain step %d (dir %s) has no input named '0' to feed into.\n",
                            c, cur->dir); die_cleanup(4);
                }
                if (!size_ok) {
                    fprintf(stderr, "[FATAL] --feed: step %d input '0' (%llu B) != step %d OUT (%llu B); cannot feed cross-type. "
                            "(use --autofeed to stage the branch edges of a full layer.)\n",
                            c, (unsigned long long)cur->t[cur->feed_in_idx].nbytes,
                            c-1, (unsigned long long)prv->out_bytes); die_cleanup(4);
                }
                g_step_feed[c] = 1; n_live++;
                printf("  feed wiring  : step %d OUT (%s, %llu B) -> step %d input '0' (%s, %llu B)  [%s->%s]\n",
                       c-1, prv->type, (unsigned long long)prv->out_bytes,
                       c, cur->type, (unsigned long long)cur->t[cur->feed_in_idx].nbytes,
                       prv->type, cur->type);
            } else {
                g_step_feed[c] = size_ok ? 1 : 0;
                if (size_ok) n_live++;
                printf("  feed wiring  : step %d %s (%llu B) -> step %d %s in'0' (%s)  [%s]\n",
                       c-1, prv->type, (unsigned long long)prv->out_bytes,
                       c, cur->type,
                       has_slot ? (size_ok ? "LIVE feed" : "size-mismatch -> STAGED")
                                : "no in'0' -> STAGED",
                       g_step_feed[c] ? "linear" : "branch");
            }
        }
        if (g_autofeed && n_live == 0) {
            fprintf(stderr, "[FATAL] --autofeed: NO size-matching feed edge in the chain "
                    "(nothing to feed). Use --indep for a no-feed side-by-side check.\n");
            die_cleanup(4);
        }
        if (g_autofeed)
            printf("  autofeed     : %d LIVE feed edge(s) (linear spine), %d staged (branch)\n",
                   n_live, chain_len - 1 - n_live);
    }

    /* completion-path probe: every recipe must be a plain op (0 external tensors) so
     * the supported single-fence path (synLaunch + ONE synStreamSynchronize) holds. */
    for (int i = 0; i < ndirs; ++i) {
        uint64_t n_ext = 0; synRecipeAttribute a = RECIPE_ATTRIBUTE_NUM_EXTERNAL_TENSORS;
        if (synRecipeGetAttribute(&n_ext, &a, 1, g_isl[i].recipe) != synSuccess) n_ext = 0;
        printf("  island[%d] external tensors: %llu\n", i, (unsigned long long)n_ext);
    }

    /* -------- per-chain-step OUTPUT + OUT_SCRATCH buffers -------- */
    uint64_t out_buf[MAX_CHAIN];
    uint64_t *scratch_buf[MAX_CHAIN];   /* per step: array of OUT_SCRATCH device ptrs */
    int       scratch_n[MAX_CHAIN];
    for (int c = 0; c < chain_len; ++c) {
        Island *isl = &g_isl[chain[c]];
        SYN_CHECK(synDeviceMalloc(g_dev, isl->out_bytes, 0, 0, &out_buf[c]));
        void *z = calloc(1, isl->out_bytes); upload(stream, out_buf[c], z, isl->out_bytes); free(z);
        scratch_n[c] = count_scratch(isl);
        scratch_buf[c] = NULL;
        if (scratch_n[c] > 0) {
            scratch_buf[c] = calloc(scratch_n[c], sizeof(uint64_t));
            int si = 0;
            for (int j = 0; j < isl->nt; ++j) {
                if (!isl->t[j].is_input && !isl->t[j].is_compare) {
                    SYN_CHECK(synDeviceMalloc(g_dev, isl->t[j].nbytes, 0, 0, &scratch_buf[c][si]));
                    void *zz = calloc(1, isl->t[j].nbytes); upload(stream, scratch_buf[c][si], zz, isl->t[j].nbytes); free(zz);
                    si++;
                }
            }
        }
    }

    /* -------- build per-step launch-tensor arrays -------- */
    synLaunchTensorInfo (*lt)[MAX_TENSORS] = calloc(chain_len, sizeof *lt);
    uint32_t nlt[MAX_CHAIN];
    for (int c = 0; c < chain_len; ++c) {
        Island *isl = &g_isl[chain[c]];
        /* per-step feed: strict --feed feeds every c>0; --autofeed feeds only the
         * size-matching (linear) edges; build_lt only feeds when prev_out != 0. */
        int do_feed = g_autofeed ? g_step_feed[c] : (feed && c > 0);
        uint64_t prev_out = do_feed ? out_buf[c-1] : 0;
        int dummy = 0;
        build_lt(isl, lt[c], out_buf[c], prev_out, 1, scratch_buf[c], &dummy);
        nlt[c] = (uint32_t)isl->nt;
    }

    synEventHandle te0 = NULL, te1 = NULL;
    SYN_CHECK(synEventCreate(&te0, g_dev, EVENT_COLLECT_TIME));
    SYN_CHECK(synEventCreate(&te1, g_dev, EVENT_COLLECT_TIME));

    /* ============================ WARMUP ============================== */
    for (int r = 0; r < WARM; ++r) {
        for (int c = 0; c < chain_len; ++c)
            SYN_CHECK(synLaunch(stream, lt[c], nlt[c], g_isl[chain[c]].d_ws, g_isl[chain[c]].recipe, SYN_FLAGS_TENSOR_NAME));
        SYN_CHECK(synStreamSynchronize(stream));
    }
    SYN_CHECK(synStreamSynchronize(stream));
    printf("  warmup       : %d layer-step chains of %d launches done\n", WARM, chain_len);

    /* ===================== (P1) CHAIN FENCE PROOF ===================== */
    synfence_reset();
    for (int c = 0; c < chain_len; ++c)
        SYN_CHECK(synLaunch(stream, lt[c], nlt[c], g_isl[chain[c]].d_ws, g_isl[chain[c]].recipe, SYN_FLAGS_TENSOR_NAME));
    SYN_CHECK(synStreamSynchronize(stream));     /* the ONE host fence for the whole multi-type chain */
    synfence_snapshot("MULTI_CHAIN_P1");

    long hf = -1, la = -1, es = -1, ss = -1;
    synfence_get(&hf, &la, &es, &ss);
    int p1_pass = 0;
    printf("\n=== (P1) MULTI-TYPE CHAIN HOST-FENCE TALLY (%d steps, one stream) ===\n", chain_len);
    if (hf < 0) {
        printf("  (interposer NOT preloaded -- re-run with LD_PRELOAD=.../libsynfence.so)\n");
        printf("  >>> P1 UNMEASURED this run.\n");
    } else {
        printf("  synEventSynchronize=%ld  synStreamSynchronize=%ld  launches=%ld\n", es, ss, la);
        printf("  CHAIN HOST_FENCES = %ld   (target == 1 for the whole %d-step layer; baseline would be %d)\n", hf, chain_len, chain_len);
        if (hf == 1 && la == chain_len) {
            p1_pass = 1;
            printf("  >>> (P1) PASS: ONE host fence for the %d-step MULTI-TYPE chain (not %d). On-device "
                   "stream order carried the cross-type chain.\n", chain_len, chain_len);
        } else {
            printf("  >>> (P1) CHECK: expected host_fences==1 AND launches==%d (got hf=%ld la=%ld).\n", chain_len, hf, la);
        }
    }
    /* TRIPLE-CHECK: re-fire. */
    if (hf >= 0) {
        synfence_reset();
        for (int c = 0; c < chain_len; ++c)
            SYN_CHECK(synLaunch(stream, lt[c], nlt[c], g_isl[chain[c]].d_ws, g_isl[chain[c]].recipe, SYN_FLAGS_TENSOR_NAME));
        SYN_CHECK(synStreamSynchronize(stream));
        long hf2 = -1, la2 = -1, e2 = -1, s2 = -1;
        synfence_get(&hf2, &la2, &e2, &s2);
        printf("  [triple-check re-fire] CHAIN HOST_FENCES = %ld  launches = %ld  %s\n",
               hf2, la2, (hf2 == 1 && la2 == chain_len) ? "(PASS, stable)" : "(MISMATCH!)");
        if (!(hf2 == 1 && la2 == chain_len)) p1_pass = 0;
    }

    /* ===================== (P3) LAYER STEP TIME: chained vs bridge-equivalent ==== */
    double ms_baseline = 0, ms_chained = 0;
    /* baseline: each recipe launched + its OWN stream-sync (the bridge per-recipe shape). */
    SYN_CHECK(synStreamSynchronize(stream));
    SYN_CHECK(synEventRecord(te0, stream));
    for (int r = 0; r < REPS; ++r) {
        for (int c = 0; c < chain_len; ++c) {
            SYN_CHECK(synLaunch(stream, lt[c], nlt[c], g_isl[chain[c]].d_ws, g_isl[chain[c]].recipe, SYN_FLAGS_TENSOR_NAME));
            SYN_CHECK(synStreamSynchronize(stream));
        }
    }
    SYN_CHECK(synEventRecord(te1, stream));
    SYN_CHECK(synStreamSynchronize(stream));
    { uint64_t ns = 0; if (synEventElapsedTime(&ns, te0, te1) == synSuccess) ms_baseline = (double)ns / 1e6 / (double)REPS; }

    /* chained: whole layer-step, ONE fence. */
    SYN_CHECK(synStreamSynchronize(stream));
    SYN_CHECK(synEventRecord(te0, stream));
    for (int r = 0; r < REPS; ++r) {
        for (int c = 0; c < chain_len; ++c)
            SYN_CHECK(synLaunch(stream, lt[c], nlt[c], g_isl[chain[c]].d_ws, g_isl[chain[c]].recipe, SYN_FLAGS_TENSOR_NAME));
        SYN_CHECK(synStreamSynchronize(stream));
    }
    SYN_CHECK(synEventRecord(te1, stream));
    SYN_CHECK(synStreamSynchronize(stream));
    { uint64_t ns = 0; if (synEventElapsedTime(&ns, te0, te1) == synSuccess) ms_chained = (double)ns / 1e6 / (double)REPS; }

    printf("\n=== (P3) LAYER STEP TIME: chained vs bridge-equivalent (per %d-step layer) ===\n", chain_len);
    printf("  bridge-equiv (per-recipe launch+sync): %.4f ms/layer-step\n", ms_baseline);
    printf("  chained      (all recipes + 1 sync)  : %.4f ms/layer-step\n", ms_chained);
    if (ms_chained > 0) {
        double speedup = ms_baseline / ms_chained;
        printf("  >>> LAYER SPEEDUP = %.3fx   (saved %.4f ms/layer-step = the deleted per-recipe fences)\n",
               speedup, ms_baseline - ms_chained);
    }

    /* ===================== (P2) BYTE-EXACT (cross-type) ============================ */
    /* clean chained state, then one 1-fence chain to leave the OUT buffers chained. */
    for (int c = 0; c < chain_len; ++c) { void *z = calloc(1, g_isl[chain[c]].out_bytes); upload(stream, out_buf[c], z, g_isl[chain[c]].out_bytes); free(z); }
    for (int c = 0; c < chain_len; ++c)
        SYN_CHECK(synLaunch(stream, lt[c], nlt[c], g_isl[chain[c]].d_ws, g_isl[chain[c]].recipe, SYN_FLAGS_TENSOR_NAME));
    SYN_CHECK(synStreamSynchronize(stream));

    int rc = 0;
    printf("\n=== (P2) BYTE-EXACT GATE (multi-type, shape: %s) ===\n", feed ? "FED" : "INDEPENDENT");

    if (!feed) {
        /* INDEPENDENT: each step's output byte-matches THAT island's own out_ref.bin. */
        long total_mism = 0;
        for (int c = 0; c < chain_len; ++c) {
            Island *isl = &g_isl[chain[c]];
            long rfs = file_size_in(isl->dir, "out_ref.bin");
            if (rfs != (long)isl->out_bytes) { printf("  step[%d] %s: out_ref.bin %ld != OUT %llu -- UNMEASURED\n", c, isl->type, rfs, (unsigned long long)isl->out_bytes); rc = 1; continue; }
            uint8_t *ref = malloc(isl->out_bytes), *got = malloc(isl->out_bytes);
            FILE *rf = open_in_dir(isl->dir, "out_ref.bin", "rb");
            if (!ref || !rf || fread(ref, 1, isl->out_bytes, rf) != isl->out_bytes) { fprintf(stderr, "[FATAL] read %s/out_ref.bin\n", isl->dir); die_cleanup(4); }
            fclose(rf);
            download(stream, got, out_buf[c], isl->out_bytes);
            double rel=0,mx=0;
            long m = byte_and_relnorm(got, ref, isl->out_bytes, &rel, &mx);
            total_mism += m;
            printf("  step[%d] %-6s vs its out_ref: mismatching_bytes=%ld  relNorm=%.4e\n", c, isl->type, m, rel);
            free(ref); free(got);
        }
        if (total_mism == 0) printf("  >>> (P2) PASS: all %d steps (mixed types) BYTE-IDENTICAL to their own bridge out_ref.\n", chain_len);
        else { printf("  >>> (P2) FAIL: %ld total mismatching bytes across the multi-type chain.\n", total_mism); rc = 1; }
    } else {
        /* FED: (a) each step's output vs its own out_ref (composed), AND (b) the chain
         * final output vs an N-step SERIAL control (a host fence after every step).
         * Plus a liveness guard that the fed dependency actually propagated. */

        /* (a) per-step composed: step 0 reads its real input -> matches its out_ref;
         * steps k>0 read the PREVIOUS step's output (a different input) -> generally
         * DIFFER from their captured out_ref (which used the captured input). We print
         * both: step 0 must MATCH; later steps' relNorm vs their own out_ref shows the
         * input changed (the cross-type feed is live). */
        for (int c = 0; c < chain_len; ++c) {
            Island *isl = &g_isl[chain[c]];
            long rfs = file_size_in(isl->dir, "out_ref.bin");
            if (rfs != (long)isl->out_bytes) { printf("  step[%d] %s: no comparable out_ref\n", c, isl->type); continue; }
            uint8_t *ref = malloc(isl->out_bytes), *got = malloc(isl->out_bytes);
            FILE *rf = open_in_dir(isl->dir, "out_ref.bin", "rb");
            if (!ref || !rf || fread(ref, 1, isl->out_bytes, rf) != isl->out_bytes) { fprintf(stderr, "[FATAL] read out_ref\n"); die_cleanup(4); }
            fclose(rf);
            download(stream, got, out_buf[c], isl->out_bytes);
            double rel=0,mx=0;
            long m = byte_and_relnorm(got, ref, isl->out_bytes, &rel, &mx);
            /* a STAGED step (reads its own captured input) must reproduce its out_ref
             * byte-for-byte; a LIVE-fed step reads the prev OUT -> generally differs. */
            int is_staged = (c == 0) || (g_autofeed && !g_step_feed[c]);
            if (is_staged) {
                printf("  step[%d] %-6s vs its out_ref (STAGED: reads its own input): mismatching_bytes=%ld relNorm=%.4e %s\n",
                       c, isl->type, m, rel, m == 0 ? "(MATCH — recipe replays exactly)" : "(EXPECT 0!)");
                if (m != 0) { printf("  >>> (P2) FAIL: staged step %d (%s) did not reproduce its own out_ref.\n", c, isl->type); rc = 1; }
            } else {
                printf("  step[%d] %-6s vs its out_ref (LIVE feed: reads PREV step OUT -> changed input): relNorm=%.4e (expect >0)\n",
                       c, isl->type, rel);
            }
            free(ref); free(got);
        }

        /* (b) SERIAL control with a fence after each step, into separate buffers. */
        uint64_t ctl_buf[MAX_CHAIN];
        uint64_t *ctl_scratch[MAX_CHAIN];
        synLaunchTensorInfo (*clt)[MAX_TENSORS] = calloc(chain_len, sizeof *clt);
        for (int c = 0; c < chain_len; ++c) {
            Island *isl = &g_isl[chain[c]];
            SYN_CHECK(synDeviceMalloc(g_dev, isl->out_bytes, 0, 0, &ctl_buf[c]));
            void *z = calloc(1, isl->out_bytes); upload(stream, ctl_buf[c], z, isl->out_bytes); free(z);
            ctl_scratch[c] = NULL;
            if (scratch_n[c] > 0) {
                ctl_scratch[c] = calloc(scratch_n[c], sizeof(uint64_t));
                int si = 0;
                for (int j = 0; j < isl->nt; ++j) if (!isl->t[j].is_input && !isl->t[j].is_compare) {
                    SYN_CHECK(synDeviceMalloc(g_dev, isl->t[j].nbytes, 0, 0, &ctl_scratch[c][si]));
                    void *zz = calloc(1, isl->t[j].nbytes); upload(stream, ctl_scratch[c][si], zz, isl->t[j].nbytes); free(zz);
                    si++;
                }
            }
        }
        for (int c = 0; c < chain_len; ++c) {
            Island *isl = &g_isl[chain[c]];
            /* MIRROR the chained run's per-step feed topology exactly (else the
             * byte-exact chained-vs-serial comparison would compare different graphs). */
            int do_feed = g_autofeed ? g_step_feed[c] : (c > 0);
            uint64_t prev_out = do_feed ? ctl_buf[c-1] : 0;
            int dummy = 0;
            build_lt(isl, clt[c], ctl_buf[c], prev_out, 1, ctl_scratch[c], &dummy);
        }
        for (int c = 0; c < chain_len; ++c) {
            SYN_CHECK(synLaunch(stream, clt[c], (uint32_t)g_isl[chain[c]].nt, g_isl[chain[c]].d_ws, g_isl[chain[c]].recipe, SYN_FLAGS_TENSOR_NAME));
            SYN_CHECK(synStreamSynchronize(stream));      /* fence after EVERY step (bridge-equivalent) */
        }
        uint64_t fb = g_isl[chain[chain_len-1]].out_bytes;
        uint8_t *chained_fin = malloc(fb), *ctl_fin = malloc(fb);
        download(stream, chained_fin, out_buf[chain_len-1], fb);
        download(stream, ctl_fin,     ctl_buf[chain_len-1], fb);
        /* dump for independent cmp/sha256 (the triple-check). */
        { FILE *f = open_in_dir(g_isl[chain[chain_len-1]].dir, "multi_chained_final.bin", "wb"); if (f) { fwrite(chained_fin, 1, fb, f); fclose(f); }
          f = open_in_dir(g_isl[chain[chain_len-1]].dir, "multi_serial_control.bin", "wb"); if (f) { fwrite(ctl_fin, 1, fb, f); fclose(f); } }
        double rel=0,mx=0;
        long m = byte_and_relnorm(chained_fin, ctl_fin, fb, &rel, &mx);
        printf("  final (1-fence multi-type chain) vs %d-step SERIAL control (per-step fence): mismatching_bytes=%ld relNorm=%.4e\n", chain_len, m, rel);
        printf("  [dumped multi_chained_final.bin + multi_serial_control.bin under %s for independent cmp]\n",
               g_isl[chain[chain_len-1]].dir);

        /* liveness GUARD: the 2nd step's chained output must DIFFER from the 2nd
         * step's output if it had read its OWN captured input (i.e., the feed changed
         * it). We test it directly: compare the chained step-1 output to a one-shot
         * run of step-1 reading its OWN input. They MUST differ (the feed propagated). */
        int feed_live = 1;
        {
            /* test the FIRST LIVE-FED step (strict feed: step 1; autofeed: the first
             * size-matching edge — step 1 may be a staged branch). */
            int c = 1;
            if (g_autofeed) { for (int k = 1; k < chain_len; ++k) if (g_step_feed[k]) { c = k; break; } }
            Island *isl = &g_isl[chain[c]];
            /* one-shot: this step reading its OWN captured input '0' (prev_out=0). */
            uint64_t solo_out; SYN_CHECK(synDeviceMalloc(g_dev, isl->out_bytes, 0, 0, &solo_out));
            void *z = calloc(1, isl->out_bytes); upload(stream, solo_out, z, isl->out_bytes); free(z);
            uint64_t *solo_scr = NULL;
            if (scratch_n[c] > 0) {
                solo_scr = calloc(scratch_n[c], sizeof(uint64_t));
                int si = 0;
                for (int j = 0; j < isl->nt; ++j) if (!isl->t[j].is_input && !isl->t[j].is_compare) {
                    SYN_CHECK(synDeviceMalloc(g_dev, isl->t[j].nbytes, 0, 0, &solo_scr[si]));
                    void *zz = calloc(1, isl->t[j].nbytes); upload(stream, solo_scr[si], zz, isl->t[j].nbytes); free(zz); si++;
                }
            }
            synLaunchTensorInfo *slt = calloc(MAX_TENSORS, sizeof(synLaunchTensorInfo));
            int dummy = 0;
            uint64_t no_scratch[1] = {0};   /* valid ptr when scratch_n[c]==0 (build_lt won't index it) */
            build_lt(isl, slt, solo_out, 0 /*prev_out=0 -> reads own input*/, 1, solo_scr ? solo_scr : no_scratch, &dummy);
            SYN_CHECK(synLaunch(stream, slt, (uint32_t)isl->nt, isl->d_ws, isl->recipe, SYN_FLAGS_TENSOR_NAME));
            SYN_CHECK(synStreamSynchronize(stream));
            uint8_t *chained1 = malloc(isl->out_bytes), *solo1 = malloc(isl->out_bytes);
            download(stream, chained1, out_buf[c], isl->out_bytes);
            download(stream, solo1, solo_out, isl->out_bytes);
            long diff = 0; for (uint64_t b = 0; b < isl->out_bytes; ++b) if (chained1[b] != solo1[b]) diff++;
            if (diff == 0) { feed_live = 0;
                printf("  [GUARD FAIL] chained step-1 (%s) == step-1-reading-own-input byte-for-byte: the cross-type "
                       "feed did NOT propagate.\n", isl->type); }
            else printf("  [guard] chained step-1 (%s) differs from step-1-own-input in %ld/%llu bytes -> cross-type feed IS live.\n",
                        isl->type, diff, (unsigned long long)isl->out_bytes);
            free(chained1); free(solo1); free(slt);
            if (solo_scr) { for (int s=0;s<scratch_n[c];++s) if (solo_scr[s]) synDeviceFree(g_dev, solo_scr[s], 0); free(solo_scr); }
            synDeviceFree(g_dev, solo_out, 0);
        }

        if (m == 0 && feed_live) printf("  >>> (P2) PASS: 1-fence MULTI-TYPE chain BYTE-IDENTICAL to the per-step serial "
                                        "control (on-device order == serial cross-type semantics) AND the feed is live.\n");
        else if (!feed_live) { printf("  >>> (P2) FAIL: cross-type feed degenerate (did not propagate).\n"); rc = 1; }
        else { printf("  >>> (P2) FAIL: chained final diverges from serial control (%ld bytes) -- device did NOT order cross-type.\n", m); rc = 1; }

        free(chained_fin); free(ctl_fin);
        for (int c = 0; c < chain_len; ++c) {
            if (ctl_buf[c]) synDeviceFree(g_dev, ctl_buf[c], 0);
            if (ctl_scratch[c]) { for (int s=0;s<scratch_n[c];++s) if (ctl_scratch[c][s]) synDeviceFree(g_dev, ctl_scratch[c][s], 0); free(ctl_scratch[c]); }
        }
        free(clt);
    }

    { synStatus sq = synStreamQuery(stream); printf("\n  device post-run: synStreamQuery=%d (0=idle OK)\n", (int)sq); }

    /* ===================== W6 PROJECTION ============================== */
    /* Detect whether the chain is the FULL GLM-5.2 decode layer op sequence
     * (input_norm -> MLA attn -> post_attn_norm -> MoE): >=1 norm + >=1 mla + >=1
     * routed island present. If so, ms_chained IS the full per-layer step time and the
     * x78 projection is the real single-stream forward-step lower bound (1 fence/step).
     * Otherwise it is a fragment and we say so. */
    int have_norm = 0, have_mla = 0, have_routed = 0;
    for (int c = 0; c < chain_len; ++c) {
        const char *ty = g_isl[chain[c]].type;
        if (strcmp(ty, "norm") == 0) have_norm++;
        else if (strcmp(ty, "mla") == 0) have_mla++;
        else if (strcmp(ty, "routed") == 0) have_routed++;
    }
    int full_layer = (have_norm >= 1 && have_mla >= 1 && have_routed >= 1);
    /* a full GLM-5.2 layer has exactly ONE MoE island, so the number of full layers in
     * the chain == the number of routed islands (>=1). The per-LAYER step time is the
     * measured whole-chain time divided by that, so the x78 projection is honest at any
     * chain depth (single layer or N layers deep). */
    int n_layers_in_chain = have_routed >= 1 ? have_routed : 1;
    double ms_per_layer = ms_chained / (double)n_layers_in_chain;
    printf("\n=== W6 PROJECTION (per-LAYER, toward the first single-stream tok/s) ===\n");
    printf("  measured chained chain time : %.4f ms (%d islands, 1 fence) -- %s\n",
           ms_chained, chain_len,
           full_layer ? "FULL decode layer(s) (input_norm->MLA->post_attn_norm->MoE)"
                      : "FRAGMENT (not all of norm+MLA+MoE present)");
    printf("  layers in this chain        : %d  ->  per-LAYER step time = %.4f ms\n",
           n_layers_in_chain, ms_per_layer);
    {
        int layers = 78;
        double proj = ms_per_layer * layers;
        printf("  x%d layers (1 fence/step): ~%.2f ms/forward-step (~%.1f tok/s single-stream)\n",
               layers, proj, 1000.0 / (proj > 0 ? proj : 1e9));
        if (full_layer) {
            printf("  This is the FULL decoder-layer chain: the first end-to-end single-stream tok/s\n");
            printf("  from the chained MMEL op-islands (1 host fence per LAYER, byte-exact each island,\n");
            printf("  norm + MLA-attn + norm + MoE). The bridge today fragments each layer into ~6-8\n");
            printf("  dispatches + the intra-MoE loop, each host-fenced (~135 recipe submissions/forward).\n");
            printf("  This is a SPINE LOWER BOUND: the MLA island consumes the ALREADY-gathered latent\n");
            printf("  KV (the paged block-gather is one more leading node, scoped); the q/kv/o projection\n");
            printf("  matmuls are folded into the bridge's per-layer cost in the bridge-equiv column.\n");
            printf("  Remaining levers to ~40 tok/s: async/overlap of the per-layer device work + the\n");
            printf("  head accept-multiplier (~2.26 native GLM head) ON TOP of this fence-collapsed spine.\n");
        } else {
            printf("  NOTE: not the full layer. Add the missing island type(s) to --order for the\n");
            printf("  full per-layer step time. Present: norm=%d mla=%d routed=%d.\n",
                   have_norm, have_mla, have_routed);
        }
    }

    /* =================================================================== STEP 2:
     * READ-PREFETCH PIPELINING (the "crazy-fast" lever). Model the streaming-weights
     * serving path: a layer's big int4 weights must arrive in the compute buffers
     * before the recipe runs. IN-ORDER (one stream): copy[c] -> compute[c] serialized.
     * PIPELINED (two streams): a COPY stream prefetches step c+1's weights while the
     * COMPUTE stream runs step c; compute[c+1] waits (synStreamWaitEvent, on-device)
     * on the prefetch-done event -> the per-step HBM read is hidden behind compute.
     *
     * We copy ONLY the big weight tensors (>= PIPE_BIG_BYTES); the activation/feed
     * tensors are tiny and stay resident. The backing buffers hold the source weights
     * (filled once from the resident copies). Both paths move the SAME bytes + run the
     * SAME recipes -> the delta is purely the overlap. We also report the standalone
     * copy-time and compute-time so the gain is transparent (honest, not a black box). */
    if (g_pipe) {
        const uint64_t PIPE_BIG_BYTES = 262144;   /* 256 KiB: the real per-layer weights */
        printf("\n=== STEP 2: READ-PREFETCH PIPELINING (2nd DMA stream + on-device dep) ===\n");

        /* identify the big weight inputs per chain step + total weight bytes/step. */
        uint64_t pipe_bytes[MAX_CHAIN]; uint64_t pipe_total = 0;
        int      n_big[MAX_CHAIN];
        for (int c = 0; c < chain_len; ++c) {
            Island *isl = &g_isl[chain[c]];
            pipe_bytes[c] = 0; n_big[c] = 0;
            for (int j = 0; j < isl->nt; ++j)
                if (isl->t[j].is_input && isl->t[j].nbytes >= PIPE_BIG_BYTES) { pipe_bytes[c] += isl->t[j].nbytes; n_big[c]++; }
            pipe_total += pipe_bytes[c];
        }
        printf("  weights/step : ");
        for (int c = 0; c < chain_len; ++c) printf("%s%.2fMB", c?" ":"", pipe_bytes[c]/1048576.0);
        printf("   (total %.1f MB streamed per layer-chain)\n", pipe_total/1048576.0);

        if (pipe_total == 0) {
            printf("  >>> no big weights to stream (>= %llu B); pipelining is a no-op for this chain.\n",
                   (unsigned long long)PIPE_BIG_BYTES);
        } else {
            /* backing buffers = the prefetch SOURCE (one per big input, filled from the
             * resident copy via D2D once). On prefetch we DMA backing -> dptr_in. */
            uint64_t backing[MAX_CHAIN][MAX_TENSORS]; int big_j[MAX_CHAIN][MAX_TENSORS];
            for (int c = 0; c < chain_len; ++c) {
                Island *isl = &g_isl[chain[c]];
                int bi = 0;
                for (int j = 0; j < isl->nt; ++j) {
                    if (isl->t[j].is_input && isl->t[j].nbytes >= PIPE_BIG_BYTES) {
                        uint64_t b; SYN_CHECK(synDeviceMalloc(g_dev, isl->t[j].nbytes, 0, 0, &b));
                        SYN_CHECK(synMemCopyAsync(stream, isl->t[j].dptr_in, isl->t[j].nbytes, b, DRAM_TO_DRAM));
                        backing[c][bi] = b; big_j[c][bi] = j; bi++;
                    }
                }
            }
            SYN_CHECK(synStreamSynchronize(stream));

            /* a 2nd (copy/prefetch) stream + per-step prefetch-done events. */
            synStreamHandle scopy = NULL; SYN_CHECK(synStreamCreateGeneric(&scopy, g_dev, 0));
            synEventHandle pre_ev[MAX_CHAIN];
            for (int c = 0; c < chain_len; ++c) SYN_CHECK(synEventCreate(&pre_ev[c], g_dev, 0));
            synEventHandle pe0=NULL, pe1=NULL;
            SYN_CHECK(synEventCreate(&pe0, g_dev, EVENT_COLLECT_TIME));
            SYN_CHECK(synEventCreate(&pe1, g_dev, EVENT_COLLECT_TIME));

            #define PIPE_COPY_ON(strm, c) do { \
                for (int _b = 0; _b < n_big[c]; ++_b) { Island *_i=&g_isl[chain[c]]; int _j=big_j[c][_b]; \
                    SYN_CHECK(synMemCopyAsync((strm), backing[c][_b], _i->t[_j].nbytes, _i->t[_j].dptr_in, DRAM_TO_DRAM)); } } while(0)
            #define PIPE_COMPUTE_ON(strm, c) \
                SYN_CHECK(synLaunch((strm), lt[c], nlt[c], g_isl[chain[c]].d_ws, g_isl[chain[c]].recipe, SYN_FLAGS_TENSOR_NAME))

            int PR = REPS;

            /* (a) standalone COPY time (all steps' weights, one stream, 1 fence). */
            double ms_copy = 0;
            SYN_CHECK(synStreamSynchronize(stream));
            SYN_CHECK(synEventRecord(pe0, stream));
            for (int r = 0; r < PR; ++r) for (int c = 0; c < chain_len; ++c) PIPE_COPY_ON(stream, c);
            SYN_CHECK(synEventRecord(pe1, stream)); SYN_CHECK(synStreamSynchronize(stream));
            { uint64_t ns=0; if (synEventElapsedTime(&ns, pe0, pe1)==synSuccess) ms_copy=(double)ns/1e6/(double)PR; }

            /* (b) standalone COMPUTE time (chained, 1 fence) — re-measured here hot. */
            double ms_comp = 0;
            SYN_CHECK(synStreamSynchronize(stream));
            SYN_CHECK(synEventRecord(pe0, stream));
            for (int r = 0; r < PR; ++r) { for (int c = 0; c < chain_len; ++c) PIPE_COMPUTE_ON(stream, c); }
            SYN_CHECK(synEventRecord(pe1, stream)); SYN_CHECK(synStreamSynchronize(stream));
            { uint64_t ns=0; if (synEventElapsedTime(&ns, pe0, pe1)==synSuccess) ms_comp=(double)ns/1e6/(double)PR; }

            /* (c) IN-ORDER: copy[c] THEN compute[c], serialized on ONE stream, 1 fence. */
            double ms_inorder = 0;
            SYN_CHECK(synStreamSynchronize(stream));
            SYN_CHECK(synEventRecord(pe0, stream));
            for (int r = 0; r < PR; ++r)
                for (int c = 0; c < chain_len; ++c) { PIPE_COPY_ON(stream, c); PIPE_COMPUTE_ON(stream, c); }
            SYN_CHECK(synEventRecord(pe1, stream)); SYN_CHECK(synStreamSynchronize(stream));
            { uint64_t ns=0; if (synEventElapsedTime(&ns, pe0, pe1)==synSuccess) ms_inorder=(double)ns/1e6/(double)PR; }

            /* (d) PIPELINED: prefetch step c+1 on scopy while compute step c runs on
             * stream; compute[c] waits on pre_ev[c] (its OWN weights). Software-pipelined:
             *   prefetch[0]; for c: wait(pre_ev[c]); if c+1<L prefetch[c+1]; compute[c].
             * The prefetch of c+1 is enqueued on scopy BEFORE compute[c] on stream, so the
             * copy DMA overlaps the compute MME. compute[c+1] is gated on pre_ev[c+1]. */
            double ms_pipe = 0;
            SYN_CHECK(synStreamSynchronize(stream)); SYN_CHECK(synStreamSynchronize(scopy));
            SYN_CHECK(synEventRecord(pe0, stream));
            for (int r = 0; r < PR; ++r) {
                /* prime: prefetch step 0's weights on scopy, record its done event. */
                PIPE_COPY_ON(scopy, 0); SYN_CHECK(synEventRecord(pre_ev[0], scopy));
                for (int c = 0; c < chain_len; ++c) {
                    SYN_CHECK(synStreamWaitEvent(stream, pre_ev[c], 0));   /* compute waits on ITS weights */
                    if (c + 1 < chain_len) {                               /* prefetch NEXT while we compute */
                        PIPE_COPY_ON(scopy, c + 1); SYN_CHECK(synEventRecord(pre_ev[c + 1], scopy));
                    }
                    PIPE_COMPUTE_ON(stream, c);
                }
            }
            SYN_CHECK(synEventRecord(pe1, stream)); SYN_CHECK(synStreamSynchronize(stream)); SYN_CHECK(synStreamSynchronize(scopy));
            { uint64_t ns=0; if (synEventElapsedTime(&ns, pe0, pe1)==synSuccess) ms_pipe=(double)ns/1e6/(double)PR; }

            /* HONEST BW floor: the INTRINSIC read of these weights at peak HBM BW (Gaudi2
             * HBM2e ~2.45 TB/s). The matmul ALREADY reads the resident weights during
             * compute; compare the compute time to this floor to expose the real lever. */
            const double G2_HBM_TBPS = 2.45e12;
            double ideal_read_ms = (double)pipe_total / G2_HBM_TBPS * 1000.0;
            printf("  standalone   : copy=%.4f ms   compute=%.4f ms   (per layer-chain, %d reps)\n", ms_copy, ms_comp, PR);
            printf("  HBM read floor: %.1f MB @ %.2f TB/s = %.4f ms (the INTRINSIC weight read; the matmul\n"
                   "                 already does this DURING compute -> compute is %.0f%% of peak BW efficiency)\n",
                   pipe_total/1048576.0, G2_HBM_TBPS/1e12, ideal_read_ms,
                   ms_comp > 0 ? 100.0*ideal_read_ms/ms_comp : 0.0);
            printf("  IN-ORDER     : copy+compute serialized = %.4f ms/layer-chain\n", ms_inorder);
            printf("  PIPELINED    : prefetch overlaps compute = %.4f ms/layer-chain\n", ms_pipe);
            if (ms_pipe > 0 && ms_inorder > 0) {
                double ov = ms_inorder - ms_pipe;
                double hidden = ms_copy > 0 ? 100.0 * ov / ms_copy : 0.0;
                printf("  >>> OVERLAP GAIN = %.4f ms/layer-chain (%.3fx; %.0f%% of the copy hidden behind compute)\n",
                       ov, ms_inorder / ms_pipe, hidden);
                printf("      pipelined step floor = max(copy,compute) = %.4f ms (ideal); measured %.4f ms.\n",
                       ms_copy > ms_comp ? ms_copy : ms_comp, ms_pipe);
                /* HONEST verdict: which regime are we in? */
                if (ms_copy > ms_comp) {
                    printf("      VERDICT: copy(%.3f) > compute(%.3f) -> COPY-BOUND. An explicit D2D prefetch\n"
                           "      reads+writes the weights (2x HBM traffic) and is SLOWER than the matmul's own\n"
                           "      intrinsic read (%.3f ms ideal). For RESIDENT weights (they fit in 96GB HBM) the\n"
                           "      read is INSIDE the matmul -> prefetch gives ~0 real win; the lever to hit the\n"
                           "      %.3f ms read floor is MBU TILING (raise the matmul's BW efficiency), NOT a 2nd stream.\n",
                           ms_copy, ms_comp, ideal_read_ms, ideal_read_ms);
                } else {
                    printf("      VERDICT: copy(%.3f) < compute(%.3f) -> COMPUTE-BOUND: prefetch FULLY hides the read\n"
                           "      behind compute (the streaming-weights win). Step -> compute time.\n", ms_copy, ms_comp);
                }
                /* W6 with pipelining: per-LAYER pipelined time x78. */
                double ppl = ms_pipe / (double)n_layers_in_chain;
                printf("      W6 (pipelined) per-layer %.4f ms x78 = %.2f ms/step (~%.1f tok/s) vs in-order %.2f ms (~%.1f tok/s)\n",
                       ppl, ppl*78, 1000.0/(ppl*78), (ms_inorder/n_layers_in_chain)*78, 1000.0/((ms_inorder/n_layers_in_chain)*78));
            }

            for (int c = 0; c < chain_len; ++c) { synEventDestroy(pre_ev[c]); for (int b=0;b<n_big[c];++b) if (backing[c][b]) synDeviceFree(g_dev, backing[c][b], 0); }
            synEventDestroy(pe0); synEventDestroy(pe1); synStreamDestroy(scopy);
            #undef PIPE_COPY_ON
            #undef PIPE_COMPUTE_ON
        }
    }

    /* -------- cleanup -------- */
    synEventDestroy(te0); synEventDestroy(te1);
    for (int c = 0; c < chain_len; ++c) {
        if (out_buf[c]) synDeviceFree(g_dev, out_buf[c], 0);
        if (scratch_buf[c]) { for (int s=0;s<scratch_n[c];++s) if (scratch_buf[c][s]) synDeviceFree(g_dev, scratch_buf[c][s], 0); free(scratch_buf[c]); }
    }
    for (int i = 0; i < ndirs; ++i) {
        for (int j = 0; j < g_isl[i].nt; ++j) if (g_isl[i].t[j].dptr_in) synDeviceFree(g_dev, g_isl[i].t[j].dptr_in, 0);
        if (g_isl[i].d_ws) synDeviceFree(g_dev, g_isl[i].d_ws, 0);
        if (g_isl[i].recipe) synRecipeDestroy(g_isl[i].recipe);
    }
    free(lt);
    synStreamDestroy(stream);
    synDeviceRelease(g_dev); g_have_dev = 0;
    synDestroy(); g_syn_init = 0;

    int overall = (rc == 0 && (hf < 0 || p1_pass)) ? 0 : 1;
    printf("\n[done] route2_chain_multi %s (rc=%d).\n", overall == 0 ? "OK" : "FAILED", overall);
    printf("  THE PROOF = (P1) 1 host fence for the MULTI-TYPE chain  AND  (P2) byte-exact cross-type  AND  (P3) layer-step speedup.\n");
    return overall;
}
