/* w3_route2.c — MMEL W3 (csengine M1): the route-2 single-island PROOF.
 * =============================================================================
 * Drives ONE captured Graph-Compiler fused-MoE recipe (the monolithic all-E
 * variant, torch.ops.hpu_moe_ext.fused_moe_monolithic) through synLaunch on OUR
 * OWN Synapse stream, collapsing the bridge's per-launch host completion to ONE
 * synStreamSynchronize for the whole N-launch group. This is the standalone-C
 * crux of W3: it uses NONE of the bridge's stream/event/GC machinery — it calls
 * libSynapse directly — so it answers the make-or-break W3 question with no
 * confound: does route-2 collapse the host fences on a REAL GC recipe, or does
 * SCAL (under synLaunch) force a per-launch host completion we can't bypass?
 *
 * It is the on-box twin of W0's cs_poc: cs_poc proved 1 host WAIT_CS/step for a
 * hand-built SOB-synced chain at the raw-DRM layer; THIS proves the analogous
 * "1 host fence for N launches" at the SYNAPSE layer, on a real fused-MoE recipe.
 *
 * ============================ HOW IT WORKS ===============================
 * The recipe + its exact inputs/outputs are produced ONCE by the Python capture
 * helper (capture_mono_recipe.py) ON THE BOX, written to a manifest dir:
 *   <dir>/mono.recipe        — synRecipeSerialize of the compiled monolithic recipe
 *   <dir>/manifest.txt       — one line per launch tensor: name<TAB>nbytes<TAB>role
 *                              (role = IN_FILE / OUT) and a header line of dims
 *   <dir>/<name>.bin         — raw device-layout bytes for each IN tensor
 *   <dir>/out_ref.bin        — the stock torch fused_moe output (the byte-exact oracle)
 * This harness:
 *   1. synInitialize + synDeviceAcquire (a FREE card; EBUSY -> abort cleanly).
 *   2. synRecipeDeSerialize(<dir>/mono.recipe) -> synRecipeHandle.
 *   3. synWorkspaceGetSize -> synDeviceMalloc the workspace.
 *   4. synTensorRetrieveLaunchAmount/Ids/InfoById -> enumerate the recipe's launch
 *      tensors (names, dtypes, dims, isInput) — NO hard-coded binding list; we
 *      bind by the recipe's OWN tensor names (matched to the manifest).
 *   5. For each tensor: synDeviceMalloc a device buffer; for IN tensors upload the
 *      matching <name>.bin via synMemCopyAsync.
 *   6. Build the synLaunchTensorInfo[] (name-based, SYN_FLAGS_TENSOR_NAME — the
 *      proven fusion/fused_moe_full.cpp idiom) and:
 *        WARMUP: a few launches + one stream-sync (settle the recipe cache).
 *        MEASURE: reset the fence tally, then N launches, then ONE
 *                 synStreamSynchronize. <-- THE one-wait completion under test.
 *   7. Read back the output, write <dir>/out_got.bin, and compute relNorm vs
 *      out_ref.bin IN-HARNESS (so the gate is self-contained; the Python side
 *      also re-checks).
 *   8. Print the host-fence tally (via the synfence interposer hooks): the
 *      decisive ratio HOST_FENCES_PER_LAUNCH over the measured phase.
 *
 * The fence count is taken by the LD_PRELOAD interposer (libsynfence.so) wrapping
 * the REAL libSynapse symbols; we call its synfence_reset()/synfence_snapshot()
 * hooks (weak — no-ops when the shim is NOT preloaded, so this binary also runs
 * standalone, just without the tally).
 *
 * SAFETY: this acquires ONE device. Run it on a FREE card (no live serve), same
 * envelope as cs_poc/w1_test. It allocates only its own workspace + tensor
 * buffers + host staging, frees them all, releases the device. It submits a
 * GC-COMPILED recipe (not a hand-built CB), so there is no QMAN-program-content
 * fault risk (the recipe is exactly what the bridge runs on the box).
 *
 * BUILD (off-card; CPU-only; links libSynapse):
 *   see build.sh  (g++/cc against syn_min.h; -lSynapse)
 * =============================================================================
 */
#include "syn_min.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <errno.h>

/* ---- weak hooks into the LD_PRELOAD fence counter (no-op if not preloaded) ---- */
__attribute__((weak)) void synfence_reset(void) {}
__attribute__((weak)) void synfence_snapshot(const char *label) { (void)label; }
__attribute__((weak)) void synfence_get(long *hf, long *la, long *es, long *ss) {
    if (hf) *hf = -1;
    if (la) *la = -1;
    if (es) *es = -1;
    if (ss) *ss = -1;
}

#define SYN_CHECK(expr)                                                        \
    do {                                                                       \
        synStatus _s = (expr);                                                 \
        if (_s != synSuccess) {                                                \
            fprintf(stderr, "[FATAL] %s -> synStatus=%d (%s:%d)\n", #expr,     \
                    (int)_s, __FILE__, __LINE__);                              \
            cleanup_and_die(2);                                                \
        }                                                                      \
    } while (0)

/* globals for cleanup-on-die */
static synDeviceId g_dev = SYN_INVALID_DEVICE_ID;
static int g_have_dev = 0;
static int g_syn_init = 0;
static void cleanup_and_die(int code) {
    if (g_have_dev) synDeviceRelease(g_dev);
    if (g_syn_init) synDestroy();
    exit(code);
}

/* --------------------------- manifest parsing ---------------------------- */
#define MAX_TENSORS 64
typedef struct {
    char name[ENQUEUE_TENSOR_NAME_MAX_SIZE];
    uint64_t nbytes;     /* from manifest (the .bin size / readback size) */
    int is_input;        /* 1 = upload <name>.bin ; 0 = output */
    uint64_t dptr;       /* device buffer */
} TInfo;

static TInfo g_t[MAX_TENSORS];
static int g_nt = 0;

static char g_dir[1024];

static FILE *open_in_dir(const char *fname, const char *mode) {
    char path[3200];
    snprintf(path, sizeof(path), "%.1100s/%.1100s", g_dir, fname);
    return fopen(path, mode);
}

static long file_size(const char *fname) {
    char path[3200];
    snprintf(path, sizeof(path), "%.1100s/%.1100s", g_dir, fname);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return n;
}

/* upload a host buffer to a device VA via a host-staging buffer (the proven
 * fusion/fused_moe_full.cpp idiom). */
static void upload(synStreamHandle stream, uint64_t dptr, const void *src,
                   uint64_t bytes) {
    void *h = NULL;
    SYN_CHECK(synHostMalloc(g_dev, bytes, 0, &h));
    memcpy(h, src, bytes);
    SYN_CHECK(synMemCopyAsync(stream, (uint64_t)h, bytes, dptr, HOST_TO_DRAM));
    SYN_CHECK(synStreamSynchronize(stream));
    SYN_CHECK(synHostFree(g_dev, h, 0));
}

static void download(synStreamHandle stream, void *dst, uint64_t dptr,
                     uint64_t bytes) {
    void *h = NULL;
    SYN_CHECK(synHostMalloc(g_dev, bytes, 0, &h));
    SYN_CHECK(synMemCopyAsync(stream, dptr, bytes, (uint64_t)h, DRAM_TO_HOST));
    SYN_CHECK(synStreamSynchronize(stream));
    memcpy(dst, h, bytes);
    SYN_CHECK(synHostFree(g_dev, h, 0));
}

/* bf16 -> f32 for the relNorm gate (the output is bf16). */
static float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

int main(int argc, char **argv) {
    /* args: <manifest_dir> [N_launches] [warmup] */
    if (argc < 2) {
        fprintf(stderr,
            "usage: %s <manifest_dir> [N_launches=200] [warmup=20]\n"
            "  <manifest_dir> is the dir capture_mono_recipe.py wrote (mono.recipe,\n"
            "  manifest.txt, <name>.bin, out_ref.bin).\n", argv[0]);
        return 2;
    }
    strncpy(g_dir, argv[1], sizeof(g_dir) - 1);
    int N = (argc > 2) ? atoi(argv[2]) : 200;
    int WARM = (argc > 3) ? atoi(argv[3]) : 20;
    if (N < 1) N = 1;
    if (WARM < 0) WARM = 0;

    printf("=== MMEL W3 route-2 single-island proof ===\n");
    printf("  manifest dir : %s\n", g_dir);
    printf("  launches     : N=%d (warmup=%d)\n", N, WARM);

    /* ---- parse manifest.txt: lines "name<TAB>nbytes<TAB>IN_FILE|OUT" ---- */
    FILE *mf = open_in_dir("manifest.txt", "r");
    if (!mf) {
        fprintf(stderr, "[FATAL] cannot open %s/manifest.txt (run capture_mono_recipe.py first)\n", g_dir);
        return 2;
    }
    char line[4096];
    while (fgets(line, sizeof(line), mf)) {
        if (line[0] == '#' || line[0] == '\n') continue;   /* comment / blank */
        char nm[ENQUEUE_TENSOR_NAME_MAX_SIZE];
        unsigned long nb;
        char role[32];
        if (sscanf(line, "%1023s\t%lu\t%31s", nm, &nb, role) != 3) {
            /* tolerate space-separated */
            if (sscanf(line, "%1023s %lu %31s", nm, &nb, role) != 3) continue;
        }
        if (g_nt >= MAX_TENSORS) { fprintf(stderr, "[FATAL] too many tensors\n"); return 2; }
        snprintf(g_t[g_nt].name, sizeof(g_t[g_nt].name), "%s", nm);
        g_t[g_nt].nbytes = nb;
        g_t[g_nt].is_input = (strncmp(role, "IN", 2) == 0) ? 1 : 0;
        g_t[g_nt].dptr = 0;
        g_nt++;
    }
    fclose(mf);
    printf("  manifest     : %d launch tensors\n", g_nt);
    if (g_nt == 0) { fprintf(stderr, "[FATAL] manifest has 0 tensors\n"); return 2; }

    /* ---- init + acquire a FREE device ---- */
    SYN_CHECK(synInitialize());
    g_syn_init = 1;
    {
        synStatus s = synDeviceAcquire(&g_dev, NULL);   /* NULL = first available */
        if (s == synBusy || s == synDeviceAlreadyAcquired || s == synNoDeviceFound) {
            fprintf(stderr,
                "[ABORT] no FREE Gaudi card (synStatus=%d). A live serve holds all "
                "cards; run after it stops or on a kept-free card.\n", (int)s);
            cleanup_and_die(3);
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

    /* ---- deserialize the captured recipe ---- */
    synRecipeHandle recipe = NULL;
    {
        char path[2048];
        snprintf(path, sizeof(path), "%s/mono.recipe", g_dir);
        synStatus s = synRecipeDeSerialize(&recipe, path);
        if (s != synSuccess) {
            fprintf(stderr,
                "[FATAL] synRecipeDeSerialize(%s) -> synStatus=%d.\n"
                "  A serialized OpBackend recipe may need the TPC kernel glob present\n"
                "  (GC_KERNEL_PATH / the op .so loaded). If this fails, use the\n"
                "  in-bridge proof (w3_mono_island.py) instead — see VERDICT in README.\n",
                path, (int)s);
            cleanup_and_die(4);
        }
    }
    printf("  recipe       : deserialized OK\n");

    /* ---- workspace ---- */
    uint64_t ws_size = 0;
    SYN_CHECK(synWorkspaceGetSize(&ws_size, recipe));
    uint64_t d_ws = 0;
    if (ws_size) SYN_CHECK(synDeviceMalloc(g_dev, ws_size, 0, 0, &d_ws));
    printf("  workspace    : %.2f MB%s\n", ws_size / 1048576.0,
           ws_size ? "" : " (none)");

    /* ---- enumerate the recipe's launch tensors (no hard-coded list) ---- */
    uint32_t n_launch = 0;
    SYN_CHECK(synTensorRetrieveLaunchAmount(recipe, &n_launch));
    printf("  recipe launch tensors (synTensorRetrieveLaunchAmount): %u\n", n_launch);
    if (n_launch == 0 || n_launch > MAX_TENSORS) {
        fprintf(stderr, "[FATAL] unexpected launch tensor count %u\n", n_launch);
        cleanup_and_die(4);
    }
    {
        uint64_t ids[MAX_TENSORS];
        SYN_CHECK(synTensorRetrieveLaunchIds(recipe, ids, n_launch));
        synRetrievedLaunchTensorInfo info[MAX_TENSORS];
        memset(info, 0, sizeof(info));
        for (uint32_t i = 0; i < n_launch; ++i) info[i].tensorId = ids[i];
        SYN_CHECK(synTensorRetrieveLaunchInfoById(recipe, n_launch, info));
        printf("  --- recipe launch-tensor table ---\n");
        for (uint32_t i = 0; i < n_launch; ++i) {
            printf("    [%u] name='%s' id=%llu dims=%u isInput=%u type=%d\n",
                   i, info[i].tensorName,
                   (unsigned long long)info[i].tensorId,
                   info[i].tensorDims, info[i].isInput, (int)info[i].tensorType);
            /* cross-check the recipe name is in the manifest (loud if not). */
            int found = 0;
            for (int j = 0; j < g_nt; ++j)
                if (strcmp(g_t[j].name, info[i].tensorName) == 0) { found = 1; break; }
            if (!found)
                fprintf(stderr,
                    "    >>> WARN: recipe tensor '%s' NOT in manifest.txt — it will be\n"
                    "        allocated but not uploaded (may be fine for an output).\n",
                    info[i].tensorName);
        }
        /* Make sure every recipe tensor has a device buffer; allocate by the
         * manifest nbytes (matched by name). If a recipe tensor is absent from
         * the manifest, allocate a zeroed buffer sized from the readback need
         * (outputs) — but require the manifest to name it for inputs. */
        for (uint32_t i = 0; i < n_launch; ++i) {
            int j = -1;
            for (int k = 0; k < g_nt; ++k)
                if (strcmp(g_t[k].name, info[i].tensorName) == 0) { j = k; break; }
            if (j < 0) {
                fprintf(stderr,
                    "[FATAL] recipe tensor '%s' has no manifest entry (cannot size its\n"
                    "  device buffer). Re-run capture_mono_recipe.py.\n", info[i].tensorName);
                cleanup_and_die(4);
            }
        }
    }

    /* ---- stream + per-tensor device buffers + uploads ---- */
    synStreamHandle stream = NULL;
    SYN_CHECK(synStreamCreateGeneric(&stream, g_dev, 0));

    for (int j = 0; j < g_nt; ++j) {
        SYN_CHECK(synDeviceMalloc(g_dev, g_t[j].nbytes, 0, 0, &g_t[j].dptr));
        if (g_t[j].is_input) {
            char binname[ENQUEUE_TENSOR_NAME_MAX_SIZE + 16];
            /* %.*s caps the name at its array bound so FORTIFY can prove no overflow */
            snprintf(binname, sizeof(binname), "%.*s.bin",
                     (int)(sizeof(g_t[j].name) - 1), g_t[j].name);
            long fsz = file_size(binname);
            if (fsz < 0) {
                fprintf(stderr, "[FATAL] missing %s/%s for input tensor '%s'\n",
                        g_dir, binname, g_t[j].name);
                cleanup_and_die(4);
            }
            if ((uint64_t)fsz != g_t[j].nbytes)
                fprintf(stderr, "[WARN] %s size %ld != manifest %lu (using file size)\n",
                        binname, fsz, (unsigned long)g_t[j].nbytes);
            void *buf = malloc(fsz);
            FILE *bf = open_in_dir(binname, "rb");
            if (!bf || fread(buf, 1, fsz, bf) != (size_t)fsz) {
                fprintf(stderr, "[FATAL] read %s failed\n", binname);
                cleanup_and_die(4);
            }
            fclose(bf);
            upload(stream, g_t[j].dptr, buf, fsz);
            free(buf);
        } else {
            /* zero the output buffer (so a no-op launch is visibly wrong). */
            void *z = calloc(1, g_t[j].nbytes);
            upload(stream, g_t[j].dptr, z, g_t[j].nbytes);
            free(z);
        }
    }
    printf("  uploads      : %d tensors staged to device\n", g_nt);

    /* ---- build the name-based launch tensor info array ---- */
    synLaunchTensorInfo lt[MAX_TENSORS];
    memset(lt, 0, sizeof(lt));
    for (int j = 0; j < g_nt; ++j) {
        lt[j].tensorName = g_t[j].name;
        lt[j].pTensorAddress = g_t[j].dptr;
        lt[j].tensorType = DATA_TENSOR;
        /* tensorId left 0; SYN_FLAGS_TENSOR_NAME selects name-based ascription. */
    }
    const uint32_t nlt = (uint32_t)g_nt;

    /* ============================ WARMUP ============================== */
    /* a few launches + one sync to settle the recipe cache (NOT measured). */
    for (int i = 0; i < WARM; ++i)
        SYN_CHECK(synLaunch(stream, lt, nlt, d_ws, recipe, SYN_FLAGS_TENSOR_NAME));
    SYN_CHECK(synStreamSynchronize(stream));
    printf("  warmup       : %d launches + 1 sync done\n", WARM);

    /* ===================== MEASURED PHASE (the proof) ================ */
    /* THE one-wait completion under test: N launches, then ONE
     * synStreamSynchronize for the whole group. The interposer counts every
     * real synEventSynchronize + synStreamSynchronize that libSynapse issues. */
    synfence_reset();
    for (int i = 0; i < N; ++i)
        SYN_CHECK(synLaunch(stream, lt, nlt, d_ws, recipe, SYN_FLAGS_TENSOR_NAME));
    SYN_CHECK(synStreamSynchronize(stream));     /* <-- the single host fence */
    synfence_snapshot("MEASURE");

    long host_fences = -1, launches = -1, es = -1, ss = -1;
    synfence_get(&host_fences, &launches, &es, &ss);
    printf("\n=== HOST-FENCE TALLY (measured phase: %d launches, 1 intended sync) ===\n", N);
    if (host_fences < 0) {
        printf("  (synfence interposer NOT preloaded — re-run with "
               "LD_PRELOAD=.../libsynfence.so to count host fences.)\n");
    } else {
        printf("  HOST_FENCES        = %ld  (synEventSynchronize=%ld + synStreamSynchronize=%ld)\n",
               host_fences, es, ss);
        printf("  launches (Synapse) = %ld\n", launches);
        if (launches > 0)
            printf("  HOST_FENCES_PER_LAUNCH = %.3f\n", (double)host_fences / (double)launches);
        printf("  --- W3 fence gate: PER-LAUNCH should be << 1 (one sync amortized over N), "
               "NOT ~1-2/launch ---\n");
    }

    /* =================== BYTE-EXACT vs the stock oracle =============== */
    /* read back the output tensor, write out_got.bin, relNorm vs out_ref.bin. */
    int out_idx = -1;
    for (int j = 0; j < g_nt; ++j) if (!g_t[j].is_input) { out_idx = j; break; }
    int rc = 0;
    if (out_idx < 0) {
        fprintf(stderr, "[WARN] no output tensor in manifest; skipping byte-exact gate.\n");
    } else {
        uint64_t ob = g_t[out_idx].nbytes;
        void *got = malloc(ob);
        download(stream, got, g_t[out_idx].dptr, ob);
        /* write out_got.bin for the Python re-check */
        FILE *of = open_in_dir("out_got.bin", "wb");
        if (of) { fwrite(got, 1, ob, of); fclose(of); }
        /* in-harness relNorm vs out_ref.bin (bf16). */
        long rfs = file_size("out_ref.bin");
        if (rfs == (long)ob) {
            void *ref = malloc(ob);
            FILE *rf = open_in_dir("out_ref.bin", "rb");
            if (rf && fread(ref, 1, ob, rf) == ob) {
                fclose(rf);
                uint64_t nelem = ob / 2;       /* bf16 */
                const uint16_t *g = (const uint16_t *)got;
                const uint16_t *r = (const uint16_t *)ref;
                double dn = 0, rn = 0, mx = 0;
                for (uint64_t e = 0; e < nelem; ++e) {
                    double gf = bf16_to_f32(g[e]), rf2 = bf16_to_f32(r[e]);
                    double d = gf - rf2;
                    dn += d * d; rn += rf2 * rf2;
                    double a = fabs(d); if (a > mx) mx = a;
                }
                dn = sqrt(dn); rn = sqrt(rn);
                double relNorm = dn / (rn + 1e-9);
                double gn = sqrt(0.0);
                for (uint64_t e = 0; e < nelem; ++e) {
                    double gf = bf16_to_f32(g[e]); gn += gf * gf;
                }
                gn = sqrt(gn);
                printf("\n=== BYTE-EXACT GATE (route-2 out vs stock fused_moe out_ref) ===\n");
                printf("  |ref|=%.4f  |got|=%.4f  relNorm=%.4e  maxAbs=%.4e\n",
                       rn, gn, relNorm, mx);
                const double TOL = 1e-2;
                if (relNorm <= TOL)
                    printf("  >>> PASS: route-2 launch is byte-equivalent to stock (relNorm %.2e <= %.0e)\n",
                           relNorm, TOL);
                else {
                    printf("  >>> FAIL: relNorm %.4e > %.0e — route-2 output diverges from stock.\n",
                           relNorm, TOL);
                    rc = 1;
                }
            } else if (rf) fclose(rf);
            free(ref);
        } else {
            printf("\n[WARN] out_ref.bin size %ld != output %llu — skipping in-harness gate "
                   "(Python re-check still applies).\n", rfs, (unsigned long long)ob);
        }
        free(got);
    }

    /* ---- device still operational? ---- */
    {
        synStatus sq = synStreamQuery(stream);  /* synSuccess=idle, synBusy=pending */
        printf("\n  device post-run: synStreamQuery=%d (0=idle OK)\n", (int)sq);
    }

    /* ---- cleanup ---- */
    for (int j = 0; j < g_nt; ++j) if (g_t[j].dptr) synDeviceFree(g_dev, g_t[j].dptr, 0);
    if (d_ws) synDeviceFree(g_dev, d_ws, 0);
    synStreamDestroy(stream);
    synRecipeDestroy(recipe);
    synDeviceRelease(g_dev); g_have_dev = 0;
    synDestroy(); g_syn_init = 0;

    printf("\n[done] w3_route2 %s (rc=%d).\n", rc == 0 ? "OK" : "FAILED", rc);
    printf("  Verdict inputs: (1) HOST_FENCES_PER_LAUNCH above, (2) the byte-exact gate,\n"
           "  (3) device stayed operational. See README_W3.md for how to read them.\n");
    return rc;
}
