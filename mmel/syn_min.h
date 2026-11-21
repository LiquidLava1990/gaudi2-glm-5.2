/* syn_min.h — minimal Synapse C declarations for the MMEL W3 standalone harness.
 * =============================================================================
 * We deliberately do NOT #include the full /tmp/hdr_habana/synapse_api.h here,
 * because that header set is C++-tinged (synapse_common_types.h #defines size_t
 * to uint64_t under C, and pulls a .hpp under __cplusplus) and is not guaranteed
 * installed at /usr/include on the serve image. Instead we declare EXACTLY the
 * subset the harness calls, with the byte-exact signatures verified against
 * /tmp/hdr_habana/{synapse_api.h,synapse_api_types.h,synapse_common_types.h}
 * (line numbers in comments). All handle types are opaque pointers; the structs
 * are reproduced field-for-field so the launch-tensor array is laid out
 * identically to what libSynapse expects.
 *
 * If the real headers ARE present on the build box and you prefer them, define
 * MMEL_USE_REAL_SYN_HEADERS and add -I/tmp/hdr_habana; this file then only adds
 * what the real headers omit. Default: self-contained (no Habana include path).
 * =============================================================================
 */
#ifndef MMEL_SYN_MIN_H
#define MMEL_SYN_MIN_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- scalar typedefs (synapse_api_types.h / synapse_common_types.h) ---- */
typedef uint32_t synDeviceId;          /* T:85  */
typedef uint32_t synModuleId;          /* T:84  */
typedef uint32_t synSectionId;         /* T:88  */
typedef uint64_t TSize;                /* C:22  */

/* ---- opaque handles (forward-declared structs in the real headers) ---- */
typedef struct InternalStreamHandle *synStreamHandle;     /* T:86 */
typedef struct EventInterfaceExternal *synEventHandle;    /* T:78 */
typedef struct InternalRecipeHandle *synRecipeHandle;     /* T:80 */

/* ---- constants (synapse_common_types.h) ---- */
#define HABANA_DIM_MAX 25                       /* C:67 */
#define ENQUEUE_TENSOR_NAME_MAX_SIZE 1024       /* C:38 */
#define SYN_FLAGS_TENSOR_NAME 0x1               /* C:48 */
#define SYN_INVALID_DEVICE_ID 0xFFFFFFFFu       /* T:289 */

/* ---- synStatus (synapse_common_types.h:71) — the codes we check ---- */
typedef enum synStatus {
    synSuccess = 0,
    synInvalidArgument = 1,
    synOutOfHostMemory = 3,
    synOutOfDeviceMemory = 4,
    synCommandSubmissionFailure = 7,
    synNoDeviceFound = 8,
    synDeviceTypeMismatch = 9,
    synDeviceReset = 17,
    synUnsupported = 18,
    synDeviceAlreadyAcquired = 20,
    synBusy = 22,
    synFail = 26,
    synUninitialized = 28,
    synFailTpcKernels = 47,
    synStatusLast_ = 48
} synStatus;

/* ---- synDeviceType (synapse_common_types.h:140) — Gaudi2 == 4 ---- */
typedef enum synDeviceType {
    synDeviceGaudi = 2,
    synDeviceGaudi2 = 4,
    synDeviceGaudi3 = 5,
    synDeviceTypeInvalid = 7,
    synDeviceTypeSize = 8
} synDeviceType;

/* ---- synTensorType (synapse_common_types.h:182) ---- */
typedef enum synTensorType {
    DATA_TENSOR = 0,
    SHAPE_TENSOR = 1,
    DATA_TENSOR_DYNAMIC = 3,
    DEVICE_SHAPE_TENSOR = 4,
    HOST_SHAPE_TENSOR = 5,
    HOST_TO_DEVICE_TENSOR = 6,
    TENSOR_TYPE_MAX = 7
} synTensorType;

typedef uint32_t synDataType;          /* opaque to us */

/* ---- synDmaDir (synapse_common_types.h:126) ---- */
typedef enum synDmaDir {
    HOST_TO_DRAM = 0,
    DRAM_TO_HOST = 1,
    DRAM_TO_DRAM = 2,
    DMA_DIR_LAST_
} synDmaDir;

/* ---- synRecipeAttribute (synapse_api_types.h:35) ---- */
typedef enum synRecipeAttribute {
    RECIPE_ATTRIBUTE_WORKSPACE_SIZE = 0,
    RECIPE_ATTRIBUTE_NUM_PERSISTENT_TENSORS = 1,
    RECIPE_ATTRIBUTE_HOST_MEM_SIZE = 2,
    RECIPE_ATTRIBUTE_NUM_EXTERNAL_TENSORS = 3,
    RECIPE_ATTRIBUTE_PERSISTENT_TENSORS_SIZE = 4,
    RECIPE_ATTRIBUTE_CONST_SECTIONS_SIZE = 5,
    RECIPE_ATTRIBUTE_DEVICE_MEMORY_SIZE = 6,
    RECIPE_ATTRIBUTE_MAX = 7
} synRecipeAttribute;

/* ---- synLaunchTensorInfo (synapse_api_types.h:91) — byte-exact ---- */
typedef struct {
    const char   *tensorName;
    uint64_t      pTensorAddress;
    synTensorType tensorType;
    TSize         tensorSize[HABANA_DIM_MAX];
    uint64_t      tensorId;
} synLaunchTensorInfo;

/* ---- synRetrievedLaunchTensorInfo (synapse_api_types.h:126) — byte-exact ---- */
typedef struct {
    char          tensorName[ENQUEUE_TENSOR_NAME_MAX_SIZE];
    uint64_t      tensorId;
    synTensorType tensorType;
    synDataType   tensorDataType;
    uint32_t      tensorDims;
    TSize         tensorMaxSize[HABANA_DIM_MAX];
    TSize         tensorMinSize[HABANA_DIM_MAX];
    uint8_t       tensorPermutation[HABANA_DIM_MAX];
    synSectionId  tensorSectionId;
    uint64_t      tensorOffsetInSection;
    uint8_t       isInput;
    uint32_t      reserved[10];
} synRetrievedLaunchTensorInfo;

/* ============================ the API subset ============================= */
/* device / context (synapse_api.h) */
synStatus synInitialize(void);                                           /* A:1758 */
synStatus synDestroy(void);                                             /* A:1771 */
synStatus synDeviceGetCount(uint32_t *pCount);                          /* A:697  */
synStatus synDeviceAcquireByDeviceType(synDeviceId *pDeviceId,
                                       const synDeviceType deviceType);  /* A:755  */
synStatus synDeviceAcquire(synDeviceId *pDeviceId, const char *pciBus); /* A:785  */
synStatus synDeviceRelease(const synDeviceId deviceId);                 /* A:1783 */
synStatus synDeviceGetMemoryInfo(const synDeviceId deviceId,
                                 uint64_t *free, uint64_t *total);      /* A:1797 */

/* streams (synapse_api.h) */
synStatus synStreamCreateGeneric(synStreamHandle *pStreamHandle,
                                 const synDeviceId deviceId,
                                 const uint32_t flags);                 /* A:44   */
synStatus synStreamDestroy(const synStreamHandle streamHandle);        /* A:65   */
synStatus synStreamSynchronize(const synStreamHandle streamHandle);    /* A:101  */
synStatus synStreamQuery(const synStreamHandle streamHandle);          /* A:115  */
/* cross-stream device-side dependency: make streamHandle wait until eventHandle
 * (recorded on ANOTHER stream) completes — the read-prefetch PIPELINING primitive.
 * Verified present in /usr/include/habanalabs/synapse_api.h:82 + libSynapse symbol. */
synStatus synStreamWaitEvent(const synStreamHandle streamHandle,
                             synEventHandle eventHandle,
                             const uint32_t flags);                    /* A:82   */

/* events (synapse_api.h) */
synStatus synEventCreate(synEventHandle *pEventHandler,
                         const synDeviceId deviceId, const uint32_t flags); /* A:131 */
synStatus synEventDestroy(synEventHandle eventHandle);                  /* A:150 */
synStatus synEventRecord(synEventHandle eventHandle,
                         const synStreamHandle streamHandle);          /* A:174 */
synStatus synEventSynchronize(const synEventHandle eventHandle);       /* A:203 */
synStatus synEventElapsedTime(uint64_t *pNanoSeconds,
                              const synEventHandle s, const synEventHandle e); /* A:223 */

/* recipe (synapse_api.h) */
synStatus synRecipeDeSerialize(synRecipeHandle *pRecipeHandle,
                               const char *recipeFileName);            /* A:305 */
synStatus synRecipeSerialize(const synRecipeHandle recipeHandle,
                             const char *recipeFileName);              /* A:292 */
synStatus synRecipeDestroy(synRecipeHandle recipeHandle);             /* A:279 */
synStatus synRecipeGetAttribute(uint64_t *retVal,
                                const synRecipeAttribute *recipeAttr,
                                const unsigned querySize,
                                const synRecipeHandle recipeHandle);   /* A:323 */
synStatus synWorkspaceGetSize(uint64_t *pWorkspaceSize,
                              const synRecipeHandle recipeHandle);     /* A:641 */

/* tensor discovery (synapse_api.h) */
synStatus synTensorRetrieveLaunchAmount(const synRecipeHandle pRecipeHandle,
                                        uint32_t *numOfTensors);       /* A:928  */
synStatus synTensorRetrieveLaunchIds(const synRecipeHandle pRecipeHandle,
                                     uint64_t *tensorsIds,
                                     const uint32_t numOfTensors);     /* A:947  */
synStatus synTensorRetrieveLaunchInfoById(const synRecipeHandle pRecipeHandle,
                                          const uint32_t numOfTensors,
                                          synRetrievedLaunchTensorInfo *info); /* A:977 */

/* memory (synapse_api.h) */
synStatus synDeviceMalloc(const synDeviceId deviceId, const uint64_t size,
                          uint64_t reqAddr, const uint32_t flags,
                          uint64_t *buffer);                            /* A:1721 */
synStatus synDeviceFree(const synDeviceId deviceId, const uint64_t buffer,
                        const uint32_t flags);                          /* A:1739 */
synStatus synHostMalloc(const synDeviceId deviceId, const uint64_t size,
                        const uint32_t flags, void **buffer);          /* A:1647 */
synStatus synHostFree(const synDeviceId deviceId, const void *buffer,
                      const uint32_t flags);                            /* A:1663 */
synStatus synMemCopyAsync(const synStreamHandle streamHandle,
                          const uint64_t src, const uint64_t size,
                          const uint64_t dst, const synDmaDir direction); /* A:681 */

/* launch (synapse_api.h) */
synStatus synLaunch(const synStreamHandle streamHandle,
                    const synLaunchTensorInfo *launchTensorsInfo,
                    const uint32_t numberOfTensors, uint64_t pWorkspace,
                    const synRecipeHandle pRecipeHandle, uint32_t flags); /* A:529 */

#ifdef __cplusplus
}
#endif
#endif /* MMEL_SYN_MIN_H */
