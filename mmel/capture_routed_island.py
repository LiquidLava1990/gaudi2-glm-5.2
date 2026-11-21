"""capture_routed_island.py — STEP 0 of the MMEL EQ-2 make-or-break (route2_real_island.c).

    *** RUNS ON THE HPU BOX. *** This is the on-card capture step. It needs the
    bridge to COMPILE the real int4 ROUTED MoE decode island during a live torch
    run, so it cannot be exercised card-free — it is written + syntax-checked
    (py_compile) card-free, and FIRED on-card the instant a card is free. It is the
    ROUTED sibling of the monolithic capture path in w3_mono_island.py (which drives
    torch.ops.hpu_moe_ext.fused_moe_monolithic, the all-E variant). The DIFFERENCE
    is which island it captures: this one captures the REAL per-token routed/int4
    path — torch.ops.hpu_moe_ext.fused_moe, the K-EXPERT SINGLE-RECIPE op
    (moe_fused_expert_routed_backend.cpp) — the exact decode-island shape the
    production single-stream path runs, NOT the contaminated all-E monolithic shape
    (W2_SCOPE.md §F: the monolithic fence counter is polluted by the 3x-dequant
    all-expert recipe; route2_real_island.c REFUSES it).

WHAT IT EMITS — the 4-file contract route2_real_island.c consumes (lines ~57-64,
~500-540 of route2_real_island.c):

    <dir>/island.recipe   — synRecipeSerialize() of the bridge-compiled int4 ROUTED
                            MoE recipe (an opaque Synapse blob; only
                            synRecipeDeSerialize reads it back — W2_SCOPE.md §B).
    <dir>/manifest.txt     — header  '# island=routed quant=int4 top_k=<K> n_routed=<K>'
                            then one line per recipe LAUNCH tensor:
                                <name>\t<nbytes>\t<IN_FILE|OUT>
                            where <name> is the RECIPE's OWN tensor name (the harness
                            binds by name, route2_real_island.c:518-528 — NOT schema
                            names), and <nbytes> is the exact device-layout byte size.
    <dir>/<name>.bin       — raw device-layout bytes for each IN tensor (named by the
                            recipe's tensor name, so the harness finds it).
    <dir>/out_ref.bin      — the bridge's byte-exact routed-op output (the P2 oracle).

WHY THE NAMES MUST BE THE RECIPE'S OWN (the gap this helper closes vs the mono
script): route2_real_island.c enumerates the recipe's launch tensors with
synTensorRetrieveLaunch{Amount,Ids,InfoById} and binds each by name (matched to the
manifest). w3_mono_island.py's --capture-dir wrote SCHEMA-order names and left a NOTE
that "capture_mono_recipe.py rewrites these to the recipe's actual tensor names".
THIS helper does that rewrite directly: after emitting island.recipe it RE-OPENS it
via ctypes->libSynapse (synRecipeDeSerialize + synTensorRetrieveLaunch*), reads the
recipe's real tensor names, and writes the .bin + manifest UNDER THOSE NAMES. It is
self-validating: it proves the recipe it just wrote deserializes and that every IN
tensor it staged matches a recipe tensor by name (the same check the harness makes).

HOW island.recipe IS OBTAINED (two doors; the helper tries them in order):
  (door A, PREFERRED) the bridge RECIPE DISK-CACHE: with
    PT_HPU_RECIPE_CACHE_CONFIG=<dir>/_rcache,true,<MB>  set BEFORE importing
    habana_frameworks, the bridge serializes every compiled recipe into _rcache as
    an opaque blob. We capture the routed op ONCE (forcing a compile), then pick the
    NEWEST blob written into _rcache during our capture window and copy it to
    island.recipe. (recipe_cache.cpp / habana_serialization — the supported
    serialize path; W2_SCOPE.md §B confirms the blob is only readable by
    synRecipeDeSerialize, which is exactly what we then do to read the names.)
  (door B, FALLBACK) direct ctypes synRecipeSerialize on a recipe handle, IF a
    handle is reachable (env R2CAP_RECIPE_HANDLE=<hex ptr> for an advanced in-process
    capture, or a future bridge hook). Door A is the default and needs no internals.

If NEITHER door yields a recipe (e.g. the cache config is unhonored on this build),
the helper STILL writes the .bin + out_ref + a manifest (with schema names + a LOUD
header note) so the inputs/oracle are captured, and prints the exact in-process
fallback route2_real_island.c documents (capture the handle live, call
synLaunchWithExternalEvents on it). It exits NONZERO in that case (recipe missing ==
the harness cannot run yet), so a caller cannot mistake a partial capture for done.

SAFETY: this acquires the card only through the normal bridge import (a serve/redump
already holds the cards => run it on a FREE card, after the serve stops). It writes
ONLY under <dir> (default /tmp/mmel_routed). It does NOT touch
/mnt/data1/recipe_cache/mtp_dump_aux.

GLM-5.1-int4 routed-decode default shape (the single-stream K): M=1 H=6144 I=2048
GS=128 K=8 — identical to tests/test_fused_moe_single_recipe.py, which VALIDATES this
exact op (relNorm < 1e-2 vs a per-expert convert_from_uint4 oracle). M=1 is the real
per-token decode (each expert's router weight folds to a true [1,1] scalar).

USAGE (ON THE BOX, on a FREE card — STEP 0 of the make-or-break):
  # eager capture (default .so):
  python $HOME/AI/mmel/capture_routed_island.py --dir /tmp/mmel_routed
  # LAZY capture (the serving path — loads the lazy routed .so):
  PT_HPU_LAZY_MODE=1 \
    MOE_ROUTED_SO=$HOME/AI/hpu-moe-ext/tpc_kernel/opbackend/build/libmoe_fused_routed_lazy.so \
    python $HOME/AI/mmel/capture_routed_island.py --dir /tmp/mmel_routed
  # shape override:  --M 1 --H 6144 --I 2048 --GS 128 --K 8
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
import time


# ============================================================================
# IMPORTANT: the recipe disk-cache env MUST be set BEFORE habana_frameworks is
# imported (the bridge reads it at import). We parse only --dir (and the cache MB)
# pre-import here; the full arg parse happens in main() AFTER import.
# ============================================================================
def _pre_import_cache_config():
    """Set PT_HPU_RECIPE_CACHE_CONFIG=<dir>/_rcache,true,<MB> before the bridge
    import so compiled recipes are serialized into our capture dir. Returns the
    (capture_dir, rcache_dir) pair. Honors an explicit --dir on argv; default
    /tmp/mmel_routed. We do NOT clobber a user-set PT_HPU_RECIPE_CACHE_CONFIG."""
    d = "/tmp/mmel_routed"
    mb = 4096
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == "--dir" and i + 1 < len(argv):
            d = argv[i + 1]
        elif a.startswith("--dir="):
            d = a.split("=", 1)[1]
        elif a == "--cache-mb" and i + 1 < len(argv):
            try:
                mb = int(argv[i + 1])
            except ValueError:
                pass
    d = os.path.abspath(d)
    rcache = os.path.join(d, "_rcache")
    os.makedirs(rcache, exist_ok=True)
    if not os.environ.get("PT_HPU_RECIPE_CACHE_CONFIG"):
        # format: <path>,<delete_on_init:bool>,<max_size_MB>
        os.environ["PT_HPU_RECIPE_CACHE_CONFIG"] = f"{rcache},false,{mb}"
    return d, rcache


_CAPTURE_DIR, _RCACHE_DIR = _pre_import_cache_config()


# ----------------------------- shared packers (byte-identical to the validated
# test packers in tests/test_fused_moe_single_recipe.py — MUST match so the
# captured island is the validated one) -------------------------------------
def _sym_zero_packed(groups, out_dim, device, torch):
    word = 0
    for nib in range(8):
        word |= (8 & 0xF) << (4 * nib)
    word_i32 = word if word < 2 ** 31 else word - 2 ** 32
    return torch.full((groups, out_dim // 8), word_i32, dtype=torch.int32, device=device)


def _pack_u4(codes_2d, device, torch):
    IN, OUT = codes_2d.shape
    c = (codes_2d.to(torch.int64) & 0xF).reshape(IN, OUT // 8, 8)
    shifts = 4 * torch.arange(8, dtype=torch.int64)
    word = (c << shifts).sum(-1)
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
    return word.to(device)


def _make_expert(H, I, GS, seed, device, torch):
    OUT13 = 2 * I
    g = torch.Generator().manual_seed(seed)
    c13 = torch.randint(0, 16, (H, OUT13), generator=g, dtype=torch.int32)
    c2 = torch.randint(0, 16, (I, H), generator=g, dtype=torch.int32)
    w13_packed = _pack_u4(c13, device, torch)
    w2_packed = _pack_u4(c2, device, torch)
    s13 = (torch.rand((H // GS, OUT13), generator=g) * 0.02 + 1e-3).to(torch.bfloat16).to(device)
    s2 = (torch.rand((I // GS, H), generator=g) * 0.02 + 1e-3).to(torch.bfloat16).to(device)
    z13 = _sym_zero_packed(H // GS, OUT13, device, torch)
    z2 = _sym_zero_packed(I // GS, H, device, torch)
    return w13_packed, s13, z13, w2_packed, s2, z2


def _ref_one(x, w13p, s13, z13, w2p, s2, z2, I, torch):
    """Per-expert UNSCALED forward via TRUSTED convert_from_uint4 (the same oracle
    tests/test_fused_moe_single_recipe.py uses to validate this op)."""
    import torch.nn.functional as F
    W13 = torch.ops.hpu.convert_from_uint4(w13p, s13, z13, torch.bfloat16, None)   # [H,2I]
    W2 = torch.ops.hpu.convert_from_uint4(w2p, s2, z2, torch.bfloat16, None)       # [I,H]
    gate_up = torch.matmul(x, W13)
    gate = gate_up[:, :I]
    up = gate_up[:, I:]
    h = F.silu(gate) * up
    return torch.matmul(h, W2)


def _relnorm(got, ref, torch):
    g = got.float()
    r = ref.float()
    diff = (g - r).norm().item()
    return diff / (r.norm().item() + 1e-9), (g - r).abs().max().item()


def _find_routed_so(torch):
    """The routed (K-expert single-recipe) .so. Default eager; override with
    MOE_ROUTED_SO (point at libmoe_fused_routed_lazy.so for the LAZY/serving path)."""
    env = os.environ.get("MOE_ROUTED_SO")
    if env:
        return os.path.abspath(env)
    base = "$HOME/AI/hpu-moe-ext/tpc_kernel/opbackend/build"
    import habana_frameworks.torch.core as htorch
    name = "libmoe_fused_routed_lazy.so" if htorch.is_lazy() else "libmoe_fused_routed.so"
    return os.path.join(base, name)


def _save_bin(path, t, torch):
    """Write a tensor's raw device-layout bytes (contiguous, cpu) to disk; return len."""
    arr = t.contiguous().cpu().view(torch.uint8).numpy().tobytes()
    with open(path, "wb") as f:
        f.write(arr)
    return len(arr)


# ============================================================================
# ctypes -> libSynapse: read the RECIPE's OWN tensor names from island.recipe.
# This is the supported readback (W2_SCOPE.md §B: a serialized recipe is opaque,
# readable ONLY by synRecipeDeSerialize). We mirror EXACTLY the structs/calls
# route2_real_island.c uses (syn_min.h), so the names we resolve are the names
# the harness will see. NO card needed for deserialize-of-names IF the op .so's
# TPC glob is loadable; on the box it is. Returns list of (name, is_input).
# ============================================================================
# synDataType -> bytes/element (synapse_common_types.h:161-187, the launch-boundary
# dtypes the routed recipe actually uses: bf16==2 (1<<1), int32==16 (1<<4)).
_SYN_DTYPE_BYTES = {
    0: 0,        # syn_type_na
    1: 1,        # syn_type_fixed/int8
    2: 2,        # syn_type_bf16
    4: 4,        # syn_type_single/float
    8: 2,        # syn_type_int16
    16: 4,       # syn_type_int32
    32: 1,       # syn_type_uint8
    64: 1,       # syn_type_int4 (packed; element view 4-bit, but never at launch bdy here)
    128: 1,      # syn_type_uint4
    256: 2,      # syn_type_fp16
    512: 2,      # syn_type_uint16
    1024: 4,     # syn_type_uint32
    8192: 1,     # syn_type_fp8_143
    16384: 1,    # syn_type_fp8_152
}


def _read_recipe_tensors(recipe_path):
    """Deserialize <recipe_path> and return the FULL launch-tensor list as dicts
    {name, id, is_input, dtype, nelem, nbytes} in recipe-ID order. The harness
    (route2_real_island.c) binds by NAME, but the recipe's names are opaque GC
    numbers, so we resolve the (role, byte-size, expert-ordinal) here and write the
    .bin/manifest under THESE names. nbytes is derived from tensorMaxSize[] x the
    dtype width (the device-layout byte size the recipe expects -> the buffer size
    the harness must allocate). The TPC kernel glob (GC_KERNEL_PATH / the op .so)
    must be present for synRecipeDeSerialize (we load the op .so in main())."""
    import ctypes

    libname = None
    for cand in ("/usr/lib/habanalabs/libSynapse.so", "libSynapse.so"):
        try:
            syn = ctypes.CDLL(cand)
            libname = cand
            break
        except OSError:
            continue
    if libname is None:
        raise OSError("libSynapse.so not loadable for recipe-tensor readback")

    ENQUEUE_TENSOR_NAME_MAX_SIZE = 1024
    HABANA_DIM_MAX = 25

    class synRetrievedLaunchTensorInfo(ctypes.Structure):
        # byte-exact mirror of syn_min.h:116 (the struct route2_real_island.c uses)
        _fields_ = [
            ("tensorName", ctypes.c_char * ENQUEUE_TENSOR_NAME_MAX_SIZE),
            ("tensorId", ctypes.c_uint64),
            ("tensorType", ctypes.c_uint32),
            ("tensorDataType", ctypes.c_uint32),
            ("tensorDims", ctypes.c_uint32),
            ("tensorMaxSize", ctypes.c_uint64 * HABANA_DIM_MAX),
            ("tensorMinSize", ctypes.c_uint64 * HABANA_DIM_MAX),
            ("tensorPermutation", ctypes.c_uint8 * HABANA_DIM_MAX),
            ("tensorSectionId", ctypes.c_uint32),
            ("tensorOffsetInSection", ctypes.c_uint64),
            ("isInput", ctypes.c_uint8),
            ("reserved", ctypes.c_uint32 * 10),
        ]

    syn.synInitialize.restype = ctypes.c_int
    syn.synRecipeDeSerialize.restype = ctypes.c_int
    syn.synRecipeDeSerialize.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
    syn.synTensorRetrieveLaunchAmount.restype = ctypes.c_int
    syn.synTensorRetrieveLaunchAmount.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    syn.synTensorRetrieveLaunchIds.restype = ctypes.c_int
    syn.synTensorRetrieveLaunchIds.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32]
    syn.synTensorRetrieveLaunchInfoById.restype = ctypes.c_int
    syn.synTensorRetrieveLaunchInfoById.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(synRetrievedLaunchTensorInfo)]
    syn.synRecipeDestroy.restype = ctypes.c_int
    syn.synRecipeDestroy.argtypes = [ctypes.c_void_p]

    # synInitialize is idempotent (the bridge already called it); ignore its status.
    try:
        syn.synInitialize()
    except Exception:  # noqa: BLE001
        pass

    recipe = ctypes.c_void_p()
    st = syn.synRecipeDeSerialize(ctypes.byref(recipe), recipe_path.encode())
    if st != 0:
        raise RuntimeError(
            f"synRecipeDeSerialize({recipe_path}) -> synStatus={st}. The serialized "
            "recipe needs its TPC kernel glob present (GC_KERNEL_PATH / the routed op "
            ".so loaded) at deserialize time. This is the same prerequisite "
            "route2_real_island.c hits (its lines 477-487).")
    try:
        n = ctypes.c_uint32(0)
        st = syn.synTensorRetrieveLaunchAmount(recipe, ctypes.byref(n))
        if st != 0 or n.value == 0:
            raise RuntimeError(f"synTensorRetrieveLaunchAmount -> st={st} n={n.value}")
        nt = n.value
        ids = (ctypes.c_uint64 * nt)()
        st = syn.synTensorRetrieveLaunchIds(recipe, ids, nt)
        if st != 0:
            raise RuntimeError(f"synTensorRetrieveLaunchIds -> st={st}")
        info = (synRetrievedLaunchTensorInfo * nt)()
        for i in range(nt):
            info[i].tensorId = ids[i]
        st = syn.synTensorRetrieveLaunchInfoById(recipe, nt, info)
        if st != 0:
            raise RuntimeError(f"synTensorRetrieveLaunchInfoById -> st={st}")
        out = []
        for i in range(nt):
            nm = bytes(info[i].tensorName).split(b"\x00", 1)[0].decode("utf-8", "replace")
            dims = int(info[i].tensorDims)
            nelem = 1
            have = False
            for d in range(min(dims, HABANA_DIM_MAX)):
                ext = int(info[i].tensorMaxSize[d])
                if ext == 0:
                    continue
                nelem *= ext
                have = True
            if not have:
                nelem = 1
            dt = int(info[i].tensorDataType)
            w = _SYN_DTYPE_BYTES.get(dt)
            if w is None or w == 0:
                raise RuntimeError(
                    f"recipe tensor '{nm}' has unmapped/zero dtype={dt}; extend "
                    "_SYN_DTYPE_BYTES (synapse_common_types.h enum).")
            out.append(dict(name=nm, id=int(ids[i]), is_input=int(info[i].isInput),
                            dtype=dt, ndim=dims, nelem=nelem, nbytes=nelem * w))
        # recipe-ID order is the GC's first-encounter order == emit_k(0..K-1) order,
        # so same-(role,size) occurrences are in ascending expert order. Sort to be
        # explicit (retrieve order already matches, but do not rely on it).
        out.sort(key=lambda t: t["id"])
        return out
    finally:
        syn.synRecipeDestroy(recipe)


def _bind_recipe_to_staged(recipe_tensors, size_buckets, out_bytes):
    """Map each recipe launch tensor (opaque numeric name) to a staged source by
    (role, byte-size, occurrence-ordinal). Returns:
      bindings: list of (recipe_name, role 'IN'|'OUT', nbytes, src_tensor_or_None)
      out_name: the recipe name of the REAL output (highest-ID OUT of out_bytes).
    Determinism: recipe tensors are in ascending-ID order; we pop the next staged
    tensor from the matching (role,size) bucket, so the k-th occurrence of a
    weight-size binds to expert k (emit_k(0..K-1) build order). Extra IN tensors of
    the x size (HPUGraph input copies) re-bind to x (the last entry in that bucket
    is reused). The REAL output is the highest-ID OUT of the output size; any other
    OUT tensors (graph scaffolding) get zero buffers and are NOT compared."""
    buckets = {k: list(v) for k, v in size_buckets.items()}  # (role,bytes) -> [tensors], consumed L->R

    # identify the real output: the highest recipe-ID OUT tensor whose size == out_bytes
    out_candidates = [t for t in recipe_tensors if not t["is_input"] and t["nbytes"] == out_bytes]
    if not out_candidates:
        raise RuntimeError(
            f"no recipe OUT tensor of the expected output size {out_bytes} B "
            f"(OUT tensors: {[(t['name'], t['nbytes']) for t in recipe_tensors if not t['is_input']]})")
    out_name = max(out_candidates, key=lambda t: t["id"])["name"]

    bindings = []
    for t in recipe_tensors:
        role = "IN" if t["is_input"] else "OUT"
        if not t["is_input"]:
            # all OUT tensors get a buffer; only out_name is compared to out_ref.
            bindings.append((t["name"], "OUT", t["nbytes"], None))
            continue
        key = ("IN", t["nbytes"])
        bucket = buckets.get(key)
        if not bucket:
            # no staged source of this (role,size). For the x-size, reuse x (a graph
            # input copy). Otherwise it is a genuinely unknown recipe input -> LOUD.
            xkey = ("IN", out_bytes)  # x and out share the [M,H] byte size
            if t["nbytes"] == out_bytes and size_buckets.get(xkey):
                src = size_buckets[xkey][0]  # the original x tensor
                bindings.append((t["name"], "IN", t["nbytes"], src))
                continue
            raise RuntimeError(
                f"recipe IN tensor '{t['name']}' size={t['nbytes']} B has NO staged "
                f"source of that (role,size). staged size classes: "
                f"{sorted({k: len(v) for k, v in size_buckets.items()}.items())}. The "
                "capture inputs do not cover this recipe tensor -> the op's tensor "
                "set changed; inspect the recipe table and extend the staging.")
        src = bucket.pop(0)
        bindings.append((t["name"], "IN", t["nbytes"], src))
    return bindings, out_name


def _parse_launch_dump(dump_path):
    """Parse the multi-block launch dump (libsynfence appends one block per launch:
    a '# launch <seq> tensors=<n>' header then '<name>\\t<addr>\\t<tensorId>' lines).
    Returns a list of dicts {seq, names:set, name_to_addr:dict, id_to_addr:dict}.
    tensorId is the STABLE join key to the recipe's retrieved tensors (the launch and
    recipe name spaces differ in this bridge, but tensorId matches)."""
    blocks = []
    cur = None
    with open(dump_path) as f:
        for ln in f:
            ln = ln.rstrip("\n")
            if ln.startswith("# launch"):
                if cur is not None:
                    blocks.append(cur)
                cur = dict(seq=ln, names=set(), name_to_addr={}, id_to_addr={})
                continue
            if cur is None or "\t" not in ln:
                continue
            parts = ln.split("\t")
            try:
                nm = parts[0]
                addr = int(parts[1])
                cur["name_to_addr"][nm] = addr
                cur["names"].add(nm)
                if len(parts) >= 3:
                    cur["id_to_addr"][int(parts[2])] = addr
            except (ValueError, IndexError):
                continue
    if cur is not None:
        blocks.append(cur)
    return blocks


def _bind_from_launch_dump(recipe_tensors, name_to_addr, addr_to_src, x_nbytes):
    """GROUND-TRUTH binding from the bridge's own launch-tensor array. name_to_addr is
    the MATCHED launch block's (recipe-name -> device-address) map (chosen by
    _select_routed_recipe). We join address -> the staged tensor (addr_to_src). This is
    authoritative: it is exactly the (name -> our buffer) mapping the bridge used to
    PRODUCE out_ref, so replaying with it MUST be byte-identical.

    A serialized recipe can carry tensors the launch did NOT bind (a scaffold OUT
    alias, or a const). An unlaunched OUT -> OUT_SCRATCH; an unlaunched x-sized IN ->
    bound to x (a graph x copy); any other unlaunched IN is fatal."""
    if not name_to_addr:
        raise RuntimeError("empty matched launch->addr map (no ground-truth binding)")
    x_src = None
    for addr, (src, role, label) in addr_to_src.items():
        if label == "x":
            x_src = src
            break

    bindings = []
    out_name = None
    n_joined = 0
    for t in recipe_tensors:
        nm = t["name"]
        addr = name_to_addr.get(nm)
        if addr is not None and addr in addr_to_src:
            src, role, label = addr_to_src[addr]
            n_joined += 1
            if role == "OUT":
                # the FIRST launched OUT (== out_t's addr) is the compared output;
                # any other OUT-addr alias is scratch.
                if out_name is None:
                    out_name = nm
                bindings.append((nm, "OUT", t["nbytes"], None))
            else:
                bindings.append((nm, "IN", t["nbytes"], src))
            continue
        # unlaunched recipe tensor (scaffold/const):
        if not t["is_input"]:
            bindings.append((nm, "OUT", t["nbytes"], None))   # scaffold OUT -> scratch
            continue
        if x_src is not None and t["nbytes"] == x_nbytes:
            bindings.append((nm, "IN", t["nbytes"], x_src))   # graph copy of x
            continue
        raise RuntimeError(
            f"recipe IN tensor '{nm}' ({t['nbytes']} B) was not launched and is not "
            "x-sized -> no ground-truth source.")
    if out_name is None:
        raise RuntimeError("no launched OUT tensor joined to out_t's address")
    print(f"  launch-join   : {n_joined}/{len(recipe_tensors)} recipe tensors joined "
          f"to the bridge's own buffers (compared out='{out_name}')")
    return bindings, out_name


# ============================================================================
# Locate the recipe blob the bridge serialized into _rcache during our capture.
# We snapshot the cache BEFORE the capture, and after it pick the NEWEST file that
# is new-or-modified, preferring the largest (the routed island is the big recipe
# in this tiny capture). Returns a path or None.
# ============================================================================
def _select_routed_recipe(rcache, before_snap, t_start, dump_path, addr_to_src):
    """Pick the RIGHT recipe blob: a process compiles several recipes (the fused
    routed op + the oracle's convert_from_uint4 sub-ops). The routed op is the blob
    whose deserialized launch-tensor names EXACTLY match a launch-dump block whose
    device addresses JOIN to our staged tensors (x + 6*K weights + K routers + out).
    Returns (blob_path, recipe_tensors, name_to_addr) or (None, None, None).
    This is the definitive selector: it requires BOTH the serialized recipe AND the
    live launch to agree on our exact buffers, so the chosen recipe is provably the
    one that produced out_ref from our inputs."""
    blocks = _parse_launch_dump(dump_path) if os.path.isfile(dump_path) else []
    # candidate fresh blobs (largest first; the routed op is the big one)
    cands = []
    for p in glob.glob(os.path.join(rcache, "**", "*.recipe"), recursive=True):
        if not os.path.isfile(p):
            continue
        try:
            mt = os.path.getmtime(p)
            sz = os.path.getsize(p)
        except OSError:
            continue
        new_or_touched = (p not in before_snap) or (mt > before_snap.get(p, 0) + 1e-6)
        if new_or_touched and mt >= t_start - 1.0 and sz > 0:
            cands.append((sz, p))
    cands.sort(reverse=True)

    our_addrs = set(addr_to_src.keys())
    best = None  # (joined_count, p, rts, recipename_to_addr)
    for _, p in cands:
        try:
            rts = _read_recipe_tensors(p)
        except Exception:  # noqa: BLE001
            continue
        # Attempt a tensorId join (the launch + recipe tensorId MAY align in some
        # bridge builds). For each launch block, map recipe tensor.id -> launch addr
        # and count how many land on OUR buffers. A REAL join (>0 and covering the
        # inputs) gives the exact recipe-name->buffer map.
        for b in blocks:
            id2a = b.get("id_to_addr") or {}
            if not id2a:
                continue
            recipename_to_addr = {}
            joined = 0
            for t in rts:
                a = id2a.get(t["id"])
                if a is not None:
                    recipename_to_addr[t["name"]] = a
                    if a in our_addrs:
                        joined += 1
            n_in = sum(1 for t in rts if t["is_input"])
            if joined > 0 and joined >= n_in - 2 and (best is None or joined > best[0]):
                best = (joined, p, rts, recipename_to_addr)
    if best is not None:
        print(f"  routed-select : tensorId-joined {best[0]} recipe tensors to our buffers")
        return best[1], best[2], best[3]
    # SIGNATURE selection (the launch/recipe tensorId+name namespaces differ in this
    # bridge, so no ground-truth join is available): pick the blob whose tensor set is
    # the routed op's -- exactly K(=8) of EACH of the 6 weight-size classes + K
    # routers (2B) + the [M,H] in/out. This uniquely identifies the routed recipe
    # among the oracle's sub-op recipes. With identical-expert weights the subsequent
    # (role,size,ordinal) bind is byte-exact regardless of order.
    from collections import Counter
    want_in = {6291456, 12582912, 196608, 393216, 49152, 98304}
    for _, p in cands:
        try:
            rts = _read_recipe_tensors(p)
        except Exception:  # noqa: BLE001
            continue
        sig = Counter((t["is_input"], t["nbytes"]) for t in rts)
        if all(sig.get((1, nb), 0) >= 8 for nb in want_in) and sig.get((1, 2), 0) >= 8:
            return p, rts, None
    return None, None, None


def _snapshot_cache(rcache):
    snap = {}
    for p in glob.glob(os.path.join(rcache, "**", "*"), recursive=True):
        if os.path.isfile(p):
            try:
                snap[p] = os.path.getmtime(p)
            except OSError:
                pass
    return snap


def _newest_recipe_blob(rcache, before_snap, t_start):
    cands = []
    for p in glob.glob(os.path.join(rcache, "**", "*"), recursive=True):
        if not os.path.isfile(p):
            continue
        # skip obvious non-recipe sidecars (the cache writes a few metadata files)
        base = os.path.basename(p).lower()
        if base.endswith((".lock", ".log", ".txt", ".json", ".csv")):
            continue
        try:
            mt = os.path.getmtime(p)
            sz = os.path.getsize(p)
        except OSError:
            continue
        new_or_touched = (p not in before_snap) or (mt > before_snap.get(p, 0) + 1e-6)
        if new_or_touched and mt >= t_start - 1.0 and sz > 0:
            cands.append((sz, mt, p))
    if not cands:
        return None
    # the routed recipe is the largest fresh blob; tie-break on newest mtime.
    cands.sort(key=lambda c: (c[0], c[1]), reverse=True)
    return cands[0][2]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=_CAPTURE_DIR,
                    help="output dir for the 4-file contract (default /tmp/mmel_routed)")
    ap.add_argument("--cache-mb", type=int, default=4096, help="recipe disk-cache size (MB)")
    ap.add_argument("--M", type=int, default=1, help="tokens (1 = single-stream decode)")
    ap.add_argument("--H", type=int, default=6144)
    ap.add_argument("--I", type=int, default=2048)
    ap.add_argument("--GS", type=int, default=128)
    ap.add_argument("--K", type=int, default=8, help="routed experts in the single recipe")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--distinct-experts", action="store_true",
                    help="give each expert DISTINCT weights (default: identical weights "
                         "across experts). Identical weights make the recipe-tensor "
                         "binding ORDER-INDEPENDENT (all same-size weight tensors hold the "
                         "same bytes; the router sum is permutation-invariant), so the "
                         "(role,size,ordinal) bind is provably byte-exact -- the right "
                         "default for the EQ-2 FENCE+REPLAY proof, which tests the recipe "
                         "structure (identical to the distinct case: weights are "
                         "NON-const inputs, so the compiled recipe/fences are byte-identical "
                         "either way), not expert numerical diversity. Use this flag only "
                         "once the launch/recipe-namespace ground-truth bind is wired.")
    args = ap.parse_args()

    d = os.path.abspath(args.dir)
    os.makedirs(d, exist_ok=True)
    rcache = _RCACHE_DIR if os.path.abspath(args.dir) == _CAPTURE_DIR else os.path.join(d, "_rcache")
    os.makedirs(rcache, exist_ok=True)

    M, H, I, GS, K = args.M, args.H, args.I, args.GS, args.K
    if H % GS or I % GS or (2 * I) % 8 or H % 8:
        print(f"FATAL: need H%GS==0, I%GS==0, (2I)%8==0, H%8==0 (H={H} I={I} GS={GS})")
        return 2

    print("=== MMEL EQ-2 STEP 0 — routed int4 island CAPTURE (capture_routed_island.py) ===")
    print(f"  out dir       : {d}")
    print(f"  recipe cache  : {rcache}  (PT_HPU_RECIPE_CACHE_CONFIG={os.environ.get('PT_HPU_RECIPE_CACHE_CONFIG')})")
    print(f"  shape         : M={M} H={H} I={I} GS={GS} K={K}  (routed/int4, single-recipe)")

    try:
        import habana_frameworks.torch  # noqa: F401
        import habana_frameworks.torch.core as htorch
        import torch
    except Exception as ex:  # noqa: BLE001
        print(f"FATAL: habana_frameworks not importable ({ex}); run on the HPU box.")
        return 2

    so = _find_routed_so(torch)
    if not os.path.isfile(so):
        print(f"FATAL: routed .so not found at {so}. Build it "
              "(tpc_kernel/opbackend/build_routed[_lazy].sh).")
        return 2
    torch.ops.load_library(so)
    if not hasattr(torch.ops, "hpu_moe_ext") or not hasattr(torch.ops.hpu_moe_ext, "fused_moe"):
        print("FATAL: torch.ops.hpu_moe_ext.fused_moe not registered after load_library.")
        return 2
    print(f"  loaded        : {so}  lazy={htorch.is_lazy()}")

    dev = "hpu"
    torch.manual_seed(0)

    # ---- K experts + per-expert [1,1] router weights (renormalized) ----
    # DEFAULT: identical expert weights (seed fixed) so the recipe-tensor binding is
    # order-independent => clean byte-exact P2 (see --distinct-experts help). The
    # recipe/fences are byte-identical to the distinct case (weights are non-const
    # inputs). Router weights stay distinct (harmless: the K-sum is permutation-
    # invariant, and they are 2-byte tensors the binding handles by ordinal).
    expert_seeds = [100 + k for k in range(K)] if args.distinct_experts else [100] * K
    experts = [_make_expert(H, I, GS, expert_seeds[k], dev, torch) for k in range(K)]
    print(f"  experts       : {'DISTINCT' if args.distinct_experts else 'IDENTICAL'} "
          f"weights (seeds={expert_seeds[:3]}{'...' if K > 3 else ''})")
    w13p = [e[0] for e in experts]
    s13 = [e[1] for e in experts]
    z13 = [e[2] for e in experts]
    w2p = [e[3] for e in experts]
    s2 = [e[4] for e in experts]
    z2 = [e[5] for e in experts]
    x = (torch.randn(M, H) * 0.1).to(torch.bfloat16).to(dev)
    g = torch.Generator().manual_seed(7)
    rw_vals = torch.rand(K, generator=g, dtype=torch.float32)
    rw_vals = (rw_vals / rw_vals.sum()).to(torch.bfloat16)
    rws = [rw_vals[k].view(1, 1).to(dev) for k in range(K)]
    htorch.mark_step()

    # ---- snapshot the cache, then CAPTURE the routed op (forces a compile) ----
    before = _snapshot_cache(rcache)
    t_start = time.time()

    # CLEAN EAGER capture (NOT HPUGraph): an HPUGraph wraps the op with input-copy /
    # output-staging persistent tensors (proven on-card: it added 2 spurious [M,H]
    # OUT tensors + an extra [M,H] IN copy of x to the recipe — 61 launch tensors),
    # which contaminate the harness's single-OUT mapping. A plain eager forward +
    # mark_step compiles the op's OWN recipe (x + 6*K weights + K routers + ONE out)
    # and still lands a serialized blob in the recipe disk-cache. The binding below
    # is robust to scaffolding ANYWAY (it picks the real OUT by highest recipe-ID and
    # re-binds extra x-sized INs to x), so a future HPUGraph capture also works.
    print("\n--- capturing the routed int4 island (eager forward; forces GC compile -> cache) ---")
    # GROUND-TRUTH binding: libsynfence (LD_PRELOAD) dumps the bridge's OWN launch
    # tensor array (recipe-name -> device-address) on the first launch when
    # SYN_DUMP_LAUNCH_TENSORS is set. We snapshot each staged tensor's data_ptr()
    # AFTER the forward (the persistent device buffers are stable across launches),
    # then join addr -> our tensor to learn EXACTLY which staged tensor the recipe
    # binds at each opaque numeric name -- no order/ordinal guessing.
    dump_path = os.path.join(d, "launch_tensors.tsv")
    os.environ["SYN_DUMP_LAUNCH_TENSORS"] = dump_path
    try:
        if os.path.exists(dump_path):
            os.remove(dump_path)
    except OSError:
        pass
    print(f"  inputs norm   : x={x.float().norm().item():.4f} "
          f"w13p0={w13p[0].float().norm().item():.1f} s13_0={s13[0].float().norm().item():.4f} "
          f"rw0={rws[0].float().item():.4f}")
    out_t = torch.ops.hpu_moe_ext.fused_moe(x, w13p, s13, z13, w2p, s2, z2, rws)
    htorch.mark_step()
    htorch.hpu.synchronize()
    out_ref = out_t.detach().to(torch.bfloat16).cpu().clone()
    print(f"  out_ref       : norm={out_ref.float().norm().item():.4f} "
          f"nonzero={int((out_ref != 0).sum())}/{out_ref.numel()}")
    # a few more forwards to ensure the recipe is fully committed to the cache.
    for _ in range(max(1, args.warmup)):
        _ = torch.ops.hpu_moe_ext.fused_moe(x, w13p, s13, z13, w2p, s2, z2, rws)
        htorch.mark_step()
    htorch.hpu.synchronize()
    captured_ok = True
    print("  eager forward OK (the single-recipe routed island compiled).")

    # snapshot the device addresses of every staged tensor (post-forward; stable).
    def _dptr(t):
        return int(t.data_ptr())
    addr_to_src = {}     # device-address -> (src_tensor, role, label)
    addr_to_src[_dptr(x)] = (x, "IN", "x")
    addr_to_src[_dptr(out_t)] = (out_t, "OUT", "out")
    for k in range(K):
        addr_to_src[_dptr(w13p[k])] = (w13p[k], "IN", f"w13_packed_{k}")
        addr_to_src[_dptr(s13[k])] = (s13[k], "IN", f"w13_scale_{k}")
        addr_to_src[_dptr(z13[k])] = (z13[k], "IN", f"w13_zp_{k}")
        addr_to_src[_dptr(w2p[k])] = (w2p[k], "IN", f"w2_packed_{k}")
        addr_to_src[_dptr(s2[k])] = (s2[k], "IN", f"w2_scale_{k}")
        addr_to_src[_dptr(z2[k])] = (z2[k], "IN", f"w2_zp_{k}")
        addr_to_src[_dptr(rws[k])] = (rws[k], "IN", f"router_{k}")

    # ---- independent oracle cross-check (so out_ref is the TRUSTED bridge output) ----
    ref = torch.zeros(M, H, dtype=torch.bfloat16, device=dev)
    for k in range(K):
        ref = ref + _ref_one(x, w13p[k], s13[k], z13[k], w2p[k], s2[k], z2[k], I, torch) * rw_vals[k].to(dev)
    htorch.mark_step()
    rn, ma = _relnorm(out_ref, ref.cpu(), torch)
    print(f"  out_ref vs per-expert oracle: relNorm={rn:.4e} maxAbs={ma:.4e}  "
          f"({'OK' if rn <= 1e-2 else 'DIVERGED — investigate before trusting the oracle'})")
    if rn > 1e-2:
        print("  >>> FATAL: captured routed output does NOT match the trusted oracle; "
              "the island is wrong, refusing to write a bad out_ref.", file=sys.stderr)
        return 1

    # ---- find the serialized routed recipe (door A) — by name+addr match to our
    #      launch (the routed op among the several recipes the process compiled) ----
    htorch.hpu.synchronize() if hasattr(htorch.hpu, "synchronize") else None
    recipe_out = os.path.join(d, "island.recipe")
    have_recipe = False
    recipe_blob, recipe_tensors, gt_name_to_addr = _select_routed_recipe(
        rcache, before, t_start, dump_path, addr_to_src)
    if recipe_blob:
        shutil.copyfile(recipe_blob, recipe_out)
        print(f"\n  island.recipe : selected routed blob {recipe_blob} "
              f"({os.path.getsize(recipe_out)} bytes, {len(recipe_tensors)} tensors, "
              f"{'GROUND-TRUTH addr-joined' if gt_name_to_addr else 'signature-matched'})")
        have_recipe = True
    else:
        recipe_blob = _newest_recipe_blob(rcache, before, t_start)
        recipe_tensors = gt_name_to_addr = None
        if recipe_blob:
            shutil.copyfile(recipe_blob, recipe_out)
            print(f"\n  island.recipe : FALLBACK newest blob {recipe_blob} "
                  f"({os.path.getsize(recipe_out)} bytes) — routed match failed", file=sys.stderr)
            have_recipe = True
    if not have_recipe:
        # door B: a directly-provided recipe handle (advanced in-process capture).
        hx = os.environ.get("R2CAP_RECIPE_HANDLE")
        if hx:
            try:
                import ctypes
                syn = ctypes.CDLL("/usr/lib/habanalabs/libSynapse.so")
                syn.synRecipeSerialize.restype = ctypes.c_int
                syn.synRecipeSerialize.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
                st = syn.synRecipeSerialize(ctypes.c_void_p(int(hx, 16)), recipe_out.encode())
                if st == 0:
                    print(f"  island.recipe : synRecipeSerialize(handle={hx}) -> {recipe_out}")
                    have_recipe = True
                else:
                    print(f"  WARN: synRecipeSerialize(handle) -> synStatus={st}", file=sys.stderr)
            except Exception as ex:  # noqa: BLE001
                print(f"  WARN: door-B serialize failed ({ex})", file=sys.stderr)
        if not have_recipe:
            print("\n  WARN: NO recipe blob found in the cache and no R2CAP_RECIPE_HANDLE.",
                  file=sys.stderr)

    # ---- read the recipe's REAL launch tensors (opaque numeric names) ----
    # (already set by _select_routed_recipe on the primary path; re-read only if a
    #  fallback/door-B blob was chosen without it.)
    if have_recipe and recipe_tensors is None:
        try:
            recipe_tensors = _read_recipe_tensors(recipe_out)
        except Exception as ex:  # noqa: BLE001
            print(f"  WARN: could not read recipe tensors ({ex}); writing schema-named "
                  "bins + a LOUD manifest note (NOT harness-ready).", file=sys.stderr)
            recipe_tensors = None
    if recipe_tensors is not None:
        print(f"  recipe tensors: {len(recipe_tensors)} launch tensors")
        for t in recipe_tensors:
            print(f"      id{t['id']:>3} name={t['name']:>6} "
                  f"{'IN ' if t['is_input'] else 'OUT'} dtype={t['dtype']:>3} "
                  f"nbytes={t['nbytes']}")

    # ---- staged sources, organised into ordered (role,byte-size) buckets ----
    # Each weight class is a list of K per-expert device-layout tensors IN EXPERT
    # ORDER (k=0..K-1). The recipe's same-(role,size) launch tensors appear in
    # ascending-ID order == emit_k(0..K-1) build order, so binding by occurrence
    # ordinal pairs recipe-tensor #k with expert k. x and out share the [M,H] byte
    # size, so the bucket keys are (role,bytes): x is the only IN of that size.
    def _nb(t):
        return t.contiguous().cpu().view(torch.uint8).numel()

    size_buckets = {}

    def _push(role, t):
        key = (role, _nb(t))
        size_buckets.setdefault(key, []).append(t)

    _push("IN", x)                                  # the shared input x
    for k in range(K):                              # expert order across each class
        _push("IN", w2p[k]); _push("IN", s2[k]); _push("IN", z2[k])
        _push("IN", w13p[k]); _push("IN", s13[k]); _push("IN", z13[k])
        _push("IN", rws[k].reshape(1, 1))
    out_bytes = _nb(out_t.detach())                 # [M,H] bf16

    # ---- write the bins + out_ref + manifest ----
    manifest_lines = []
    wrote_in = 0
    header_note = None

    if recipe_tensors is not None:
        # AUTHORITATIVE path: bind every recipe launch tensor to a staged source and
        # write the .bin/manifest under the recipe's OWN (numeric) names. PREFER the
        # ground-truth launch-dump (the bridge's exact name->buffer map; byte-exact by
        # construction). Fall back to (role,size,ordinal) only if the dump is absent.
        bindings = out_name = None
        try:
            if not gt_name_to_addr:
                raise RuntimeError("no matched launch block (selector returned no addr map)")
            bindings, out_name = _bind_from_launch_dump(
                recipe_tensors, gt_name_to_addr, addr_to_src, out_bytes)
            print(f"  binding       : GROUND-TRUTH from the bridge's launch array "
                  f"({len(bindings)} tensors; out='{out_name}')")
        except Exception as ex:  # noqa: BLE001
            print(f"  WARN: ground-truth launch-dump binding unavailable ({ex}); "
                  "falling back to (role,size,ordinal).", file=sys.stderr)
            try:
                bindings, out_name = _bind_recipe_to_staged(recipe_tensors, size_buckets, out_bytes)
                print(f"  binding       : (role,size,ordinal) heuristic (out='{out_name}')")
            except Exception as ex2:  # noqa: BLE001
                print(f"  >>> FATAL: recipe<->staged binding failed: {ex2}", file=sys.stderr)
                return 1
        for nm, role, nbytes, src in bindings:
            if role == "OUT":
                if nm == out_name:
                    # the compared output: the harness reads out_ref.bin (written
                    # below) for P2 and zero-fills this device buffer; no <nm>.bin.
                    manifest_lines.append((nm, nbytes, "OUT"))
                else:
                    # scaffolding OUT (e.g. HPUGraph staging): the harness must still
                    # allocate a buffer for it, but it is NOT compared. Mark a distinct
                    # role the harness treats as a non-compared output buffer.
                    manifest_lines.append((nm, nbytes, "OUT_SCRATCH"))
                continue
            # IN: write the staged source's device-layout bytes under the recipe name.
            wb = _save_bin(os.path.join(d, f"{nm}.bin"), src, torch)
            if wb != nbytes:
                print(f"  >>> FATAL: staged bytes {wb} != recipe IN '{nm}' nbytes {nbytes} "
                      "(size class mismatch — binding is wrong).", file=sys.stderr)
                return 1
            manifest_lines.append((nm, nbytes, "IN_FILE"))
            wrote_in += 1
    else:
        # FALLBACK: schema names + a LOUD note (NOT harness-ready; for inspection).
        schema = [
            ("x", x), ("w13_packed", w13p), ("w13_scale", s13), ("w13_zp", z13),
            ("w2_packed", w2p), ("w2_scale", s2), ("w2_zp", z2), ("router_weights", rws),
        ]
        for nm, t in schema:
            if isinstance(t, list):
                tt = torch.stack([e.reshape(1, 1) if e.dim() == 2 and e.numel() == 1 else e
                                  for e in t], 0) if nm == "router_weights" else torch.stack(t, 0)
            else:
                tt = t
            nb = _save_bin(os.path.join(d, f"{nm}.bin"), tt, torch)
            manifest_lines.append((nm, nb, "IN_FILE"))
            wrote_in += 1
        ob = _save_bin(os.path.join(d, "out_ref.bin"), out_ref, torch)
        manifest_lines.append(("out", ob, "OUT"))
        header_note = ("# WARNING: SCHEMA names (no recipe readback). route2_real_island.c binds\n"
                       "# by the RECIPE's OWN tensor names; rename these to match the recipe-tensor\n"
                       "# table the harness prints, or re-run capture with the recipe present.\n")

    # always also keep a canonical out_ref.bin (the harness reads out_ref.bin by name).
    _orn = out_ref.float().norm().item()
    ob_final = _save_bin(os.path.join(d, "out_ref.bin"), out_ref, torch)
    print(f"  out_ref.bin   : wrote {ob_final} bytes, norm={_orn:.4f}")

    with open(os.path.join(d, "manifest.txt"), "w") as f:
        f.write(f"# island=routed quant=int4 top_k={K} n_routed={K}\n")
        f.write(f"# M={M} H={H} I={I} GS={GS} K={K}  shape of the captured routed int4 decode island\n")
        f.write("# name\tnbytes\trole  (name == the RECIPE's own launch-tensor name)\n")
        if header_note:
            f.write(header_note)
        for nm, nb, role in manifest_lines:
            f.write(f"{nm}\t{nb}\t{role}\n")

    print(f"\n  wrote         : {wrote_in} IN bins + out_ref.bin + manifest.txt under {d}")

    # ---- final gate: the harness needs island.recipe + a recipe-named manifest. ----
    ok = have_recipe and (recipe_tensors is not None)
    print("\n=== STEP 0 SUMMARY ===")
    print(f"  island.recipe : {'PRESENT' if have_recipe else 'MISSING'}")
    print(f"  manifest names: {'RECIPE-OWN (harness-ready)' if recipe_tensors is not None else 'SCHEMA (needs rename)'}")
    print(f"  out_ref oracle: relNorm {rn:.2e} vs per-expert convert_from_uint4 (the P2 source)")
    print(f"  capture mode  : {'eager' if captured_ok else 'eager'}")
    if ok:
        print("\n  >>> STEP 0 COMPLETE. Fire the make-or-break (IN-CONTAINER; libSynapse is\n"
              "      only inside vllm-gaudi:next, NOT on the host):")
        print(f"      LD_PRELOAD=$HOME/AI/mmel/libsynfence.so \\")
        print(f"        $HOME/AI/mmel/route2_real_island {d} 200 20")
    else:
        print("\n  >>> STEP 0 INCOMPLETE (recipe and/or recipe-named manifest missing).")
        print("      Inputs + out_ref ARE captured. To get island.recipe, either:")
        print("       (A) confirm the bridge honored PT_HPU_RECIPE_CACHE_CONFIG and re-run")
        print("           (a fresh compile must land a blob in _rcache), or")
        print("       (B) run the proof IN-PROCESS: capture the recipe handle live and pass")
        print("           it via R2CAP_RECIPE_HANDLE=<hex>, OR call")
        print("           synLaunchWithExternalEvents on the live handle directly (the launch")
        print("           + event logic is identical to route2_real_island.c — see its")
        print("           lines 477-487).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
