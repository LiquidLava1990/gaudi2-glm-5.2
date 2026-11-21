"""capture_norm_island.py — 2nd ISLAND TYPE for the MMEL chain (RMSNorm island).

    *** RUNS ON THE HPU BOX, IN-CONTAINER. *** The 2nd-type sibling of
    capture_routed_island.py. That helper captures the int4-routed MoE GC island
    (torch.ops.hpu_moe_ext.fused_moe). THIS one captures the OTHER op in a real
    GLM-5.2 decode layer's op sequence (input_norm -> MLA attn -> post_attn_norm ->
    MoE; MODERN_MOE_EXECUTION_LAYER_DESIGN.md L2(d)/L3): the **RMSNorm island** —
    torch.ops.hpu.rms_norm, the bridge kernel behind the production
    HPUFusedRMSNorm.apply (vllm_gaudi/ops/hpu_layernorm.py:21,
    extension/kernels.py:36 FusedRMSNorm). It is a single clean GC recipe (one
    elementwise normalize), so it is the simplest decisive 2nd type that proves
    MULTI-TYPE chaining.

WHY NORM, NOT MLA-DECODE ATTENTION (the preferred 2nd type per the task):
    MLA decode (HPUMLAImpl.forward_mqa, hpu_attn.py:309) is NOT a single GC recipe.
    It calls HPUPagedAttention.forward_decode — Python orchestration over bmm +
    softmax + paged-cache index_select keyed by block_list/block_mapping/attn_bias
    (a data-dependent paged gather). That compiles to MANY graph-broken recipes and
    needs live paged-KV metadata, exactly the "Python over bmm+softmax" case the
    task says to fall back from. The design doc itself classes flat_pa_mla as "not
    one GUID" (L2 table). RMSNorm is the doc's clean fallback (L2(d)) AND a true
    member of the layer op sequence, so norm->MoE is a real decode-layer fragment.

WHAT IT EMITS — the SAME 4-file contract route2_chain.c consumes (so the chaining
harness, which is type-agnostic and binds recipe launch tensors by NAME, loads it
with zero new parsing):
    <dir>/island.recipe   — synRecipeSerialize() of the bridge-compiled rms_norm
                            recipe (opaque Synapse blob; read back only by
                            synRecipeDeSerialize).
    <dir>/manifest.txt    — header '# island=norm quant=bf16 ...' then one line per
                            recipe LAUNCH tensor:  <name>\t<nbytes>\t<role>
                            role in {IN_FILE, OUT, OUT_SCRATCH}. <name> is the
                            RECIPE's OWN tensor name (harness binds by name).
    <dir>/<name>.bin      — raw device-layout bytes for each IN tensor (data_in,
                            gamma), under the recipe's own tensor name.
    <dir>/out_ref.bin     — the bridge's byte-exact normed output (the P2 oracle).

SHAPE (the real GLM-5.2 layer norm at single-stream decode): M=1 H=6144 bf16,
eps=1e-5 (test_exec_config.py:86; hidden_size=6144). data_in is [1,1,6144]
(FusedRMSNorm needs 3D); gamma is [6144]. The normed output is [1,1,6144] = 12288 B
== the MoE island's hidden-state input/out byte size (12288 B) -> norm OUT feeds
straight into the MoE island input '0' for the norm->MoE chain.

The recipe carries TWO outputs (rms_norm returns (normed, inverse_rms)). The
COMPARED OUT is the normed tensor (12288 B); the inverse_rms ([1,1,1], tiny) is
OUT_SCRATCH (the harness allocates a buffer for it but does not compare it).

GROUND-TRUTH binding: like the MoE capture, libsynfence (LD_PRELOAD) dumps the
bridge's OWN launch-tensor array (name->device-address) on each launch when
SYN_DUMP_LAUNCH_TENSORS is set; we snapshot each staged tensor's data_ptr() and
join address->tensor to learn EXACTLY which staged tensor the recipe binds at each
opaque numeric name. Falls back to (role,size) binding if the dump is absent (the
norm recipe is tiny and unambiguous: exactly one 12288 B IN that is not gamma).

USAGE (ON THE BOX, FREE card, IN-CONTAINER):
  # PT_HPU_LAZY_MODE=1 is REQUIRED: it forces the lazy bridge so a plain eager forward +
  # mark_step JIT-compiles + SERIALIZES the rms_norm recipe into _rcache (NO torch.compile
  # /dynamo — its _recipe_compiler_C.so is broken in vllm-gaudi:next).
  PT_HPU_LAZY_MODE=1 python $HOME/AI/mmel/capture_norm_island.py --dir $HOME/AI/mmel/cap_norm
  # M=32 (c32) capture:
  PT_HPU_LAZY_MODE=1 python $HOME/AI/mmel/capture_norm_island.py --M 32 --dir $HOME/AI/mmel/cap_norm_m32
  # shape override: --M 1 --H 6144 --eps 1e-5
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
import time


# ============================================================================
# Recipe disk-cache env MUST be set BEFORE habana_frameworks import (bridge reads
# it at import). Mirror capture_routed_island.py exactly.
# ============================================================================
def _pre_import_cache_config():
    d = "/tmp/mmel_norm"
    mb = 2048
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
        os.environ["PT_HPU_RECIPE_CACHE_CONFIG"] = f"{rcache},false,{mb}"
    return d, rcache


_CAPTURE_DIR, _RCACHE_DIR = _pre_import_cache_config()


# synDataType -> bytes/element (synapse_common_types.h; identical map to the MoE
# capture). bf16==2 (enum 2), float==4 (enum 4).
_SYN_DTYPE_BYTES = {
    0: 0, 1: 1, 2: 2, 4: 4, 8: 2, 16: 4, 32: 1, 64: 1, 128: 1,
    256: 2, 512: 2, 1024: 4, 8192: 1, 16384: 1,
}


def _save_bin(path, t, torch):
    arr = t.contiguous().cpu().view(torch.uint8).numpy().tobytes()
    with open(path, "wb") as f:
        f.write(arr)
    return len(arr)


def _relnorm(got, ref, torch):
    g = got.float()
    r = ref.float()
    diff = (g - r).norm().item()
    return diff / (r.norm().item() + 1e-9), (g - r).abs().max().item()


# ============================================================================
# ctypes -> libSynapse: read the RECIPE's OWN launch-tensor names (the supported
# opaque-blob readback). Byte-exact mirror of the MoE capture's reader so the
# names we resolve == the names route2_chain.c will see.
# ============================================================================
def _read_recipe_tensors(recipe_path):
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

    try:
        syn.synInitialize()
    except Exception:  # noqa: BLE001
        pass

    recipe = ctypes.c_void_p()
    st = syn.synRecipeDeSerialize(ctypes.byref(recipe), recipe_path.encode())
    if st != 0:
        raise RuntimeError(
            f"synRecipeDeSerialize({recipe_path}) -> synStatus={st}. The serialized "
            "recipe needs its TPC kernel glob present at deserialize (run IN-CONTAINER).")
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
            for dd in range(min(dims, HABANA_DIM_MAX)):
                ext = int(info[i].tensorMaxSize[dd])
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
                    f"recipe tensor '{nm}' unmapped/zero dtype={dt}; extend _SYN_DTYPE_BYTES.")
            out.append(dict(name=nm, id=int(ids[i]), is_input=int(info[i].isInput),
                            dtype=dt, dims=dims, nelem=nelem, nbytes=nelem * w))
        out.sort(key=lambda t: t["id"])
        return out
    finally:
        syn.synRecipeDestroy(recipe)


def _parse_launch_dump(dump_path):
    """Parse libsynfence's launch dump (one block per launch: '# launch <seq>
    tensors=<n>' then '<name>\\t<addr>\\t<tensorId>')."""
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


def _snapshot_cache(rcache):
    snap = {}
    for p in glob.glob(os.path.join(rcache, "**", "*"), recursive=True):
        if os.path.isfile(p):
            try:
                snap[p] = os.path.getmtime(p)
            except OSError:
                pass
    return snap


def _select_norm_recipe(rcache, before_snap, t_start, dump_path, addr_to_src,
                        out_bytes, gamma_bytes):
    """Pick the rms_norm recipe blob. A process compiles several recipes; the norm
    op's recipe is the SMALL one whose tensor signature == {one 12288 B IN that is
    data_in, one 12288 B IN that is gamma (H bf16), a 12288 B normed OUT, a tiny
    inverse-rms OUT}. We prefer a tensorId join to the launch dump (ground truth),
    else select by signature. Returns (blob, recipe_tensors, name_to_addr|None)."""
    blocks = _parse_launch_dump(dump_path) if os.path.isfile(dump_path) else []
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
    # FALLBACK: in lazy mode the bridge can land the recipe blob into _rcache with an
    # mtime BEFORE our snapshot/t_start (a deeper compile-cache restore on a re-run), so
    # the new_or_touched/t_start time-filter can DROP the real blob (observed at M=32:
    # 'NO rms_norm recipe blob found'). The per-capture _rcache was freshly created for
    # THIS capture, so ANY recipe present in it belongs to this run -> if the time filter
    # found nothing, consider ALL recipes in the cache (mirrors _select_gemm_recipe /
    # capture_routed_island.py's robust selection).
    if not cands:
        for p in glob.glob(os.path.join(rcache, "**", "*.recipe"), recursive=True):
            if os.path.isfile(p):
                try:
                    sz = os.path.getsize(p)
                except OSError:
                    continue
                if sz > 0:
                    cands.append((sz, p))
    # smallest first: the rms_norm recipe is tiny (vs the oracle's matmul recipes).
    cands.sort()

    our_addrs = set(addr_to_src.keys())
    best = None
    for _, p in cands:
        try:
            rts = _read_recipe_tensors(p)
        except Exception:  # noqa: BLE001
            continue
        # must look like rms_norm: an IN of out_bytes (data_in), an IN of gamma_bytes,
        # an OUT of out_bytes. (gamma_bytes == out_bytes here since H bf16 == [1,1,H],
        # so require >=2 INs of out_bytes and an OUT of out_bytes.)
        n_in_outb = sum(1 for t in rts if t["is_input"] and t["nbytes"] == out_bytes)
        n_out_outb = sum(1 for t in rts if not t["is_input"] and t["nbytes"] == out_bytes)
        if n_in_outb < 1 or n_out_outb < 1:
            continue
        # ground-truth tensorId join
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
            if joined > 0 and joined >= n_in and (best is None or joined > best[0]):
                best = (joined, p, rts, recipename_to_addr)
    if best is not None:
        print(f"  norm-select   : tensorId-joined {best[0]} recipe tensors to our buffers")
        return best[1], best[2], best[3]
    # signature selection (the eager+lazy path: addr_to_src is empty, so no ground-truth
    # join): match the rms_norm recipe by its exact tensor SHAPE — one >=2D IN of
    # out_bytes (data_in [M,1,H]), one 1D IN of GAMMA_bytes (gamma [H]), and one >=2D OUT
    # of out_bytes (normed). gamma_bytes != out_bytes for M>1, so the gamma check MUST use
    # gamma_bytes (the old out_bytes check was the M=32 selection bug). This uniquely
    # identifies the rms_norm graph among any other compiled recipes.
    for _, p in cands:
        try:
            rts = _read_recipe_tensors(p)
        except Exception:  # noqa: BLE001
            continue
        in3d = sum(1 for t in rts if t["is_input"] and t["dims"] >= 2 and t["nbytes"] == out_bytes)
        in1d = sum(1 for t in rts if t["is_input"] and t["dims"] == 1 and t["nbytes"] == gamma_bytes)
        out3d = sum(1 for t in rts if not t["is_input"] and t["dims"] >= 2 and t["nbytes"] == out_bytes)
        if in3d == 1 and in1d == 1 and out3d >= 1:
            print(f"  norm-select   : signature-matched {p} ({len(rts)} tensors: data_in 3D + gamma 1D + out 3D)")
            return p, rts, None
    return None, None, None


def _bind_from_launch_dump(recipe_tensors, name_to_addr, addr_to_src, out_bytes):
    """Ground-truth bind: recipe-name -> our staged tensor via the launch dump's
    name->addr and our addr->tensor. The COMPARED OUT is the launched OUT of size
    out_bytes (the normed output); any other OUT (inverse-rms) is OUT_SCRATCH."""
    if not name_to_addr:
        raise RuntimeError("empty matched launch->addr map (no ground-truth binding)")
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
                # the normed output (out_bytes) is the compared OUT; pick it explicitly.
                if t["nbytes"] == out_bytes and out_name is None:
                    out_name = nm
                    bindings.append((nm, "OUT", t["nbytes"], None))
                else:
                    bindings.append((nm, "OUT_SCRATCH", t["nbytes"], None))
            else:
                bindings.append((nm, "IN", t["nbytes"], src))
            continue
        # unlaunched recipe tensor (scaffold/const)
        if not t["is_input"]:
            role = "OUT" if (t["nbytes"] == out_bytes and out_name is None) else "OUT_SCRATCH"
            if role == "OUT":
                out_name = nm
            bindings.append((nm, role, t["nbytes"], None))
            continue
        raise RuntimeError(
            f"recipe IN tensor '{nm}' ({t['nbytes']} B) was not launched -> no ground-truth source.")
    if out_name is None:
        # no launched out_bytes OUT joined: choose the first OUT of out_bytes among bindings.
        for i, (nm, role, nb, src) in enumerate(bindings):
            if role in ("OUT", "OUT_SCRATCH") and nb == out_bytes:
                bindings[i] = (nm, "OUT", nb, None)
                out_name = nm
                break
    if out_name is None:
        raise RuntimeError("no OUT tensor of the normed size found to compare")
    print(f"  launch-join   : {n_joined}/{len(recipe_tensors)} recipe tensors joined "
          f"to the bridge's own buffers (compared out='{out_name}')")
    return bindings, out_name


def _bind_by_dims(recipe_tensors, x_src, gamma_src, out_bytes):
    """Bind the rms_norm recipe tensors to staged sources by DIMS (the eager+lazy
    path: addr_to_src is kept empty so the ground-truth addr-join is skipped,
    but the recipe tensor table is unambiguous): the 3D IN is data_in [M,1,H], the 1D
    IN is gamma [H]; the (first) 3D OUT of out_bytes is the compared normed output.
    Any other OUT is OUT_SCRATCH. LOUD if the recipe shape is not the expected one."""
    bindings = []
    out_name = None
    n_data_in = n_gamma = 0
    for t in recipe_tensors:
        nm = t["name"]
        if t["is_input"]:
            if t["dims"] >= 2:          # data_in is 3D [1,1,H]
                bindings.append((nm, "IN", t["nbytes"], x_src))
                n_data_in += 1
            elif t["dims"] == 1:        # gamma is 1D [H]
                bindings.append((nm, "IN", t["nbytes"], gamma_src))
                n_gamma += 1
            else:
                raise RuntimeError(f"rms_norm recipe IN '{nm}' has dims={t['dims']} (expected 1 or 3).")
        else:
            if t["nbytes"] == out_bytes and out_name is None:
                out_name = nm
                bindings.append((nm, "OUT", t["nbytes"], None))
            else:
                bindings.append((nm, "OUT_SCRATCH", t["nbytes"], None))
    if n_data_in != 1 or n_gamma != 1:
        raise RuntimeError(
            f"rms_norm recipe should have exactly 1 data_in(3D) + 1 gamma(1D) IN "
            f"(got data_in={n_data_in} gamma={n_gamma}); recipe shape unexpected.")
    if out_name is None:
        raise RuntimeError("no OUT of the normed size for the dims bind.")
    return bindings, out_name


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=_CAPTURE_DIR)
    ap.add_argument("--cache-mb", type=int, default=2048)
    ap.add_argument("--M", type=int, default=1, help="tokens (1 = single-stream decode)")
    ap.add_argument("--H", type=int, default=6144, help="hidden size (GLM-5.2 = 6144)")
    ap.add_argument("--eps", type=float, default=1e-5, help="rms_norm_eps (GLM-5.2 = 1e-5)")
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    d = os.path.abspath(args.dir)
    os.makedirs(d, exist_ok=True)
    rcache = _RCACHE_DIR if os.path.abspath(args.dir) == _CAPTURE_DIR else os.path.join(d, "_rcache")
    os.makedirs(rcache, exist_ok=True)

    M, H, eps = args.M, args.H, args.eps
    print("=== MMEL CHAIN STEP-1 — RMSNorm island CAPTURE (2nd island type) ===")
    print(f"  out dir       : {d}")
    print(f"  recipe cache  : {rcache}  (PT_HPU_RECIPE_CACHE_CONFIG={os.environ.get('PT_HPU_RECIPE_CACHE_CONFIG')})")
    print(f"  shape         : M={M} H={H} eps={eps}  (bf16; torch.ops.hpu.rms_norm island)")

    try:
        import habana_frameworks.torch  # noqa: F401
        import habana_frameworks.torch.core as htorch
        import torch
    except Exception as ex:  # noqa: BLE001
        print(f"FATAL: habana_frameworks not importable ({ex}); run on the HPU box.")
        return 2

    try:
        from habana_frameworks.torch.hpex.normalization import FusedRMSNorm
    except Exception as ex:  # noqa: BLE001
        print(f"FATAL: FusedRMSNorm not importable ({ex}).")
        return 2
    print(f"  loaded        : FusedRMSNorm  lazy={htorch.is_lazy()}")

    dev = "hpu"
    torch.manual_seed(0)

    # data_in: [M,1,H] bf16 (FusedRMSNorm requires 3D). gamma: [H] bf16 (the norm
    # weight). These mirror the real layer: a [1,H] hidden state normed by a learned
    # gamma. The normed output is [M,1,H] = M*H*2 bytes == the MoE island's input.
    data_in = (torch.randn(M, 1, H) * 0.5).to(torch.bfloat16).to(dev)
    gamma = (torch.randn(H) * 0.1 + 1.0).to(torch.bfloat16).to(dev)
    htorch.mark_step()
    print(f"  inputs norm   : data_in={data_in.float().norm().item():.4f} "
          f"gamma={gamma.float().norm().item():.4f}")

    before = _snapshot_cache(rcache)
    t_start = time.time()

    dump_path = os.path.join(d, "launch_tensors.tsv")
    os.environ["SYN_DUMP_LAUNCH_TENSORS"] = dump_path
    try:
        if os.path.exists(dump_path):
            os.remove(dump_path)
    except OSError:
        pass

    # Under PT_HPU_LAZY_MODE=1 the lazy bridge accumulates the rms_norm op into a graph
    # and JIT-compiles + SERIALIZES it into the recipe disk-cache (_rcache) on mark_step
    # — the SAME eager+lazy+recipe-cache mechanism capture_routed_island.py uses (NO
    # torch.compile/dynamo, whose _recipe_compiler_C.so is broken in vllm-gaudi:next).
    # The eager output IS the recipe's byte-exact output, so it is the P2 oracle directly.
    print("\n--- capturing the rms_norm island (eager forward; forces GC compile -> cache) ---")

    # out_ref VALUES come from the EAGER forward (a bare-apply + mark_step + synchronize
    # gives the correct concrete bf16 output — verified on-card norm~78.8).
    out_eager = FusedRMSNorm.apply(data_in, gamma, eps)
    htorch.mark_step()
    htorch.hpu.synchronize()
    out_ref = out_eager.detach().to(torch.bfloat16).contiguous().cpu().clone()
    print(f"  out_ref(eager): norm={out_ref.float().norm().item():.4f} "
          f"nonzero={int((out_ref != 0).sum())}/{out_ref.numel()}")
    if int((out_ref != 0).sum()) == 0:
        print("  >>> FATAL: eager out_ref is all-zero (degenerate); refusing to write a bad oracle.",
              file=sys.stderr)
        return 1

    # a few MORE eager forwards + mark_step to ensure the rms_norm recipe is fully
    # committed to the recipe disk-cache (mirrors capture_routed_island.py's warmup loop;
    # under PT_HPU_LAZY_MODE=1 each eager forward + mark_step JIT-compiles + serializes
    # the SAME rms_norm recipe into _rcache, so the eager out_ref above IS its output).
    for _ in range(max(1, args.warmup)):
        _ = FusedRMSNorm.apply(data_in, gamma, eps)
        htorch.mark_step()
    htorch.hpu.synchronize()
    time.sleep(0.3)   # let the cache writer flush the blob
    print("  eager forward OK (the rms_norm recipe serialized to the cache).")

    # We bind by the recipe's tensor DIMS (data_in is 3D [M,1,H]; gamma is 1D [H]) —
    # unambiguous since they differ in DIMS (note: they share byte size ONLY at M=1, so
    # bind by dims, not size). addr_to_src is kept empty to force the dims bind (the
    # eager+lazy path; mirrors capture_qkvo_islands.py's projection bind).
    addr_to_src = {}

    # ---- independent oracle: manual RMSNorm in fp32 (RMSNorm has NO mean-subtract:
    #      y = x / sqrt(mean(x^2) + eps) * gamma). This is the TRUSTED reference. It runs
    #      on the CPU (like capture_qkvo_islands.py's oracle) so it compiles NO HPU recipe
    #      into _rcache — otherwise, in lazy mode, the oracle's own normalize graph would
    #      land a SECOND recipe with the SAME (data_in 3D + gamma 1D + out 3D) signature
    #      and could be mis-selected as the rms_norm island. ----
    xf = data_in.float().cpu()
    g_cpu = gamma.float().cpu()
    ms = xf.pow(2).mean(dim=-1, keepdim=True)
    ref = (xf * torch.rsqrt(ms + eps)) * g_cpu.view(1, 1, H)
    ref = ref.to(torch.bfloat16)
    rn, ma = _relnorm(out_ref, ref, torch)
    print(f"  out_ref vs manual RMSNorm oracle: relNorm={rn:.4e} maxAbs={ma:.4e}  "
          f"({'OK' if rn <= 2e-2 else 'DIVERGED — investigate before trusting the oracle'})")
    if rn > 2e-2:
        print("  >>> FATAL: captured norm output does NOT match the trusted oracle.", file=sys.stderr)
        return 1

    # ---- locate + copy the serialized rms_norm recipe ----
    out_bytes = data_in.contiguous().cpu().view(torch.uint8).numel()   # M*H*2
    gamma_bytes = gamma.contiguous().cpu().view(torch.uint8).numel()   # H*2 (== out_bytes for M=1)
    recipe_out = os.path.join(d, "island.recipe")
    have_recipe = False
    recipe_blob, recipe_tensors, gt_name_to_addr = _select_norm_recipe(
        rcache, before, t_start, dump_path, addr_to_src, out_bytes, gamma_bytes)
    if recipe_blob:
        shutil.copyfile(recipe_blob, recipe_out)
        print(f"\n  island.recipe : selected norm blob {recipe_blob} "
              f"({os.path.getsize(recipe_out)} bytes, {len(recipe_tensors)} tensors, "
              f"{'GROUND-TRUTH addr-joined' if gt_name_to_addr else 'signature-matched'})")
        have_recipe = True
    if not have_recipe:
        print("\n  WARN: NO rms_norm recipe blob found in the cache.", file=sys.stderr)
        return 1

    print(f"  recipe tensors: {len(recipe_tensors)} launch tensors")
    for t in recipe_tensors:
        print(f"      id{t['id']:>4} name={t['name']:>6} "
              f"{'IN ' if t['is_input'] else 'OUT'} dtype={t['dtype']:>3} nbytes={t['nbytes']}")

    # ---- bind recipe tensors -> staged sources by DIMS (the eager+lazy path) ----
    # The rms_norm recipe has exactly: one >=2D IN (data_in [M,1,H]), one 1D IN (gamma
    # [H]), one >=2D OUT (normed). data_in and gamma share the byte size ONLY at M=1, but
    # always differ in DIMS, so dims is the unambiguous, deterministic discriminator. The
    # on-card byte-exact gate in route2_chain_multi.c (out == out_ref) is the final
    # arbiter that this bind is correct.
    bindings, out_name = _bind_by_dims(recipe_tensors, data_in, gamma, out_bytes)
    print(f"  binding       : by recipe DIMS (data_in=3D, gamma=1D); out='{out_name}'")

    manifest_lines = []
    wrote_in = 0
    for nm, role, nbytes, src in bindings:
        if role in ("OUT", "OUT_SCRATCH"):
            manifest_lines.append((nm, nbytes, role))
            continue
        wb = _save_bin(os.path.join(d, f"{nm}.bin"), src, torch)
        if wb != nbytes:
            print(f"  >>> FATAL: staged bytes {wb} != recipe IN '{nm}' nbytes {nbytes}.", file=sys.stderr)
            return 1
        manifest_lines.append((nm, nbytes, "IN_FILE"))
        wrote_in += 1

    ob_final = _save_bin(os.path.join(d, "out_ref.bin"), out_ref, torch)
    print(f"  out_ref.bin   : wrote {ob_final} bytes, norm={out_ref.float().norm().item():.4f}")

    with open(os.path.join(d, "manifest.txt"), "w") as f:
        f.write(f"# island=norm quant=bf16 op=rms_norm eps={eps}\n")
        f.write(f"# M={M} H={H}  shape of the captured RMSNorm island (data_in [M,1,H] bf16, gamma [H])\n")
        f.write("# name\tnbytes\trole  (name == the RECIPE's own launch-tensor name)\n")
        for nm, nb, role in manifest_lines:
            f.write(f"{nm}\t{nb}\t{role}\n")
    print(f"\n  wrote         : {wrote_in} IN bins + out_ref.bin + manifest.txt under {d}")

    # ---- final gate: deserialize-validate (the exact check route2_chain.c makes) ----
    ok = True
    try:
        rts2 = _read_recipe_tensors(recipe_out)
        names2 = {t["name"] for t in rts2}
        for nm, role, nbytes, src in bindings:
            if role == "IN" and nm not in names2:
                print(f"  >>> FATAL: written IN '{nm}' not a recipe tensor on re-deserialize.", file=sys.stderr)
                ok = False
        # every IN tensor we wrote must have a .bin on disk
        for nm, role, nbytes, src in bindings:
            if role == "IN" and not os.path.isfile(os.path.join(d, f"{nm}.bin")):
                print(f"  >>> FATAL: missing {nm}.bin for recipe IN.", file=sys.stderr)
                ok = False
        print(f"  deserialize-validate: {'PASS' if ok else 'FAIL'} "
              f"({len(rts2)} tensors re-read; all written INs match recipe names)")
    except Exception as ex:  # noqa: BLE001
        print(f"  >>> FATAL: deserialize-validate failed ({ex}).", file=sys.stderr)
        ok = False

    print("\n=== STEP-1 NORM CAPTURE SUMMARY ===")
    print(f"  island.recipe : {'PRESENT' if have_recipe else 'MISSING'}")
    print(f"  manifest names: RECIPE-OWN (harness-ready)")
    print(f"  out_ref oracle: relNorm {rn:.2e} vs manual RMSNorm (the P2 source)")
    print(f"  out_bytes     : {out_bytes} (== the MoE island hidden-state I/O byte size for norm->MoE feed)")
    if ok:
        print("\n  >>> STEP-1 COMPLETE. The norm island is harness-ready for a norm->MoE chain.")
    else:
        print("\n  >>> STEP-1 INCOMPLETE (see FATAL above).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
