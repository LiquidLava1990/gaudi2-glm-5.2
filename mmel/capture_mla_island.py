"""capture_mla_island.py -- 3rd ISLAND TYPE for the MMEL chain (MLA-decode attention).

    *** RUNS ON THE HPU BOX, IN-CONTAINER. *** The 3rd-type sibling of
    capture_routed_island.py (int4-routed MoE) and capture_norm_island.py (RMSNorm).
    THIS one captures the FUSED MLA-decode attention megakernel
    (torch.ops.hpu_mla_ext.mla_decode -- the W2.2 OpBackend op built in
    ../hpu-moe-ext/tpc_kernel/opbackend/mla/, byte-exact vs the runnable
    vllm-gaudi MLA decode oracle, on-card relNorm 3.7e-3). It is the ATTENTION
    island that completes the real GLM-5.2 decode-layer op sequence
        input_norm (RMSNorm) -> MLA attn -> post_attn_norm (RMSNorm) -> MoE
    (MODERN_MOE_EXECUTION_LAYER_DESIGN.md L2(a)/L3). With this island captured, the
    multi-type chain harness (route2_chain_multi.c, type-agnostic, binds recipe
    launch tensors by NAME) can chain ALL FOUR island types on ONE Synapse stream
    behind ONE host fence -- the full-layer fence-deletion measurement.

WHY THIS IS NOW POSSIBLE (the RUN_CHAIN.md "GAP NOT CLOSED" is closed):
    The earlier norm fallback note said MLA decode was "Python over bmm+softmax+
    paged gather, not one GC recipe". The W2.2 mla_decode OpBackend kernel FUSES
    absorb -> rope(q_pe) -> rope(cache_pe) -> concat -> sdpa_fwd(pad mask) -> V-up
    into ONE captured recipe (every intermediate non-persistent, SRAM-resident --
    the same lever the int4 MoE op + the DSA ops proved). So MLA attn IS now a
    single chainable GC island. SCOPE (matching the kernel's first-pass scope): the
    op consumes the per-query latent KV ALREADY gathered from the paged cache
    (latent_kv [B,S,L+R]); the paged BLOCK-GATHER (index_select on the flat cache by
    block_list) is the ONE remaining node before this op fully replaces forward_mqa.
    That gather does NOT block the CHAINING measurement (it is an extra leading node,
    not a new island TYPE) -- we use the gathered-latent island as the attn island
    for the chain exactly as the task allows.

WHAT IT EMITS -- the SAME 4-file contract route2_chain*.c consume (so the chaining
harness loads it with zero new parsing):
    <dir>/island.recipe   -- synRecipeSerialize() of the bridge-compiled mla_decode
                            recipe (opaque Synapse blob; read back by DeSerialize).
    <dir>/manifest.txt    -- header '# island=mla quant=bf16 ...' then one line per
                            recipe LAUNCH tensor: <name>\t<nbytes>\t<role>
                            (role in {IN_FILE, OUT, OUT_SCRATCH}; <name> is the
                            RECIPE's OWN tensor name).
    <dir>/<name>.bin      -- raw device-layout bytes for each IN tensor.
    <dir>/out_ref.bin     -- the bridge's byte-exact [B,N*V] output (the P2 oracle).

SHAPE (the real GLM-5.2 MLA decode at single-stream decode): B=1 (single token),
N=64 heads, P=192 (qk_nope_head_dim), R=64 (qk_rope_head_dim), L=512 (kv_lora_rank),
V=256 (v_head_dim), S=128 (one paged block of gathered context), rope_theta=8e6,
interleave=1 (PAIRWISE, GLM/DeepSeek/Kimi). The OUTPUT is [B, N*V] = [1, 16384] bf16
= 32768 B (the per-head V output that o_proj consumes). NOTE: this OUT size (32768 B)
differs from the norm/MoE hidden-state I/O (12288 B for H=6144), so the MLA island is
chained in the INDEPENDENT shape in the full 4-type layer chain (each island vs its
own bridge out_ref) -- the rigorous correctness gate that proves all four recipes
replay byte-exact on one stream behind one fence. (A FED chain through MLA would also
need the q/kv-projection + o_proj matmul islands, which are separate matmuls not in
this attention island; the chain proves the fence-deletion mechanism is type-agnostic,
which is the load-bearing unknown.)

GROUND-TRUTH binding (identical mechanism to the MoE/norm captures): libsynfence
(LD_PRELOAD) dumps the bridge's OWN launch-tensor array (name->device-address +
tensorId) on each launch when SYN_DUMP_LAUNCH_TENSORS is set; we snapshot each staged
tensor's data_ptr() and join address->tensor to learn EXACTLY which staged tensor the
recipe binds at each opaque numeric name. The mla_decode op has 10 DISTINCT-purpose
tensor inputs (most distinct sizes), so the addr-join is unambiguous; an on-card
byte-exact gate (out == out_ref in route2_chain_multi.c) is the final arbiter.

USAGE (ON THE BOX, FREE card, IN-CONTAINER, NO churn -- one card-acquiring run):
  python $HOME/AI/mmel/capture_mla_island.py --dir $HOME/AI/mmel/cap_mla
  # shape override: --N 64 --P 192 --R 64 --L 512 --V 256 --B 1 --S 128 --interleave 1
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import shutil
import sys
import time


# ============================================================================
# Recipe disk-cache env MUST be set BEFORE habana_frameworks import (bridge reads
# it at import). Mirror capture_routed_island.py / capture_norm_island.py exactly.
# ============================================================================
def _pre_import_cache_config():
    d = "/tmp/mmel_mla"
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
        os.environ["PT_HPU_RECIPE_CACHE_CONFIG"] = f"{rcache},false,{mb}"
    return d, rcache


_CAPTURE_DIR, _RCACHE_DIR = _pre_import_cache_config()


# synDataType -> bytes/element (synapse_common_types.h; identical map to the MoE/norm
# captures). bf16==2 (enum 2), float==4 (enum 4), int32==16->4.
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
# opaque-blob readback). Byte-exact mirror of the MoE/norm capture readers so the
# names we resolve == the names route2_chain*.c will see.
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


# ----- oracle math (== tests/test_mla_decode_op.py, the runnable MLA decode) -----
def _cos_sin(positions, R, theta, interleave, torch):
    inv = 1.0 / (theta ** (torch.arange(0, R, 2, dtype=torch.float64) / R))
    ang = positions.double().unsqueeze(-1) * inv.unsqueeze(0)
    c = torch.cos(ang)
    s = torch.sin(ang)
    if interleave:
        c = c.repeat_interleave(2, dim=-1)
        s = s.repeat_interleave(2, dim=-1)
    else:
        c = torch.cat([c, c], dim=-1)
        s = torch.cat([s, s], dim=-1)
    return c, s


def _rotate(x, interleave, torch):
    if interleave:
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        return torch.stack([-x2, x1], dim=-1).reshape(*x.shape)
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _rope(p, cos, sin, interleave, torch):
    return p * cos + _rotate(p, interleave, torch) * sin


def _oracle(q_nope, q_pe, latent_pre, W_UK_T, W_UV, q_cos, q_sin, c_cos, c_sin,
            ctx_lens, scale, interleave, torch):
    """fp64 oracle == the runnable MLA decode (absorb+rope+dense+V-up). [B,N*V] fp64."""
    B, N, P = q_nope.shape
    L = W_UK_T.shape[-1]
    V = W_UV.shape[-1]
    qn = q_nope.double(); qp = q_pe.double(); lat = latent_pre.double()
    Wt = W_UK_T.double(); Wv = W_UV.double()
    ql = torch.bmm(qn.transpose(0, 1), Wt).transpose(0, 1)        # [B,N,L]
    qp_r = _rope(qp, q_cos.double(), q_sin.double(), interleave, torch)
    c_lat = lat[..., :L]
    c_pe = lat[..., L:]
    c_pe_r = _rope(c_pe, c_cos.double(), c_sin.double(), interleave, torch)
    latent = torch.cat([c_lat, c_pe_r], dim=-1)
    query = torch.cat([ql, qp_r], dim=-1)
    out = torch.zeros(B, N, L, dtype=torch.float64)
    for t in range(B):
        c = int(ctx_lens[t].item())
        rows = latent[t, :c]
        logits = scale * (query[t] @ rows.T)
        logits = logits - logits.max(dim=-1, keepdim=True).values
        p = torch.exp(logits); p = p / p.sum(dim=-1, keepdim=True)
        out[t] = p @ rows[:, :L]
    o = torch.bmm(out.transpose(0, 1), Wv).transpose(0, 1).reshape(B, N * V)
    return o


def _select_mla_recipe(rcache, before_snap, t_start, dump_path, addr_to_src):
    """Pick the mla_decode recipe blob: the blob whose deserialized launch-tensor
    tensorIds JOIN (via the launch dump) to OUR staged buffers. mla_decode is the big
    fused recipe in this capture (vs the oracle's tiny bmm/rope sub-op recipes), so we
    try largest-first and require the tensorId join to cover (nearly) all our inputs.
    Returns (blob_path, recipe_tensors, recipename_to_addr) or (None, None, None)."""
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
    cands.sort(reverse=True)

    our_addrs = set(addr_to_src.keys())
    best = None
    for _, p in cands:
        try:
            rts = _read_recipe_tensors(p)
        except Exception:  # noqa: BLE001
            continue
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
            # require the join to cover all-but-one input (allow 1 graph-const slack)
            if joined > 0 and joined >= n_in - 1 and (best is None or joined > best[0]):
                best = (joined, p, rts, recipename_to_addr)
    if best is not None:
        print(f"  mla-select    : tensorId-joined {best[0]} recipe tensors to our buffers")
        return best[1], best[2], best[3]
    return None, None, None


def _newest_recipe_blob(rcache, before_snap, t_start):
    cands = []
    for p in glob.glob(os.path.join(rcache, "**", "*"), recursive=True):
        if not os.path.isfile(p):
            continue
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
    cands.sort(key=lambda c: (c[0], c[1]), reverse=True)
    return cands[0][2]


def _bind_from_launch_dump(recipe_tensors, name_to_addr, addr_to_src, out_bytes):
    """GROUND-TRUTH bind: recipe-name -> our staged tensor via the launch dump's
    name->addr (here recipename_to_addr from the tensorId join) and our addr->tensor.
    The compared OUT is the launched OUT of size out_bytes; any other OUT is
    OUT_SCRATCH. Every recipe IN must join to a staged source (LOUD otherwise)."""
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
        for i, (nm, role, nb, src) in enumerate(bindings):
            if role in ("OUT", "OUT_SCRATCH") and nb == out_bytes:
                bindings[i] = (nm, "OUT", nb, None)
                out_name = nm
                break
    if out_name is None:
        raise RuntimeError("no OUT tensor of the [B,N*V] size found to compare")
    print(f"  launch-join   : {n_joined}/{len(recipe_tensors)} recipe tensors joined "
          f"to the bridge's own buffers (compared out='{out_name}')")
    return bindings, out_name


def _bind_by_schema_order(recipe_tensors, schema_inputs, out_bytes):
    """PRIMARY bind (no LD_PRELOAD needed -> eager out_ref materializes correctly).

    The mla_decode OpBackend consumes its inputs in SCHEMA ORDER via getNextInput
    (q_nope, q_pe, latent_kv, W_UK_T, W_UV, q_cos, q_sin, c_cos, c_sin, pad_mask) and
    the GC names each launch tensor by its build position, so the recipe's INPUT
    tensors are named "0".."9" in EXACTLY that order (verified on-card: the recipe has
    11 launch tensors named 0..10, id==name, 10 = OUT). So recipe input "i" IS the
    i-th schema input, deterministically. We bind input "i" -> schema_inputs[i] and
    CROSS-CHECK each one's byte size against the recipe tensor's nbytes (a wrong map
    -> LOUD size mismatch). This is the rigorous, ground-truth-free bind that survives
    the LD_PRELOAD eager-output-zeroing trap (same trap the norm capture documented).

    schema_inputs: list of (label, tensor) in schema order (length == #recipe inputs).
    Refuses unless the recipe inputs are exactly the contiguous names "0"..str(k-1)."""
    ins = [t for t in recipe_tensors if t["is_input"]]
    outs = [t for t in recipe_tensors if not t["is_input"]]
    if len(ins) != len(schema_inputs):
        raise RuntimeError(
            f"recipe has {len(ins)} input tensors but the schema has {len(schema_inputs)} "
            f"({[l for l, _ in schema_inputs]}); cannot schema-bind.")
    # the recipe inputs must be named exactly the contiguous schema indices "0".."k-1".
    in_names = sorted(t["name"] for t in ins)
    want_names = sorted(str(i) for i in range(len(ins)))
    if in_names != want_names:
        raise RuntimeError(
            f"recipe input names {in_names} are not the contiguous schema indices "
            f"{want_names}; the GC naming is not positional — schema-bind unsafe.")
    import torch
    bindings = []
    out_name = None
    # OUT: the OUT tensor of out_bytes (the [B,N*V] result); any other OUT -> scratch.
    for t in outs:
        if t["nbytes"] == out_bytes and out_name is None:
            out_name = t["name"]
            bindings.append((t["name"], "OUT", t["nbytes"], None))
        else:
            bindings.append((t["name"], "OUT_SCRATCH", t["nbytes"], None))
    if out_name is None:
        raise RuntimeError(f"no recipe OUT of the [B,N*V] size {out_bytes} B to compare")
    # INPUTS by schema position (name "i" -> schema_inputs[i]), with a size cross-check.
    for t in ins:
        i = int(t["name"])
        label, src = schema_inputs[i]
        src_nb = src.contiguous().cpu().view(torch.uint8).numel()
        if src_nb != t["nbytes"]:
            raise RuntimeError(
                f"schema-bind size XCHECK FAILED: recipe input '{t['name']}' is {t['nbytes']} B "
                f"but schema_inputs[{i}]={label} is {src_nb} B — the recipe input order is NOT "
                "schema order; refuse to ship a mis-bound island.")
        bindings.append((t["name"], "IN", t["nbytes"], src))
    # keep bindings in recipe order (inputs then output is fine; harness binds by name)
    return bindings, out_name


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=_CAPTURE_DIR)
    ap.add_argument("--cache-mb", type=int, default=4096)
    ap.add_argument("--num-blocks", type=int, default=None,
                    help="total blocks in the synthetic paged flat_cache. Default MB*B+2 "
                         "(capture-minimal). Set = the serve's live num_gpu_blocks so the "
                         "recipe's flat_cache SECTION matches kv_cache[0] (else in-serve "
                         "synLaunch hits status=30 section-validation).")
    ap.add_argument("--N", type=int, default=64, help="attention heads (GLM-5.2 = 64)")
    ap.add_argument("--P", type=int, default=192, help="qk_nope_head_dim")
    ap.add_argument("--R", type=int, default=64, help="qk_rope_head_dim")
    ap.add_argument("--L", type=int, default=512, help="kv_lora_rank")
    ap.add_argument("--V", type=int, default=256, help="v_head_dim")
    ap.add_argument("--B", type=int, default=1, help="decode queries (1 = single-stream)")
    ap.add_argument("--S", type=int, default=128, help="gathered context width (one block)")
    ap.add_argument("--interleave", type=int, default=1, help="1=PAIRWISE (GLM)")
    ap.add_argument("--theta", type=float, default=8.0e6, help="GLM-5.2 rope_theta")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--paged", action="store_true",
                    help="capture mla_decode_PAGED (the full forward_mqa replacement: the "
                         "op gathers the latent from a flat paged cache by a [B,MB] block "
                         "table via its NODE-0 gather, instead of a pre-gathered latent_kv).")
    ap.add_argument("--block-size", type=int, default=128,
                    help="paged cache block size (rows per block); S must be MB*block_size.")
    args = ap.parse_args()

    d = os.path.abspath(args.dir)
    os.makedirs(d, exist_ok=True)
    rcache = _RCACHE_DIR if os.path.abspath(args.dir) == _CAPTURE_DIR else os.path.join(d, "_rcache")
    os.makedirs(rcache, exist_ok=True)

    N, P, R, L, V, B, S = args.N, args.P, args.R, args.L, args.V, args.B, args.S
    interleave, theta = args.interleave, args.theta
    print("=== MMEL CHAIN — MLA-decode attention island CAPTURE (3rd island type) ===")
    print(f"  out dir       : {d}")
    print(f"  recipe cache  : {rcache}  (PT_HPU_RECIPE_CACHE_CONFIG={os.environ.get('PT_HPU_RECIPE_CACHE_CONFIG')})")
    print(f"  shape         : N={N} P={P} R={R} L={L} V={V} B={B} S={S} interleave={interleave} "
          f"(bf16; torch.ops.hpu_mla_ext.mla_decode island)")

    try:
        import habana_frameworks.torch  # noqa: F401
        import habana_frameworks.torch.core as htorch
        import torch
    except Exception as ex:  # noqa: BLE001
        print(f"FATAL: habana_frameworks not importable ({ex}); run on the HPU box.")
        return 2

    # locate + load the mla_decode .so (eager build)
    here = os.path.dirname(os.path.abspath(__file__))
    so_default = os.path.abspath(os.path.join(
        here, "..", "hpu-moe-ext", "tpc_kernel", "opbackend", "mla", "build", "libmla_decode.so"))
    so = os.environ.get("MLA_DECODE_SO", so_default)
    if not os.path.isfile(so):
        print(f"FATAL: mla_decode .so not found at {so}. Build it "
              "(opbackend/mla/build_mla_decode.sh).")
        return 2
    torch.ops.load_library(so)
    if not hasattr(torch.ops, "hpu_mla_ext") or not hasattr(torch.ops.hpu_mla_ext, "mla_decode"):
        print("FATAL: torch.ops.hpu_mla_ext.mla_decode not registered after load_library.")
        return 2
    print(f"  loaded        : {so}  lazy={htorch.is_lazy()}")

    dev = "hpu"
    torch.manual_seed(0)
    scale = (P + R) ** -0.5

    # ---- synthetic GLM-shaped MLA decode inputs (CPU master copies; == the test) ----
    q_nope_c = (torch.randn(B, N, P) * 0.1)
    q_pe_c = (torch.randn(B, N, R) * 0.1)
    latent_pre_c = (torch.randn(B, S, L + R) * 0.1)
    kv_b = (torch.randn(N * (P + V), L) * 0.05)
    w = kv_b.T.reshape(L, N, P + V)
    W_UK = w[:, :, :P]
    W_UV_t = w[:, :, P:]
    W_UV_c = W_UV_t.transpose(0, 1).contiguous()          # [N,L,V]
    W_UK_T_c = W_UK.permute(1, 2, 0).contiguous()         # [N,P,L]
    ctx_lens = torch.randint(low=max(1, S // 2), high=S + 1, size=(B,)).to(torch.int32)
    q_pos = (ctx_lens.long() - 1)
    cache_pos = torch.arange(S)
    q_cos1, q_sin1 = _cos_sin(q_pos, R, theta, interleave, torch)
    q_cos_c = q_cos1.unsqueeze(1)                          # [B,1,R]
    q_sin_c = q_sin1.unsqueeze(1)
    c_cos1, c_sin1 = _cos_sin(cache_pos, R, theta, interleave, torch)
    c_cos_c = c_cos1.unsqueeze(0).expand(B, S, R).contiguous()   # [B,S,R]
    c_sin_c = c_sin1.unsqueeze(0).expand(B, S, R).contiguous()
    NEG_BIG = torch.finfo(torch.bfloat16).min
    cols = torch.arange(S).view(1, S)
    keep = cols < ctx_lens.long().view(B, 1)
    pad = torch.where(keep, torch.zeros((), dtype=torch.float32),
                      torch.full((), float(NEG_BIG), dtype=torch.float32))
    pad_mask_c = pad.view(B, 1, 1, S)

    # ---- fp64 oracle (CPU) ----
    ref = _oracle(q_nope_c, q_pe_c, latent_pre_c, W_UK_T_c, W_UV_c,
                  q_cos_c, q_sin_c, c_cos_c, c_sin_c, ctx_lens, scale, interleave, torch)

    # ---- HPU bf16 inputs (persistent device buffers; stable data_ptr) ----
    def H(t):
        return t.contiguous().to(torch.bfloat16).to(dev)
    # NOTE: strided q (q_nope/q_pe as views of one combined buffer) is what the chain's
    # ZERO-COPY _sub_view needs, and the OP ACCEPTS it (out_ref OK) — but the recipe<->staged
    # ADDRESS-JOIN below can't serialize shared-buffer inputs ("no matched launch block"),
    # so we capture them CONTIGUOUS+DISTINCT here. The zero-copy fix needs the join to handle
    # shared-buffer strided tensors (or a raw split-island q_b -> q_nope|q_pe).
    q_nope = H(q_nope_c); q_pe = H(q_pe_c); latent_kv = H(latent_pre_c)
    W_UK_T = H(W_UK_T_c); W_UV = H(W_UV_c)
    q_cos = H(q_cos_c); q_sin = H(q_sin_c); c_cos = H(c_cos_c); c_sin = H(c_sin_c)
    pad_mask = H(pad_mask_c)

    # ---- PAGED inputs (the full forward_mqa replacement): build a flat paged latent
    # cache + a [B,MB] block table whose NODE-0 gather RECONSTRUCTS latent_pre_c exactly,
    # so the paged op's output matches the SAME fp64 oracle. The gather is proven
    # NON-trivial by placing the real latent at a NON-zero block index among decoys (so
    # a wrong gather that always reads block 0 would FAIL the byte-exact oracle). The
    # gather contract == mla_decode_oracle.paged_block_gather_table:
    #   flat_cache[NB*bs, L+R].reshape(NB, bs*LR); gather rows by block_table.flatten().
    block_size = int(args.block_size)
    flat_cache = block_table = None
    if args.paged:
        if S % block_size != 0:
            print(f"  >>> FATAL: --paged needs S({S}) %% block_size({block_size}) == 0.",
                  file=sys.stderr)
            return 1
        MB = S // block_size                     # blocks per query
        # NB = total blocks in the flat paged cache. The recipe's flat_cache SECTION is
        # NB*block_size*(L+R)*2 bytes; for the in-serve synLaunch it MUST equal the live
        # kv_cache[0] size (the serve's num_gpu_blocks), else status=30 (section validation).
        # --num-blocks overrides the capture-minimal MB*B+2 with the live count.
        NB = (args.num_blocks if getattr(args, "num_blocks", None) else MB * B + 2)
        real_blk0 = 2                             # the real latent starts at a NON-zero block
        flat_cache_c = (torch.randn(NB * block_size, L + R) * 0.1)  # decoys everywhere
        bt = torch.zeros(B, MB, dtype=torch.int32)
        for b in range(B):
            for mb in range(MB):
                blk = real_blk0 + b * MB + mb
                # this block's bs rows == the matching slice of query b's latent.
                flat_cache_c[blk * block_size:(blk + 1) * block_size, :] = \
                    latent_pre_c[b, mb * block_size:(mb + 1) * block_size, :]
                bt[b, mb] = blk
        flat_cache = flat_cache_c.contiguous().to(torch.bfloat16).to(dev)
        block_table = bt.contiguous().to(dev)    # int32 [B,MB] (the mla_decode_paged op REQUIRES 2D)
        # SANITY (card-free): the oracle gather of (flat_cache, block_table) == latent_pre_c.
        import numpy as _np
        from mla_decode_oracle import paged_block_gather_table as _pg, MlaDims as _MD
        _dims = _MD(num_heads=N, qk_nope_head_dim=P, qk_rope_head_dim=R,
                    kv_lora_rank=L, v_head_dim=V, rope_interleave=bool(interleave),
                    rope_theta=theta, block_size=block_size)
        _got = _pg(flat_cache_c.float().numpy().astype(_np.float32),
                   bt.numpy().astype(_np.int64), _dims)
        _ref_lat = latent_pre_c.float().numpy().astype(_np.float32)
        _gd = float(_np.linalg.norm(_got - _ref_lat) / (_np.linalg.norm(_ref_lat) + 1e-9))
        print(f"  paged gather  : NB={NB} blocks (block_size={block_size}, MB={MB}, real@blk{real_blk0}+); "
              f"oracle-gather vs latent relNorm={_gd:.2e} ({'EXACT' if _gd == 0 else 'OK' if _gd < 1e-6 else 'MISMATCH'})")
        if _gd > 1e-6:
            print("  >>> FATAL: the paged block-table gather does NOT reconstruct the latent; "
                  "flat_cache/block_table construction is wrong.", file=sys.stderr)
            return 1

    htorch.mark_step()
    print(f"  inputs norm   : q_nope={q_nope.float().norm().item():.4f} "
          f"latent_kv={latent_kv.float().norm().item():.4f} W_UV={W_UV.float().norm().item():.1f}")

    # ---- snapshot cache + set the launch dump (ground-truth addr binding) ----
    before = _snapshot_cache(rcache)
    t_start = time.time()
    dump_path = os.path.join(d, "launch_tensors.tsv")
    os.environ["SYN_DUMP_LAUNCH_TENSORS"] = dump_path
    try:
        if os.path.exists(dump_path):
            os.remove(dump_path)
    except OSError:
        pass

    # CLEAN EAGER capture (NOT HPUGraph; same rationale as the MoE capture: an
    # HPUGraph adds input-copy/output-staging persistent tensors that contaminate the
    # single-OUT mapping). A plain eager forward + mark_step compiles the op's OWN
    # recipe and lands a serialized blob in the recipe disk-cache.
    op_name = "mla_decode_paged" if args.paged else "mla_decode"
    print(f"\n--- capturing the {op_name} island (eager forward; forces GC compile -> cache) ---")
    if args.paged:
        op = torch.ops.hpu_mla_ext.mla_decode_paged
        args_t = (q_nope, q_pe, flat_cache, block_table, W_UK_T, W_UV, q_cos, q_sin,
                  c_cos, c_sin, pad_mask, scale, int(interleave), int(block_size))
    else:
        op = torch.ops.hpu_mla_ext.mla_decode
        args_t = (q_nope, q_pe, latent_kv, W_UK_T, W_UV, q_cos, q_sin, c_cos, c_sin,
                  pad_mask, scale, int(interleave))
    out_t = op(*args_t)
    htorch.mark_step()
    htorch.hpu.synchronize()
    out_ref = out_t.detach().to(torch.bfloat16).cpu().clone()
    print(f"  out_ref       : shape={list(out_ref.shape)} norm={out_ref.float().norm().item():.4f} "
          f"nonzero={int((out_ref != 0).sum())}/{out_ref.numel()}")
    if int((out_ref != 0).sum()) == 0:
        print("  >>> FATAL: eager out_ref is all-zero (degenerate); refusing to write a bad oracle.",
              file=sys.stderr)
        return 1
    if list(out_ref.shape) != [B, N * V]:
        print(f"  >>> FATAL: op returned shape {list(out_ref.shape)}, expected [{B},{N*V}].",
              file=sys.stderr)
        return 1
    # a few more forwards to fully commit the recipe to the cache.
    for _ in range(max(1, args.warmup)):
        _ = op(*args_t)
        htorch.mark_step()
    htorch.hpu.synchronize()
    print("  eager forward OK (the fused mla_decode island compiled).")

    # RECIPE SERIALIZATION to the disk cache:
    #  - LAZY mode (PT_HPU_LAZY_MODE=1, the lazy .so): the lazy graph serializes the
    #    op's GC recipe to _rcache natively on mark_step -- the reliable path (no
    #    LD_PRELOAD needed, eager out_ref readback works). PRIMARY for this capture.
    #  - EAGER mode: the bare-eager custom op may keep its recipe IN-MEMORY only
    #    (verified: a no-preload eager run left _rcache EMPTY; torch.compile graph-
    #    breaks on the custom op so it does NOT compile a cacheable GC graph either).
    #    So EAGER capture needs the lazy .so; we LOUDLY require a serialized blob below.
    if htorch.is_lazy():
        print("  lazy mode: the op's GC recipe serializes to _rcache on mark_step.")
        for _ in range(max(2, args.warmup)):
            _ = op(*args_t)
            htorch.mark_step()
        htorch.hpu.synchronize()
        time.sleep(0.3)   # let the cache writer flush the blob
    else:
        print("  WARN: EAGER mode -- the custom op may not serialize to disk. Re-run with "
              "PT_HPU_LAZY_MODE=1 MLA_DECODE_SO=.../libmla_decode_lazy.so if no blob is found.",
              file=sys.stderr)
        time.sleep(0.3)

    # ---- the SCHEMA-ORDER inputs (the getNextInput order the OpBackend consumes;
    #      recipe input "i" == schema_inputs[i], the primary binding). PAGED inserts
    #      flat_cache + block_table at positions 2,3 (matching mla_decode_paged_hpu's
    #      arg order in mla_decode_backend.cpp), so W_UV is schema_inputs[5]. ----
    if args.paged:
        schema_inputs = [
            ("q_nope", q_nope), ("q_pe", q_pe), ("flat_cache", flat_cache),
            ("block_table", block_table), ("W_UK_T", W_UK_T), ("W_UV", W_UV),
            ("q_cos", q_cos), ("q_sin", q_sin), ("c_cos", c_cos), ("c_sin", c_sin),
            ("pad_mask", pad_mask),
        ]
    else:
        schema_inputs = [
            ("q_nope", q_nope), ("q_pe", q_pe), ("latent_kv", latent_kv),
            ("W_UK_T", W_UK_T), ("W_UV", W_UV), ("q_cos", q_cos), ("q_sin", q_sin),
            ("c_cos", c_cos), ("c_sin", c_sin), ("pad_mask", pad_mask),
        ]
    # ---- ground-truth addr map (only usable if a NON-degenerate launch dump exists;
    #      LD_PRELOAD zeroes the eager output on this build, so the primary path is the
    #      schema-order bind run WITHOUT LD_PRELOAD) ----
    def _dptr(t):
        return int(t.data_ptr())
    addr_to_src = {}
    addr_to_src[_dptr(out_t)] = (out_t, "OUT", "out")
    for label, src in schema_inputs:
        addr_to_src[_dptr(src)] = (src, "IN", label)

    # ---- independent oracle cross-check (the trusted bridge output gate) ----
    rn, ma = _relnorm(out_ref, ref.to(torch.bfloat16), torch)
    REL_TOL = 2.0e-2
    print(f"  out_ref vs fp64 MLA oracle: relNorm={rn:.4e} maxAbs={ma:.4e}  "
          f"({'OK' if rn <= REL_TOL else 'DIVERGED — investigate before trusting the oracle'})")
    if rn > REL_TOL:
        print("  >>> FATAL: captured mla_decode output does NOT match the runnable oracle; "
              "the island is wrong, refusing to write a bad out_ref.", file=sys.stderr)
        return 1

    # ---- locate the serialized mla_decode recipe ----
    # PRIMARY (no LD_PRELOAD): select by the mla_decode tensor SIGNATURE -- the blob
    # with exactly the 10 schema-input sizes + the [B,N*V] OUT (named "0".."10"),
    # uniquely distinguishing it from the oracle's tiny bmm/rope sub-op recipes.
    # SECONDARY: the addr-join (only valid with a non-degenerate LD_PRELOAD dump).
    htorch.hpu.synchronize()
    recipe_out = os.path.join(d, "island.recipe")
    want_in_sizes = sorted(s.contiguous().cpu().view(torch.uint8).numel() for _, s in schema_inputs)
    out_bytes = out_t.detach().contiguous().cpu().view(torch.uint8).numel()   # [B,N*V] bf16

    def _select_by_signature():
        cands = []
        for p in glob.glob(os.path.join(rcache, "**", "*.recipe"), recursive=True):
            if not os.path.isfile(p):
                continue
            try:
                mt = os.path.getmtime(p); sz = os.path.getsize(p)
            except OSError:
                continue
            new_or_touched = (p not in before) or (mt > before.get(p, 0) + 1e-6)
            if new_or_touched and mt >= t_start - 1.0 and sz > 0:
                cands.append((sz, p))
        # FALLBACK: a restored-from-deeper-cache recipe can land with an OLD mtime
        # (and even before our snapshot) on a re-run; the per-capture dir is freshly
        # created, so any recipe present in it belongs to THIS capture. If the time
        # filter found nothing, consider ALL recipes in the rcache (signature still gates).
        if not cands:
            for p in glob.glob(os.path.join(rcache, "**", "*.recipe"), recursive=True):
                if os.path.isfile(p):
                    try:
                        sz = os.path.getsize(p)
                    except OSError:
                        continue
                    if sz > 0:
                        cands.append((sz, p))
        cands.sort(reverse=True)   # the fused MLA recipe is the big one
        from collections import Counter
        want_ctr = Counter(want_in_sizes)
        # the two big weights (W_UK_T, W_UV) uniquely fingerprint the mla_decode recipe.
        big = sorted(want_in_sizes)[-2:]
        best = None
        for _, p in cands:
            try:
                rts = _read_recipe_tensors(p)
            except Exception:  # noqa: BLE001
                continue
            in_ctr = Counter(t["nbytes"] for t in rts if t["is_input"])
            has_out = any((not t["is_input"]) and t["nbytes"] == out_bytes for t in rts)
            # exact match (bare-eager: 10 inputs) -> definitive.
            if in_ctr == want_ctr and has_out:
                return p, rts
            # superset match (torch.compile may add graph input-copy tensors) -> the
            # recipe that CONTAINS all 10 schema input sizes + both big weights + OUT.
            contains_all = all(in_ctr.get(nb, 0) >= want_ctr[nb] for nb in want_ctr)
            if contains_all and has_out and all(in_ctr.get(b, 0) >= 1 for b in big):
                if best is None or len(rts) < best[1]:   # prefer the leanest superset
                    best = (p, len(rts), rts)
        if best is not None:
            print(f"  mla-select    : SUPERSET signature match ({best[1]} tensors; torch.compile "
                  "may have added graph input-copies)")
            return best[0], best[2]
        return None, None

    have_recipe = False
    gt_name_to_addr = None
    recipe_tensors = None
    recipe_blob, recipe_tensors = _select_by_signature()
    if recipe_blob:
        shutil.copyfile(recipe_blob, recipe_out)
        print(f"\n  island.recipe : SIGNATURE-selected mla blob {recipe_blob} "
              f"({os.path.getsize(recipe_out)} bytes, {len(recipe_tensors)} tensors)")
        have_recipe = True
    else:
        # secondary: addr-join (needs a valid dump), else newest-largest blob.
        recipe_blob, recipe_tensors, gt_name_to_addr = _select_mla_recipe(
            rcache, before, t_start, dump_path, addr_to_src)
        if recipe_blob:
            shutil.copyfile(recipe_blob, recipe_out)
            print(f"\n  island.recipe : addr-joined mla blob {recipe_blob} "
                  f"({os.path.getsize(recipe_out)} bytes, {len(recipe_tensors)} tensors)")
            have_recipe = True
        else:
            recipe_blob = _newest_recipe_blob(rcache, before, t_start)
            recipe_tensors = gt_name_to_addr = None
            if recipe_blob:
                shutil.copyfile(recipe_blob, recipe_out)
                print(f"\n  island.recipe : FALLBACK newest blob {recipe_blob} "
                      f"({os.path.getsize(recipe_out)} bytes) — signature+addr-join failed",
                      file=sys.stderr)
                have_recipe = True
    if not have_recipe:
        print("\n  WARN: NO mla_decode recipe blob found in the cache.", file=sys.stderr)
        return 1

    if recipe_tensors is None:
        try:
            recipe_tensors = _read_recipe_tensors(recipe_out)
        except Exception as ex:  # noqa: BLE001
            print(f"  >>> FATAL: could not read recipe tensors ({ex}).", file=sys.stderr)
            return 1
    print(f"  recipe tensors: {len(recipe_tensors)} launch tensors")
    for t in recipe_tensors:
        print(f"      id{t['id']:>4} name={t['name']:>6} "
              f"{'IN ' if t['is_input'] else 'OUT'} dtype={t['dtype']:>3} dims={t['dims']} "
              f"nbytes={t['nbytes']}")

    # ---- bind recipe tensors -> staged sources ----
    # PRIMARY: schema-order (recipe input "i" == schema_inputs[i]; size-XCHECKed). This
    # needs NO launch dump, so it runs WITHOUT LD_PRELOAD (the build that zeroes eager
    # output under the interposer). SECONDARY: the ground-truth addr-join IF a valid
    # (non-degenerate) dump exists -- used as an independent CONFIRMATION of the schema
    # bind when available.
    bindings = out_name = None
    try:
        bindings, out_name = _bind_by_schema_order(recipe_tensors, schema_inputs, out_bytes)
        print(f"  binding       : SCHEMA-ORDER (recipe input i == schema_inputs[i], "
              f"size-XCHECKed; {len(bindings)} tensors; out='{out_name}')")
    except Exception as ex:  # noqa: BLE001
        print(f"  WARN: schema-order binding failed ({ex}); trying ground-truth addr-join.",
              file=sys.stderr)
        try:
            if not gt_name_to_addr:
                raise RuntimeError("no matched launch block (no valid addr map)")
            bindings, out_name = _bind_from_launch_dump(
                recipe_tensors, gt_name_to_addr, addr_to_src, out_bytes)
            print(f"  binding       : GROUND-TRUTH addr-join ({len(bindings)} tensors; out='{out_name}')")
        except Exception as ex2:  # noqa: BLE001
            print(f"  >>> FATAL: recipe<->staged binding failed: {ex2}", file=sys.stderr)
            return 1

    # Independent CONFIRMATION: if a valid non-degenerate addr-join map is available,
    # check it agrees with the schema bind on every input (defense in depth).
    if gt_name_to_addr:
        try:
            agree = 0; checked = 0
            sm = {nm: src for nm, role, nb, src in bindings if role == "IN"}
            for nm, addr in gt_name_to_addr.items():
                if addr in addr_to_src and nm in sm:
                    checked += 1
                    src2, role2, label2 = addr_to_src[addr]
                    if int(sm[nm].data_ptr()) == int(src2.data_ptr()):
                        agree += 1
            if checked:
                print(f"  addr-join xchk: {agree}/{checked} inputs agree with the schema bind "
                      f"({'CONFIRMED' if agree == checked else 'DISAGREE — investigate'})")
        except Exception:  # noqa: BLE001
            pass

    # ---- write the bins + out_ref + manifest ----
    manifest_lines = []
    wrote_in = 0
    for nm, role, nbytes, src in bindings:
        if role in ("OUT", "OUT_SCRATCH"):
            manifest_lines.append((nm, nbytes, role))
            continue
        wb = _save_bin(os.path.join(d, f"{nm}.bin"), src, torch)
        if wb != nbytes:
            print(f"  >>> FATAL: staged bytes {wb} != recipe IN '{nm}' nbytes {nbytes} "
                  "(size class mismatch — binding is wrong).", file=sys.stderr)
            return 1
        manifest_lines.append((nm, nbytes, "IN_FILE"))
        wrote_in += 1

    ob_final = _save_bin(os.path.join(d, "out_ref.bin"), out_ref, torch)
    print(f"  out_ref.bin   : wrote {ob_final} bytes, norm={out_ref.float().norm().item():.4f}")

    with open(os.path.join(d, "manifest.txt"), "w") as f:
        f.write(f"# island=mla quant=bf16 op={op_name} interleave={interleave}\n")
        f.write(f"# N={N} P={P} R={R} L={L} V={V} B={B} S={S}  fused MLA-decode attention island "
                f"(out [B,N*V]={B}x{N*V} bf16)\n")
        f.write("# name\tnbytes\trole  (name == the RECIPE's own launch-tensor name)\n")
        for nm, nb, role in manifest_lines:
            f.write(f"{nm}\t{nb}\t{role}\n")
    print(f"\n  wrote         : {wrote_in} IN bins + out_ref.bin + manifest.txt under {d}")

    # ---- final gate: deserialize-validate (the exact check route2_chain*.c make) ----
    ok = True
    try:
        rts2 = _read_recipe_tensors(recipe_out)
        names2 = {t["name"] for t in rts2}
        for nm, role, nbytes, src in bindings:
            if role == "IN" and nm not in names2:
                print(f"  >>> FATAL: written IN '{nm}' not a recipe tensor on re-deserialize.", file=sys.stderr)
                ok = False
            if role == "IN" and not os.path.isfile(os.path.join(d, f"{nm}.bin")):
                print(f"  >>> FATAL: missing {nm}.bin for recipe IN.", file=sys.stderr)
                ok = False
        # the OUT must exist as a recipe tensor too
        if out_name not in names2:
            print(f"  >>> FATAL: OUT '{out_name}' not a recipe tensor on re-deserialize.", file=sys.stderr)
            ok = False
        print(f"  deserialize-validate: {'PASS' if ok else 'FAIL'} "
              f"({len(rts2)} tensors re-read; all written INs + OUT match recipe names)")
    except Exception as ex:  # noqa: BLE001
        print(f"  >>> FATAL: deserialize-validate failed ({ex}).", file=sys.stderr)
        ok = False

    print("\n=== MLA ISLAND CAPTURE SUMMARY ===")
    print(f"  island.recipe : {'PRESENT' if have_recipe else 'MISSING'}")
    print(f"  manifest names: RECIPE-OWN (harness-ready)")
    print(f"  out_ref oracle: relNorm {rn:.2e} vs fp64 runnable MLA decode (the P2 source)")
    print(f"  out_bytes     : {out_bytes} ([B,N*V] bf16; INDEP-chained in the 4-type layer)")
    if ok:
        print("\n  >>> MLA CAPTURE COMPLETE. The attention island is harness-ready for the\n"
              "      full 4-type decode-layer chain: norm -> MLA -> norm -> MoE.")
    else:
        print("\n  >>> MLA CAPTURE INCOMPLETE (see FATAL above).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
