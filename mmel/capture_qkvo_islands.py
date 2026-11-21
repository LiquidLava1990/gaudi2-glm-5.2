"""capture_qkvo_islands.py — MLA q/kv/o PROJECTION ISLANDS for the MMEL chain.

    *** RUNS ON THE HPU BOX, IN-CONTAINER (THE CAPTURE RUNS LATER). ***
    This helper is the PROJECTION sibling of capture_norm_island.py (the RMSNorm
    island) and capture_routed_island.py (the int4 routed-MoE island). It captures
    the GEMM projections of a GLM-5.2 MLA decode layer — the q / kv / o linear
    projections — each as ITS OWN GC island, so the FED full decoder layer
    (input_norm -> q/kv-proj -> MLA-attn -> o-proj -> post_attn_norm -> MoE) can be
    chained island-by-island once all islands are captured.

    *** CARD-FREE STATUS ***: this file is WRITTEN + py_compile-checked card-free,
    with an INDEPENDENT CPU fp32 oracle for each projection (validated card-free in
    __main__ via --selfcheck, which needs NO habana/torch-hpu). The actual capture
    (the eager+lazy forward + mark_step that forces the bridge to JIT-compile +
    serialize the GEMM recipe into the recipe disk-cache) RUNS ON-CARD, fired the
    instant a card frees. It does NOT touch
    capture_routed_island.py / route2_chain*.c / capture_mla_island.py — NEW file.

WHICH PROJECTIONS (pinned to the RUNNABLE MLA forward, NOT the paper):
    The runnable MLA layer is MultiHeadLatentAttentionWrapper.forward
    (_src/vllm_attn/mla.py:119-181) + HPUMLAAttention (_src/vllm_gaudi/attention/
    oot_mla.py). The projections are plain nn.Linear GEMMs (bias-free in the
    DeepSeek/GLM lineage); in the served int4-experts-AutoRound scheme they are the
    "fp8-other" GEMMs (the experts are int4; attention projections stay fp8/bf16).

    GLM-5.2 has q_lora_rank=2048 -> it uses the q-LoRA path (mla.py:128-145):
        fused_qkv_a_proj : [M,H=6144]   -> [M, q_lora+kv_lora+qk_rope = 2624]
                           then split -> q_c[M,2048] | kv_lora[M,576]
        q_b_proj         : [M,2048]     -> [M, N*qk_head = 16384]
        kv_a (== the kv slice of fused_qkv_a_proj's output; captured as the
              standalone kv_a_proj_with_mqa GEMM [M,H] -> [M,576] for the non-LoRA
              models, AND as the kv_b_proj below for the absorb-source weight)
        kv_b_proj        : [M, kv_lora=512] -> [M, N*(qk_nope+v) = 28672]
        o_proj           : [M, N*v = 16384] -> [M, H = 6144]
    Non-LoRA models (q_lora_rank is None) use q_proj : [M,H] -> [M,N*qk_head] and
    kv_a_proj_with_mqa : [M,H] -> [M,kv_lora+qk_rope]. This helper parameterises on
    q_lora presence so BOTH paths are coverable.

THE PROJECTION ISLANDS (each its own 4-file contract dir; --proj selects one):
    --proj q   -> cap_qproj/   the q projection.  LoRA: q_b_proj [M,2048]->[M,16384];
                               non-LoRA: q_proj  [M,H]->[M,N*qk_head].
    --proj kv  -> cap_kvproj/  the kv projection.  Default kv_b_proj (the absorb-source
                               GEMM [M,512]->[M,28672], the decode-critical weight);
                               --kv-which a captures kv_a [M,H]->[M,kv_lora+qk_rope].
    --proj o   -> cap_oproj/   o_proj [M,N*v=16384]->[M,H=6144].
    --proj qkv_a -> cap_qkva/  fused_qkv_a_proj (q-LoRA path) [M,H=6144]->[M,2624]
                               (= q_lora 2048 + kv_lora 512 + qk_rope 64), BIAS-FREE,
                               REPLICATED (disable_tp; NOT head-sharded -> capture once).

WHAT EACH EMITS — the SAME 4-file contract route2_chain.c / route2_chain_multi.c
consume (byte-identical to capture_norm_island.py, so the type-agnostic harness
loads a projection island with zero new parsing):
    <dir>/island.recipe   — synRecipeSerialize() of the bridge-compiled GEMM recipe.
    <dir>/manifest.txt    — header '# island=<proj>proj quant=bf16 op=linear ...' then
                            one line per recipe LAUNCH tensor: <name>\t<nbytes>\t<role>
                            (role in {IN_FILE, OUT, OUT_SCRATCH}; <name> == the
                            RECIPE's own tensor name — the harness binds by name).
    <dir>/<name>.bin      — raw device-layout bytes for each IN tensor (activation,
                            weight, [bias]) under the recipe's own tensor name.
    <dir>/out_ref.bin     — the bridge's byte-exact projection output (the P2 oracle).

GROUND-TRUTH binding mirrors the norm capture: libsynfence (LD_PRELOAD) dumps the
bridge's launch-tensor array (name->addr) when SYN_DUMP_LAUNCH_TENSORS is set; we
join address->staged-tensor. Falls back to a DIMS bind (the activation is the IN
whose last dim == in_features; the weight is the 2-D IN [out,in]; the bias is the
1-D IN [out]) — unambiguous for a single Linear GEMM. The on-card byte-exact gate
(out == out_ref) in the chain harness is the final arbiter.

USAGE (ON THE BOX, FREE card, IN-CONTAINER — RUNS LATER):
  # PT_HPU_LAZY_MODE=1 is REQUIRED: it forces the lazy bridge, so a plain eager forward
  # + mark_step JIT-compiles + SERIALIZES the GEMM recipe into _rcache (NO torch.compile
  # /dynamo — its _recipe_compiler_C.so is broken in vllm-gaudi:next). --M 32 = c32.
  PT_HPU_LAZY_MODE=1 python $HOME/AI/mmel/capture_qkvo_islands.py --proj q  --M 32 --dir $HOME/AI/mmel/cap_qproj_m32
  PT_HPU_LAZY_MODE=1 python $HOME/AI/mmel/capture_qkvo_islands.py --proj kv --M 32 --dir $HOME/AI/mmel/cap_kvproj_m32
  PT_HPU_LAZY_MODE=1 python $HOME/AI/mmel/capture_qkvo_islands.py --proj o  --M 32 --dir $HOME/AI/mmel/cap_oproj_m32
  PT_HPU_LAZY_MODE=1 python $HOME/AI/mmel/capture_qkvo_islands.py --proj qkv_a --M 32 --dir $HOME/AI/mmel/cap_qkva_m32
  # dims auto-resolve from --config (a GLM config.json) or default to GLM-5.2.
  # qkv_a is REPLICATED (not head-sharded) -> capture ONCE; NO --N / per-rank needed.

  # PER-RANK (TP=8) HEAD-SHARDED captures: --N 8 (= num_attention_heads/TP) scales the
  # out/in features of the head-sharded projections (GLM-5.2 head dims qk_nope=192,
  # qk_rope=64, v=256 => q_b out = N*256, o_proj in = N*256: N=8 -> 2048, N=64 -> 16384):
  PT_HPU_LAZY_MODE=1 python $HOME/AI/mmel/capture_qkvo_islands.py --proj q --N 8 --M 32 --dir $HOME/AI/mmel/cap_qproj_m32_tp8
  PT_HPU_LAZY_MODE=1 python $HOME/AI/mmel/capture_qkvo_islands.py --proj o --N 8 --M 32 --dir $HOME/AI/mmel/cap_oproj_m32_tp8

CARD-FREE SELF-CHECK (no habana; validates the CPU oracle for ALL 3 projections):
  python $HOME/AI/mmel/capture_qkvo_islands.py --selfcheck
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time


# ============================================================================
# Recipe disk-cache env MUST be set BEFORE habana_frameworks import (bridge reads
# it at import). Byte-identical to capture_norm_island.py / capture_routed_island.py.
# ============================================================================
def _pre_import_cache_config():
    d = "/tmp/mmel_qkvo"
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


# Only configure the cache when actually capturing (NOT for --selfcheck, which must
# stay habana-free and side-effect-free). We still parse --dir cheaply here.
if "--selfcheck" not in sys.argv:
    _CAPTURE_DIR, _RCACHE_DIR = _pre_import_cache_config()
else:
    _CAPTURE_DIR, _RCACHE_DIR = os.path.abspath("/tmp/mmel_qkvo"), ""


# synDataType -> bytes/element (synapse_common_types.h; identical map to the norm /
# MoE captures). bf16==2, float==4, int==4 (enum 16? no -> int32 is enum 16). We
# keep the same conservative map; the GEMM recipe tensors are bf16 (2) + maybe fp32.
_SYN_DTYPE_BYTES = {
    0: 0, 1: 1, 2: 2, 4: 4, 8: 2, 16: 4, 32: 1, 64: 1, 128: 1,
    256: 2, 512: 2, 1024: 4, 8192: 1, 16384: 1,
}


# ============================================================================
# GLM-5.2 MLA projection dims (resolved from a config.json when given, else the
# DESIGN defaults). These are the SAME numbers exec_config.ExecConfig.from_hf
# resolves; we keep this helper torch/habana-free so --selfcheck needs nothing.
# ============================================================================
class ProjDims:
    """Resolved MLA projection dims + the in/out feature size of each projection."""

    def __init__(self, hidden_size, num_heads, q_lora_rank, kv_lora_rank,
                 qk_nope_head_dim, qk_rope_head_dim, v_head_dim):
        self.H = int(hidden_size)
        self.N = int(num_heads)
        self.q_lora_rank = None if q_lora_rank is None else int(q_lora_rank)
        self.L = int(kv_lora_rank)
        self.P = int(qk_nope_head_dim)
        self.R = int(qk_rope_head_dim)
        self.V = int(v_head_dim)
        self.qk_head_dim = self.P + self.R
        self.q_out = self.N * self.qk_head_dim          # N*qk_head (16384 for GLM)
        self.kv_b_out = self.N * (self.P + self.V)      # N*(qk_nope+v) (28672 for GLM)
        self.kv_a_out = self.L + self.R                 # kv_lora+qk_rope (576 for GLM)
        self.o_in = self.N * self.V                     # N*v (16384 for GLM)
        # fused_qkv_a_proj (q-LoRA path only): the REPLICATED (disable_tp) down-proj
        # H -> [q_lora_rank | kv_lora+qk_rope]; bias-FREE. 2048+576 = 2624 for GLM-5.2.
        # None for non-LoRA models (no fused A; proj_io guards on has_q_lora).
        self.qkv_a_out = (None if self.q_lora_rank is None
                          else self.q_lora_rank + self.kv_a_out)

    @property
    def has_q_lora(self) -> bool:
        return self.q_lora_rank is not None

    def override_heads(self, num_heads: int) -> None:
        """Override N (attention heads) for a PER-RANK (TP) capture: N = num_heads / TP
        (GLM-5.2 TP=8 -> N=8). Recomputes ONLY the HEAD-SHARDED projection feature sizes
        (q_b/q out_features ``q_out``, kv_b out_features ``kv_b_out``, o_proj in_features
        ``o_in`` — each ``N * head_dim``). The REPLICATED dims are TP-invariant and stay
        untouched: ``kv_a_out`` (L+R, the kv_a_proj_with_mqa / fused-A's kv part) and
        ``qkv_a_out`` (q_lora + kv_a_out, the fused_qkv_a down-proj). So at N=8 vs the
        full N=64: q_out 2048 vs 16384, kv_b_out 3584 vs 28672, o_in 2048 vs 16384;
        qkv_a_out stays 2624 (capture ONCE, replicated)."""
        self.N = int(num_heads)
        self.q_out = self.N * self.qk_head_dim       # N*(qk_nope+qk_rope) = N*256 (GLM)
        self.kv_b_out = self.N * (self.P + self.V)   # N*(qk_nope+v) = N*448 (GLM)
        self.o_in = self.N * self.V                  # N*v = N*256 (GLM)

    def proj_io(self, proj: str, kv_which: str = "b") -> tuple[int, int, str]:
        """Return (in_features, out_features, name) for the selected projection."""
        if proj == "q":
            if self.has_q_lora:
                return self.q_lora_rank, self.q_out, "q_b_proj"
            return self.H, self.q_out, "q_proj"
        if proj == "qkv_a":
            # fused_qkv_a_proj: the REPLICATED (disable_tp) down-proj of the q-LoRA MLA
            # path -- H -> [q_lora_rank | kv_lora+qk_rope]; BIAS-FREE
            # (DeepSeekV2FusedQkvAProjLinear(..., bias=False); deepseek_v2.py:831,928-933).
            # GLM-5.2: 6144 -> 2048+512+64 = 2624. Not head-sharded => capture ONCE.
            if not self.has_q_lora:
                raise ValueError(
                    "[capture_qkvo] proj 'qkv_a' needs a q-LoRA model (q_lora_rank set); "
                    "non-LoRA models have no fused A -> use --proj kv --kv-which a "
                    "(kv_a_proj_with_mqa).")
            return self.H, self.qkv_a_out, "fused_qkv_a_proj"
        if proj == "kv":
            if kv_which == "a":
                return self.H, self.kv_a_out, "kv_a_proj_with_mqa"
            return self.L, self.kv_b_out, "kv_b_proj"
        if proj == "o":
            return self.o_in, self.H, "o_proj"
        raise ValueError(f"[capture_qkvo] unknown proj {proj!r} (expected q|kv|o|qkv_a).")


# DESIGN defaults: GLM-5.2 (q_lora 2048, kv_lora 512, qk_nope 192, qk_rope 64, v 256,
# 64 heads, hidden 6144) — the exec_config knob table / real config.json.
GLM52_PROJ = ProjDims(hidden_size=6144, num_heads=64, q_lora_rank=2048,
                      kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
                      v_head_dim=256)


def _dims_from_config(path: str | None) -> ProjDims:
    if not path:
        return GLM52_PROJ
    with open(path) as f:
        c = json.load(f)
    # unwrap a nested text_config (Kimi-style) the same way exec_config does.
    llm = c.get("text_config", c) if isinstance(c, dict) else c
    return ProjDims(
        hidden_size=llm["hidden_size"],
        num_heads=llm["num_attention_heads"],
        q_lora_rank=llm.get("q_lora_rank"),
        kv_lora_rank=llm["kv_lora_rank"],
        qk_nope_head_dim=llm["qk_nope_head_dim"],
        qk_rope_head_dim=llm["qk_rope_head_dim"],
        v_head_dim=llm["v_head_dim"],
    )


# ============================================================================
# THE INDEPENDENT CPU fp32 ORACLE for a Linear projection. This is the TRUSTED
# reference the captured recipe's output is compared to (the P2 source). It is the
# runnable proj math: nn.Linear computes y = x @ W.T (+ b), W is [out,in]. Pure
# numpy/fp32 -> torch-free, so --selfcheck validates it card-free.
# ============================================================================
def linear_oracle_np(x, weight, bias=None):
    """y = x @ weight.T (+ bias), fp32. x [...,in], weight [out,in], bias [out].

    This is EXACTLY torch.nn.functional.linear (the runnable proj GEMM). Returns
    fp32 numpy. The on-card capture rounds to bf16; the bf16 band (<2e-2) is the
    gate, the same tolerance the norm capture uses for its bf16 recipe."""
    import numpy as np
    xf = np.asarray(x, dtype=np.float64)
    wf = np.asarray(weight, dtype=np.float64)
    if wf.ndim != 2:
        raise ValueError(f"[capture_qkvo] weight must be 2D [out,in], got {wf.shape}.")
    if xf.shape[-1] != wf.shape[1]:
        raise ValueError(
            f"[capture_qkvo] x last dim {xf.shape[-1]} != weight in {wf.shape[1]}.")
    y = xf @ wf.T
    if bias is not None:
        bf = np.asarray(bias, dtype=np.float64)
        if bf.shape != (wf.shape[0],):
            raise ValueError(
                f"[capture_qkvo] bias {bf.shape} != [out={wf.shape[0]}].")
        y = y + bf
    return y


# ============================================================================
# ctypes -> libSynapse: read the RECIPE's OWN launch-tensor names. Byte-identical
# to capture_norm_island.py (so the names == what route2_chain*.c will see).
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
            shape = []
            nelem = 1
            have = False
            for dd in range(min(dims, HABANA_DIM_MAX)):
                ext = int(info[i].tensorMaxSize[dd])
                if ext == 0:
                    continue
                shape.append(ext)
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
                            dtype=dt, dims=dims, shape=shape, nelem=nelem,
                            nbytes=nelem * w))
        out.sort(key=lambda t: t["id"])
        return out
    finally:
        syn.synRecipeDestroy(recipe)


def _parse_launch_dump(dump_path):
    """Parse libsynfence's launch dump (one block per launch). Identical to the
    norm capture's parser."""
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
# Select the GEMM (linear/matmul) recipe blob. A Linear forward compiles ONE GEMM
# recipe: an activation IN [M,in] (or [M,1,in]/[1,M,in]), a weight IN [out,in], an
# optional bias IN [out], and an activation OUT [M,out]. We prefer a tensorId join
# to the launch dump (ground truth) else select by signature (the recipe whose
# tensors match {one IN with last-dim==in, one 2D IN [out,in], one OUT with
# last-dim==out}). Mirrors capture_norm_island._select_norm_recipe.
# ============================================================================
def _select_gemm_recipe(rcache, before_snap, t_start, dump_path, addr_to_src,
                        in_feat, out_feat, out_bytes, w_bytes):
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
        if os.environ.get("MMEL_SELECT_DEBUG"):
            print(f"  [sel-dbg] {os.path.basename(p)[:24]} sz={sz} mt={mt:.1f} "
                  f"t_start={t_start:.1f} new={new_or_touched} "
                  f"keep={new_or_touched and mt >= t_start - 1.0 and sz > 0}", file=sys.stderr)
        if new_or_touched and mt >= t_start - 1.0 and sz > 0:
            cands.append((sz, p))
    # FALLBACK: torch.compile restores a previously-compiled graph from a deeper
    # compile cache into _rcache with its ORIGINAL mtime (and possibly BEFORE our
    # snapshot), so the new_or_touched/t_start filter can drop the real GEMM blob on a
    # re-run. The per-capture dir was freshly created, so ANY recipe present in this
    # rcache belongs to THIS capture -> if the time filter found nothing, consider all.
    if not cands:
        if os.environ.get("MMEL_SELECT_DEBUG"):
            print("  [sel-dbg] time filter empty -> FALLBACK to all recipes in rcache", file=sys.stderr)
        for p in glob.glob(os.path.join(rcache, "**", "*.recipe"), recursive=True):
            if os.path.isfile(p):
                try:
                    sz = os.path.getsize(p)
                except OSError:
                    continue
                if sz > 0:
                    cands.append((sz, p))
    cands.sort()
    if os.environ.get("MMEL_SELECT_DEBUG"):
        print(f"  [sel-dbg] {len(cands)} candidate recipe(s) after time/size filter", file=sys.stderr)
        for _, p in cands:
            try:
                rts = _read_recipe_tensors(p)
                hw = any(t["is_input"] and t["dims"] == 2 and t["nbytes"] == w_bytes
                         and out_feat in t["shape"] and in_feat in t["shape"] for t in rts)
                ho = any((not t["is_input"]) and t["nbytes"] == out_bytes for t in rts)
                print(f"  [sel-dbg]   {os.path.basename(p)[:24]}: {len(rts)} tensors hw={hw} ho={ho}", file=sys.stderr)
            except Exception as e:  # noqa: BLE001
                print(f"  [sel-dbg]   {os.path.basename(p)[:24]}: READ FAILED {e}", file=sys.stderr)

    our_addrs = set(addr_to_src.keys())

    def _looks_like_gemm(rts):
        # weight: a 2D IN of w_bytes carrying BOTH feature dims ([out,in] OR the
        # torch.compile transposed [in,out] -- both contain out_feat AND in_feat).
        # OUT: the compared activation output, identified by BYTES (== out_bytes) so
        # the M=1 transposed layout ([out,M] with shape[-1]==M==1, last-dim != out_feat)
        # is matched too. The weight (w_bytes) is never confused with the OUT (out_bytes)
        # because w_bytes = out*in*2 >> out_bytes = out*M*2 for M=1.
        has_w = any(t["is_input"] and t["dims"] == 2 and t["nbytes"] == w_bytes
                    and (out_feat in t["shape"]) and (in_feat in t["shape"])
                    for t in rts)
        has_out = any((not t["is_input"]) and t["nbytes"] == out_bytes for t in rts)
        return has_w and has_out

    # ground-truth tensorId join (preferred)
    best = None
    for _, p in cands:
        try:
            rts = _read_recipe_tensors(p)
        except Exception:  # noqa: BLE001
            continue
        if not _looks_like_gemm(rts):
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
            if joined > 0 and joined >= n_in and (best is None or joined > best[0]):
                best = (joined, p, rts, recipename_to_addr)
    if best is not None:
        print(f"  gemm-select   : tensorId-joined {best[0]} recipe tensors to our buffers")
        return best[1], best[2], best[3]

    # signature selection (eager+lazy path: addr_to_src is empty, no ground-truth join).
    for _, p in cands:
        try:
            rts = _read_recipe_tensors(p)
        except Exception:  # noqa: BLE001
            continue
        if _looks_like_gemm(rts):
            print(f"  gemm-select   : signature-matched {p} "
                  f"({len(rts)} tensors: weight[out,in] + activation out)")
            return p, rts, None
    return None, None, None


def _bind_gemm_by_dims(recipe_tensors, x_src, w_src, b_src, in_feat, out_feat,
                       out_bytes, w_bytes):
    """Bind the GEMM recipe tensors to staged sources by DIMS/shape (the
    torch.compile path): the 2D IN [out,in] is the weight; the IN whose last dim ==
    in_feat (and is not the weight) is the activation; a 1D IN [out] is the bias;
    the OUT whose last dim == out_feat is the compared output. LOUD on ambiguity."""
    # activation bytes = M*in*2; with out_bytes = M*out*2 -> M*2 = out_bytes/out_feat.
    x_bytes = (out_bytes // out_feat) * in_feat if out_feat else 0
    bias_bytes = (out_bytes // out_feat) // 1 * 0 + out_feat * 2  # [out] bf16
    bindings = []
    out_name = None
    n_w = n_x = n_b = 0
    for t in recipe_tensors:
        nm = t["name"]
        if t["is_input"]:
            # Identify by BYTES (M=1-robust against the torch.compile transposed
            # [in,out]/[in,M] layout where shape[-1]==M==1, not the feature dim).
            is_w = (t["dims"] == 2 and t["nbytes"] == w_bytes
                    and in_feat in t["shape"] and out_feat in t["shape"])
            is_b = (not is_w) and b_src is not None and t["nbytes"] == bias_bytes \
                and (out_feat in t["shape"])
            is_x = (not is_w) and (not is_b) and t["nbytes"] == x_bytes \
                and (in_feat in t["shape"])
            if is_w:
                bindings.append((nm, "IN", t["nbytes"], w_src)); n_w += 1
            elif is_b:
                bindings.append((nm, "IN", t["nbytes"], b_src)); n_b += 1
            elif is_x:
                bindings.append((nm, "IN", t["nbytes"], x_src)); n_x += 1
            else:
                raise RuntimeError(
                    f"GEMM recipe IN '{nm}' shape={t['shape']} dims={t['dims']} "
                    f"nbytes={t['nbytes']} matches neither weight[{w_bytes}B,out={out_feat},"
                    f"in={in_feat}] nor activation[{x_bytes}B] nor bias[{bias_bytes}B]; "
                    f"recipe unexpected.")
        else:
            # the compared OUT == the activation output (out_bytes); any other OUT is
            # workspace/scratch. Byte-match, not last-dim, for the M=1 transpose.
            if t["nbytes"] == out_bytes and out_name is None:
                out_name = nm
                bindings.append((nm, "OUT", t["nbytes"], None))
            else:
                bindings.append((nm, "OUT_SCRATCH", t["nbytes"], None))
    if n_w != 1 or n_x != 1:
        raise RuntimeError(
            f"GEMM recipe should have exactly 1 weight + 1 activation IN (got "
            f"weight={n_w} activation={n_x} bias={n_b}); recipe shape unexpected.")
    if out_name is None:
        raise RuntimeError(f"no OUT of {out_bytes} bytes found for the GEMM bind.")
    return bindings, out_name


def _bind_from_launch_dump(recipe_tensors, name_to_addr, addr_to_src, out_feat):
    """Ground-truth bind via the launch dump's name->addr + our addr->tensor. The
    compared OUT is the launched OUT whose last dim == out_feat; any other OUT is
    OUT_SCRATCH. Mirrors capture_norm_island._bind_from_launch_dump."""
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
                if t["shape"] and t["shape"][-1] == out_feat and out_name is None:
                    out_name = nm
                    bindings.append((nm, "OUT", t["nbytes"], None))
                else:
                    bindings.append((nm, "OUT_SCRATCH", t["nbytes"], None))
            else:
                bindings.append((nm, "IN", t["nbytes"], src))
            continue
        if not t["is_input"]:
            role = "OUT" if (t["shape"] and t["shape"][-1] == out_feat and out_name is None) \
                else "OUT_SCRATCH"
            if role == "OUT":
                out_name = nm
            bindings.append((nm, role, t["nbytes"], None))
            continue
        raise RuntimeError(
            f"recipe IN tensor '{nm}' ({t['nbytes']} B) was not launched -> no ground-truth source.")
    if out_name is None:
        for i, (nm, role, nb, src) in enumerate(bindings):
            if role in ("OUT", "OUT_SCRATCH"):
                bindings[i] = (nm, "OUT", nb, None); out_name = nm; break
    if out_name is None:
        raise RuntimeError("no OUT tensor to compare")
    print(f"  launch-join   : {n_joined}/{len(recipe_tensors)} recipe tensors joined "
          f"(compared out='{out_name}')")
    return bindings, out_name


# ============================================================================
# CARD-FREE SELF-CHECK: validate the CPU oracle for ALL three projections against
# an INDEPENDENT per-row dot-product reference (no torch, no habana). This is the
# load-bearing card-free gate for deliverable 2's oracle.
# ============================================================================
def selfcheck(verbose: bool = True) -> int:
    import numpy as np
    rng = np.random.default_rng(0)
    dims = GLM52_PROJ
    families = [("GLM-5.2", GLM52_PROJ)]
    # also exercise a non-LoRA dim set to cover the q_proj / kv_a path.
    families.append(("non-LoRA-GQAish",
                     ProjDims(hidden_size=4096, num_heads=32, q_lora_rank=None,
                              kv_lora_rank=512, qk_nope_head_dim=128,
                              qk_rope_head_dim=64, v_head_dim=128)))
    failures = []
    for fam, d in families:
        combos = [("q", "b"), ("kv", "b"), ("kv", "a"), ("o", "b")]
        if d.has_q_lora:           # fused_qkv_a_proj exists ONLY on q-LoRA models
            combos.append(("qkv_a", "b"))
        for proj, kvw in combos:
            in_f, out_f, name = d.proj_io(proj, kvw)
            M = 3
            x = (rng.standard_normal((M, in_f)) * 0.1).astype(np.float32)
            W = (rng.standard_normal((out_f, in_f)) * (1.0 / np.sqrt(in_f))).astype(np.float32)
            bias = (rng.standard_normal((out_f,)) * 0.05).astype(np.float32)
            for with_bias in (False, True):
                y = linear_oracle_np(x, W, bias if with_bias else None)
                # INDEPENDENT reference: explicit per-(m,o) dot product (no @).
                ref = np.zeros((M, out_f), dtype=np.float64)
                for m in range(M):
                    for o in range(out_f):
                        ref[m, o] = float(np.dot(x[m].astype(np.float64),
                                                 W[o].astype(np.float64)))
                        if with_bias:
                            ref[m, o] += float(bias[o])
                den = np.linalg.norm(ref)
                rn = float(np.linalg.norm(y - ref) / (den + 1e-12))
                tag = f"{fam}/{name}{'+bias' if with_bias else ''}"
                if not (rn < 1e-12):
                    failures.append(f"{tag}: linear oracle relNorm {rn:.2e} >= 1e-12")
                if verbose:
                    print(f"  {tag:34s} in={in_f:>5} out={out_f:>5}  "
                          f"oracle vs dot-product relNorm={rn:.2e}")
    if failures:
        print("\n>>> SELF-CHECK FAILED:\n  - " + "\n  - ".join(failures), file=sys.stderr)
        return 1
    if verbose:
        print("\nSELF-CHECK PASS: the linear CPU oracle == an independent per-row "
              "dot-product, all q/kv/o projections (LoRA + non-LoRA dims).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selfcheck", action="store_true",
                    help="card-free: validate the CPU oracle for all 3 projections (no habana).")
    ap.add_argument("--proj", choices=("q", "kv", "o", "qkv_a"),
                    help="which projection island to capture (qkv_a = the fused qkv-a "
                         "down-proj of the q-LoRA path: bias-free, replicated).")
    ap.add_argument("--kv-which", choices=("a", "b"), default="b",
                    help="for --proj kv: 'b'=kv_b_proj (absorb source, default), 'a'=kv_a_proj_with_mqa.")
    ap.add_argument("--dir", default=_CAPTURE_DIR)
    ap.add_argument("--config", default=None,
                    help="GLM/MLA config.json to resolve dims (default: GLM-5.2 defaults).")
    ap.add_argument("--N", type=int, default=None,
                    help="attention heads to capture for the HEAD-SHARDED projections "
                         "(q/q_b, kv_b, o) — the out/in features scale as N*head_dim. "
                         "Default = the model's FULL num_attention_heads (64 for GLM-5.2; "
                         "byte-identical to before). Per-rank TP=8 capture: --N 8 "
                         "(= num_attention_heads/TP). REPLICATED projections (qkv_a, kv_a) "
                         "are TP-invariant -> --N is a no-op for them.")
    ap.add_argument("--cache-mb", type=int, default=2048)
    ap.add_argument("--M", type=int, default=1, help="tokens (1 = single-stream decode)")
    ap.add_argument("--bias", action="store_true",
                    help="give the Linear a bias (GLM/DeepSeek MLA projections are bias-FREE).")
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    if args.selfcheck:
        return selfcheck(verbose=True)
    if args.proj is None:
        print("FATAL: --proj {q,kv,o} is required (or pass --selfcheck).", file=sys.stderr)
        return 2

    dims = _dims_from_config(args.config)
    # Per-rank (TP) head override for the HEAD-SHARDED projections (q/q_b, kv_b, o).
    # Default (None) keeps the model's full num_attention_heads -> byte-identical.
    if args.N is not None:
        if args.N <= 0:
            print(f"FATAL: --N must be a positive head count, got {args.N}.",
                  file=sys.stderr)
            return 2
        if args.proj == "qkv_a":
            print(f"  NOTE: --proj qkv_a is REPLICATED (TP-invariant); --N {args.N} is a "
                  f"no-op for it (out stays {dims.qkv_a_out}).", file=sys.stderr)
        dims.override_heads(args.N)
    in_feat, out_feat, proj_name = dims.proj_io(args.proj, args.kv_which)
    d = os.path.abspath(args.dir)
    os.makedirs(d, exist_ok=True)
    rcache = _RCACHE_DIR if os.path.abspath(args.dir) == _CAPTURE_DIR else os.path.join(d, "_rcache")
    os.makedirs(rcache, exist_ok=True)

    M = args.M
    print(f"=== MMEL CHAIN — {proj_name} PROJECTION island CAPTURE (q/kv/o) ===")
    print(f"  out dir       : {d}")
    print(f"  recipe cache  : {rcache}  (PT_HPU_RECIPE_CACHE_CONFIG={os.environ.get('PT_HPU_RECIPE_CACHE_CONFIG')})")
    print(f"  projection    : {proj_name}  [M={M}, in={in_feat}] -> [M={M}, out={out_feat}]  "
          f"bias={args.bias}  (bf16; nn.Linear GEMM island)")

    try:
        import numpy as np
        import habana_frameworks.torch  # noqa: F401
        import habana_frameworks.torch.core as htorch
        import torch
        import torch.nn.functional as F
    except Exception as ex:  # noqa: BLE001
        print(f"FATAL: habana_frameworks/torch not importable ({ex}); run on the HPU box.")
        return 2
    print(f"  loaded        : torch + habana_frameworks  lazy={htorch.is_lazy()}")

    dev = "hpu"
    torch.manual_seed(0)

    # activation [M, in] bf16 (the real single-stream decode is M=1). weight [out,in]
    # bf16 (the served projection weight, fp8-other in the int4 scheme; we capture the
    # bf16 GEMM recipe -- the math is identical, the on-card byte-exact gate is final).
    x = (torch.randn(M, in_feat) * 0.1).to(torch.bfloat16).to(dev)
    weight = (torch.randn(out_feat, in_feat) * (1.0 / (in_feat ** 0.5))).to(torch.bfloat16).to(dev)
    bias = (torch.randn(out_feat) * 0.05).to(torch.bfloat16).to(dev) if args.bias else None
    htorch.mark_step()
    print(f"  inputs norm   : x={x.float().norm().item():.4f} "
          f"weight={weight.float().norm().item():.4f}"
          + (f" bias={bias.float().norm().item():.4f}" if bias is not None else ""))

    before = _snapshot_cache(rcache)
    t_start = time.time()

    dump_path = os.path.join(d, "launch_tensors.tsv")
    os.environ["SYN_DUMP_LAUNCH_TENSORS"] = dump_path
    try:
        if os.path.exists(dump_path):
            os.remove(dump_path)
    except OSError:
        pass

    print("\n--- capturing the projection GEMM island (eager forward; forces GC compile -> cache) ---")
    # out_ref VALUES come from an EAGER forward (correct concrete bf16 output). Under
    # PT_HPU_LAZY_MODE=1 the lazy bridge JIT-compiles the accumulated graph on mark_step
    # and SERIALIZES the compiled GEMM recipe into PT_HPU_RECIPE_CACHE_CONFIG (_rcache) —
    # the SAME eager+lazy+recipe-cache mechanism capture_norm_island.py /
    # capture_routed_island.py use (NO torch.compile/dynamo, whose _recipe_compiler_C.so
    # is broken in vllm-gaudi:next). The eager output IS the recipe's byte-exact output,
    # so it is the P2 oracle directly.
    out_eager = F.linear(x, weight, bias)
    htorch.mark_step()
    htorch.hpu.synchronize()
    out_ref = out_eager.detach().to(torch.bfloat16).contiguous().cpu().clone()
    print(f"  out_ref(eager): norm={out_ref.float().norm().item():.4f} "
          f"nonzero={int((out_ref != 0).sum())}/{out_ref.numel()}")
    if int((out_ref != 0).sum()) == 0:
        print("  >>> FATAL: eager out_ref is all-zero (degenerate); refusing a bad oracle.",
              file=sys.stderr)
        return 1

    # a few MORE eager forwards + mark_step to ensure the GEMM recipe is fully committed
    # to the recipe disk-cache (mirrors capture_routed_island.py's warmup loop; under
    # PT_HPU_LAZY_MODE=1 each eager forward + mark_step JIT-compiles + serializes the
    # SAME linear recipe into _rcache, so the eager out_ref above IS the recipe's output).
    for _ in range(max(1, args.warmup)):
        _ = F.linear(x, weight, bias)
        htorch.mark_step()
    htorch.hpu.synchronize()
    time.sleep(0.3)   # let the cache writer flush the blob
    print("  eager forward OK (the projection GEMM recipe serialized to the cache).")

    # Bind by recipe DIMS/shape (the weight is the 2D IN [out,in], the activation has
    # last-dim==in, the optional bias is [out]) — unambiguous for a single Linear GEMM,
    # exactly as capture_norm_island.py binds its norm island by dims. addr_to_src is
    # kept empty to force the dims bind (signature select + _bind_gemm_by_dims).
    addr_to_src = {}

    # ---- independent CPU fp32 oracle (the TRUSTED reference) ----
    x_np = x.float().cpu().numpy()
    w_np = weight.float().cpu().numpy()
    b_np = bias.float().cpu().numpy() if bias is not None else None
    ref_np = linear_oracle_np(x_np, w_np, b_np).astype(np.float32)
    ref_t = torch.from_numpy(ref_np).to(torch.bfloat16)
    rn, ma = _relnorm(out_ref, ref_t, torch)
    print(f"  out_ref vs CPU fp32 linear oracle: relNorm={rn:.4e} maxAbs={ma:.4e}  "
          f"({'OK' if rn <= 2e-2 else 'DIVERGED — investigate before trusting the oracle'})")
    if rn > 2e-2:
        print("  >>> FATAL: captured projection output does NOT match the trusted oracle.",
              file=sys.stderr)
        return 1

    # ---- locate + copy the serialized GEMM recipe ----
    out_bytes = out_ref.contiguous().view(torch.uint8).numel()           # M*out*2
    w_bytes = weight.contiguous().cpu().view(torch.uint8).numel()        # out*in*2
    recipe_out = os.path.join(d, "island.recipe")
    recipe_blob, recipe_tensors, gt_name_to_addr = _select_gemm_recipe(
        rcache, before, t_start, dump_path, addr_to_src, in_feat, out_feat,
        out_bytes, w_bytes)
    if not recipe_blob:
        print("\n  WARN: NO projection GEMM recipe blob found in the cache.", file=sys.stderr)
        return 1
    shutil.copyfile(recipe_blob, recipe_out)
    print(f"\n  island.recipe : selected GEMM blob {recipe_blob} "
          f"({os.path.getsize(recipe_out)} bytes, {len(recipe_tensors)} tensors, "
          f"{'GROUND-TRUTH addr-joined' if gt_name_to_addr else 'signature-matched'})")
    print(f"  recipe tensors: {len(recipe_tensors)} launch tensors")
    for t in recipe_tensors:
        print(f"      id{t['id']:>4} name={t['name']:>6} "
              f"{'IN ' if t['is_input'] else 'OUT'} dtype={t['dtype']:>3} "
              f"shape={t['shape']} nbytes={t['nbytes']}")

    # ---- bind recipe tensors -> staged sources ----
    if gt_name_to_addr:
        bindings, out_name = _bind_from_launch_dump(
            recipe_tensors, gt_name_to_addr, addr_to_src, out_feat)
        print(f"  binding       : GROUND-TRUTH launch-join; out='{out_name}'")
    else:
        bindings, out_name = _bind_gemm_by_dims(
            recipe_tensors, x, weight, bias, in_feat, out_feat, out_bytes, w_bytes)
        print(f"  binding       : by recipe DIMS (weight[out,in], activation last-dim={in_feat}); "
              f"out='{out_name}'")

    manifest_lines = []
    wrote_in = 0
    for nm, role, nbytes, src in bindings:
        if role in ("OUT", "OUT_SCRATCH"):
            manifest_lines.append((nm, nbytes, role))
            continue
        wb = _save_bin(os.path.join(d, f"{nm}.bin"), src, torch)
        if wb != nbytes:
            print(f"  >>> FATAL: staged bytes {wb} != recipe IN '{nm}' nbytes {nbytes}.",
                  file=sys.stderr)
            return 1
        manifest_lines.append((nm, nbytes, "IN_FILE"))
        wrote_in += 1

    ob_final = _save_bin(os.path.join(d, "out_ref.bin"), out_ref, torch)
    print(f"  out_ref.bin   : wrote {ob_final} bytes, norm={out_ref.float().norm().item():.4f}")

    with open(os.path.join(d, "manifest.txt"), "w") as f:
        f.write(f"# island={args.proj}proj quant=bf16 op=linear name={proj_name}\n")
        f.write(f"# M={M} in={in_feat} out={out_feat} bias={int(args.bias)}  "
                f"(activation [M,in] bf16, weight [out,in] bf16)\n")
        f.write("# name\tnbytes\trole  (name == the RECIPE's own launch-tensor name)\n")
        for nm, nb, role in manifest_lines:
            f.write(f"{nm}\t{nb}\t{role}\n")
    print(f"\n  wrote         : {wrote_in} IN bins + out_ref.bin + manifest.txt under {d}")

    # ---- final gate: deserialize-validate (the exact check route2_chain*.c makes) ----
    ok = True
    try:
        rts2 = _read_recipe_tensors(recipe_out)
        names2 = {t["name"] for t in rts2}
        for nm, role, nbytes, src in bindings:
            if role == "IN" and nm not in names2:
                print(f"  >>> FATAL: written IN '{nm}' not a recipe tensor on re-deserialize.",
                      file=sys.stderr)
                ok = False
            if role == "IN" and not os.path.isfile(os.path.join(d, f"{nm}.bin")):
                print(f"  >>> FATAL: missing {nm}.bin for recipe IN.", file=sys.stderr)
                ok = False
        print(f"  deserialize-validate: {'PASS' if ok else 'FAIL'} "
              f"({len(rts2)} tensors re-read; all written INs match recipe names)")
    except Exception as ex:  # noqa: BLE001
        print(f"  >>> FATAL: deserialize-validate failed ({ex}).", file=sys.stderr)
        ok = False

    print(f"\n=== {proj_name} PROJECTION CAPTURE SUMMARY ===")
    print(f"  island.recipe : PRESENT")
    print(f"  manifest names: RECIPE-OWN (harness-ready)")
    print(f"  out_ref oracle: relNorm {rn:.2e} vs CPU fp32 linear (the P2 source)")
    print(f"  out_bytes     : {out_bytes}  ({proj_name} output [M,{out_feat}] bf16)")
    if ok:
        print(f"\n  >>> {proj_name} island COMPLETE — harness-ready for the FED full-layer chain.")
    else:
        print(f"\n  >>> {proj_name} island INCOMPLETE (see FATAL above).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
