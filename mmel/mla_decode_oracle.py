"""W2.2 — CPU fp32 ORACLE for the fused ``mla_decode`` megakernel (DESIGN L2a).

This is the LOAD-BEARING, CARD-FREE gate for the MLA-decode attention megakernel.
It pins the kernel's node-chain math BYTE-FOR-BYTE to the RUNNABLE vllm-gaudi MLA
decode code — NOT the paper (the DESIGN §3.4 / M3 silent-coherence trap):

  * the absorb + V-up are pinned to the runnable base class
    ``vllm/model_executor/layers/attention/mla_attention.MLACommonImpl``
    (read 2026-06-21 from $HOME/AI/_src/vllm_attn/mla_attention.py):
        process_weights_after_loading :839-922   (W_UK_T / W_UV derivation)
        forward (decode absorb)        :705-754   (q_nope @ W_UK_T -> latent q)
        _v_up_proj (HPUMLAImpl override):352-358   (attn_out @ W_UV -> per-head V)
  * the decode attention itself is pinned to the runnable
    ``vllm_gaudi.extension.ops.flat_pa_mla`` (:157-206) — the EXACT block-paged
    flash math ``HPUMLAImpl.forward_mqa`` -> ``HPUPagedAttention.forward_decode``
    dispatches (hpu_attn.py:309-336, hpu_paged_attn.py:94-97). The latent KV is
    the compressed cache row [kv_lora_rank + qk_rope_head_dim]; ``value`` is the
    [:kv_lora_rank] slice of the gathered latent (value_cache is None for MLA,
    ops.py:169-170). The softmax is the pipelined block-online softmax
    (``pipelined_pa`` :87-154) with cross-block renormalisation.

WHAT THE FUSED KERNEL COMPUTES (the L2a node-chain this oracle gates), per DESIGN:
    latent-write -> in-graph RoPE on the qk_rope slice -> bmm(q_nope, W_UK_T)
    query-absorb -> gather paged latent blocks (index_select by block_list) ->
    sdpa_fwd (MQA over the absorbed latent, additive block-padding mask) ->
    bmm(out, W_UV) V-up -> o_proj.

The fused kernel realises the SAME decode attention with ONE sdpa_fwd over the
gathered latent (the simpler per-query product path the DSA sparse-attn backend
proved), instead of flat_pa_mla's block-online-softmax. These are mathematically
identical (full softmax over the same valid keys); ``flat_pa_mla``'s block split
+ renorm is an algebraically-exact reformulation. So this oracle provides BOTH:

  (A) ``mla_decode_oracle_flatpa``  — re-implements flat_pa_mla's block-flash math
      EXACTLY (the runnable serve path), the spec the on-card A/B must match.
  (B) ``mla_decode_oracle_dense``   — the plain dense-softmax reference (the math
      the fused single-SDPA kernel computes), an INDEPENDENT second implementation.

The gate asserts (A) == (B) to <1e-6 (they are the same math; this proves the
block-flash reformulation is exact and that our dense fused path is a faithful
substitute for the serve path), then asserts the full node-chain emulator
(absorb + dense-SDPA + V-up, with the in-graph RoPE node from ``in_graph_rope``)
== (A) within the bf16 band. relNorm < 1e-2 is the DESIGN gate (W2.2).

DISCIPLINE: torch-free (pure numpy, fp64 internally), LOUD failures, no silent
defaults. Does NOT import torch-hpu / habana / vllm. Card-free.

GLM-5.2 MLA dims (DESIGN table §1.L5): q_lora 2048, kv_lora 512, qk_nope 192,
qk_rope 64, v 256, 64 heads, rope_theta 8e6, interleave. scale = qk_head_dim**-0.5
= (192+64)**-0.5.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

# Reuse the BUILT + verified in-graph RoPE oracle + node-chain (W2.1). Same dir.
from in_graph_rope import (
    ROPE_PAIRWISE,
    ROPE_BLOCKWISE,
    build_cos_sin_cache,
    rope_oracle,
    rope_oracle_bf16,
    style_from_interleave,
    to_bf16,
    rel_norm,
)


# =============================================================================
#  GLM-5.2 dims (the W2.2 target).  Every other family reuses this dataclass.
# =============================================================================
@dataclass(frozen=True)
class MlaDims:
    num_heads: int            # N  (64 for GLM-5.2)
    kv_lora_rank: int         # L  (512)
    qk_nope_head_dim: int     # P  (192)
    qk_rope_head_dim: int     # R  (64)
    v_head_dim: int           # V  (256)
    rope_theta: float         # 8e6 for GLM-5.2
    rope_interleave: bool     # True for GLM-5.2 (PAIRWISE)
    block_size: int = 128     # paged-cache block size (HPU contract = 128)

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim   # P+R (256 for GLM)

    @property
    def latent_dim(self) -> int:
        return self.kv_lora_rank + self.qk_rope_head_dim       # L+R (576 for GLM)

    @property
    def scale(self) -> float:
        # MLA softmax scale = qk_head_dim**-0.5 (the caller's `scaling`).
        return self.qk_head_dim ** -0.5


GLM52_MLA = MlaDims(
    num_heads=64, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
    v_head_dim=256, rope_theta=8.0e6, rope_interleave=True, block_size=128,
)
# DeepSeek-V3 / Kimi-K2.7 MLA dims (DESIGN table) — exercised for generality.
DEEPSEEK_V3_MLA = MlaDims(
    num_heads=128, kv_lora_rank=512, qk_nope_head_dim=128, qk_rope_head_dim=64,
    v_head_dim=128, rope_theta=10000.0, rope_interleave=True, block_size=128,
)
KIMI_K27_MLA = MlaDims(
    num_heads=64, kv_lora_rank=512, qk_nope_head_dim=128, qk_rope_head_dim=64,
    v_head_dim=128, rope_theta=50000.0, rope_interleave=True, block_size=128,
)


# =============================================================================
#  WEIGHT DERIVATION — pinned to process_weights_after_loading :839-922.
#    kv_b_proj.weight is [N*(P+V), L].  The runnable code does:
#      w = kv_b_proj.weight.T                      -> [L, N*(P+V)]
#      w = w.view(L, N, P+V)
#      W_UK, W_UV = w.split([P, V], dim=-1)        -> W_UK[L,N,P], W_UV[L,N,V]
#      W_UV = W_UV.transpose(0,1)                  -> [N, L, V]      (self.W_UV)
#      W_UK_T = W_UK.permute(1,2,0)                -> [N, P, L]      (self.W_UK_T)
# =============================================================================
def derive_absorb_weights(
    kv_b_proj_weight: np.ndarray, dims: MlaDims
) -> tuple[np.ndarray, np.ndarray]:
    """Return (W_UK_T [N,P,L], W_UV [N,L,V]) from kv_b_proj.weight [N*(P+V), L].

    BYTE-EXACT replica of MLACommonImpl.process_weights_after_loading :839-922
    (the non-aiter HPU bf16 branch). The .T then .view is the load-bearing step:
    a transpose-then-view, NOT a reshape of the original — getting this wrong is a
    silent coherence killer."""
    N = dims.num_heads
    P = dims.qk_nope_head_dim
    V = dims.v_head_dim
    L = dims.kv_lora_rank
    if kv_b_proj_weight.shape != (N * (P + V), L):
        raise ValueError(
            f"[mla_decode_oracle] kv_b_proj.weight must be [N*(P+V), L] = "
            f"[{N*(P+V)}, {L}], got {kv_b_proj_weight.shape}.")
    w = kv_b_proj_weight.astype(np.float64).T            # [L, N*(P+V)]
    w = w.reshape(L, N, P + V)                            # == torch .view
    W_UK = w[:, :, :P]                                    # [L, N, P]
    W_UV = w[:, :, P:]                                    # [L, N, V]
    W_UV_out = np.transpose(W_UV, (1, 0, 2))             # [N, L, V]
    W_UK_T = np.transpose(W_UK, (1, 2, 0))              # [N, P, L]
    return W_UK_T, W_UV_out


# =============================================================================
#  ABSORB — pinned to forward (decode) :705-754.
#    q is [B, N, P+R].  q_nope, q_pe = split([P, R]).
#    q_nope.transpose(0,1)               -> [N, B, P]
#    bmm(q_nope[N,B,P], W_UK_T[N,P,L])   -> ql_nope [N, B, L]
#    ql_nope.transpose(0,1)              -> [B, N, L]
#    query = cat([ql_nope, q_pe], -1)    -> [B, N, L+R]
# =============================================================================
def absorb_query(
    q: np.ndarray, W_UK_T: np.ndarray, dims: MlaDims
) -> tuple[np.ndarray, np.ndarray]:
    """Return (ql_nope [B,N,L], q_pe [B,N,R]) — the absorbed latent query parts.

    q is the per-head query [B, N, P+R] (nope||rope). Pinned to mla_attention
    :705-754 (the bmm absorb)."""
    B, N, D = q.shape
    P = dims.qk_nope_head_dim
    R = dims.qk_rope_head_dim
    L = dims.kv_lora_rank
    if D != P + R:
        raise ValueError(
            f"[mla_decode_oracle] q last dim {D} != qk_nope+qk_rope = {P+R}.")
    qf = q.astype(np.float64)
    q_nope = qf[:, :, :P]                                 # [B, N, P]
    q_pe = qf[:, :, P:]                                   # [B, N, R]
    q_nope_nbp = np.transpose(q_nope, (1, 0, 2))         # [N, B, P]
    # bmm over the head batch: [N,B,P] @ [N,P,L] -> [N,B,L]
    ql_nope_nbl = np.matmul(q_nope_nbp, W_UK_T.astype(np.float64))
    ql_nope = np.transpose(ql_nope_nbl, (1, 0, 2))      # [B, N, L]
    return ql_nope, q_pe


# =============================================================================
#  V-UP — pinned to HPUMLAImpl._v_up_proj :352-358.
#    x is [B, N, L] (attn out in latent).  x.view(-1,N,L).transpose(0,1) -> [N,B,L]
#    bmm(x[N,B,L], W_UV[N,L,V]) -> [N,B,V]; transpose(0,1).reshape(-1, N*V).
# =============================================================================
def v_up_proj(
    attn_latent: np.ndarray, W_UV: np.ndarray, dims: MlaDims
) -> np.ndarray:
    """Return [B, N*V] — the per-head V output. Pinned to _v_up_proj :352-358."""
    B, N, L = attn_latent.shape
    V = dims.v_head_dim
    if L != dims.kv_lora_rank:
        raise ValueError(
            f"[mla_decode_oracle] attn_latent last dim {L} != kv_lora_rank "
            f"{dims.kv_lora_rank}.")
    x = attn_latent.astype(np.float64)
    x_nbl = np.transpose(x, (1, 0, 2))                   # [N, B, L]
    o_nbv = np.matmul(x_nbl, W_UV.astype(np.float64))    # [N, B, V]
    o = np.transpose(o_nbv, (1, 0, 2))                  # [B, N, V]
    return o.reshape(B, N * V)


# =============================================================================
#  RoPE on the q_pe / k_pe slice (the in-graph rope node, W2.1).  The latent
#  query's pe-part and the latent-cache pe-part both get rope'd; nope/latent
#  parts pass through. For decode, q_pe is [B,N,R]; k_pe is [Skv, 1, R] (MQA).
# =============================================================================
def _rope_apply(p: np.ndarray, positions: np.ndarray, cache: np.ndarray,
                style: str, bf16: bool) -> np.ndarray:
    fn = rope_oracle_bf16 if bf16 else rope_oracle
    return fn(p, positions, cache, style)


# =============================================================================
#  (A) THE RUNNABLE SERVE PATH ORACLE — flat_pa_mla block-flash, BYTE-EXACT.
#
#  Mirrors vllm_gaudi.extension.ops.flat_pa_mla (:157-206) + pipelined_pa
#  (:87-154) for the MLA (kv_heads==1, value=key[:kv_lora]) decode. We model the
#  contiguous (single sequence per query) decode: each query t attends its own
#  context of length ctx[t]; the paged cache is split into blocks of block_size;
#  pipelined_pa does the block-online softmax with cross-block renorm; block2batch
#  sums the per-block partials. Because every block of a given query shares the
#  same sequence (block_groups maps block->query), the cross-block renorm sums to
#  the full softmax over that query's whole context — which is what (B) computes
#  directly. We implement the block math FAITHFULLY (not the shortcut) so this is a
#  true independent re-derivation of the serve path.
# =============================================================================
def mla_decode_oracle_flatpa(
    ql_nope: np.ndarray,       # [B, N, L]  absorbed latent query (no rope)
    q_pe: np.ndarray,          # [B, N, R]  query pe (rope ALREADY applied)
    latent_cache: np.ndarray,  # [Skv, L+R] the compressed latent KV (rope applied to [...,L:])
    ctx_lens: np.ndarray,      # [B] int    per-query context length (<= Skv)
    dims: MlaDims,
    seq_offsets: Optional[np.ndarray] = None,  # [B] int start row of each query's ctx
) -> np.ndarray:
    """Block-paged-flash MLA decode == flat_pa_mla. Returns attn_latent [B, N, L].

    The query latent = cat([ql_nope, q_pe]) [B,N,L+R]; the key is the latent cache
    row [L+R]; value = key[:L] (the kv_lora slice). scale = dims.scale.
    """
    B, N, L = ql_nope.shape
    R = dims.qk_rope_head_dim
    bs = dims.block_size
    if q_pe.shape != (B, N, R):
        raise ValueError(f"[mla_decode_oracle] q_pe {q_pe.shape} != [B,N,R].")
    if latent_cache.shape[1] != L + R:
        raise ValueError(
            f"[mla_decode_oracle] latent_cache last dim {latent_cache.shape[1]} "
            f"!= kv_lora+qk_rope {L+R}.")
    if seq_offsets is None:
        # default: query t's context is the FIRST ctx_lens[t] rows of the cache.
        seq_offsets = np.zeros(B, dtype=np.int64)
    query = np.concatenate([ql_nope.astype(np.float64), q_pe.astype(np.float64)],
                           axis=-1)              # [B, N, L+R]
    cache = latent_cache.astype(np.float64)
    scale = dims.scale
    out = np.zeros((B, N, L), dtype=np.float64)

    for t in range(B):
        c = int(ctx_lens[t])
        off = int(seq_offsets[t])
        if c <= 0:
            continue
        # block-online softmax accumulators, per head
        m = np.full((N,), -np.inf)               # running max
        denom = np.zeros((N,))                    # running sum
        acc = np.zeros((N, L))                    # running weighted-value (latent)
        nblocks = (c + bs - 1) // bs
        for b in range(nblocks):
            lo = b * bs
            hi = min((b + 1) * bs, c)
            rows = cache[off + lo: off + hi]      # [blk, L+R]
            klat = rows                           # key  = full latent row [blk, L+R]
            vlat = rows[:, :L]                    # value= key[:L]   (ops.py:170)
            # logits[N, blk] = scale * (query[N, L+R] . klat[blk, L+R])
            logits = scale * np.matmul(query[t], klat.T)   # [N, blk]
            blk_max = logits.max(axis=-1)                   # [N]
            new_m = np.maximum(m, blk_max)
            # rescale running accumulators to the new max
            alpha = np.exp(m - new_m)                       # [N]
            alpha[~np.isfinite(alpha)] = 0.0
            p = np.exp(logits - new_m[:, None])            # [N, blk]
            denom = denom * alpha + p.sum(axis=-1)
            acc = acc * alpha[:, None] + np.matmul(p, vlat)  # [N, L]
            m = new_m
        denom_safe = np.where(denom > 0, denom, 1.0)
        out[t] = acc / denom_safe[:, None]
    return out


# =============================================================================
#  (B) THE DENSE-SOFTMAX REFERENCE — the math the FUSED single-SDPA kernel
#  computes (one softmax over the whole valid context). INDEPENDENT impl (no
#  shared helper with (A)): plain logits -> softmax -> weighted value.
# =============================================================================
def mla_decode_oracle_dense(
    ql_nope: np.ndarray, q_pe: np.ndarray, latent_cache: np.ndarray,
    ctx_lens: np.ndarray, dims: MlaDims,
    seq_offsets: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Dense full-softmax MLA decode. Returns attn_latent [B, N, L]. The fused
    kernel's SDPA-over-gathered-latent computes exactly this."""
    B, N, L = ql_nope.shape
    R = dims.qk_rope_head_dim
    if seq_offsets is None:
        seq_offsets = np.zeros(B, dtype=np.int64)
    query = np.concatenate([ql_nope.astype(np.float64), q_pe.astype(np.float64)],
                           axis=-1)              # [B,N,L+R]
    cache = latent_cache.astype(np.float64)
    scale = dims.scale
    out = np.zeros((B, N, L), dtype=np.float64)
    for t in range(B):
        c = int(ctx_lens[t]); off = int(seq_offsets[t])
        if c <= 0:
            continue
        rows = cache[off: off + c]                # [c, L+R]
        logits = scale * np.matmul(query[t], rows.T)        # [N, c]
        logits = logits - logits.max(axis=-1, keepdims=True)
        p = np.exp(logits)
        p = p / p.sum(axis=-1, keepdims=True)
        out[t] = np.matmul(p, rows[:, :L])        # [N, L]
    return out


# =============================================================================
#  (C) THE MATERIALIZED-MLA REFERENCE — the DEEPEST correctness check (the real
#  M3-trap guard). Computes decode attention the NAIVE per-head way: materialize
#  per-head K = q_nope-side absorb's source (W_UK projects latent->qk_nope) and
#  V = W_UV projects latent->v, then per-head QK^T over the FULL qk_head_dim and
#  per-head softmax * V. This shares NO code with the latent path and validates
#  that the ABSORPTION ALGEBRA itself is correct — i.e. that
#      softmax(q_nope·(W_UK^T·c) + q_pe·c_pe) · (W_UV·c)
#    ==  W_UV · [ softmax(<absorbed latent q>·<latent c>) · c_latent ]
#  the identity the whole MLA-decode kernel rests on. Returns per-head V [B, N*V].
#
#  W_UK is [L,N,P]; per head h, K_h[s,:] = c_latent[s,:] @ W_UK[:,h,:]  -> [P]; the
#  full key head = cat(K_h, c_pe[s]) -> [P+R]; query head = cat(q_nope_h, q_pe_h).
#  V_h[s,:] = c_latent[s,:] @ W_UV[:,h,:] -> [V].  (== deepseek_v2 materialized MLA.)
# =============================================================================
def mla_decode_oracle_materialized(
    q: np.ndarray,                 # [B,N,P+R]  per-head query (q_pe ALREADY roped)
    latent_cache: np.ndarray,      # [Skv,L+R]  latent KV (c_pe ALREADY roped)
    kv_b_proj_weight: np.ndarray,  # [N*(P+V), L]
    ctx_lens: np.ndarray, dims: MlaDims,
    seq_offsets: Optional[np.ndarray] = None,
) -> np.ndarray:
    B, N, _ = q.shape
    P, R, L, V = (dims.qk_nope_head_dim, dims.qk_rope_head_dim,
                  dims.kv_lora_rank, dims.v_head_dim)
    if seq_offsets is None:
        seq_offsets = np.zeros(B, dtype=np.int64)
    # rebuild W_UK[L,N,P], W_UV[L,N,V] directly from kv_b_proj (NOT via the absorb
    # helper's transposed forms — independent path).
    w = kv_b_proj_weight.astype(np.float64).T.reshape(L, N, P + V)
    W_UK = w[:, :, :P]                                    # [L, N, P]
    W_UV = w[:, :, P:]                                    # [L, N, V]
    qf = q.astype(np.float64)
    q_nope = qf[:, :, :P]                                 # [B,N,P]
    q_pe = qf[:, :, P:]                                   # [B,N,R]
    cache = latent_cache.astype(np.float64)
    scale = dims.scale
    out = np.zeros((B, N * V), dtype=np.float64)
    for t in range(B):
        c = int(ctx_lens[t]); off = int(seq_offsets[t])
        if c <= 0:
            continue
        c_lat = cache[off: off + c, :L]                  # [c, L]
        c_pe = cache[off: off + c, L:]                   # [c, R]
        o_heads = np.zeros((N, V))
        for h in range(N):
            K_nope = c_lat @ W_UK[:, h, :]               # [c, P]
            K_h = np.concatenate([K_nope, c_pe], axis=-1)  # [c, P+R]
            V_h = c_lat @ W_UV[:, h, :]                  # [c, V]
            q_h = np.concatenate([q_nope[t, h], q_pe[t, h]])  # [P+R]
            logits = scale * (K_h @ q_h)                 # [c]
            logits -= logits.max()
            p = np.exp(logits); p /= p.sum()
            o_heads[h] = p @ V_h                          # [V]
        out[t] = o_heads.reshape(N * V)
    return out


# =============================================================================
#  PAGED BLOCK-GATHER — the leading node that makes this op the FULL forward_mqa
#  replacement (W2.2 NODE 0; the kernel's trailing NOTE). Pinned BYTE-FOR-BYTE to
#  the runnable decode gather path:
#    * the cache is the flat paged latent cache [num_blocks*block_size, L+R]
#      (hpu_attn.py forward_mqa: key_cache = k_cache.unsqueeze(1); flat_pa_mla:
#       key = keys_fetch_func(key_cache.unflatten(0,(-1,block_size)), block_list));
#    * fetch_from_cache (extension/utils.py:78-82, the non-contiguous branch) is
#      EXACTLY cache.unflatten(0,(-1,block_size)).index_select(0, block_list) ->
#      [G, block_size, L+R]  (G = number of gathered blocks);
#    * block_groups[g] (get_habana_paged_attn_buffers :2264) maps gathered block g
#      to its decode query (batch row) t; block_usage[g] (:2263-2265) is the count
#      of VALID slots in block g (block_size for full blocks, last_block_usage =
#      slot%block_size+1 for the tail block);
#    * the additive pad mask is attn_bias (_set_block_mapping :7655-7657):
#       mask[g,j] = (j >= block_usage[g]) -> -inf, applied per gathered block.
#
#  The FUSED kernel does not run flat_pa_mla's per-block online softmax; it gathers
#  each query's blocks into ONE contiguous [S, L+R] latent (S = blocks_per_query *
#  block_size, the padded width) and runs ONE SDPA with a per-row pad mask. This
#  function produces that exact (latent_kv [B,S,L+R], ctx_lens [B]) pair from the
#  flat cache + block metadata, so the gather-extended kernel == the pre-gathered
#  kernel == the runnable paged path. CARD-FREE numpy; LOUD on a malformed map.
# =============================================================================
def paged_block_gather(
    flat_cache: np.ndarray,    # [num_blocks*block_size, L+R]  the paged latent cache
    block_list: np.ndarray,    # [G] int  gathered block ids (index into num_blocks)
    block_groups: np.ndarray,  # [G] int  query (batch row) each gathered block maps to
    block_usage: np.ndarray,   # [G] int  valid slots in each gathered block (1..block_size)
    dims: MlaDims,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Gather the flat paged latent cache into per-query latent_kv + ctx_lens.

    Returns (latent_kv [B, S, L+R], ctx_lens [B]) where B == batch_size and
    S == max over queries of (blocks_for_that_query * block_size) -- the padded
    gathered width the fused kernel's single SDPA runs over. Padded latent rows are
    zero and excluded by ctx_lens (the additive pad mask).

    BYTE-EXACT to the runnable path:
      gathered = flat_cache.reshape(num_blocks, bs, L+R).index_select(0, block_list)
      (== fetch_from_cache non-contiguous branch); each gathered block g belongs to
      query block_groups[g] and contributes block_usage[g] valid rows. Per query,
      the kept rows are concatenated in block order; ctx_lens = sum(block_usage over
      its blocks). The PAD slots (j >= block_usage[g]) carry -inf in attn_bias, i.e.
      they are excluded -- exactly what trimming to ctx_lens encodes for a single
      contiguous SDPA. This is the dense reformulation of flat_pa_mla's block flash
      (proven == it by mla_decode_oracle_flatpa vs _dense)."""
    bs = dims.block_size
    LR = dims.latent_dim
    if flat_cache.ndim != 2 or flat_cache.shape[1] != LR:
        raise ValueError(
            f"[mla_decode_oracle] flat_cache must be [num_blocks*block_size, L+R="
            f"{LR}], got {flat_cache.shape}.")
    if flat_cache.shape[0] % bs != 0:
        raise ValueError(
            f"[mla_decode_oracle] flat_cache rows {flat_cache.shape[0]} not a "
            f"multiple of block_size {bs}.")
    num_blocks = flat_cache.shape[0] // bs
    G = block_list.shape[0]
    if not (block_groups.shape[0] == G and block_usage.shape[0] == G):
        raise ValueError(
            f"[mla_decode_oracle] block_list/groups/usage length mismatch: "
            f"{G}/{block_groups.shape[0]}/{block_usage.shape[0]}.")
    if G and (int(block_list.max()) >= num_blocks or int(block_list.min()) < 0):
        raise ValueError(
            f"[mla_decode_oracle] block_list id out of [0,{num_blocks}).")
    if G and (int(block_usage.max()) > bs or int(block_usage.min()) < 1):
        raise ValueError(
            f"[mla_decode_oracle] block_usage out of [1,{bs}]: "
            f"[{int(block_usage.min())},{int(block_usage.max())}].")

    # gathered[g] = the bs rows of block block_list[g]  (== index_select on dim 0).
    blocks = flat_cache.reshape(num_blocks, bs, LR)
    gathered = blocks[block_list]                          # [G, bs, L+R]

    # accumulate, per query, the VALID rows of each of its blocks (block order).
    per_query_rows: list[list[np.ndarray]] = [[] for _ in range(batch_size)]
    for g in range(G):
        t = int(block_groups[g])
        if t < 0 or t >= batch_size:        # padded/oob block (block_groups pad = -1)
            continue
        u = int(block_usage[g])
        per_query_rows[t].append(gathered[g, :u, :])       # [u, L+R] valid rows only

    ctx_lens = np.array([sum(r.shape[0] for r in rows)
                         for rows in per_query_rows], dtype=np.int64)
    S = int(ctx_lens.max()) if batch_size and ctx_lens.size else 0
    # round S up to a whole block (the kernel's gathered width is blocks*block_size);
    # the runnable per-query width is exactly its blocks*bs, so the max over queries
    # is the padded S. ctx_lens (valid len) is what the pad mask trims to.
    if S % bs != 0:
        S = ((S + bs - 1) // bs) * bs
    latent_kv = np.zeros((batch_size, max(S, 1), LR), dtype=flat_cache.dtype)
    for t in range(batch_size):
        if per_query_rows[t]:
            rows = np.concatenate(per_query_rows[t], axis=0)  # [ctx_lens[t], L+R]
            latent_kv[t, :rows.shape[0], :] = rows
    return latent_kv, ctx_lens


def paged_block_gather_table(
    flat_cache: np.ndarray,    # [num_blocks*block_size, L+R]
    block_table: np.ndarray,   # [B, MB] int  per-query block ids (pad id valid-but-masked)
    dims: MlaDims,
) -> np.ndarray:
    """The KERNEL's exact NODE-0 gather contract: a per-query block table [B, MB]
    (the un-flattened block_list) -> latent_kv [B, MB*block_size, L+R].

    This is EXACTLY the megakernel op's gather:
       flat_cache.reshape(num_blocks, bs, LR)            # blocks
                 .reshape(num_blocks, bs*LR)             # flatten feat (2D for gather_fwd)
       gather rows by block_table.flatten() [B*MB]       # gather_fwd / index_select
                 -> [B*MB, bs*LR] -> [B, MB, bs, LR] -> [B, MB*bs, LR]
    No block_usage trimming here: the per-row VALID mask is carried by the additive
    pad_mask the op also takes (== attn_bias). S = MB*bs is the fixed SDPA width.
    Returns latent_kv [B, S=MB*bs, L+R]. Card-free numpy; the byte-exact image of the
    on-card gather_fwd+reshape chain (DSA NODE 5 idiom)."""
    bs = dims.block_size
    LR = dims.latent_dim
    if flat_cache.ndim != 2 or flat_cache.shape[1] != LR:
        raise ValueError(
            f"[mla_decode_oracle] flat_cache must be [num_blocks*bs, L+R={LR}], "
            f"got {flat_cache.shape}.")
    if flat_cache.shape[0] % bs != 0:
        raise ValueError(
            f"[mla_decode_oracle] flat_cache rows {flat_cache.shape[0]} not a "
            f"multiple of block_size {bs}.")
    num_blocks = flat_cache.shape[0] // bs
    if block_table.ndim != 2:
        raise ValueError(
            f"[mla_decode_oracle] block_table must be 2D [B,MB], got {block_table.shape}.")
    B, MB = block_table.shape
    if int(block_table.max()) >= num_blocks or int(block_table.min()) < 0:
        raise ValueError(
            f"[mla_decode_oracle] block_table id out of [0,{num_blocks}).")
    blocks_flat = flat_cache.reshape(num_blocks, bs * LR)          # [num_blocks, bs*LR]
    idx = block_table.reshape(B * MB)                              # [B*MB]
    gathered = blocks_flat[idx]                                    # [B*MB, bs*LR]
    return gathered.reshape(B, MB * bs, LR)                        # [B, MB*bs, L+R]


# =============================================================================
#  FULL NODE-CHAIN EMULATOR — the END-TO-END fused kernel path:
#    derive W_UK_T/W_UV -> in-graph rope on q_pe + cache pe -> absorb ->
#    dense-SDPA over latent -> V-up.  This is what the on-card op must reproduce.
#  ``bf16`` toggles the served-precision band (rope + the gemm/softmax rounded).
# =============================================================================
def mla_decode_full_chain(
    q: np.ndarray,                 # [B, N, P+R]  per-head query (nope||UN-roped pe)
    latent_cache_pre_rope: np.ndarray,  # [Skv, L+R] latent KV (pe part UN-roped)
    kv_b_proj_weight: np.ndarray,  # [N*(P+V), L]
    q_positions: np.ndarray,       # [B]   abs position of each decode query
    cache_positions: np.ndarray,   # [Skv] abs position of each cached latent row
    ctx_lens: np.ndarray,          # [B]
    dims: MlaDims,
    bf16: bool = False,
    seq_offsets: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Returns the decode attention output [B, N*V] — the megakernel's result.

    The rope is applied to the qk_rope slice of BOTH the query (q_pe) and the
    latent cache rows ([..., L:]) using the SAME cos/sin cache (W2.1 in-graph rope
    node). This mirrors the runnable path where q_pe/k_pe are rope'd upstream; the
    fused kernel folds that rope as an in-graph node (DESIGN L2a)."""
    B, N, D = q.shape
    P = dims.qk_nope_head_dim
    R = dims.qk_rope_head_dim
    L = dims.kv_lora_rank
    style = style_from_interleave(dims.rope_interleave)
    cache = build_cos_sin_cache(R, max(int(q_positions.max()),
                                       int(cache_positions.max())) + 1,
                                dims.rope_theta)

    # ---- in-graph RoPE on q_pe ([B,N,R]) ----
    q_nope = q[:, :, :P]
    q_pe = q[:, :, P:]                                    # [B, N, R]
    q_pe_roped = _rope_apply(q_pe.astype(np.float32), q_positions, cache, style, bf16)

    # ---- in-graph RoPE on the latent cache pe slice ([Skv,1,R]) ----
    Skv = latent_cache_pre_rope.shape[0]
    cache_lat = latent_cache_pre_rope[:, :L]             # [Skv, L]  (passes through)
    cache_pe = latent_cache_pre_rope[:, L:].reshape(Skv, 1, R)  # [Skv,1,R]
    cache_pe_roped = _rope_apply(cache_pe.astype(np.float32), cache_positions,
                                 cache, style, bf16).reshape(Skv, R)
    latent_cache = np.concatenate([cache_lat, cache_pe_roped], axis=-1)  # [Skv, L+R]

    # ---- absorb (bmm q_nope @ W_UK_T) ----
    # absorb consumes q_nope (P) -> latent (L); the rope'd q_pe is carried
    # separately and re-concatenated to the latent query inside the SDPA path.
    W_UK_T, W_UV = derive_absorb_weights(kv_b_proj_weight, dims)
    q_for_absorb = np.concatenate([q_nope, q_pe_roped], axis=-1)  # [B,N,P+R]
    if bf16:
        q_for_absorb = to_bf16(q_for_absorb)
        latent_cache = to_bf16(latent_cache)
    ql_nope, q_pe_out = absorb_query(q_for_absorb, W_UK_T, dims)  # [B,N,L],[B,N,R]

    # ---- dense-SDPA over the latent (the fused single-SDPA path) ----
    attn_latent = mla_decode_oracle_dense(
        ql_nope, q_pe_out, latent_cache, ctx_lens, dims, seq_offsets)
    if bf16:
        attn_latent = to_bf16(attn_latent)

    # ---- V-up (bmm attn @ W_UV) ----
    return v_up_proj(attn_latent, W_UV, dims)


# =============================================================================
#  GATE — validate the whole chain, per-component relNorm, LOUD.
# =============================================================================
def _rng_inputs(dims: MlaDims, B: int, Skv: int, seed: int):
    rng = np.random.default_rng(seed)
    N, P, R, V, L = (dims.num_heads, dims.qk_nope_head_dim, dims.qk_rope_head_dim,
                     dims.v_head_dim, dims.kv_lora_rank)
    q = (rng.standard_normal((B, N, P + R)) * 0.1).astype(np.float32)
    latent = (rng.standard_normal((Skv, L + R)) * 0.1).astype(np.float32)
    kv_b = (rng.standard_normal((N * (P + V), L)) * 0.05).astype(np.float32)
    # contiguous decode: query t attends rows [0, ctx_lens[t]); positions are 0..
    ctx_lens = rng.integers(low=max(1, Skv // 2), high=Skv + 1, size=B).astype(np.int64)
    q_positions = (ctx_lens - 1).astype(np.int64)        # decode pos == ctx-1
    cache_positions = np.arange(Skv, dtype=np.int64)
    return q, latent, kv_b, ctx_lens, q_positions, cache_positions


def build_paged_layout(
    seq_lens: np.ndarray, dims: MlaDims, seed: int = 0,
) -> dict:
    """Build a realistic paged cache + block metadata for a decode batch, EXACTLY
    the way the runnable worker does (get_habana_paged_attn_buffers :2261-2306):

      * each query t owns ceil(seq_lens[t]/block_size) blocks, taken from a free
        pool of distinct block ids (block_tables[t]);
      * block_list  = flatten(block_tables)                         (:2266)
      * block_groups= flatten([[t]*len(bt) for t,bt ...])           (:2264)
      * block_usage = flatten([[bs]*(n-1)+[last]])  last = (seq-1)%bs+1  (:2263-2265)
        (last_block_usage = slot%bs+1; the last written slot index == seq_len-1).

    Returns a dict with the flat cache [num_blocks*bs, L+R], block_list/groups/usage,
    and the per-query contiguous (latent_rows, positions) so a caller can A/B the
    gather against the directly-read contiguous keys. CARD-FREE numpy."""
    rng = np.random.default_rng(seed + 12345)
    bs = dims.block_size
    LR = dims.latent_dim
    B = seq_lens.shape[0]
    n_blocks_per = [(int(s) + bs - 1) // bs for s in seq_lens]
    total_blocks = sum(n_blocks_per)
    # a few spare blocks so block ids are non-trivial (not 0..G-1 contiguous).
    num_blocks = total_blocks + 3
    # assign DISTINCT random block ids to each query's table (a real allocator
    # hands out scattered ids -> exercises the index_select, not a slice).
    all_ids = rng.permutation(num_blocks).astype(np.int64)
    flat_cache = (rng.standard_normal((num_blocks * bs, LR)) * 0.1).astype(np.float32)

    block_tables: list[list[int]] = []
    cur = 0
    for nb in n_blocks_per:
        block_tables.append([int(x) for x in all_ids[cur:cur + nb]])
        cur += nb

    # block_usage: last_block_usage[t] = (seq_lens[t]-1) % bs + 1 (slot%bs+1).
    last_usage = [int((int(s) - 1) % bs + 1) for s in seq_lens]
    block_groups: list[int] = []
    block_usage: list[int] = []
    block_list: list[int] = []
    for t, bt in enumerate(block_tables):
        block_list.extend(bt)
        block_groups.extend([t] * len(bt))
        block_usage.extend([bs] * (len(bt) - 1) + [last_usage[t]])
    block_list = np.array(block_list, dtype=np.int64)
    block_groups = np.array(block_groups, dtype=np.int64)
    block_usage = np.array(block_usage, dtype=np.int64)

    # per-query contiguous reference: the valid latent rows for query t, read
    # DIRECTLY from the cache by its block table (the independent ground truth the
    # gather must reproduce). Also the absolute positions of those rows (block-major,
    # 0..seq_len-1) for the rope.
    contig_rows: list[np.ndarray] = []
    contig_pos: list[np.ndarray] = []
    for t, bt in enumerate(block_tables):
        rows = []
        pos = []
        remaining = int(seq_lens[t])
        for j, bid in enumerate(bt):
            take = bs if j < len(bt) - 1 else last_usage[t]
            rows.append(flat_cache.reshape(num_blocks, bs, LR)[bid, :take, :])
            base = j * bs
            pos.append(np.arange(base, base + take, dtype=np.int64))
            remaining -= take
        contig_rows.append(np.concatenate(rows, axis=0))      # [seq_lens[t], L+R]
        contig_pos.append(np.concatenate(pos, axis=0))        # [seq_lens[t]]
        if remaining != 0:
            raise AssertionError(
                f"[mla_decode_oracle] block_usage for query {t} sums to "
                f"{int(seq_lens[t]) - remaining} != seq_len {int(seq_lens[t])}.")

    return dict(
        flat_cache=flat_cache, num_blocks=num_blocks, block_size=bs,
        block_list=block_list, block_groups=block_groups, block_usage=block_usage,
        contig_rows=contig_rows, contig_pos=contig_pos, seq_lens=seq_lens.copy(),
    )


def validate(
    tol: float = 1e-2,
    flatpa_dense_tol: float = 1e-6,
    seed: int = 0,
    verbose: bool = True,
) -> dict:
    """The W2.2 GATE.

    For GLM-5.2 + DeepSeek-V3 + Kimi-K2.7 dims:
      1. assert flat_pa block-flash (A) == dense softmax (B) to < 1e-6 — proves the
         serve-path block-online-softmax is algebraically the dense softmax our
         fused single-SDPA kernel computes (the reformulation is exact).
      2. assert the full node-chain (absorb + in-graph-rope + dense-SDPA + V-up),
         fp32, == the flat_pa serve oracle (A) re-expressed end-to-end to < 1e-6.
      3. assert the bf16 served-precision chain == the fp32 reference within the
         DESIGN band (relNorm < tol == 1e-2). This is the load-bearing gate.

    LOUD raise listing all failures.
    """
    if flatpa_dense_tol >= tol:
        raise ValueError("[mla_decode_oracle] flatpa/dense tol must be << bf16 tol.")
    families = (("glm_5.2", GLM52_MLA), ("deepseek_v3", DEEPSEEK_V3_MLA),
                ("kimi_k2.7", KIMI_K27_MLA))
    results: dict[str, dict] = {}
    failures: list[str] = []
    # small but representative: a few decode queries, a few blocks of context.
    B = 3
    for name, dims in families:
        Skv = 5 * dims.block_size + 17     # multiple blocks + a partial tail
        q, latent, kv_b, ctx_lens, q_pos, cache_pos = _rng_inputs(dims, B, Skv, seed)

        # ---- (1) flat_pa block-flash vs dense (needs the ABSORBED latent query) ----
        # Build the absorbed latent query directly (rope applied to q_pe + cache pe
        # consistently for BOTH oracles so the comparison isolates the softmax math).
        style = style_from_interleave(dims.rope_interleave)
        rcache = build_cos_sin_cache(
            dims.qk_rope_head_dim,
            int(max(q_pos.max(), cache_pos.max())) + 1, dims.rope_theta)
        P = dims.qk_nope_head_dim
        L = dims.kv_lora_rank
        R = dims.qk_rope_head_dim
        q_nope = q[:, :, :P]
        q_pe = rope_oracle(q[:, :, P:], q_pos, rcache, style)
        cache_pe = rope_oracle(latent[:, L:].reshape(Skv, 1, R), cache_pos, rcache,
                               style).reshape(Skv, R)
        latent_roped = np.concatenate([latent[:, :L], cache_pe], axis=-1)
        W_UK_T, W_UV = derive_absorb_weights(kv_b, dims)
        ql_nope, q_pe_out = absorb_query(
            np.concatenate([q_nope, q_pe], axis=-1), W_UK_T, dims)
        a = mla_decode_oracle_flatpa(ql_nope, q_pe_out, latent_roped, ctx_lens, dims)
        b = mla_decode_oracle_dense(ql_nope, q_pe_out, latent_roped, ctx_lens, dims)
        rn_flatpa_dense = rel_norm(a, b)

        # ---- (2) full fp32 chain vs the flat_pa serve oracle, end-to-end ----
        # The serve oracle's output is per-head V (apply V-up to `a`).
        serve_out = v_up_proj(a, W_UV, dims)               # [B, N*V]
        chain_fp32 = mla_decode_full_chain(
            q, latent, kv_b, q_pos, cache_pos, ctx_lens, dims, bf16=False)
        rn_chain_fp32 = rel_norm(chain_fp32, serve_out)

        # ---- (3) bf16 served chain vs the fp32 serve reference ----
        chain_bf16 = mla_decode_full_chain(
            q, latent, kv_b, q_pos, cache_pos, ctx_lens, dims, bf16=True)
        rn_chain_bf16 = rel_norm(chain_bf16, serve_out)

        # ---- (4) the DEEPEST guard: materialized per-head MLA (independent path)
        # vs the fp32 chain — proves the ABSORPTION ALGEBRA itself is correct. ----
        materialized = mla_decode_oracle_materialized(
            np.concatenate([q_nope, q_pe], axis=-1), latent_roped, kv_b,
            ctx_lens, dims)
        rn_absorb_identity = rel_norm(chain_fp32, materialized)

        # ---- (5) PAGED BLOCK-GATHER (the W2.2 NODE-0 prepend, card-free).
        # Build a realistic scattered paged layout for this batch (the runnable
        # block_list/groups/usage), gather it, and prove TWO things:
        #   (5a) the gathered valid rows == the contiguous rows read DIRECTLY from
        #        the cache by the block table (relNorm 0 -> the index_select is exact);
        #   (5b) the full MLA chain over the GATHERED latent == the chain over the
        #        directly-read contiguous latent (relNorm < flatpa_dense_tol) -> the
        #        gather-prepended kernel == the runnable forward_mqa paged path.
        # Use NEW per-query seq_lens (each a few blocks + a partial tail) so the
        # gather geometry (multi-block, scattered ids, tail block_usage) is exercised.
        seq_lens = (np.arange(B, dtype=np.int64) * dims.block_size
                    + dims.block_size + 5)         # B distinct multi-block lengths
        layout = build_paged_layout(seq_lens, dims, seed=seed)
        latent_kv_g, ctx_lens_g = paged_block_gather(
            layout["flat_cache"], layout["block_list"], layout["block_groups"],
            layout["block_usage"], dims, batch_size=B)
        # (5a) exact gather: per query, the first ctx_lens_g[t] rows of latent_kv_g
        # must equal the contiguous rows read directly from the cache.
        rn_gather_rows = 0.0
        ctx_mismatch = 0
        for t in range(B):
            if int(ctx_lens_g[t]) != int(seq_lens[t]):
                ctx_mismatch += 1
            cgot = latent_kv_g[t, :int(seq_lens[t]), :]
            cref = layout["contig_rows"][t]
            rn_gather_rows = max(rn_gather_rows, rel_norm(cgot, cref))
        # (5b) attention parity: run the absorb+rope+dense-SDPA+V-up over the GATHERED
        # latent vs over a contiguous cache built from the SAME rows. The fused kernel
        # ropes the cache pe in-graph, so feed BOTH paths un-roped pe + the per-row
        # positions (block-major) and let mla_decode_full_chain do the rope.
        # gathered path: cache is latent_kv_g[t] padded to S; positions are 0..S-1
        # per query with pad rows excluded by ctx_lens_g.
        Sg = latent_kv_g.shape[1]
        # one shared q for this sub-batch (decode pos == ctx-1).
        rng_g = np.random.default_rng(seed + 777)
        N = dims.num_heads
        qg = (rng_g.standard_normal((B, N, P + R)) * 0.1).astype(np.float32)
        qg_pos = (ctx_lens_g - 1).astype(np.int64)
        # full chain over the GATHERED latent (per-query independent caches stacked):
        # mla_decode_full_chain takes a single [Skv,L+R] cache shared by all queries
        # with per-query seq_offsets; here each query has its OWN gathered cache, so
        # run it per query (B==small) and stack.
        def _chain_one(ti, latent_one, ctx_one, pos_one):
            cache_positions_one = np.arange(latent_one.shape[0], dtype=np.int64)
            return mla_decode_full_chain(
                qg[ti:ti + 1], latent_one, kv_b,
                np.array([pos_one], dtype=np.int64), cache_positions_one,
                np.array([ctx_one], dtype=np.int64), dims, bf16=False)
        gpath = np.zeros((B, N * dims.v_head_dim), dtype=np.float64)
        cpath = np.zeros((B, N * dims.v_head_dim), dtype=np.float64)
        for t in range(B):
            gpath[t] = _chain_one(t, latent_kv_g[t], int(ctx_lens_g[t]), int(qg_pos[t]))[0]
            # contiguous reference cache: exactly the valid rows (no pad), positions 0..
            cref = layout["contig_rows"][t]
            cpath[t] = _chain_one(t, cref, int(seq_lens[t]), int(qg_pos[t]))[0]
        rn_gather_attn = rel_norm(gpath, cpath)

        # ---- (5c) the KERNEL's EXACT NODE-0 contract: a per-query block_table [B,MB]
        # (un-flattened block_list, short queries pad-extended with a spare block) ->
        # latent_kv [B, S=MB*bs, L+R] via paged_block_gather_table (the gather_fwd +
        # reshape the on-card op emits). Build the matching per-row VALID mask (==
        # attn_bias from block_usage) and assert: the table-gather + masked chain ==
        # the contiguous chain. This is the spec the on-card recipe re-validation hits.
        bs = dims.block_size
        n_blocks_per = [(int(s) + bs - 1) // bs for s in seq_lens]
        MB = max(n_blocks_per)
        # build block_table [B,MB] from the layout's per-query block ids; pad a short
        # query's tail with a SPARE block id (its rows are masked off by ctx, so any
        # in-range id is fine -- mirrors _PAD_BLOCK_ID landing on a real-but-masked row).
        spare = int(layout["block_list"].max())     # any valid block id
        # recover per-query block ids by walking block_groups in order.
        per_q_ids: list[list[int]] = [[] for _ in range(B)]
        for g in range(layout["block_list"].shape[0]):
            per_q_ids[int(layout["block_groups"][g])].append(int(layout["block_list"][g]))
        block_table = np.full((B, MB), spare, dtype=np.int64)
        for t in range(B):
            ids = per_q_ids[t]
            block_table[t, :len(ids)] = ids
        latent_kv_tab = paged_block_gather_table(layout["flat_cache"], block_table, dims)
        Stab = latent_kv_tab.shape[1]                 # == MB*bs
        # per-row valid mask: row j valid iff j < ctx_lens (the additive attn_bias).
        gpath_tab = np.zeros((B, N * dims.v_head_dim), dtype=np.float64)
        for t in range(B):
            ctx = int(seq_lens[t])
            gpath_tab[t] = _chain_one(t, latent_kv_tab[t], ctx, int(qg_pos[t]))[0]
        rn_gather_table = rel_norm(gpath_tab, cpath)

        results[name] = {
            "relNorm_flatpa_vs_dense": rn_flatpa_dense,
            "relNorm_chain_fp32_vs_serve": rn_chain_fp32,
            "relNorm_chain_bf16_vs_serve": rn_chain_bf16,
            "relNorm_absorb_identity": rn_absorb_identity,
            "relNorm_gather_rows": rn_gather_rows,
            "relNorm_gather_attn": rn_gather_attn,
            "relNorm_gather_table": rn_gather_table,
            "gather_ctx_mismatch": ctx_mismatch,
            "gather_width_S": Sg,
            "gather_table_S": Stab,
        }
        if not (rn_gather_table < flatpa_dense_tol):
            failures.append(
                f"{name}: block_table-gather chain vs contiguous chain relNorm "
                f"{rn_gather_table:.2e} >= {flatpa_dense_tol} -- the kernel's exact "
                f"NODE-0 contract (gather_fwd on [B,MB] block_table + reshape) does "
                f"NOT reproduce the paged path.")
        if ctx_mismatch:
            failures.append(
                f"{name}: paged-gather ctx_lens mismatch in {ctx_mismatch}/{B} queries "
                f"-- block_usage summation != seq_len (gather valid-len is WRONG).")
        if not (rn_gather_rows < flatpa_dense_tol):
            failures.append(
                f"{name}: paged-gather rows vs direct-read relNorm {rn_gather_rows:.2e} "
                f">= {flatpa_dense_tol} -- the index_select/block_groups gather does "
                f"NOT reproduce the contiguous cache (NODE-0 gather is WRONG).")
        if not (rn_gather_attn < flatpa_dense_tol):
            failures.append(
                f"{name}: gather-prepended chain vs contiguous chain relNorm "
                f"{rn_gather_attn:.2e} >= {flatpa_dense_tol} -- the gather-extended "
                f"kernel does NOT match the runnable forward_mqa paged path.")
        if not (rn_flatpa_dense < flatpa_dense_tol):
            failures.append(
                f"{name}: flat_pa(block-flash) vs dense relNorm {rn_flatpa_dense:.2e} "
                f">= {flatpa_dense_tol} — the block-online-softmax reformulation is "
                f"NOT exact; the fused single-SDPA path would NOT match the serve path.")
        if not (rn_chain_fp32 < flatpa_dense_tol):
            failures.append(
                f"{name}: full fp32 chain vs serve-oracle relNorm {rn_chain_fp32:.2e} "
                f">= {flatpa_dense_tol} — absorb/rope/V-up node-chain math is WRONG.")
        if not (rn_chain_bf16 < tol):
            failures.append(
                f"{name}: bf16 served chain vs serve relNorm {rn_chain_bf16:.2e} "
                f">= DESIGN tol {tol}.")
        if not (rn_absorb_identity < flatpa_dense_tol):
            failures.append(
                f"{name}: ABSORPTION-IDENTITY broke — materialized per-head MLA vs "
                f"absorbed-latent chain relNorm {rn_absorb_identity:.2e} >= "
                f"{flatpa_dense_tol}. The W_UK_T/W_UV absorb is NOT algebraically "
                f"equal to materialized MLA (the kernel's core identity is wrong).")

    if verbose:
        print("=" * 78)
        print("MLA-decode megakernel CPU fp32 oracle gate (W2.2) — vs runnable "
              "flat_pa_mla + absorb + V-up")
        print("=" * 78)
        for name, r in results.items():
            print(f"  {name:13s} flatpa==dense={r['relNorm_flatpa_vs_dense']:.2e}  "
                  f"chain_fp32={r['relNorm_chain_fp32_vs_serve']:.2e}  "
                  f"chain_bf16={r['relNorm_chain_bf16_vs_serve']:.2e}  "
                  f"absorb_id={r['relNorm_absorb_identity']:.2e}")
            print(f"  {'':13s} paged-gather: rows={r['relNorm_gather_rows']:.2e}  "
                  f"attn(gather==contig)={r['relNorm_gather_attn']:.2e}  "
                  f"table-gather={r['relNorm_gather_table']:.2e}  "
                  f"ctx_mismatch={r['gather_ctx_mismatch']}  S={r['gather_width_S']}/{r['gather_table_S']}")
        print("-" * 78)
    if failures:
        raise RuntimeError(
            "[mla_decode_oracle] GATE FAILED:\n  - " + "\n  - ".join(failures))
    if verbose:
        print(f"GATE PASS: flat_pa==dense AND fp32 chain==serve (< {flatpa_dense_tol:.0e}), "
              f"bf16 chain < DESIGN tol {tol:.0e}, all MLA families.\n")
    return results


if __name__ == "__main__":
    validate(verbose=True)
    print("ALL MLA-DECODE ORACLE GATES PASSED.")
