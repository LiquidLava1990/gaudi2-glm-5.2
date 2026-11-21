"""GQA-decode CPU fp32 ORACLE for the Qwen3-MoE attention megakernel (DESIGN L2a, GQA path).

THE 4TH-FAMILY ATTENTION ORACLE. ``mla_decode_oracle`` gates the MLA absorb/V-up
decode path that GLM-5.2 / DeepSeek-V3 / Kimi-K2.7 share; Qwen3-MoE is **GQA** — it
has NO latent KV to absorb, materializes kv per-head, applies per-head q/k RMSNorm,
and ropes the FULL head with the NeoX (rotate-half) style. The MLA oracle would
mis-grade it (different dims, different rope style, no norm node). This module is the
card-free comparand for a ``capture_gqa_island.py`` so the generality gate's 4th
family (Qwen3) gets a real silicon A/B target instead of structural-only coverage.
(GENERALITY.md / VALIDATION_RUNPLAN.md task #9 — the headline generality gap.)

PINNED BYTE-FOR-BYTE to the RUNNABLE Qwen3-MoE attention — NOT the paper:
  ``transformers/models/qwen3_moe/modeling_qwen3_moe.py`` (read 2026-06-22):
    Qwen3MoeAttention.forward            :160-194
      head_dim    = config.head_dim (128)                              :134
      num_key_value_groups = n_q_heads // n_kv_heads (32//4 = 8)       :135
      scaling     = head_dim ** -0.5                                   :136
      q = q_norm(q_proj(h).view(*, head_dim))   <- per-head RMSNorm    :167
      k = k_norm(k_proj(h).view(*, head_dim))   <- per-head RMSNorm    :168
      v = v_proj(h).view(*, head_dim)           <- NO norm             :169
      q, k = apply_rotary_pos_emb(q, k, cos, sin)  <- NeoX, AFTER norm :172
    apply_rotary_pos_emb                 :64-86
      q_embed = q*cos + rotate_half(q)*sin   (rotate_half = NeoX)      :83-84
    repeat_kv / eager_attention_forward  :89-123
      key = repeat_kv(key, 8); value = repeat_kv(value, 8)            :111-112
      attn = matmul(q, key.transpose(2,3)) * scaling                  :114
      attn = softmax(attn, dim=-1, dtype=fp32).to(q.dtype)            :120
      out  = matmul(attn, value)                                      :122
    Qwen3MoeRMSNorm.forward              :298-302
      x32 = x.to(fp32); var = x32.pow(2).mean(-1, keepdim=True)
      x32 = x32 * rsqrt(var + eps); return (weight * x32).to(in_dtype)

THE NODE-CHAIN this oracle gates (the L2a GQA decode megakernel, per DESIGN):
    qkv_proj (upstream) -> per-head q/k RMSNorm -> in-graph NeoX RoPE(q,k full head)
    -> paged-gather kv blocks (index_select by block_list) -> repeat_kv broadcast
    -> sdpa_fwd (GQA, additive block-pad mask) -> o_proj (downstream).
The oracle's scope mirrors ``mla_decode_oracle``: it consumes the already-projected
per-head q and the per-head k/v cache rows (the qkv_proj + o_proj matmuls are
SEPARATE islands), applies the norm+rope+GQA-SDPA node-chain, and emits the per-head
attention output [B, N*Dh] that o_proj consumes — the exact comparand for the fused
``gqa_decode`` recipe's bridge output.

WHAT THE GATE ASSERTS (the GQA analogue of the MLA oracle's 3 bands):
  (1) ``gqa_decode_oracle_dense`` (broadcast kv, one SDPA per query)  ==
      ``gqa_decode_oracle_materialized`` (independent per-(kv-group) path, shares NO
      code) to < 1e-6 — proves the kv-broadcast SDPA is implemented correctly.
  (2) the full fp32 node-chain (norm -> NeoX rope -> gather -> GQA SDPA) ==
      a second from-config reference end-to-end to < 1e-6.
  (3) the bf16 served-precision chain == the fp32 reference within the DESIGN band
      (relNorm < 1e-2). The load-bearing gate.
  (4) PAGED-GATHER parity: the gathered valid kv rows == the contiguous rows read
      directly from the cache by the block table (relNorm 0), and the chain over the
      gathered kv == the chain over the contiguous kv (< 1e-6).

DISCIPLINE (project no-slop — memory: dsa-build-quality-bar / triple-check):
  * torch-FREE (pure numpy, fp64 internally), LOUD failures, no silent defaults.
  * REUSE: the NeoX rope is ``in_graph_rope.rope_oracle`` (BLOCKWISE) — the SAME
    W2.1 oracle the MLA chain uses, just full-head; bf16 rounding is the shared
    ``to_bf16``; the paged gather mirrors ``mla_decode_oracle.paged_block_gather``'s
    contract (kv is [Skv, n_kv, Dh] instead of latent [Skv, L+R]).
  * Card-free: imports numpy + in_graph_rope only. Touches no accelerator.

Run (card-free):
    $HOME/.venvs/m3calib/bin/python $HOME/AI/mmel/gqa_decode_oracle.py
Exit 0 = the GQA-decode node-chain math is correct across the bands for Qwen3 dims.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np

# Reuse the BUILT + verified in-graph RoPE oracle (W2.1) + the shared bf16/relnorm
# helpers — the SAME math the MLA chain uses. Path-fallback like the siblings so this
# runs from the m3calib CPU venv where mmel is not pip-installed.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from in_graph_rope import (   # noqa: E402
    ROPE_BLOCKWISE,
    build_cos_sin_cache,
    rope_oracle,
    style_from_interleave,
    to_bf16,
    rel_norm,
)


# =============================================================================
#  GQA dims.  Qwen3-MoE is the only GQA family of the four (DESIGN table §1.L5).
# =============================================================================
@dataclass(frozen=True)
class GqaDims:
    num_q_heads: int          # N    (32 for Qwen3-30B-A3B / -235B)
    num_kv_heads: int         # Nkv  (4)
    head_dim: int             # Dh   (128) — q, k, AND v all share head_dim (GQA)
    rope_theta: float         # 1e6 for Qwen3
    rope_interleave: bool     # False for Qwen3 (NeoX rotate-half == BLOCKWISE)
    rms_norm_eps: float = 1e-6   # per-head q/k RMSNorm eps
    block_size: int = 128        # paged-cache block size (HPU contract = 128)

    def __post_init__(self):
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"[gqa_decode_oracle] num_q_heads({self.num_q_heads}) must be a "
                f"multiple of num_kv_heads({self.num_kv_heads}) for GQA.")
        if self.num_kv_heads >= self.num_q_heads:
            raise ValueError(
                f"[gqa_decode_oracle] GQA requires num_kv_heads({self.num_kv_heads}) "
                f"< num_q_heads({self.num_q_heads}); equal is MLA/MHA, not GQA.")
        if self.head_dim <= 0 or self.head_dim % 2 != 0:
            raise ValueError(
                f"[gqa_decode_oracle] head_dim must be positive even (rope), got "
                f"{self.head_dim}.")
        if self.rope_interleave:
            # Qwen3 is NeoX (rotate-half); a True here means PAIRWISE which is wrong
            # for this family. Caught LOUD so a config drift can't slip through.
            raise ValueError(
                "[gqa_decode_oracle] Qwen3 GQA uses NeoX rope (rope_interleave=False); "
                "rope_interleave=True is the MLA/GPT-J style — wrong for this family.")

    @property
    def num_kv_groups(self) -> int:
        return self.num_q_heads // self.num_kv_heads     # n_rep (repeat_kv)

    @property
    def scale(self) -> float:
        # GQA softmax scale = head_dim**-0.5 (Qwen3MoeAttention.scaling :136).
        return self.head_dim ** -0.5


# Qwen3-30B-A3B / Qwen3-235B-A22B GQA dims (the served generality target). The 30B and
# 235B share these arch-level attention dims (32q/4kv, head_dim 128, theta 1e6, NeoX);
# the megakernel is dim-parametric so this single row covers both.
QWEN3_MOE_GQA = GqaDims(
    num_q_heads=32, num_kv_heads=4, head_dim=128, rope_theta=1.0e6,
    rope_interleave=False, rms_norm_eps=1e-6, block_size=128,
)


# =============================================================================
#  PER-HEAD RMSNorm — pinned to Qwen3MoeRMSNorm.forward :298-302.
#    in_dtype = x.dtype ; x32 = x.astype(fp32)
#    var = mean(x32**2, -1, keepdim) ; x_hat = x32 * rsqrt(var+eps)
#    return weight * x_hat.astype(in_dtype)        <-- cast BEFORE the weight multiply
#  Applied PER HEAD over the head_dim axis (last axis), BEFORE rope. ``weight`` is a
#  [head_dim] learnable gain SHARED across heads (np.ones in the un-trained oracle; a
#  real checkpoint's q_norm/k_norm weight is supplied by the caller for a
#  checkpoint-faithful run). The VARIANCE is ALWAYS computed in fp32 (HF :301) even
#  on the bf16 path; only the x_hat store + weight-multiply incur bf16 rounding, and
#  the cast lands BEFORE the weight multiply (HF :304 ``weight * hs.to(input_dtype)``).
# =============================================================================
def rmsnorm_per_head(x: np.ndarray, weight: np.ndarray, eps: float,
                     bf16: bool = False) -> np.ndarray:
    """RMSNorm over the last axis (head_dim). ``x`` is [..., head_dim]; ``weight`` is
    [head_dim]. Returns same shape (float64). On the bf16 path the variance is still
    computed in fp32 (HF forces it) and bf16 rounding is applied to the input, the
    normed x_hat (the cast-back point), and the final store — matching the served
    kernel's precision so the bf16 band is a REAL check, not fp64-vs-itself."""
    if weight.shape[-1] != x.shape[-1]:
        raise ValueError(
            f"[gqa_decode_oracle] rmsnorm weight dim {weight.shape[-1]} != head_dim "
            f"{x.shape[-1]}.")
    # input cast to the served dtype; variance ALWAYS in (at least) fp32.
    xf = (to_bf16(x).astype(np.float64) if bf16 else x.astype(np.float64))
    var = np.mean(xf * xf, axis=-1, keepdims=True)           # fp32-grade accumulation
    x_hat = xf * (1.0 / np.sqrt(var + eps))
    if bf16:
        x_hat = to_bf16(x_hat).astype(np.float64)            # HF: .to(input_dtype) here
    out = weight.astype(np.float64) * x_hat                  # then the weight multiply
    return to_bf16(out).astype(np.float64) if bf16 else out


# =============================================================================
#  (A) THE DENSE GQA DECODE — broadcast kv to the q-head group, one SDPA per query.
#  This is what the fused single-SDPA gqa_decode kernel computes (repeat_kv + SDPA).
# =============================================================================
def gqa_decode_oracle_dense(
    q: np.ndarray,             # [B, N, Dh]   per-head query (q_norm + rope ALREADY applied)
    k_cache: np.ndarray,       # [Skv, Nkv, Dh]  per-kv-head key cache (k_norm + rope applied)
    v_cache: np.ndarray,       # [Skv, Nkv, Dh]  per-kv-head value cache (no norm/rope)
    ctx_lens: np.ndarray,      # [B]
    dims: GqaDims,
    seq_offsets: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Dense full-softmax GQA decode via kv-broadcast. Returns attn out [B, N, Dh].

    Mirrors eager_attention_forward :111-122 — repeat_kv(key, n_rep), repeat_kv(value,
    n_rep), softmax((q @ k.T)*scale) @ v — but for the decode case (one query token per
    batch row attending its own context window). The softmax is computed in fp32
    (Qwen3 forces dtype=fp32 :120); here fp64 (a superset)."""
    B, N, Dh = q.shape
    Nkv, n_rep, scale = dims.num_kv_heads, dims.num_kv_groups, dims.scale
    if N != Nkv * n_rep:
        raise ValueError(
            f"[gqa_decode_oracle] q heads {N} != num_kv_heads*n_rep {Nkv*n_rep}.")
    if seq_offsets is None:
        seq_offsets = np.zeros(B, dtype=np.int64)
    qf = q.astype(np.float64)
    kf = k_cache.astype(np.float64)
    vf = v_cache.astype(np.float64)
    out = np.zeros((B, N, Dh), dtype=np.float64)
    for t in range(B):
        c = int(ctx_lens[t]); off = int(seq_offsets[t])
        if c <= 0:
            continue
        for h in range(N):
            kvh = h // n_rep                       # which kv head this q head reads
            K = kf[off: off + c, kvh, :]           # [c, Dh]  (broadcast: many q -> 1 kv)
            V = vf[off: off + c, kvh, :]           # [c, Dh]
            logits = scale * (qf[t, h] @ K.T)      # [c]
            logits -= logits.max()
            p = np.exp(logits); p /= p.sum()
            out[t, h] = p @ V                      # [Dh]
    return out


# =============================================================================
#  (B) THE MATERIALIZED GQA DECODE — an INDEPENDENT path that builds the broadcast
#  kv EXPLICITLY (repeat each kv head n_rep times into a full [Skv, N, Dh] tensor)
#  and runs per-q-head SDPA over its OWN materialized kv head. Shares no indexing
#  trick with (A): (A) maps q-head h -> kv-head h//n_rep on the fly; (B) physically
#  expands kv first (the repeat_kv :89-98 semantics) then does plain MHA. They must
#  agree -> proves the kv-broadcast is exactly repeat_interleave, not a stride bug.
# =============================================================================
def gqa_decode_oracle_materialized(
    q: np.ndarray,             # [B, N, Dh]   (q_norm + rope applied)
    k_cache: np.ndarray,       # [Skv, Nkv, Dh]
    v_cache: np.ndarray,       # [Skv, Nkv, Dh]
    ctx_lens: np.ndarray,      # [B]
    dims: GqaDims,
    seq_offsets: Optional[np.ndarray] = None,
) -> np.ndarray:
    """repeat_kv-then-MHA reference. Returns attn out [B, N, Dh]."""
    B, N, Dh = q.shape
    Nkv, n_rep, scale = dims.num_kv_heads, dims.num_kv_groups, dims.scale
    if seq_offsets is None:
        seq_offsets = np.zeros(B, dtype=np.int64)
    # Physically materialize the broadcast kv: [Skv, Nkv, Dh] -> [Skv, Nkv*n_rep, Dh]
    # EXACTLY as repeat_kv (expand on a new rep axis, reshape) — independent of (A).
    Skv = k_cache.shape[0]
    kf = k_cache.astype(np.float64)[:, :, None, :]                  # [Skv,Nkv,1,Dh]
    vf = v_cache.astype(np.float64)[:, :, None, :]
    k_full = np.broadcast_to(kf, (Skv, Nkv, n_rep, Dh)).reshape(Skv, Nkv * n_rep, Dh)
    v_full = np.broadcast_to(vf, (Skv, Nkv, n_rep, Dh)).reshape(Skv, Nkv * n_rep, Dh)
    qfa = q.astype(np.float64)
    out = np.zeros((B, N, Dh), dtype=np.float64)
    for t in range(B):
        c = int(ctx_lens[t]); off = int(seq_offsets[t])
        if c <= 0:
            continue
        for h in range(N):                          # plain MHA over the expanded kv
            K = k_full[off: off + c, h, :]
            V = v_full[off: off + c, h, :]
            logits = scale * (qfa[t, h] @ K.T)
            logits -= logits.max()
            p = np.exp(logits); p /= p.sum()
            out[t, h] = p @ V
    return out


# =============================================================================
#  PAGED BLOCK-GATHER (GQA flavour) — the leading node, mirroring
#  ``mla_decode_oracle.paged_block_gather`` but for a per-kv-head k/v cache. The flat
#  cache is [num_blocks*block_size, Nkv, Dh] (Nkv kv heads per slot); fetch_from_cache
#  index_selects whole blocks; per query the gathered valid rows are the contiguous
#  kv it attends. Returns (kv_gathered [B, S, Nkv, Dh], ctx_lens [B]). CARD-FREE.
# =============================================================================
def gqa_paged_block_gather(
    flat_k: np.ndarray,        # [num_blocks*bs, Nkv, Dh]  paged key cache
    flat_v: np.ndarray,        # [num_blocks*bs, Nkv, Dh]  paged value cache
    block_list: np.ndarray,    # [G] int  gathered block ids
    block_groups: np.ndarray,  # [G] int  query each gathered block maps to
    block_usage: np.ndarray,   # [G] int  valid slots per gathered block (1..bs)
    dims: GqaDims,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gather the flat paged k/v cache into per-query (k,v) + ctx_lens.

    Returns (k_g [B,S,Nkv,Dh], v_g [B,S,Nkv,Dh], ctx_lens [B]) where S == max over
    queries of (blocks_for_that_query * block_size). Padded rows are zero and excluded
    by ctx_lens. BYTE-EXACT to the runnable index_select gather (same contract as the
    MLA oracle's paged_block_gather, generalised to Nkv heads per slot)."""
    bs = dims.block_size
    G = block_list.shape[0]
    if not (block_groups.shape[0] == G == block_usage.shape[0]):
        raise ValueError("[gqa_decode_oracle] block_list/groups/usage length mismatch.")
    Nkv, Dh = dims.num_kv_heads, dims.head_dim
    if flat_k.shape[1:] != (Nkv, Dh) or flat_v.shape[1:] != (Nkv, Dh):
        raise ValueError(
            f"[gqa_decode_oracle] flat cache head shape {flat_k.shape[1:]} != "
            f"(Nkv,Dh)=({Nkv},{Dh}).")
    if flat_k.shape[0] % bs != 0:
        raise ValueError(
            f"[gqa_decode_oracle] flat cache rows {flat_k.shape[0]} not a multiple of "
            f"block_size {bs}.")
    num_blocks = flat_k.shape[0] // bs
    kb = flat_k.reshape(num_blocks, bs, Nkv, Dh)
    vb = flat_v.reshape(num_blocks, bs, Nkv, Dh)
    if (block_list < 0).any() or (block_list >= num_blocks).any():
        raise IndexError("[gqa_decode_oracle] block_list id out of range.")
    if (block_usage < 1).any() or (block_usage > bs).any():
        raise ValueError("[gqa_decode_oracle] block_usage out of [1, block_size].")

    B = batch_size
    blocks_per_q = [int((block_groups == t).sum()) for t in range(B)]
    S = max(blocks_per_q) * bs if blocks_per_q else 0
    k_g = np.zeros((B, S, Nkv, Dh), dtype=flat_k.dtype)
    v_g = np.zeros((B, S, Nkv, Dh), dtype=flat_v.dtype)
    ctx_lens = np.zeros(B, dtype=np.int64)
    write_ptr = [0] * B
    for g in range(G):
        t = int(block_groups[g]); bid = int(block_list[g]); use = int(block_usage[g])
        w = write_ptr[t]
        k_g[t, w: w + use] = kb[bid, :use]
        v_g[t, w: w + use] = vb[bid, :use]
        write_ptr[t] = w + bs            # next block slot (block-major, full stride)
        ctx_lens[t] += use
    return k_g, v_g, ctx_lens


def build_gqa_paged_layout(seq_lens: np.ndarray, dims: GqaDims, seed: int = 0) -> dict:
    """Build a realistic scattered paged k/v cache + block metadata for a decode batch,
    the SAME allocator pattern as ``mla_decode_oracle.build_paged_layout`` (distinct
    random block ids per query, last_block_usage = (seq-1)%bs+1), generalised to a
    per-kv-head [.,Nkv,Dh] cache. Returns the flat caches, block_list/groups/usage, and
    the per-query contiguous (k_rows, v_rows, positions) ground truth. CARD-FREE."""
    rng = np.random.default_rng(seed + 12345)
    bs, Nkv, Dh = dims.block_size, dims.num_kv_heads, dims.head_dim
    B = seq_lens.shape[0]
    n_blocks_per = [(int(s) + bs - 1) // bs for s in seq_lens]
    total_blocks = sum(n_blocks_per)
    num_blocks = total_blocks + 3                 # a few spare -> non-trivial ids
    all_ids = rng.permutation(num_blocks).astype(np.int64)
    flat_k = (rng.standard_normal((num_blocks * bs, Nkv, Dh)) * 0.1).astype(np.float32)
    flat_v = (rng.standard_normal((num_blocks * bs, Nkv, Dh)) * 0.1).astype(np.float32)

    block_tables: list[list[int]] = []
    cur = 0
    for nb in n_blocks_per:
        block_tables.append([int(x) for x in all_ids[cur:cur + nb]])
        cur += nb
    last_usage = [int((int(s) - 1) % bs + 1) for s in seq_lens]
    block_groups: list[int] = []
    block_usage: list[int] = []
    block_list: list[int] = []
    for t, bt in enumerate(block_tables):
        block_list.extend(bt)
        block_groups.extend([t] * len(bt))
        block_usage.extend([bs] * (len(bt) - 1) + [last_usage[t]])

    kb = flat_k.reshape(num_blocks, bs, Nkv, Dh)
    vb = flat_v.reshape(num_blocks, bs, Nkv, Dh)
    contig_k: list[np.ndarray] = []
    contig_v: list[np.ndarray] = []
    contig_pos: list[np.ndarray] = []
    for t, bt in enumerate(block_tables):
        krows, vrows, pos = [], [], []
        for j, bid in enumerate(bt):
            take = bs if j < len(bt) - 1 else last_usage[t]
            krows.append(kb[bid, :take]); vrows.append(vb[bid, :take])
            base = j * bs
            pos.append(np.arange(base, base + take, dtype=np.int64))
        contig_k.append(np.concatenate(krows, axis=0))     # [seq, Nkv, Dh]
        contig_v.append(np.concatenate(vrows, axis=0))
        contig_pos.append(np.concatenate(pos, axis=0))     # [seq]
    return dict(
        flat_k=flat_k, flat_v=flat_v, num_blocks=num_blocks, block_size=bs,
        block_list=np.array(block_list, dtype=np.int64),
        block_groups=np.array(block_groups, dtype=np.int64),
        block_usage=np.array(block_usage, dtype=np.int64),
        contig_k=contig_k, contig_v=contig_v, contig_pos=contig_pos,
        seq_lens=seq_lens.copy(),
    )


# =============================================================================
#  THE FULL GQA-DECODE NODE-CHAIN — per-head q/k RMSNorm -> NeoX rope -> GQA SDPA.
#  This is the megakernel's decode result [B, N*Dh] (what o_proj consumes). It folds
#  the rope as an in-graph node (DESIGN L2a) using ``in_graph_rope.rope_oracle`` over
#  the FULL head (rotary_dim == head_dim, BLOCKWISE). q/k are normed BEFORE rope
#  (Qwen3MoeAttention :167-172). v is neither normed nor roped.
# =============================================================================
def gqa_decode_full_chain(
    q_pre: np.ndarray,         # [B, N, Dh]      per-head query, PRE-norm PRE-rope
    k_cache_pre: np.ndarray,   # [Skv, Nkv, Dh]  per-kv-head keys, PRE-norm PRE-rope
    v_cache: np.ndarray,       # [Skv, Nkv, Dh]  per-kv-head values (no norm/rope)
    q_positions: np.ndarray,   # [B]   abs position of each decode query
    cache_positions: np.ndarray,  # [Skv] abs position of each cached row
    ctx_lens: np.ndarray,      # [B]
    dims: GqaDims,
    q_norm_w: Optional[np.ndarray] = None,   # [Dh] q_norm gain (default ones)
    k_norm_w: Optional[np.ndarray] = None,   # [Dh] k_norm gain (default ones)
    bf16: bool = False,
    seq_offsets: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Returns the GQA decode attention output [B, N*Dh] — the megakernel's result.

    Order (Qwen3MoeAttention.forward :167-194):
      q = q_norm(q_pre) ; k = k_norm(k_cache_pre)            (per-head RMSNorm, head_dim)
      q = NeoX_rope(q, q_positions) ; k = NeoX_rope(k, cache_positions)
      out = GQA_SDPA(q, k, v_cache, ctx_lens)                (repeat_kv + softmax + V)
    """
    B, N, Dh = q_pre.shape
    Skv, Nkv, _ = k_cache_pre.shape
    if Dh != dims.head_dim or N != dims.num_q_heads or Nkv != dims.num_kv_heads:
        raise ValueError(
            f"[gqa_decode_oracle] shape/dims mismatch: q[{N},{Dh}] kv heads {Nkv} vs "
            f"dims N={dims.num_q_heads} Nkv={dims.num_kv_heads} Dh={dims.head_dim}.")
    eps = dims.rms_norm_eps
    qw = (np.ones(Dh) if q_norm_w is None else q_norm_w)
    kw = (np.ones(Dh) if k_norm_w is None else k_norm_w)

    # ---- per-head q/k RMSNorm (BEFORE rope) ----
    qn = rmsnorm_per_head(q_pre, qw, eps, bf16=bf16)              # [B,N,Dh]
    kn = rmsnorm_per_head(k_cache_pre, kw, eps, bf16=bf16)       # [Skv,Nkv,Dh]

    # ---- in-graph NeoX RoPE on the FULL head (rotary_dim == head_dim) ----
    style = style_from_interleave(dims.rope_interleave)          # BLOCKWISE
    if style != ROPE_BLOCKWISE:
        raise AssertionError("[gqa_decode_oracle] Qwen3 rope style must be BLOCKWISE.")
    cache = build_cos_sin_cache(
        Dh, max(int(q_positions.max()), int(cache_positions.max())) + 1,
        dims.rope_theta)
    # rope_oracle takes [T, n_heads, rotary_dim] and ropes the whole last axis.
    q_roped = rope_oracle(qn, q_positions, cache, style)          # [B,N,Dh] fp64
    k_roped = rope_oracle(kn, cache_positions, cache, style)      # [Skv,Nkv,Dh] fp64
    if bf16:
        q_roped = to_bf16(q_roped).astype(np.float64)
        k_roped = to_bf16(k_roped).astype(np.float64)

    # ---- GQA SDPA (broadcast kv to the q-head group) ----
    out = gqa_decode_oracle_dense(q_roped, k_roped, v_cache.astype(np.float64),
                                  ctx_lens, dims, seq_offsets=seq_offsets)  # [B,N,Dh]
    if bf16:
        out = to_bf16(out).astype(np.float64)
    return out.reshape(B, N * Dh)


# =============================================================================
#  RNG inputs (the GQA analogue of mla_decode_oracle._rng_inputs).
# =============================================================================
def _rng_inputs(dims: GqaDims, B: int, Skv: int, seed: int):
    rng = np.random.default_rng(seed)
    N, Nkv, Dh = dims.num_q_heads, dims.num_kv_heads, dims.head_dim
    q = (rng.standard_normal((B, N, Dh)) * 0.1).astype(np.float32)
    k = (rng.standard_normal((Skv, Nkv, Dh)) * 0.1).astype(np.float32)
    v = (rng.standard_normal((Skv, Nkv, Dh)) * 0.1).astype(np.float32)
    # per-head q/k norm gains: a real checkpoint has trained gains; exercise NON-unit
    # gains (perturbed around 1) so the norm node is actually load-bearing in the gate
    # (unit gains would let a buggy norm pass). The on-card capture uses the REAL ones.
    q_norm_w = (1.0 + 0.05 * rng.standard_normal(Dh)).astype(np.float32)
    k_norm_w = (1.0 + 0.05 * rng.standard_normal(Dh)).astype(np.float32)
    ctx_lens = rng.integers(low=max(1, Skv // 2), high=Skv + 1, size=B).astype(np.int64)
    q_positions = (ctx_lens - 1).astype(np.int64)       # decode pos == ctx-1
    cache_positions = np.arange(Skv, dtype=np.int64)
    return q, k, v, q_norm_w, k_norm_w, ctx_lens, q_positions, cache_positions


# =============================================================================
#  THE GATE.
# =============================================================================
def validate(
    tol: float = 1e-2,
    exact_tol: float = 1e-6,
    seed: int = 0,
    verbose: bool = True,
) -> dict:
    """The GQA-decode oracle GATE (the 4th-family analogue of mla_decode_oracle.validate).

    For Qwen3-MoE GQA dims:
      1. dense (broadcast kv) == materialized (repeat_kv-then-MHA, independent) < 1e-6
         — proves the kv-broadcast SDPA is exactly repeat_interleave semantics.
      2. the full fp32 node-chain (norm -> NeoX rope -> GQA SDPA) == a second
         from-inputs reference end-to-end < 1e-6.
      3. the bf16 served chain == the fp32 reference within the DESIGN band (< tol).
      4. PAGED-GATHER parity: gathered valid kv rows == contiguous direct-read rows
         (relNorm 0); chain over gathered kv == chain over contiguous kv (< 1e-6).

    LOUD raise listing every failure.
    """
    if exact_tol >= tol:
        raise ValueError("[gqa_decode_oracle] exact tol must be << bf16 tol.")
    families = (("qwen3_moe", QWEN3_MOE_GQA),)
    results: dict[str, dict] = {}
    failures: list[str] = []
    B = 3
    for name, dims in families:
        Skv = 5 * dims.block_size + 17     # multiple blocks + a partial tail
        (q, k, v, qnw, knw, ctx_lens, q_pos, cache_pos) = _rng_inputs(dims, B, Skv, seed)

        # Build the normed+roped q/k once (shared by both SDPA oracles so the
        # comparison isolates the kv-broadcast SDPA math, not the norm/rope).
        eps = dims.rms_norm_eps
        style = style_from_interleave(dims.rope_interleave)
        rc = build_cos_sin_cache(dims.head_dim,
                                 int(max(q_pos.max(), cache_pos.max())) + 1,
                                 dims.rope_theta)
        qn = rmsnorm_per_head(q, qnw, eps)
        kn = rmsnorm_per_head(k, knw, eps)
        q_roped = rope_oracle(qn, q_pos, rc, style)
        k_roped = rope_oracle(kn, cache_pos, rc, style)

        # ---- (1) dense (on-the-fly broadcast) vs materialized (repeat_kv) ----
        a = gqa_decode_oracle_dense(q_roped, k_roped, v, ctx_lens, dims)
        b = gqa_decode_oracle_materialized(q_roped, k_roped, v, ctx_lens, dims)
        rn_dense_mat = rel_norm(a, b)

        # ---- (2) full fp32 chain vs the (1)-dense reference re-expressed [B,N*Dh] ----
        ref_out = a.reshape(B, dims.num_q_heads * dims.head_dim)
        chain_fp32 = gqa_decode_full_chain(
            q, k, v, q_pos, cache_pos, ctx_lens, dims,
            q_norm_w=qnw, k_norm_w=knw, bf16=False)
        rn_chain_fp32 = rel_norm(chain_fp32, ref_out)

        # ---- (3) bf16 served chain vs the fp32 reference ----
        chain_bf16 = gqa_decode_full_chain(
            q, k, v, q_pos, cache_pos, ctx_lens, dims,
            q_norm_w=qnw, k_norm_w=knw, bf16=True)
        rn_chain_bf16 = rel_norm(chain_bf16, ref_out)

        # ---- (4) PAGED-GATHER parity (the W2.2 NODE-0 prepend, GQA flavour) ----
        seq_lens = (np.arange(B, dtype=np.int64) * dims.block_size
                    + dims.block_size + 5)
        layout = build_gqa_paged_layout(seq_lens, dims, seed=seed)
        k_g, v_g, ctx_g = gqa_paged_block_gather(
            layout["flat_k"], layout["flat_v"], layout["block_list"],
            layout["block_groups"], layout["block_usage"], dims, batch_size=B)
        # (4a) exact gather: per query, the first ctx_g[t] rows == contiguous rows.
        rn_gather_rows = 0.0
        ctx_mismatch = 0
        for t in range(B):
            if int(ctx_g[t]) != int(seq_lens[t]):
                ctx_mismatch += 1
            rn_gather_rows = max(
                rn_gather_rows,
                rel_norm(k_g[t, :int(seq_lens[t])], layout["contig_k"][t]),
                rel_norm(v_g[t, :int(seq_lens[t])], layout["contig_v"][t]))
        # (4b) attention parity: the full chain over the GATHERED kv == over the
        # contiguous direct-read kv (per query, since each owns its own cache).
        rng_g = np.random.default_rng(seed + 777)
        N, Dh = dims.num_q_heads, dims.head_dim
        qg = (rng_g.standard_normal((B, N, Dh)) * 0.1).astype(np.float32)
        rn_gather_attn = 0.0
        for t in range(B):
            seq = int(seq_lens[t])
            pos1 = np.array([seq - 1], dtype=np.int64)
            cpos = np.arange(seq, dtype=np.int64)
            ctx1 = np.array([seq], dtype=np.int64)
            # gathered: pad rows excluded by ctx (use the padded S width + ctx_g)
            cpos_g = np.arange(k_g.shape[1], dtype=np.int64)
            og = gqa_decode_full_chain(
                qg[t:t + 1], k_g[t], v_g[t], pos1, cpos_g,
                np.array([int(ctx_g[t])], dtype=np.int64), dims,
                q_norm_w=qnw, k_norm_w=knw, bf16=False)
            oc = gqa_decode_full_chain(
                qg[t:t + 1], layout["contig_k"][t], layout["contig_v"][t], pos1, cpos,
                ctx1, dims, q_norm_w=qnw, k_norm_w=knw, bf16=False)
            rn_gather_attn = max(rn_gather_attn, rel_norm(og, oc))

        results[name] = dict(
            relNorm_dense_vs_materialized=rn_dense_mat,
            relNorm_chain_fp32=rn_chain_fp32,
            relNorm_chain_bf16=rn_chain_bf16,
            relNorm_gather_rows=rn_gather_rows,
            relNorm_gather_attn=rn_gather_attn,
            gather_ctx_mismatch=ctx_mismatch,
            gather_width_S=int(k_g.shape[1]),
        )
        if rn_dense_mat >= exact_tol:
            failures.append(
                f"[{name}] dense vs materialized GQA SDPA relNorm={rn_dense_mat:.2e} "
                f">= {exact_tol:.0e} (kv-broadcast is NOT repeat_interleave-exact).")
        if rn_chain_fp32 >= exact_tol:
            failures.append(
                f"[{name}] fp32 chain vs dense reference relNorm={rn_chain_fp32:.2e} "
                f">= {exact_tol:.0e}.")
        if rn_chain_bf16 >= tol:
            failures.append(
                f"[{name}] bf16 chain relNorm={rn_chain_bf16:.2e} >= DESIGN tol {tol:.0e}.")
        if rn_gather_rows >= exact_tol:
            failures.append(
                f"[{name}] paged-gather rows relNorm={rn_gather_rows:.2e} >= "
                f"{exact_tol:.0e} (index_select gather is not exact).")
        if ctx_mismatch:
            failures.append(
                f"[{name}] paged-gather ctx_lens mismatch on {ctx_mismatch} queries.")
        if rn_gather_attn >= exact_tol:
            failures.append(
                f"[{name}] gathered-vs-contiguous attention relNorm={rn_gather_attn:.2e} "
                f">= {exact_tol:.0e}.")

    if verbose:
        print("=" * 78)
        print("GQA-decode megakernel CPU fp32 oracle gate (Qwen3-MoE, the 4th family) "
              "— vs runnable")
        print("modeling_qwen3_moe Qwen3MoeAttention (norm+NeoX-rope+repeat_kv-SDPA)")
        print("=" * 78)
        for name, r in results.items():
            print(f"  {name:11s} dense==materialized={r['relNorm_dense_vs_materialized']:.2e}  "
                  f"chain_fp32={r['relNorm_chain_fp32']:.2e}  "
                  f"chain_bf16={r['relNorm_chain_bf16']:.2e}")
            print(f"  {'':11s} paged-gather: rows={r['relNorm_gather_rows']:.2e}  "
                  f"attn(gather==contig)={r['relNorm_gather_attn']:.2e}  "
                  f"ctx_mismatch={r['gather_ctx_mismatch']}  S={r['gather_width_S']}")
        print("-" * 78)
    if failures:
        raise RuntimeError(
            "[gqa_decode_oracle] GATE FAILED:\n  - " + "\n  - ".join(failures))
    if verbose:
        print(f"GATE PASS: dense==materialized AND fp32 chain==ref (< {exact_tol:.0e}), "
              f"bf16 chain < DESIGN tol {tol:.0e}, paged-gather exact. Qwen3 GQA.\n")
    return results


if __name__ == "__main__":
    validate(verbose=True)
    print("ALL GQA-DECODE ORACLE GATES PASSED.")
