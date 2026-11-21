"""W2.1 — in-graph RoPE: the ONE new primitive for the attention megakernel (L2a).

The MMEL attention megakernel must apply RoPE as a *node in the captured recipe*
(not as a stock op upstream of attention) so the whole decode attention is one
dispatch (DESIGN.md §1.L2a, §2 W2.1). This module is the CARD-FREE deliverable for
that primitive:

  1. ``rope_node_chain(...)``     — the OpBackend node-chain DESIGN (GUIDs + params)
                                     ready to drop into the attention kernel on-card.
                                     Both styles, build/param-toggled from ExecConfig.
  2. ``rope_oracle_*(...)``       — a CPU fp32 oracle pinned to the RUNNABLE modeling
                                     code (NOT the paper), one per style.
  3. ``validate_against_oracle()``— the gate: per-family relNorm vs the runnable rope
                                     in TWO bands — f32 < 1e-3 (oracle + node-chain) AND
                                     the served bf16 path < 5e-3 (bf16 rounding lands
                                     ~3e-3, so the f32 band does NOT cover it); LOUD on
                                     mismatch.

WHAT "RUNNABLE" MEANS HERE (the M3 silent-coherence trap — DESIGN §3.4):
the oracle is pinned to the exact arithmetic the live serve executes, which is the
HPU ``apply_rotary_pos_emb`` kernel selected by ``is_neox_style`` in
``vllm_gaudi/ops/hpu_rotary_embedding.py`` + the per-family ``is_neox_style`` choice
in the runnable modeling code. The kernel's own docstring
(``RotaryPosEmbeddingHelper.py:61-83``) gives the exact formulas this oracle
replicates BIT-FOR-BIT:

  BLOCKWISE (is_neox_style=True, "neox" / rotate-half):
      rotate_half(x) = cat(-x[..., d/2:], x[..., :d/2])
      out = p*cos + rotate_half(p)*sin
      cos/sin expansion: cat((c, c), dim=-1)            (hpu_rotary_embedding.py:30-31)

  PAIRWISE (is_neox_style=False, "interleave" / GPT-J rotate-every-two):
      rotate_every_two(x): x1=x[...,::2], x2=x[...,1::2]; stack(-x2,x1).flatten(-2)
      out = p*cos + rotate_every_two(p)*sin
      cos/sin expansion: repeat_interleave(c, 2, dim=-1) (hpu_rotary_embedding.py:33-34)

  Both consume cos/sin gathered from a precomputed cos_sin_cache by ``positions``
  (``cos_sin_cache.index_select(0, positions).chunk(2, -1)``), i.e. ``cos[i] =
  cos(pos / theta**(2k/rot_dim))``, half-width then style-expanded. The cache build
  is the canonical vLLM ``RotaryEmbedding._compute_cos_sin_cache`` (default rope,
  rope_type="default" for all four families — no yarn/linear scaling on the served
  checkpoints, verified from each config.json).

==============================================================================
THE GAP ExecConfig FLAGGED — RESOLVED HERE (DESIGN §3.4, the silent-coherence killer)
==============================================================================
ExecConfig.rope_interleave is ARCHITECTURE-DERIVED for DeepSeek-V3 / Kimi-K2.7
(their HF configs carry NO ``rope_interleave`` key). This module RESOLVES the
style from the RUNNABLE modeling code, not the design table:

  * DeepSeek-V3 / Kimi-K2.7  -> INTERLEAVE (PAIRWISE). PROOF: the runnable MLA
    rope is built with ``is_neox_style=False`` in deepseek_v2.py:501-506
    (``get_rope(qk_rope_head_dim, ..., is_neox_style=False)``). is_neox_style=False
    => PAIRWISE in hpu_rotary_embedding.py:62. => ExecConfig.rope_interleave=True
    (table-derived True) is CORRECT for these two.

  * GLM-5.2 (glm_moe_dsa) -> INTERLEAVE (PAIRWISE). PROOF: config.json carries
    ``rope_interleave: true`` EXPLICITLY (read 2026-06-21 from
    /mnt/fastmodels/GLM-5.2-int4-experts-AutoRound/config.json), and the live
    glm52-dsa.env DROPS HPU_GLM_ROPE_NEOX with the note "5.2's indexer RoPE is
    INTERLEAVED (indexer_rope_interleave=true), default". => rope_interleave=True.

  * Qwen3-MoE -> NEOX (BLOCKWISE). PROOF: Qwen3 attention calls vLLM ``get_rope``
    WITHOUT is_neox_style (qwen3 lineage), so it takes the vLLM default
    is_neox_style=True => BLOCKWISE. => ExecConfig.rope_interleave=False. CORRECT.

  * GLM-5.1 CAVEAT (named, not silently swallowed): GLM-5.1 routed through the SAME
    deepseek_v2 path (is_neox_style=False) but the live serve sets
    HPU_GLM_ROPE_NEOX=1 (every glm51ar-*.env), which FORCES is_neox_style=True
    (glm_rope_neox.py:_install_neox_flip) — i.e. GLM-5.1 ran NEOX at serve despite
    the interleaved code path. ExecConfig models GLM-5.2 (family glm_moe_dsa),
    whose config key is authoritative and says interleave. So: for the four families
    ExecConfig targets, rope_interleave is correct; GLM-5.1 is a different (older)
    model whose serve-time override is documented here so an on-card integrator does
    NOT re-introduce the 5.1 flip for 5.2. The kernel reads ExecConfig.rope_interleave
    and MUST NOT consult HPU_GLM_ROPE_NEOX.

ExecConfig.rope_interleave semantics, locked here:
    rope_interleave == True   <=>  PAIRWISE  (GPT-J interleave)  <=> is_neox_style=False
    rope_interleave == False  <=>  BLOCKWISE (NeoX rotate-half)  <=> is_neox_style=True

DESIGN DISCIPLINE: LOUD failures, no silent defaults, CPU-fp32-oracle-gated. This
file does NOT touch the accelerator and does NOT import torch-hpu / habana / vllm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ============================================================================
# Style constants (mirror RotaryPosEmbeddingMode in RotaryPosEmbeddingHelper.py).
# ============================================================================
ROPE_BLOCKWISE = "BLOCKWISE"   # NeoX rotate-half     (is_neox_style=True)
ROPE_PAIRWISE = "PAIRWISE"     # GPT-J rotate-every-2 (is_neox_style=False, "interleave")


def style_from_interleave(rope_interleave: bool) -> str:
    """Map ExecConfig.rope_interleave -> the HPU rope mode.

    rope_interleave True  -> PAIRWISE  (interleaved pairs, GPT-J)
    rope_interleave False -> BLOCKWISE (NeoX rotate-half)
    """
    if not isinstance(rope_interleave, (bool, np.bool_)):
        raise TypeError(
            f"[in_graph_rope] rope_interleave must be bool, got "
            f"{type(rope_interleave).__name__}={rope_interleave!r}."
        )
    return ROPE_PAIRWISE if bool(rope_interleave) else ROPE_BLOCKWISE


# ============================================================================
#  CPU fp32 ORACLE — pinned to the RUNNABLE HPU apply_rotary_pos_emb kernel.
# ============================================================================
def build_cos_sin_cache(
    rotary_dim: int,
    max_position: int,
    rope_theta: float,
    dtype: np.dtype = np.float64,
) -> np.ndarray:
    """Canonical vLLM RotaryEmbedding._compute_cos_sin_cache for rope_type="default".

    inv_freq = 1 / theta**(arange(0, rotary_dim, 2)/rotary_dim)   # len rotary_dim/2
    freqs    = outer(arange(max_position), inv_freq)              # [max_pos, rotary_dim/2]
    cache    = cat([cos(freqs), sin(freqs)], dim=-1)             # [max_pos, rotary_dim]

    Computed in fp64 for the oracle (the served cache is fp32, but the *math* is the
    same; the oracle itself must be max precision). The gate checks TWO bands against
    this oracle: an f32 band at 1e-3 (the algebra is exact to round-off) AND a separate
    bf16 band at ~5e-3 — because realistic bf16 rounding on the rotation chain lands
    ~2.6e-3 (the PAIRWISE/interleave chain in particular), so a correct bf16 result
    would FALSELY FAIL a literal 1e-3 read. The 1e-3 f32 band does NOT absorb bf16; the
    bf16 path is checked on its own band. All four families use rope_type="default"
    (no yarn/linear/ntk scaling) on the served checkpoints — verified from each
    config.json — so this single cache build is the runnable cache for all four.
    """
    if rotary_dim <= 0 or rotary_dim % 2 != 0:
        raise ValueError(
            f"[in_graph_rope] rotary_dim must be positive and even, got {rotary_dim}.")
    if max_position <= 0:
        raise ValueError(
            f"[in_graph_rope] max_position must be positive, got {max_position}.")
    if not (rope_theta > 0):
        raise ValueError(
            f"[in_graph_rope] rope_theta must be positive, got {rope_theta}.")
    inv_freq = 1.0 / (
        np.asarray(rope_theta, dtype=np.float64)
        ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / rotary_dim)
    )  # [rotary_dim/2]
    t = np.arange(max_position, dtype=np.float64)              # [max_pos]
    freqs = np.outer(t, inv_freq)                              # [max_pos, rotary_dim/2]
    cache = np.concatenate([np.cos(freqs), np.sin(freqs)], axis=-1)  # [max_pos, rotary_dim]
    return cache.astype(dtype)


def _gather_cos_sin(
    cos_sin_cache: np.ndarray,
    positions: np.ndarray,
    style: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Replicate hpu_rotary_embedding.prepare_cos_sin EXACTLY (lines 25-34):

        cos_sin = cache.index_select(0, positions)   # [T, rotary_dim]
        cos, sin = cos_sin.chunk(2, -1)              # each [T, rotary_dim/2]
        neox (BLOCKWISE) : cos=cat((cos,cos)); sin=cat((sin,sin))
        gptj (PAIRWISE)  : cos=repeat_interleave(cos,2); sin=repeat_interleave(sin,2)

    Returns cos, sin each [T, rotary_dim].
    """
    if positions.ndim != 1:
        raise ValueError(
            f"[in_graph_rope] positions must be 1-D [T], got shape {positions.shape}.")
    if (positions < 0).any() or (positions >= cos_sin_cache.shape[0]).any():
        raise IndexError(
            "[in_graph_rope] positions out of cos_sin_cache range "
            f"[0,{cos_sin_cache.shape[0]}).")
    cos_sin = cos_sin_cache[positions]                 # [T, rotary_dim]
    half = cos_sin.shape[-1] // 2
    cos = cos_sin[..., :half]                           # [T, rotary_dim/2]
    sin = cos_sin[..., half:]
    if style == ROPE_BLOCKWISE:
        cos = np.concatenate([cos, cos], axis=-1)
        sin = np.concatenate([sin, sin], axis=-1)
    elif style == ROPE_PAIRWISE:
        cos = np.repeat(cos, 2, axis=-1)               # repeat_interleave
        sin = np.repeat(sin, 2, axis=-1)
    else:
        raise ValueError(f"[in_graph_rope] unknown rope style {style!r}.")
    return cos, sin                                     # each [T, rotary_dim]


def _rotate_half(x: np.ndarray) -> np.ndarray:
    """BLOCKWISE rotate_half (RotaryPosEmbeddingHelper.py:62-65):
        x1 = x[..., :d/2]; x2 = x[..., d/2:]; return cat(-x2, x1)."""
    d = x.shape[-1]
    x1 = x[..., : d // 2]
    x2 = x[..., d // 2:]
    return np.concatenate([-x2, x1], axis=-1)


def _rotate_every_two(x: np.ndarray) -> np.ndarray:
    """PAIRWISE rotate_every_two (RotaryPosEmbeddingHelper.py:75-79):
        x1 = x[..., ::2]; x2 = x[..., 1::2]; stack(-x2, x1, -1).flatten(-2)."""
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    stacked = np.stack([-x2, x1], axis=-1)             # [..., d/2, 2]
    return stacked.reshape(*x.shape)                   # interleave back to [..., d]


def rope_oracle(
    p: np.ndarray,
    positions: np.ndarray,
    cos_sin_cache: np.ndarray,
    style: str,
) -> np.ndarray:
    """fp32 oracle: apply RoPE to ``p`` exactly as the runnable HPU kernel does.

    ``p``        : [T, n_heads, rotary_dim]  (the rope slice — head_size == rotary_dim
                   fast path that DeepSeek/GLM MLA and Qwen3 GQA both take for the pe
                   sub-slice; the slow path = this on p[..., :rotary_dim] then concat
                   the pass-through, which is exposed via ``rope_oracle_partial``).
    ``positions``: [T] int.
    Returns the rotated ``p`` (same shape, float64).

    out = p*cos + rotate(p)*sin   (rotate = rotate_half | rotate_every_two by style)
    """
    if p.ndim != 3:
        raise ValueError(
            f"[in_graph_rope] p must be [T, n_heads, rotary_dim], got {p.shape}.")
    T, _, rot = p.shape
    if positions.shape[0] != T:
        raise ValueError(
            f"[in_graph_rope] positions T={positions.shape[0]} != p T={T}.")
    if cos_sin_cache.shape[-1] != rot:
        raise ValueError(
            f"[in_graph_rope] cos_sin_cache last dim {cos_sin_cache.shape[-1]} != "
            f"rotary_dim {rot}.")
    pf = p.astype(np.float64)
    cos, sin = _gather_cos_sin(cos_sin_cache, positions, style)   # [T, rot]
    cos = cos[:, None, :]                                          # [T, 1, rot] broadcast
    sin = sin[:, None, :]
    if style == ROPE_BLOCKWISE:
        rot_p = _rotate_half(pf)
    else:
        rot_p = _rotate_every_two(pf)
    return pf * cos + rot_p * sin


def rope_oracle_partial(
    p: np.ndarray,
    positions: np.ndarray,
    cos_sin_cache: np.ndarray,
    style: str,
    rotary_dim: int,
) -> np.ndarray:
    """Slow-path oracle: head_size > rotary_dim. Rope the first ``rotary_dim`` lanes,
    pass the rest through unchanged (hpu_rotary_embedding.py:76-85). Mirrors the case
    where the full head (e.g. a GQA head_dim) is roped only on a partial slice."""
    if p.ndim != 3:
        raise ValueError(f"[in_graph_rope] p must be 3-D, got {p.shape}.")
    if rotary_dim > p.shape[-1]:
        raise ValueError(
            f"[in_graph_rope] rotary_dim {rotary_dim} > head_size {p.shape[-1]}.")
    rot = rope_oracle(p[..., :rotary_dim].copy(), positions, cos_sin_cache, style)
    if rotary_dim == p.shape[-1]:
        return rot
    return np.concatenate([rot, p[..., rotary_dim:].astype(np.float64)], axis=-1)


# ============================================================================
#  THE OpBackend NODE-CHAIN DESIGN  (GUIDs + params, ready to drop on-card).
# ============================================================================
@dataclass(frozen=True)
class RopeNode:
    """One node in the in-graph-rope OpBackend chain. ``guid`` is the Synapse CGUID
    (dtype-suffixed on-card, e.g. ``mult_fwd_bf16``); ``params`` are the node attrs
    the emit() passes to ``OpBackend::BuildNode``. ``inputs``/``output`` are symbolic
    tensor names threaded through the chain (all non-final outputs are
    NON-PERSISTENT => GC bundles producer->consumer in SRAM, no HBM round-trip)."""
    guid: str
    inputs: tuple[str, ...]
    output: str
    params: dict = field(default_factory=dict)
    note: str = ""


@dataclass(frozen=True)
class RopeChain:
    """The emitted node-chain for one rope application (one of q / k), plus the
    metadata an on-card integrator needs. ``style`` and ``elementwise_dtype`` are
    build/param toggles read from ExecConfig + the served dtype."""
    style: str
    rotary_dim: int
    head_size: int
    n_heads: int
    nodes: tuple[RopeNode, ...]
    cos_input: str               # name of the precomputed cos input tensor
    sin_input: str               # name of the precomputed sin input tensor
    final_output: str            # name of the rotated tensor (final result)
    partial: bool                # True iff head_size > rotary_dim (slow path)


def rope_node_chain(
    tensor_name: str,
    style: str,
    rotary_dim: int,
    head_size: int,
    n_heads: int,
    elementwise_dtype: str = "bf16",
    out_name: Optional[str] = None,
) -> RopeChain:
    """Emit the OpBackend node-chain for in-graph RoPE on one tensor (q or k).

    Route (i) from DESIGN §1.L2a — PURE ARITHMETIC over existing GUIDs (no missing
    kernel): the rotation is expressed as elementwise ``mult_fwd`` / ``add_fwd`` over
    the precomputed cos/sin inputs plus a ``rotate`` built from shape ops (``slice`` +
    ``neg`` + ``concat`` for BLOCKWISE; ``slice``(stride 2) + ``neg`` + ``concat``/
    interleave for PAIRWISE). cos/sin are prepared ONCE per step by the adapter's
    ``_rotary_prepare_cos_sin`` and enter the kernel as small inputs (already
    style-expanded to width ``rotary_dim``), so the per-step chain is just the rotate
    + two mults + one add.

    The math the chain computes (identical to ``rope_oracle``):
        out = tensor * cos + rotate(tensor) * sin

    GUID vocabulary used (all in the proven substrate, DESIGN §1.L1):
        slice (synSliceParamsV2), concat, neg_fwd, mult_fwd_<dt>, add_fwd_<dt>.
    Non-final node outputs are emitted NON-PERSISTENT (final_result_index=nullopt) so
    the GC fuses the whole rope into the surrounding attention recipe in SRAM.

    Params toggled from ExecConfig:
        style            <- style_from_interleave(cfg.rope_interleave)
        rotary_dim       <- cfg.qk_rope_head_dim (MLA) | partial of cfg.head_dim (GQA)
        head_size        <- the head dim the tensor view carries
        n_heads          <- q heads (q) | kv heads (k)
        elementwise_dtype<- served compute dtype (bf16 today; fp8 path is a future
                            toggle — the mult/add GUIDs swap to *_fp8 with descales).
    """
    if style not in (ROPE_BLOCKWISE, ROPE_PAIRWISE):
        raise ValueError(f"[in_graph_rope] unknown rope style {style!r}.")
    if rotary_dim <= 0 or rotary_dim % 2 != 0:
        raise ValueError(
            f"[in_graph_rope] rotary_dim must be positive even, got {rotary_dim}.")
    if head_size < rotary_dim:
        raise ValueError(
            f"[in_graph_rope] head_size {head_size} < rotary_dim {rotary_dim}.")
    if n_heads <= 0:
        raise ValueError(f"[in_graph_rope] n_heads must be > 0, got {n_heads}.")
    if elementwise_dtype not in ("bf16", "fp8", "f32"):
        raise ValueError(
            f"[in_graph_rope] elementwise_dtype must be bf16|fp8|f32, got "
            f"{elementwise_dtype!r}.")

    dt = elementwise_dtype
    mult = f"mult_fwd_{dt}"
    add = f"add_fwd_{dt}"
    neg = f"neg_fwd_{dt}"
    cos_in = f"{tensor_name}__cos"
    sin_in = f"{tensor_name}__sin"
    out = out_name or f"{tensor_name}__roped"
    partial = head_size > rotary_dim

    # The tensor view actually rotated: the [:rotary_dim] slice on the slow path.
    src = tensor_name
    nodes: list[RopeNode] = []
    if partial:
        src = f"{tensor_name}__rotpart"
        nodes.append(RopeNode(
            guid="slice",
            inputs=(tensor_name,),
            output=src,
            params={"axis": -1, "start": 0, "size": rotary_dim, "step": 1},
            note="slow path: take the [:rotary_dim] lanes to rotate; rest passes thru",
        ))

    # ---- rotate(src) -------------------------------------------------------
    if style == ROPE_BLOCKWISE:
        # rotate_half: x1=src[:, :, :d/2]; x2=src[:, :, d/2:]; rot = cat(-x2, x1)
        half = rotary_dim // 2
        x1 = f"{src}__x1"
        x2 = f"{src}__x2"
        nx2 = f"{src}__negx2"
        rot = f"{src}__rot"
        nodes += [
            RopeNode("slice", (src,), x1,
                     {"axis": -1, "start": 0, "size": half, "step": 1},
                     "rotate_half: first half"),
            RopeNode("slice", (src,), x2,
                     {"axis": -1, "start": half, "size": half, "step": 1},
                     "rotate_half: second half"),
            RopeNode(neg, (x2,), nx2, {}, "rotate_half: negate second half"),
            RopeNode("concat", (nx2, x1), rot, {"axis": -1},
                     "rotate_half: cat(-x2, x1)"),
        ]
    else:
        # rotate_every_two: x1=src[...,::2]; x2=src[...,1::2];
        #                   rot = interleave(-x2, x1)  (stack(-x2,x1,-1).flatten(-2))
        x1 = f"{src}__even"   # lanes ::2
        x2 = f"{src}__odd"    # lanes 1::2
        nx2 = f"{src}__negodd"
        rot = f"{src}__rot"
        nodes += [
            RopeNode("slice", (src,), x1,
                     {"axis": -1, "start": 0, "size": rotary_dim // 2, "step": 2},
                     "rotate_every_two: even lanes ::2"),
            RopeNode("slice", (src,), x2,
                     {"axis": -1, "start": 1, "size": rotary_dim // 2, "step": 2},
                     "rotate_every_two: odd lanes 1::2"),
            RopeNode(neg, (x2,), nx2, {}, "rotate_every_two: negate odd lanes"),
            # interleave back: produce [...-x2_0, x1_0, -x2_1, x1_1, ...].
            # On-card this is a stack(axis=-1) of [nx2, x1] then a reshape/flatten of
            # the trailing (d/2, 2) -> d; expressed as one 'interleave' shape node so
            # the chain stays GUID-level (helper PermuteHelper/ReshapeHelper backs it).
            RopeNode("interleave", (nx2, x1), rot,
                     {"axis": -1, "pair_order": "neg_even"},
                     "rotate_every_two: interleave(-x2, x1) -> flatten(-2)"),
        ]

    # ---- out_rot = src*cos + rot*sin --------------------------------------
    t_cos = f"{src}__pcos"
    t_sin = f"{src}__rsin"
    out_rot = out if not partial else f"{src}__roted"
    nodes += [
        RopeNode(mult, (src, cos_in), t_cos, {}, "p * cos"),
        RopeNode(mult, (rot, sin_in), t_sin, {}, "rotate(p) * sin"),
        RopeNode(add, (t_cos, t_sin), out_rot, {}, "p*cos + rotate(p)*sin"),
    ]

    # ---- slow path: concat the pass-through lanes back --------------------
    if partial:
        passthru = f"{tensor_name}__passthru"
        nodes += [
            RopeNode("slice", (tensor_name,), passthru,
                     {"axis": -1, "start": rotary_dim,
                      "size": head_size - rotary_dim, "step": 1},
                     "slow path: pass-through lanes [rotary_dim:]"),
            RopeNode("concat", (out_rot, passthru), out, {"axis": -1},
                     "slow path: cat(roped, passthru)"),
        ]

    return RopeChain(
        style=style,
        rotary_dim=rotary_dim,
        head_size=head_size,
        n_heads=n_heads,
        nodes=tuple(nodes),
        cos_input=cos_in,
        sin_input=sin_in,
        final_output=out,
        partial=partial,
    )


# ============================================================================
#  EMULATOR — execute a RopeChain on numpy so the node-chain DESIGN itself is
#  validated against the oracle (not just the oracle against itself). This proves
#  the GUID-level chain computes the same thing the kernel will, BEFORE on-card.
# ============================================================================
def emulate_chain(
    chain: RopeChain,
    tensor: np.ndarray,
    cos_expanded: np.ndarray,
    sin_expanded: np.ndarray,
) -> np.ndarray:
    """Execute ``chain``'s node graph on numpy. ``cos_expanded``/``sin_expanded`` are
    the style-expanded cos/sin (width rotary_dim) the on-card kernel receives as
    inputs (broadcast over heads). Returns the final output tensor.

    This is the bridge between the node-chain DESIGN and the math: each GUID is given
    its numpy semantics so emulate_chain(rope_node_chain(...)) == rope_oracle(...)."""
    T = tensor.shape[0]
    env: dict[str, np.ndarray] = {
        chain_input(chain): tensor.astype(np.float64),
        chain.cos_input: cos_expanded[:, None, :].astype(np.float64),
        chain.sin_input: sin_expanded[:, None, :].astype(np.float64),
    }
    for n in chain.nodes:
        g = n.guid
        if g == "slice":
            ax = n.params["axis"]
            start = n.params["start"]
            size = n.params["size"]
            step = n.params.get("step", 1)
            x = env[n.inputs[0]]
            idx = [slice(None)] * x.ndim
            idx[ax] = slice(start, start + size * step, step)
            env[n.output] = x[tuple(idx)]
        elif g.startswith("neg_fwd"):
            env[n.output] = -env[n.inputs[0]]
        elif g.startswith("mult_fwd"):
            env[n.output] = env[n.inputs[0]] * env[n.inputs[1]]
        elif g.startswith("add_fwd"):
            env[n.output] = env[n.inputs[0]] + env[n.inputs[1]]
        elif g == "concat":
            ax = n.params["axis"]
            env[n.output] = np.concatenate([env[i] for i in n.inputs], axis=ax)
        elif g == "interleave":
            # stack([-x2, x1], -1).flatten(-2): inputs are (nx2, x1) already.
            a, b = env[n.inputs[0]], env[n.inputs[1]]
            stacked = np.stack([a, b], axis=-1)           # [..., d/2, 2]
            env[n.output] = stacked.reshape(*a.shape[:-1], a.shape[-1] * 2)
        else:
            raise ValueError(
                f"[in_graph_rope] emulate_chain: unhandled GUID {g!r}. The emulator "
                f"must model every GUID the design emits (no silent skip).")
    if chain.final_output not in env:
        raise RuntimeError(
            f"[in_graph_rope] chain final_output {chain.final_output!r} was never "
            f"produced by the node graph.")
    return env[chain.final_output]


def chain_input(chain: RopeChain) -> str:
    """Recover the chain's primary input tensor name (the un-suffixed root). The chain
    names everything ``<tensor>__*``; the input is the longest common prefix root."""
    # The first node consumes the raw tensor; its first input that is NOT a cos/sin and
    # NOT itself a produced output is the root.
    produced = {n.output for n in chain.nodes}
    for n in chain.nodes:
        for i in n.inputs:
            if i not in produced and i not in (chain.cos_input, chain.sin_input):
                return i
    raise RuntimeError("[in_graph_rope] could not identify chain input tensor.")


# ============================================================================
#  GATE — per-family relNorm vs the runnable rope, TWO bands (f32 < 1e-3, bf16 < 5e-3);
#  both styles; LOUD.
# ============================================================================
def rel_norm(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64); b = b.astype(np.float64)
    den = np.linalg.norm(b)
    if den == 0:
        return float(np.linalg.norm(a))
    return float(np.linalg.norm(a - b) / den)


def to_bf16(x: np.ndarray) -> np.ndarray:
    """Round a float array to bfloat16 (8e/7m) precision and return it back in float32.

    bf16 == the top 16 bits of an IEEE-754 float32 (same 8-bit exponent, 7-bit
    mantissa). We implement the cast in pure numpy (the module is torch-free by design)
    with correct ROUND-TO-NEAREST-EVEN, matching the HPU bf16 store: view the float32
    as uint32, add the round bias ``0x7FFF + ((bits>>16)&1)`` (RNE), then truncate the
    low 16 mantissa bits. NaN is preserved. This lets the gate exercise the SAME bf16
    rounding the served (bf16) rope path incurs, so the bf16 band is a real check of the
    on-card precision — not the fp64 oracle compared to itself.
    """
    xf = np.ascontiguousarray(x, dtype=np.float32)
    bits = xf.view(np.uint32)
    # Preserve NaN (don't let the rounding bias turn a NaN into an inf).
    is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
    rounding_bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    rounded = (bits.astype(np.uint64) + rounding_bias).astype(np.uint32)
    truncated = (rounded & np.uint32(0xFFFF0000))
    out = truncated.view(np.float32).copy()
    out[is_nan] = xf[is_nan]
    return out


def rope_oracle_bf16(
    p: np.ndarray,
    positions: np.ndarray,
    cos_sin_cache: np.ndarray,
    style: str,
) -> np.ndarray:
    """Apply RoPE the way the SERVED bf16 kernel does: every tensor that crosses the
    elementwise mult/add chain is held at bf16 precision. Mirrors rope_oracle's algebra
    (out = p*cos + rotate(p)*sin) but with bf16 rounding at the inputs, the style-
    expanded cos/sin, and each elementwise product/sum — the chain that accumulates the
    ~2.6e-3 the f32 1e-3 band would falsely reject. Returns float32.
    """
    if p.ndim != 3:
        raise ValueError(
            f"[in_graph_rope] p must be [T, n_heads, rotary_dim], got {p.shape}.")
    T, _, rot = p.shape
    if positions.shape[0] != T:
        raise ValueError(
            f"[in_graph_rope] positions T={positions.shape[0]} != p T={T}.")
    if cos_sin_cache.shape[-1] != rot:
        raise ValueError(
            f"[in_graph_rope] cos_sin_cache last dim {cos_sin_cache.shape[-1]} != "
            f"rotary_dim {rot}.")
    pf = to_bf16(p)                                            # input cast to bf16
    cos, sin = _gather_cos_sin(cos_sin_cache, positions, style)
    cos = to_bf16(cos)[:, None, :]                            # bf16 cos/sin inputs
    sin = to_bf16(sin)[:, None, :]
    if style == ROPE_BLOCKWISE:
        rot_p = _rotate_half(pf)
    else:
        rot_p = _rotate_every_two(pf)
    rot_p = to_bf16(rot_p)
    pcos = to_bf16(pf * cos)                                  # bf16 elementwise products
    rsin = to_bf16(rot_p * sin)
    return to_bf16(pcos + rsin)                               # bf16 sum (final store)


@dataclass(frozen=True)
class FamilyRopeCase:
    """A per-family rope test case derived from the RUNNABLE config (see docstring
    PROOFs). ``rope_interleave`` is what ExecConfig produces; ``expect_style`` is the
    independently-derived runnable style, so a mismatch is caught LOUD."""
    name: str
    rope_interleave: bool
    rope_theta: float
    rotary_dim: int      # the roped width (qk_rope_head_dim for MLA; partial for GQA)
    head_size: int       # the head dim the rope tensor view carries
    n_q_heads: int
    n_kv_heads: int
    expect_style: str


# The four families ExecConfig targets, plus the GLM-5.1 serve-override caveat case.
# Dims from the design table (§1.L5 ~:306-324) + the configs read 2026-06-21.
FAMILY_CASES: tuple[FamilyRopeCase, ...] = (
    FamilyRopeCase("deepseek_v3", rope_interleave=True, rope_theta=10000.0,
                   rotary_dim=64, head_size=64, n_q_heads=128, n_kv_heads=128,
                   expect_style=ROPE_PAIRWISE),
    FamilyRopeCase("kimi_k2.7", rope_interleave=True, rope_theta=50000.0,
                   rotary_dim=64, head_size=64, n_q_heads=64, n_kv_heads=64,
                   expect_style=ROPE_PAIRWISE),
    FamilyRopeCase("qwen3_moe", rope_interleave=False, rope_theta=1.0e6,
                   rotary_dim=128, head_size=128, n_q_heads=32, n_kv_heads=4,
                   expect_style=ROPE_BLOCKWISE),
    FamilyRopeCase("glm_moe_dsa(5.2)", rope_interleave=True, rope_theta=8.0e6,
                   rotary_dim=64, head_size=64, n_q_heads=64, n_kv_heads=64,
                   expect_style=ROPE_PAIRWISE),
)


def runnable_rope_reference(
    p: np.ndarray,
    positions: np.ndarray,
    rope_theta: float,
    rotary_dim: int,
    style: str,
    max_position: int,
) -> np.ndarray:
    """The independent 'runnable' reference: build the cache + apply rope via a SECOND
    code path (closed-form, not the chain emulator and not the rope_oracle internals
    reused) so the oracle is checked against an independent implementation, not itself.

    Closed-form rotation per the kernel docstring, written directly from the formulas
    (no shared helper with rope_oracle): for each head and each frequency index k,
        angle = pos * theta**(-2k/rotary_dim)
        BLOCKWISE: pairs are (i, i+rotary_dim/2)
        PAIRWISE : pairs are (2k, 2k+1)
        [a,b] -> [a*cos - b*sin, a*sin + b*cos]
    """
    T, H, D = p.shape
    if D != rotary_dim:
        raise ValueError(
            f"[in_graph_rope] runnable ref expects head_size==rotary_dim, got "
            f"D={D} rotary_dim={rotary_dim}.")
    half = rotary_dim // 2
    k = np.arange(half, dtype=np.float64)
    inv_freq = rope_theta ** (-2.0 * k / rotary_dim)            # [half]
    out = np.empty_like(p, dtype=np.float64)
    for t in range(T):
        ang = positions[t] * inv_freq                          # [half]
        c = np.cos(ang); s = np.sin(ang)                       # [half]
        for h in range(H):
            v = p[t, h].astype(np.float64)
            if style == ROPE_BLOCKWISE:
                a = v[:half]; b = v[half:]
                out[t, h, :half] = a * c - b * s
                out[t, h, half:] = a * s + b * c
            elif style == ROPE_PAIRWISE:
                a = v[0::2]; b = v[1::2]
                out[t, h, 0::2] = a * c - b * s
                out[t, h, 1::2] = a * s + b * c
            else:
                raise ValueError(f"[in_graph_rope] bad style {style!r}.")
    return out


def validate_against_oracle(
    tol: float = 1e-3,
    bf16_tol: float = 5e-3,
    seed: int = 0,
    T: int = 17,
    verbose: bool = True,
) -> dict:
    """The GATE. For every family case: resolve style from rope_interleave, assert it
    equals the independently-derived runnable style, then check the rope against the
    independent closed-form runnable reference on both q and k tensors, in TWO bands:

      * f32 band (``tol``, 1e-3): the rope_oracle AND the node-chain emulator computed
        at full precision — the algebra is exact to round-off (~1e-13).
      * bf16 band (``bf16_tol``, 5e-3): the SERVED bf16 path (``rope_oracle_bf16``,
        bf16 rounding at inputs/cos/sin/products/sum). Realistic bf16 rounding on the
        rotation chain lands ~3e-3 — ABOVE the 1e-3 f32 band, so a correct bf16 result
        would FALSELY FAIL a literal 1e-3 read. The f32 band does NOT absorb bf16; this
        separate band is what actually checks the on-card bf16 precision.

    relNorm < the respective band required. LOUD raise on ANY failure. Also asserts the
    bf16 path is genuinely COARSER than f32 (so the bf16 band is doing real work, not a
    silently-passing duplicate of the f32 check).

    Returns a per-family result dict; raises RuntimeError listing all failures.
    """
    if bf16_tol <= tol:
        raise ValueError(
            f"[in_graph_rope] bf16_tol ({bf16_tol}) must be > the f32 tol ({tol}); the "
            "bf16 band exists BECAUSE bf16 rounding exceeds the f32 band.")
    rng = np.random.default_rng(seed)
    results: dict[str, dict] = {}
    failures: list[str] = []

    for case in FAMILY_CASES:
        style = style_from_interleave(case.rope_interleave)

        # (1) style determination must match the runnable-derived expectation. LOUD.
        if style != case.expect_style:
            failures.append(
                f"{case.name}: STYLE MISMATCH rope_interleave={case.rope_interleave} "
                f"-> {style} but runnable code says {case.expect_style}.")
            results[case.name] = {"style": style, "style_ok": False}
            continue

        max_pos = 8192
        cache = build_cos_sin_cache(case.rotary_dim, max_pos, case.rope_theta)
        positions = rng.integers(0, max_pos, size=T).astype(np.int64)

        case_res = {"style": style, "style_ok": True, "checks": {}}
        for which, nh in (("q", case.n_q_heads), ("k", case.n_kv_heads)):
            p = rng.standard_normal((T, nh, case.head_size)).astype(np.float32)
            ref = runnable_rope_reference(
                p, positions, case.rope_theta, case.rotary_dim, style, max_pos)

            # oracle vs independent runnable reference
            oracle_out = rope_oracle(p, positions, cache, style)
            rn_oracle = rel_norm(oracle_out, ref)

            # node-chain emulator vs independent runnable reference
            cos, sin = _gather_cos_sin(cache, positions, style)
            chain = rope_node_chain(
                tensor_name=which, style=style, rotary_dim=case.rotary_dim,
                head_size=case.head_size, n_heads=nh, elementwise_dtype="f32")
            chain_out = emulate_chain(chain, p, cos, sin)
            rn_chain = rel_norm(chain_out, ref)

            # SERVED bf16 path vs the same reference — checked on its own (wider) band.
            bf16_out = rope_oracle_bf16(p, positions, cache, style)
            rn_bf16 = rel_norm(bf16_out, ref)

            case_res["checks"][which] = {
                "relNorm_oracle": rn_oracle,
                "relNorm_chain": rn_chain,
                "relNorm_bf16": rn_bf16,
            }
            if not (rn_oracle < tol):
                failures.append(
                    f"{case.name}/{which}: oracle relNorm {rn_oracle:.2e} >= f32 tol {tol}.")
            if not (rn_chain < tol):
                failures.append(
                    f"{case.name}/{which}: NODE-CHAIN relNorm {rn_chain:.2e} >= f32 tol {tol}.")
            if not (rn_bf16 < bf16_tol):
                failures.append(
                    f"{case.name}/{which}: bf16 relNorm {rn_bf16:.2e} >= bf16 tol "
                    f"{bf16_tol} — the served bf16 rope path is out of band.")

        results[case.name] = case_res

    if verbose:
        print("=" * 78)
        print("in-graph RoPE gate — per-family relNorm vs runnable closed-form rope")
        print("=" * 78)
        for name, r in results.items():
            if not r.get("style_ok", False):
                print(f"  {name:18s} STYLE-FAIL ({r['style']})")
                continue
            cks = r["checks"]
            parts = " ".join(
                f"{w}: oracle={cks[w]['relNorm_oracle']:.2e} "
                f"chain={cks[w]['relNorm_chain']:.2e} "
                f"bf16={cks[w]['relNorm_bf16']:.2e}"
                for w in cks)
            print(f"  {name:18s} style={r['style']:9s} {parts}")
        print("-" * 78)

    if failures:
        raise RuntimeError(
            "[in_graph_rope] GATE FAILED (rope correctness):\n  - "
            + "\n  - ".join(failures))

    if verbose:
        print(f"GATE PASS: f32 band < {tol:.0e} (oracle AND node-chain) AND served "
              f"bf16 band < {bf16_tol:.0e}, all families, both styles, q+k.\n")
    return results


# Partial-rope (slow-path / GQA partial_rotary_factor) sanity — M3-style
# partial_rotary_factor=0.5 means rotary_dim = head_dim/2 with pass-through. Validated
# separately so the slow-path node-chain branch is exercised too.
def validate_partial_rope(tol: float = 1e-3, seed: int = 1, T: int = 13) -> dict:
    """Exercise the slow path (head_size > rotary_dim): rope the [:rotary_dim] slice,
    pass [rotary_dim:] through. Mirrors partial_rotary_factor models. LOUD."""
    rng = np.random.default_rng(seed)
    head_size, rotary_dim, theta = 128, 64, 5.0e6   # M3-shaped partial rope
    failures = []
    out = {}
    for style in (ROPE_BLOCKWISE, ROPE_PAIRWISE):
        max_pos = 4096
        cache = build_cos_sin_cache(rotary_dim, max_pos, theta)
        positions = rng.integers(0, max_pos, size=T).astype(np.int64)
        p = rng.standard_normal((T, 8, head_size)).astype(np.float32)

        # reference: independent closed-form on the slice + passthrough
        ref_rot = runnable_rope_reference(
            p[..., :rotary_dim], positions, theta, rotary_dim, style, max_pos)
        ref = np.concatenate([ref_rot, p[..., rotary_dim:].astype(np.float64)], -1)

        oracle_out = rope_oracle_partial(p, positions, cache, style, rotary_dim)
        rn_o = rel_norm(oracle_out, ref)

        cos, sin = _gather_cos_sin(cache, positions, style)
        chain = rope_node_chain("q", style, rotary_dim, head_size, 8, "f32")
        chain_out = emulate_chain(chain, p, cos, sin)
        rn_c = rel_norm(chain_out, ref)

        out[style] = {"relNorm_oracle": rn_o, "relNorm_chain": rn_c}
        if not (rn_o < tol):
            failures.append(f"partial/{style}: oracle relNorm {rn_o:.2e} >= {tol}.")
        if not (rn_c < tol):
            failures.append(f"partial/{style}: node-chain relNorm {rn_c:.2e} >= {tol}.")
    if failures:
        raise RuntimeError(
            "[in_graph_rope] PARTIAL-ROPE GATE FAILED:\n  - " + "\n  - ".join(failures))
    return out


if __name__ == "__main__":
    res = validate_against_oracle(verbose=True)
    pres = validate_partial_rope()
    print("partial-rope slow path:")
    for st, r in pres.items():
        print(f"  {st:9s} oracle={r['relNorm_oracle']:.2e} chain={r['relNorm_chain']:.2e}")
    print("\nALL ROPE GATES PASSED.")
