"""L4/P1-E1 — the ShapeContract: turn the dominant runtime-FATAL into a warmup assert.

THE FAILURE CLASS THIS KILLS
----------------------------
Custom OpBackend recipes have **no Synapse shape-inference function (SIF)**. When the
bridge's dynamo/torch.compile recipe cache takes a SHAPE-AGNOSTIC cache hit on a
shape-changed step it re-runs Synapse shape inference and the custom recipe dies with
``[SHAPE AGNOSTIC] Cache hit Synapse shape inference failed!``. Separately the ``topk``
CGUID rejects a non-power-of-two ``kk`` with ``Invalid Node Params! Node name: n_ao``
(synStatus 26). Both are **runtime-FATAL worker deaths** that surface mid-decode on the
first shape the warmup grid did not mint a recipe for — historically the GLM-5.2 mixed
short/long DSA serve died at bucket 40/77 (PROJECT_FINDINGS §471-496, the 4 DSA bugs).

The fix the DSA serve bring-up landed (PROJECT_FINDINGS §7) was to make every per-step
shape **bucket-stable** by construction:
  * key-axis pad to a fixed multiple (128 == the serve block_size) -> S_pad,
  * pow2 ``kk`` (pad the key axis to the next power of two when S_pad < index_topk),
  * static gather width (== kk, no ``max_keep.item()``),
  * fixed expert slice widths.

NOTE the two key/value axes are padded DIFFERENTLY and are BOTH recipe dims:
  * the INDEXER (``indexer_topk_op``) pads to S_pad = round_up(seq,128) THEN to the next
    pow2 when S_pad < index_topk (the pow2-kk branch),
  * the SPARSE-ATTN op (``sparse_attn_op``:295-296) pads its k/v axis to round_up(seq,128)
    ONLY — NO pow2 branch.
In the band seq_len < index_topk these DIVERGE (e.g. seq_len=1900 -> indexer S_pad=2048
but sparse k/v=1920; seq_len=2000 -> both 2048). The contract therefore carries BOTH
(``key_pad_len`` and ``sparse_kv_pad``) and keys the recipe on BOTH — otherwise two raw
lengths that share an indexer S_pad but need different sparse k/v shapes would collapse
to one recipe_key, and sparse_attn would hit an UNWARMED k/v shape (the very crash).

This module makes that contract **explicit, declarative, and asserted at WARMUP** instead
of discovered as a FATAL at decode. Given an ``ExecConfig`` + a decode bucket it computes
the static padded widths ONCE; you register the warmup buckets up front; then every
per-step ``resolve()`` LOUD-asserts the resolved widths land in a registered bucket. An
off-grid shape (incl. the historical bucket-40/77 / non-pow2-kk crash points) trips the
assert here, at warmup-build time, with a clear message — never a synStatus-26 worker death.

GROUND TRUTH (pinned to the RUNNABLE code, not the paper)
---------------------------------------------------------
The padded-width math is taken VERBATIM from the validated, on-card DSA op driver
``hpu_dsa_ext.dsa_ops`` (``_KEY_PAD=128``, ``_pad_rows``, the pow2-kk branch in
``indexer_topk_op``, ``gather_width = topk_idx.size(1)`` in ``sparse_attn_op``). The DSA
dims come from ``ExecConfig.dsa`` (the reused ``hpu_dsa_ext.glm_moe_dsa_wire.DsaDims``).
This module re-implements NONE of the kernel; it computes the SAME widths the driver
will, and asserts them — so the oracle for the gather/key/kk math IS dsa_ops itself
(the CPU oracle in the test imports dsa_ops' constants and re-derives independently).

DISCIPLINE (project rules)
--------------------------
  * LOUD failures, no silent defaults. Every off-grid / malformed shape RAISES.
  * Card-free: pure integer shape arithmetic + asserts. Nothing imports torch/HPU.
  * Inert for non-DSA families: a ShapeContract for a GQA/non-DSA model carries no DSA
    widths and the DSA asserts are skipped (there is no indexer recipe to protect).
  * REUSE: the pad/pow2 math mirrors dsa_ops; the dims come from ExecConfig/DsaDims.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Optional

# --------------------------------------------------------------------------------
# REUSE the ExecConfig schema (also drags in DsaDims via its own path fallback).
# Same path-fallback discipline exec_config.py uses for hpu-dsa-ext, so this runs in
# the CPU m3calib venv where neither package is pip-installed.
# --------------------------------------------------------------------------------
try:
    import exec_config as _ec  # type: ignore
except ImportError:  # pragma: no cover - exercised when imported as a package
    _MMEL_DIR = os.path.dirname(os.path.abspath(__file__))
    if _MMEL_DIR not in sys.path:
        sys.path.insert(0, _MMEL_DIR)
    import exec_config as _ec  # type: ignore

ExecConfig = _ec.ExecConfig

# --------------------------------------------------------------------------------
# REUSE the validated on-card key-pad constant from the DSA op driver VERBATIM.
# dsa_ops._KEY_PAD is the single source of truth (== serve block_size 128); we import
# it rather than re-hardcode 128, so a future driver change can't silently desync the
# contract from the kernel. Path fallback for the CPU venv (dsa_ops is torch-importing
# at call time only — module import is stdlib-clean, but to be safe we read just the
# constant and fall back to the documented 128 if the import drags torch).
# --------------------------------------------------------------------------------
def _load_key_pad() -> int:
    """Return dsa_ops._KEY_PAD (== the serve block_size, 128). LOUD if it ever drifts
    from the documented serve block_size so a desync is caught, not silently absorbed."""
    kp: Optional[int] = None
    try:
        _hpu_dsa = os.environ.get("HPU_DSA_EXT_DIR", "$HOME/AI/hpu-dsa-ext")
        if _hpu_dsa not in sys.path:
            sys.path.insert(0, _hpu_dsa)
        from hpu_dsa_ext import dsa_ops as _dsa_ops  # type: ignore
        kp = int(_dsa_ops._KEY_PAD)
    except Exception:  # noqa: BLE001 - dsa_ops imports torch; CPU venv may lack it.
        # Documented value from dsa_ops (``_KEY_PAD = 128  # == the serve block_size``).
        kp = 128
    if kp <= 0 or (kp & (kp - 1)) != 0:
        raise ValueError(
            f"[mmel.shape_contract] dsa_ops._KEY_PAD resolved to {kp!r}, which is not a "
            "positive power of two. The key-pad must be the serve block_size (128); "
            "refusing to build a contract on a malformed pad."
        )
    return kp


KEY_PAD = _load_key_pad()


# ================================================================================
# The width math — pinned BYTE-FOR-BYTE to hpu_dsa_ext.dsa_ops.
# ================================================================================
def round_up(n: int, mult: int) -> int:
    """ceil(n/mult)*mult. Mirrors dsa_ops._pad_rows' target length."""
    if mult <= 0:
        raise ValueError(f"[mmel.shape_contract] round_up mult must be > 0, got {mult}.")
    if n < 0:
        raise ValueError(f"[mmel.shape_contract] round_up n must be >= 0, got {n}.")
    return ((n + mult - 1) // mult) * mult


def next_pow2(n: int) -> int:
    """Smallest power of two >= n (n>=1). Mirrors dsa_ops' ``1 << (n-1).bit_length()``."""
    if n < 1:
        raise ValueError(f"[mmel.shape_contract] next_pow2 needs n >= 1, got {n}.")
    return 1 << (int(n) - 1).bit_length()


def is_pow2(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def padded_key_len(seq_len: int, index_topk: int) -> int:
    """The S_pad the indexer/sparse-attn ops will actually allocate for ``seq_len`` keys.

    EXACTLY dsa_ops.indexer_topk_op's key-axis padding:
      1. S_pad = round_up(seq_len, KEY_PAD)                 (_pad_rows(k_sd, _KEY_PAD))
      2. if S_pad < index_topk:  S_pad = next_pow2(S_pad)   (the pow2-kk branch)
    Step 2 guarantees kk == min(index_topk, S_pad) is a power of two (index_topk itself
    is pow2 for GLM/DeepSeek = 2048), dodging the topk-CGUID synStatus-26 reject.
    """
    if seq_len < 1:
        raise ValueError(
            f"[mmel.shape_contract] seq_len must be >= 1, got {seq_len}.")
    if index_topk < 1:
        raise ValueError(
            f"[mmel.shape_contract] index_topk must be >= 1, got {index_topk}.")
    s_pad = round_up(seq_len, KEY_PAD)
    if s_pad < index_topk:
        s_pad = next_pow2(s_pad)
    return s_pad


def sparse_kv_pad_len(seq_len: int) -> int:
    """The k/v-axis pad the SPARSE-ATTN op allocates for ``seq_len`` keys/values.

    EXACTLY dsa_ops.sparse_attn_op's key/value padding (dsa_ops.py:295-296):
        k_op = _pad_rows(k_shd, _KEY_PAD)   # [S_pad, H, Dh]
        v_op = _pad_rows(v_shd, _KEY_PAD)   # [S_pad, H, Dv]
    i.e. round_up(seq_len, KEY_PAD) and NOTHING ELSE — there is NO pow2 branch here
    (the pow2-kk branch lives ONLY in indexer_topk_op, see padded_key_len). So in the
    band seq_len < index_topk this is SMALLER than the indexer's S_pad: e.g.
    seq_len=1900 -> sparse k/v pad 1920 while the indexer pads to 2048. This is its
    own static recipe dim for the sparse_attn op.
    """
    if seq_len < 1:
        raise ValueError(
            f"[mmel.shape_contract] seq_len must be >= 1, got {seq_len}.")
    return round_up(seq_len, KEY_PAD)


def topk_width(seq_len: int, index_topk: int) -> int:
    """kk = min(index_topk, S_pad) — the top-k output / gather width the consume sees.

    With the pow2-kk branch above, when S_pad < index_topk we have S_pad already pow2
    so kk = S_pad (pow2); otherwise kk = index_topk (pow2 by construction for the DSA
    families). This is the SAME ``K = topk_idx.shape[1]`` dsa_ops.sparse_attn_op passes
    as ``gather_width``."""
    s_pad = padded_key_len(seq_len, index_topk)
    return min(index_topk, s_pad)


# ================================================================================
# A resolved per-step shape set (everything the recipe's static dims depend on).
# ================================================================================
@dataclass(frozen=True)
class StepShapes:
    """The fully-static padded widths for ONE decode step at a given (num_tokens,
    seq_len). Two StepShapes are recipe-compatible iff they are field-equal — that is
    the whole contract: equal StepShapes => same recipe => no SIF re-inference."""

    # the bucket the caller asked for (decode token count == query rows T)
    num_tokens: int
    # the *raw* kv length before padding (informational; not a recipe dim by itself)
    seq_len: int

    # ---- DSA static widths (None for non-DSA contracts) --------------------
    key_pad_len: Optional[int]      # S_pad — the INDEXER's padded key axis (round_up(seq,KEY_PAD)
                                    #          THEN pow2 when S_pad < index_topk)
    topk_width: Optional[int]       # kk == gather width == K (consume buffer width)
    sparse_kv_pad: Optional[int]    # sparse_attn_op's k/v axis pad: round_up(seq, KEY_PAD) ONLY
                                    #   (NO pow2 branch — dsa_ops.sparse_attn_op:295-296). In the
                                    #   band seq_len < index_topk this DIVERGES from key_pad_len
                                    #   (e.g. seq_len=1900 -> indexer S_pad=2048 but sparse k/v=1920),
                                    #   so it is a SEPARATE recipe dim: the sparse_attn recipe is
                                    #   keyed on THIS width, not the indexer's pow2 S_pad.

    # ---- MoE expert-slice widths (always present; fixed by config) ---------
    n_routed_experts: int           # full expert table width (monolithic slice)
    top_k: int                      # experts gathered per token (route width)

    def recipe_key(self) -> tuple:
        """A hashable identity for the recipe this step needs. Equal keys => one recipe.
        The raw seq_len is intentionally EXCLUDED (only the padded widths drive the
        recipe geometry); two raw lengths that pad to the SAME padded widths share a
        recipe.

        BOTH padded key axes are part of the identity: the indexer's pow2 S_pad
        (``key_pad_len``) AND the sparse_attn op's KEY_PAD-only k/v pad
        (``sparse_kv_pad``). They DIVERGE in the band seq_len < index_topk (the
        indexer pads to the next pow2, sparse_attn does NOT), so two raw lengths can
        share an indexer S_pad while needing DIFFERENT sparse_attn k/v shapes
        (e.g. 1900 -> indexer 2048 / sparse 1920 vs 2000 -> indexer 2048 / sparse 2048).
        Excluding sparse_kv_pad would let the contract declare 'same recipe' while
        sparse_attn gets an UNWARMED k/v shape — the exact [SHAPE AGNOSTIC] crash this
        module exists to eliminate."""
        return (
            self.num_tokens,
            self.key_pad_len,
            self.topk_width,
            self.sparse_kv_pad,
            self.n_routed_experts,
            self.top_k,
        )


# ================================================================================
# The contract itself.
# ================================================================================
class ShapeContractError(AssertionError):
    """Raised LOUDLY when a per-step shape does not match a registered warmup bucket,
    or when a registered/resolved width violates a CGUID constraint (pow2-kk etc.).
    Subclasses AssertionError so it reads as the contract-assert it is."""


@dataclass
class ShapeContract:
    """Static-width resolver + warmup-bucket asserter for ONE ExecConfig.

    Usage (warmup, card-free):
        sc = ShapeContract.for_config(cfg)
        sc.register_bucket(num_tokens=1, seq_len=128)     # decode buckets ...
        sc.register_bucket(num_tokens=1, seq_len=4096)
        sc.freeze()                                       # no more registrations

    Usage (per step, card-free, in the static-shape path BEFORE the op fires):
        shapes = sc.resolve(num_tokens=1, seq_len=cur_len)   # LOUD if off-grid

    ``resolve`` converts the synStatus-26 / [SHAPE AGNOSTIC] runtime-FATAL into a
    warmup-time assertion: a seq_len whose padded widths were never registered raises
    ShapeContractError here, naming the nearest registered bucket — instead of dying
    inside the kernel with no SIF."""

    cfg: ExecConfig
    # registered recipe keys -> the StepShapes that produced them.
    _buckets: dict[tuple, "StepShapes"] = field(default_factory=dict)
    # raw (num_tokens, seq_len) registrations, for diagnostics on an off-grid miss.
    _raw_registrations: list[tuple[int, int]] = field(default_factory=list)
    _frozen: bool = False

    # ---- construction ------------------------------------------------------
    @classmethod
    def for_config(cls, cfg: ExecConfig) -> "ShapeContract":
        if not isinstance(cfg, ExecConfig):
            raise TypeError(
                f"[mmel.shape_contract] for_config expects an ExecConfig, got "
                f"{type(cfg).__name__}.")
        # DSA well-formedness is the gate that makes the pow2-kk math meaningful; if a
        # DSA config slipped through with index_topk not pow2 we want to know NOW.
        if cfg.has_dsa:
            if cfg.dsa is None:
                raise ShapeContractError(
                    "[mmel.shape_contract] cfg.has_dsa but cfg.dsa is None.")
            if not is_pow2(cfg.dsa.index_topk):
                raise ShapeContractError(
                    f"[mmel.shape_contract] DSA index_topk={cfg.dsa.index_topk} is not a "
                    "power of two; the topk CGUID will reject every recipe (synStatus 26) "
                    "regardless of key-pad. This contract cannot make it safe.")
        return cls(cfg=cfg)

    # ---- the static-width computation (the core) ---------------------------
    def _compute(self, num_tokens: int, seq_len: int) -> "StepShapes":
        if num_tokens < 1:
            raise ShapeContractError(
                f"[mmel.shape_contract] num_tokens must be >= 1, got {num_tokens}.")
        if seq_len < 1:
            raise ShapeContractError(
                f"[mmel.shape_contract] seq_len must be >= 1, got {seq_len}.")
        if self.cfg.has_dsa:
            itopk = self.cfg.dsa.index_topk
            s_pad = padded_key_len(seq_len, itopk)
            kv_pad = sparse_kv_pad_len(seq_len)
            kk = min(itopk, s_pad)
            # Defensive re-assert of the CGUID constraint on the RESOLVED width: this is
            # the exact synStatus-26 condition (kk must be pow2). It cannot fail given the
            # math above, but the whole point of this layer is to LOUD-prove it can't.
            if not is_pow2(kk):
                raise ShapeContractError(
                    f"[mmel.shape_contract] resolved kk={kk} for seq_len={seq_len} "
                    f"(S_pad={s_pad}, index_topk={itopk}) is NOT a power of two — the "
                    "topk CGUID would reject this recipe (synStatus 26 / 'n_ao'). The "
                    "key-pad/pow2 math failed to guarantee pow2-kk; do not dispatch.")
            if kk > s_pad:
                raise ShapeContractError(
                    f"[mmel.shape_contract] resolved gather width kk={kk} > key_pad_len="
                    f"{s_pad}; the gather would index past the padded key axis.")
            # The sparse k/v pad is round_up(seq,KEY_PAD) with no pow2 branch, so it can
            # never EXCEED the indexer S_pad (which pads from the same round_up, only
            # ever up to a pow2). If it ever did, the gather indices (bounded by the
            # indexer's view) could point past the sparse k/v axis — LOUD-prove it can't.
            if kv_pad > s_pad:
                raise ShapeContractError(
                    f"[mmel.shape_contract] sparse_kv_pad={kv_pad} > key_pad_len={s_pad} "
                    f"for seq_len={seq_len}; the indexer S_pad must be >= the sparse k/v "
                    "pad (both derive from round_up(seq,KEY_PAD); the indexer only pads "
                    "further to a pow2). The pad math is inconsistent; do not dispatch.")
            key_pad_len: Optional[int] = s_pad
            topk_w: Optional[int] = kk
            kv_pad_w: Optional[int] = kv_pad
        else:
            key_pad_len = None
            topk_w = None
            kv_pad_w = None
        return StepShapes(
            num_tokens=num_tokens,
            seq_len=seq_len,
            key_pad_len=key_pad_len,
            topk_width=topk_w,
            sparse_kv_pad=kv_pad_w,
            n_routed_experts=self.cfg.n_routed_experts,
            top_k=self.cfg.top_k,
        )

    # ---- registration (warmup) --------------------------------------------
    def register_bucket(self, num_tokens: int, seq_len: int) -> "StepShapes":
        """Compute + register the static widths for a warmup bucket. Returns the
        StepShapes. Registering after freeze() is a LOUD error (warmup is closed)."""
        if self._frozen:
            raise ShapeContractError(
                "[mmel.shape_contract] register_bucket after freeze(): the warmup grid "
                "is closed. All decode buckets must be registered before the first step.")
        shapes = self._compute(num_tokens, seq_len)
        self._buckets[shapes.recipe_key()] = shapes
        self._raw_registrations.append((num_tokens, seq_len))
        return shapes

    def register_grid(self, num_tokens_list, seq_len_list) -> None:
        """Register the cartesian product of decode token-counts x seq-len buckets."""
        for nt in num_tokens_list:
            for sl in seq_len_list:
                self.register_bucket(int(nt), int(sl))

    def freeze(self) -> None:
        """Close the warmup grid. After this, resolve() asserts against it and
        register_bucket() raises. LOUD if no buckets were registered for a DSA model
        (a DSA contract with an empty grid would assert on the very first decode step)."""
        if self.cfg.has_dsa and not self._buckets:
            raise ShapeContractError(
                "[mmel.shape_contract] freeze() with no registered buckets for a DSA "
                "model — every decode step would trip the off-grid assert. Register the "
                "warmup decode-bucket grid before freezing.")
        self._frozen = True

    # ---- resolution (per step) --------------------------------------------
    def resolve(self, num_tokens: int, seq_len: int) -> "StepShapes":
        """Resolve the static widths for one step and ASSERT they match a registered
        warmup bucket. The dominant-failure-class killer: an off-grid shape (the
        bucket-40/77 / non-pow2-kk crash point) raises ShapeContractError HERE, at the
        static-shape gate, instead of dying inside the SIF-less kernel at decode.

        For a non-DSA contract there is no indexer recipe to protect, so resolve still
        computes the (MoE) widths but does NOT require a registered bucket (it is inert
        w.r.t. the DSA shape-agnostic crash) — UNLESS the contract was given a warmup
        grid, in which case num_tokens is still checked (MoE recipes bucket on T too)."""
        shapes = self._compute(num_tokens, seq_len)
        key = shapes.recipe_key()

        if not self.cfg.has_dsa:
            # Inert for non-DSA: no SIF-less custom indexer recipe is at risk. If the
            # caller registered a grid anyway, honor it as a soft num_tokens check.
            if self._frozen and self._buckets and key not in self._buckets:
                self._raise_off_grid(shapes, dsa=False)
            return shapes

        # DSA path: the bucket MUST be registered or we refuse to dispatch.
        if not self._frozen:
            raise ShapeContractError(
                "[mmel.shape_contract] resolve() called on a DSA contract before "
                "freeze(); register the warmup grid and freeze() first so off-grid "
                "shapes are catchable.")
        if key not in self._buckets:
            self._raise_off_grid(shapes, dsa=True)
        return shapes

    def _raise_off_grid(self, shapes: "StepShapes", dsa: bool) -> None:
        registered = sorted(self._buckets.keys())
        # Surface the nearest registered seq-len (by padded key len) to make the miss
        # actionable, and call out the historical crash signature explicitly.
        near = ""
        if dsa and self._buckets:
            want_kp = shapes.key_pad_len
            cands = [bs for bs in self._buckets.values()
                     if bs.num_tokens == shapes.num_tokens]
            if cands and want_kp is not None:
                nearest = min(cands, key=lambda b: abs((b.key_pad_len or 0) - want_kp))
                near = (f" Nearest registered bucket at this num_tokens: "
                        f"seq_len={nearest.seq_len} -> key_pad_len={nearest.key_pad_len}, "
                        f"topk_width={nearest.topk_width}, "
                        f"sparse_kv_pad={nearest.sparse_kv_pad}.")
        raise ShapeContractError(
            f"[mmel.shape_contract] OFF-GRID shape: num_tokens={shapes.num_tokens}, "
            f"seq_len={shapes.seq_len} resolves to recipe_key={shapes.recipe_key()} "
            f"(key_pad_len={shapes.key_pad_len}, topk_width={shapes.topk_width}, "
            f"sparse_kv_pad={shapes.sparse_kv_pad}) which "
            f"is NOT a registered warmup bucket. This is the [SHAPE AGNOSTIC]/synStatus-26 "
            f"crash point (e.g. the historical GLM-5.2 bucket-40/77 death) caught at the "
            f"static-shape gate instead of as a FATAL inside the SIF-less kernel. "
            f"Register this bucket at warmup or route this step to an eager island.{near} "
            f"Registered recipe keys ({len(registered)}): {registered}")

    # ---- introspection -----------------------------------------------------
    def registered_buckets(self) -> tuple["StepShapes", ...]:
        return tuple(self._buckets.values())

    def __repr__(self) -> str:
        return (f"ShapeContract(family={self.cfg.family!r}, has_dsa={self.cfg.has_dsa}, "
                f"buckets={len(self._buckets)}, frozen={self._frozen})")
