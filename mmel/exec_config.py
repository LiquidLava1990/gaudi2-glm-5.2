"""L5 — the MMEL Config Adapter: ONE schema, four modern-MoE families.

``ExecConfig.from_hf(hf_config)`` maps any modern-MoE HuggingFace config
(DeepSeek-V3 / Kimi-K2.7 / Qwen3-MoE / GLM-5.2) into a single, kernel-ready
schema so a SINGLE Gaudi-2 execution layer (the MMEL megakernels) serves all
four. This is the generality lynchpin of
``Gaudi2_Kernel/MODERN_MOE_EXECUTION_LAYER_DESIGN.md`` §1.L5 — the per-family
"knob table" there (~lines 306-324) is the spec and the test oracle.

DESIGN DISCIPLINE (project rule: no slop):
  * LOUD failures. Every field that the design table requires is resolved from
    the config or the adapter RAISES — there are NO silent defaults for a field
    a family genuinely carries. The only defaults are for fields a family
    *legitimately omits* (e.g. Qwen3 has no ``scoring_func`` because it is
    softmax by construction; Qwen3 has no ``num_nextn_predict_layers`` because
    it has no MTP) and those defaults are documented inline and are the HF /
    upstream-vLLM canonical default for that arch.
  * REUSE, don't duplicate. The DSA slice is delegated VERBATIM to
    ``hpu_dsa_ext.glm_moe_dsa_wire.DsaDims`` (same object the live DSA serve
    parses). The served-quant fields follow the int4 plugin's autodetect
    approach (``hpu_moe_ext.moe_wna16_hpu.HPUWNA16MoEConfig.from_hf`` /
    ``auto_round_hpu``): read ``quantization_config.quant_method`` + bits +
    group_size, normalising ``auto-round`` -> int4-gptq packing.

NORMALISATION (field-name drift the four families exhibit, all handled here):
  * experts:      ``n_routed_experts`` (MLA family) vs ``num_experts`` (Qwen3)
  * top_k:        ``num_experts_per_tok`` (all four)
  * shared:       ``n_shared_experts`` (count, MLA) vs
                  ``shared_expert_intermediate_size`` (Qwen3 has neither ->
                  n_shared=0) -- count is what the kernel needs.
  * expert dim:   ``moe_intermediate_size`` (all four)
  * rope_theta:   top-level ``rope_theta`` (DeepSeek/Kimi/Qwen3) vs nested
                  ``rope_parameters.rope_theta`` (GLM-5.2, transformers>=5)
  * routed scale: ``routed_scaling_factor`` (MLA) vs absent (Qwen3 -> 1.0)
  * nested LLM:   Kimi-K2.7 wraps the text model under ``text_config``; the
                  adapter unwraps it.

The adapter is the ONLY file that grows per new family.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Optional


# --------------------------------------------------------------------------------
# REUSE: import DsaDims from the live DSA wiring (hpu-dsa-ext). Neither ext package
# is necessarily pip-installed in every venv (e.g. the CPU m3calib venv), and
# glm_moe_dsa_wire is deliberately stdlib-only at module scope (its vllm imports
# are all inside functions), so a path-based fallback is safe and drags in nothing.
# --------------------------------------------------------------------------------
try:
    from hpu_dsa_ext.glm_moe_dsa_wire import (  # type: ignore
        DsaDims,
        config_is_sparse,
        read_dsa_dims,
    )
except ImportError:  # pragma: no cover - exercised in the CPU test venv
    _HPU_DSA_EXT = os.environ.get(
        "HPU_DSA_EXT_DIR", "$HOME/AI/hpu-dsa-ext"
    )
    if _HPU_DSA_EXT not in sys.path:
        sys.path.insert(0, _HPU_DSA_EXT)
    try:
        from hpu_dsa_ext.glm_moe_dsa_wire import (  # type: ignore
            DsaDims,
            config_is_sparse,
            read_dsa_dims,
        )
    except ImportError as _e:  # LOUD: the DSA slice is a hard dependency.
        raise ImportError(
            "[mmel.exec_config] cannot import DsaDims from "
            "hpu_dsa_ext.glm_moe_dsa_wire. Set HPU_DSA_EXT_DIR to the hpu-dsa-ext "
            f"checkout (tried {_HPU_DSA_EXT!r}). Original error: {_e}"
        ) from _e


# Attention modes the MMEL attention megakernel (L2a) discriminates on.
ATTN_MLA_LATENT = "MLA_LATENT"
ATTN_GQA = "GQA"

# Router scoring flavours the MoE megakernel (L2b) discriminates on.
SCORING_SIGMOID = "sigmoid"   # DeepSeek/Kimi/GLM (paired with topk_method=noaux_tc)
SCORING_SOFTMAX = "softmax"   # Qwen3-MoE

# Canonical family tags (L6 routes on these). Derived from architecture/model_type.
FAMILY_DEEPSEEK_V3 = "deepseek_v3"
FAMILY_KIMI = "kimi"
FAMILY_QWEN3_MOE = "qwen3_moe"
FAMILY_GLM_MOE_DSA = "glm_moe_dsa"
MODERN_MOE_FAMILIES = frozenset(
    {FAMILY_DEEPSEEK_V3, FAMILY_KIMI, FAMILY_QWEN3_MOE, FAMILY_GLM_MOE_DSA}
)


# --------------------------------------------------------------------------------
# small config-access helpers (work on a HF PretrainedConfig OR a plain dict)
# --------------------------------------------------------------------------------
def _has(cfg: Any, key: str) -> bool:
    if isinstance(cfg, dict):
        return key in cfg
    return hasattr(cfg, key)


def _get(cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _require(cfg: Any, key: str, what: str) -> Any:
    """Fetch a field that the design table says this family MUST carry; raise LOUD
    if it is missing rather than substituting a silent default."""
    if not _has(cfg, key):
        raise ValueError(
            f"[mmel.exec_config] required field {key!r} is missing from the "
            f"{what} config. Refusing to build an ExecConfig with an assumed value "
            f"(no-slop rule). Present keys: {sorted(_keys(cfg))[:40]}..."
        )
    val = _get(cfg, key)
    if val is None:
        raise ValueError(
            f"[mmel.exec_config] required field {key!r} is present-but-null in the "
            f"{what} config; refusing to assume a value."
        )
    return val


def _keys(cfg: Any):
    if isinstance(cfg, dict):
        return list(cfg.keys())
    return [k for k in vars(cfg)] if hasattr(cfg, "__dict__") else dir(cfg)


def _attr_view(cfg: Any) -> Any:
    """Return an attribute-accessible view of ``cfg``.

    The reused DSA helpers (``config_is_sparse`` / ``read_dsa_dims`` from
    ``glm_moe_dsa_wire``) use ``hasattr``/``getattr`` and were written for HF
    PretrainedConfig objects; a plain dict (e.g. a config.json loaded by a test or
    by an offline tool) has no attribute access. Wrap a dict in a SimpleNamespace so
    we delegate to the DSA slice VERBATIM rather than reimplementing its parsing.
    Objects pass through unchanged."""
    if isinstance(cfg, dict):
        return SimpleNamespace(**cfg)
    return cfg


def _as_dict(cfg: Any) -> dict:
    """Best-effort plain-dict view of a quantization_config that may be a HF
    QuantizationConfigMixin (has .to_dict()) or already a dict."""
    if cfg is None:
        return {}
    if isinstance(cfg, dict):
        return cfg
    if hasattr(cfg, "to_dict"):
        try:
            return cfg.to_dict()
        except Exception:  # noqa: BLE001
            pass
    return {k: getattr(cfg, k) for k in _keys(cfg) if not k.startswith("_")}


# --------------------------------------------------------------------------------
# served-quant slice (mirrors the int4 plugin autodetect: quant_method + bits + gs)
# --------------------------------------------------------------------------------
@dataclass(frozen=True)
class QuantInfo:
    """The served-quant fields the MoE megakernel (L2b) needs to pick its expert
    path (int4 WNA16 vs fp8 vs bf16). Derived the same way the int4 plugin does
    (``HPUWNA16MoEConfig.from_hf`` / ``auto_round_hpu``): read the checkpoint's
    ``quantization_config``; normalise auto-round -> int4-gptq packing."""

    # Normalised served-expert quant kind: "int4" | "fp8" | "bf16".
    expert_quant: str
    # Raw HF quant_method string ("auto-round","gptq","fp8","compressed-tensors",...)
    # or None when the checkpoint is unquantized.
    quant_method: Optional[str]
    weight_bits: Optional[int]      # 4 for int4; 8 for fp8/int8; None for bf16
    group_size: Optional[int]       # int4 group size (128 / 32 / -1); None otherwise

    @classmethod
    def from_hf(cls, qcfg: Any) -> "QuantInfo":
        d = _as_dict(qcfg)
        if not d:
            return cls(expert_quant="bf16", quant_method=None,
                       weight_bits=None, group_size=None)
        method = str(d.get("quant_method", "")).lower()
        bits = d.get("bits")
        gs = d.get("group_size")
        # compressed-tensors carries bits under config_groups[*].weights.num_bits.
        # Each nesting level may be a dict OR an HF object, so normalise via _as_dict.
        if bits is None and method == "compressed-tensors":
            groups = _as_dict(d.get("config_groups"))
            for g in groups.values():
                w = _as_dict(_as_dict(g).get("weights"))
                if "num_bits" in w:
                    bits = w["num_bits"]
                    gs = w.get("group_size", gs)
                    break
        if method in ("auto-round", "auto_round", "gptq", "awq", "awq_marlin",
                      "compressed-tensors"):
            b = int(bits) if bits is not None else 4
            if b <= 4:
                kind = "int4"
            elif b <= 8:
                kind = "fp8"   # int8/8-bit CT — treated as the 8-bit served path
            else:
                kind = "bf16"
            return cls(expert_quant=kind, quant_method=method,
                       weight_bits=b, group_size=(int(gs) if gs is not None else None))
        if method in ("fp8", "fbgemm_fp8", "fp8_e4m3"):
            return cls(expert_quant="fp8", quant_method=method,
                       weight_bits=8, group_size=None)
        # Unknown method -> LOUD (don't silently mislabel the served path).
        raise ValueError(
            f"[mmel.exec_config] unrecognised quantization_config.quant_method "
            f"{method!r}; extend QuantInfo.from_hf for this checkpoint kind."
        )


# --------------------------------------------------------------------------------
# THE schema
# --------------------------------------------------------------------------------
@dataclass(frozen=True)
class ExecConfig:
    """One schema for the whole modern-MoE family. Every field below maps 1:1 to
    a row of the design-table (DESIGN.md §1.L5) and drives an L2/L3 kernel param.
    Built by ``from_hf`` (never by hand); frozen so a built config can't drift."""

    # ---- identity ----------------------------------------------------------
    family: str                 # one of MODERN_MOE_FAMILIES
    architecture: str           # the resolved arch class name
    model_type: str             # HF model_type of the (unwrapped) LLM config

    # ---- attention discriminant + heads -----------------------------------
    attn_mode: str              # ATTN_MLA_LATENT | ATTN_GQA
    num_q_heads: int            # query heads
    num_kv_heads: int           # kv heads (== q for MLA; < q for GQA)

    # ---- MLA latent dims (None for GQA) -----------------------------------
    q_lora_rank: Optional[int]
    kv_lora_rank: Optional[int]
    qk_nope_head_dim: Optional[int]
    qk_rope_head_dim: Optional[int]
    v_head_dim: Optional[int]

    # ---- GQA dims (None for MLA) ------------------------------------------
    head_dim: Optional[int]
    q_k_per_head_norm: bool     # Qwen3: per-head q_norm/k_norm RMSNorm (folded)

    # ---- rope -------------------------------------------------------------
    rope_theta: float
    rope_interleave: bool       # True=interleaved (GLM/DeepSeek/Kimi); False=neox (Qwen3)

    # ---- MoE routing + experts --------------------------------------------
    n_routed_experts: int
    top_k: int
    n_shared: int               # shared-expert COUNT (0 for Qwen3)
    expert_inter_dim: int       # moe_intermediate_size
    scoring: str                # SCORING_SIGMOID | SCORING_SOFTMAX
    topk_method: Optional[str]  # "noaux_tc" for sigmoid family; None for softmax
    norm_topk_prob: bool        # renormalise top-k weights (all four = True)
    n_group: int                # grouped-routing groups (1 = ungrouped)
    topk_group: int             # groups kept (1 = ungrouped)
    routed_scaling: float       # routed_scaling_factor (1.0 for Qwen3)

    # ---- shared (baked-into-layer) dims -----------------------------------
    num_hidden_layers: int
    hidden_size: int
    dense_intermediate_size: int  # the dense-MLP intermediate (prefix layers)
    rms_norm_eps: float
    vocab_size: int

    # ---- served quant -----------------------------------------------------
    quant: QuantInfo

    # ---- optional features (config-gated, inert when absent) --------------
    has_mtp: bool               # num_nextn_predict_layers > 0
    num_nextn_predict_layers: int
    has_dsa: bool               # config carries a truthy index_topk
    dsa: Optional[DsaDims]      # the reused DSA slice (None for non-DSA models)

    # ---- dense-prefix mechanism (drives layer_is_dense) -------------------
    # Exactly one of these is the active mechanism; the other(s) are inert.
    first_k_dense_replace: Optional[int]          # DeepSeek/Kimi/GLM
    decoder_sparse_step: Optional[int]            # Qwen3
    mlp_only_layers: tuple[int, ...] = ()         # Qwen3 explicit dense layers
    # GLM-5.2 ships an explicit per-layer dense/sparse list; when present it is the
    # authoritative oracle (we still cross-check it equals first_k_dense_replace).
    mlp_layer_types: Optional[tuple[str, ...]] = None

    # ===================================================================== #
    #  layer_is_dense — abstract the two different dense-prefix mechanisms.  #
    # ===================================================================== #
    def layer_is_dense(self, layer_id: int) -> bool:
        """True iff decoder layer ``layer_id`` uses a DENSE MLP (vs a MoE block).

        Two stock mechanisms, unified here:

          * DeepSeek-V3 / Kimi-K2.7 / GLM-5.2 — the first ``first_k_dense_replace``
            layers are dense, the rest are MoE (``deepseek_v2.py``:
            ``layer_idx >= first_k_dense_replace`` selects the MoE block). GLM-5.2
            ALSO ships an explicit ``mlp_layer_types`` list ("dense"/"sparse"); when
            present it is authoritative (and is asserted == the first_k band).

          * Qwen3-MoE — a layer is MoE iff
            ``(layer_id not in mlp_only_layers) and ((layer_id + 1) %
            decoder_sparse_step == 0)`` (``qwen3_moe.py`` Qwen3MoeDecoderLayer).
            So it is DENSE iff that condition is False.
        """
        if not (0 <= layer_id < self.num_hidden_layers):
            raise IndexError(
                f"[mmel.exec_config] layer_id {layer_id} out of range "
                f"[0,{self.num_hidden_layers})."
            )
        if self.family == FAMILY_QWEN3_MOE:
            if self.decoder_sparse_step is None:
                raise ValueError(
                    "[mmel.exec_config] Qwen3 ExecConfig has no decoder_sparse_step; "
                    "cannot decide layer density."
                )
            is_moe = (layer_id not in self.mlp_only_layers) and (
                (layer_id + 1) % self.decoder_sparse_step == 0
            )
            return not is_moe
        # MLA family (DeepSeek / Kimi / GLM).
        if self.mlp_layer_types is not None:
            tok = self.mlp_layer_types[layer_id].strip().lower()
            if tok == "dense":
                return True
            if tok == "sparse":
                return False
            raise ValueError(
                f"[mmel.exec_config] unrecognised mlp_layer_types token "
                f"{tok!r} at layer {layer_id} (expected dense/sparse)."
            )
        if self.first_k_dense_replace is None:
            raise ValueError(
                "[mmel.exec_config] MLA-family ExecConfig has neither "
                "mlp_layer_types nor first_k_dense_replace; cannot decide density."
            )
        return layer_id < self.first_k_dense_replace

    # convenience
    def dense_layers(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_hidden_layers) if self.layer_is_dense(i))

    def moe_layers(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_hidden_layers)
                     if not self.layer_is_dense(i))

    # ---- builder ----------------------------------------------------------
    @classmethod
    def from_hf(cls, hf_config: Any) -> "ExecConfig":
        """Build the unified schema from a HF config (object or dict).

        Unwraps Kimi's ``text_config``; discriminates MLA vs GQA by the presence
        of ``kv_lora_rank``; normalises all the field-name drift documented at the
        module docstring; delegates the DSA slice to ``read_dsa_dims`` and the
        served-quant slice to ``QuantInfo.from_hf``. Fails LOUD on a missing
        required field.
        """
        # --- unwrap a nested LLM config (Kimi-K2.7 multimodal wrapper) ------
        # Keep the OUTER config around for the arch/family tag, but read all the
        # transformer dims from the (possibly nested) text config.
        outer = hf_config
        llm = hf_config
        if _has(hf_config, "text_config") and _get(hf_config, "text_config") is not None:
            llm = _get(hf_config, "text_config")

        model_type = str(_get(llm, "model_type", _get(outer, "model_type", "")))
        arch_list = _get(outer, "architectures", None) or _get(llm, "architectures", None)
        architecture = str(arch_list[0]) if arch_list else ""

        family = _resolve_family(outer, llm, model_type, architecture)

        # --- attention discriminant: kv_lora_rank present => MLA latent ------
        is_mla = _has(llm, "kv_lora_rank") and _get(llm, "kv_lora_rank") is not None
        attn_mode = ATTN_MLA_LATENT if is_mla else ATTN_GQA

        num_q_heads = int(_require(llm, "num_attention_heads", family))
        # GQA: num_key_value_heads < num_attention_heads; MLA: equal (still present).
        num_kv_heads = int(_get(llm, "num_key_value_heads", num_q_heads))

        # --- MLA vs GQA dims -------------------------------------------------
        if is_mla:
            q_lora_rank = _opt_int(_get(llm, "q_lora_rank"))   # may be None (no q-lora)
            kv_lora_rank = int(_require(llm, "kv_lora_rank", family))
            qk_nope = int(_require(llm, "qk_nope_head_dim", family))
            qk_rope = int(_require(llm, "qk_rope_head_dim", family))
            v_head = int(_require(llm, "v_head_dim", family))
            head_dim = None
            q_k_per_head_norm = False
        else:
            q_lora_rank = kv_lora_rank = qk_nope = qk_rope = v_head = None
            head_dim = int(_require(llm, "head_dim", family))
            # Qwen3-MoE applies per-head q_norm/k_norm RMSNorm (Qwen3MoeAttention);
            # this is a structural property of the qwen3_moe arch.
            q_k_per_head_norm = (family == FAMILY_QWEN3_MOE)

        # --- rope: theta may be top-level OR nested under rope_parameters ----
        rope_theta = _resolve_rope_theta(llm, family)
        rope_interleave = _resolve_rope_interleave(llm, attn_mode, family)

        # --- MoE routing + experts (normalise drift) ------------------------
        n_routed = _resolve_n_routed_experts(llm, family)
        top_k = int(_require(llm, "num_experts_per_tok", family))
        n_shared = _resolve_n_shared(llm)
        expert_inter = int(_require(llm, "moe_intermediate_size", family))
        scoring, topk_method = _resolve_scoring(llm, family)
        norm_topk_prob = bool(_get(llm, "norm_topk_prob", True))
        n_group = int(_get(llm, "n_group", 1) or 1)
        topk_group = int(_get(llm, "topk_group", 1) or 1)
        # routed_scaling_factor: MLA family carries it; Qwen3 has no such scaling.
        routed_scaling = float(_get(llm, "routed_scaling_factor", 1.0) or 1.0)

        # --- shared / baked dims --------------------------------------------
        num_hidden_layers = int(_require(llm, "num_hidden_layers", family))
        hidden_size = int(_require(llm, "hidden_size", family))
        dense_inter = int(_require(llm, "intermediate_size", family))
        rms_eps = float(_require(llm, "rms_norm_eps", family))
        vocab_size = int(_require(llm, "vocab_size", family))

        # --- served quant (checkpoint quantization_config) ------------------
        # Prefer the LLM-level quant config; fall back to the outer wrapper's.
        qcfg = _get(llm, "quantization_config", None)
        if qcfg is None:
            qcfg = _get(outer, "quantization_config", None)
        quant = QuantInfo.from_hf(qcfg)

        # --- optional: MTP --------------------------------------------------
        n_nextn = int(_get(llm, "num_nextn_predict_layers", 0) or 0)
        has_mtp = n_nextn > 0

        # --- optional: DSA (delegate VERBATIM to the live wiring) -----------
        # The DSA helpers use attribute access; give them an attr view of the
        # (possibly dict) LLM config so we reuse them as-is.
        llm_attr = _attr_view(llm)
        has_dsa = bool(config_is_sparse(llm_attr))
        dsa = read_dsa_dims(llm_attr) if has_dsa else None

        # --- dense-prefix mechanism -----------------------------------------
        first_k = _opt_int(_get(llm, "first_k_dense_replace"))
        sparse_step = _opt_int(_get(llm, "decoder_sparse_step"))
        mlp_only = tuple(int(i) for i in (_get(llm, "mlp_only_layers", None) or ()))
        mlt_raw = _get(llm, "mlp_layer_types", None)
        mlp_layer_types = tuple(str(x) for x in mlt_raw) if mlt_raw is not None else None

        cfg = cls(
            family=family,
            architecture=architecture,
            model_type=model_type,
            attn_mode=attn_mode,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope,
            qk_rope_head_dim=qk_rope,
            v_head_dim=v_head,
            head_dim=head_dim,
            q_k_per_head_norm=q_k_per_head_norm,
            rope_theta=float(rope_theta),
            rope_interleave=rope_interleave,
            n_routed_experts=n_routed,
            top_k=top_k,
            n_shared=n_shared,
            expert_inter_dim=expert_inter,
            scoring=scoring,
            topk_method=topk_method,
            norm_topk_prob=norm_topk_prob,
            n_group=n_group,
            topk_group=topk_group,
            routed_scaling=routed_scaling,
            num_hidden_layers=num_hidden_layers,
            hidden_size=hidden_size,
            dense_intermediate_size=dense_inter,
            rms_norm_eps=rms_eps,
            vocab_size=vocab_size,
            quant=quant,
            has_mtp=has_mtp,
            num_nextn_predict_layers=n_nextn,
            has_dsa=has_dsa,
            dsa=dsa,
            first_k_dense_replace=first_k,
            decoder_sparse_step=sparse_step,
            mlp_only_layers=mlp_only,
            mlp_layer_types=mlp_layer_types,
        )
        cfg._validate()
        return cfg

    # ---- post-build self-checks (fail LOUD on an inconsistent config) ------
    def _validate(self) -> None:
        if self.family not in MODERN_MOE_FAMILIES:
            raise ValueError(
                f"[mmel.exec_config] family {self.family!r} is not a known "
                f"modern-MoE family {sorted(MODERN_MOE_FAMILIES)}."
            )
        if self.attn_mode == ATTN_MLA_LATENT:
            for nm, v in (("kv_lora_rank", self.kv_lora_rank),
                          ("qk_nope_head_dim", self.qk_nope_head_dim),
                          ("qk_rope_head_dim", self.qk_rope_head_dim),
                          ("v_head_dim", self.v_head_dim)):
                if v is None:
                    raise ValueError(
                        f"[mmel.exec_config] MLA mode but {nm} is None.")
            if self.head_dim is not None:
                raise ValueError(
                    "[mmel.exec_config] MLA mode must not carry a GQA head_dim.")
        else:  # GQA
            if self.head_dim is None:
                raise ValueError("[mmel.exec_config] GQA mode but head_dim is None.")
            if self.kv_lora_rank is not None:
                raise ValueError(
                    "[mmel.exec_config] GQA mode must not carry MLA kv_lora_rank.")
        if self.n_routed_experts <= 0 or self.top_k <= 0:
            raise ValueError(
                f"[mmel.exec_config] n_routed_experts/top_k must be > 0, got "
                f"{self.n_routed_experts}/{self.top_k}.")
        if self.top_k > self.n_routed_experts:
            raise ValueError(
                f"[mmel.exec_config] top_k {self.top_k} > n_routed_experts "
                f"{self.n_routed_experts}.")
        if self.scoring not in (SCORING_SIGMOID, SCORING_SOFTMAX):
            raise ValueError(
                f"[mmel.exec_config] unknown scoring {self.scoring!r}.")
        if self.topk_group > self.n_group:
            raise ValueError(
                f"[mmel.exec_config] topk_group {self.topk_group} > n_group "
                f"{self.n_group}.")
        if self.has_dsa and self.dsa is None:
            raise ValueError("[mmel.exec_config] has_dsa but dsa slice is None.")
        if self.dsa is not None:
            # The DSA slice has its own loud well-formedness check; run it.
            self.dsa.assert_indexshare_wellformed()
        # Cross-check the two dense-prefix mechanisms agree where both exist
        # (GLM ships BOTH mlp_layer_types and first_k_dense_replace).
        if (self.mlp_layer_types is not None
                and self.first_k_dense_replace is not None):
            n_dense_explicit = sum(1 for t in self.mlp_layer_types
                                   if t.strip().lower() == "dense")
            # the explicit dense band must be the leading first_k layers
            lead = all(self.mlp_layer_types[i].strip().lower() == "dense"
                       for i in range(self.first_k_dense_replace))
            if not (lead and n_dense_explicit == self.first_k_dense_replace):
                raise ValueError(
                    "[mmel.exec_config] mlp_layer_types disagrees with "
                    f"first_k_dense_replace={self.first_k_dense_replace}: "
                    f"{n_dense_explicit} explicit dense, lead-band-ok={lead}.")
        # Dense-prefix mechanism must exist for the family.
        if self.family == FAMILY_QWEN3_MOE and self.decoder_sparse_step is None:
            raise ValueError(
                "[mmel.exec_config] Qwen3 config missing decoder_sparse_step.")
        if (self.family != FAMILY_QWEN3_MOE
                and self.first_k_dense_replace is None
                and self.mlp_layer_types is None):
            raise ValueError(
                "[mmel.exec_config] MLA-family config missing both "
                "first_k_dense_replace and mlp_layer_types.")


# --------------------------------------------------------------------------------
# resolution helpers (each isolates one normalisation decision, testable)
# --------------------------------------------------------------------------------
def _opt_int(v: Any) -> Optional[int]:
    return None if v is None else int(v)


def _resolve_family(outer: Any, llm: Any, model_type: str, arch: str) -> str:
    """Map architecture/model_type -> a canonical family tag."""
    mt = (model_type or "").lower()
    a = (arch or "")
    if mt == "glm_moe_dsa" or a == "GlmMoeDsaForCausalLM":
        return FAMILY_GLM_MOE_DSA
    if mt in ("qwen3_moe",) or a == "Qwen3MoeForCausalLM":
        return FAMILY_QWEN3_MOE
    # Kimi: the OUTER wrapper is the tell (text_config is a DeepseekV3 arch).
    outer_mt = str(_get(outer, "model_type", "")).lower()
    outer_arch = ""
    oa = _get(outer, "architectures", None)
    if oa:
        outer_arch = str(oa[0])
    if outer_mt.startswith("kimi") or outer_arch.startswith("Kimi") or mt.startswith("kimi"):
        return FAMILY_KIMI
    if mt in ("deepseek_v3", "deepseek_v2") or a in (
            "DeepseekV3ForCausalLM", "DeepseekV2ForCausalLM"):
        return FAMILY_DEEPSEEK_V3
    raise ValueError(
        f"[mmel.exec_config] cannot resolve a modern-MoE family for "
        f"model_type={model_type!r} architecture={arch!r}. Add a mapping in "
        f"_resolve_family for this family."
    )


def _resolve_rope_theta(llm: Any, family: str) -> float:
    """rope_theta is top-level for DeepSeek/Kimi/Qwen3 but nested under
    ``rope_parameters`` for GLM-5.2 (transformers>=5 schema)."""
    if _has(llm, "rope_theta") and _get(llm, "rope_theta") is not None:
        return float(_get(llm, "rope_theta"))
    rp = _get(llm, "rope_parameters", None)
    if rp is not None:
        theta = _get(rp, "rope_theta", None) if not isinstance(rp, dict) \
            else rp.get("rope_theta")
        if theta is not None:
            return float(theta)
    raise ValueError(
        f"[mmel.exec_config] could not resolve rope_theta for family {family!r} "
        f"(checked top-level rope_theta and rope_parameters.rope_theta)."
    )


def _resolve_rope_interleave(llm: Any, attn_mode: str, family: str) -> bool:
    """Interleaved (GPT-NeoX-rotate-half == False) vs interleaved-pairs (== True).

    GROUND TRUTH ORDER:
      1. an explicit ``rope_interleave`` config key (GLM-5.2 ships ``true``) —
         authoritative;
      2. otherwise, architecture: the DeepSeek-MLA lineage (DeepSeek-V3 / Kimi /
         GLM) uses the *interleaved* rotary (per DESIGN.md table: "interleave"),
         while Qwen3-MoE (GQA) uses the NeoX style (rotate-half). DeepSeek/Kimi HF
         configs do NOT carry the key, so for them this is ARCHITECTURE-DERIVED
         (table-grounded), which the test suite flags as table-vs-config.
    """
    if _has(llm, "rope_interleave") and _get(llm, "rope_interleave") is not None:
        return bool(_get(llm, "rope_interleave"))
    # No explicit key: derive from arch. Qwen3/GQA = neox (False); MLA = interleave.
    if attn_mode == ATTN_GQA or family == FAMILY_QWEN3_MOE:
        return False
    return True  # DeepSeek/Kimi MLA: interleaved per the design table (no config key)


def _resolve_n_routed_experts(llm: Any, family: str) -> int:
    """``n_routed_experts`` (MLA family) vs ``num_experts`` (Qwen3-MoE)."""
    if _has(llm, "n_routed_experts") and _get(llm, "n_routed_experts") is not None:
        return int(_get(llm, "n_routed_experts"))
    if _has(llm, "num_experts") and _get(llm, "num_experts") is not None:
        return int(_get(llm, "num_experts"))
    raise ValueError(
        f"[mmel.exec_config] {family!r}: neither n_routed_experts nor num_experts "
        f"present; cannot resolve the routed-expert count."
    )


def _resolve_n_shared(llm: Any) -> int:
    """Shared-expert COUNT. MLA family carries ``n_shared_experts`` (a count);
    Qwen3 carries neither (it has no DeepSeek-style shared expert) -> 0.

    NOTE on drift: some archs express the shared expert only via
    ``shared_expert_intermediate_size`` (a width, not a count). When the count is
    absent but a positive width is present, that means exactly one shared expert.
    """
    if _has(llm, "n_shared_experts") and _get(llm, "n_shared_experts") is not None:
        return int(_get(llm, "n_shared_experts"))
    siz = _get(llm, "shared_expert_intermediate_size", None)
    if siz:
        return 1
    return 0


def _resolve_scoring(llm: Any, family: str) -> tuple[str, Optional[str]]:
    """Router scoring + topk_method.

    MLA family: ``scoring_func='sigmoid'`` + ``topk_method='noaux_tc'``.
    Qwen3-MoE:  no ``scoring_func`` key — it routes via softmax by construction
                (Qwen3MoeSparseMoeBlock: ``F.softmax(router_logits)``).
    """
    sf = _get(llm, "scoring_func", None)
    tm = _get(llm, "topk_method", None)
    if sf is not None:
        sf = str(sf).lower()
        if sf == "sigmoid":
            return SCORING_SIGMOID, (str(tm) if tm is not None else None)
        if sf == "softmax":
            return SCORING_SOFTMAX, (str(tm) if tm is not None else None)
        raise ValueError(
            f"[mmel.exec_config] unknown scoring_func {sf!r} for {family!r}.")
    # No scoring_func key. Only Qwen3 legitimately omits it (softmax by design).
    if family == FAMILY_QWEN3_MOE:
        return SCORING_SOFTMAX, None
    raise ValueError(
        f"[mmel.exec_config] {family!r} has no scoring_func and is not Qwen3; "
        f"refusing to assume a routing flavour."
    )
