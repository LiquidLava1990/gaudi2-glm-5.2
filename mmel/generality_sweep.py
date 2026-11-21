"""Task #13 — 4-family GENERALITY validation + on-card megakernel sweep harness.

The MMEL execution layer (``exec_config.ExecConfig`` + the L2/L3 megakernels) is
designed to serve ALL FOUR modern-MoE families through ONE kernel set:

    DeepSeek-V3 / Kimi-K2.7 / Qwen3-MoE / GLM-5.2

…but only **GLM-5.2** is silicon-proven (memory: glm51-dsa, glm52-bringup). This
module is the CARD-FREE generality gate that proves the engine's *per-family params
resolve and the per-family node-plans are self-consistent* for the other three —
BEFORE a single accelerator hour is spent — and then EMITS the exact on-card
megakernel sweep steps to queue once a card is free.

WHAT THIS DRIVES (card-free), per family:
  (1) ``exec_config.ExecConfig.from_hf``  — every schema field resolves from the
      family's REAL HuggingFace config (GLM-5.2 / Qwen3-30B-A3B / Kimi-K2.7 on
      disk) or a SYNTHETIC-but-canonical published config (DeepSeek-V3 / a
      DeepSeek-V3.2-DSA variant — no real DS config is on this box). LOUD on any
      family-specific gap.
  (2) ``shape_contract.ShapeContract`` — the static padded widths + warmup-bucket
      grid resolve for each family (DSA families get the indexer/sparse pow2-kk
      contract; non-DSA families get the inert-but-valid MoE-only contract).
  (3) ``mla_decode_oracle`` — the MLA-decode node-chain (absorb + in-graph-rope +
      dense-SDPA + V-up + paged gather) relNorm gate, per MLA family. Qwen3 is GQA
      (no MLA latent) so it is explicitly EXCLUDED from the MLA chain and instead
      asserted to carry the GQA discriminant (head_dim set, kv_lora_rank None,
      num_kv_heads < num_q_heads, q/k per-head norm) — the odd-one-out path.
  (4) ``moe_route_fold`` — the MoE route fold (gate-gemm -> scoring -> top-k ->
      [grouped] -> renorm -> scale) oracle vs the INDEPENDENT stock transcription,
      AND the on-device ``RouteNodePlan`` DAG/no-host-sync self-checks, per family.

This is the per-family analogue of the GLM-only RUN_CHAIN: it confirms the SAME
node graph is well-formed for every family's resolved dims, so the on-card sweep
only has to validate SILICON, not re-discover the algorithm.

DISCIPLINE (project no-slop rules — memory: dsa-build-quality-bar / triple-check):
  * LOUD failures, no silent defaults. Every family-specific gap RAISES with a
    message naming the family and the field.
  * REUSE: drives the EXISTING components verbatim (exec_config / shape_contract /
    mla_decode_oracle / moe_route_fold) — re-implements none of them. The only new
    code here is the per-family DRIVER + the on-card sweep-step EMITTER.
  * CARD-FREE: imports numpy + torch(CPU) + the four mmel components. Touches no
    accelerator. The on-card sweep is DESIGNED + EMITTED here, RUN elsewhere.
  * REAL configs first, synthetic only where the box has no checkpoint (DeepSeek);
    synthetic dims are the published canonical values (cross-checked vs the oracle's
    ``DEEPSEEK_V3_MLA`` and ``test_exec_config.EXPECT``), documented inline.

Run (card-free):
    $HOME/.venvs/m3calib/bin/python $HOME/AI/mmel/generality_sweep.py
Exit 0 = all four families resolve clean + node-plans consistent. Prints a per-
family report and the QUEUED on-card sweep steps.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

# --------------------------------------------------------------------------------
# REUSE the four card-free components verbatim (path-fallback like they all use, so
# this runs from the m3calib CPU venv where mmel is not pip-installed).
# --------------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import exec_config as ec                       # noqa: E402  (L5 schema adapter)
import shape_contract as sc                    # noqa: E402  (L4 static-width contract)
import mla_decode_oracle as mo                 # noqa: E402  (W2.2 MLA-decode oracle)
import gqa_decode_oracle as go                 # noqa: E402  (4th-family GQA-decode oracle)

# moe_route_fold imports torch; import it lazily inside the routing driver so the
# config/shape/MLA drivers still run in a torch-less interpreter (numpy is enough
# for those). The routing driver REQUIRES torch and says so LOUDLY if absent.


# ================================================================================
#  Family registry — where each family's config comes from (REAL or SYNTHETIC).
# ================================================================================
# On-disk REAL configs (verified present 2026-06-21).
GLM_PATH = "/mnt/fastmodels/GLM-5.2-int4-experts-AutoRound/config.json"
QWEN3_PATH = "/mnt/fastmodels/Qwen3-30B-A3B-GPTQ-Int4/config.json"
KIMI_PATH = "/mnt/data2/kimi-k2.7-code/config.json"   # MLA dims under text_config


def _load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _synthetic_deepseek_v3() -> dict:
    """Canonical published DeepSeek-V3 config (no real DS checkpoint on this box).

    Values are the public DeepSeek-V3 release dims and are CROSS-CHECKED against
    two independent in-repo sources so this is not a free-floating fabrication:
      * ``mla_decode_oracle.DEEPSEEK_V3_MLA`` (the MLA dims the oracle gates), and
      * ``test_exec_config.EXPECT['DeepSeek-V3']`` (the design-table row).
    DeepSeek-V3 is the GROUPED-routing family (n_group=8 / topk_group=4) — the
    one MLA family that exercises the grouped route node-plan, so it MUST be in the
    sweep even without a local checkpoint. (DeepSeek-V3 is dense-softmax? NO —
    sigmoid + noaux_tc; grouped.)"""
    return dict(
        model_type="deepseek_v3",
        architectures=["DeepseekV3ForCausalLM"],
        num_attention_heads=128, num_key_value_heads=128,
        q_lora_rank=1536, kv_lora_rank=512,
        qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128,
        rope_theta=10000.0,                      # DS-V3: theta 1e4 (interleave, no key)
        n_routed_experts=256, num_experts_per_tok=8, n_shared_experts=1,
        moe_intermediate_size=2048,
        scoring_func="sigmoid", topk_method="noaux_tc", norm_topk_prob=True,
        n_group=8, topk_group=4, routed_scaling_factor=2.5,
        num_hidden_layers=61, hidden_size=7168, intermediate_size=18432,
        rms_norm_eps=1e-6, vocab_size=129280,
        num_nextn_predict_layers=1,              # DS-V3 ships 1 MTP layer
        first_k_dense_replace=3,
        # served quant: the design table calls DS-V3 fp8; emit an fp8 quant_config so
        # the resolved expert path is exercised (the GLM/Kimi on-disk are int4).
        quantization_config=dict(quant_method="fp8"),
    )


def _synthetic_deepseek_v32_dsa() -> dict:
    """A DeepSeek-V3.2-style DSA variant (DSA ON, indexer n_heads=64 — the DeepSeek
    value vs GLM-5.2's 32). Exercises the DSA slice + shape-contract pow2-kk path
    for a NON-GLM DSA family, proving the DSA contract is not GLM-specific. Dims
    follow DS-V3 + the DSA fields read by ``read_dsa_dims`` (index_topk 2048,
    index_n_heads 64, index_head_dim 128, freq 1 -> every MoE layer runs its own
    indexer). first_k_dense_replace=3 -> dense layers 0..2."""
    d = _synthetic_deepseek_v3()
    d.update(
        model_type="deepseek_v3",
        architectures=["DeepseekV3ForCausalLM"],
        index_topk=2048, index_n_heads=64, index_head_dim=128,
        indexer_rope_interleave=True, index_topk_freq=1,
    )
    return d


@dataclass(frozen=True)
class FamilyCase:
    """One family to drive through the whole card-free pipeline."""
    tag: str                       # short label (report key)
    config_source: str             # "real:<path>" | "synthetic"
    raw_cfg: dict                  # the HF config dict to feed ExecConfig.from_hf
    is_mla: bool                   # MLA latent (drive the MLA-decode oracle) vs GQA
    has_bias: bool                 # gate carries e_score_correction_bias (noaux_tc)
    # the MlaDims the MLA-decode oracle uses for this family (None for GQA). Pinned
    # to mla_decode_oracle's published dataclasses where one exists.
    mla_dims: Optional["mo.MlaDims"]
    # the GqaDims the GQA-decode oracle uses (None for MLA families). Only Qwen3 is
    # GQA; this drives gqa_decode_oracle so the 4th family gets a REAL attention gate
    # (not skipped). Pinned to gqa_decode_oracle.QWEN3_MOE_GQA.
    gqa_dims: Optional["go.GqaDims"] = None
    notes: str = ""


def build_family_cases() -> list[FamilyCase]:
    """Assemble the four (here: five — GLM, DS-V3, DS-V3.2-DSA, Kimi, Qwen3) cases.

    The four TARGET families are GLM-5.2 / DeepSeek-V3 / Kimi-K2.7 / Qwen3-MoE. We
    ALSO drive a DeepSeek-V3.2-DSA variant so the DSA contract is exercised for a
    non-GLM DSA family (generality of the DSA slice itself). Real configs are used
    where the box has a checkpoint; DeepSeek is synthetic (documented)."""
    cases: list[FamilyCase] = []

    # GLM-5.2 — the silicon-proven baseline (MLA + DSA + MTP + int4).
    cases.append(FamilyCase(
        tag="GLM-5.2", config_source=f"real:{GLM_PATH}",
        raw_cfg=_load_json(GLM_PATH), is_mla=True, has_bias=True,
        mla_dims=mo.GLM52_MLA,
        notes="MLA+DSA+MTP, sigmoid/noaux_tc UNgrouped (n_group=1), int4 AutoRound. "
              "The on-card reference."))

    # DeepSeek-V3 — SYNTHETIC (no checkpoint on box); the GROUPED route family.
    cases.append(FamilyCase(
        tag="DeepSeek-V3", config_source="synthetic",
        raw_cfg=_synthetic_deepseek_v3(), is_mla=True, has_bias=True,
        mla_dims=mo.DEEPSEEK_V3_MLA,
        notes="SYNTHETIC canonical dims (no DS checkpoint on box). GROUPED routing "
              "(n_group=8/topk_group=4) — the only MLA family that exercises the "
              "grouped route node-plan. fp8 served quant."))

    # DeepSeek-V3.2-DSA — SYNTHETIC DSA variant (indexer n_heads=64).
    cases.append(FamilyCase(
        tag="DeepSeek-V3.2-DSA", config_source="synthetic",
        raw_cfg=_synthetic_deepseek_v32_dsa(), is_mla=True, has_bias=True,
        mla_dims=mo.DEEPSEEK_V3_MLA,
        notes="SYNTHETIC DS-V3.2 DSA variant: index_n_heads=64 (vs GLM's 32). Proves "
              "the DSA shape-contract (pow2-kk indexer + sparse k/v pad) is NOT "
              "GLM-specific. Grouped routing."))

    # Kimi-K2.7 — REAL nested config (text_config); UNgrouped sigmoid/noaux_tc.
    cases.append(FamilyCase(
        tag="Kimi-K2.7", config_source=f"real:{KIMI_PATH}",
        raw_cfg=_load_json(KIMI_PATH), is_mla=True, has_bias=True,
        mla_dims=mo.KIMI_K27_MLA,
        notes="REAL config; nested under text_config (kimi_k25 wrapper, kimi_k2 LLM "
              "with DeepseekV3 arch). 384 experts, UNgrouped, int4 compressed-tensors "
              "gs32. No MTP."))

    # Qwen3-MoE — REAL config; the GQA / NO-shared / softmax ODD-ONE-OUT.
    cases.append(FamilyCase(
        tag="Qwen3-MoE", config_source=f"real:{QWEN3_PATH}",
        raw_cfg=_load_json(QWEN3_PATH), is_mla=False, has_bias=False,
        mla_dims=None, gqa_dims=go.QWEN3_MOE_GQA,
        notes="REAL Qwen3-30B-A3B. THE ODD-ONE-OUT: GQA (32q/4kv), NO shared expert, "
              "softmax routing (no scoring_func key, no bias, ungrouped), per-head "
              "q/k RMSNorm, NeoX rope. decoder_sparse_step density mechanism. The GQA "
              "attention path is gated by gqa_decode_oracle (its OWN node-chain)."))

    return cases


# ================================================================================
#  (1) ExecConfig resolution driver — every field resolves; family-specific asserts.
# ================================================================================
@dataclass
class ResolveResult:
    tag: str
    ok: bool
    cfg: Optional["ec.ExecConfig"]
    summary: dict
    failures: list[str] = field(default_factory=list)


def drive_exec_config(case: FamilyCase) -> ResolveResult:
    """Build the ExecConfig and assert the family-specific invariants the design
    table requires. LOUD-collects every gap (does not stop at the first)."""
    failures: list[str] = []
    summary: dict = {}
    try:
        cfg = ec.ExecConfig.from_hf(case.raw_cfg)
    except Exception as e:  # noqa: BLE001
        return ResolveResult(case.tag, False, None,
                             {"error": f"{type(e).__name__}: {e}"},
                             [f"ExecConfig.from_hf RAISED: {type(e).__name__}: {e}"])

    summary = dict(
        family=cfg.family, attn=cfg.attn_mode,
        num_q_heads=cfg.num_q_heads, num_kv_heads=cfg.num_kv_heads,
        n_routed_experts=cfg.n_routed_experts, top_k=cfg.top_k, n_shared=cfg.n_shared,
        scoring=cfg.scoring, topk_method=cfg.topk_method,
        n_group=cfg.n_group, topk_group=cfg.topk_group,
        routed_scaling=cfg.routed_scaling, expert_inter_dim=cfg.expert_inter_dim,
        rope_interleave=cfg.rope_interleave, rope_theta=cfg.rope_theta,
        has_mtp=cfg.has_mtp, has_dsa=cfg.has_dsa,
        expert_quant=cfg.quant.expert_quant,
        n_dense_layers=len(cfg.dense_layers()), n_moe_layers=len(cfg.moe_layers()),
    )

    # ---- attention-mode discriminant matches the expectation -----------------
    want_mode = ec.ATTN_MLA_LATENT if case.is_mla else ec.ATTN_GQA
    if cfg.attn_mode != want_mode:
        failures.append(
            f"attn_mode={cfg.attn_mode} but case expects {want_mode}.")

    if case.is_mla:
        # MLA latent dims must all be present; GQA head_dim must be absent.
        for nm, v in (("q_lora_rank", cfg.q_lora_rank),
                      ("kv_lora_rank", cfg.kv_lora_rank),
                      ("qk_nope_head_dim", cfg.qk_nope_head_dim),
                      ("qk_rope_head_dim", cfg.qk_rope_head_dim),
                      ("v_head_dim", cfg.v_head_dim)):
            # q_lora_rank may legitimately be None for a no-q-lora model; the others
            # MUST be set in MLA mode.
            if nm != "q_lora_rank" and v is None:
                failures.append(f"MLA family but {nm} is None.")
        if cfg.head_dim is not None:
            failures.append("MLA family but a GQA head_dim is set (mode confusion).")
        if cfg.num_kv_heads != cfg.num_q_heads:
            failures.append(
                f"MLA family but num_kv_heads({cfg.num_kv_heads}) != "
                f"num_q_heads({cfg.num_q_heads}) — MLA is full-head (MQA latent).")
        # cross-check the resolved MLA dims equal the oracle's MlaDims for this family.
        if case.mla_dims is not None:
            d = case.mla_dims
            for nm, got, want in (
                    ("num_heads", cfg.num_q_heads, d.num_heads),
                    ("kv_lora_rank", cfg.kv_lora_rank, d.kv_lora_rank),
                    ("qk_nope_head_dim", cfg.qk_nope_head_dim, d.qk_nope_head_dim),
                    ("qk_rope_head_dim", cfg.qk_rope_head_dim, d.qk_rope_head_dim),
                    ("v_head_dim", cfg.v_head_dim, d.v_head_dim),
                    ("rope_theta", cfg.rope_theta, d.rope_theta),
                    ("rope_interleave", cfg.rope_interleave, d.rope_interleave)):
                if got != want:
                    failures.append(
                        f"resolved {nm}={got!r} != oracle MlaDims {nm}={want!r} "
                        f"(config<->oracle dim drift).")
    else:
        # ---- THE Qwen3 GQA ODD-ONE-OUT path: assert it explicitly --------------
        if cfg.head_dim is None:
            failures.append("GQA family but head_dim is None.")
        if cfg.kv_lora_rank is not None:
            failures.append("GQA family but an MLA kv_lora_rank is set.")
        if not (cfg.num_kv_heads < cfg.num_q_heads):
            failures.append(
                f"GQA family expected num_kv_heads({cfg.num_kv_heads}) < "
                f"num_q_heads({cfg.num_q_heads}).")
        if cfg.n_shared != 0:
            failures.append(
                f"Qwen3 has NO shared expert but n_shared={cfg.n_shared}.")
        if cfg.scoring != ec.SCORING_SOFTMAX:
            failures.append(
                f"Qwen3 routes via softmax but scoring={cfg.scoring}.")
        if cfg.topk_method is not None:
            failures.append(
                f"Qwen3 softmax has no topk_method but it is {cfg.topk_method!r}.")
        if cfg.routed_scaling != 1.0:
            failures.append(
                f"Qwen3 has no routed_scaling but it is {cfg.routed_scaling}.")
        if not cfg.q_k_per_head_norm:
            failures.append("Qwen3 applies per-head q/k RMSNorm but the flag is False.")
        if cfg.rope_interleave:
            failures.append("Qwen3 uses NeoX rope (interleave=False) but it is True.")
        if cfg.has_bias if hasattr(cfg, "has_bias") else False:
            pass  # cfg has no has_bias; the bias absence is asserted in routing.

    # ---- scoring/bias consistency -------------------------------------------
    if cfg.scoring == ec.SCORING_SIGMOID and case.has_bias and cfg.topk_method != "noaux_tc":
        failures.append(
            f"sigmoid family with bias expects topk_method='noaux_tc', got "
            f"{cfg.topk_method!r}.")
    if cfg.scoring == ec.SCORING_SOFTMAX and case.has_bias:
        failures.append("softmax family must not carry a routing bias.")

    # ---- DSA slice ----------------------------------------------------------
    if cfg.has_dsa:
        if cfg.dsa is None:
            failures.append("has_dsa True but dsa slice is None.")
        else:
            summary["dsa_index_topk"] = cfg.dsa.index_topk
            summary["dsa_index_n_heads"] = cfg.dsa.index_n_heads
            summary["dsa_index_head_dim"] = cfg.dsa.index_head_dim
            if not sc.is_pow2(cfg.dsa.index_topk):
                failures.append(
                    f"DSA index_topk={cfg.dsa.index_topk} not pow2 (topk CGUID "
                    "would reject every recipe).")

    # ---- dense-prefix mechanism present + monotone ---------------------------
    try:
        dl = cfg.dense_layers()
        ml = cfg.moe_layers()
        if len(dl) + len(ml) != cfg.num_hidden_layers:
            failures.append(
                f"dense({len(dl)})+moe({len(ml)}) != num_hidden_layers "
                f"{cfg.num_hidden_layers}.")
    except Exception as e:  # noqa: BLE001
        failures.append(f"layer_is_dense walk RAISED: {type(e).__name__}: {e}")

    return ResolveResult(case.tag, not failures, cfg, summary, failures)


# ================================================================================
#  (2) ShapeContract driver — static widths + warmup grid resolve per family.
# ================================================================================
# A representative decode warmup grid (single-stream T=1 priority + a couple of
# concurrency token-counts). seq-len buckets span the DSA-interesting band:
# < index_topk (the pow2-kk + divergent-sparse-pad regime) AND >= index_topk.
_SWEEP_NUM_TOKENS = (1, 2, 8)
_SWEEP_SEQ_LENS = (128, 1024, 1900, 2000, 4096, 8192)


def drive_shape_contract(cfg: "ec.ExecConfig") -> dict:
    """Build the ShapeContract, register the warmup grid, freeze, and resolve a
    handful of in-grid + one off-grid seq_len. Returns a summary; RAISES (caught by
    caller) on an UNEXPECTED contract failure. The off-grid probe is EXPECTED to
    raise for DSA families (that is the whole point) and is asserted to do so."""
    contract = sc.ShapeContract.for_config(cfg)
    out: dict = {"has_dsa": cfg.has_dsa}

    # register the grid + freeze
    contract.register_grid(_SWEEP_NUM_TOKENS, _SWEEP_SEQ_LENS)
    contract.freeze()
    out["registered_buckets"] = len(contract.registered_buckets())

    # resolve every registered bucket (must succeed) and record the widths for the
    # DSA-divergent band (1900 vs 2000) so the indexer/sparse pad split is visible.
    widths: dict = {}
    for sl in (1900, 2000, 4096):
        s = contract.resolve(num_tokens=1, seq_len=sl)
        widths[sl] = dict(key_pad_len=s.key_pad_len, topk_width=s.topk_width,
                          sparse_kv_pad=s.sparse_kv_pad)
    out["widths"] = widths

    # off-grid probe: a seq_len whose padded widths were never registered.
    off_grid_seq = 1234  # rounds to a key_pad/sparse-pad combo not in the grid
    if cfg.has_dsa:
        raised = False
        try:
            contract.resolve(num_tokens=1, seq_len=off_grid_seq)
        except sc.ShapeContractError:
            raised = True
        out["off_grid_raises"] = raised
        if not raised:
            raise AssertionError(
                f"[generality_sweep] DSA contract did NOT raise on off-grid "
                f"seq_len={off_grid_seq}; the shape-agnostic crash guard is broken.")
    else:
        # non-DSA: resolve is inert (no SIF-less indexer recipe to protect); it must
        # NOT raise even off-grid (the MoE recipes are shape-stable by construction).
        s = contract.resolve(num_tokens=1, seq_len=off_grid_seq)
        out["off_grid_raises"] = False
        out["nondsa_widths_none"] = (s.key_pad_len is None and s.topk_width is None
                                     and s.sparse_kv_pad is None)
        if not out["nondsa_widths_none"]:
            raise AssertionError(
                "[generality_sweep] non-DSA contract produced DSA widths (should be "
                "None — there is no indexer recipe).")
    return out


# ================================================================================
#  (3) MLA-decode node-chain driver — oracle relNorm per MLA family.
# ================================================================================
# The bf16 DESIGN gate from mla_decode_oracle.validate (relNorm < 1e-2); the
# fp32/algebraic gates are < 1e-6 (the oracle's flatpa_dense_tol).
_MLA_BF16_TOL = 1e-2
_MLA_EXACT_TOL = 1e-6


def drive_mla_chain(case: FamilyCase, seed: int = 0) -> dict:
    """Run the full MLA-decode oracle node-chain for one MLA family's dims and
    return the per-component relNorms. Reuses mla_decode_oracle's internal builders
    so this is the SAME math the W2.2 gate runs — driven with THIS family's dims.

    For a GQA family (Qwen3) this is a NO-OP returning ``{"skipped": "GQA"}`` — the
    MLA chain does not apply; the GQA discriminant is asserted in drive_exec_config.
    """
    if not case.is_mla or case.mla_dims is None:
        return {"skipped": "GQA — no MLA latent path (asserted via exec_config)"}

    dims = case.mla_dims
    B = 3
    Skv = 5 * dims.block_size + 17       # multiple blocks + a partial tail
    # reuse the oracle's exact input generator + builders (byte-for-byte the gate).
    q, latent, kv_b, ctx_lens, q_pos, cache_pos = mo._rng_inputs(dims, B, Skv, seed)

    P, L, R = dims.qk_nope_head_dim, dims.kv_lora_rank, dims.qk_rope_head_dim
    style = mo.style_from_interleave(dims.rope_interleave)
    rcache = mo.build_cos_sin_cache(
        R, int(max(q_pos.max(), cache_pos.max())) + 1, dims.rope_theta)
    q_nope = q[:, :, :P]
    q_pe = mo.rope_oracle(q[:, :, P:], q_pos, rcache, style)
    cache_pe = mo.rope_oracle(latent[:, L:].reshape(Skv, 1, R), cache_pos, rcache,
                              style).reshape(Skv, R)
    latent_roped = np.concatenate([latent[:, :L], cache_pe], axis=-1)
    W_UK_T, W_UV = mo.derive_absorb_weights(kv_b, dims)
    ql_nope, q_pe_out = mo.absorb_query(
        np.concatenate([q_nope, q_pe], axis=-1), W_UK_T, dims)

    a = mo.mla_decode_oracle_flatpa(ql_nope, q_pe_out, latent_roped, ctx_lens, dims)
    b = mo.mla_decode_oracle_dense(ql_nope, q_pe_out, latent_roped, ctx_lens, dims)
    rn_flatpa_dense = mo.rel_norm(a, b)

    serve_out = mo.v_up_proj(a, W_UV, dims)
    chain_fp32 = mo.mla_decode_full_chain(
        q, latent, kv_b, q_pos, cache_pos, ctx_lens, dims, bf16=False)
    rn_chain_fp32 = mo.rel_norm(chain_fp32, serve_out)
    chain_bf16 = mo.mla_decode_full_chain(
        q, latent, kv_b, q_pos, cache_pos, ctx_lens, dims, bf16=True)
    rn_chain_bf16 = mo.rel_norm(chain_bf16, serve_out)
    materialized = mo.mla_decode_oracle_materialized(
        np.concatenate([q_nope, q_pe], axis=-1), latent_roped, kv_b, ctx_lens, dims)
    rn_absorb_id = mo.rel_norm(chain_fp32, materialized)

    return dict(
        relNorm_flatpa_vs_dense=rn_flatpa_dense,
        relNorm_chain_fp32=rn_chain_fp32,
        relNorm_chain_bf16=rn_chain_bf16,
        relNorm_absorb_identity=rn_absorb_id,
        pass_exact=(rn_flatpa_dense < _MLA_EXACT_TOL and rn_chain_fp32 < _MLA_EXACT_TOL
                    and rn_absorb_id < _MLA_EXACT_TOL),
        pass_bf16=(rn_chain_bf16 < _MLA_BF16_TOL),
    )


def drive_gqa_chain(case: FamilyCase, cfg: "ec.ExecConfig", seed: int = 0) -> dict:
    """Run the full GQA-decode oracle node-chain for the GQA family (Qwen3) and return
    the per-component relNorms. Reuses gqa_decode_oracle's internal builders so this is
    the SAME math the GQA-island gate runs — driven with THIS family's resolved dims.
    This is the 4th family's ATTENTION gate (the MLA chain SKIPs Qwen3; this does NOT).

    For an MLA family this returns ``{"skipped": "MLA"}`` (the MLA chain covers it).
    Cross-checks the RESOLVED ExecConfig GQA dims == the oracle's GqaDims (the same
    config<->oracle drift guard the MLA path applies), so a config/oracle mismatch is
    caught LOUD here rather than silently grading against the wrong shape."""
    if case.is_mla or case.gqa_dims is None:
        return {"skipped": "MLA — GQA chain N/A (MLA chain covers this family)"}

    dims = case.gqa_dims
    # config<->oracle dim cross-check (mirror the MLA drive's MlaDims cross-check).
    drift: list[str] = []
    for nm, got, want in (
            ("num_q_heads", cfg.num_q_heads, dims.num_q_heads),
            ("num_kv_heads", cfg.num_kv_heads, dims.num_kv_heads),
            ("head_dim", cfg.head_dim, dims.head_dim),
            ("rope_theta", cfg.rope_theta, dims.rope_theta),
            ("rope_interleave", cfg.rope_interleave, dims.rope_interleave),
            ("rms_norm_eps", cfg.rms_norm_eps, dims.rms_norm_eps)):
        if got != want:
            drift.append(f"resolved {nm}={got!r} != oracle GqaDims {nm}={want!r}")
    if drift:
        return {"error": "config<->oracle GQA dim drift: " + "; ".join(drift)}

    B = 3
    Skv = 5 * dims.block_size + 17       # multiple blocks + a partial tail
    (q, k, v, qnw, knw, ctx_lens, q_pos, cache_pos) = go._rng_inputs(dims, B, Skv, seed)

    # the two independent SDPA paths (broadcast-on-the-fly vs materialized repeat_kv),
    # on the SAME normed+roped q/k so the comparison isolates the kv-broadcast math.
    eps = dims.rms_norm_eps
    style = go.style_from_interleave(dims.rope_interleave)
    rc = go.build_cos_sin_cache(dims.head_dim,
                                int(max(q_pos.max(), cache_pos.max())) + 1,
                                dims.rope_theta)
    qn = go.rmsnorm_per_head(q, qnw, eps)
    kn = go.rmsnorm_per_head(k, knw, eps)
    q_roped = go.rope_oracle(qn, q_pos, rc, style)
    k_roped = go.rope_oracle(kn, cache_pos, rc, style)
    a = go.gqa_decode_oracle_dense(q_roped, k_roped, v, ctx_lens, dims)
    b = go.gqa_decode_oracle_materialized(q_roped, k_roped, v, ctx_lens, dims)
    rn_dense_mat = go.rel_norm(a, b)

    ref_out = a.reshape(B, dims.num_q_heads * dims.head_dim)
    chain_fp32 = go.gqa_decode_full_chain(
        q, k, v, q_pos, cache_pos, ctx_lens, dims,
        q_norm_w=qnw, k_norm_w=knw, bf16=False)
    rn_chain_fp32 = go.rel_norm(chain_fp32, ref_out)
    chain_bf16 = go.gqa_decode_full_chain(
        q, k, v, q_pos, cache_pos, ctx_lens, dims,
        q_norm_w=qnw, k_norm_w=knw, bf16=True)
    rn_chain_bf16 = go.rel_norm(chain_bf16, ref_out)

    return dict(
        relNorm_dense_vs_materialized=rn_dense_mat,
        relNorm_chain_fp32=rn_chain_fp32,
        relNorm_chain_bf16=rn_chain_bf16,
        pass_exact=(rn_dense_mat < _MLA_EXACT_TOL and rn_chain_fp32 < _MLA_EXACT_TOL),
        pass_bf16=(rn_chain_bf16 < _MLA_BF16_TOL),
    )


# ================================================================================
#  (4) MoE route-fold driver — oracle vs stock transcription + node-plan DAG check.
# ================================================================================
_ROUTE_WEIGHT_TOL = 1e-2


def drive_moe_route(case: FamilyCase, cfg: "ec.ExecConfig",
                    T: int = 17, seed: int = 0) -> dict:
    """Drive moe_route_fold for one family: oracle route vs the INDEPENDENT stock
    transcription (idx-set exact + weight relNorm), and build the on-device
    RouteNodePlan (DAG-complete + no-host-sync). REQUIRES torch — LOUD if absent.

    T>1 exercises per-token routing; the on-card sweep also re-checks T=1 (the
    single-stream decode priority)."""
    try:
        import torch  # noqa: F401
        import moe_route_fold as mr
    except ImportError as e:  # LOUD: routing validation needs torch.
        raise ImportError(
            "[generality_sweep] moe_route_fold requires torch (CPU is fine). Run "
            "with $HOME/.venvs/m3calib/bin/python. Original: "
            f"{type(e).__name__}: {e}") from e
    import torch

    torch.manual_seed(seed)
    out: dict = {}

    def _idx_set_match(a_ids, b_ids):
        return torch.equal(a_ids.sort(dim=-1).values, b_ids.sort(dim=-1).values)

    for t in (T, 1):  # the per-token batch AND the single-stream T=1 case
        logits = torch.randn(t, cfg.n_routed_experts)
        bias = (torch.randn(cfg.n_routed_experts) * 0.1) if case.has_bias else None
        ow, oid = mr.route_oracle(logits, cfg, bias)
        if cfg.scoring == ec.SCORING_SOFTMAX:
            sw, sid = mr._stock_softmax_reference(
                logits, cfg.top_k, cfg.norm_topk_prob, cfg.routed_scaling)
        else:
            sf = "sigmoid"
            sw, sid = mr._stock_grouped_topk_reference(
                logits, cfg.top_k, cfg.norm_topk_prob, cfg.n_group, cfg.topk_group,
                sf, cfg.routed_scaling, bias)
        rn = mr._relnorm(ow, sw)
        idx_ok = _idx_set_match(oid, sid)
        out[f"T{t}"] = dict(weight_relNorm=rn, idx_set_match=bool(idx_ok),
                            pass_=(idx_ok and rn < _ROUTE_WEIGHT_TOL))

    # on-device node plan: build + the two LOUD self-checks (DAG / no-host-sync).
    plan = mr.plan_route_nodes(cfg, has_bias=case.has_bias)
    plan.assert_dag_complete()
    plan.assert_no_host_sync()
    out["plan_nodes"] = len(plan.nodes)
    out["plan_grouped"] = plan.grouped
    out["plan_has_bias"] = plan.has_bias
    out["plan_final_ids"] = plan.final_ids
    out["plan_final_weights"] = plan.final_weights
    out["plan_ok"] = True
    return out


# ================================================================================
#  THE CARD-FREE GATE — run all four drivers for every family, collect, LOUD.
# ================================================================================
def validate(verbose: bool = True, run_routing: bool = True) -> dict:
    """Drive exec_config + shape_contract + mla_decode_oracle + moe_route_fold for
    every family. Returns a per-family results dict; RAISES (LOUD, listing every
    failure across every family) if any gate fails. ``run_routing=False`` skips the
    torch-dependent routing driver (for a torch-less interpreter)."""
    cases = build_family_cases()
    results: dict[str, dict] = {}
    failures: list[str] = []

    for case in cases:
        fam: dict = {"source": case.config_source, "notes": case.notes}

        # (1) ExecConfig
        rr = drive_exec_config(case)
        fam["resolve"] = rr.summary
        fam["resolve_ok"] = rr.ok
        for f in rr.failures:
            failures.append(f"[{case.tag}] resolve: {f}")
        if not rr.ok or rr.cfg is None:
            results[case.tag] = fam
            continue
        cfg = rr.cfg

        # (2) ShapeContract
        try:
            fam["shape"] = drive_shape_contract(cfg)
            fam["shape_ok"] = True
        except Exception as e:  # noqa: BLE001
            fam["shape_ok"] = False
            fam["shape"] = {"error": f"{type(e).__name__}: {e}"}
            failures.append(f"[{case.tag}] shape_contract: {type(e).__name__}: {e}")

        # (3) Attention-decode chain: MLA families -> MLA oracle; Qwen3 (GQA) -> the
        # GQA oracle (its OWN node-chain). One of the two is the family's REAL attn
        # gate; the other SKIPs. (Closes the "Qwen3 attention is structural-only" gap.)
        try:
            mla = drive_mla_chain(case)
            fam["mla"] = mla
            if "skipped" in mla:
                fam["mla_ok"] = True
            else:
                fam["mla_ok"] = mla["pass_exact"] and mla["pass_bf16"]
                if not mla["pass_exact"]:
                    failures.append(
                        f"[{case.tag}] MLA chain exact gate FAIL: "
                        f"flatpa_dense={mla['relNorm_flatpa_vs_dense']:.2e} "
                        f"chain_fp32={mla['relNorm_chain_fp32']:.2e} "
                        f"absorb_id={mla['relNorm_absorb_identity']:.2e} (>= 1e-6).")
                if not mla["pass_bf16"]:
                    failures.append(
                        f"[{case.tag}] MLA chain bf16 gate FAIL: "
                        f"chain_bf16={mla['relNorm_chain_bf16']:.2e} >= {_MLA_BF16_TOL}.")
        except Exception as e:  # noqa: BLE001
            fam["mla_ok"] = False
            fam["mla"] = {"error": f"{type(e).__name__}: {e}"}
            failures.append(f"[{case.tag}] MLA chain: {type(e).__name__}: {e}")

        # (3b) GQA-decode chain (GQA families only — Qwen3). SKIPs for MLA families.
        try:
            gqa = drive_gqa_chain(case, cfg)
            fam["gqa"] = gqa
            if "skipped" in gqa:
                fam["gqa_ok"] = True
            elif "error" in gqa:
                fam["gqa_ok"] = False
                failures.append(f"[{case.tag}] GQA chain: {gqa['error']}.")
            else:
                fam["gqa_ok"] = gqa["pass_exact"] and gqa["pass_bf16"]
                if not gqa["pass_exact"]:
                    failures.append(
                        f"[{case.tag}] GQA chain exact gate FAIL: "
                        f"dense_vs_mat={gqa['relNorm_dense_vs_materialized']:.2e} "
                        f"chain_fp32={gqa['relNorm_chain_fp32']:.2e} (>= 1e-6).")
                if not gqa["pass_bf16"]:
                    failures.append(
                        f"[{case.tag}] GQA chain bf16 gate FAIL: "
                        f"chain_bf16={gqa['relNorm_chain_bf16']:.2e} >= {_MLA_BF16_TOL}.")
        except Exception as e:  # noqa: BLE001
            fam["gqa_ok"] = False
            fam["gqa"] = {"error": f"{type(e).__name__}: {e}"}
            failures.append(f"[{case.tag}] GQA chain: {type(e).__name__}: {e}")

        # (4) MoE route fold + node plan
        if run_routing:
            try:
                rt = drive_moe_route(case, cfg)
                fam["route"] = rt
                fam["route_ok"] = (rt.get("plan_ok", False)
                                   and all(v["pass_"] for k, v in rt.items()
                                           if k.startswith("T")))
                for k, v in rt.items():
                    if k.startswith("T") and not v["pass_"]:
                        failures.append(
                            f"[{case.tag}] route {k} FAIL: "
                            f"relNorm={v['weight_relNorm']:.2e} "
                            f"idx_match={v['idx_set_match']}.")
            except Exception as e:  # noqa: BLE001
                fam["route_ok"] = False
                fam["route"] = {"error": f"{type(e).__name__}: {e}"}
                failures.append(f"[{case.tag}] route: {type(e).__name__}: {e}")
        else:
            fam["route_ok"] = None
            fam["route"] = {"skipped": "run_routing=False (torch-less interpreter)"}

        results[case.tag] = fam

    if verbose:
        _print_report(results, failures)

    if failures:
        raise RuntimeError(
            "[generality_sweep] GENERALITY GATE FAILED:\n  - "
            + "\n  - ".join(failures))
    return results


def _print_report(results: dict, failures: list[str]) -> None:
    print("=" * 92)
    print("MMEL 4-FAMILY GENERALITY GATE (card-free) — exec_config + shape_contract "
          "+ MLA chain + route")
    print("=" * 92)
    for tag, fam in results.items():
        r = fam.get("resolve", {})
        print(f"\n### {tag}   [{fam['source']}]")
        print(f"    {fam['notes']}")
        if not fam.get("resolve_ok"):
            print(f"    resolve: FAIL — {r}")
            continue
        print(f"    resolve : family={r['family']} attn={r['attn']} "
              f"q/kv_heads={r['num_q_heads']}/{r['num_kv_heads']} "
              f"experts={r['n_routed_experts']} top_k={r['top_k']} "
              f"shared={r['n_shared']}")
        print(f"              scoring={r['scoring']} topk_method={r['topk_method']} "
              f"group={r['n_group']}/{r['topk_group']} scale={r['routed_scaling']} "
              f"quant={r['expert_quant']} dsa={r['has_dsa']} mtp={r['has_mtp']}")
        print(f"              layers: dense={r['n_dense_layers']} "
              f"moe={r['n_moe_layers']}"
              + (f"  DSA[topk={r.get('dsa_index_topk')} "
                 f"n_heads={r.get('dsa_index_n_heads')} "
                 f"head_dim={r.get('dsa_index_head_dim')}]" if r.get("has_dsa") else ""))
        sh = fam.get("shape", {})
        if fam.get("shape_ok"):
            w = sh.get("widths", {})
            band = w.get(1900, {})
            band2 = w.get(2000, {})
            print(f"    shape   : buckets={sh.get('registered_buckets')} "
                  f"off_grid_raises={sh.get('off_grid_raises')}"
                  + (f"  | seq1900 -> key_pad={band.get('key_pad_len')} "
                     f"kk={band.get('topk_width')} sparse={band.get('sparse_kv_pad')}"
                     f" ; seq2000 -> key_pad={band2.get('key_pad_len')} "
                     f"sparse={band2.get('sparse_kv_pad')}" if sh.get("has_dsa")
                     else "  (non-DSA: widths None, inert)"))
        else:
            print(f"    shape   : FAIL — {sh}")
        ml = fam.get("mla", {})
        if "skipped" in ml:
            print(f"    MLA     : SKIP ({ml['skipped']})")
        elif fam.get("mla_ok"):
            print(f"    MLA     : flatpa==dense={ml['relNorm_flatpa_vs_dense']:.2e} "
                  f"chain_fp32={ml['relNorm_chain_fp32']:.2e} "
                  f"chain_bf16={ml['relNorm_chain_bf16']:.2e} "
                  f"absorb_id={ml['relNorm_absorb_identity']:.2e}")
        else:
            print(f"    MLA     : FAIL — {ml}")
        gq = fam.get("gqa", {})
        if "skipped" in gq:
            pass  # MLA family: GQA chain N/A, MLA line above is the attn gate.
        elif "error" in gq:
            print(f"    GQA     : FAIL — {gq['error']}")
        elif fam.get("gqa_ok"):
            print(f"    GQA     : dense==mat={gq['relNorm_dense_vs_materialized']:.2e} "
                  f"chain_fp32={gq['relNorm_chain_fp32']:.2e} "
                  f"chain_bf16={gq['relNorm_chain_bf16']:.2e}  "
                  f"(the 4th-family attn gate — replaces MLA SKIP)")
        elif gq:
            print(f"    GQA     : FAIL — {gq}")
        rt = fam.get("route", {})
        if "skipped" in rt:
            print(f"    route   : SKIP ({rt['skipped']})")
        elif fam.get("route_ok"):
            t1 = rt.get("T1", {})
            t17 = rt.get("T17", {})
            print(f"    route   : nodes={rt['plan_nodes']} grouped={rt['plan_grouped']} "
                  f"bias={rt['plan_has_bias']} | T1 relNorm={t1.get('weight_relNorm'):.2e} "
                  f"idx_ok={t1.get('idx_set_match')} ; T17 relNorm="
                  f"{t17.get('weight_relNorm'):.2e} idx_ok={t17.get('idx_set_match')}")
        else:
            print(f"    route   : FAIL — {rt}")
    print("\n" + "-" * 92)
    if failures:
        print(f"GATE FAIL: {len(failures)} failure(s).")
    else:
        print("GATE PASS: all families resolve clean; node-plans consistent; "
              "MLA chains within tol.")
    print("-" * 92)


# ================================================================================
#  THE ON-CARD MEGAKERNEL SWEEP — designed + emitted here, RUN elsewhere (no card).
# ================================================================================
@dataclass(frozen=True)
class OnCardStep:
    """One queued on-card validation step. ``cmd`` is the exact shell the operator
    runs once a card is free; ``gate`` is the pass criterion; ``why`` ties it to the
    card-free result it promotes to silicon."""
    order: int
    family: str
    name: str
    cmd: str
    gate: str
    why: str
    blocked_by: str = ""


def plan_on_card_sweep(results: Optional[dict] = None) -> list[OnCardStep]:
    """Emit the ordered on-card megakernel sweep, per family. Card-free: this only
    BUILDS the step list (the operator runs it on the box). The sequence is the
    per-family analogue of the GLM-only RUN_CHAIN — it promotes each card-free gate
    above to a SILICON A/B against the live serve path.

    Ordering rationale (memory: gaudi-kernel-affinity-deadlock — serial on-card, no
    rapid container churn; gaudi-fabric-defect-rma — test at TRUE idle):
      0. GLM-5.2 re-confirm (the proven baseline — proves the harness + box are sane)
      1. per MLA family: the MLA-decode megakernel A/B vs flat_pa_mla on real weights
      2. per family: the route-fold node-plan A/B vs stock grouped_topk/softmax
      3. per DSA family: the shape-contract warmup grid drives the live indexer
         (the bucket-40/77 / pow2-kk class) with NO off-grid death
      4. per family: an end-to-end short decode coherence run (needle + relNorm vs
         the stock vLLM serve of the same checkpoint)
    """
    steps: list[OnCardStep] = []
    n = 0
    PY = "HPU_DSA_READY=1 $HOME/.venvs/hf/bin/python"  # the on-card venv
    MMEL = "$HOME/AI/mmel"

    # 0) sanity: re-run THIS card-free gate on the box's interpreter first.
    n += 1
    steps.append(OnCardStep(
        order=n, family="ALL", name="card-free gate re-run on box",
        cmd=f"$HOME/.venvs/m3calib/bin/python {MMEL}/generality_sweep.py",
        gate="exit 0; all families resolve + node-plans consistent.",
        why="confirms the harness itself is green on the box before any device op."))

    # 1) GLM-5.2 baseline re-confirm on device (the proven reference path).
    n += 1
    steps.append(OnCardStep(
        order=n, family="GLM-5.2", name="MLA-decode megakernel A/B (baseline)",
        cmd=f"{PY} {MMEL}/capture_mla_island.py --model "
            f"/mnt/fastmodels/GLM-5.2-int4-experts-AutoRound --ab-vs flat_pa_mla "
            f"--seqlens 128,1024,2000,4096",
        gate="relNorm(fused vs flat_pa_mla) < 1e-2 on real GLM weights, every seqlen.",
        why="re-proves the silicon baseline so a per-family regression is unambiguous."))

    # per-family device steps. Drive the family list from the cases so this stays in
    # lockstep with build_family_cases (no hardcoded family list to drift).
    cases = build_family_cases()
    for case in cases:
        tag = case.tag
        # the on-card model path: real checkpoints exist for GLM/Qwen3/Kimi; the
        # DeepSeek variants are synthetic -> their on-card step is a TINY-WEIGHT
        # random-init structural run (shapes/recipes only, no real coherence).
        src = case.config_source
        real = src.startswith("real:")
        model_arg = (src.split("real:", 1)[1] if real
                     else f"--synthetic-config {tag} --tiny-random-weights")
        model_flag = f"--model {model_arg}" if real else model_arg

        if case.is_mla and tag != "GLM-5.2":
            n += 1
            steps.append(OnCardStep(
                order=n, family=tag, name="MLA-decode megakernel A/B",
                cmd=f"{PY} {MMEL}/capture_mla_island.py {model_flag} "
                    f"--ab-vs flat_pa_mla --seqlens 128,1024,2000,4096",
                gate=("relNorm < 1e-2 vs flat_pa_mla" if real else
                      "shapes/recipes mint without SIF death; relNorm vs CPU oracle "
                      "< 1e-2 (tiny random weights — structural, not coherence)"),
                why=f"promotes the card-free MLA chain gate for {tag} to silicon "
                    f"(absorb/rope/V-up node-chain on device).",
                blocked_by="" if real else "no real DeepSeek checkpoint on box"))

        # GQA-decode megakernel A/B (the GQA family only — Qwen3). This is the 4th
        # family's ATTENTION island, the one that closes the "Qwen3 attention is
        # structural-only" gap. It is its OWN kernel (norm + NeoX rope + repeat_kv SDPA),
        # NOT the MLA absorb path — gated against gqa_decode_oracle, NOT flat_pa_mla.
        # BLOCKED until the fused gqa_decode .so is built (the follow-on kernel; the CPU
        # oracle comparand + capture harness are READY — capture_gqa_island.py --self-test).
        if (not case.is_mla) and case.gqa_dims is not None:
            n += 1
            steps.append(OnCardStep(
                order=n, family=tag, name="GQA-decode megakernel A/B",
                cmd=f"{PY} {MMEL}/capture_gqa_island.py --N 32 --Nkv 4 --Dh 128 "
                    f"--B 1 --S 128 --interleave 0 --theta 1e6",
                gate="relNorm(fused gqa_decode vs gqa_decode_oracle) < 1e-2 on Qwen3 "
                     "dims (norm+NeoX-rope+repeat_kv-SDPA node-chain).",
                why=f"the 4th-family attention proof for {tag}: GQA decode on device == "
                    f"the byte-faithful CPU oracle. CARD-FREE comparand already green "
                    f"(capture_gqa_island.py --self-test).",
                blocked_by="fused gqa_decode kernel .so not built (follow-on; "
                           "CPU oracle + harness READY)"))

        # route-fold node-plan A/B (every family).
        n += 1
        scoring = "softmax" if not case.has_bias and not case.is_mla else "grouped_topk"
        steps.append(OnCardStep(
            order=n, family=tag, name="route-fold node-plan A/B",
            cmd=f"{PY} {MMEL}/capture_routed_island.py {model_flag} "
                f"--ab-vs {scoring} --tokens 1,17",
            gate=("top-k INDEX SET exact + weight relNorm < 1e-2 vs stock "
                  f"{scoring}; no .item()/host-sync in the emitted recipe."),
            why=f"promotes the card-free route oracle+plan for {tag} (the "
                f"{'grouped ' if case.raw_cfg.get('n_group',1)>1 else ''}"
                f"{'softmax' if not case.has_bias and not case.is_mla else 'sigmoid/noaux_tc'} "
                f"route) to a device A/B.",
            blocked_by="" if real else "synthetic config — structural only"))

    # 3) DSA shape-contract warmup-grid live drive (DSA families only).
    for case in cases:
        try:
            cfg = ec.ExecConfig.from_hf(case.raw_cfg)
        except Exception:  # noqa: BLE001
            continue
        if not cfg.has_dsa:
            continue
        real = case.config_source.startswith("real:")
        model_arg = (case.config_source.split("real:", 1)[1] if real
                     else f"--synthetic-config {case.tag} --tiny-random-weights")
        model_flag = f"--model {model_arg}" if real else model_arg
        n += 1
        steps.append(OnCardStep(
            order=n, family=case.tag, name="DSA indexer warmup-grid drive",
            cmd=f"{PY} {MMEL}/capture_mla_island.py {model_flag} --dsa "
                f"--warmup-grid 128,1024,1900,2000,4096,8192 "
                f"--probe-offgrid 1234",
            gate=("every registered bucket mints a recipe; the off-grid 1234 step is "
                  "REFUSED at the shape-contract gate (no [SHAPE AGNOSTIC]/synStatus-26 "
                  "worker death); pow2-kk holds for the seq<index_topk band."),
            why=f"promotes the card-free ShapeContract gate for {case.tag} — the "
                f"bucket-40/77 / pow2-kk crash class — to a live indexer drive.",
            blocked_by="" if real else "synthetic DSA config — recipe-mint only"))

    # 4) end-to-end short-decode coherence (real checkpoints only).
    for case in cases:
        if not case.config_source.startswith("real:"):
            continue
        model = case.config_source.split("real:", 1)[1].rsplit("/config.json", 1)[0]
        n += 1
        steps.append(OnCardStep(
            order=n, family=case.tag, name="end-to-end short-decode coherence",
            cmd=f"{PY} -m mmel.run_chain --model {model} --max-new 64 "
                f"--needle --ab-vs stock_vllm",
            gate=("coherent output; needle recall == the stock-vLLM control on the "
                  "same checkpoint; per-token relNorm within the bf16 band."),
            why=f"the final generality proof for {case.tag}: the WHOLE fused engine "
                f"serves this family coherently, matching stock vLLM."))

    return steps


def print_on_card_sweep(results: Optional[dict] = None) -> None:
    steps = plan_on_card_sweep(results)
    print("\n" + "=" * 92)
    print("QUEUED ON-CARD MEGAKERNEL SWEEP (per family) — run SERIAL at true idle")
    print("  (memory: gaudi-kernel-affinity-deadlock — no rapid container churn; "
          "gaudi-fabric-defect-rma — idle only)")
    print("=" * 92)
    for s in steps:
        blk = f"  [BLOCKED: {s.blocked_by}]" if s.blocked_by else ""
        print(f"\n[{s.order:02d}] ({s.family}) {s.name}{blk}")
        print(f"     cmd : {s.cmd}")
        print(f"     gate: {s.gate}")
        print(f"     why : {s.why}")
    print("\n" + "-" * 92)
    print(f"{len(steps)} steps queued. Run in order; STOP on the first gate miss "
          "(a family regression must not be masked by a later step).")
    print("-" * 92)


if __name__ == "__main__":
    # Card-free: run the full generality gate, then emit the on-card sweep.
    run_routing = "--no-routing" not in sys.argv
    res = validate(verbose=True, run_routing=run_routing)
    print_on_card_sweep(res)
    print("\nALL CARD-FREE GENERALITY GATES PASSED.")
