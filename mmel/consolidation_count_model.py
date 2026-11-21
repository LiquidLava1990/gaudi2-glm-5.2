#!/usr/bin/env python3
"""consolidation_count_model.py -- CARD-FREE payoff/count model for wiring the
BUILT-but-unengaged MLA-decode megakernel into the W4A8 concurrency champion.

WHAT THIS IS (and is NOT)
-------------------------
The C40 decode profile (mmel/C40_TAIL_PROFILE.md, MEASURED on-box 2026-06-26 at
c32 on the W4A8 champion `glm52-autoroute-w4a8`) found the batched-decode wall is
HOST LAUNCH/SYNC FRAGMENTATION, not device compute (AIP 15-18%, power ~idle). Per
*forward* it counted:

    invocations  = 152,383   (mostly tiny fused_kernel_* TPC elementwise)
    distinct     =  10,864   (unique device-kernel signatures)
    recipes      =   1,397   (glm_decode_prof_ops.json getRecipeDebugInfo=1396.8/fwd)
    sync         =     497   (device-trace synchronizeEvent/fwd; the kineto
                              synchronizeEvent COUNT is 1003.4/fwd -- a 2nd view)
    (GEMM=10,584, MoE/gather=3,160, collective=3,125, sampler=1 -- of invocations)

This module is a STRUCTURAL model of how those four host-orchestration counts move
as we progressively consolidate the forward:

    Stage 0  champion baseline  -- W4A8 MoE is ALREADY one monolithic int4->fp8 op
                                   (host-consolidated); the MLA decode-attention is
                                   still the fragmented absorb->gather->blockflash-
                                   SDPA->V-up chain.  == the C40 census.
    Stage 1  +MLA megakernel    -- HPU_MLA_MEGAKERNEL=1 collapses the per-layer MLA
                                   compute chain {absorb, paged-gather, SDPA, V-up}
                                   into ONE fused op (hpu_moe_ext/mla_megakernel_patch.py).
                                   Removes the block-online-softmax fragmentation.
    Stage 2  +C/D glue fused    -- the residual elementwise glue between blocks
                                   (norms, RoPE, casts/residual, MoE combine) folds
                                   into the neighbouring megakernels -> the bulk of
                                   the tiny-TPC distinct/recipe proliferation goes.

HONEST PAYOFF (the point of the model): the counts below show distinct/recipes/sync
collapsing ~85-90%, BUT *invocations* (the device GEMM + int4 dequant launches, ~105k
of which live inside the already-monolithic MoE op) barely move -- they are the FLOOR.
So the wall-clock payoff of wiring the MLA megakernel is SMALL (~3-8%), NOT 1.2-1.4x:
at c32 the batched step is ~220-420 ms with the device meaningfully busy, and the MLA
inter-kernel gap this removes is only ~14 ms of it. The count collapse is real; the
time it buys is bounded by Amdahl against a busy device. This model is the artifact the
builder iterates against BEFORE card time; the actual .so engage + the % step
measurement on the champion are card-only.

COLLAPSE SEMANTICS
------------------
Consolidation attacks HOST ORCHESTRATION (distinct signatures, compiled recipes, host
syncs), which the profile named as the wall ("the device can't run ahead ... every
process samples in a brief sync-wait"). It does NOT remove device compute. So each
named kernel-group carries a *per-metric* collapse stage: a group's distinct/recipe/
sync contribution folds when the forward is consolidated past its stage, while its
device INVOCATIONS (the matmuls/dequant) are mostly FLOOR (cv=0) and survive. The MLA
compute groups (collapse stage 1) are REPLACED by one fused MLA op/layer; the glue
groups (collapse stage 2) are ABSORBED into the neighbouring megakernels.

DISCIPLINE: pure python (stdlib only), deterministic, LOUD asserts, docstrings citing
the on-card fact each number maps to. Card-free.  Run:  python consolidation_count_model.py --validate
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass


# =============================================================================
#  GLM-5.2 geometry -- /mnt/fastmodels/GLM-5.2-int4-experts-AutoRound/config.json
#  (num_hidden_layers 78, first_k_dense_replace 3 -> 3 dense + 75 MoE;
#   n_routed_experts 256 / num_experts_per_tok 8 / +1 shared; TP=8 -> 32 local
#   routed experts/rank; H 6144, moe_intermediate_size 2048, intermediate_size
#   12288 (dense); 64 heads, kv_lora 512, qk_nope 192, qk_rope 64, v 256;
#   index_n_heads 32, index_head_dim 128, index_topk 2048; 21 "full" indexer
#   layers / 57 "shared" per indexer_types).
# =============================================================================
@dataclass(frozen=True)
class Geom:
    n_layers: int = 78
    n_dense: int = 3
    n_moe: int = 75
    n_full_indexer: int = 21      # "full" indexer_types entries (rest share)
    n_experts_local: int = 32     # 256 routed / TP8
    top_k: int = 8
    n_shared: int = 1
    tp: int = 8
    H: int = 6144
    moe_I: int = 2048
    dense_I: int = 12288
    n_heads: int = 64
    kv_lora: int = 512
    qk_nope: int = 192
    qk_rope: int = 64
    v_head: int = 256
    index_heads: int = 32
    index_dim: int = 128
    index_topk: int = 2048
    vocab: int = 154880

    def __post_init__(self):
        if self.n_dense + self.n_moe != self.n_layers:
            raise ValueError(f"[count-model] {self.n_dense}+{self.n_moe} != {self.n_layers} layers")


GLM52 = Geom()

# The measured C40 census (the Stage-0 anchor the model must reproduce).
CENSUS = {
    "invocations": 152_383,   # C40_TAIL_PROFILE.md
    "distinct":     10_864,   # C40_TAIL_PROFILE.md / memory glm52-kernel-fragmentation-wall
    "recipes":       1_397,   # glm_decode_prof_ops.json getRecipeDebugInfo = 1396.8/fwd
    "sync":            497,   # C40_TAIL_PROFILE.md synchronizeEvent (device trace)
}
# Stage-0 must land within this fraction of every census number to claim "reproduces".
_STAGE0_TOL = 0.06


# =============================================================================
#  KERNEL-GROUP TABLE.  One row per named op-group in the decode forward.
#  Fields:
#    name        : the op-group (the task's MLA + MoE group enumeration)
#    n           : number of layer-instances it runs in (geom-derived)
#    d,r,s,v     : per-instance contribution to distinct / recipes / sync / invocations
#    cd,cr,cs,cv : the STAGE at which each metric folds.  0 = NEVER (device/
#                  orchestration FLOOR -- survives all stages); 1 = MLA megakernel;
#                  2 = C/D glue fusion.  A metric contributes until `stage >=
#                  c<metric>` (for c in {1,2}), then 0 (folded into a megakernel).
#
#  The per-instance d/r/s are MODELLED host-orchestration counts calibrated so the
#  Stage-0 sum reproduces the measured census (we do NOT have a measured per-group
#  device breakdown -- only the totals -- so the split is a calibrated structural
#  model, stated honestly).  The v (device invocations) are dominated by the int4
#  expert dequant and are FLOOR (cv=0): that is the model's load-bearing honesty.
# =============================================================================
@dataclass(frozen=True)
class Grp:
    name: str
    n: int
    d: int
    r: int
    s: int
    v: int
    cd: int
    cr: int
    cs: int
    cv: int


def _groups(g: Geom) -> list[Grp]:
    L, Lm, Lf = g.n_layers, g.n_moe, g.n_full_indexer

    return [
        # ------------------------------------------------------------------ #
        #  MLA ATTENTION -- FLOOR compute (projections / cache write / indexer).
        #  GEMMs and the data-dependent indexer top-k: device work that stays.
        # ------------------------------------------------------------------ #
        # input_norm  (RMSNorm before attention) -- glue, folds at stage 2.
        Grp("attn.input_norm",      L,  8, 1, 0,  8,  2, 2, 2, 2),
        # q_a_proj / q_b_proj / kv_a_proj_with_mqa + latent_cache_k write (GEMMs+scatter).
        Grp("attn.q_a/q_b/kv_a_proj",L, 4, 2, 0, 14,  0, 0, 2, 0),
        Grp("attn.q_a_layernorm",   L,  4, 1, 0,  6,  2, 2, 2, 2),
        Grp("attn.kv_a_layernorm",  L,  4, 1, 0,  6,  2, 2, 2, 2),
        # DSA indexer: heavy compute on the 21 "full" layers (wk/wq_b/k_norm/
        # weights_proj + index score GEMM) ...
        Grp("attn.dsa_indexer_full",Lf, 8, 3, 1, 55,  0, 0, 2, 0),
        # ... + the index top-k(2048) select+gather on ALL layers (data-dependent
        # -> a real sync at stage 0; folds into the consolidated layer at stage 2).
        Grp("attn.dsa_index_topk",  L,  3, 1, 1, 22,  2, 2, 2, 0),
        Grp("attn.rope",            L,  8, 0, 0, 14,  2, 2, 2, 2),

        # ------------------------------------------------------------------ #
        #  MLA ATTENTION -- the FRAGMENTED decode chain (collapse stage 1).
        #  This is exactly what mla_megakernel_patch replaces: absorb (bmm
        #  q_nope@W_UK_T) -> paged gather (index_select blocks) -> block-online
        #  flat_pa_mla SDPA -> V-up (bmm @ W_UV).  The SDPA block-flash is the
        #  fragmentation monster (per-block-count fusion-pattern proliferation).
        # ------------------------------------------------------------------ #
        Grp("mla.absorb_bmm",       L,  3, 1, 0, 10,  1, 1, 1, 1),
        Grp("mla.paged_gather",     L,  3, 1, 1, 14,  1, 1, 1, 1),
        Grp("mla.sdpa_blockflash",  L, 46, 2, 1, 95,  1, 1, 1, 1),
        Grp("mla.v_up_bmm",         L,  3, 1, 0, 10,  1, 1, 1, 1),
        # o_proj GEMM + its TP all-reduce (collective, in-graph but a launch).
        Grp("attn.o_proj",          L,  3, 1, 0, 18,  0, 0, 2, 0),
        Grp("attn.post_norm",       L,  8, 1, 0,  8,  2, 2, 2, 2),

        # ------------------------------------------------------------------ #
        #  MoE BLOCK (75 layers).  The expert dequant+GEMM is the W4A8 monolithic
        #  op -- ALREADY host-consolidated (low distinct/recipe/sync) but the int4
        #  dequant elementwise + 32-expert GEMMs are the dominant INVOCATION FLOOR.
        # ------------------------------------------------------------------ #
        # router: gate GEMM + sigmoid score + top-8 select (data-dependent sync).
        Grp("moe.router_topk",      Lm, 4, 1, 1, 22,  2, 2, 2, 0),
        # the monolithic int4->fp8 expert op: 32 experts x (dequant W13/W2 + 2 GEMMs).
        Grp("moe.expert_dequant_gemm",Lm,8,1, 1,1653, 0, 0, 2, 0),
        Grp("moe.shared_expert",    Lm, 3, 1, 0, 14,  0, 0, 2, 0),
        # combine (weighted scatter-add of the K routed outputs) -- glue.
        Grp("moe.combine",          Lm,10, 1, 0, 30,  2, 2, 2, 2),
        # per-layer cast / residual-add elementwise glue (both attn + MoE residuals).
        Grp("layer.cast_residual",  L, 14, 0, 0, 20,  2, 2, 2, 2),
        # per-layer TP all-reduce launches (attn o_proj + MoE) -- in-graph collective.
        Grp("layer.collective",     L,  2, 0, 0, 40,  0, 0, 2, 0),
        # the ONE irreducible per-layer boundary handoff sync (stays until a full-
        # forward single-graph capture, which Stage 2 is NOT) -> the 78-sync floor.
        Grp("layer.boundary_sync",  L,  0, 0, 1,  0,  0, 0, 0, 0),

        # ------------------------------------------------------------------ #
        #  DENSE MLP (first 3 layers) + GLOBAL ops.
        # ------------------------------------------------------------------ #
        Grp("dense.mlp",            g.n_dense, 4, 2, 1, 30, 0, 0, 2, 0),
        Grp("global.embed",         1,  1, 1, 0,  1,  0, 0, 0, 0),
        Grp("global.final_norm",    1,  2, 1, 0,  4,  2, 2, 2, 2),
        Grp("global.lm_head",       1,  2, 2, 2,  4,  0, 0, 0, 0),  # GEMM + TP all-gather
        Grp("global.sampler",       1,  1, 1, 1,  1,  0, 0, 0, 0),  # argmax (greedy)
    ]


# The fused MLA megakernel residual: when stage>=1, the four mla.* compute groups
# above are replaced by ONE fused op per layer (absorb+gather+dense-SDPA+V-up done
# SRAM-resident, the block-flash fragmentation gone).  Small, defragmented.
def _mla_megakernel_residual(g: Geom) -> Grp:
    # active only at stage>=1 (handled in forward_kernel_count); per layer:
    # d=1 (one op signature), r=1 (one recipe), s=0 (no host sync inside), v=22
    # (1 dense SDPA + 2 bmm + 1 gather << the 10+14+95+10 it replaces).
    return Grp("mla.MEGAKERNEL[fused]", g.n_layers, 1, 1, 0, 22, 0, 0, 0, 0)


_METRICS = ("distinct", "recipes", "sync", "invocations")


def forward_kernel_count(stage: int, geom: Geom = GLM52) -> dict:
    """Return {distinct, recipes, sync, invocations} for the decode FORWARD at a
    consolidation `stage` (0/1/2).

    stage 0 = champion baseline (W4A8 MoE monolithic, MLA fragmented) == C40 census
    stage 1 = + MLA megakernel wired (HPU_MLA_MEGAKERNEL=1)
    stage 2 = + C/D glue fused (norms/rope/cast/residual/combine absorbed)

    A group's metric contributes until `stage >= c<metric>` (then it has folded into
    a megakernel).  At stage>=1 the collapsed MLA compute chain is replaced by the
    single fused MLA op residual.
    """
    if stage not in (0, 1, 2):
        raise ValueError(f"[count-model] stage must be 0/1/2, got {stage!r}")
    tot = {m: 0 for m in _METRICS}
    cmap = {"distinct": "cd", "recipes": "cr", "sync": "cs", "invocations": "cv"}
    pmap = {"distinct": "d", "recipes": "r", "sync": "s", "invocations": "v"}

    for grp in _groups(geom):
        for m in _METRICS:
            c = getattr(grp, cmap[m])
            # c == 0 means NEVER folds (device/orchestration FLOOR); c in {1,2}
            # folds once the forward is consolidated past that stage.
            if c and stage >= c:
                continue
            tot[m] += grp.n * getattr(grp, pmap[m])

    if stage >= 1:                  # the MLA chain is now one fused op/layer
        mk = _mla_megakernel_residual(geom)
        for m in _METRICS:
            tot[m] += mk.n * getattr(mk, pmap[m])

    return tot


# =============================================================================
#  VALIDATION GATES.
# =============================================================================
def _fmt(d: dict) -> str:
    return ("distinct=%6d  recipes=%5d  sync=%4d  invocations=%7d"
            % (d["distinct"], d["recipes"], d["sync"], d["invocations"]))


def validate(geom: Geom = GLM52, verbose: bool = True) -> bool:
    s0 = forward_kernel_count(0, geom)
    s1 = forward_kernel_count(1, geom)
    s2 = forward_kernel_count(2, geom)
    failures: list[str] = []

    # ---- GATE 1: Stage 0 reproduces the measured C40 census. ----
    # Hard requirement (task): recipes in the champion band [700, 1397].
    if not (700 <= s0["recipes"] <= 1397):
        failures.append(f"Stage0 recipes {s0['recipes']} NOT in champion band [700,1397] "
                        f"(json getRecipeDebugInfo anchor = 1397).")
    # Full census reproduction (all four within tolerance) -- the calibration anchor.
    for m in _METRICS:
        rel = abs(s0[m] - CENSUS[m]) / CENSUS[m]
        if rel > _STAGE0_TOL:
            failures.append(f"Stage0 {m}={s0[m]} != census {CENSUS[m]} (rel {rel:.1%} > "
                            f"{_STAGE0_TOL:.0%}) -- model not calibrated to C40.")

    # ---- GATE 2: strict MONOTONE decrease Stage0 > Stage1 > Stage2, every metric. ----
    for m in _METRICS:
        if not (s0[m] > s1[m] > s2[m]):
            failures.append(f"{m} NOT strictly monotone decreasing: "
                            f"S0={s0[m]} S1={s1[m]} S2={s2[m]}.")

    # ---- GATE 3: Stage 2 lands the memory target (10,864 -> low-1000s distinct; ----
    #              ~78-150 sync = roughly one boundary handoff per layer).
    if not (1000 <= s2["distinct"] <= 3000):
        failures.append(f"Stage2 distinct {s2['distinct']} NOT in low-thousands [1000,3000] "
                        f"(memory target: 10,864 -> low-1000s).")
    if not (geom.n_layers <= s2["sync"] <= 150):
        failures.append(f"Stage2 sync {s2['sync']} NOT in [{geom.n_layers},150] "
                        f"(~one per-layer boundary handoff -> {geom.n_layers}).")

    # ---- GATE 4: invocations are the FLOOR -- they must NOT collapse like the ----
    #              orchestration metrics (the honesty check: device work stays, so
    #              the wall-clock payoff is small).  Stage2 invocations must retain
    #              >=70% of Stage0 while distinct retains <=25%.
    inv_retained = s2["invocations"] / s0["invocations"]
    dist_retained = s2["distinct"] / s0["distinct"]
    if inv_retained < 0.70:
        failures.append(f"Stage2 invocations retained {inv_retained:.0%} < 70% -- the model "
                        f"is wrongly collapsing DEVICE work (it should be the floor).")
    if dist_retained > 0.25:
        failures.append(f"Stage2 distinct retained {dist_retained:.0%} > 25% -- orchestration "
                        f"is not collapsing enough.")

    if verbose:
        print("=" * 92)
        print("MLA-megakernel consolidation COUNT MODEL  (GLM-5.2 decode forward, 78 layers, TP=8)")
        print("  basis: C40_TAIL_PROFILE.md (c32 W4A8 champion) + glm_decode_prof_ops.json")
        print("=" * 92)
        print("  %-34s %s" % ("STAGE", _fmt({k: CENSUS[k] for k in _METRICS})))
        print("  %-34s %s" % ("[C40 census, measured]",
                              _fmt({k: CENSUS[k] for k in _METRICS})))
        print("  " + "-" * 88)
        print("  %-34s %s" % ("0  champion (W4A8 mono, MLA frag)", _fmt(s0)))
        print("  %-34s %s" % ("1  + MLA megakernel wired", _fmt(s1)))
        print("  %-34s %s" % ("2  + C/D glue fused", _fmt(s2)))
        print("  " + "-" * 88)
        # per-metric reduction factors
        red = lambda a, b: ("%.2fx" % (a / b)) if b else "inf"
        print("  reduction S0->S2:  distinct %-7s recipes %-7s sync %-7s invocations %-7s"
              % (red(s0["distinct"], s2["distinct"]), red(s0["recipes"], s2["recipes"]),
                 red(s0["sync"], s2["sync"]), red(s0["invocations"], s2["invocations"])))
        print("  Stage0 vs census:  " + "  ".join(
            "%s %+.1f%%" % (m, 100 * (s0[m] - CENSUS[m]) / CENSUS[m]) for m in _METRICS))
        _exp = next(g for g in _groups(geom) if g.name == "moe.expert_dequant_gemm")
        print("  honesty: invocations retain %.0f%% (device GEMM+int4-dequant FLOOR, ~%dk of it"
              % (100 * inv_retained, _exp.n * _exp.v // 1000))
        print("           inside the already-monolithic MoE op) while distinct drops to %.0f%%."
              % (100 * dist_retained))
        print("           => the MLA-megakernel wall-clock payoff is SMALL (~3-8%), bounded by")
        print("           Amdahl vs a busy device: it removes a ~14ms inter-kernel gap from a")
        print("           ~220-420ms c32 step.  The count collapse is real; the time is not 1.2-1.4x.")
        print("  " + "-" * 88)

    if failures:
        if verbose:
            print("  GATE FAILURES:")
            for f in failures:
                print("    - " + f)
            print("=" * 92)
        return False
    if verbose:
        print("  ALL GATES PASS: Stage0==census, monotone S0>S1>S2, Stage2 low-1000s distinct /")
        print("                  %d-150 sync, invocations are the floor." % geom.n_layers)
        print("=" * 92)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validate", action="store_true", help="run all card-free gates + print table")
    a = ap.parse_args()
    if not a.validate:
        ap.print_help()
        return 0
    return 0 if validate() else 1


if __name__ == "__main__":
    sys.exit(main())
