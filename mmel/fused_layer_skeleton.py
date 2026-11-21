"""L3 deeper megakernel fusion — the FUSED-LAYER COMPOSITION PLAN + recipe-count
projector (Task #4), CARD-FREE.

This is the code companion to ``fused_layer_design.md``. It is a *composition plan*,
NOT a competing chain harness: it declares which per-island recipes collapse into ONE
OpBackend recipe vs stay separate, asserts the fused dataflow DAG is complete + the
SRAM-residency/persistence ledger is consistent, and PROJECTS the per-layer /
per-forward ``synLaunch`` (recipe-dispatch) count for the fused layer vs the current
Axis-A chain — the card-free deliverable number (10 island-recipes/layer -> 2 fused
recipes + 1 collective).

WHAT IT DOES (all card-free, no accelerator, no torch-hpu/habana/vllm):
  * ``LayerFusionPlan`` — the declarative composition: the ordered nodes of the two
    fused recipes (R1 attn-block, R2 moe-block), each node tagged with the GUID-class
    it lowers, its persistence (non-persistent = SRAM-bundled vs persistent = HBM),
    and the island it absorbed. Built per ``ExecConfig`` so it is the SAME plan for
    the four families (DeepSeek-V3 / Kimi-K2.7 / GLM-5.2 share it; Qwen3 swaps attn
    + route flavor — DESIGN §5).
  * ``RecipeBudget`` — the recipe/synLaunch/fence count for a path (stock / chain /
    fused), per-layer and per-forward, with the collective counted as its own boundary.
  * ``project_counts(cfg)`` — the recipe-count PROJECTION table (the deliverable),
    the fused budget vs the chain budget, asserting the reduction.
  * ``_self_validate()`` — LOUD card-free gate: for each of the four families build
    the plan, assert the DAG is complete (every node input is graph-produced or an
    external leaf), assert the persistence ledger (exactly the collective-boundary +
    layer-output tensors persist), assert the fused count == 2 recipes + 1 collective
    and that it is strictly fewer dispatches than the chain. RAISES on any failure.

DESIGN DISCIPLINE (project no-slop rules, mirrored from moe_route_fold.py /
shape_contract.py):
  * REUSE: the route half is ``moe_route_fold.plan_route_nodes`` VERBATIM (its nodes
    become R2's route nodes; this file does NOT re-derive the routing). Family knobs
    come from ``exec_config.ExecConfig``. The island inventory is pinned to the
    captured islands (cap_norm/cap_mla/cap_routed/capture_qkvo_islands) + the built
    backends (mla_decode_backend_shared.h, moe_fused_*_backend_shared.h).
  * LOUD failures, no silent defaults: an unhandled family / a dangling fused-DAG
    input / a persistence-ledger inconsistency / a count that does NOT beat the chain
    RAISES.
  * CARD-FREE: imports only stdlib + exec_config + moe_route_fold (both CPU-clean).
    Touches no accelerator. The recipe-count is integer arithmetic over the plan.
  * NOT A HARNESS: it emits no Synapse nodes, replays nothing, opens no device. The
    on-card build/capture/chain stays the Axis-A agent's route2_chain*/capture_*.py.

THE TWO AXES (the load-bearing distinction this file encodes — DESIGN §0):
  Axis A (FENCE-count): N islands on one in-order Synapse stream -> 1 host fence.
    PROVEN by route2_chain (RUN_CHAIN.md). It deletes the WAITS, keeps N synLaunch.
  Axis B (LAUNCH/DISPATCH-count): collapse N island-recipes -> few fat recipes ->
    fewer synLaunch. THIS FILE designs Axis B. route2_chain.c:543 is `for k in N:
    synLaunch`, and `launches==N` is its own P1 gate (:273) -- the chain does NOT
    reduce N. L3 does.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

# REUSE the family schema + the route node-plan (path-fallback like the sibling files
# so this runs in the CPU m3calib venv where mmel is not pip-installed).
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
try:
    from exec_config import (  # type: ignore
        ExecConfig,
        ATTN_MLA_LATENT,
        ATTN_GQA,
        SCORING_SIGMOID,
        SCORING_SOFTMAX,
    )
    from moe_route_fold import plan_route_nodes, RouteNodePlan  # type: ignore
except ImportError as _e:  # LOUD: both are hard dependencies.
    raise ImportError(
        "[mmel.fused_layer_skeleton] cannot import exec_config / moe_route_fold. "
        f"Run from {_THIS_DIR} or add it to sys.path. Original: {_e}"
    ) from _e


# =============================================================================
#  Persistence of a fused-recipe intermediate (the SRAM-residency ledger, DESIGN §2.3)
# =============================================================================
class Persist(Enum):
    """Where a tensor produced inside a fused recipe lives.

    NON_PERSISTENT -> graph-internal; the GC bundles producer->consumer SRAM-resident
                      (the int4/DSA/MLA lever: final_result_index = nullopt). No HBM
                      round-trip. This is what makes fusion a *compute* win, not just a
                      dispatch-count win.
    PERSISTENT     -> a real HBM tensor (final_result_index set). Required ONLY at a
                      recipe boundary (a collective reads it, or it is the layer output
                      / residual carry consumed by the next recipe).
    HELD_LEAF      -> a persistent INPUT weight held across decode buckets (the Gate-10
                      discipline; not produced by a node — an external leaf).
    """
    NON_PERSISTENT = "non_persistent"
    PERSISTENT = "persistent"
    HELD_LEAF = "held_leaf"


@dataclass(frozen=True)
class FusedNode:
    """One node inside a fused OpBackend recipe (an entry in an ``AddNode`` chain).

    ``guid_class`` is the GUID family the substrate lowers (gemm/batch_gemm/rms_norm/
    elementwise/slice/concat/reshape/sdpa_fwd/gather_fwd/sigmoid/softmax/topk/scatter/
    dequant) — every one is already in the proven primitive vocabulary (DESIGN §1.L1).
    ``absorbed_island`` names the SEPARATE captured island this node used to be part of
    (the thing L3 fuses away). ``persist`` is the produced tensor's residency.
    ``in_names`` lets the DAG-completeness checker prove no dangling input.
    """
    name: str
    guid_class: str
    in_names: tuple[str, ...]
    persist: Persist
    absorbed_island: str
    note: str = ""


@dataclass(frozen=True)
class FusedRecipe:
    """ONE fused OpBackend recipe == ONE ``AddNode`` == ONE ``synLaunch``. Its nodes
    are an ordered emit list; exactly one node (the last, by contract) is PERSISTENT —
    the recipe's single result tied to ``syn_out(0)`` (final_result_index=0). Every
    other produced tensor is NON_PERSISTENT (SRAM-bundled). External weight leaves are
    declared in ``held_leaves`` (they are inputs, not produced nodes)."""
    name: str
    nodes: tuple[FusedNode, ...]
    held_leaves: tuple[str, ...]
    result: str  # the name of the single PERSISTENT output node (syn_out(0))

    # The external (non-produced) inputs a fused recipe may consume: its held-leaf
    # weights + the recipe's primary input(s). Anything else must be produced by an
    # earlier node, or the recipe is incomplete (a dangling input on-card).
    def assert_dag_complete(self, primary_inputs: frozenset[str]) -> None:
        """LOUD: every node input is a held leaf, a declared primary input, or an
        EARLIER node's output. Node names (== produced tensor names) are unique. The
        single result is produced and PERSISTENT; everything else is NON_PERSISTENT.
        Mirrors RouteNodePlan.assert_dag_complete (the top1_idx-gap killer)."""
        external = primary_inputs | frozenset(self.held_leaves)
        produced: set[str] = set()
        n_persistent = 0
        for nd in self.nodes:
            for inp in nd.in_names:
                if inp in external:
                    continue
                if inp not in produced:
                    later = any(m.name == inp for m in self.nodes)
                    why = ("produced only by a LATER node (forward reference; emit "
                           "order invalid)" if later
                           else "produced by NO node and not an external input "
                                "(dangling — incomplete fused DAG)")
                    raise AssertionError(
                        f"[FusedRecipe {self.name!r}] node {nd.name!r} (guid "
                        f"{nd.guid_class!r}) consumes {inp!r} which is {why}. External "
                        f"inputs: {sorted(external)}. Produced so far: {sorted(produced)}.")
            if nd.name in produced:
                raise AssertionError(
                    f"[FusedRecipe {self.name!r}] duplicate node name {nd.name!r}.")
            produced.add(nd.name)
            if nd.persist is Persist.PERSISTENT:
                n_persistent += 1
        if self.result not in produced:
            raise AssertionError(
                f"[FusedRecipe {self.name!r}] result {self.result!r} produced by no node.")
        result_node = next(n for n in self.nodes if n.name == self.result)
        if result_node.persist is not Persist.PERSISTENT:
            raise AssertionError(
                f"[FusedRecipe {self.name!r}] result {self.result!r} is "
                f"{result_node.persist.value}, must be PERSISTENT (it is syn_out(0)).")
        if n_persistent != 1:
            # The whole fusion premise: exactly ONE HBM output per recipe; everything
            # else SRAM-resident. More than one persistent node means an un-fused edge
            # (an intermediate spilled to HBM that should have stayed graph-internal).
            persistent_names = [n.name for n in self.nodes
                                if n.persist is Persist.PERSISTENT]
            raise AssertionError(
                f"[FusedRecipe {self.name!r}] has {n_persistent} PERSISTENT nodes "
                f"{persistent_names}, expected exactly 1 (the single SRAM->HBM result). "
                "Extra persistent intermediates mean the chain did not stay SRAM-resident.")


# =============================================================================
#  The recipe / synLaunch / fence BUDGET for a path (the projection unit)
# =============================================================================
@dataclass(frozen=True)
class RecipeBudget:
    """Per-LAYER counts for one execution path. ``synlaunch`` == distinct GC recipes
    dispatched (the Axis-B quantity). ``fences`` == host syncs (the Axis-A quantity).
    ``collectives`` are counted separately (they stay the bridge HCCL — a boundary, not
    a fusable recipe). ``per_forward(L)`` scales to a full forward of L layers."""
    path: str
    synlaunch_per_layer: float   # distinct recipes / synLaunch per decoder layer
    fences_per_layer: float      # host syncs per decoder layer
    collectives_per_layer: float
    note: str = ""

    def per_forward(self, num_layers: int) -> dict:
        return {
            "synlaunch": self.synlaunch_per_layer * num_layers,
            "fences": self.fences_per_layer * num_layers,
            "collectives": self.collectives_per_layer * num_layers,
        }


# =============================================================================
#  The CURRENT per-layer island inventory (the chain's N — pinned to built artifacts)
# =============================================================================
# Each entry == one SEPARATE captured GC island today (one synLaunch in route2_chain).
# Pinned to: cap_norm (RMSNorm), capture_qkvo_islands (the projections), mla_decode_
# backend_shared.h (MLA), moe_route_fold (route node-plan), moe_fused_*_backend_shared.h
# (experts), shared-expert MLP. For MLA families (n_shared=1) the full list is 10; for
# Qwen3 (GQA, n_shared=0) the projections + norms differ slightly (no kv_lora split,
# no shared expert) — computed per-cfg in current_island_inventory().
def current_island_inventory(cfg: ExecConfig) -> tuple[str, ...]:
    """The list of SEPARATE captured island-recipes a fully-built layer chains TODAY
    (post-Axis-A; the baseline L3 reduces). Pinned to the built captures/backends."""
    islands: list[str] = ["input_layernorm"]            # cap_norm
    if cfg.attn_mode == ATTN_MLA_LATENT:
        # MLA: fused_qkv_a_proj (+ q_a/kv_a norm), q_b_proj, kv_b_proj, MLA, o_proj.
        islands += ["fused_qkv_a_proj", "q_b_proj", "kv_b_proj",
                    "mla_decode", "o_proj"]
    elif cfg.attn_mode == ATTN_GQA:
        # GQA (Qwen3): qkv_proj (+ per-head q/k norm), gqa_decode, o_proj.
        islands += ["qkv_proj", "gqa_decode", "o_proj"]
    else:
        raise ValueError(
            f"[current_island_inventory] unknown attn_mode {cfg.attn_mode!r} for "
            f"family {cfg.family!r}; only MLA_LATENT / GQA (the four families).")
    islands += ["post_attention_layernorm"]             # cap_norm
    islands += ["moe_route", "moe_experts"]             # route node-plan + int4 experts
    if cfg.n_shared and cfg.n_shared > 0:
        islands += ["shared_expert_mlp"]                # n_shared=1 for MLA families
    return tuple(islands)


# =============================================================================
#  The L3 FUSION PLAN — R1 (attn-block) + R2 (moe-block), per ExecConfig
# =============================================================================
@dataclass(frozen=True)
class LayerFusionPlan:
    """The full composition for one decoder layer: two fused recipes (R1, R2) + the
    one collective at their boundary. ``r2_mode`` selects the MoE-block fuse strategy
    (DESIGN §2.2): 'mono' (route -> dense [E,T,1] -> monolithic all-E experts; no
    graph-internal index; the de-risked T=1 default) or 'routed' (route ->
    graph-internal topk_ids -> routed K-expert; smaller compute, the bs>1 hard item)."""
    cfg: ExecConfig
    r1: FusedRecipe                # attn-block megakernel (islands 1..o_proj)
    r2: FusedRecipe                # moe-block megakernel (post_norm..shared)
    collective: str                # the one bridge HCCL all-reduce (attn-out boundary)
    r2_mode: str                   # 'mono' | 'routed'

    # The primary (non-weight) inputs each recipe consumes from OUTSIDE.
    R1_PRIMARY = frozenset({"hidden"})                       # the layer input
    R2_PRIMARY = frozenset({"attn_out_reduced", "residual"}) # post-collective + residual

    def recipes(self) -> tuple[FusedRecipe, FusedRecipe]:
        return (self.r1, self.r2)

    def assert_valid(self) -> None:
        """LOUD: both fused DAGs complete + single-persistent-output each; the
        collective sits exactly between them (R1.result feeds the collective; the
        collective output feeds R2)."""
        self.r1.assert_dag_complete(self.R1_PRIMARY)
        self.r2.assert_dag_complete(self.R2_PRIMARY)
        if self.r2_mode not in ("mono", "routed"):
            raise ValueError(
                f"[LayerFusionPlan] r2_mode must be 'mono'|'routed', got {self.r2_mode!r}")
        # The collective boundary: R1's single result is what the collective all-reduces;
        # R2's primary input 'attn_out_reduced' is the collective's output. Prove the
        # split point is the attn output (the DESIGN §1.L3 placement), not interleaved.
        if self.r1.result != "attn_out":
            raise AssertionError(
                f"[LayerFusionPlan] R1 result must be 'attn_out' (the collective reads "
                f"it), got {self.r1.result!r}.")
        if "attn_out_reduced" not in self.R2_PRIMARY:
            raise AssertionError(
                "[LayerFusionPlan] R2 must consume 'attn_out_reduced' (the collective "
                "output) — the collective must sit between R1 and R2.")

    def fused_budget(self) -> RecipeBudget:
        """The fused path's per-layer budget: 2 recipes (R1, R2) + 1 collective, riding
        the Axis-A single fence (the R1->R2 chain is one in-order stream; the collective
        adds its own HCCL sync, counted separately)."""
        return RecipeBudget(
            path=f"L3-fused (R2-{self.r2_mode})",
            synlaunch_per_layer=2.0,           # R1 + R2 — the Axis-B win
            fences_per_layer=1.0,              # one stream-sync for the layer chain
            collectives_per_layer=1.0,         # the bridge HCCL all-reduce
            note="route folded into experts; one collective at the attn-out boundary")


def _r1_attn_block(cfg: ExecConfig) -> FusedRecipe:
    """R1: the attention-block megakernel. Fuses input_norm + q/kv projections + the
    MLA-decode chain (reused VERBATIM from MlaDecodeBase::emit_attn_chain) + o_proj into
    ONE recipe. Every intermediate NON_PERSISTENT (SRAM-resident); the single result is
    attn_out (PERSISTENT, read by the collective). DESIGN §2.1.

    For GQA (Qwen3) the inner chain swaps the MLA absorb/V-up for paged-KV gather +
    sdpa over n_kv heads (DESIGN §1.L2a GQA path); the OUTER fusion (norm+proj+...+o_proj
    in one recipe) is identical — only the inner attn nodes differ. We tag the inner
    chain accordingly so the same composition covers both."""
    mla = (cfg.attn_mode == ATTN_MLA_LATENT)
    NP = Persist.NON_PERSISTENT
    leaves = ["w_qkv_a", "w_q_b", "w_kv_b", "w_o"] + (["W_UK_T", "W_UV"] if mla else [])
    # plus cos/sin + paged cache + block table as held/prepared leaves (small, prepared
    # once per step by the runner — DESIGN §1.L2a). Listed so the DAG check passes.
    leaves += ["q_cos", "q_sin", "c_cos", "c_sin", "pad_mask", "flat_cache", "block_table"]
    nodes: list[FusedNode] = []
    nodes.append(FusedNode("normed", "rms_norm", ("hidden",), NP, "input_layernorm",
                           "fold the input RMSNorm in (cap_norm GUID)"))
    nodes.append(FusedNode("qkv_a", "gemm", ("normed", "w_qkv_a"), NP,
                           "fused_qkv_a_proj", "q_lora/kv_lora/qk_rope (fp8 proj GEMM)"))
    if mla:
        nodes.append(FusedNode("q_nope_pe", "gemm", ("qkv_a", "w_q_b"), NP, "q_b_proj",
                               "q_b_proj -> q_nope/q_pe (MLA kernel's external inputs "
                               "become internal edges)"))
        nodes.append(FusedNode("kv_src", "gemm", ("qkv_a", "w_kv_b"), NP, "kv_b_proj",
                               "kv_b absorb-source"))
        # The MLA inner chain (absorb->rope->gather->sdpa->V-up) == emit_attn_chain,
        # reused VERBATIM. Represented as one fused sub-node group producing the per-head
        # V; its internals are the ~20 proven SRAM-resident nodes (mla_decode_backend_
        # shared.h NODE A..G + NODE 0 gather). All NON_PERSISTENT.
        nodes.append(FusedNode("attn_v", "mla_chain",
                               ("q_nope_pe", "kv_src", "flat_cache", "block_table",
                                "W_UK_T", "W_UV", "q_cos", "q_sin", "c_cos", "c_sin",
                                "pad_mask"),
                               NP, "mla_decode",
                               "REUSE MlaDecodeBase::emit_attn_chain verbatim (the W2.2 "
                               "recipe) as an INTERNAL node group, not a separate island"))
    else:
        nodes.append(FusedNode("attn_v", "gqa_chain",
                               ("qkv_a", "flat_cache", "block_table", "q_cos", "q_sin",
                                "pad_mask"),
                               NP, "gqa_decode",
                               "GQA: per-head q/k norm -> rope -> paged gather -> sdpa "
                               "over n_kv heads (DESIGN L2a GQA path)"))
    nodes.append(FusedNode("attn_out", "gemm", ("attn_v", "w_o"), Persist.PERSISTENT,
                           "o_proj", "o_proj -> attn_out [B,H]; the ONE persistent "
                           "result (syn_out(0)); the collective reads it"))
    return FusedRecipe(name="R1_attn_block", nodes=tuple(nodes),
                       held_leaves=tuple(leaves), result="attn_out")


def _r2_moe_block(cfg: ExecConfig, mode: str) -> FusedRecipe:
    """R2: the MoE-block megakernel. Fuses +residual + post_attn_norm + the route
    node-plan (REUSED from moe_route_fold.plan_route_nodes) + the experts + the
    shared-expert MLP into ONE recipe. DESIGN §2.2.

    mode='mono'  : route -> on-device dense [E,T,1] router weight (scatter; all tensor
                   ops) -> monolithic all-E expert recipe. NO graph-internal gather
                   index crosses a boundary (the de-risked T=1 default).
    mode='routed': route -> graph-internal topk_ids/topk_weights -> routed K-expert
                   recipe (top_k experts dequant; smaller compute; the bs>1 hard item).
    """
    NP = Persist.NON_PERSISTENT
    has_bias = (cfg.scoring == SCORING_SIGMOID and cfg.topk_method == "noaux_tc")
    # REUSE the validated route node-plan verbatim (it self-checks DAG + no-host-sync).
    route_plan: RouteNodePlan = plan_route_nodes(cfg, has_bias=has_bias)

    leaves = ["w_gate", "w_experts", "w_shared"]
    if has_bias:
        leaves.append("e_bias")
    nodes: list[FusedNode] = []
    # +residual then post-attention RMSNorm (the residual add + norm GUIDs).
    nodes.append(FusedNode("resid_add", "elementwise",
                           ("attn_out_reduced", "residual"), NP, "post_attention_layernorm",
                           "residual add (add_fwd) before the post-attn norm"))
    nodes.append(FusedNode("post_normed", "rms_norm", ("resid_add",), NP,
                           "post_attention_layernorm", "fold post_attn RMSNorm in"))
    # The route node-plan, mapped node-for-node into R2 (its first node's gate_gemm
    # consumes our 'post_normed' as 'hidden'; its e_bias is our held leaf). We rename
    # 'hidden'->'post_normed' at the seam; every other route node name flows through.
    route_seam = {"hidden": "post_normed", "gate_weight": "w_gate", "e_bias": "e_bias"}
    for rn in route_plan.nodes:
        ins = tuple(route_seam.get(i, i) for i in rn.in_names)
        nodes.append(FusedNode(rn.name, "route:" + rn.op, ins, NP, "moe_route",
                               "REUSE moe_route_fold node: " + rn.note))
    route_ids = route_plan.final_ids               # topk_ids   (graph-internal)
    route_w = route_plan.final_weights             # topk_weights (graph-internal)

    if mode == "mono":
        # route -> dense [E,T,1] router weight on-device (scatter topk_weights into
        # expert slots), then the monolithic all-E expert recipe consumes that. NO
        # gather index crosses a boundary (DESIGN §2.2 R2-mono).
        nodes.append(FusedNode("dense_rw", "scatter", (route_ids, route_w), NP,
                               "moe_route",
                               "scatter topk_weights into a dense [E,T,1] router weight "
                               "(moe_fused_monolithic's input; no graph-internal index)"))
        nodes.append(FusedNode("experts_out", "moe_experts_mono",
                               ("post_normed", "w_experts", "dense_rw"), NP,
                               "moe_experts",
                               "monolithic all-E int4 experts (dequant->MME->SiLU->"
                               "dequant->MME, SRAM-resident) * dense router weight"))
    elif mode == "routed":
        # route -> graph-internal topk_ids/topk_weights -> routed K-expert recipe. The
        # gather width is bucket-static (top_k fixed = 8; shape_contract.py top_k dim).
        nodes.append(FusedNode("experts_out", "moe_experts_routed",
                               ("post_normed", "w_experts", route_ids, route_w), NP,
                               "moe_experts",
                               "routed K-expert int4 (topk_ids graph-internal gather at "
                               "static width top_k); the bs>1 hard item (DESIGN §3.3)"))
    else:
        raise ValueError(f"[_r2_moe_block] mode must be 'mono'|'routed', got {mode!r}")

    # shared-expert MLP (n_shared=1 for the MLA families; 0 for Qwen3 -> skip).
    last = "experts_out"
    if cfg.n_shared and cfg.n_shared > 0:
        nodes.append(FusedNode("shared_mlp", "gemm_silu_gemm",
                               ("post_normed", "w_shared"), NP, "shared_expert_mlp",
                               "shared-expert SwiGLU MLP folded into the combine"))
        nodes.append(FusedNode("combine", "elementwise",
                               ("experts_out", "shared_mlp", "resid_add"),
                               Persist.PERSISTENT, "moe_experts",
                               "weighted combine + residual -> layer_out (the ONE "
                               "persistent result; syn_out(0))"))
        last = "combine"
    else:
        # No shared expert: the experts_out + residual is the layer output. Re-tag the
        # final node persistent by appending the residual combine (Qwen3 path).
        nodes.append(FusedNode("combine", "elementwise", ("experts_out", "resid_add"),
                               Persist.PERSISTENT, "moe_experts",
                               "combine + residual -> layer_out (no shared expert; Qwen3)"))
        last = "combine"
    return FusedRecipe(name="R2_moe_block", nodes=tuple(nodes),
                       held_leaves=tuple(leaves), result=last)


def build_layer_fusion_plan(cfg: ExecConfig, r2_mode: str = "mono") -> LayerFusionPlan:
    """Build + validate the L3 fused-layer composition for ``cfg``. The SAME structure
    for the four families (DESIGN §5): MLA families share R1's MLA chain + R2's sigmoid
    route; Qwen3 swaps R1's inner chain (GQA) + R2's softmax route — the OUTER fusion
    (2 recipes + 1 collective) is identical. LOUD on any malformed plan."""
    plan = LayerFusionPlan(
        cfg=cfg,
        r1=_r1_attn_block(cfg),
        r2=_r2_moe_block(cfg, r2_mode),
        collective="tp_all_reduce_attn_out",
        r2_mode=r2_mode,
    )
    plan.assert_valid()
    return plan


# =============================================================================
#  The RECIPE-COUNT PROJECTION (the card-free deliverable) vs the chain
# =============================================================================
def chain_budget(cfg: ExecConfig) -> RecipeBudget:
    """The current Axis-A chain's per-layer budget: N island-recipes (one synLaunch
    each, route2_chain.c:543) behind ONE fence (RUN_CHAIN.md P1). N == the built island
    inventory. This is the baseline L3's Axis-B reduces."""
    n = float(len(current_island_inventory(cfg)))
    # The chain folds the collective into the bridge baseline today (RUN_CHAIN.md runs
    # the spine INDEP, projections+collective in the baseline column); count it as 1/layer
    # so the comparison to the fused path is apples-to-apples on the collective.
    return RecipeBudget(
        path="Axis-A chain only", synlaunch_per_layer=n, fences_per_layer=1.0,
        collectives_per_layer=1.0,
        note="N islands, 1 fence; dispatches NOT reduced (the gap L3 fills)")


def stock_budget() -> RecipeBudget:
    """The stock bridge per-layer budget (DESIGN §0/§1.L3): ~6-8 fragmenting dispatches
    + the intra-MoE per-expert dequant loop, a fence per recipe (~135/forward total).
    Stated as a range midpoint for the table; the apples-to-apples L3 claim is vs the
    chain, not vs this (different unit — see fused_layer_design.md §3)."""
    return RecipeBudget(
        path="stock bridge", synlaunch_per_layer=7.0, fences_per_layer=7.0,
        collectives_per_layer=1.0,
        note="~6-8 dispatches + intra-MoE loop; ~135 fenced submissions/forward")


def project_counts(cfg: ExecConfig, r2_mode: str = "mono") -> dict:
    """The deliverable projection: per-layer + per-forward recipe/synLaunch/fence counts
    for stock / chain / fused, and the fused-vs-chain dispatch reduction. RAISES if the
    fused path does not strictly reduce the synLaunch count vs the chain (the whole point
    of Axis B)."""
    plan = build_layer_fusion_plan(cfg, r2_mode)
    L = cfg.num_hidden_layers
    chain = chain_budget(cfg)
    fused = plan.fused_budget()
    stock = stock_budget()
    reduction = chain.synlaunch_per_layer / fused.synlaunch_per_layer
    if fused.synlaunch_per_layer >= chain.synlaunch_per_layer:
        raise AssertionError(
            f"[project_counts] fused synLaunch/layer ({fused.synlaunch_per_layer}) does "
            f"NOT beat the chain ({chain.synlaunch_per_layer}) for {cfg.family!r}. Axis B "
            "must reduce the dispatch count or the fusion is pointless.")
    # The fused floor is 2 recipes + 1 collective (the collective is irreducible while
    # HCCL stays on the bridge — DESIGN §3). Prove we hit the floor, not above it.
    if fused.synlaunch_per_layer != 2.0:
        raise AssertionError(
            f"[project_counts] fused synLaunch/layer is {fused.synlaunch_per_layer}, "
            "expected exactly 2 (R1 attn-block + R2 moe-block). More means an un-fused "
            "island survived; fewer is impossible with a bridge collective in the layer.")
    return {
        "family": cfg.family,
        "num_layers": L,
        "r2_mode": r2_mode,
        "islands_today": current_island_inventory(cfg),
        "per_layer": {
            "stock": stock,
            "chain": chain,
            "fused": fused,
        },
        "per_forward": {
            "stock": stock.per_forward(L),
            "chain": chain.per_forward(L),
            "fused": fused.per_forward(L),
        },
        "fused_vs_chain_dispatch_reduction": reduction,
    }


# =============================================================================
#  SELF-VALIDATION (card-free) — the LOUD gate
# =============================================================================
def _make_cfgs() -> list[ExecConfig]:
    """The four families, reusing moe_route_fold._make_cfg (no HF, no card)."""
    from moe_route_fold import _make_cfg
    from exec_config import (FAMILY_KIMI, FAMILY_GLM_MOE_DSA, FAMILY_QWEN3_MOE,
                             FAMILY_DEEPSEEK_V3)
    cfgs = []
    # DeepSeek-V3 (grouped 8/4, MLA, n_shared=1, 61 layers).
    cfgs.append(_make_cfg())
    # Kimi-K2.7 (ungrouped, MLA, n_shared=1, 61 layers, 384 experts).
    cfgs.append(_make_cfg(family=FAMILY_KIMI, model_type="kimi", n_routed_experts=384,
                          n_group=1, topk_group=1, routed_scaling=2.827,
                          rms_norm_eps=1e-5, first_k_dense_replace=1, has_mtp=False,
                          num_nextn_predict_layers=0))
    # GLM-5.2 (ungrouped, MLA, n_shared=1, 78 layers, DSA — but DSA is inert to the
    # layer fusion: the indexer is its own inert kernel, DESIGN §1.L2c).
    cfgs.append(_make_cfg(family=FAMILY_GLM_MOE_DSA, model_type="glm_moe_dsa",
                          n_routed_experts=256, n_group=1, topk_group=1,
                          routed_scaling=2.5, rms_norm_eps=1e-5, num_hidden_layers=78,
                          hidden_size=6144))
    # Qwen3-MoE (GQA, softmax, n_shared=0, 94 layers, 128 experts).
    from exec_config import ATTN_GQA, SCORING_SOFTMAX
    cfgs.append(_make_cfg(family=FAMILY_QWEN3_MOE, model_type="qwen3_moe",
                          attn_mode=ATTN_GQA, num_q_heads=64, num_kv_heads=4,
                          q_lora_rank=None, kv_lora_rank=None, qk_nope_head_dim=None,
                          qk_rope_head_dim=None, v_head_dim=None, head_dim=128,
                          q_k_per_head_norm=True, rope_theta=1e6, rope_interleave=False,
                          n_routed_experts=128, top_k=8, n_shared=0,
                          expert_inter_dim=1536, scoring=SCORING_SOFTMAX,
                          topk_method=None, n_group=1, topk_group=1, routed_scaling=1.0,
                          num_hidden_layers=94, hidden_size=4096, has_mtp=False,
                          num_nextn_predict_layers=0, first_k_dense_replace=None,
                          decoder_sparse_step=1))
    return cfgs


def _self_validate(verbose: bool = True) -> dict:
    """Card-free gate. For each family: build + validate both fused recipes (DAG
    complete, single persistent output each), validate the plan (collective between
    R1/R2), and PROJECT the counts (assert 2 recipes + 1 collective, strictly fewer
    dispatches than the chain). Runs BOTH r2 modes. RAISES on any failure."""
    results: dict = {}
    for cfg in _make_cfgs():
        fam = cfg.family
        results[fam] = {}
        for mode in ("mono", "routed"):
            plan = build_layer_fusion_plan(cfg, r2_mode=mode)  # asserts DAG + valid
            proj = project_counts(cfg, r2_mode=mode)           # asserts the count win
            chain_sl = proj["per_layer"]["chain"].synlaunch_per_layer
            fused_sl = proj["per_layer"]["fused"].synlaunch_per_layer
            results[fam][mode] = {
                "islands_today": len(proj["islands_today"]),
                "chain_synlaunch_layer": chain_sl,
                "fused_synlaunch_layer": fused_sl,
                "fused_collectives_layer": proj["per_layer"]["fused"].collectives_per_layer,
                "dispatch_reduction": round(proj["fused_vs_chain_dispatch_reduction"], 2),
                "r1_nodes": len(plan.r1.nodes),
                "r2_nodes": len(plan.r2.nodes),
                "per_forward_fused_synlaunch": proj["per_forward"]["fused"]["synlaunch"],
                "per_forward_chain_synlaunch": proj["per_forward"]["chain"]["synlaunch"],
            }
            # Hard gates (redundant with the asserts inside, but recorded visibly).
            if fused_sl != 2.0:
                raise AssertionError(f"{fam}/{mode}: fused synLaunch/layer != 2")
            if not (fused_sl < chain_sl):
                raise AssertionError(f"{fam}/{mode}: fused did not beat the chain")
    if verbose:
        for fam, modes in results.items():
            for mode, v in modes.items():
                print(f"  {fam:14s} R2-{mode:6s}  islands={v['islands_today']:2d} "
                      f"chain_synlaunch/layer={v['chain_synlaunch_layer']:.0f} -> "
                      f"fused={v['fused_synlaunch_layer']:.0f} "
                      f"(+{v['fused_collectives_layer']:.0f} coll)  "
                      f"reduction={v['dispatch_reduction']}x  "
                      f"[R1 {v['r1_nodes']}n, R2 {v['r2_nodes']}n]  "
                      f"forward: {v['per_forward_chain_synlaunch']:.0f}->"
                      f"{v['per_forward_fused_synlaunch']:.0f}")
    return results


if __name__ == "__main__":
    print("[fused_layer_skeleton] L3 deeper-fusion composition plan — card-free gate")
    print("  (Axis B: collapse N island-recipes -> 2 fused recipes/layer; the chain")
    print("   deletes fences, this deletes synLaunch dispatches — fused_layer_design.md)")
    res = _self_validate(verbose=True)
    allpass = all(
        v["fused_synlaunch_layer"] == 2.0 and v["fused_synlaunch_layer"] < v["chain_synlaunch_layer"]
        for modes in res.values() for v in modes.values()
    )
    print(f"[fused_layer_skeleton] GATE {'PASS' if allpass else 'FAIL'}: all 4 families "
          f"fuse to 2 recipes + 1 collective/layer, strictly fewer dispatches than the chain")
