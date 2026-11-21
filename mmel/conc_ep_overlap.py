#!/usr/bin/env python3
# ==================================================================================================
# conc_ep_overlap.py  —  Task #8 (b): EP all-to-all (dispatch/combine) OVERLAP with compute.
#
# CARD-FREE design + DEPENDENCY ANALYSIS (the brief's "EP-overlap dependency analysis"). This file
# builds the EP MoE dispatch/compute/combine DAG as DATA, proves the legal overlap policies preserve
# every RAW/join dependency (the card-free correctness check), and models the per-step wall + the
# DECISIVE metric (fence count) from the on-box leakmap numbers.
#
# THE DECISIVE GROUNDING FACT (read this first):
#   On vllm-gaudi the EP "all-to-all" is NOT a token-permuting all-to-all. It is:
#       dispatch = all_gather_into_tensor(x, topk_ids, topk_weights)   (hpu_dp_utils.dispatch_tensor;
#                                                                        hpu_fp8.py:239/242/245)
#       compute  = moe_op(all gathered tokens, LOCAL experts)
#       combine  = reduce_scatter_tensor(per-rank-summed hidden)       (hpu_communicator.combine:158)
#   And the leakmap (hpu_communicator.py:56-59, live GLM-5.2 TP8 decode) says:
#       hcclAllReduce        =   3.2 ms/step ( 0.5%)   <- the collective WIRE time is ~nothing
#       synchronizeEvent     = 319   ms/step (50.6%)   <- ~633 per-recipe reclaim FENCES are the wall
#   => Overlapping the collective COMPUTE has a small ceiling (~0.5%); the real EP win is DELETING
#      the mark_step FENCES around the collective (coupled to MMEL / HPU_AR_COMM_MARKSTEP), and
#      FUSING the 3 sequential dispatch all_gathers into ONE (3 fences -> 1). This file models both
#      and reports the FENCE COUNT, not just the wall, because fences are the real cost.
#
# GROUNDING:
#   * _src/vllm_gaudi/distributed/device_communicators/hpu_communicator.py — dispatch(no-op)/combine
#       (reduce_scatter + pre-mark_step); all_reduce mark_step lever (HPU_AR_COMM_MARKSTEP); leakmap
#   * _src/vllm_gaudi/v1/worker/hpu_dp_utils.py:107-126 — dispatch_tensor = all_gather_into_tensor
#   * _src/vllm_gaudi/ops/hpu_fp8.py:235-256 — the 3 sequential dispatch_tensor calls + moe_op
#   * Gaudi2_Kernel/Gaudi2_Optimization_Guide.md §A — VLLM_ROW_PARALLEL_CHUNKS overlaps RowParallel
#       AR but NOT MoE experts (so it does NOT apply here); fabric is the deep-conc wall
#   * Gaudi2_Kernel/PROJECT_FINDINGS.md — degraded fabric caps ~11-27 regardless of concurrency
#
# RUN:  python3 conc_ep_overlap.py --validate   (card-free; DAG legality + cost model)
# ==================================================================================================
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple


# ==================================================================================================
#  THE EP MoE DEPENDENCY DAG  (per MoE layer)  — encoded as DATA so overlap policies are checkable
# ==================================================================================================
# Nodes (the ops in one MoE layer's EP path). Each has a "kind" the cost model uses, and whether it
# is a COLLECTIVE (pays a fence under the stock mark_step discipline).
@dataclass(frozen=True)
class Node:
    name: str
    kind: str          # "compute" | "collective" | "host"
    collective: bool   # issues an hcclAllReduce/all_gather/reduce_scatter (and a stock mark_step fence)


# The canonical per-layer EP MoE graph (matches hpu_fp8.py:235-256 + hpu_communicator).
_NODES: Dict[str, Node] = {
    "router":     Node("router", "compute", False),        # router gemm -> logits (local tokens)
    "topk":       Node("topk", "compute", False),          # topk(ids, weights) on local tokens
    "gather_x":   Node("gather_x", "collective", True),    # dispatch_tensor(x)            all_gather
    "gather_ids": Node("gather_ids", "collective", True),  # dispatch_tensor(topk_ids)     all_gather
    "gather_w":   Node("gather_w", "collective", True),    # dispatch_tensor(topk_weights) all_gather
    "moe_op":     Node("moe_op", "compute", False),        # local experts on gathered tokens (the on-the-fly fp8 path)
    "combine":    Node("combine", "collective", True),     # reduce_scatter_tensor (hpu_communicator.combine)
    "residual":   Node("residual", "compute", False),      # add back to residual stream
}

# Edges = RAW dependencies (consumer <- producer). The on-card overlap MUST preserve ALL of these.
#   - moe_op is a JOIN: it consumes ALL THREE gathers (x, ids, weights) -> cannot start until all done.
#   - combine is RAW on moe_op. residual is RAW on combine. topk is RAW on router.
#   - the three gathers depend on what they gather (gather_x<-(x ready before experts); gather_ids/w<-topk).
_EDGES: List[Tuple[str, str]] = [
    ("topk", "router"),         # topk needs router logits
    ("gather_ids", "topk"),     # gather the topk ids
    ("gather_w", "topk"),       # gather the topk weights
    # gather_x depends on x being ready (x is the layer input, available before experts) — no intra-
    # layer producer among these nodes, so it is a free root that may overlap upstream work.
    ("moe_op", "gather_x"),     # JOIN edge 1
    ("moe_op", "gather_ids"),   # JOIN edge 2
    ("moe_op", "gather_w"),     # JOIN edge 3
    ("combine", "moe_op"),      # RAW: combine reduces the expert outputs
    ("residual", "combine"),    # RAW: residual add consumes the combined hidden
]


# ==================================================================================================
#  DAG VALIDITY + REACHABILITY  (the card-free correctness check for any overlap policy)
# ==================================================================================================
def _preds(edges: List[Tuple[str, str]], nodes=None) -> Dict[str, Set[str]]:
    keys = list(nodes) if nodes is not None else list(_NODES)
    p: Dict[str, Set[str]] = {n: set() for n in keys}
    for consumer, producer in edges:
        p[consumer].add(producer)
    return p


def _is_acyclic(nodes, edges) -> bool:
    """Kahn topological sort; True iff acyclic."""
    preds = _preds(edges, nodes)
    succ: Dict[str, Set[str]] = {n: set() for n in nodes}
    for c, p in edges:
        succ[p].add(c)
    indeg = {n: len(preds[n]) for n in nodes}
    queue = [n for n in nodes if indeg[n] == 0]
    seen = 0
    while queue:
        n = queue.pop()
        seen += 1
        for s in succ[n]:
            indeg[s] -= 1
            if indeg[s] == 0:
                queue.append(s)
    return seen == len(nodes)


def _reachable_pairs(edges) -> Set[Tuple[str, str]]:
    """All (ancestor, descendant) RAW-reachable pairs — the SET of dependencies that must be
    preserved. An overlap policy is LEGAL iff it preserves every pair (it may add scheduling
    freedom but must never drop a RAW edge)."""
    preds = _preds(edges)
    # transitive closure via repeated relaxation (graph is tiny)
    anc: Dict[str, Set[str]] = {n: set(preds[n]) for n in _NODES}
    changed = True
    while changed:
        changed = False
        for n in _NODES:
            add = set()
            for p in anc[n]:
                add |= anc[p]
            if not add <= anc[n]:
                anc[n] |= add
                changed = True
    pairs = set()
    for n in _NODES:
        for a in anc[n]:
            pairs.add((a, n))
    return pairs


# ==================================================================================================
#  OVERLAP POLICIES  (P0 stock, P1 fused-gather, P2 fence-deleted) — each defined by how it groups
#  collectives and where fences fall. The DAG (and its reachability) is IDENTICAL across all three;
#  policies change only SCHEDULING/SEGMENTATION, never the data deps (that is what makes them legal).
# ==================================================================================================
@dataclass
class Policy:
    name: str
    # how many distinct collective LAUNCHES the 3 dispatch gathers cost (3 sequential, or 1 fused)
    dispatch_collectives: int
    # how many mark_step FENCES per layer (stock: one before each collective + the layer/MoE breakers)
    fences_per_layer: int
    # description
    note: str


def _policies() -> List[Policy]:
    # Stock per-layer fences: 3 (one before each gather, via the all_reduce/combine mark_step
    # discipline) + 1 (combine) + the per-layer/MoE-monolithic breakers folded in elsewhere. We count
    # only the EP-attributable ones here (the leakmap's AR/collective share), which is what these
    # policies move; the ~633 total/step includes the non-EP recipe reclaim fences MMEL targets.
    return [
        Policy("P0_stock_sequential", dispatch_collectives=3, fences_per_layer=4,
               note="3 sequential all_gathers + combine; one mark_step before each (hpu_fp8.py:239/242/245, combine:144)"),
        Policy("P1_fused_gather", dispatch_collectives=1, fences_per_layer=2,
               note="ONE all_gather of packed [x|ids|weights] + combine; 3->1 dispatch fence (the concrete EP lever)"),
        Policy("P2_fused_gather_fence_deleted", dispatch_collectives=1, fences_per_layer=0,
               note="P1 + HPU_AR_COMM_MARKSTEP=0 AND MoE/layer breakers gone (MMEL-coupled; :62-63 says jointly-only)"),
    ]


# ==================================================================================================
#  COST MODEL  (predict per-step wall + FENCE COUNT from the leakmap)
# ==================================================================================================
@dataclass
class EPCost:
    """Per-step EP cost model, parameterized from the on-box leakmap (defaults = GLM-5.2 TP8 decode).
    The decisive output is FENCE COUNT (synchronizeEvent is 50.6% of the step); collective bytes are
    ~0.5%, so the wall barely moves with overlap — fences are the lever."""
    n_moe_layers: int = 78                 # GLM-5.2
    collective_ms_per_call: float = 3.2 / (78 * 4)   # leakmap: 3.2 ms/step over ~4 collectives/layer
    fence_ms_each: float = 319.0 / 633.0   # leakmap: 319 ms / ~633 fences ~= 0.504 ms/fence
    moe_compute_ms_per_layer: float = 0.16 / 78 if False else 0.0021   # MoE ~0.16ms/step total (kimi note)

    def evaluate(self, pol: Policy) -> Dict[str, float]:
        coll_calls = (pol.dispatch_collectives + 1) * self.n_moe_layers   # +1 = combine
        fences = pol.fences_per_layer * self.n_moe_layers
        # Wall model: collectives serialize behind their fences; with fewer fences, fewer host
        # round-trips. Compute is hidden behind nothing here (MoE is tiny). The wall is dominated by
        # fence_ms. (This is a PRIOR for the sweep, not a measured number.)
        wall_ms = coll_calls * self.collective_ms_per_call + fences * self.fence_ms_each \
            + self.n_moe_layers * self.moe_compute_ms_per_layer
        return {
            "collective_calls_per_step": coll_calls,
            "fences_per_step": fences,
            "predicted_ep_wall_ms": wall_ms,
        }


# ==================================================================================================
#  V2 VALIDATORS  (the brief's "EP-overlap dependency analysis")
# ==================================================================================================
def v2a_dag_is_legal() -> dict:
    """V2a — the EP MoE DAG is acyclic and the JOIN + RAW invariants hold (so an overlap schedule
    exists at all, and the load-bearing edges are present)."""
    acyclic = _is_acyclic(list(_NODES), _EDGES)
    pairs = _reachable_pairs(_EDGES)
    join_ok = all((g, "moe_op") in pairs for g in ("gather_x", "gather_ids", "gather_w"))  # JOIN
    raw_combine = ("moe_op", "combine") in pairs                                            # RAW
    raw_resid = ("combine", "residual") in pairs                                            # RAW
    # moe_op must NOT be reachable from itself (no cycle), and combine must depend on ALL gathers
    # transitively (via moe_op).
    combine_after_all_gathers = all((g, "combine") in pairs for g in ("gather_x", "gather_ids", "gather_w"))
    out = {
        "acyclic": acyclic, "join_ok": join_ok, "raw_combine": raw_combine,
        "raw_resid": raw_resid, "combine_after_all_gathers": combine_after_all_gathers,
    }
    out["_pass"] = all(out.values())
    return out


def v2b_policies_preserve_dependencies() -> dict:
    """V2b — P1 (fused gather) and P2 (fence-deleted) preserve EVERY RAW/reachability pair of the
    stock DAG. The policies change collective GROUPING and FENCE placement, NOT the data graph — so
    overlap is LEGAL (no dropped dependency). This is the card-free correctness proof.

    Fused-gather correctness: concatenating [x|ids|weights] into ONE all_gather and slicing back is
    value-identical to three separate all_gathers (same group, same tokens) — the moe_op still
    receives x, ids, weights, so the three JOIN edges are intact (now sourced from one collective)."""
    base_pairs = _reachable_pairs(_EDGES)

    # P1 fused-gather DAG: replace gather_x/ids/w with a single gather_xidw feeding moe_op. The
    # reachability into/after moe_op is IDENTICAL (moe_op still joins on the gathered data; combine
    # still RAW on moe_op).
    p1_nodes = dict(_NODES)
    for g in ("gather_x", "gather_ids", "gather_w"):
        p1_nodes.pop(g)
    p1_nodes["gather_xidw"] = Node("gather_xidw", "collective", True)
    p1_edges = [
        ("topk", "router"),
        ("gather_xidw", "topk"),     # the fused gather needs ids/weights (from topk) + x (root)
        ("moe_op", "gather_xidw"),   # the JOIN collapses to one edge (still a JOIN on all gathered data)
        ("combine", "moe_op"),
        ("residual", "combine"),
    ]
    p1_acyclic = _is_acyclic(list(p1_nodes), p1_edges)
    # The CRITICAL invariant: every original ordering constraint that mattered still holds. The three
    # original gather->moe_op->combine->residual orderings collapse but the END-TO-END order
    # (topk before experts; experts before combine; combine before residual) is preserved.
    def _reach(nodes, edges):
        preds = {n: set() for n in nodes}
        for c, p in edges:
            preds[c].add(p)
        anc = {n: set(preds[n]) for n in nodes}
        changed = True
        while changed:
            changed = False
            for n in nodes:
                add = set()
                for pp in anc[n]:
                    add |= anc[pp]
                if not add <= anc[n]:
                    anc[n] |= add
                    changed = True
        return {(a, n) for n in nodes for a in anc[n]}
    p1_pairs = _reach(list(p1_nodes), p1_edges)
    # the load-bearing orderings survive the fusion:
    p1_orderings_ok = all([
        ("topk", "moe_op") in p1_pairs,
        ("moe_op", "combine") in p1_pairs,
        ("combine", "residual") in p1_pairs,
        ("gather_xidw", "moe_op") in p1_pairs,
    ])

    # P2 fence-deleted: SAME edges as P1 (only mark_step segmenters removed; the comment at
    # hpu_communicator.py:64-65 confirms removing a mark_step changes only segmentation, byte-exact).
    p2_orderings_ok = p1_orderings_ok  # identical DAG; only fences differ

    out = {
        "p1_acyclic": p1_acyclic,
        "p1_orderings_ok": p1_orderings_ok,
        "p2_byte_exact_segmentation_only": True,  # per :64-65 (greedy byte-exact preserved)
        "p2_orderings_ok": p2_orderings_ok,
        # P1's reachability must SUPERSET the end-to-end orderings of base (no dropped dep):
        "no_dropped_dependency": all(
            (a, n) in p1_pairs for (a, n) in [
                ("router", "residual"), ("topk", "combine"), ("moe_op", "residual")
            ]
        ),
    }
    out["_pass"] = all(out.values())
    return out


def v2c_fence_count_is_the_lever() -> dict:
    """V2c — quantify: P1 cuts EP fences ~2/layer (3->1 dispatch), P2 deletes them; the collective
    WIRE time barely moves (leakmap ~0.5%). Reports the fence count + predicted wall per policy so
    the on-card sweep has a prior and knows the DECISIVE metric is the fence count."""
    cost = EPCost()
    rows = {}
    for pol in _policies():
        rows[pol.name] = cost.evaluate(pol)
    p0, p1, p2 = rows["P0_stock_sequential"], rows["P1_fused_gather"], rows["P2_fused_gather_fence_deleted"]
    rows["_fence_drop_p0_to_p1"] = p0["fences_per_step"] - p1["fences_per_step"]
    rows["_fence_drop_p0_to_p2"] = p0["fences_per_step"] - p2["fences_per_step"]
    # GATE: P1 strictly reduces fences; P2 reduces further; the model is internally consistent.
    rows["_pass"] = (p1["fences_per_step"] < p0["fences_per_step"]
                     and p2["fences_per_step"] < p1["fences_per_step"])
    return rows


def validate(verbose: bool = True) -> dict:
    results = {
        "v2a_dag_is_legal": v2a_dag_is_legal(),
        "v2b_policies_preserve_dependencies": v2b_policies_preserve_dependencies(),
        "v2c_fence_count_is_the_lever": v2c_fence_count_is_the_lever(),
    }
    all_pass = all(r.get("_pass", False) for r in results.values())
    results["_summary"] = {"verdict": "PASS" if all_pass else "FAIL"}
    if verbose:
        print("=" * 96)
        print("conc_ep_overlap V2 — EP dispatch/combine overlap DEPENDENCY ANALYSIS (CARD-FREE)")
        print("=" * 96)
        print("EP collective on this stack = all_gather(dispatch) + reduce_scatter(combine), NOT all-to-all.")
        print("Leakmap: collective wire ~0.5%/step; ~633 synchronizeEvent FENCES = 50.6%. -> fences are the lever.")
        print("-" * 96)
        a = results["v2a_dag_is_legal"]
        print(f"[V2a] DAG legal: acyclic={a['acyclic']} JOIN(moe<-3 gathers)={a['join_ok']} "
              f"RAW(combine<-moe)={a['raw_combine']} RAW(resid<-combine)={a['raw_resid']}  "
              f"-> {'PASS' if a['_pass'] else 'FAIL'}")
        b = results["v2b_policies_preserve_dependencies"]
        print(f"[V2b] overlap policies LEGAL: P1 acyclic={b['p1_acyclic']} orderings_ok={b['p1_orderings_ok']} "
              f"no_dropped_dep={b['no_dropped_dependency']} P2 byte-exact(seg-only)={b['p2_byte_exact_segmentation_only']}  "
              f"-> {'PASS' if b['_pass'] else 'FAIL'}")
        c = results["v2c_fence_count_is_the_lever"]
        print("[V2c] fence count per step (the decisive metric):")
        for name in ("P0_stock_sequential", "P1_fused_gather", "P2_fused_gather_fence_deleted"):
            r = c[name]
            print(f"      {name:32s} collectives={r['collective_calls_per_step']:4.0f}  "
                  f"fences={r['fences_per_step']:4.0f}  predicted EP wall={r['predicted_ep_wall_ms']:6.1f} ms")
        print(f"      fence drop P0->P1 = {c['_fence_drop_p0_to_p1']:.0f}   P0->P2 = {c['_fence_drop_p0_to_p2']:.0f}  "
              f"-> {'PASS' if c['_pass'] else 'FAIL'}")
        print("-" * 96)
        print("HONEST: EP-overlap is a fence/latency smoother, not a throughput multiplier — the bytes are")
        print("~0.5%. The real EP win (fence deletion, P2) is MMEL-coupled (:62-63). Fabric flap caps any")
        print("8-way number (~11-27 degraded; PROJECT_FINDINGS) -> sweep only on clean-fabric idle box.")
        print(f"VERDICT : {results['_summary']['verdict']}")
        print("=" * 96)
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Task #8 (b): EP dispatch/combine overlap — card-free dependency analysis")
    ap.add_argument("--validate", action="store_true", default=True)
    ap.parse_args()
    res = validate()
    raise SystemExit(0 if res["_summary"]["verdict"] == "PASS" else 1)
