#!/usr/bin/env python3
# ==================================================================================================
# reap_saliency.py  --  REAP-style routed-expert SALIENCY + droppable-set emitter for GLM-5.2.
#
# WAVE-2 calibrated expert-pruning, stage ① (CARD-FREE). Produces, per MoE layer, the set of
# routed experts that are SAFE TO DROP so the concurrency all-expert dequant pole shrinks
# (fused_moe_monolithic dequants ALL E local experts; E = w13_packed.shape[0], so fewer resident
# experts == proportionally smaller per-step MoE at c128). Stage ② = prune_experts.py (the .pt
# checkpoint transform) and/or expert_prune_patch.py (the reversible card-free QUALITY-GATE mask).
#
# WHY THIS DIFFERS FROM THE DEAD `top_k↓4` (ledger GAUDI2_TRIED_LEDGER.md:106): top_k↓4 cut per-TOKEN
# picks 8->4 at runtime and left the batch UNION untouched (other tokens still hit all 32 local) ->
# the all-expert dequant set never shrank (73.4ms, quality untested, bs=1 flag). This removes experts
# from the resident POPULATION so the union physically cannot include them, at EVERY batch size, and
# is gated on a measured perplexity curve. See also the CONFIRMED-untried REAP entry in
# Desktop/GAUDI2_UNTRIED.md:18.
#
# THE SALIENCY METRIC (REAP, arXiv 2510.13999-class router-weighted activation pruning):
#     s[e] = E_calib[ 1{e in top8(t)} * g_{t,e} * || expert_e(x_t) || ]
#   = how much routed-weight mass * output magnitude expert e contributes over the calibration set.
#   The dominant term is the routed-weight mass routed_mass[e] = sum_t g_{t,e}*1{e in top8}; the
#   ||expert_e(x_t)|| factor refines it (an expert that is selected but contributes a small-norm
#   output is even more droppable). Low-s experts are the long tail the always-on shared expert
#   (n_shared_experts=1) already covers.
#
# TWO SALIENCY SOURCES (this script is CARD-FREE either way -- it NEVER serves and NEVER touches a
# card):
#   (A) --dump <dir>   THE REAL SIGNAL. Consumes a per-layer saliency-accumulation file written by a
#                      brief on-card calibration run (the parallel session, or deferred). Format below.
#                      s[e] computed exactly from routed_mass[e] (+ act_norm[e] if present).
#   (B) --proxy        CARD-FREE FIRST CUT from the checkpoint alone (no forward, no card): per-expert
#                      gate-row L2 norm || gate.weight[e,:] || (selection propensity) folded with the
#                      learned aux-free routing bias e_score_correction_bias[e]. A PROXY for routed_mass
#                      (an expert whose gate row is weak + whose balance-bias is low is rarely top-8).
#                      Used to (i) preview prunability TODAY and (ii) sanity-rank before the dump lands.
#                      Reads ONLY the small gate tensors ([256,6144] bf16 + [256] f32 per layer,
#                      ~3MB/layer) via safetensors partial read -- it does NOT load the 310G of experts.
#
# THE PRUNE IS RANK-BALANCED WITHIN EACH EP-RANK 32-WINDOW (DEFAULT). Contiguous EP assigns rank r
# the experts [32r, 32r+32) (deepseek_v2.py: experts_min = ep_rank * num_local_experts). Pruning the
# lowest-saliency PER_WINDOW_N of EACH 32-window keeps every rank balanced at 32-N local both when the
# survivors are physically renumbered (prune_experts.py: 8 windows * 24 -> 192, 24/rank) AND when they
# are only masked (expert_prune_patch.py: 256 resident, 32-N routed/rank). PER_WINDOW_N=8 -> 256->192.
# (--global ranks across all 256 instead; valid only with the renumber transform, which rebalances to
# total//8 per rank regardless -- but within-window is the safe default that never over-prunes a region
# and keeps the no-renumber mask balanced too.)
#
# OUTPUT: a droppable-set JSON  { "meta": {...}, "drop": { "<layer>": [global_ids...] }, "keep": {...} }
# consumed by BOTH prune_experts.py (transform) and expert_prune_patch.py (mask). Plus a saliency table
# and the perplexity-vs-ratio SWEEP PLAN (the gate harness command; perplexity itself needs a forward,
# so it is populated on-card -- this script emits the exact ratios + command, never a fabricated number).
#
# CARD-FREE: `--selftest` and `--proxy --dry-run` need NO card and NO weights. `--proxy` reads only the
# tiny gate tensors. NOTHING here serves or benches.
# ==================================================================================================
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Optional

# GLM-5.2 structural constants (config.json ground truth).
N_ROUTED = 256          # n_routed_experts
TOP_K = 8               # num_experts_per_tok
EP_SIZE_DEFAULT = 8     # TP=8 expert-parallel -> 8 windows of 32
LOCAL_DEFAULT = N_ROUTED // EP_SIZE_DEFAULT   # 32 experts per EP-rank window
FIRST_K_DENSE = 3       # layers 0..2 are dense MLP (no experts)
NUM_HIDDEN = 78         # layers 0..77 main; layer 78 = MTP (nextn) head, its OWN expert pool
DEFAULT_CKPT = "/mnt/fastmodels/GLM-5.2-int4-experts-AutoRound"


# ==================================================================================================
# PURE CORE  (card-free, no torch / no safetensors -- the within-window selection + emission logic)
# ==================================================================================================
def window_of(global_id: int, local: int = LOCAL_DEFAULT) -> int:
    """EP-rank window index for a global expert id under contiguous EP (rank = id // local)."""
    return int(global_id) // int(local)


def select_drop_within_window(saliency: list[float], per_window_n: int,
                              local: int = LOCAL_DEFAULT) -> list[int]:
    """Return the GLOBAL ids to DROP: the lowest-`per_window_n`-saliency experts of EACH
    contiguous `local`-sized EP window. `saliency` is indexed by global id (len == n_experts).

    Balanced by construction: every window loses exactly per_window_n -> every EP rank keeps
    local-per_window_n. Deterministic tie-break by ascending (saliency, id) so a re-run is
    byte-identical. LOUD on a ragged expert count (must be a whole number of windows)."""
    n = len(saliency)
    if n % local != 0:
        raise ValueError(f"expert count {n} not divisible by EP window {local}")
    if not (0 <= per_window_n < local):
        raise ValueError(f"per_window_n={per_window_n} must be in [0,{local}) (keep >=1/window)")
    drop: list[int] = []
    for w in range(n // local):
        base = w * local
        ids = list(range(base, base + local))
        ids.sort(key=lambda e: (saliency[e], e))      # ascending saliency, id tie-break
        drop.extend(sorted(ids[:per_window_n]))
    return sorted(drop)


def select_drop_global(saliency: list[float], total_drop: int) -> list[int]:
    """Return the GLOBAL ids to DROP: the lowest-`total_drop`-saliency experts across ALL windows
    (valid only with the renumber transform, which rebalances per-rank by total count)."""
    n = len(saliency)
    if not (0 <= total_drop < n):
        raise ValueError(f"total_drop={total_drop} must be in [0,{n})")
    order = sorted(range(n), key=lambda e: (saliency[e], e))
    return sorted(order[:total_drop])


def survivor_renumber(drop_ids: set[int], n_experts: int = N_ROUTED) -> dict[int, int]:
    """OLD global id -> NEW contiguous id (0..n_survivor-1), survivors kept in ascending old-id
    order. Dropped ids map to nothing. This is the EXACT permutation prune_experts.py applies to
    the expert tensors AND the gate rows AND the bias, so routing stays consistent."""
    new = 0
    remap: dict[int, int] = {}
    for old in range(n_experts):
        if old in drop_ids:
            continue
        remap[old] = new
        new += 1
    return remap


def prunable_layers(num_hidden: int = NUM_HIDDEN, first_k_dense: int = FIRST_K_DENSE,
                    include_mtp: bool = True) -> list[int]:
    """MoE layer indices whose routed experts may be pruned. Dense band [0,first_k_dense) has NO
    experts (DeepseekV2MLP). Main MoE = [first_k_dense, num_hidden). The MTP/nextn layer
    (==num_hidden, its own expert pool) is included by default ONLY because n_routed_experts is a
    SINGLE global config value -- a consistent load needs the MTP pool pruned to the same count.
    (Its draft-accept may dip; that only affects SS spec, which is off at the c128 target. Use
    include_mtp=False to audit the main band alone.)"""
    layers = list(range(int(first_k_dense), int(num_hidden)))
    if include_mtp:
        layers.append(int(num_hidden))
    return layers


def build_droppable_set(saliency_by_layer: dict[int, list[float]], per_window_n: int,
                        mode: str = "within_window", local: int = LOCAL_DEFAULT,
                        meta: Optional[dict] = None) -> dict:
    """Assemble the droppable-set JSON consumed by prune_experts.py + expert_prune_patch.py.
    `saliency_by_layer`: {layer_idx: [s[e] for e in range(n_experts)]}."""
    drop: dict[str, list[int]] = {}
    keep: dict[str, list[int]] = {}
    n_experts = None
    for layer, sal in sorted(saliency_by_layer.items()):
        if n_experts is None:
            n_experts = len(sal)
        if len(sal) != n_experts:
            raise ValueError(f"layer {layer} has {len(sal)} experts, expected {n_experts}")
        if mode == "within_window":
            d = select_drop_within_window(sal, per_window_n, local)
        elif mode == "global":
            d = select_drop_global(sal, per_window_n * (n_experts // local))
        else:
            raise ValueError(f"unknown mode {mode!r} (want within_window|global)")
        drop[str(layer)] = d
        keep[str(layer)] = [e for e in range(n_experts) if e not in set(d)]
    n_keep = (n_experts - per_window_n * (n_experts // local)) if n_experts else 0
    m = {
        "n_routed_experts_src": n_experts,
        "n_routed_experts_dst": n_keep,
        "per_window_n": per_window_n,
        "ep_window": local,
        "mode": mode,
        "top_k": TOP_K,
        "layers_pruned": sorted(int(k) for k in drop),
    }
    if meta:
        m.update(meta)
    return {"meta": m, "drop": drop, "keep": keep}


def sweep_plan(ckpt: str, set_json: str, ratios=(8, 12, 16)) -> list[dict]:
    """The perplexity-vs-prune-ratio GATE PLAN. Perplexity needs a model forward (a card or heavy
    CPU), so this script NEVER fabricates it -- it emits the exact ratios + the on-card recipe (the
    REVERSIBLE mask, no 310G regen) that populates the table. Each ratio is a per_window_n
    (8->192, 12->160, 16->128 experts). Build a per-ratio set with reap_saliency --per-window-n,
    then serve the BASE champion with HPU_PRUNE_EXPERTS pointed at it and run the existing gates."""
    plan = []
    for n in ratios:
        dst = N_ROUTED - n * EP_SIZE_DEFAULT
        set_n = (set_json if n == 8 else
                 set_json.replace(".json", f"_n{n}.json") if set_json.endswith(".json")
                 else f"{set_json}_n{n}")
        plan.append({
            "per_window_n": n,
            "n_routed_dst": dst,
            "pct_pruned": round(100.0 * n * EP_SIZE_DEFAULT / N_ROUTED, 1),
            # 1) build this ratio's set  2) serve BASE ckpt + mask (reversible, no regen)
            #    via the champion container  3) coherence + perplexity logprob loop on the endpoint.
            "gate_cmd": (
                f"reap_saliency.py --proxy --per-window-n {n} --out {set_n}  # build this ratio's set; "
                f"add '-e HPU_PRUNE_EXPERTS=/models/{os.path.basename(set_n)}' to glm52-triple-c128 "
                f"MODEL_ENV, serve, then run the greedy coherence gate (France/2+2 as in "
                f"sweep_depth.sh) + a wikitext logprob-perplexity loop on the /v1 endpoint vs base"),
        })
    return plan


# ==================================================================================================
# SALIENCY SOURCES  (proxy = card-free checkpoint read; dump = on-card calibration accumulation)
# ==================================================================================================
def _moe_layers_in_ckpt(index_path: str) -> list[int]:
    idx = json.load(open(index_path))
    wm = idx["weight_map"]
    layers = set()
    for k in wm:
        m = re.match(r"model\.layers\.(\d+)\.mlp\.experts\.0\.", k)
        if m:
            layers.add(int(m.group(1)))
    return sorted(layers)


def proxy_saliency(ckpt: str, include_mtp: bool = True) -> dict[int, list[float]]:
    """CARD-FREE proxy s[e] from the checkpoint's GATE tensors ONLY (no expert weights, no forward).

    proxy[e] = || gate.weight[e,:] ||_2   (selection propensity -- a weak gate row can never make
                                           expert e's logit large, so it is rarely in top-8),
    reported alongside the learned aux-free e_score_correction_bias[e]. The combined ranking key is
    the gate-row norm RANK blended with the bias RANK (both higher == more salient). This is a PROXY
    for the routed-weight mass; the --dump path is authoritative. Reads ~3MB/layer (gate.weight
    [256,6144] bf16 + bias [256] f32) via safetensors partial read -- the 310G of int4 experts are
    NEVER opened."""
    import torch                              # noqa: F401  (only needed for the real read)
    from safetensors import safe_open

    index_path = os.path.join(ckpt, "model.safetensors.index.json")
    idx = json.load(open(index_path))
    wm = idx["weight_map"]
    layers = prunable_layers(include_mtp=include_mtp)
    # Map each needed gate tensor to its shard, then open each shard once.
    want: dict[int, dict[str, str]] = {}
    for L in layers:
        wkey = f"model.layers.{L}.mlp.gate.weight"
        bkey = f"model.layers.{L}.mlp.gate.e_score_correction_bias"
        if wkey not in wm:
            continue
        want[L] = {"w": wkey, "w_shard": wm[wkey]}
        if bkey in wm:
            want[L]["b"] = bkey
            want[L]["b_shard"] = wm[bkey]
    # group tensor reads by shard to minimize file opens
    by_shard: dict[str, list[tuple[int, str, str]]] = {}
    for L, d in want.items():
        by_shard.setdefault(d["w_shard"], []).append((L, "w", d["w"]))
        if "b" in d:
            by_shard.setdefault(d["b_shard"], []).append((L, "b", d["b"]))
    rownorm: dict[int, "torch.Tensor"] = {}
    bias: dict[int, "torch.Tensor"] = {}
    for shard, items in by_shard.items():
        with safe_open(os.path.join(ckpt, shard), framework="pt", device="cpu") as f:
            for L, kind, key in items:
                t = f.get_tensor(key)
                if kind == "w":
                    rownorm[L] = t.float().norm(dim=1)        # [256] per-expert gate-row L2
                else:
                    bias[L] = t.float()                        # [256] aux-free routing bias
    sal: dict[int, list[float]] = {}
    for L in want:
        rn = rownorm[L]
        n = rn.shape[0]
        # blended ascending-rank score: experts with BOTH a weak gate row AND a low balance bias
        # are the least salient. Rank each signal to [0,1], average; higher == keep.
        def _rank01(v):
            order = sorted(range(n), key=lambda e: float(v[e]))
            r = [0.0] * n
            for pos, e in enumerate(order):
                r[e] = pos / max(1, n - 1)
            return r
        rr = _rank01(rn)
        if L in bias:
            br = _rank01(bias[L])
            sal[L] = [0.5 * rr[e] + 0.5 * br[e] for e in range(n)]
        else:
            sal[L] = rr
    return sal


def dump_saliency(dump_dir: str, include_mtp: bool = True) -> dict[int, list[float]]:
    """THE REAL REAP SIGNAL. Consume per-layer saliency-accumulation files written by an on-card
    calibration run. Expected layout (one JSON or .pt per layer, or a single combined .json):

      <dump_dir>/saliency.json  ==  { "<layer>": { "routed_mass": [256 floats],
                                                    "act_norm":    [256 floats]   # OPTIONAL
                                                  }, ... }

      routed_mass[e] = sum over calib tokens t of  g_{t,e} * 1{e in top8(t)}   (renormalized gate
                       weight routed to e; THE dominant REAP term)
      act_norm[e]    = sum_t g_{t,e} * || expert_e(x_t) ||   (OPTIONAL refinement; if absent,
                       s[e] = routed_mass[e])

    s[e] = act_norm[e] if present and nonzero else routed_mass[e]. The hook that produces this is a
    forward accumulation over ~128 pile-10k sequences -- card-free to POST-PROCESS here; only the
    accumulation forward touches a card. This function does NOT run a forward."""
    combined = os.path.join(dump_dir, "saliency.json")
    if os.path.isfile(combined):
        raw = json.load(open(combined))
    else:
        raw = {}
        for fn in sorted(os.listdir(dump_dir)):
            if not fn.endswith(".json"):
                continue
            m = re.search(r"(\d+)", fn)
            if not m:
                continue
            raw[m.group(1)] = json.load(open(os.path.join(dump_dir, fn)))
    if not raw:
        raise RuntimeError(f"no saliency dump found under {dump_dir} "
                           f"(want saliency.json or per-layer <idx>.json)")
    keep_layers = set(prunable_layers(include_mtp=include_mtp))
    sal: dict[int, list[float]] = {}
    for k, d in raw.items():
        L = int(k)
        if L not in keep_layers:
            continue
        rm = [float(x) for x in d["routed_mass"]]
        an = d.get("act_norm")
        if an and any(float(x) != 0.0 for x in an):
            sal[L] = [float(x) for x in an]
        else:
            sal[L] = rm
    return sal


# ==================================================================================================
# TABLE FORMATTING
# ==================================================================================================
def format_saliency_table(sal_by_layer: dict[int, list[float]], per_window_n: int,
                          local: int = LOCAL_DEFAULT, max_layers: int = 8) -> str:
    """Per-layer: the drop/keep saliency boundary (the gap between the highest DROPPED and lowest
    KEPT expert per window, averaged) -- a STEEP gap == cleanly prunable; a FLAT gap == risky.
    This is the card-free read on whether 256->192 is safe BEFORE the perplexity gate."""
    lines = []
    lines.append(f"{'layer':>5} {'drop_max_s':>11} {'keep_min_s':>11} {'gap':>8} "
                 f"{'mean_drop_s':>11} {'mean_keep_s':>11}")
    gaps = []
    shown = 0
    for L, sal in sorted(sal_by_layer.items()):
        d = set(select_drop_within_window(sal, per_window_n, local))
        drop_s = [sal[e] for e in range(len(sal)) if e in d]
        keep_s = [sal[e] for e in range(len(sal)) if e not in d]
        if not drop_s or not keep_s:
            continue
        dmax, kmin = max(drop_s), min(keep_s)
        gap = kmin - dmax
        gaps.append(gap)
        if shown < max_layers:
            lines.append(f"{L:>5} {dmax:>11.4f} {kmin:>11.4f} {gap:>8.4f} "
                         f"{sum(drop_s)/len(drop_s):>11.4f} {sum(keep_s)/len(keep_s):>11.4f}")
            shown += 1
    if gaps:
        avg = sum(gaps) / len(gaps)
        npos = sum(1 for g in gaps if g >= 0)
        lines.append(f"... ({len(gaps)} layers)  mean keep/drop gap = {avg:+.4f}  "
                     f"(layers with clean nonneg gap: {npos}/{len(gaps)})")
    return "\n".join(lines)


# ==================================================================================================
# CLI
# ==================================================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="REAP routed-expert saliency + droppable-set (card-free)")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT, help="GLM-5.2 int4 checkpoint dir")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--proxy", action="store_true",
                     help="CARD-FREE proxy saliency from gate tensors only (preview / first cut)")
    src.add_argument("--dump", metavar="DIR",
                     help="REAL REAP saliency from an on-card calibration accumulation dir")
    ap.add_argument("--per-window-n", type=int, default=8,
                    help="experts to DROP per 32-EP-window (8 -> 256->192)")
    ap.add_argument("--mode", choices=["within_window", "global"], default="within_window")
    ap.add_argument("--no-mtp", action="store_true", help="exclude the layer-78 MTP pool")
    ap.add_argument("--out", default=None, help="write droppable-set JSON here")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="with --proxy: list what WOULD be read; do not open weights")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()

    if not args.proxy and not args.dump:
        ap.error("choose a saliency source: --proxy (card-free) or --dump <dir> (real)")

    include_mtp = not args.no_mtp
    if args.dry_run and args.proxy:
        index_path = os.path.join(args.ckpt, "model.safetensors.index.json")
        layers = _moe_layers_in_ckpt(index_path)
        print(f"[dry-run] MoE layers in ckpt: {layers}")
        print(f"[dry-run] would read gate.weight + e_score_correction_bias for "
              f"{len(prunable_layers(include_mtp=include_mtp))} prunable layers "
              f"(~3MB/layer; experts NEVER opened).")
        return 0

    if args.proxy:
        print(f"[reap] CARD-FREE PROXY saliency from gate tensors of {args.ckpt} ...",
              file=sys.stderr)
        sal = proxy_saliency(args.ckpt, include_mtp=include_mtp)
        note = ("PROXY (gate-row-norm x aux-bias rank). Authoritative ranking needs --dump from an "
                "on-card calibration run; treat this as a prunability PREVIEW.")
    else:
        print(f"[reap] REAP saliency from on-card dump {args.dump} ...", file=sys.stderr)
        sal = dump_saliency(args.dump, include_mtp=include_mtp)
        note = "REAP routed-weight-mass (+act-norm if dumped)."

    print(f"\n=== GLM-5.2 routed-expert saliency ({note}) ===")
    print(f"layers scored: {len(sal)}  per_window_n={args.per_window_n}  mode={args.mode}")
    print(format_saliency_table(sal, args.per_window_n))

    dset = build_droppable_set(sal, args.per_window_n, mode=args.mode,
                               meta={"source": "proxy" if args.proxy else "dump",
                                     "ckpt": args.ckpt, "note": note})
    m = dset["meta"]
    print(f"\ndroppable-set: {m['n_routed_experts_src']} -> {m['n_routed_experts_dst']} experts "
          f"({100.0*(m['n_routed_experts_src']-m['n_routed_experts_dst'])/m['n_routed_experts_src']:.1f}% pruned), "
          f"{len(m['layers_pruned'])} layers.")

    print("\n=== perplexity-vs-prune-ratio GATE PLAN (populate on-card; never fabricated here) ===")
    set_path = args.out or "<set.json>"
    for row in sweep_plan(args.ckpt, set_path):
        print(f"  per_window_n={row['per_window_n']:>2}  -> {row['n_routed_dst']:>3} experts "
              f"({row['pct_pruned']:>4}% pruned)   gate: {row['gate_cmd']}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(dset, f, indent=1)
        print(f"\n[reap] wrote droppable-set -> {args.out}")
    else:
        print("\n[reap] (no --out: droppable-set not written; add --out set.json to persist)")
    return 0


# ==================================================================================================
# CARD-FREE SELF-TEST
# ==================================================================================================
def _selftest() -> int:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  ok:   " if cond else "  FAIL: ") + msg)
        if not cond:
            ok = False

    # within-window selection: 64 experts, 2 windows of 32, drop 8/window -> 16 dropped, balanced.
    sal = [float(i) for i in range(64)]          # ascending saliency == id
    d = select_drop_within_window(sal, 8, local=32)
    check(d == list(range(0, 8)) + list(range(32, 40)),
          f"within-window drops lowest 8 of EACH 32-window (got {d})")
    check(len(d) == 16, "balanced: 8+8 dropped")
    # window balance: every window loses exactly per_window_n
    from collections import Counter
    wc = Counter(window_of(e, 32) for e in d)
    check(wc[0] == 8 and wc[1] == 8, f"each EP window loses exactly 8 (got {dict(wc)})")

    # tie-break determinism (all equal saliency -> lowest ids dropped, stable)
    d2 = select_drop_within_window([1.0] * 64, 8, 32)
    check(d2 == list(range(0, 8)) + list(range(32, 40)), "ties -> lowest ids, deterministic")

    # global mode
    dg = select_drop_global([float(i) for i in range(64)], 16)
    check(dg == list(range(16)), f"global drops the 16 lowest overall (got {dg[:4]}..)")

    # survivor renumber: drop {0,1, 32,33} of 64 -> survivors renumber 0..59 contiguously
    remap = survivor_renumber({0, 1, 32, 33}, 64)
    check(len(remap) == 60, "60 survivors after dropping 4")
    check(remap[2] == 0 and remap[3] == 1, "first survivor (old 2) -> new 0")
    check(remap[34] == 30, f"old 34 -> new 30 (2 dropped below 32 + 2 below 34... 34-4=30) (got {remap[34]})")
    check(0 not in remap and 32 not in remap, "dropped ids absent from remap")
    # renumber preserves WITHIN-WINDOW locality for per_window_n: dropping 8/window of 256 keeps
    # old window r's survivors contiguous in new ids [24r,24r+24) -> target rank r == source window r.
    drop256 = set(select_drop_within_window([float(i) for i in range(256)], 8, 32))
    rm = survivor_renumber(drop256, 256)
    win1_survivors_new = sorted(rm[e] for e in range(32, 64) if e in rm)
    check(win1_survivors_new == list(range(24, 48)),
          f"old window 1 survivors -> new ids 24..47 (target rank 1) (got {win1_survivors_new[:3]}..)")

    # prunable layers: dense band excluded, main 3..77, MTP 78 toggle
    pl = prunable_layers(78, 3, include_mtp=True)
    check(pl[0] == 3 and pl[-1] == 78 and len(pl) == 76, f"prunable incl MTP = 3..78 (got {len(pl)})")
    pl2 = prunable_layers(78, 3, include_mtp=False)
    check(pl2[-1] == 77 and len(pl2) == 75, "prunable excl MTP = 3..77 (75 layers)")
    check(0 not in pl and 2 not in pl, "dense band 0..2 never prunable")

    # build_droppable_set end-to-end on 2 synthetic layers of 256
    sal256 = {5: [float(i % 256) for i in range(256)],
              6: [float((i * 7) % 256) for i in range(256)]}
    dset = build_droppable_set(sal256, 8)
    check(dset["meta"]["n_routed_experts_dst"] == 192, "256 - 8*8 = 192 kept")
    check(all(len(dset["drop"][k]) == 64 for k in dset["drop"]), "64 dropped/layer")
    check(all(len(dset["keep"][k]) == 192 for k in dset["keep"]), "192 kept/layer")
    # drop+keep partition exactly
    for k in dset["drop"]:
        union = set(dset["drop"][k]) | set(dset["keep"][k])
        check(union == set(range(256)) and not (set(dset["drop"][k]) & set(dset["keep"][k])),
              f"layer {k}: drop|keep partitions 0..255 exactly")

    # ragged / bad inputs are LOUD
    for bad in (lambda: select_drop_within_window([0.0] * 30, 8, 32),    # not divisible
                lambda: select_drop_within_window([0.0] * 64, 32, 32),   # keep 0/window
                lambda: select_drop_within_window([0.0] * 64, -1, 32)):  # negative
        try:
            bad(); check(False, "bad input should raise")
        except ValueError:
            check(True, "bad input raises ValueError (LOUD)")

    # sweep_plan emits ratios + a command, never a perplexity number
    plan = sweep_plan("/ckpt", "set.json")
    check(len(plan) == 3 and all("gate_cmd" in r and "ppl" not in r for r in plan),
          "sweep plan emits ratios+command, no fabricated perplexity")
    check(plan[0]["n_routed_dst"] == 192 and plan[2]["n_routed_dst"] == 128,
          "sweep covers 192 (n=8) .. 128 (n=16)")

    print("\nSELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
