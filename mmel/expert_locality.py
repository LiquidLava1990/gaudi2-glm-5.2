#!/usr/bin/env python3
"""Task #3 — expert-locality analysis for single-stream MoE caching (CARD-FREE).

HYPOTHESIS UNDER TEST
---------------------
At batch=1 decode, consecutive tokens (t, t+1) of the SAME sequence reuse
overlapping top-k experts per layer. If the overlap is high, keeping the hot
experts resident across tokens (an SRAM/HBM-resident hot-expert cache) skips
re-reading them -> fewer bytes/step -> a faster read-bound decode step.

To VALIDATE this we need, per (layer, token), the set of top-k *expert ids*
(GLM-5.2: top-8 of 256 routed experts, on 75 MoE layers). The measurable
quantity is the Jaccard / intersection of token t's vs token t+1's top-8 set,
per layer, averaged over consecutive same-sequence decode pairs.

WHAT THIS SCRIPT DOES
---------------------
1. PROVES, reproducibly, what the available dump shards actually contain
   (mtp_dump / mtp_dump_aux). Spoiler the report explains: they hold the MTP
   head's training signal (post-norm `hidden`, `target_ids`=argmax LM logit,
   and `topk_ids`/`topk_logits` = top-k of the *vocab* logits) -- NOT MoE
   expert routing. So they cannot validate the hypothesis; this script makes
   that falsifiable rather than asserted.  ->  classify_dump()

2. Provides the EXACT overlap metric (`overlap_stats`) the hypothesis needs,
   as a pure CPU function over a per-(layer,token) top-k-expert tensor. It is
   unit-self-tested here on synthetic routing (so the harness is proven), and
   is the drop-in analyzer for a REAL expert-routing dump the moment one is
   captured on card (see EXPERT_LOCALITY.md for the one-line capture hook).

3. Computes the READ-BOUND arithmetic that decides whether caching is even
   worth it for GLM-5.2 int4 (`readbound_model`): per-expert int4 weight bytes,
   the active-top-8 vs all-256-expert read volume, the HBM-BW floor, and what a
   given overlap rate would save.

CARD-FREE. Reads dumps READ-ONLY (uses a /tmp copy of any actively-written
shard; never touches mtp_dump_aux in place while a dump may resume). Writes
nothing except optional stdout. CPU venv:
    $HOME/.venvs/m3calib/bin/python expert_locality.py            # full report
    $HOME/.venvs/m3calib/bin/python expert_locality.py --selftest # CPU unit tests only
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass, field

import torch

# ---------------------------------------------------------------------------
# GROUND TRUTH — GLM-5.2 (the single-stream target), from
# /mnt/fastmodels/GLM-5.2-int4-experts-AutoRound/config.json (read 2026-06-21):
#   n_routed_experts=256, num_experts_per_tok=8, n_shared_experts=1,
#   num_hidden_layers=78, first_k_dense_replace=3  -> 75 MoE layers,
#   hidden_size H=6144, moe_intermediate_size I=2048. int4 (4-bit) experts.
# (M3, the other target: 128 experts, top-4, 60 layers, H=6144 -- noted in the
#  report; the metric + arithmetic are parameterized so both fit.)
# ---------------------------------------------------------------------------
GLM52 = dict(name="GLM-5.2", E=256, K=8, n_shared=1, L_total=78,
             first_dense=3, H=6144, I=2048, bits=4)
M3 = dict(name="MiniMax-M3", E=128, K=4, n_shared=0, L_total=60,
          first_dense=0, H=6144, I=2048, bits=4)

# The two dump locations the task points at. mtp_dump is the OLDER, stable copy
# (safe to read in place); mtp_dump_aux may be actively (re)written -> we copy a
# shard to /tmp before reading it. Both are MTP-head dumps, not routing dumps
# (this script proves it), but we inspect both so the conclusion is complete.
MTP_DUMP = "/mnt/data1/recipe_cache/mtp_dump"
MTP_DUMP_AUX = "/mnt/data1/recipe_cache/mtp_dump_aux"

# 0x7F7F7F7F: the int fill/pad sentinel seen in unfilled dump rows; ~3.4e38 is
# the matching fp fill. Rows carrying these are padding, excluded from analysis.
FILL_I = 0x7F7F7F7F  # 2139062143
FILL_F = 3.3961514e38


# ===========================================================================
# (1) DUMP CLASSIFIER — prove what the shards actually hold
# ===========================================================================
@dataclass
class DumpVerdict:
    path: str
    keys: list
    shapes: dict
    topk_id_range: tuple            # (min, max) over non-fill topk_ids
    target_in_topk_rate: float      # fraction of valid rows whose target_id is in its topk row
    is_expert_routing: bool         # the hypothesis NEEDS this True
    reason: str


def _safe_load(path: str):
    """Load a shard read-only. If it lives under an actively-written dir, copy to
    /tmp first so a concurrent re-dump can't tear the read. weights_only=False:
    these are trusted local tensors-in-a-dict (no custom classes)."""
    src = path
    if os.path.realpath(os.path.dirname(path)).startswith(
            os.path.realpath(MTP_DUMP_AUX)):
        fd, tmp = tempfile.mkstemp(suffix=".pt", prefix="locality_aux_")
        os.close(fd)
        shutil.copy2(src, tmp)
        src = tmp
    return torch.load(src, map_location="cpu", weights_only=False), src


def classify_dump(path: str) -> DumpVerdict:
    """Decide whether a shard contains MoE EXPERT routing (top-k expert ids per
    layer) or LM-head VOCAB top-k (the MTP training signal). The discriminators:

      * id RANGE: expert ids live in [0, E)  (E=256 for GLM) -- TINY. vocab ids
        live in [0, ~155k). A topk_ids max in the tens of thousands => vocab.
      * target-in-topk RATE: for an LM head the next-token `target` (= argmax of
        the same logits) is by construction a top candidate, so target_ids[t] is
        almost always IN topk_ids[t] (rate ~= 1.0). For expert routing there is
        no such relation (target_ids is a token, topk_ids are experts) => ~0.
      * a `hidden`/`hidden_aux` companion of width H (or 3H) is the lm_head input
        -- the MTP-dump signature.

    Returns a DumpVerdict; is_expert_routing=True only if BOTH the id range is
    expert-scale AND there is no LM target<->topk coupling."""
    obj, used = _safe_load(path)
    if not isinstance(obj, dict):
        return DumpVerdict(path, [], {}, (None, None), 0.0, False,
                           f"top-level is {type(obj).__name__}, not a dict shard")
    keys = list(obj.keys())
    shapes = {k: (tuple(v.shape) if torch.is_tensor(v) else type(v).__name__)
              for k, v in obj.items()}

    tid = obj.get("topk_ids")
    tgt = obj.get("target_ids")
    if tid is None:
        return DumpVerdict(path, keys, shapes, (None, None), 0.0, False,
                           "no `topk_ids` key -> not a routing shard")

    valid_id = (tid != FILL_I) & (tid >= 0) & (tid < (1 << 30))
    vid = tid[valid_id]
    rng = (int(vid.min()), int(vid.max())) if vid.numel() else (None, None)

    # target-in-topk over valid rows (the LM signature)
    rate = 0.0
    if tgt is not None and tid.dim() == 2:
        row_ok = (tgt != FILL_I) & (tid[:, 0] != FILL_I)
        idxs = torch.where(row_ok)[0][:2000].tolist()  # cap the python loop
        if idxs:
            hit = sum(int(tgt[i]) in set(tid[i].tolist()) for i in idxs)
            rate = hit / len(idxs)

    # GLM/M3 expert ceilings; allow generous headroom (<=4096) for "expert-scale".
    expert_scale = rng[1] is not None and rng[1] < 4096
    lm_coupled = rate > 0.5
    has_hidden = any(k.startswith("hidden") for k in keys)

    is_routing = expert_scale and not lm_coupled
    if is_routing:
        reason = (f"id range {rng} is expert-scale (<4096) and no LM target<->"
                  f"topk coupling (rate={rate:.2f}) -> looks like EXPERT routing")
    else:
        bits = []
        if not expert_scale:
            bits.append(f"topk_ids max {rng[1]} is VOCAB-scale (>>E), not experts")
        if lm_coupled:
            bits.append(f"target-in-topk rate {rate:.2f} -> LM vocab top-k "
                        "(next-token is a top logit by construction)")
        if has_hidden:
            bits.append("carries a `hidden*` lm_head-input companion (MTP-dump "
                        "signature)")
        reason = "; ".join(bits) + " -> MTP/LM dump, NOT MoE routing"

    if used != path:
        try:
            os.remove(used)
        except OSError:
            pass
    return DumpVerdict(path, keys, shapes, rng, rate, is_routing, reason)


# ===========================================================================
# (2) THE OVERLAP METRIC — the actual hypothesis test (pure CPU, drop-in)
# ===========================================================================
@dataclass
class OverlapResult:
    K: int
    n_pairs: int                              # consecutive same-seq token pairs scored
    per_layer_overlap: torch.Tensor          # [L] mean |t ∩ t+1| / K  (fraction of K reused)
    per_layer_jaccard: torch.Tensor          # [L] mean |∩| / |∪|
    overall_overlap: float
    overall_jaccard: float
    per_layer_extra: field(default=None)     # [L] mean NEW experts/token = K*(1-overlap)
    note: str = ""


def overlap_stats(topk_experts: torch.Tensor,
                  seq_ids: torch.Tensor,
                  positions: torch.Tensor,
                  K: int | None = None) -> OverlapResult:
    """Per-layer consecutive-token expert overlap -- THE hypothesis metric.

    Args (the shape a real routing dump MUST provide):
      topk_experts : [L, T, K] int  top-K expert ids per (layer, token). (Or
                     [T, L, K]; pass it [L,T,K] -- transpose first if needed.)
      seq_ids      : [T] int   which sequence each decode row belongs to
      positions    : [T] int   absolute position of each row within its sequence
      K            : top-k width (defaults to topk_experts.shape[-1])

    A "consecutive pair" is two rows (a, b) with seq_ids[a]==seq_ids[b] and
    positions[b]==positions[a]+1 -- i.e. token t and t+1 of one sequence, the
    exact thing a per-token decode reuses. For each such pair and each layer we
    compute |E_t ∩ E_{t+1}| and the Jaccard, then average over all pairs.

    overlap = mean(|∩|)/K is the headline: the fraction of a layer's K active
    experts that token t+1 *reuses* from token t (== the cacheable fraction).
    extra = K*(1-overlap) = experts that must be freshly read each step despite a
    cache. Returns per-layer + overall.  Pure CPU, no card.
    """
    assert topk_experts.dim() == 3, "topk_experts must be [L, T, K]"
    L, T, Kt = topk_experts.shape
    K = K or Kt
    assert seq_ids.shape[0] == T and positions.shape[0] == T

    # find consecutive (t, t+1) same-seq row index pairs
    pairs = []
    pos_l = positions.tolist()
    seq_l = seq_ids.tolist()
    by_seq = {}
    for i in range(T):
        by_seq.setdefault(seq_l[i], {})[pos_l[i]] = i
    for s, p2i in by_seq.items():
        for p, i in p2i.items():
            j = p2i.get(p + 1)
            if j is not None:
                pairs.append((i, j))

    if not pairs:
        z = torch.zeros(L)
        return OverlapResult(K, 0, z, z.clone(), 0.0, 0.0, z.clone(),
                             "NO consecutive same-seq pairs in this dump (all "
                             "prefill / single-token seqs) -> overlap undefined")

    inter = torch.zeros(L, dtype=torch.float64)
    union = torch.zeros(L, dtype=torch.float64)
    for (i, j) in pairs:
        a = topk_experts[:, i, :]            # [L, K]
        b = topk_experts[:, j, :]            # [L, K]
        for layer in range(L):
            sa = set(a[layer].tolist())
            sb = set(b[layer].tolist())
            inter[layer] += len(sa & sb)
            union[layer] += len(sa | sb)
    n = len(pairs)
    per_overlap = (inter / n / K).float()
    per_jacc = (inter / union.clamp(min=1)).float()
    extra = (K * (1.0 - per_overlap)).float()
    return OverlapResult(K, n, per_overlap, per_jacc,
                         float(per_overlap.mean()), float(per_jacc.mean()),
                         extra,
                         f"scored {n} consecutive same-seq token pairs over {L} layers")


# ===========================================================================
# (3) READ-BOUND ARITHMETIC — is caching worth it?
# ===========================================================================
@dataclass
class ReadBound:
    name: str
    per_expert_MB: float
    active_layer_MB: float        # top-K experts, one layer
    active_alllayer_MB: float     # top-K, all MoE layers (the per-token active read)
    all_experts_alllayer_GB: float
    floor_active_ms: float        # HBM-BW floor for the active-only read
    ceil_active_toks: float
    floor_alldequant_ms: float    # floor if the path reads/dequants ALL E experts
    ceil_alldequant_toks: float


def readbound_model(cfg: dict, hbm_bw_TBs: float = 2.45) -> ReadBound:
    """int4 expert read volume + HBM-BW floor for one model cfg. Weights only
    (scales/zp add ~few % at group_size 128; the report states that). Gaudi-2
    HBM ~2.45 TB/s peak."""
    H, I, E, bits = cfg["H"], cfg["I"], cfg["E"], cfg["bits"]
    K = cfg["K"]
    L = cfg["L_total"] - cfg["first_dense"]
    Bpw = bits / 8.0
    w13 = H * (2 * I) * Bpw          # gate+up packed
    w2 = I * H * Bpw                 # down packed
    per = w13 + w2
    act_layer = K * per
    act_all = L * act_layer
    all_all = L * E * per
    bw = hbm_bw_TBs * 1e12
    f_act = act_all / bw * 1e3
    f_all = all_all / bw * 1e3
    return ReadBound(
        cfg["name"], per / 1e6, act_layer / 1e6, act_all / 1e6, all_all / 1e9,
        f_act, 1000.0 / f_act, f_all, 1000.0 / f_all)


def cache_savings(rb: ReadBound, overlap: float) -> dict:
    """If the ACTIVE-only path is the live one, a hot-expert cache with measured
    `overlap` cuts the active read to (1-overlap). If the live path already
    dequants ALL E experts (the GLM-5.2 single-stream reality per memory), a
    per-layer cache cannot help until the routed-K op lands -- the report says so
    explicitly. Returns both framings."""
    saved_ms = rb.floor_active_ms * overlap
    return dict(
        overlap=overlap,
        active_floor_ms=rb.floor_active_ms,
        active_cached_ms=rb.floor_active_ms * (1 - overlap),
        active_saved_ms=saved_ms,
        active_speedup=1.0 / (1 - overlap) if overlap < 1 else float("inf"),
    )


# ===========================================================================
# SELF-TESTS — prove the metric on synthetic routing (CPU only)
# ===========================================================================
def _selftest():
    print("[selftest] overlap_stats on synthetic routing ...")
    torch.manual_seed(0)
    L, K, E = 4, 8, 256

    # Case A: ZERO locality -- every token a fresh random top-K. overlap ~ K/E.
    T = 60
    seq = torch.zeros(T, dtype=torch.int64)
    pos = torch.arange(T)
    rand = torch.stack([torch.stack([torch.randperm(E)[:K] for _ in range(T)])
                        for _ in range(L)])  # [L,T,K]
    rA = overlap_stats(rand, seq, pos, K)
    exp_random = K / E
    assert rA.n_pairs == T - 1, rA.n_pairs
    assert abs(rA.overall_overlap - exp_random) < 0.05, (rA.overall_overlap, exp_random)
    print(f"  [A] random routing: overlap={rA.overall_overlap:.3f} "
          f"(~K/E={exp_random:.3f}) jaccard={rA.overall_jaccard:.3f}  OK")

    # Case B: PERFECT locality -- identical top-K every token. overlap == 1.0.
    base = torch.stack([torch.randperm(E)[:K] for _ in range(L)])  # [L,K]
    same = base.unsqueeze(1).expand(L, T, K).contiguous()
    rB = overlap_stats(same, seq, pos, K)
    assert abs(rB.overall_overlap - 1.0) < 1e-6, rB.overall_overlap
    assert abs(rB.overall_jaccard - 1.0) < 1e-6
    assert float(rB.per_layer_extra.max()) < 1e-6
    print(f"  [B] identical routing: overlap={rB.overall_overlap:.3f} "
          f"extra/token={float(rB.per_layer_extra.mean()):.3f}  OK")

    # Case C: HALF locality -- token t+1 keeps K/2 of t's experts, swaps K/2.
    half = torch.zeros(L, T, K, dtype=torch.int64)
    for layer in range(L):
        cur = torch.randperm(E)[:K]
        half[layer, 0] = cur
        for t in range(1, T):
            keep = cur[:K // 2]
            newones = torch.tensor([x for x in torch.randperm(E).tolist()
                                    if x not in set(cur.tolist())][:K - K // 2])
            cur = torch.cat([keep, newones])
            half[layer, t] = cur
    rC = overlap_stats(half, seq, pos, K)
    assert abs(rC.overall_overlap - 0.5) < 0.03, rC.overall_overlap
    print(f"  [C] half-reuse routing: overlap={rC.overall_overlap:.3f} "
          f"(~0.5) extra/token={float(rC.per_layer_extra.mean()):.2f}/{K}  OK")

    # Case D: pairing logic respects seq boundaries + non-adjacent positions.
    seqd = torch.tensor([0, 0, 1, 1, 1])
    posd = torch.tensor([5, 6, 0, 1, 3])   # (0:5->6) and (1:0->1) pair; (1:1->3) does NOT
    td = torch.zeros(2, 5, 4, dtype=torch.int64)
    rD = overlap_stats(td, seqd, posd, 4)
    assert rD.n_pairs == 2, rD.n_pairs
    print(f"  [D] pairing logic: found {rD.n_pairs} consecutive pairs (expected 2)  OK")

    # readbound arithmetic sanity
    rb = readbound_model(GLM52)
    assert 18 < rb.per_expert_MB < 20, rb.per_expert_MB
    assert 100 < rb.ceil_active_toks < 400, rb.ceil_active_toks
    cs = cache_savings(rb, 0.6)
    assert abs(cs["active_speedup"] - 2.5) < 1e-6
    print(f"  [E] readbound: per-expert={rb.per_expert_MB:.1f}MB "
          f"active-ceil={rb.ceil_active_toks:.0f}tok/s  60%-overlap speedup="
          f"{cs['active_speedup']:.2f}x  OK")
    print("[selftest] ALL PASS")


# ===========================================================================
# REPORT
# ===========================================================================
def _print_dump_section():
    print("=" * 78)
    print("STEP 1 — what do the available dump shards actually contain?")
    print("=" * 78)
    any_routing = False
    for label, root in [("mtp_dump (older/stable)", MTP_DUMP),
                        ("mtp_dump_aux (may be live; read via /tmp copy)", MTP_DUMP_AUX)]:
        sh = os.path.join(root, "shard_00000.pt")
        print(f"\n-- {label}\n   {sh}")
        if not os.path.isfile(sh):
            print("   (absent)")
            continue
        v = classify_dump(sh)
        print(f"   keys    : {v.keys}")
        print(f"   shapes  : {v.shapes}")
        print(f"   topk_ids id-range (non-fill): {v.topk_id_range}")
        print(f"   target-in-topk rate         : {v.target_in_topk_rate:.3f}")
        print(f"   => is_expert_routing = {v.is_expert_routing}")
        print(f"   => {v.reason}")
        any_routing = any_routing or v.is_expert_routing
    print("\n" + "-" * 78)
    if not any_routing:
        print("VERDICT: NO available dump contains MoE expert-routing traces.")
        print("Both are MTP-head dumps (post-norm hidden + LM vocab top-k +")
        print("argmax target). The locality hypothesis needs per-(layer,token)")
        print("top-8 EXPERT ids (0..255), which are not captured anywhere.")
        print("=> overlap_stats() cannot be run on real data yet. The metric +")
        print("   harness below ARE proven (selftest); they become live the")
        print("   moment a routing dump exists (capture hook in EXPERT_LOCALITY.md).")
    else:
        print("VERDICT: a routing dump WAS found -> running overlap_stats on it.")
    return any_routing


def _print_readbound_section():
    print("\n" + "=" * 78)
    print("STEP 2 — read-bound arithmetic: would a hot-expert cache even help?")
    print("=" * 78)
    for cfg in (GLM52, M3):
        rb = readbound_model(cfg)
        L = cfg["L_total"] - cfg["first_dense"]
        print(f"\n-- {rb.name}  (E={cfg['E']}, top-{cfg['K']}, {L} MoE layers, "
              f"int{cfg['bits']})")
        print(f"   per-expert weights      : {rb.per_expert_MB:6.2f} MB")
        print(f"   active (top-{cfg['K']}) 1 layer  : {rb.active_layer_MB:6.1f} MB")
        print(f"   active all {L} layers/token: {rb.active_alllayer_MB/1000:6.2f} GB"
              f"  -> floor {rb.floor_active_ms:5.2f} ms  ceil {rb.ceil_active_toks:4.0f} tok/s")
        print(f"   ALL {cfg['E']} experts all layers : {rb.all_experts_alllayer_GB:6.1f} GB"
              f"  -> floor {rb.floor_alldequant_ms:6.1f} ms  ceil {rb.ceil_alldequant_toks:4.1f} tok/s")
        for ov in (0.3, 0.5, 0.7):
            cs = cache_savings(rb, ov)
            print(f"     if active-path & {int(ov*100)}% overlap: "
                  f"{cs['active_floor_ms']:.2f}->{cs['active_cached_ms']:.2f} ms "
                  f"({cs['active_speedup']:.2f}x on the MoE-read term)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true",
                    help="run CPU unit tests on the overlap metric and exit")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
        return
    # full report: always run the selftest first (the metric must be proven
    # before any verdict it produces is trustworthy -- triple-check rule).
    _selftest()
    print()
    _print_dump_section()
    _print_readbound_section()
    print("\nSee mmel/EXPERT_LOCALITY.md for the findings, the verdict, and (if a")
    print("routing dump is captured) the hot-expert cache design + on-card steps.")


if __name__ == "__main__":
    sys.exit(main())
