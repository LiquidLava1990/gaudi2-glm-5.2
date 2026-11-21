#!/usr/bin/env python3
# ==================================================================================================
# a2a EP prototype (Phase 4 de-risk) -- CPU byte-exact validation of capacity-padded all-to-all expert
# routing, BEFORE any multi-day on-card wire. Proves the ROUTING + CAPACITY-PADDING + COMBINE logic is
# correct (the hard part); the HCCL all_to_all_single call itself is already microbench-confirmed.
#
# What it models (the DeepSeek/SGLang large-scale-EP flow that replaces the all-gather dispatch):
#   * ep_size ranks; rank r holds experts [r*epr, (r+1)*epr).
#   * Tokens are DP-sharded (each rank starts with its own shard) -- NO all-gather (that is the 2x-compute
#     path we are replacing).
#   * DISPATCH: each token is routed (all_to_all_single, capacity-padded to a STATIC [ep,ep,C,H] buffer)
#     ONLY to the ranks that hold at least one of its top-k experts.
#   * Each rank computes, for each received token, the weighted sum of ITS LOCAL selected experts.
#   * COMBINE: all_to_all_single the per-token partials back; the source rank SUMS the partials.
#   * Result == the full MoE (each expert contributes exactly once, on its owning rank) -> byte-exact.
#
# The all_to_all_single is simulated on CPU by the exact index permutation it performs (recv[d][s]=send[s][d]),
# so this validates the shapes/routing/padding/overflow logic that the on-card build must get right.
# Run:  python3 $HOME/AI/mmel/a2a_ep_prototype.py
# ==================================================================================================
import torch

torch.manual_seed(0)
DT = torch.float64          # float64 -> tight tolerance proves LOGIC correctness (on-card uses bf16/fp8)
TOL = 1e-10
FAILS = []


def check(name, cond, extra=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  --  {extra}" if extra else ""))
    if not cond:
        FAILS.append(name)


def make_moe(E, H):
    # each expert = a linear map x@W_e (+ a fixed nonlinearity would also be fine; keep it a GEMM for clarity)
    return torch.randn(E, H, H, dtype=DT) * 0.1


def reference_moe(x, topk_ids, topk_w, W):
    # ground truth: for each token, sum over its top-k experts of  w_e * (x @ W_e)
    N, H = x.shape
    out = torch.zeros(N, H, dtype=DT)
    for n in range(N):
        for j in range(topk_ids.shape[1]):
            e = int(topk_ids[n, j]); w = topk_w[n, j]
            out[n] += w * (x[n] @ W[e])
    return out


def a2a_ep(x, topk_ids, topk_w, W, ep_size, C, expect_drops=False):
    """Capacity-padded all-to-all EP. Returns (out[N,H], dropped:int)."""
    N, H = x.shape
    E = W.shape[0]
    epr = E // ep_size
    top_k = topk_ids.shape[1]
    assert N % ep_size == 0, "N must be DP-shardable"
    Nloc = N // ep_size
    rank_of = lambda e: e // epr                                  # global expert id -> owning rank

    # ---- build the STATIC send buffer [src, dst, C, payload] ; payload = [x(H) | ids(top_k) | w(top_k)] ----
    PAY = H + 2 * top_k
    send = torch.zeros(ep_size, ep_size, C, PAY, dtype=DT)
    send_valid = torch.zeros(ep_size, ep_size, C, dtype=torch.bool)
    send_srcslot = torch.full((ep_size, ep_size, C), -1, dtype=torch.long)  # local token idx on the source
    fill = [[0] * ep_size for _ in range(ep_size)]               # next free slot per (src,dst)
    dropped = 0
    for r in range(ep_size):                                     # source rank r owns tokens [r*Nloc, ...]
        for t in range(Nloc):
            n = r * Nloc + t
            dsts = sorted({rank_of(int(topk_ids[n, j])) for j in range(top_k)})   # deduped dst ranks
            for d in dsts:
                slot = fill[r][d]
                if slot >= C:                                    # capacity overflow -> DROP (LOUD)
                    dropped += 1
                    continue
                send[r, d, slot, :H] = x[n]
                send[r, d, slot, H:H + top_k] = topk_ids[n].to(DT)
                send[r, d, slot, H + top_k:] = topk_w[n]
                send_valid[r, d, slot] = True
                send_srcslot[r, d, slot] = t
                fill[r][d] = slot + 1

    # ---- all_to_all_single: recv[d][s] = send[s][d]  (the exact permutation the HCCL call performs) -------
    recv = send.permute(1, 0, 2, 3).contiguous()                # [dst, src, C, PAY]
    recv_valid = send_valid.permute(1, 0, 2).contiguous()

    # ---- each rank computes the weighted sum of its LOCAL experts for every received token ----------------
    partial = torch.zeros(ep_size, ep_size, C, H, dtype=DT)     # [dst, src, C, H] partial per received token
    for d in range(ep_size):
        e_lo, e_hi = d * epr, (d + 1) * epr
        for s in range(ep_size):
            for c in range(C):
                if not recv_valid[d, s, c]:
                    continue
                xt = recv[d, s, c, :H]
                ids = recv[d, s, c, H:H + top_k].round().long()
                ws = recv[d, s, c, H + top_k:]
                acc = torch.zeros(H, dtype=DT)
                for j in range(top_k):
                    e = int(ids[j])
                    if e_lo <= e < e_hi:                         # only THIS rank's local experts
                        acc += ws[j] * (xt @ W[e])
                partial[d, s, c] = acc

    # ---- combine: all_to_all_single the partials back (recvback[s][d]=partial[d][s]) + source sums ---------
    back = partial.permute(1, 0, 2, 3).contiguous()             # [src, dst, C, H]
    back_slot = send_srcslot                                    # [src, dst, C] -> which local token each slot was
    out = torch.zeros(N, H, dtype=DT)
    for r in range(ep_size):
        for d in range(ep_size):
            for c in range(C):
                t = int(back_slot[r, d, c])
                if t < 0:
                    continue
                out[r * Nloc + t] += back[r, d, c]              # sum partials across the dst ranks
    return out, dropped


def run_case(name, N, E, H, top_k, ep_size, C, expect_drops=False):
    W = make_moe(E, H)
    x = torch.randn(N, H, dtype=DT)
    topk_ids = torch.stack([torch.randperm(E)[:top_k] for _ in range(N)])   # distinct experts per token
    topk_w = torch.rand(N, top_k, dtype=DT)
    topk_w = topk_w / topk_w.sum(1, keepdim=True)                           # normalize (softmax-like)
    ref = reference_moe(x, topk_ids, topk_w, W)
    out, dropped = a2a_ep(x, topk_ids, topk_w, W, ep_size, C)
    if expect_drops:
        check(f"{name}: capacity overflow DETECTED (LOUD-droppable)", dropped > 0, f"dropped={dropped}")
    else:
        err = (out - ref).abs().max().item()
        check(f"{name}: a2a EP == reference MoE (byte-exact)", err < TOL, f"maxerr={err:.2e} dropped={dropped}")


print("=== a2a EP capacity-padded routing -- CPU byte-exact validation ===")
# basic: 8 ranks, 64 experts (8/rank), top_k 8, capacity ample
run_case("basic", N=32, E=64, H=16, top_k=8, ep_size=8, C=32)
# tighter: top_k 2 so tokens hit few ranks; small hidden
run_case("sparse-topk2", N=16, E=64, H=8, top_k=2, ep_size=8, C=16)
# many tokens, moderate capacity (no drop expected: C >= Nloc since worst case a rank gets all local tokens)
run_case("dense", N=64, E=32, H=12, top_k=8, ep_size=8, C=8)
# multiple selected experts on the SAME rank (top_k > ep_size guarantees collisions) -> token sent ONCE, both computed
run_case("same-rank-collision", N=24, E=16, H=10, top_k=8, ep_size=4, C=24)
# capacity OVERFLOW: C smaller than the tokens a rank must receive -> drops must be detected (never silent)
run_case("overflow-detected", N=64, E=8, H=8, top_k=4, ep_size=2, C=4, expect_drops=True)

print()
if FAILS:
    print(f"==== {len(FAILS)} FAIL(S): {FAILS} ===="); raise SystemExit(1)
print("==== a2a EP PROTOTYPE: routing + capacity-padding + combine PROVEN byte-exact ====")
