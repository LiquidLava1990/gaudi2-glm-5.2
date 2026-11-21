#!/usr/bin/env python3
# ==================================================================================================
# multi_cand_accept_selftest.py -- CARD-FREE numeric gate for the MULTI-CANDIDATE accept lever
# (HPU_MULTI_CAND). Proves accept_multi_cand{,_batch} pick the LONGEST-matching chain with greedy
# semantics IDENTICAL to the single-chain HPU rejection sampler, plus the key acceptance-uplift property
# (when the top-1 chain mismatches at depth-1 but another chain matches, multi-cand recovers it).
#
# Run: $HOME/.venvs/m3calib/bin/python3 multi_cand_accept_selftest.py   (CPU torch, no Gaudi)
#
# Triple-check design: (1) hand-computed expected outputs per case; (2) the per-chain num_accepted is
# CROSS-CHECKED against an independent re-implementation of the single-chain sampler math
# (glm52/async_spec/rejection_device_side.py) run on the winning chain -> the multi-cand winner's output
# row must EQUAL what the proven single-chain sampler emits for that same chain (so we are byte-identical
# to stock acceptance on the chosen chain); (3) a randomized fuzz vs a brute-force reference.
# ==================================================================================================
from __future__ import annotations
import sys
import os
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "_src", "vllm_gaudi", "v1", "spec_decode"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "async_spec"))

from multi_cand_accept import (  # noqa: E402
    accept_multi_cand, accept_multi_cand_batch, chain_num_accepted, PLACEHOLDER_TOKEN_ID as P,
)
# the PROVEN single-chain sampler math (independent reference) for cross-check
from rejection_device_side import rejection_sample_device_side  # noqa: E402


# --------------------------------------------------------------------------------------------------
# brute-force reference (the spec the implementation must meet), independent of the torch vectorization
# --------------------------------------------------------------------------------------------------
def _ref_chain_accept(draft, target):
    """single chain: return (output-prefix-length, fully_matched). Mirrors the canonical greedy kernel."""
    d = len(draft)
    for j in range(d):
        if draft[j] != target[j]:
            return j + 1, False   # accept j drafts' targets + the correction at j
    return d, True                # all matched


def _ref_accept_multi(drafts, targets, bonuses):
    """brute-force: pick longest chain (rank = prefix + bonus-credit), emit its output row."""
    k = len(drafts)
    d = len(drafts[0])
    best_c, best_rank = 0, -1
    accs = []
    for c in range(k):
        nacc, full = _ref_chain_accept(drafts[c], targets[c])
        accs.append((nacc, full))
        rank = nacc + (1 if full else 0)
        if rank > best_rank:
            best_rank, best_c = rank, c
    nacc, full = accs[best_c]
    out = [P] * (d + 1)
    for j in range(nacc):
        out[j] = targets[best_c][j]
    n_out = nacc
    if full:
        out[d] = bonuses[best_c]
        n_out = d + 1
    return out, best_c, n_out


def _T(x):
    return torch.tensor(x, dtype=torch.int64)


def test_single_request_cases():
    P_ = P
    # --- Case 1: THE accept-lever property. top-1 chain (c0) MISSES at depth-1, c1's first token matches
    # the true token -> multi-cand must pick c1 and accept MORE than c0 would alone.
    # drafts: c0=[5,6,7] (5 wrong), c1=[9,6,7] (9 correct then matches). target argmax per chain:
    # c0 target=[9,...] (true depth-1 is 9, so c0's 5 mismatches -> acc 1). c1 target=[9,6,7] full match.
    drafts = _T([[5, 6, 7], [9, 6, 7]])
    targets = _T([[9, 6, 7], [9, 6, 7]])
    bonus = _T([42, 99])
    out, win, n = accept_multi_cand(drafts[0:1].squeeze(0), targets[0:1].squeeze(0), bonus[0:1].squeeze(0)) \
        if False else accept_multi_cand(drafts, targets, bonus)
    assert win == 1, f"expected winner c1 (recovers the true depth-1 token), got {win}"
    assert out.tolist() == [9, 6, 7, 99], f"full-accept winner + bonus, got {out.tolist()}"
    assert n == 4, f"valid_count == d+1 for full match, got {n}"
    # cross-check: the single-chain sampler on the WINNING chain emits the same row
    ref = rejection_sample_device_side(drafts[win].view(-1, 1), targets[win], bonus[win:win + 1].view(1, 1),
                                       [3], torch.tensor([3]))[0].tolist()
    assert ref == out.tolist(), f"winner row must equal single-chain sampler: {ref} vs {out.tolist()}"
    print("  case1 accept-lever (top-1 miss, top-k recovers) OK")

    # --- Case 2: all chains miss at depth-1 (true token not in top-k). Winner = whichever, output = just
    # the correction token (1 valid). Must NOT crash, must pick a deterministic winner (lowest index tie).
    drafts = _T([[5, 6, 7], [8, 6, 7]])
    targets = _T([[1, 6, 7], [1, 6, 7]])   # true depth-1 = 1, neither chain has it
    bonus = _T([42, 99])
    out, win, n = accept_multi_cand(drafts, targets, bonus)
    assert win == 0 and out.tolist() == [1, P, P, P] and n == 1, f"all-miss: {win} {out.tolist()} {n}"
    print("  case2 all-chains-miss (true not in top-k) OK")

    # --- Case 3: partial vs partial -> pick the LONGER prefix. c0 matches 1 then corrects (acc 2),
    # c1 matches 2 then corrects (acc 3). Winner = c1.
    drafts = _T([[3, 7, 0], [3, 4, 0]])
    targets = _T([[3, 99, 0], [3, 4, 88]])  # c0: match3, mism@1 -> acc2; c1: match3,4 mism@2 -> acc3
    bonus = _T([11, 22])
    out, win, n = accept_multi_cand(drafts, targets, bonus)
    assert win == 1 and out.tolist() == [3, 4, 88, P] and n == 3, f"partial-vs-partial: {win} {out.tolist()} {n}"
    print("  case3 longest-partial-prefix wins OK")

    # --- Case 4: a full match (acc d, +bonus credit) must beat a partial that reached d via correction.
    # c0 matches all 3 (full -> rank 4). c1 matches 2 then corrects at 2 (acc 3, no bonus -> rank 3).
    drafts = _T([[3, 4, 5], [3, 4, 9]])
    targets = _T([[3, 4, 5], [3, 4, 5]])   # c0 full; c1 mism@2 -> acc3 no bonus
    bonus = _T([7, 8])
    out, win, n = accept_multi_cand(drafts, targets, bonus)
    assert win == 0 and out.tolist() == [3, 4, 5, 7] and n == 4, f"full beats corrected-d: {win} {out.tolist()} {n}"
    print("  case4 full-match (bonus credit) beats corrected-to-d partial OK")

    # --- Case 5: k=1 (feature off) must equal the single-chain sampler exactly (byte-identical guarantee).
    drafts = _T([[10, 11, 12]])
    targets = _T([[10, 11, 99]])
    bonus = _T([7])
    out, win, n = accept_multi_cand(drafts, targets, bonus)
    ref = rejection_sample_device_side(drafts[0].view(-1, 1), targets[0], bonus.view(1, 1),
                                       [3], torch.tensor([3]))[0].tolist()
    assert win == 0 and out.tolist() == ref == [10, 11, 99, P], f"k=1 != single-chain: {out.tolist()} vs {ref}"
    print("  case5 k=1 byte-identical to single-chain sampler OK")


def test_batch_matches_single():
    """accept_multi_cand_batch over R requests must equal R independent accept_multi_cand calls, and
    valid_count must equal the non-placeholder count of the emitted row (the async-path contract)."""
    torch.manual_seed(0)
    R, k, d, V = 5, 4, 3, 50
    max_spec = d
    drafts = torch.randint(0, V, (R, k, d))
    targets = torch.randint(0, V, (R, k, d))
    bonus = torch.randint(0, V, (R, k))
    out_b, win_b, vc_b = accept_multi_cand_batch(drafts, targets, bonus, max_spec)
    for r in range(R):
        out_s, win_s, n_s = accept_multi_cand(drafts[r], targets[r], bonus[r])
        assert win_b[r].item() == win_s, f"req{r} winner batch {win_b[r]} vs single {win_s}"
        assert out_b[r].tolist() == out_s.tolist(), f"req{r} row batch {out_b[r].tolist()} vs single {out_s.tolist()}"
        assert vc_b[r].item() == n_s, f"req{r} valid_count {vc_b[r]} vs n_out {n_s}"
        # valid_count == non-placeholder count
        nph = int((out_b[r] != P).sum().item())
        assert vc_b[r].item() == nph, f"req{r} valid_count {vc_b[r]} != non-placeholder {nph}"
    print("  batch == per-request single, valid_count == non-placeholder count OK")


def test_fuzz_vs_bruteforce():
    """randomized fuzz: accept_multi_cand must match the brute-force reference on winner + output row."""
    torch.manual_seed(1234)
    V = 30
    fails = 0
    for it in range(4000):
        k = int(torch.randint(1, 6, (1,)).item())
        d = int(torch.randint(1, 6, (1,)).item())
        drafts = torch.randint(0, V, (k, d))
        targets = torch.randint(0, V, (k, d))
        bonus = torch.randint(0, V, (k,))
        out, win, n = accept_multi_cand(drafts, targets, bonus)
        rout, rwin, rn = _ref_accept_multi(drafts.tolist(), targets.tolist(), bonus.tolist())
        # winner: ranks can tie; require the CHOSEN winner's rank == the reference best rank (not exact idx)
        from multi_cand_accept import chain_accept_info
        accs, full = chain_accept_info(drafts, targets)
        rank = (accs + full.int()).tolist()
        if rank[win] != rank[rwin]:
            fails += 1
            if fails <= 3:
                print(f"    FUZZ winner-rank mismatch it={it}: win={win}(rank{rank[win]}) ref={rwin}(rank{rank[rwin]})")
        # output row + valid_count must match the reference for the CHOSEN winner (recompute ref on `win`)
        ro, _, rnn = _ref_accept_multi([drafts[win].tolist()], [targets[win].tolist()], [bonus[win].item()])
        # pad ro to d+1
        if out.tolist() != ro or n != rnn:
            fails += 1
            if fails <= 3:
                print(f"    FUZZ row mismatch it={it}: {out.tolist()} vs {ro} (n {n} vs {rnn})")
    assert fails == 0, f"{fails} fuzz mismatches"
    print("  fuzz 4000x vs brute-force (winner-rank + row + valid_count) OK")


def main():
    print("== multi-candidate acceptance self-test (card-free CPU torch) ==")
    test_single_request_cases()
    test_batch_matches_single()
    test_fuzz_vs_bruteforce()
    print("ALL MULTI-CAND ACCEPT GATES PASS: longest-match winner, greedy-identical-to-single-chain, "
          "valid_count contract, batch==single, 4000x fuzz vs brute-force.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
