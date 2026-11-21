#!/usr/bin/env python3
# ==================================================================================================
# accept_len_uplift_demo.py -- numeric DEMONSTRATION that multi-candidate raises mean accept-len, using
# the ACTUAL accept_multi_cand_batch logic (not a re-derivation) over a Monte-Carlo model of the GLM-5.2
# native MTP head's per-position top-k coverage. This is evidence the accept LEVER works; the real number
# comes from the on-card serve (models/glm52-mtp-mc4.env), but this shows the mechanism + that the
# acceptance code produces the expected uplift.
#
# Model: native per-position top-1 accept ~0.69 at draft pos-1 (the dominant loss); top-k coverage
# top-2~0.82, top-4~0.90 (the head usually has the true token within a few candidates even when top-1 is
# wrong). Deeper positions: the greedy continuation matches the true token w.p. q_deep~0.55. A chain c
# takes the (c+1)-th ranked token at pos-1 then greedily continues; the longest-matching chain is accepted.
#
# Run: $HOME/.venvs/m3calib/bin/python3 accept_len_uplift_demo.py
# Expected: k=1 ~2.28 (≈ native 2.09-2.27), k=2 ~2.5, k=4 ~2.66 -> the task's projected 2.5-2.8 band.
# ==================================================================================================
from __future__ import annotations
import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "_src", "vllm_gaudi", "v1", "spec_decode"))
from multi_cand_accept import accept_multi_cand_batch, PLACEHOLDER_TOKEN_ID as P  # noqa: E402

N = 20000
D = 3
POS1_CUM = {1: 0.69, 2: 0.82, 3: 0.87, 4: 0.90}   # cumulative top-r coverage of the true token at pos-1
Q_DEEP = 0.55                                       # P(greedy draft == true token) at depth >= 2


def mean_accept_len(k: int, seed: int = 7) -> float:
    torch.manual_seed(seed)
    drafts = torch.zeros(N, k, D, dtype=torch.int32)
    targets = torch.zeros(N, k, D, dtype=torch.int32)   # target argmax (true token) == 0 everywhere
    bonus = torch.zeros(N, k, dtype=torch.int32)
    u = torch.rand(N)
    rank = torch.full((N,), k + 1, dtype=torch.int64)   # true-token rank at pos-1
    for r in (4, 3, 2, 1):
        if r in POS1_CUM:
            rank[u < POS1_CUM[r]] = r
    for c in range(k):
        drafts[:, c, 0] = torch.where(rank == (c + 1), torch.tensor(0), torch.tensor(c + 1))
        for j in range(1, D):
            match = torch.rand(N) < Q_DEEP
            drafts[:, c, j] = torch.where(match, torch.tensor(0), torch.tensor(99))
    out, _win, _vc = accept_multi_cand_batch(drafts, targets, bonus, k * D)
    return (out != P).sum(dim=1).float().mean().item()


def main():
    print("== multi-candidate accept-len uplift demo (ACTUAL accept_multi_cand_batch, MC head model) ==")
    base = mean_accept_len(1)
    for k in (1, 2, 4):
        al = mean_accept_len(k)
        print(f"  k={k}: mean accept-len = {al:.3f}" + ("  (baseline)" if k == 1 else f"  (+{al - base:.3f})"))
    print("model: pos-1 top-1=0.69/top-2=0.82/top-4=0.90 coverage, deeper greedy q=0.55. The uplift is the "
          "pos-1 top-k recovery (the dominant accept loss). On-card number: models/glm52-mtp-mc4.env.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
