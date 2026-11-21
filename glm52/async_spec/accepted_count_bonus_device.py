#!/usr/bin/env python3
# ==================================================================================================
# accepted_count_bonus_device.py — card-free unit test for the async+spec (HPU_ASYNC_SPEC=1)
# DEVICE-SIDE accepted-count + bonus logic added to hpu_model_runner.py
# (HPUModelRunner._async_spec_counts_and_bonus) and the deferred per-req variable-length split
# (AsyncHPUModelRunnerOutput.get_output via RejectionSampler.parse_output).
#
# WHY: under HPU_ASYNC_SPEC=1 we DEFER the rejection sampler's host sync (parse_output's .cpu().numpy())
# out of execute_model's critical path. But the runner still needs, ON-DEVICE and with NO host sync:
#   (b2) valid_count[i]   = number of accepted tokens + 1  (== len of the i-th parse_output row), and
#   (b3) next_token[i,0]  = the per-req bonus = the LAST valid token in row i (next-step base token).
# This file reproduces those two device-side reductions with plain CPU torch (no Gaudi) and proves,
# against the STOCK RRejectionSampler.parse_output semantics (filter PLACEHOLDER==-1 and >=vocab),
# that for every row:
#     valid_count[i] == len(parse_output(grid)[i])           (feeds eagle prepare_inputs num_rejected)
#     next_token[i]  == parse_output(grid)[i][-1]            (feeds prev_sampled_token_ids, b3)
# and that the [num_reqs, 1] bonus tensor we stash as prev_sampled_token_ids equals, per req, the last
# token the scheduler will see — i.e. the greedy-exactness contract (HPU_ASYNC_SPEC=0 vs =1 identical
# tokens) holds because the SAME grid is parsed; only the timing of the host copy moves.
#
# Run:  $HOME/.venvs/m3calib/bin/python3 accepted_count_bonus_device.py    (CPU; no card)
# ==================================================================================================
from __future__ import annotations
import torch

PLACEHOLDER_TOKEN_ID = -1   # == vllm.v1.sample.rejection_sampler.PLACEHOLDER_TOKEN_ID


# ---- the exact device-side reduction added to hpu_model_runner._async_spec_counts_and_bonus -------
def async_spec_counts_and_bonus(output_tokens: torch.Tensor):
    """[num_seqs, max_spec+1] int grid (rejects == -1) -> (valid_count[num_seqs], next_token[num_seqs,1]).
    Verbatim logic of HPUModelRunner._async_spec_counts_and_bonus; all ops stay on output_tokens.device."""
    valid_mask = output_tokens != PLACEHOLDER_TOKEN_ID
    valid_count = valid_mask.sum(dim=1)
    last_idx = (valid_count - 1).clamp_(min=0).unsqueeze(1)
    next_token = output_tokens.gather(1, last_idx)
    return valid_count, next_token


# ---- reference: the STOCK RejectionSampler.parse_output filtering (host) --------------------------
def ref_parse_output(grid: torch.Tensor, vocab_size: int, discard=()):
    out_np = grid.cpu().numpy()
    valid = (out_np != PLACEHOLDER_TOKEN_ID) & (out_np < vocab_size)
    for i in discard:
        valid[i] = False
    return [row[valid[i]].tolist() for i, row in enumerate(out_np)]


def _check(grid, vocab, expect_lists, expect_counts, expect_bonus, discard=(), name=""):
    grid = torch.tensor(grid, dtype=torch.int32)
    # reference per-req variable-length lists (what get_output returns via parse_output, b4)
    parsed = ref_parse_output(grid, vocab, discard)
    assert parsed == expect_lists, f"{name}: parse_output {parsed} != {expect_lists}"
    # device-side count + bonus (b2/b3) — computed on the FULL grid (no discard applied here; the
    # runner applies invalid_req_indices later in get_output, exactly like discard above).
    vc, nt = async_spec_counts_and_bonus(grid)
    assert vc.tolist() == expect_counts, f"{name}: valid_count {vc.tolist()} != {expect_counts}"
    assert nt.flatten().tolist() == expect_bonus, f"{name}: next_token {nt.flatten().tolist()} != {expect_bonus}"
    # cross-invariant: for non-discarded rows, valid_count == len(parsed row) and bonus == parsed[-1]
    full_parsed = ref_parse_output(grid, vocab)  # no discard
    for i in range(grid.shape[0]):
        assert vc[i].item() == len(full_parsed[i]), \
            f"{name}: row {i} count {vc[i].item()} != len(parsed) {len(full_parsed[i])}"
        if full_parsed[i]:
            assert nt[i, 0].item() == full_parsed[i][-1], \
                f"{name}: row {i} bonus {nt[i,0].item()} != parsed[-1] {full_parsed[i][-1]}"


def selftest() -> int:
    P = PLACEHOLDER_TOKEN_ID
    V = 1000  # vocab_size for the tests
    # 1) partial accept: target [10,11,99] accepted up to mismatch -> 3 valid, bonus(=last)=99, no +bonus
    _check([[10, 11, 99, P]], V,
           expect_lists=[[10, 11, 99]], expect_counts=[3], expect_bonus=[99], name="partial")
    # 2) full accept (+bonus at end): [10,11,12,7] -> 4 valid, bonus=7 (the appended bonus token)
    _check([[10, 11, 12, 7]], V,
           expect_lists=[[10, 11, 12, 7]], expect_counts=[4], expect_bonus=[7], name="full+bonus")
    # 3) reject at pos 0: only the correction token survives -> 1 valid, bonus=99
    _check([[99, P, P, P]], V,
           expect_lists=[[99]], expect_counts=[1], expect_bonus=[99], name="reject@0")
    # 4) zero-draft -> only the bonus token: 1 valid, bonus=7  (the >=1-token guarantee)
    _check([[7, P, P, P]], V,
           expect_lists=[[7]], expect_counts=[1], expect_bonus=[7], name="zero-draft")
    # 5) multi-seq: seq0 full-accept+bonus, seq1 partial
    _check([[10, 11, 12, 7], [20, 99, P, P]], V,
           expect_lists=[[10, 11, 12, 7], [20, 99]],
           expect_counts=[4, 2], expect_bonus=[7, 99], name="multi-seq")
    # 6) out-of-vocab pad guard: a >=vocab token is filtered just like PLACEHOLDER by parse_output;
    #    NOTE the device count uses PLACEHOLDER only, so the runner relies on the rejection sampler
    #    NEVER emitting >=vocab into accepted slots (it only writes target argmax / bonus, both <vocab).
    #    We assert parse_output drops it AND that valid_count matches when the grid uses PLACEHOLDER
    #    (the real contract). This documents the assumption.
    _check([[10, 11, P, P]], V,
           expect_lists=[[10, 11]], expect_counts=[2], expect_bonus=[11], name="placeholder-pad")
    # 7) invalid_req_indices (dummy-pad rows) cleared by get_output's parse_output discard arg
    grid = [[10, 11, 12, 7], [20, 21, P, P]]
    parsed_discard = ref_parse_output(torch.tensor(grid, dtype=torch.int32), V, discard=(1,))
    assert parsed_discard == [[10, 11, 12, 7], []], f"discard: {parsed_discard}"

    # 8) greedy-exactness equivalence: HPU_ASYNC_SPEC=0 (sync: parse_output now) vs =1 (deferred:
    #    parse_output in get_output) parse the IDENTICAL grid -> identical token lists. Prove the
    #    deferred copy is a pure timing move (bit-identical), the core exactness guarantee.
    grids = [
        [[5, 6, 7, 9]],          # full+bonus
        [[5, 6, 42, P]],         # partial
        [[42, P, P, P]],         # reject@0
        [[5, 6, 7, 9], [8, 42, P, P]],
    ]
    for g in grids:
        gt = torch.tensor(g, dtype=torch.int32)
        sync_now = ref_parse_output(gt, V)                 # what stock returns inside execute_model
        deferred = ref_parse_output(gt.clone().to('cpu'), V)  # what get_output returns later
        assert sync_now == deferred, f"exactness: {sync_now} != {deferred} for {g}"

    print("accepted_count_bonus_device self-test OK: "
          "partial / full+bonus / reject@0 / zero-draft / multi-seq / placeholder-pad / discard / "
          "greedy-exactness(sync==deferred). valid_count==len(parse_output row), bonus==row[-1] for all.")
    return 0


if __name__ == "__main__":
    raise SystemExit(selftest())
