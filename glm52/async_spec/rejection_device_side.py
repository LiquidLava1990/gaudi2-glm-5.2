#!/usr/bin/env python3
# ==================================================================================================
# rejection_device_side.py — DEVICE-SIDE HPU rejection sampler for the async+spec overlap (task #8).
#
# The stock _src/vllm_gaudi/v1/sample/hpu_rejection_sampler.py:53-56 does `.cpu()` on the draft/target/
# bonus/cu tensors ("CPU faster for this step") — a per-step HOST SYNC inside execute_model's critical
# path that BLOCKS the async+spec overlap (MTP_RESULTS §A). This is the same vectorized math with the
# `.cpu()` REMOVED, so the result stays on-device; the runner then does a DEFERRED copy (async output)
# instead of a critical-path sync. Numerics are identical (the logic already uses the inputs' device).
#
# This file proves the device-side numerics are CORRECT card-free (CPU torch, no Gaudi). The on-card
# wiring (the deeper, iterate-on-card piece) is NOT here — it is:
#   (1) drop this `.cpu()` in hpu_rejection_sampler.py (use these device-side bodies),
#   (2) relax `assert not self.use_async_spec_decode` (hpu_model_runner.py:1238),
#   (3) defer the device->host copy of the output to AFTER execute_model returns (async output),
#       prev_sampled_token_ids = bonus-per-req (hpu_input_batch.py already has the field),
#   (4) mount vllm-gaudi-patch + set HPU_ASYNC_SPEC=1 in models/glm52-mtp-fp8.env.
# Run: $HOME/.venvs/m3calib/bin/python3 rejection_device_side.py   (CPU; no card)
# ==================================================================================================
from __future__ import annotations
import torch

PLACEHOLDER_TOKEN_ID = -1   # == vllm.v1.sample.rejection_sampler.PLACEHOLDER_TOKEN_ID


def rejection_sample_device_side(
    padded_draft_token_ids: torch.Tensor,    # [num_seqs * max_draft, 1]
    padded_target_token_ids: torch.Tensor,   # [num_seqs * max_draft]
    bonus_token_ids: torch.Tensor,           # [num_seqs, 1]
    num_draft_tokens: list[int],             # [num_seqs]
    cu_num_draft_tokens: torch.Tensor,       # [num_seqs]
) -> torch.Tensor:
    """Identical to hpu_rejection_sampler.rejection_sample_pytorch EXCEPT the `.cpu()` casts are
    removed — everything stays on the inputs' device. Returns [num_seqs, max_draft+1] int32."""
    # (was: .cpu().to(int32) x4 — the host-sync we remove). Keep the int32 cast, on-device.
    padded_draft_token_ids = padded_draft_token_ids.to(torch.int32)
    padded_target_token_ids = padded_target_token_ids.to(torch.int32)
    bonus_token_ids = bonus_token_ids.to(torch.int32)

    num_seqs = len(num_draft_tokens)
    padded_draft_token_ids = padded_draft_token_ids.view(num_seqs, -1)
    max_draft_tokens = padded_draft_token_ids.shape[-1]
    padded_target_token_ids = padded_target_token_ids.view(num_seqs, -1)
    bonus_token_ids = bonus_token_ids.view(num_seqs, -1)
    device = padded_draft_token_ids.device

    start_indices = torch.cat((torch.tensor([0], device=device, dtype=cu_num_draft_tokens.dtype),
                               cu_num_draft_tokens[:-1]))
    num_draft_tokens_per_seq = cu_num_draft_tokens - start_indices

    pos = torch.arange(max_draft_tokens, device=device)
    valid_token_mask = pos < num_draft_tokens_per_seq.unsqueeze(-1)
    matches = (padded_draft_token_ids == padded_target_token_ids)
    mismatches = ~matches
    any_mismatch = mismatches.any(dim=1)
    any_mismatch[num_draft_tokens_per_seq == 0] = False
    first_mismatch_idx = torch.argmax(mismatches.int(), dim=1)
    num_accepted = ((first_mismatch_idx + 1) * any_mismatch
                    + num_draft_tokens_per_seq * (~any_mismatch))

    output_tokens = torch.empty((num_seqs, max_draft_tokens + 1), dtype=torch.int32, device=device)
    output_tokens.fill_(PLACEHOLDER_TOKEN_ID)
    acceptance_mask = (pos < num_accepted.unsqueeze(-1)) & valid_token_mask
    output_slice = output_tokens[:, :max_draft_tokens]
    output_slice[acceptance_mask] = padded_target_token_ids[acceptance_mask]

    all_accepted_mask = ~any_mismatch
    if all_accepted_mask.sum() > 0:
        bonus_pos_indices = num_draft_tokens_per_seq[all_accepted_mask].long()
        bonus_values = bonus_token_ids[all_accepted_mask].squeeze(-1)
        output_tokens[all_accepted_mask, bonus_pos_indices] = bonus_values
    return output_tokens


# --------------------------------------------------------------------------------------------------
# card-free correctness self-test (CPU torch; hand-computed expected outputs)
# --------------------------------------------------------------------------------------------------
def _case(drafts, targets, num_draft, bonus, max_d):
    """Build the function's flattened inputs for a SINGLE sequence."""
    pd = torch.tensor(drafts, dtype=torch.int32).view(-1, 1)       # [max_d, 1]
    pt = torch.tensor(targets, dtype=torch.int32)                  # [max_d]
    bn = torch.tensor([[bonus]], dtype=torch.int32)                # [1,1]
    cu = torch.tensor([num_draft], dtype=torch.int32)             # [1]
    return rejection_sample_device_side(pd, pt, bn, [num_draft], cu)[0].tolist()


def selftest() -> int:
    P = PLACEHOLDER_TOKEN_ID
    # 1) partial accept: draft[2] mismatches -> accept target up to & incl pos2 (correction), no bonus
    assert _case([10, 11, 12], [10, 11, 99], 3, 7, 3) == [10, 11, 99, P], "partial-accept"
    # 2) full accept -> 3 target tokens + bonus at pos 3
    assert _case([10, 11, 12], [10, 11, 12], 3, 7, 3) == [10, 11, 12, 7], "full-accept+bonus"
    # 3) mismatch at pos 0 -> just the correction token, no bonus
    assert _case([10, 11, 12], [99, 11, 12], 3, 7, 3) == [99, P, P, P], "reject-at-0"
    # 4) zero drafts -> just the bonus token (the >=1 token / bonus guarantee)
    assert _case([0, 0, 0], [0, 0, 0], 0, 7, 3) == [7, P, P, P], "zero-draft -> bonus only"
    # 5) multi-seq batch: seq0 full-accept(+bonus), seq1 partial
    pd = torch.tensor([10, 11, 12, 20, 21, 22], dtype=torch.int32).view(-1, 1)
    pt = torch.tensor([10, 11, 12, 20, 99, 22], dtype=torch.int32)
    bn = torch.tensor([[7], [8]], dtype=torch.int32)
    cu = torch.tensor([3, 6], dtype=torch.int32)   # 3 drafts each
    out = rejection_sample_device_side(pd, pt, bn, [3, 3], cu).tolist()
    assert out == [[10, 11, 12, 7], [20, 99, P, P]], f"multi-seq: {out}"
    print("rejection_device_side self-test OK: partial / full+bonus / reject@0 / zero-draft / multi-seq "
          "(numerics identical to hpu_rejection_sampler minus the .cpu() host-sync)")
    return 0


if __name__ == "__main__":
    raise SystemExit(selftest())
