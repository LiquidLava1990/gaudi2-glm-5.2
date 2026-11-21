#!/usr/bin/env python3
# ==================================================================================================
# multi_cand_verify_selftest.py -- CARD-FREE test of the MULTI-CANDIDATE verify-window layout
# (multi_cand_verify.build_multi_cand_verify_layout). Asserts the verify is correct AND CONSISTENT with
# the drafter's per-chain scratch-block assignment (hpu_eagle._prepare_attn_metadata_multi_cand) -- the
# drafter WRITES chain c's draft KV to a scratch slot, and the verify must READ the SAME slot, else the
# verify attends to garbage.
#
# Gates:
#   (1) rope: base at ctx, chain drafts at ctx+1..ctx+d (TRUE positions, not the contiguous scheduler slot);
#   (2) per-chain block-table isolation: row (r,c) = [context blocks] + [chain c's scratch block] only;
#   (3) distinct, non-colliding draft slots across chains of a request;
#   (4) CONSISTENCY: verify's chain-c draft-j slot == the drafter's chain-c write slot for the same (c,j)
#       (scratch block num_ctx+c, offset j) -- the write/read agree;
#   (5) base token uses the request's committed slot (shared across chains, not rewritten);
#   (6) under-allocated lookahead -> pad (no collision), ok flag False.
#
# Run: $HOME/.venvs/m3calib/bin/python3 multi_cand_verify_selftest.py   (CPU, no Gaudi)
# ==================================================================================================
from __future__ import annotations
import os
import sys
import math

SPEC_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "_src", "vllm_gaudi", "v1", "spec_decode")
sys.path.insert(0, SPEC_DIR)
from multi_cand_verify import build_multi_cand_verify_layout  # noqa: E402

BS = 128
PAD_B = 9999
PAD_S = 9999 * 128


def _drafter_write_slot(bt, ctx, c, j, block_size=BS):
    """Recompute the slot the DRAFTER writes for chain c, depth-j draft (hpu_eagle isolation contract)."""
    nctx = math.ceil((ctx + 1) / block_size)
    scratch_block = bt[nctx + c]
    return scratch_block * block_size + j


def test_layout_basic():
    k, d = 4, 2
    ctx = 200                                   # nctx = ceil(201/128) = 2 context blocks
    bt = [50, 51, 60, 61, 62, 63]               # 2 ctx + 4 scratch
    lay = build_multi_cand_verify_layout([ctx], [bt], k, d, BS, PAD_B, PAD_S)
    w = lay["width"]
    assert w == d + 1 == 3
    rope = lay["rope_positions"]
    slots = lay["slot_mapping"]
    rbt = lay["row_block_tables"]
    assert len(rope) == len(slots) == k * w, f"len {len(rope)}/{len(slots)} != {k*w}"
    assert len(rbt) == k

    nctx = 2
    scratch = [60, 61, 62, 63]
    base_slot = bt[ctx // BS] * BS + (ctx % BS)   # block 51 (200//128=1), offset 200%128=72
    draft_slots_all = []
    for c in range(k):
        row = slice(c * w, c * w + w)
        rrope = rope[row]
        rslot = slots[row]
        # (1) rope: base at ctx, drafts at ctx+1, ctx+2
        assert rrope == [ctx, ctx + 1, ctx + 2], f"chain{c} rope {rrope}"
        # (5) base slot shared (committed) across chains
        assert rslot[0] == base_slot, f"chain{c} base slot {rslot[0]} != {base_slot}"
        # (2) isolated block table
        assert rbt[c] == [50, 51, scratch[c]], f"chain{c} table {rbt[c]}"
        # (4) consistency with drafter write slots
        for j in range(d):
            exp = _drafter_write_slot(bt, ctx, c, j)
            assert rslot[1 + j] == exp, f"chain{c} draft{j} verify slot {rslot[1+j]} != drafter {exp}"
            draft_slots_all.append(rslot[1 + j])
    # (3) all draft slots distinct (no KV collision across chains)
    assert len(set(draft_slots_all)) == k * d, f"COLLISION draft slots {draft_slots_all}"
    assert all(lay["ok"]), "all chains should be allocated"
    print("  rope(true) + block isolation + distinct slots + drafter/verify slot CONSISTENCY + base OK")


def test_underalloc():
    k, d = 4, 2
    ctx = 100                                    # nctx = 1
    bt = [10, 20, 21]                            # 1 ctx + only 2 scratch (need 4)
    lay = build_multi_cand_verify_layout([ctx], [bt], k, d, BS, PAD_B, PAD_S)
    w = lay["width"]
    slots = lay["slot_mapping"]
    ok = lay["ok"]
    assert ok == [True, True, False, False], f"ok flags {ok}"
    # chains 2,3 drafts -> pad slot
    for c in (2, 3):
        for j in range(d):
            assert slots[c * w + 1 + j] == PAD_S, f"underalloc chain{c} draft{j} not pad: {slots[c*w+1+j]}"
    print("  under-allocated lookahead -> pad (ok=False), no collision OK")


def test_two_requests():
    k, d = 2, 2
    # req0 ctx=100 (nctx=1) bt [10, 20,21]; req1 ctx=300 (nctx=3) bt [30,31,32, 40,41]
    cts = [100, 300]
    bts = [[10, 20, 21], [30, 31, 32, 40, 41]]
    lay = build_multi_cand_verify_layout(cts, bts, k, d, BS, PAD_B, PAD_S)
    w = lay["width"]
    rbt = lay["row_block_tables"]
    # rows are [r,c] row-major: (0,0),(0,1),(1,0),(1,1)
    assert rbt[0] == [10, 20] and rbt[1] == [10, 21], f"req0 {rbt[:2]}"
    assert rbt[2] == [30, 31, 32, 40] and rbt[3] == [30, 31, 32, 41], f"req1 {rbt[2:]}"
    # req1 rope base = 300
    assert lay["rope_positions"][2 * w] == 300, "req1 base rope"
    print("  two-request layout (per-req ctx blocks + scratch) OK")


def main():
    print("== multi-candidate VERIFY-layout self-test (card-free) ==")
    test_layout_basic()
    test_underalloc()
    test_two_requests()
    print("ALL MULTI-CAND VERIFY GATES PASS: true rope, per-chain block isolation, distinct slots, "
          "drafter<->verify slot consistency, base sharing, under-alloc pad, multi-request.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
