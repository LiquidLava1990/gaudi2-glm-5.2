#!/usr/bin/env python3
# ==================================================================================================
# multi_cand_kv_selftest.py -- CARD-FREE test of the MULTI-CANDIDATE drafter KV ISOLATION
# (HpuEagleProposer._prepare_attn_metadata_multi_cand). The CORRECTNESS-CRITICAL property: chain c writes
# its drafts to its OWN scratch block, and its block table contains ONLY context + that one scratch block,
# so chain c's query attends to context + its own earlier drafts and NEVER another chain's drafts.
#
# We mock the model_runner's block helpers and capture the (block_tables_list, slot_mapping) the method
# builds, then assert:
#   (1) chain c of request r gets a DISTINCT scratch block (block-table column num_ctx_blocks+c);
#   (2) chain c's write slot == scratch_block_c * block_size + write_offset (distinct per chain);
#   (3) chain c's isolated block table == [context blocks] + [scratch_block_c] (excludes other chains');
#   (4) no two chains of the same request share a write slot (no KV collision);
#   (5) under-allocated lookahead (too few scratch blocks) routes the chain to the PAD slot (LOUD degrade,
#       never a silent collision).
#
# Run: $HOME/.venvs/m3calib/bin/python3 multi_cand_kv_selftest.py   (CPU torch, no Gaudi)
# ==================================================================================================
from __future__ import annotations
import os
import sys
import types
import torch

SPEC_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "_src", "vllm_gaudi", "v1", "spec_decode")


def _load_proposer_class(k=4):
    os.environ["HPU_MULTI_CAND"] = str(k)
    for name in ["vllm_gaudi", "vllm_gaudi.utils", "vllm_gaudi.v1", "vllm_gaudi.v1.attention",
                 "vllm_gaudi.v1.attention.backends", "vllm_gaudi.v1.attention.backends.hpu_attn",
                 "vllm", "vllm.logger", "vllm.model_executor", "vllm.model_executor.models",
                 "vllm.model_executor.models.llama_eagle3", "vllm.v1", "vllm.v1.spec_decode",
                 "vllm.v1.spec_decode.eagle", "vllm.v1.spec_decode.metadata"]:
        sys.modules.setdefault(name, types.ModuleType(name))
    import logging
    sys.modules["vllm.logger"].init_logger = lambda n: logging.getLogger(n)
    sys.modules["vllm_gaudi.utils"].async_h2d_copy = lambda x, device=None: x
    # capture what make_decode_metadata receives
    captured = {}

    class _MD:
        @classmethod
        def make_decode_metadata(cls, **kw):
            captured.update(kw)
            return kw
    sys.modules["vllm_gaudi.v1.attention.backends.hpu_attn"].HPUAttentionMetadataV1 = _MD
    sys.modules["vllm.model_executor.models.llama_eagle3"].Eagle3LlamaForCausalLM = object
    sys.modules["vllm.v1.spec_decode.eagle"].EagleProposer = object
    sys.modules["vllm.v1.spec_decode.metadata"].SpecDecodeMetadata = object
    sys.path.insert(0, SPEC_DIR)
    if "hpu_eagle" in sys.modules:
        del sys.modules["hpu_eagle"]
    import importlib
    he = importlib.import_module("hpu_eagle")
    return he.HpuEagleProposer, captured


class MockDefrag:
    def resolve(self, b):
        return b               # identity (no defrag) so we can assert raw block ids

    def resolve_all(self, lst):
        return lst


class MockRunner:
    """Captures get_habana_paged_attn_buffers inputs so we can inspect the per-chain block tables/slots."""
    _PAD_BLOCK_ID = 9999
    _PAD_SLOT_ID = 9999 * 128
    warmup_mode = False  # the runner attr the drafter may consult; reset to False before propose() in prod

    def __init__(self, block_size=128):
        self.block_size = block_size
        self.defragmenter = MockDefrag()
        self.seen = {}

    def get_habana_paged_attn_buffers(self, block_tables, slot_mapping, batch_size):
        self.seen["block_tables"] = block_tables
        self.seen["slot_mapping"] = slot_mapping
        self.seen["batch_size"] = batch_size
        # return minimal valid buffers; values irrelevant to this test
        block_list = [b for bt in block_tables for b in bt]
        block_groups = [i for i, bt in enumerate(block_tables) for _ in bt]
        block_usage = [self.block_size] * len(block_list)
        return block_list, block_groups, block_usage


def _stub_proposer(ProposerCls, k):
    p = ProposerCls.__new__(ProposerCls)
    p.max_model_len = 4096
    p.device = torch.device("cpu")
    return p


def test_kv_isolation_basic():
    k, d, BS = 4, 3, 128
    ProposerCls, captured = _load_proposer_class(k)
    p = _stub_proposer(ProposerCls, k)
    runner = MockRunner(block_size=BS)

    # ONE request (single-stream). ctx = 200 -> committed positions 0..200 -> ceil(201/128)=2 ctx blocks.
    # block table: 2 context blocks [50,51] then k=4 scratch blocks [60,61,62,63].
    block_table = torch.tensor([[50, 51, 60, 61, 62, 63, 0, 0]], dtype=torch.int32)
    batch = 1
    ctx = 200
    # positions for write_offset=0: each chain's token written at rope ctx+0+1=201. [batch*k] = [201]*4
    write_offset = 0
    positions = torch.full((batch * k,), ctx + write_offset + 1, dtype=torch.int64)

    p._prepare_attn_metadata_multi_cand(block_table, positions, runner, k, write_offset, batch)

    bts = runner.seen["block_tables"]                          # [k] block tables (one per chain row)
    slots = [s[0] for s in runner.seen["slot_mapping"]]        # [k] write slots (slot_mapping is [N,1])
    assert len(bts) == k and len(slots) == k, f"expected {k} rows, got {len(bts)}/{len(slots)}"

    scratch = [60, 61, 62, 63]
    for c in range(k):
        # (3) isolated block table = context + ONLY this chain's scratch block
        assert bts[c] == [50, 51, scratch[c]], f"chain{c} table {bts[c]} not isolated"
        # (1)+(2) distinct scratch block + correct slot
        exp_slot = scratch[c] * BS + write_offset
        assert slots[c] == exp_slot, f"chain{c} slot {slots[c]} != {exp_slot}"
    # (4) no two chains share a write slot
    assert len(set(slots)) == k, f"KV COLLISION: chains share slots {slots}"
    print("  per-chain scratch-block isolation + distinct slots + no collision OK")

    # write_offset=1 (depth-1 draft): same scratch blocks, offset 1 within them
    positions2 = torch.full((batch * k,), ctx + 1 + 1, dtype=torch.int64)
    p._prepare_attn_metadata_multi_cand(block_table, positions2, runner, k, 1, batch)
    slots2 = [s[0] for s in runner.seen["slot_mapping"]]
    for c in range(k):
        assert slots2[c] == scratch[c] * BS + 1, f"offset1 chain{c} slot {slots2[c]}"
    assert len(set(slots2)) == k
    # offsets within a scratch block stay in the same block as offset-0 (so a chain's drafts are contiguous)
    for c in range(k):
        assert slots2[c] // BS == slots[c] // BS, f"chain{c} drafts not in same block across depths"
    print("  cross-depth: a chain's drafts stay in its own contiguous scratch block OK")


def test_underallocated_lookahead_pads():
    # only k=2 scratch blocks allocated but k=4 chains requested -> chains 2,3 must route to PAD (no silent
    # collision into chain 0/1's blocks).
    k, d, BS = 4, 3, 128
    ProposerCls, _ = _load_proposer_class(k)
    p = _stub_proposer(ProposerCls, k)
    runner = MockRunner(block_size=BS)
    block_table = torch.tensor([[50, 51, 60, 61]], dtype=torch.int32)  # 2 ctx + only 2 scratch
    ctx = 200
    positions = torch.full((k,), ctx + 1, dtype=torch.int64)
    p._prepare_attn_metadata_multi_cand(block_table, positions, runner, k, 0, 1)
    slots = [s[0] for s in runner.seen["slot_mapping"]]
    bts = runner.seen["block_tables"]
    assert slots[0] == 60 * BS and slots[1] == 61 * BS, f"chains 0/1 should map real: {slots[:2]}"
    # chains 2,3: scratch col 4,5 out of range (table width 4) -> PAD slot, table excludes any scratch
    assert slots[2] == runner._PAD_SLOT_ID and slots[3] == runner._PAD_SLOT_ID, f"under-alloc not padded: {slots}"
    assert 60 not in bts[2] and 61 not in bts[2], "under-alloc chain leaked into another chain's block"
    print("  under-allocated lookahead -> PAD (LOUD degrade, no silent collision) OK")


def test_two_requests():
    # 2 requests, k=2, different ctx -> per-request scratch isolation; rows ordered r*k+c.
    k, d, BS = 2, 3, 128
    ProposerCls, _ = _load_proposer_class(k)
    p = _stub_proposer(ProposerCls, k)
    runner = MockRunner(block_size=BS)
    # req0 ctx=100 (ceil(101/128)=1 ctx block) blocks [10, 20,21(scratch)]; req1 ctx=300 (ceil(301/128)=3)
    # blocks [30,31,32, 40,41(scratch)]
    block_table = torch.tensor([
        [10, 20, 21, 0, 0],
        [30, 31, 32, 40, 41],
    ], dtype=torch.int32)
    pos = torch.tensor([100 + 1, 100 + 1, 300 + 1, 300 + 1], dtype=torch.int64)  # write_offset 0
    p._prepare_attn_metadata_multi_cand(block_table, pos, runner, k, 0, 2)
    bts = runner.seen["block_tables"]
    slots = [s[0] for s in runner.seen["slot_mapping"]]
    assert bts[0] == [10, 20] and bts[1] == [10, 21], f"req0 chains {bts[:2]}"
    assert bts[2] == [30, 31, 32, 40] and bts[3] == [30, 31, 32, 41], f"req1 chains {bts[2:]}"
    assert slots == [20 * BS, 21 * BS, 40 * BS, 41 * BS], f"slots {slots}"
    assert len(set(slots)) == 4
    print("  multi-request per-chain isolation (correct ctx-block count + scratch per req) OK")


def test_warmup_garbage_position_no_device_oob():
    """REGRESSION (the Run #1 crash): during WARMUP the drafter's positions are gathered as
    target_positions[last_token_indices]; under compile-only / placeholder slots a chain's context can be
    GARBAGE -- the observed crash had position == 0xBF800000 (float32 -1.0 reinterpreted as int32 ==
    -1082130432) -> ctx ~ -1.08e9 -> nctx = ceil((ctx+1)/bs) huge-negative -> scratch_col = nctx + c huge
    negative. The OLD upper-only guard (scratch_col < width) let that NEGATIVE column index
    block_table_cpu_tensor[r, scratch_col] -> 'index -67633152 is out of bounds for dimension 1 with size 64'
    -> out-of-bounds DEVICE read -> Synapse critical error that killed all 8 cards.

    The fix MUST: (a) NEVER raise an IndexError / feed a negative or out-of-range column to the device, and
    (b) route the offending chain row(s) to PAD (no real KV write) so warmup is safe. Verified for the exact
    crash value, huge-positive garbage, small-negative ctx, the max_model_len boundary, AND a mixed batch
    where one request is valid and another is garbage (the valid one must STILL get its real slots)."""
    k, BS = 2, 16
    ProposerCls, _ = _load_proposer_class(k)
    p = _stub_proposer(ProposerCls, k)
    p.max_model_len = 1024
    runner = MockRunner(block_size=BS)
    PAD = runner._PAD_SLOT_ID
    # the WARMUP dummy block table is all-zeros (_create_dummy_decode_input_data); width 64.
    dummy_bt = torch.zeros((1, 64), dtype=torch.int32)

    def _slots():
        return [s[0] for s in runner.seen["slot_mapping"]]

    # (1) the EXACT crash position -> no IndexError, all chains PAD.
    GARBAGE = -1082130432  # 0xBF800000, float32 -1.0 as int32
    p._prepare_attn_metadata_multi_cand(dummy_bt, torch.full((k,), GARBAGE, dtype=torch.int64), runner, k, 0, 1)
    assert _slots() == [PAD, PAD], f"exact-crash position must PAD, got {_slots()}"
    # the scratch columns the device would see must all be valid (>=0, < width) -- no negative index escaped.
    for bt in runner.seen["block_tables"]:
        for b in bt:
            assert b == runner._PAD_BLOCK_ID or 0 <= b, f"negative/garbage block id reached device: {bt}"

    # (2) huge POSITIVE garbage (> max_model_len) -> PAD (the >= max_model_len half of the guard).
    p._prepare_attn_metadata_multi_cand(dummy_bt, torch.full((k,), 2**30, dtype=torch.int64), runner, k, 0, 1)
    assert _slots() == [PAD, PAD], f"huge-positive garbage must PAD, got {_slots()}"

    # (3) small-negative ctx (ctx backout = -1) -> PAD (was previously a silent nctx=0 reading real block 0).
    p._prepare_attn_metadata_multi_cand(dummy_bt, torch.full((k,), 0, dtype=torch.int64), runner, k, 0, 1)
    assert _slots() == [PAD, PAD], f"negative ctx must PAD, got {_slots()}"

    # (4) ctx == max_model_len (out of range, must be < max_model_len) -> PAD.
    p._prepare_attn_metadata_multi_cand(dummy_bt, torch.full((k,), 1024 + 1, dtype=torch.int64), runner, k, 0, 1)
    assert _slots() == [PAD, PAD], f"ctx==max_model_len must PAD, got {_slots()}"

    # (5) MIXED batch: req0 VALID (ctx=100 -> ceil(101/16)=7 ctx blocks; k=2 scratch at cols 7,8), req1
    # GARBAGE. req0 must keep its REAL isolated slots; req1 must PAD; req1's garbage must NOT poison req0 nor
    # produce any out-of-range device column. Build req0 with 7 ctx blocks + 2 scratch [70,71] (consistent).
    import math as _m
    n0 = _m.ceil(101 / BS)  # == 7
    req0 = list(range(10, 10 + n0)) + [70, 71]
    req1 = list(range(20, 20 + n0)) + [80, 81]
    width = max(len(req0), len(req1))
    mixed_bt = torch.tensor([req0 + [0] * (width - len(req0)), req1 + [0] * (width - len(req1))],
                            dtype=torch.int32)
    pos = torch.tensor([100 + 1, 100 + 1, GARBAGE, GARBAGE], dtype=torch.int64)
    p._prepare_attn_metadata_multi_cand(mixed_bt, pos, runner, k, 0, 2)
    s = _slots()
    assert s[0] == 70 * BS and s[1] == 71 * BS, f"req0 (valid) must keep its real isolated scratch slots: {s}"
    assert len(set(s[:2])) == 2, f"req0 chains must not collide: {s}"
    assert s[2] == PAD and s[3] == PAD, f"req1 (garbage) -> both PAD: {s}"
    for bt in runner.seen["block_tables"]:
        assert all(b == runner._PAD_BLOCK_ID or 0 <= b for b in bt), f"garbage block id reached device: {bt}"
    print("  WARMUP garbage-position regression: exact-crash value + huge/neg/boundary + mixed batch -> "
          "PAD (NO device OOB, valid reqs unaffected) OK")


def main():
    print("== multi-candidate drafter KV-ISOLATION self-test (card-free) ==")
    test_kv_isolation_basic()
    test_underallocated_lookahead_pads()
    test_two_requests()
    test_warmup_garbage_position_no_device_oob()
    print("ALL MULTI-CAND KV GATES PASS: per-chain scratch-block isolation, distinct non-colliding slots, "
          "contiguous per-chain drafts, under-alloc -> PAD, multi-request, WARMUP garbage-position safe.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
