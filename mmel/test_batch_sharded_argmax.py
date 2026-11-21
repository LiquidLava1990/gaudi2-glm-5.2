"""CPU byte-exact validation of the batch-sharded greedy argmax that REPLACES the
full [B, vocab] tensor_model_parallel_all_gather in LogitsProcessor._gather_logits.

Mirrors vLLM core LogitsProcessor.get_top_tokens (logits_processor.py:106-156),
which ALREADY EXISTS but is NOT wired into the HPU compute_logits path.

CLAIM under test (greedy): batch-sharded argmax (each TP rank does a local argmax,
then an all-gather of only [B, 2*tp] (value,index) pairs) yields the IDENTICAL token
id as the stock path (all-gather full [B, vocab] then argmax) -- including ties.

Communication: O(B * 2 * tp)  vs  O(B * vocab).  vocab=154880, tp=8.
"""
import numpy as np

VOCAB = 154880
TP = 8
SHARD = VOCAB // TP            # 19360, divides evenly -> no vocab padding
assert SHARD * TP == VOCAB
assert VOCAB < 2**24, "fp32 must represent vocab indices exactly"  # 154880 < 16.7M  OK

def stock_full_allgather_argmax(shards):
    """STOCK path: tensor_model_parallel_all_gather concatenates the tp shards into
    the full [B, vocab] logits, then argmax over the vocab axis. (np.argmax returns
    the FIRST/lowest index of the max -- matches torch.argmax & torch.max.)"""
    full = np.concatenate(shards, axis=1)          # [B, VOCAB]  (the 79MB-at-c128 gather)
    return np.argmax(full, axis=1).astype(np.int64)

def batch_sharded_argmax(shards):
    """CANDIDATE path == get_top_tokens(): per-rank local argmax, then all-gather only
    the [B, 2] (max_val, global_idx) pair -> [B, 2*tp] -> reduce to global argmax."""
    B = shards[0].shape[0]
    pairs = np.empty((B, TP, 2), dtype=np.float32)
    for r in range(TP):
        lg = shards[r]
        local_val = lg.max(axis=1)                 # torch logits.max(dim=-1).values
        local_idx = np.argmax(lg, axis=1)          # .indices  (first occurrence)
        global_idx = local_idx + r * SHARD         # vocab_start = org_vocab_start_index
        pairs[:, r, 0] = local_val.astype(np.float32)
        pairs[:, r, 1] = global_idx.astype(np.float32)   # fp32 exact (idx < 2^24)
    # all-gather is just the stacking of the per-rank pairs above; now reduce:
    max_rank = np.argmax(pairs[:, :, 0], axis=1)   # gathered[:,:,0].argmax(-1) (first=lowest rank)
    out = pairs[np.arange(B), max_rank, 1]
    return out.astype(np.int64)

def run(B, rng, label):
    shards = [rng.standard_normal((B, SHARD)).astype(np.float32) for _ in range(TP)]
    a = stock_full_allgather_argmax(shards)
    b = batch_sharded_argmax(shards)
    ok = np.array_equal(a, b)
    print(f"  [{label:22s}] B={B:4d}  match={ok}" + ("" if ok else f"  MISMATCH at {np.where(a!=b)[0][:5]}"))
    return ok

rng = np.random.default_rng(0)
allok = True
for B in (1, 8, 32, 128, 256):
    allok &= run(B, rng, f"random B={B}")

# --- adversarial TIE cases: equal max value in >1 shard MUST resolve to the lowest
#     global index (i.e. lowest rank), exactly like np.argmax over the concatenation.
print("  --- adversarial ties ---")
B = 64
shards = [rng.standard_normal((B, SHARD)).astype(np.float32) for _ in range(TP)]
TIE = np.float32(9.0)
# tie between rank 0 (idx 5 -> global 5) and rank 3 (idx 2 -> global 58082): expect 5
shards[0][:, 5] = TIE
shards[3][:, 2] = TIE
# tie between rank 5 and rank 2 on same local idx 7: expect rank2 global = 2*19360+7
shards[2][:, 7] = np.float32(12.0)
shards[5][:, 7] = np.float32(12.0)   # 12>9 so this wins; lower rank (2) -> global 38727
a = stock_full_allgather_argmax(shards); b = batch_sharded_argmax(shards)
tie_ok = np.array_equal(a, b)
print(f"  [ties two-shard       ] match={tie_ok}  sample stock={a[0]} cand={b[0]} (expect 38727)")
allok &= tie_ok and a[0] == 38727

# within-shard duplicate max -> lowest local index, both paths
shards2 = [rng.standard_normal((4, SHARD)).astype(np.float32) for _ in range(TP)]
shards2[4][:, 100] = np.float32(50.0)
shards2[4][:, 900] = np.float32(50.0)   # dup in same shard -> expect global 4*19360+100=77540
a2 = stock_full_allgather_argmax(shards2); b2 = batch_sharded_argmax(shards2)
dup_ok = np.array_equal(a2, b2) and a2[0] == 77540
print(f"  [within-shard dup max ] match={np.array_equal(a2,b2)}  stock={a2[0]} cand={b2[0]} (expect 77540)")
allok &= dup_ok

print("\nRESULT:", "ALL BYTE-EXACT PASS" if allok else "FAIL")
# bandwidth saving table
print("\nAll-gather payload saved (fp32):")
for B in (1, 32, 128):
    full = B*VOCAB*4; sharded = B*2*TP*4
    print(f"  B={B:4d}: stock={full/1e6:7.2f} MB  ->  sharded={sharded/1e3:6.2f} KB   ({full/sharded:,.0f}x less)")
