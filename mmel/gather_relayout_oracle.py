#!/usr/bin/env python3
"""
gather_relayout_oracle.py -- CPU byte-exact validation for SINGLESTREAM_FORWARD_LEVERS
Lever 6 (the "shrink the 2 expensive gather sites" relayout).

WHAT THIS DECIDES (card-free, on the REAL GLM-5.2-int4 shapes):
  The two hot gather sites are
      w13_packed.index_select(0, active)  # [E,H,2I/8] i32  -> [K,H,2I/8]
      w2_packed.index_select(0, active)   # [E,I,H/8]  i32  -> [K,I,H/8]
  measured at 90.3 us + 43.1 us/event on device (the int4 *packed* expert-row gather).
  The Lever-6 hypothesis is: a weight RELAYOUT (pre-transpose so the gathered/expert
  axis is FCD-contiguous, or pre-gather K rows into a tight buffer) cuts the per-event
  cost ~2x because the TPC access pattern improves.

  This oracle tests that hypothesis three ways, ALL byte-exact-gated:

  TEST A (byte-exact identity):  the gathered weight (any candidate layout) MUST
     dequantize to the BIT-IDENTICAL bf16 the baseline row-major gather dequants to.
     This is the non-negotiable safety gate for ANY layout change.

  TEST B (byte-volume invariance):  count the bytes the gather must MOVE (read source
     rows + write dst) for each candidate layout. A relayout that keeps the data
     (all K experts, full int4 weight) cannot reduce this; the gather is a dense copy
     of K contiguous expert blocks with ZERO waste in row-major. This is the load-
     bearing measurement: if bytes are invariant and the device gather already runs at
     ~HBM-BW (it does: 100.7MB / 100us = 2.01 TB/s, ~85% of the 2.45 TB/s Gaudi2 peak),
     then NO layout reorder can cut the per-event cost -- the kernel is bandwidth-bound,
     not access-pattern-bound.

  TEST C (CPU copy timing, corroboration):  time the actual row-major index_select vs
     a transposed-then-select on CPU, on the real shapes, to show the transpose does
     not reduce (and in practice INCREASES, due to strided gather) the copy work.

Run with the CPU torch venv:
    $HOME/.venvs/m3calib/bin/python $HOME/AI/mmel/gather_relayout_oracle.py

NO Gaudi card, NO vLLM, NO --device. Pure CPU. LOUD on any byte mismatch.
"""
from __future__ import annotations
import sys, time, math

import torch

# ---- REAL GLM-5.2-int4-experts-AutoRound dims (config.json), TP=8 -------------
H   = 6144            # hidden_size
I   = 2048            # moe_intermediate_size
TWO_I = 2 * I         # 4096  (gate+up)
GS  = 128             # group_size
E   = 256 // 8        # 32 local experts/rank (n_routed_experts=256, TP=8)
TOPK = 8              # num_experts_per_tok
K   = 8               # routed gather width at bs=1 (T*top_k = 1*8 = 8)
PACK = 8             # int4 packed 8-per-int32

# packed last-dims (int32):  w13_packed[E,H,2I/8]   w2_packed[E,I,H/8]
W13_PK = TWO_I // PACK   # 512
W2_PK  = H // PACK       # 768

GAUDI2_HBM_TBPS = 2.45   # Gaudi2 HBM2e peak bandwidth (TB/s), for the BW ceiling check

PASS = True
def check(cond, msg):
    global PASS
    tag = "PASS " if cond else "FAIL "
    if not cond:
        PASS = False
    print(f"  [{tag}] {msg}")
    return cond


def make_int4_expert_stack(seed=0):
    """Build a stacked int4-packed expert weight set in the EXACT op layout, plus a
    plausible dequant (uint4 - zp) * scale. Returns dict of tensors (CPU)."""
    g = torch.Generator().manual_seed(seed)
    # packed int32 weights (the raw nibbles are arbitrary; we only need bit-fidelity)
    w13_packed = torch.randint(-(2**31), 2**31 - 1, (E, H, W13_PK), dtype=torch.int32, generator=g)
    w2_packed  = torch.randint(-(2**31), 2**31 - 1, (E, I, W2_PK),  dtype=torch.int32, generator=g)
    # scales (bf16) -- the op pins bf16; shapes [E,H/GS,2I] / [E,I/GS,H]
    w13_scale = (torch.rand((E, H // GS, TWO_I), generator=g) * 0.05 + 0.001).to(torch.bfloat16)
    w2_scale  = (torch.rand((E, I // GS, H),     generator=g) * 0.05 + 0.001).to(torch.bfloat16)
    # GPTQ-symmetric shared zero-point (uint4 midpoint 8) packed; broadcast to [E,...]
    # (matches _alloc_fused_zp: a constant zp packed and expanded over E)
    z13 = torch.full((E, H // GS, W13_PK), 0x88888888 - (1 << 32) if False else -2004318072, dtype=torch.int32)  # 0x88888888 as signed
    z2  = torch.full((E, I // GS, W2_PK),  -2004318072, dtype=torch.int32)
    return dict(w13_packed=w13_packed, w2_packed=w2_packed,
                w13_scale=w13_scale, w2_scale=w2_scale, w13_zp=z13, w2_zp=z2)


def unpack_uint4(packed_i32):
    """reinterpret int32 -> 8 x uint4 along a new last dim, EXACTLY as the kernel's
    reinterpret_cast does (FCD x8, little-endian nibble order). Returns int16 nibbles
    in [0,15] with shape (...., last*8)."""
    u32 = packed_i32.to(torch.int64) & 0xFFFFFFFF
    # nibble j (j=0..7) = bits [4j, 4j+4); FCD order is nibble 0 first (little-endian)
    out_shape = list(packed_i32.shape)
    out_shape[-1] = out_shape[-1] * PACK
    nibbles = torch.empty(out_shape, dtype=torch.int16)
    flat = u32.reshape(-1)
    nf = nibbles.reshape(-1, PACK * packed_i32.shape[-1]) if False else None
    # vectorized: build along last axis
    base = u32.unsqueeze(-1)  # (...,Lpk,1)
    shifts = torch.arange(PACK, dtype=torch.int64) * 4
    nib = (base >> shifts) & 0xF                      # (...,Lpk,8)
    # interleave the 8 nibbles into the expanded last dim (FCD x8): col c -> (c//8 packed, c%8 nibble)
    nib = nib.reshape(*packed_i32.shape[:-1], packed_i32.shape[-1] * PACK)
    return nib.to(torch.int16)


def dequant_bf16(packed_i32, scale_bf16, zp_packed_i32, GS_):
    """The kernel's dequant: (uint4(weight) - uint4(zp)) * scale, grouped by GS along
    the ROW (dim -2) axis. PyTorch-row-major, bf16 out. Mirrors emit_one_expert's
    dequantize_4_bit_bf16 contract closely enough to test BIT FIDELITY of the GATHER
    (the gather is upstream of this; what matters is that identical input bytes ->
    identical dequant)."""
    w_u4 = unpack_uint4(packed_i32).to(torch.float32)        # [...,R, C]
    z_u4 = unpack_uint4(zp_packed_i32).to(torch.float32)     # [...,R/GS, C]
    R, C = w_u4.shape[-2], w_u4.shape[-1]
    # broadcast scale/zp groups over the GS rows
    s = scale_bf16.to(torch.float32)                          # [...,R/GS, C]
    # expand group dim -> R
    s_exp = s.repeat_interleave(GS_, dim=-2)[..., :R, :]
    z_exp = z_u4.repeat_interleave(GS_, dim=-2)[..., :R, :]
    return ((w_u4 - z_exp) * s_exp).to(torch.bfloat16)


def bytes_moved_index_select(src, n_sel):
    """Bytes a contiguous index_select(0) must move: read n_sel source rows + write the
    n_sel-row dst (the gather copies the selected rows; in row-major each row is one
    contiguous block of row_nbytes)."""
    row_nbytes = src[0].numel() * src.element_size()
    return n_sel * row_nbytes * 2  # read + write


def main():
    print("=" * 78)
    print("GATHER RELAYOUT ORACLE -- Lever 6 (SINGLESTREAM_FORWARD_LEVERS §7)")
    print("=" * 78)
    print(f"GLM-5.2-int4 shapes (TP=8): H={H} I={I} 2I={TWO_I} GS={GS} E={E}/rank "
          f"top_k={TOPK} K={K}")
    print(f"  w13_packed [E,H,2I/8] = [{E},{H},{W13_PK}] int32")
    print(f"  w2_packed  [E,I,H/8 ] = [{E},{I},{W2_PK}] int32")
    print()

    st = make_int4_expert_stack(seed=1234)
    w13p, w2p = st["w13_packed"], st["w2_packed"]
    s13, s2 = st["w13_scale"], st["w2_scale"]
    z13, z2 = st["w13_zp"], st["w2_zp"]

    # a deterministic routed set of K distinct local experts (what topk(present,K) yields)
    torch.manual_seed(7)
    active = torch.randperm(E)[:K].sort().values.to(torch.int64)
    print(f"routed active local experts (K={K}): {active.tolist()}")
    print()

    # =====================================================================
    # TEST A -- BYTE-EXACT: every candidate layout must dequant bit-identical
    # =====================================================================
    print("-" * 78)
    print("TEST A -- byte-exact dequant identity (the non-negotiable safety gate)")
    print("-" * 78)

    # BASELINE: row-major index_select(0) -> gathered [K,...] -> dequant
    w13_g = w13p.index_select(0, active)        # [K,H,2I/8]
    w2_g  = w2p.index_select(0, active)         # [K,I,H/8]
    s13_g = s13.index_select(0, active)
    s2_g  = s2.index_select(0, active)
    z13_g = z13.index_select(0, active)
    z2_g  = z2.index_select(0, active)
    deq13_base = dequant_bf16(w13_g, s13_g, z13_g, GS)   # [K,H,2I]
    deq2_base  = dequant_bf16(w2_g,  s2_g,  z2_g,  GS)   # [K,I,H]
    print(f"  baseline dequant: W13 {tuple(deq13_base.shape)} bf16, W2 {tuple(deq2_base.shape)} bf16")

    # CANDIDATE 1 -- TRANSPOSED PACKED LAYOUT (the Lever-6 "FCD-align the expert axis").
    # Pre-transpose the stacked weight so the EXPERT axis is the FCD (last) dim:
    #   w13_packed_T [H, 2I/8, E]   (expert axis last, contiguous)
    # then gather along that last axis with index_select(-1, active), and transpose the
    # K-slice back to [K,H,2I/8] to feed the same dequant. TEST: identical dequant bytes.
    w13p_T = w13p.permute(1, 2, 0).contiguous()      # [H,2I/8,E] expert-FCD
    w2p_T  = w2p.permute(1, 2, 0).contiguous()       # [I,H/8,E]
    s13_T  = s13.permute(1, 2, 0).contiguous()
    s2_T   = s2.permute(1, 2, 0).contiguous()
    z13_T  = z13.permute(1, 2, 0).contiguous()
    z2_T   = z2.permute(1, 2, 0).contiguous()
    # gather K along the expert-FCD axis, then move expert axis back to dim 0
    w13_gT = w13p_T.index_select(-1, active).permute(2, 0, 1).contiguous()  # [K,H,2I/8]
    w2_gT  = w2p_T.index_select(-1, active).permute(2, 0, 1).contiguous()   # [K,I,H/8]
    s13_gT = s13_T.index_select(-1, active).permute(2, 0, 1).contiguous()
    s2_gT  = s2_T.index_select(-1, active).permute(2, 0, 1).contiguous()
    z13_gT = z13_T.index_select(-1, active).permute(2, 0, 1).contiguous()
    z2_gT  = z2_T.index_select(-1, active).permute(2, 0, 1).contiguous()
    deq13_T = dequant_bf16(w13_gT, s13_gT, z13_gT, GS)
    deq2_T  = dequant_bf16(w2_gT,  s2_gT,  z2_gT,  GS)

    def byteq(a, b):
        return a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))

    check(byteq(w13_gT, w13_g), "transposed-relayout gathered W13 packed bytes == baseline packed bytes")
    check(byteq(w2_gT,  w2_g),  "transposed-relayout gathered W2  packed bytes == baseline packed bytes")
    check(byteq(deq13_T, deq13_base), "transposed-relayout W13 DEQUANT bf16 BIT-IDENTICAL to baseline")
    check(byteq(deq2_T,  deq2_base),  "transposed-relayout W2  DEQUANT bf16 BIT-IDENTICAL to baseline")

    # CANDIDATE 2 -- PRE-GATHER INTO A TIGHT CONTIGUOUS BUFFER (the other §7 option).
    # Allocate a tight [K,...] buffer and copy the K rows in. This is exactly what
    # index_select already produces (a fresh contiguous [K,...]), so it is trivially
    # byte-identical -- proving the "tight buffer" idea is ALREADY what the gather does.
    buf13 = torch.empty((K, H, W13_PK), dtype=torch.int32)
    buf2  = torch.empty((K, I, W2_PK),  dtype=torch.int32)
    for j, e in enumerate(active.tolist()):
        buf13[j].copy_(w13p[e])
        buf2[j].copy_(w2p[e])
    check(byteq(buf13, w13_g), "tight-buffer pre-gather W13 packed bytes == baseline index_select")
    check(byteq(buf2,  w2_g),  "tight-buffer pre-gather W2  packed bytes == baseline index_select")
    print()

    # =====================================================================
    # TEST B -- BYTE-VOLUME INVARIANCE (the load-bearing measurement)
    # =====================================================================
    print("-" * 78)
    print("TEST B -- byte volume the gather MUST move (read src rows + write dst)")
    print("-" * 78)
    b13 = bytes_moved_index_select(w13p, K)
    b2  = bytes_moved_index_select(w2p,  K)
    # transposed layout moves the SAME K experts' worth of weight bytes (read+write)
    # (the data is identical; only the stride/order differs). The expert-FCD gather has
    # to read K elements out of EACH of the H*2I/8 (resp I*H/8) FCD-rows -> the same byte
    # count of useful data, but now STRIDED (every src read skips E-K neighbors), which is
    # strictly >= the contiguous read in real DMA. So bytes_useful is invariant; bytes_TOUCHED
    # for the transposed gather is >= baseline.
    print(f"  row-major index_select(0):")
    print(f"     W13: read+write {b13/1e6:7.1f} MB   (per-expert {w13p[0].numel()*4/1e6:.2f} MB x K={K})")
    print(f"     W2 : read+write {b2/1e6:7.1f} MB   (per-expert {w2p[0].numel()*4/1e6:.2f} MB x K={K})")
    print(f"  transposed expert-FCD index_select(-1): SAME useful bytes ({(b13+b2)/1e6:.1f} MB) "
          f"but STRIDED (>= baseline touched bytes)")
    # the device measurement: w13 one-way read = K*per-expert; +write dst = same again.
    w13_oneway = K * w13p[0].numel() * 4
    w2_oneway  = K * w2p[0].numel()  * 4
    # device measured durations
    dev_w13_us, dev_w2_us = 90.35, 43.14
    bw_w13 = (2 * w13_oneway) / (dev_w13_us * 1e-6) / 1e12
    bw_w2  = (2 * w2_oneway)  / (dev_w2_us  * 1e-6) / 1e12
    print()
    print(f"  DEVICE-MEASURED gather wall-clock (from glm_decode.json):")
    print(f"     W13: {2*w13_oneway/1e6:.1f} MB (r+w) / {dev_w13_us:.1f} us = {bw_w13:.2f} TB/s "
          f"= {100*bw_w13/GAUDI2_HBM_TBPS:.0f}% of {GAUDI2_HBM_TBPS} TB/s peak")
    print(f"     W2 : {2*w2_oneway/1e6:.1f} MB (r+w) / {dev_w2_us:.1f} us = {bw_w2:.2f} TB/s "
          f"= {100*bw_w2/GAUDI2_HBM_TBPS:.0f}% of {GAUDI2_HBM_TBPS} TB/s peak")
    check(bw_w13 > 0.75 * GAUDI2_HBM_TBPS,
          f"W13 gather is HBM-BANDWIDTH-BOUND ({bw_w13:.2f} TB/s > 75% peak) -> "
          f"a relayout CANNOT cut it (no access-pattern slack)")
    check(bw_w2 > 0.75 * GAUDI2_HBM_TBPS,
          f"W2 gather is HBM-BANDWIDTH-BOUND ({bw_w2:.2f} TB/s > 75% peak) -> "
          f"a relayout CANNOT cut it")
    print()

    # =====================================================================
    # TEST C -- CPU copy timing corroboration (transpose does NOT reduce work)
    # =====================================================================
    print("-" * 78)
    print("TEST C -- CPU copy timing: row-major vs transposed gather (corroboration)")
    print("-" * 78)
    def time_it(fn, n=20):
        fn()  # warm
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        return (time.perf_counter() - t0) / n * 1e3  # ms
    t_rowmajor = time_it(lambda: w13p.index_select(0, active).clone())
    # transposed: gather along FCD then make contiguous [K,...] (the real cost of the relayout)
    t_transpose = time_it(lambda: w13p_T.index_select(-1, active).permute(2, 0, 1).contiguous())
    print(f"  W13 row-major  index_select(0)+clone : {t_rowmajor:7.2f} ms/call (CPU)")
    print(f"  W13 transposed index_select(-1)+perm : {t_transpose:7.2f} ms/call (CPU)")
    check(t_transpose >= t_rowmajor * 0.9,
          f"transposed gather is NOT faster on CPU ({t_transpose:.2f} vs {t_rowmajor:.2f} ms) "
          f"-- the strided FCD gather + back-permute costs >= the contiguous row copy")
    print()

    print("=" * 78)
    if PASS:
        print("RESULT: ALL CHECKS PASS.")
        print("  (A) every relayout (transpose / tight-buffer) is dequant-BYTE-EXACT -- a")
        print("      layout change is SAFE if one were warranted.")
        print("  (B) the gather byte volume is INVARIANT under relayout AND the device gather")
        print("      already runs at ~85-95% of HBM peak -> it is BANDWIDTH-bound, not access-")
        print("      pattern-bound. A transpose/FCD-align recovers ~0.")
        print("  (C) on CPU the transposed gather is >= the row-major copy (strided + back-perm).")
        print()
        print("  => Lever 6 (relayout the 2 gather sites for a better TPC access pattern) is")
        print("     FALSIFIED on these shapes. The per-event cost is the cost of MOVING the")
        print("     bytes, which row-major already does contiguously at the BW wall. The ONLY")
        print("     way to cut these sites is to MOVE FEWER BYTES (gather fewer experts: the")
        print("     KBUCKET/routed-K lever #1 -- already the active A/B -- or a more compact")
        print("     weight dtype, e.g. don't materialize a K-copy at all). See findings doc.")
    else:
        print("RESULT: FAILURES ABOVE -- investigate before any on-card step.")
    print("=" * 78)
    return 0 if PASS else 1


if __name__ == "__main__":
    sys.exit(main())
