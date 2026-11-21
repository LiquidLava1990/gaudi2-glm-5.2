#!/usr/bin/env python3
"""Card-free byte-layout model + re-pack prototype for the int4 expert-weight read MBU.

Task #2 (analysis + design companion to MBU_DESIGN.md): the int4 expert-weight read in the
fused-MoE single-stream decode path runs at ~29% of peak HBM bandwidth. This module:

  1. Reproduces the EXACT current on-device byte layout (`int32 [K, N//8]`, 8 int4 nibbles /
     int32 along OUT, LSB-first; group scales `[K//GS, N]`; packed zeros `[K//GS, N//8]`) and
     decodes int4 STRAIGHT FROM THE BYTES to prove the model matches the real layout.
  2. Implements the proposed re-layout: K-major, N-tiled (KB x NB) blocks with 256B/2KB-aligned
     bases and the tile's group scales + packed zeros INTERLEAVED after its weight bytes, then
     decodes STRAIGHT FROM THE NEW BYTES and proves it carries the byte-identical values.
  3. Runs an analytic HBM access-pattern model (burst length, row-buffer utilization, descriptor
     count, predicted MBU) for both layouts and prints the predicted new/old ratio.

CARD-FREE: numpy only (no torch, no habana, no device). `python3 mmel/mbu_layout.py` runs all
validation + the model and exits non-zero if ANY byte-exactness or alignment assertion fails
(the DSA build-quality bar: loud failures, never silent mis-layout).

GROUNDING (read, not edited):
  - hpu-moe-ext/hpu_moe_ext/moe_wna16_hpu.py:1015-1032  (_repack_weight: the layout producer)
  - hpu-moe-ext/tpc_kernel/opbackend/test_fused_expert_op.py:38-54  (the VERIFIED pack convention)
  - Gaudi2_Kernel/KERNEL_TECHNICAL.md §2, KERNEL_ARCHITECTURE.md §3  (the op tensor contract)
  - hpu-moe-ext/tpc_kernel/moe_ext_unpack_dequant_w4.c  (the read access pattern in prose:
    FCD=OUT in 64-lane/256B chunks, dim1=IN one row/step; "nibble j -> column 8*p+j, no swizzle")

The DESIGN, the root-cause hypothesis, and the on-card measurement steps live in MBU_DESIGN.md.
This file is the executable proof of the byte-layout correctness + the analytic prediction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------------------------
# Constants — grounded in the live model + the kernel docs.
# ---------------------------------------------------------------------------------------------
GS_DEFAULT = 128            # group size along the contraction axis K (GLM-5.1/5.2; GS=64 for
                            # MiniMax, GS=32 for the odd-width profile — KERNEL_ARCHITECTURE §7)
NIB_PER_I32 = 8             # 8 int4 nibbles packed per int32 along OUT (verified)
BYTES_PER_I32 = 4
BYTES_PER_BF16 = 2
UINT4_BIAS = 8             # GPTQ-symmetric zero-point = uint4 midpoint (_sym_zero: 1<<(4-1))

# HBM / DMA model constants (Gaudi 2 HBM2e). The model is CALIBRATED so the CURRENT 256B-burst
# strided walk reproduces the OBSERVED ~0.29 weight-read MBU floor (the task's stated number),
# which makes the predicted lift credible rather than a fantasy. The absolute MBU is the box
# owner's on-card measure (MBU_DESIGN.md §7); the card-free deliverable is the calibrated RATIO.
HBM_BURST_BYTES = 256       # the FCD burst the kernel issues (64 f32-lanes; moe_ext_perflib.cpp)
ALIGN_BURST = 256           # 256B burst alignment for tile bases
ALIGN_ROW = 2048            # 2KB row/channel-stripe alignment (where requested)

# Burst-length -> bandwidth-efficiency curve (saturating). eff(L) = MIN + (MAX-MIN)*(1-exp(-L/TAU)).
# Calibrated so eff(256B)+the 3-stream penalty == ~0.29 (the observed floor) and a long contiguous
# burst saturates toward MAX_EFF (~0.90 — the realistic peak the bf16 dense-GEMM weight read hits,
# NOT a fictitious 1.0). TAU set so the knee is in the few-KB range (a bank-row's worth).
MBU_MIN_EFF = 0.10          # floor: a 256B burst with no contiguity still gets some prefetch
MBU_MAX_EFF = 0.90          # ceiling: long aligned bursts approach the dense-read MBU (not 1.0)
MBU_TAU_BYTES = 600.0       # efficiency e-folding length (B); calibrated so current (256B,3-stream)==~0.29
STREAM_PENALTY = 0.15       # each extra uncoordinated strided side-stream (scale, zp) costs this (H2)


# ---------------------------------------------------------------------------------------------
# Per-GEMM weight geometry. K = contraction/input dim, N = output dim. The repack stores
# `int32 [K, N//8]` (N-major: the LAST/contiguous axis is N). For w13: K=H, N=2I. For w2: K=I, N=H.
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class WeightGeom:
    name: str
    K: int          # contraction / input dim (the M=1 GEMM walks this — the SLOW axis today)
    N: int          # output dim (the FCD / burst axis today)
    GS: int = GS_DEFAULT

    def __post_init__(self):
        assert self.K % self.GS == 0, f"{self.name}: K={self.K} not divisible by GS={self.GS}"
        assert self.N % NIB_PER_I32 == 0, f"{self.name}: N={self.N} not divisible by 8"
        assert self.K % NIB_PER_I32 == 0, f"{self.name}: K={self.K} not divisible by 8"

    @property
    def groups(self) -> int:
        return self.K // self.GS

    @property
    def packed_cols(self) -> int:
        return self.N // NIB_PER_I32


# GLM-5.2 single-card (TP8 EP) per-expert geometry — the live anchor.
GLM52_W13 = WeightGeom("w13(gate||up)", K=6144, N=4096, GS=128)   # K=H, N=2I
GLM52_W2 = WeightGeom("w2(down)",       K=2048, N=6144, GS=128)   # K=I, N=H


# ---------------------------------------------------------------------------------------------
# The VERIFIED int4 pack convention (test_fused_expert_op.py:48-54), in numpy.
#   c = (codes & 0xF).reshape(K, N//8, 8); word = sum_j c[...,j] << (4*j)  -> int32 [K, N//8]
# nibble j (bits 4j..4j+3, LSB-first) carries OUT column 8*p+j. No swizzle.
# ---------------------------------------------------------------------------------------------
def pack_int4_along_out(codes: np.ndarray) -> np.ndarray:
    """codes uint [K, N] (values 0..15) -> packed int32 [K, N//8] (the CURRENT on-disk layout)."""
    K, N = codes.shape
    assert N % NIB_PER_I32 == 0
    c = (codes.astype(np.uint64) & 0xF).reshape(K, N // NIB_PER_I32, NIB_PER_I32)
    shifts = (4 * np.arange(NIB_PER_I32, dtype=np.uint64)).reshape(1, 1, NIB_PER_I32)
    word = (c << shifts).sum(axis=-1).astype(np.uint32)         # unsigned 32-bit word
    return word.view(np.int32)                                  # reinterpret as int32 (as stored)


def unpack_int4_along_out(packed: np.ndarray, N: int) -> np.ndarray:
    """packed int32 [K, N//8] -> codes uint8 [K, N] (decode straight from the bytes; inverse)."""
    K, P = packed.shape
    assert P == N // NIB_PER_I32
    w = packed.view(np.uint32).astype(np.uint64).reshape(K, P, 1)
    shifts = (4 * np.arange(NIB_PER_I32, dtype=np.uint64)).reshape(1, 1, NIB_PER_I32)
    codes = ((w >> shifts) & 0xF).astype(np.uint8).reshape(K, N)
    return codes


def pack_sym_zero(groups: int, N: int) -> np.ndarray:
    """GPTQ-symmetric zero (const UINT4_BIAS=8) packed like the weight -> int32 [groups, N//8].
    Mirrors _sym_zero (moe_wna16_hpu.py:1319) / _sym_zero_packed (test, 0x88888888)."""
    z = np.full((groups, N), UINT4_BIAS, dtype=np.uint8)
    return pack_int4_along_out(z)


def f32_to_bf16_bytes(s_f32: np.ndarray) -> np.ndarray:
    """Model bf16 as the upper 2 bytes of the f32 (the standard bf16 = f32-truncation), so the
    card-free buffer stores the SAME 2 bytes/elem the device stores, and the round-trip is exact
    for any value already representable in bf16. Returns uint16 [..]. (numpy has no native bf16.)"""
    return (s_f32.view(np.uint32) >> 16).astype(np.uint16)


def bf16_bytes_to_f32(s_u16: np.ndarray) -> np.ndarray:
    """Inverse of f32_to_bf16_bytes: widen the stored bf16 (upper 2 bytes) back to f32."""
    return (s_u16.astype(np.uint32) << 16).view(np.float32)


def dequant_reference(codes: np.ndarray, scale: np.ndarray, zero_codes: np.ndarray,
                      GS: int) -> np.ndarray:
    """The ground-truth dequant the kernel/op computes, from UNPACKED values:
        out[k,n] = ((float)code[k,n] - zero[k//GS, n]) * scale[k//GS, n]
    codes uint8 [K,N]; scale f32 [groups,N]; zero_codes uint8 [groups,N]. Returns f32 [K,N]."""
    K, N = codes.shape
    g = np.arange(K) // GS                                      # group row per K
    z = zero_codes[g].astype(np.float32)                       # [K,N] broadcast within group
    s = scale[g].astype(np.float32)                            # [K,N]
    return (codes.astype(np.float32) - z) * s


# ---------------------------------------------------------------------------------------------
# CURRENT layout container + a decoder that reads STRAIGHT FROM THE BYTES (the contract the
# live kernel reads): three separate tensors, N-major weight, group-indexed scale/zp.
# ---------------------------------------------------------------------------------------------
@dataclass
class CurrentLayout:
    geom: WeightGeom
    w_packed: np.ndarray     # int32 [K, N//8]   (N-major; FCD = N)
    scale: np.ndarray        # f32   [groups, N]  (stored bf16 in prod; f32 here for the model)
    zp_packed: np.ndarray    # int32 [groups, N//8]

    @property
    def weight_bytes(self) -> int:
        return self.w_packed.size * BYTES_PER_I32

    @property
    def scale_bytes(self) -> int:
        return self.scale.size * BYTES_PER_BF16          # bf16 on device

    @property
    def zp_bytes(self) -> int:
        return self.zp_packed.size * BYTES_PER_I32

    def decode(self) -> np.ndarray:
        """Decode the full dequantized weight straight from the stored bytes (the consumer's view)."""
        g = self.geom
        codes = unpack_int4_along_out(self.w_packed, g.N)
        zcodes = unpack_int4_along_out(self.zp_packed, g.N)
        return dequant_reference(codes, self.scale, zcodes, g.GS)


def build_current_layout(geom: WeightGeom, seed: int = 0) -> tuple[CurrentLayout, np.ndarray]:
    """Build a synthetic expert weight in the EXACT current layout. Returns (layout, ref_dequant)
    where ref_dequant is the ground truth computed from the unpacked values (the oracle)."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 16, size=(geom.K, geom.N), dtype=np.uint8)
    scale = (rng.random((geom.groups, geom.N), dtype=np.float32) * 0.02 + 1e-3)
    # Round the scale to bf16 up front so the stored-bf16 device representation is byte-exact
    # against this oracle (bf16(f32)==f32 here) -> the current and tiled decodes are bit-identical,
    # isolating "did the LAYOUT move a value?" from "did bf16 rounding differ?".
    scale = bf16_bytes_to_f32(f32_to_bf16_bytes(scale))
    zcodes = np.full((geom.groups, geom.N), UINT4_BIAS, dtype=np.uint8)   # GPTQ-sym
    w_packed = pack_int4_along_out(codes)
    zp_packed = pack_sym_zero(geom.groups, geom.N)
    ref = dequant_reference(codes, scale, zcodes, geom.GS)
    lay = CurrentLayout(geom=geom, w_packed=w_packed, scale=scale, zp_packed=zp_packed)
    return lay, ref


# ---------------------------------------------------------------------------------------------
# NEW layout: K-major, N-tiled (KB x NB) blocks, 256B/2KB-aligned, scale+zp interleaved per tile.
# A tile t covers output columns [t*NB, (t+1)*NB). Its block, stored contiguously, is:
#     [ block_weight int32 [K, NB//8]  (K-major: a column-tile's WHOLE K-walk is ONE burst)
#     | block_scale  bf16  [groups, NB]
#     | block_zp     int32 [groups, NB//8] ]      (each sub-region 256B-padded; base 256B/2KB-aligned)
# We model the layout as a flat byte buffer + a per-tile offset table, and decode straight from it.
# ---------------------------------------------------------------------------------------------
def _align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


@dataclass
class TileOffsets:
    base: int          # tile block base offset (256B/2KB-aligned) into the flat byte buffer
    w_off: int         # weight sub-region offset (== base)
    s_off: int         # scale sub-region offset
    z_off: int         # zp sub-region offset
    w_bytes: int
    s_bytes: int
    z_bytes: int
    end: int           # padded end of this tile's block


@dataclass
class TiledLayout:
    geom: WeightGeom
    NB: int
    buf: np.ndarray            # flat uint8 byte buffer (the on-device blob)
    tiles: list[TileOffsets]
    align_row: int             # 2KB alignment applied to tile bases iff True-sized

    @property
    def n_tiles(self) -> int:
        return self.geom.N // self.NB

    @property
    def total_bytes(self) -> int:
        return self.buf.size

    @property
    def weight_bytes(self) -> int:
        return sum(t.w_bytes for t in self.tiles)

    @property
    def padding_bytes(self) -> int:
        # everything in the buffer that is not weight/scale/zp payload
        payload = sum(t.w_bytes + t.s_bytes + t.z_bytes for t in self.tiles)
        return self.total_bytes - payload

    def decode_tile(self, t: int) -> np.ndarray:
        """Decode tile t's dequantized weight slab [K, NB] straight from the flat bytes."""
        g = self.geom
        off = self.tiles[t]
        w = (self.buf[off.w_off:off.w_off + off.w_bytes].view(np.int32)
             .reshape(g.K, self.NB // NIB_PER_I32))
        s_u16 = (self.buf[off.s_off:off.s_off + off.s_bytes].view(np.uint16)
                 .reshape(g.groups, self.NB))
        s = bf16_bytes_to_f32(s_u16)                          # widen bf16 -> f32
        z = (self.buf[off.z_off:off.z_off + off.z_bytes].view(np.int32)
             .reshape(g.groups, self.NB // NIB_PER_I32))
        codes = unpack_int4_along_out(w, self.NB)
        zcodes = unpack_int4_along_out(z, self.NB)
        return dequant_reference(codes, s, zcodes, g.GS)

    def decode(self) -> np.ndarray:
        """Reassemble the full [K, N] dequantized weight from all tiles (column order)."""
        return np.concatenate([self.decode_tile(t) for t in range(self.n_tiles)], axis=1)


def repack_to_tiled(cur: CurrentLayout, NB: int, align_row: bool = True) -> TiledLayout:
    """Re-pack the CURRENT layout into the KB x NB tiled + interleaved layout (the design).
    NB = N-tile width (multiple of 8). Stores scale as bf16-width and zp packed, each 256B-padded;
    tile base aligned to 2KB (align_row) else 256B. Values are byte-identical; only addresses move."""
    g = cur.geom
    assert NB % NIB_PER_I32 == 0, f"NB={NB} must be a multiple of 8 (int4 byte-alignment)"
    assert g.N % NB == 0, f"N={g.N} must be divisible by NB={NB}"

    # Decode once to the unpacked codes/scale/zp so we can re-slice per tile (card-free; the
    # producer in moe_wna16_hpu.py would re-pack from the loaded uint8 directly — same result).
    codes = unpack_int4_along_out(cur.w_packed, g.N)            # [K, N]
    zcodes = unpack_int4_along_out(cur.zp_packed, g.N)          # [groups, N]
    scale = cur.scale                                          # [groups, N]

    base_align = ALIGN_ROW if align_row else ALIGN_BURST
    n_tiles = g.N // NB
    tiles: list[TileOffsets] = []
    cursor = 0
    # First pass: lay out offsets.
    plan = []
    for t in range(n_tiles):
        base = _align_up(cursor, base_align)
        w_bytes = g.K * (NB // NIB_PER_I32) * BYTES_PER_I32
        s_bytes = g.groups * NB * BYTES_PER_BF16
        z_bytes = g.groups * (NB // NIB_PER_I32) * BYTES_PER_I32
        w_off = base
        s_off = _align_up(w_off + w_bytes, ALIGN_BURST)        # scale starts on a burst boundary
        z_off = _align_up(s_off + s_bytes, ALIGN_BURST)        # zp starts on a burst boundary
        end = _align_up(z_off + z_bytes, ALIGN_BURST)
        plan.append((base, w_off, s_off, z_off, w_bytes, s_bytes, z_bytes, end))
        cursor = end
    total = _align_up(cursor, base_align)
    buf = np.zeros(total, dtype=np.uint8)

    # Second pass: write the bytes.
    for t, (base, w_off, s_off, z_off, w_bytes, s_bytes, z_bytes, end) in enumerate(plan):
        cs = slice(t * NB, (t + 1) * NB)
        # weight: re-pack this tile's [K, NB] codes to int32 [K, NB//8] (same convention, K-major)
        wtile = pack_int4_along_out(codes[:, cs])              # int32 [K, NB//8]
        buf[w_off:w_off + w_bytes] = wtile.view(np.uint8).reshape(-1)
        # scale: bf16 (2 bytes/elem, == device width), stored as the upper 2 bytes of the f32.
        s_bf16 = f32_to_bf16_bytes(scale[:, cs].astype(np.float32))   # uint16 [groups, NB]
        s_raw = s_bf16.view(np.uint8).reshape(-1)
        assert s_raw.size == s_bytes, f"scale sizing mismatch {s_raw.size} != {s_bytes}"
        buf[s_off:s_off + s_bytes] = s_raw
        # zp: packed like the weight, this tile's columns
        ztile = pack_int4_along_out(zcodes[:, cs])            # int32 [groups, NB//8]
        buf[z_off:z_off + z_bytes] = ztile.view(np.uint8).reshape(-1)
        tiles.append(TileOffsets(base=base, w_off=w_off, s_off=s_off, z_off=z_off,
                                 w_bytes=w_bytes, s_bytes=s_bytes, z_bytes=z_bytes, end=end))

    return TiledLayout(geom=g, NB=NB, buf=buf, tiles=tiles, align_row=base_align)


# ---------------------------------------------------------------------------------------------
# Analytic HBM access-pattern model. The card-free deliverable is the new/old MBU RATIO, which
# the layout controls via burst length + stream count (see MBU_DESIGN.md §2, §4).
# ---------------------------------------------------------------------------------------------
@dataclass
class AccessModel:
    name: str
    needed_stride_bytes: int   # distance between consecutive NEEDED weight words on the M=1 K-walk
    max_burst_bytes: int       # longest contiguous run the DMA can issue for the weight stream
    n_streams: int             # distinct DMA descriptors per dequant (weight, scale, zp, ...)
    weight_bytes: int

    def burst_efficiency(self) -> float:
        # saturating bandwidth efficiency as a function of the longest contiguous burst the DMA
        # can issue for the weight stream (H1+H3): short bursts -> MIN, long bursts -> MAX.
        L = float(self.max_burst_bytes)
        return MBU_MIN_EFF + (MBU_MAX_EFF - MBU_MIN_EFF) * (1.0 - math.exp(-L / MBU_TAU_BYTES))

    def stream_overlap_factor(self) -> float:
        # multiple uncoordinated strided streams (weight, scale, zp as separate tensors) contend
        # for row buffers / queue slots; one coalesced/interleaved stream amortizes best (H2).
        return 1.0 / (1.0 + STREAM_PENALTY * (self.n_streams - 1))

    def predicted_mbu(self) -> float:
        return self.burst_efficiency() * self.stream_overlap_factor()


def model_current(cur: CurrentLayout) -> AccessModel:
    g = cur.geom
    return AccessModel(
        name=f"current N-major [{g.K},{g.N}//8]",
        needed_stride_bytes=g.packed_cols * BYTES_PER_I32,   # one weight ROW apart (2048/3072 B)
        max_burst_bytes=HBM_BURST_BYTES,                     # 256B then jump a row
        n_streams=3,                                          # weight + scale + zp, separate tensors
        weight_bytes=cur.weight_bytes,
    )


def model_tiled(til: TiledLayout) -> AccessModel:
    g = til.geom
    # within a tile the weight is K-major contiguous -> a column-tile's whole K-walk is ONE run
    per_tile_weight = g.K * (til.NB // NIB_PER_I32) * BYTES_PER_I32
    return AccessModel(
        name=f"tiled K-major NB={til.NB} (+scale/zp interleaved)",
        needed_stride_bytes=BYTES_PER_I32,                   # fully sequential within a tile
        max_burst_bytes=per_tile_weight,                     # the whole [K,NB//8] block in one run
        n_streams=1,                                          # weight+scale+zp = one interleaved stream
        weight_bytes=til.weight_bytes,
    )


# ---------------------------------------------------------------------------------------------
# Validation harness — byte-exactness + alignment + the model table. Card-free.
# ---------------------------------------------------------------------------------------------
def _check(cond: bool, msg: str):
    if not cond:
        raise AssertionError("LAYOUT CHECK FAILED: " + msg)


def validate_geom(geom: WeightGeom, nb_sweep=(64, 128, 256, 512), verbose=True) -> dict:
    results = {}
    cur, ref = build_current_layout(geom)

    # (1) current-layout decoder is exact vs the oracle (pins the model to the REAL layout)
    cur_dec = cur.decode()
    _check(np.array_equal(cur_dec, ref),
           f"{geom.name}: current-layout byte-decode != oracle dequant")
    if verbose:
        print(f"[{geom.name}] current layout: byte-exact decode vs oracle  OK "
              f"(K={geom.K} N={geom.N} groups={geom.groups}, weight={cur.weight_bytes/1e6:.2f} MB)")

    am_cur = model_current(cur)
    results["current"] = am_cur

    for NB in nb_sweep:
        if geom.N % NB != 0:
            if verbose:
                print(f"[{geom.name}]   NB={NB}: skipped (N={geom.N} not divisible)")
            continue
        til = repack_to_tiled(cur, NB, align_row=True)

        # (2) new-layout round-trip is exact ELEMENT-FOR-ELEMENT vs the current-layout decode
        til_dec = til.decode()
        _check(til_dec.shape == cur_dec.shape,
               f"{geom.name} NB={NB}: tiled decode shape {til_dec.shape} != {cur_dec.shape}")
        _check(np.array_equal(til_dec, cur_dec),
               f"{geom.name} NB={NB}: tiled-layout decode != current-layout decode (VALUES MOVED!)")

        # (3) alignment + structural invariants
        _check(NB % NIB_PER_I32 == 0, f"NB={NB} not a multiple of 8")
        for t in til.tiles:
            _check(t.base % ALIGN_BURST == 0, f"{geom.name} NB={NB}: tile base {t.base} not 256B-aligned")
            _check(t.base % til.align_row == 0,
                   f"{geom.name} NB={NB}: tile base {t.base} not {til.align_row}B-aligned")
            _check(t.w_off % ALIGN_BURST == 0, f"weight sub-region not burst-aligned")
            _check(t.s_off % ALIGN_BURST == 0, f"scale sub-region not burst-aligned")
            _check(t.z_off % ALIGN_BURST == 0, f"zp sub-region not burst-aligned")
        # no group split across a tile: tiles split N; groups are along K -> structurally safe.
        _check(geom.N % NB == 0, "N not divisible by NB (would split a tile)")

        am_til = model_tiled(til)
        pad_pct = 100.0 * til.padding_bytes / til.total_bytes
        per_tile_ws = (geom.K * (NB // NIB_PER_I32) * BYTES_PER_I32) / 1e3   # KB, the SRAM working set
        results[f"tiled_NB{NB}"] = am_til
        if verbose:
            print(f"[{geom.name}]   NB={NB:4d}: byte-exact re-pack OK | "
                  f"pred MBU {am_cur.predicted_mbu():.2f} -> {am_til.predicted_mbu():.2f} "
                  f"(x{am_til.predicted_mbu()/am_cur.predicted_mbu():.2f}) | "
                  f"burst {am_cur.max_burst_bytes}B -> {am_til.max_burst_bytes//1024}KB | "
                  f"streams {am_cur.n_streams}->{am_til.n_streams} | "
                  f"per-tile WS {per_tile_ws:.0f} KB | padding {pad_pct:.2f}%")
    return results


def main():
    print("=" * 92)
    print("CARD-FREE int4 expert-weight read-MBU model + re-pack prototype  (Task #2)")
    print("Grounding: moe_wna16_hpu.py _repack_weight, test_fused_expert_op.py pack convention,")
    print("           KERNEL_TECHNICAL.md §2 contract, moe_ext_unpack_dequant_w4.c access pattern.")
    print("=" * 92)
    print(f"\nHBM model: burst={HBM_BURST_BYTES}B, eff curve [{MBU_MIN_EFF:.2f}..{MBU_MAX_EFF:.2f}] "
          f"tau={MBU_TAU_BYTES:.0f}B, per-extra-stream penalty {STREAM_PENALTY:.2f}; CALIBRATED so "
          f"current==~0.29 (absolute MBU is the on-card measure; the deliverable is the RATIO).\n")

    # Calibration self-check: the CURRENT-layout model MUST reproduce the observed ~0.29 floor
    # (loud if a future edit decalibrates the constants — the build-quality bar). Anchored on w13.
    _cal = model_current(build_current_layout(GLM52_W13)[0]).predicted_mbu()
    _check(0.27 <= _cal <= 0.31,
           f"model decalibrated: current-layout predicted MBU {_cal:.3f} not ~0.29 "
           f"(observed floor). Re-tune MBU_TAU_BYTES / STREAM_PENALTY.")
    print(f"Calibration check: current-layout model MBU = {_cal:.3f} (~0.29 observed floor)  OK\n")

    all_res = {}
    for geom in (GLM52_W13, GLM52_W2):
        all_res[geom.name] = validate_geom(geom)
        print()

    # Also exercise the generality profiles from KERNEL_ARCHITECTURE §7 (GS variety) to prove the
    # layout + byte-correctness hold across the MoE shape matrix, not just GLM.
    print("-" * 92)
    print("Generality (KERNEL_ARCHITECTURE §7 shape matrix) — byte-exactness across GS/shapes:")
    extra = [
        WeightGeom("DeepSeekV3-ish w13", K=7168, N=4096, GS=128),
        WeightGeom("MiniMax-ish w13 (GS=64)", K=6144, N=4096, GS=64),
        WeightGeom("odd-width w13 (GS=32)", K=5120, N=3072, GS=32),
    ]
    for geom in extra:
        validate_geom(geom, nb_sweep=(128, 256), verbose=True)
    print()

    # Headline summary.
    print("=" * 92)
    print("SUMMARY — predicted weight-read MBU (model; the box owner confirms on-card):")
    for name, res in all_res.items():
        cur = res["current"]
        best_k = max((k for k in res if k.startswith("tiled_")),
                     key=lambda k: res[k].predicted_mbu(), default=None)
        if best_k:
            best = res[best_k]
            print(f"  {name:18s}: current {cur.predicted_mbu():.2f}  ->  "
                  f"best {best.predicted_mbu():.2f} ({best_k})  =  "
                  f"x{best.predicted_mbu()/cur.predicted_mbu():.2f} lift")
    print("=" * 92)
    print("ALL BYTE-EXACTNESS + ALIGNMENT CHECKS PASSED (card-free).")
    print("Next: the on-card measurement steps QUEUED in MBU_DESIGN.md §7 (the card is the arbiter).")


if __name__ == "__main__":
    main()
