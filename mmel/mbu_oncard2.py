#!/usr/bin/env python3
"""On-card MBU measurement v2 — DECOMPOSED + the FAITHFUL stride test (Task #2 recalibration).

v1 (mbu_oncard.py) measured: live dequant read-MBU ~0.27 (confirms the floor), BUT the read-probe
showed NO lift from the K-blocked layout (x0.99) and the tiled correctness gate FAILED. v1's probe
was flawed: `tensor.sum(dim=0)` over a ROW-MAJOR contiguous weight reads the whole blob sequentially
either way, so it never reproduced the *strided K-walk* the design hypothesizes. This v2:

  1. DECOMPOSES the 0.27 floor: pure int4 read (contiguous), pure bf16 write, convert_from_uint4,
     the M=1 GEMM — to find WHERE the bandwidth goes (is the int4 read even the bottleneck?).
  2. FAITHFUL STRIDE TEST: a real M=1 GEMM where the contraction axis K is (a) the STRIDED/leading
     axis [K,N] (the row-major weight: reduce-dim is the slow axis) vs (b) the CONTIGUOUS/last axis
     [N,K] read as `x @ W.T` (K-major: the design's re-pack equivalent for a true GEMM). Same values,
     same card -> does making K contiguous actually raise achieved BW? THIS is the lever's real test.
  3. Fixes + runs the tiled correctness gate in EAGER (v1's lazy per-tile loop was 1.7ms + wrong).

Everything triple-checked (warm, sync, median over reps, re-run); --selftest is card-free."""
from __future__ import annotations

import argparse
import sys
import time

GS = 128
NIB = 8
BYTES_I32 = 4
UINT4_BIAS = 8
PEAK_HBM_TBPS = 2.45e12

GEOMS = {"w13": dict(K=6144, N=4096), "w2": dict(K=2048, N=6144)}


def _np():
    import numpy as np
    return np


def pack_int4_along_out(codes):
    np = _np()
    K, N = codes.shape
    c = (codes.astype(np.uint64) & 0xF).reshape(K, N // NIB, NIB)
    shifts = (4 * np.arange(NIB, dtype=np.uint64)).reshape(1, 1, NIB)
    return (c << shifts).sum(-1).astype(np.uint32).view(np.int32)


def sym_zero_packed(groups, N):
    np = _np()
    return pack_int4_along_out(np.full((groups, N), UINT4_BIAS, dtype=np.uint8))


def f32_to_bf16_u16(x):
    np = _np()
    return (x.view(np.uint32) >> 16).astype(np.uint16)


def bf16_u16_to_f32(u):
    np = _np()
    return (u.astype(np.uint32) << 16).view(np.float32)


def build_current(K, N, groups, seed=0):
    np = _np()
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 16, size=(K, N), dtype=np.uint8)
    scale_f = bf16_u16_to_f32(f32_to_bf16_u16(
        (rng.random((groups, N), dtype=np.float32) * 0.02 + 1e-3)))
    return codes, scale_f, pack_int4_along_out(codes), sym_zero_packed(groups, N)


def selftest():
    print("=== mbu_oncard2 SELFTEST (card-free) ===")
    np = _np()
    K, N, groups = 256, 128, 2
    codes, scale_f, w_packed, zp = build_current(K, N, groups, seed=3)
    # round-trip the pack
    P = w_packed.view(np.uint32).astype(np.uint64).reshape(K, N // NIB, 1)
    sh = (4 * np.arange(NIB, dtype=np.uint64)).reshape(1, 1, NIB)
    dec = ((P >> sh) & 0xF).astype(np.uint8).reshape(K, N)
    assert np.array_equal(dec, codes), "pack round-trip broken"
    print(f"  [ok] pack/unpack round-trip exact ({K}x{N})")
    print("=== SELFTEST PASS ===")
    return 0


def _sync(htorch):
    htorch.hpu.synchronize()


def _time(fn, htorch, reps, warm=15):
    import statistics as S
    for _ in range(warm):
        fn()
    _sync(htorch)
    s = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        _sync(htorch)
        s.append(time.perf_counter() - t0)
    return S.median(s)


def run(reps=40, geoms=("w13", "w2"), seed=0):
    import numpy as np
    import torch
    import habana_frameworks.torch as htorch
    dev = torch.device("hpu")
    lazy = htorch.is_lazy()
    print("=" * 96)
    print(f"ON-CARD MBU v2 (DECOMPOSED + faithful stride test) peak={PEAK_HBM_TBPS/1e12:.2f}TB/s "
          f"reps={reps} lazy={lazy}")
    print("=" * 96)
    try:
        fb, tb = torch.hpu.mem_get_info()
        print(f"  HBM free {fb/2**30:.1f}/{tb/2**30:.1f} GB")
    except Exception:                                            # noqa: BLE001
        pass

    out = {}
    for gn in geoms:
        K, N = GEOMS[gn]["K"], GEOMS[gn]["N"]
        groups = K // GS
        print(f"\n--- {gn}: K={K} N={N} groups={groups} ---")
        codes, scale_f, w_packed, zp = build_current(K, N, groups, seed=seed)
        wbytes = w_packed.size * BYTES_I32                       # int4 weight bytes (12.58/6.29 MB)
        bf16_bytes = K * N * 2                                   # the dequant OUTPUT bytes

        w = torch.from_numpy(w_packed).to(dev)                  # int32 [K,N//8]  (row-major)
        s = torch.from_numpy(scale_f).to(torch.bfloat16).to(dev)
        z = torch.from_numpy(zp).to(dev)
        x = torch.randn(1, K, dtype=torch.bfloat16, device=dev)
        _sync(htorch)

        # ---------- A. DECOMPOSE the floor ----------
        # (a1) pure int4 READ: reduce the int32 weight to a scalar (reads all wbytes, ~no write)
        def a_read():
            return w.sum()
        t_read = _time(a_read, htorch, reps)
        mbu_read = wbytes / (t_read * PEAK_HBM_TBPS)

        # (a2) convert_from_uint4 = read int4 + write bf16
        wb0 = torch.ops.hpu.convert_from_uint4(w, s, z, torch.bfloat16, None)
        _sync(htorch)
        # sanity vs numpy oracle
        zc = ((torch.from_numpy(zp).view(torch.int32).to(torch.int64).reshape(groups, N // NIB, 1)
               >> (4 * torch.arange(NIB))) & 0xF).to(torch.uint8).reshape(groups, N).numpy()
        grp = np.arange(K) // GS
        ref = (codes.astype(np.float32) - zc[grp].astype(np.float32)) * scale_f[grp]
        rel = float(np.linalg.norm(wb0.to(torch.float32).cpu().numpy() - ref) /
                    (np.linalg.norm(ref) + 1e-9))

        def a_conv():
            return torch.ops.hpu.convert_from_uint4(w, s, z, torch.bfloat16, None)
        t_conv = _time(a_conv, htorch, reps)
        # convert moves read(int4)+write(bf16); report MBU on BOTH the int4-read-only and the total
        mbu_conv_readonly = wbytes / (t_conv * PEAK_HBM_TBPS)
        mbu_conv_total = (wbytes + bf16_bytes) / (t_conv * PEAK_HBM_TBPS)

        # (a3) the M=1 GEMM on the already-dequantized bf16 weight (reads bf16, writes [1,N])
        def a_gemm_bf16():
            return torch.matmul(x, wb0)
        t_gemm_bf16 = _time(a_gemm_bf16, htorch, reps)
        mbu_gemm_bf16 = bf16_bytes / (t_gemm_bf16 * PEAK_HBM_TBPS)

        # (a4) the FULL production step: convert + GEMM
        def a_full():
            wb = torch.ops.hpu.convert_from_uint4(w, s, z, torch.bfloat16, None)
            return torch.matmul(x, wb)
        t_full = _time(a_full, htorch, reps)

        print(f"  [sanity] convert relNorm vs oracle {rel:.3e} ({'OK' if rel<1e-2 else 'BAD'})")
        print(f"  A1 int4 READ (sum)          {t_read*1e3:.4f} ms  read-MBU {mbu_read:.3f}  "
              f"(int4 {wbytes/1e6:.2f} MB)")
        print(f"  A2 convert_from_uint4       {t_conv*1e3:.4f} ms  int4-read-MBU {mbu_conv_readonly:.3f}"
              f"  | read+write-MBU {mbu_conv_total:.3f} (bf16 out {bf16_bytes/1e6:.1f} MB)")
        print(f"  A3 GEMM on bf16 weight      {t_gemm_bf16*1e3:.4f} ms  bf16-read-MBU {mbu_gemm_bf16:.3f}")
        print(f"  A4 FULL convert+GEMM        {t_full*1e3:.4f} ms  "
              f"(convert {100*t_conv/t_full:.0f}%, gemm-bf16 {100*t_gemm_bf16/t_full:.0f}%)")

        # ---------- B. FAITHFUL STRIDE TEST (a REAL GEMM, K strided vs K contiguous) ----------
        # Use a bf16 weight so we isolate the STRIDE effect (not int4 dequant). Two storage orders
        # of the SAME [K,N] values:
        #   (b1) W_kn  [K,N] row-major: matmul(x[1,K], W_kn) -> reduce over K = the LEADING/strided
        #        axis (stride N per K-step). This is the design's "current" (K is the slow axis).
        #   (b2) W_nk  [N,K] row-major: matmul(x[1,K], W_nk.T) -> the SAME math, but now K is the
        #        CONTIGUOUS/last axis of the stored weight (the design's K-major re-pack). A column's
        #        whole K-walk is one contiguous run. If the lever is real, b2 >> b1.
        Wkn = wb0.contiguous()                                  # [K,N] bf16
        Wnk = wb0.t().contiguous()                              # [N,K] bf16 (same values, transposed store)
        _sync(htorch)
        # verify same math
        r1 = torch.matmul(x, Wkn)
        r2 = torch.matmul(x, Wnk.t())
        _sync(htorch)
        gemm_match = float((torch.linalg.norm((r1 - r2).to(torch.float32)) /
                            (torch.linalg.norm(r1.to(torch.float32)) + 1e-9)).item())

        def b1():                                               # K strided (leading axis)
            return torch.matmul(x, Wkn)

        def b2():                                               # K contiguous (last axis, via .T)
            return torch.matmul(x, Wnk.t())
        t_b1 = _time(b1, htorch, reps)
        t_b2 = _time(b2, htorch, reps)
        mbu_b1 = bf16_bytes / (t_b1 * PEAK_HBM_TBPS)
        mbu_b2 = bf16_bytes / (t_b2 * PEAK_HBM_TBPS)
        stride_ratio = mbu_b2 / mbu_b1 if mbu_b1 > 0 else float("nan")
        print(f"  B  STRIDE TEST (bf16 GEMM, same values):  match relNorm {gemm_match:.1e}")
        print(f"     b1 K=leading/STRIDED [K,N]   {t_b1*1e3:.4f} ms  MBU {mbu_b1:.3f}")
        print(f"     b2 K=last/CONTIGUOUS [N,K].T {t_b2*1e3:.4f} ms  MBU {mbu_b2:.3f}  "
              f"-> x{stride_ratio:.2f}  (>1 == the layout lever is REAL)")

        # ---------- C. tiled int4 dequant correctness gate (EAGER-friendly, NB=128) ----------
        NB = 128 if N % 128 == 0 else 64
        n_tiles = N // NB
        # build the per-tile K-blocked int4 weight blocks on device
        codes_t = codes  # [K,N]
        blocks = np.empty((n_tiles, K, NB // NIB), dtype=np.int32)
        for t in range(n_tiles):
            blocks[t] = pack_int4_along_out(codes_t[:, t * NB:(t + 1) * NB])
        bdev = torch.from_numpy(blocks).to(dev)
        _sync(htorch)
        tile_deq = []
        for t in range(n_tiles):
            blk = bdev[t].contiguous()
            st = s[:, t * NB:(t + 1) * NB].contiguous()
            zt = z[:, (t * NB) // NIB:((t + 1) * NB) // NIB].contiguous()
            tile_deq.append(torch.ops.hpu.convert_from_uint4(blk, st, zt, torch.bfloat16, None))
        tiled = torch.cat(tile_deq, dim=1)
        _sync(htorch)
        gate = float((torch.linalg.norm((tiled - wb0).to(torch.float32)) /
                      (torch.linalg.norm(wb0.to(torch.float32)) + 1e-9)).item())
        print(f"  C  tiled int4 dequant gate (NB={NB}, {n_tiles} tiles): relNorm {gate:.3e} "
              f"{'PASS' if gate < 1e-2 else 'FAIL'}")

        out[gn] = dict(mbu_read=mbu_read, mbu_conv_readonly=mbu_conv_readonly,
                       mbu_conv_total=mbu_conv_total, mbu_gemm_bf16=mbu_gemm_bf16,
                       t_conv_ms=t_conv * 1e3, t_full_ms=t_full * 1e3,
                       mbu_stride_strided=mbu_b1, mbu_stride_contig=mbu_b2,
                       stride_ratio=stride_ratio, gemm_match=gemm_match,
                       tiled_gate_relNorm=gate, sanity_relNorm=rel)
        del w, s, z, x, wb0, Wkn, Wnk, bdev, tiled, tile_deq
        _sync(htorch)

    print("\n" + "=" * 96)
    print("v2 SUMMARY")
    for gn, d in out.items():
        print(f"  {gn}: int4-read-MBU {d['mbu_read']:.3f} | convert int4-read-MBU "
              f"{d['mbu_conv_readonly']:.3f} (r+w {d['mbu_conv_total']:.3f}) | "
              f"STRIDE x{d['stride_ratio']:.2f} (strided {d['mbu_stride_strided']:.3f} -> "
              f"contig {d['mbu_stride_contig']:.3f}) | tiled-gate {d['tiled_gate_relNorm']:.1e}")
    print("=" * 96)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--geoms", default="w13,w2")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    res = run(reps=a.reps, geoms=tuple(s.strip() for s in a.geoms.split(",") if s.strip()))
    if a.json:
        import json
        json.dump(res, open(a.json, "w"), indent=2)
        print(f"  wrote {a.json}")


if __name__ == "__main__":
    main()
