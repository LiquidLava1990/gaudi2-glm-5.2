#!/usr/bin/env python3
"""On-card MBU v3 — AMORTIZED-LAZY device-bound timing (Task #2 recalibration, decisive run).

v2 found the STRIDE TEST gives x0.85 (contiguous-K GEMM SLOWER than strided-K) — falsifying the
design's "K-major burst" premise — BUT v2 ran EAGER, where each op carries ~0.25ms host-launch
overhead (a 12MB read at "0.25ms" = ~50 GB/s = host-bound, NOT the real ~2.45TB/s BW). To get the
TRUE device bandwidth we must AMORTIZE the host launch: run an op CHAIN of M back-to-back launches
on the lazy stream, ONE sync, divide by M. That exposes the device-bound steady-state (what the
live serve actually pays once the recipe is hot).

Measures, device-bound (amortized over CHAIN launches):
  A. int4 weight READ BW (the floor the recalibration rests on) — contiguous reduce.
  B. convert_from_uint4 device BW (read int4 + write bf16) — the production dequant.
  C. STRIDE TEST: M=1 AND M=16 GEMM, K-strided [K,N] vs K-contiguous [N,K].T — does contiguous-K win?
  D. the FULL convert+GEMM device step time -> the honest single-stream per-expert cost.

Triple-check: warm, amortize over CHAIN, repeat OUTER times, report median; re-run knob. The
correctness of the layout (values unchanged) is already PROVEN byte-exact (v2 gate relNorm 0.0,
mbu_layout.py). --selftest is card-free."""
from __future__ import annotations

import argparse
import statistics as S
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
    sh = (4 * np.arange(NIB, dtype=np.uint64)).reshape(1, 1, NIB)
    return (c << sh).sum(-1).astype(np.uint32).view(np.int32)


def sym_zero_packed(groups, N):
    np = _np()
    return pack_int4_along_out(np.full((groups, N), UINT4_BIAS, dtype=np.uint8))


def bf16(x):
    np = _np()
    return ((x.view(np.uint32) >> 16).astype(np.uint16).astype(np.uint32) << 16).view(np.float32)


def build(K, N, groups, seed=0):
    np = _np()
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 16, size=(K, N), dtype=np.uint8)
    scale = bf16(rng.random((groups, N), dtype=np.float32) * 0.02 + 1e-3)
    return codes, scale, pack_int4_along_out(codes), sym_zero_packed(groups, N)


def selftest():
    print("=== mbu_oncard3 SELFTEST (card-free) ===")
    np = _np()
    c, s, w, z = build(256, 128, 2, 5)
    P = w.view(np.uint32).astype(np.uint64).reshape(256, 16, 1)
    sh = (4 * np.arange(8, dtype=np.uint64)).reshape(1, 1, 8)
    assert np.array_equal(((P >> sh) & 0xF).astype(np.uint8).reshape(256, 128), c)
    print("  [ok] pack round-trip exact")
    print("=== SELFTEST PASS ===")
    return 0


def amortized(make_fn, htorch, chain=50, outer=10, warm=3):
    """Time a CHAIN of `chain` back-to-back lazy launches with ONE sync, /chain; median over
    `outer`. make_fn() must enqueue ONE op and return its output (kept live to force the chain).
    This amortizes host launch -> device-bound steady-state time per op."""
    # warm (lands the recipe in cache)
    for _ in range(warm):
        o = None
        for _ in range(chain):
            o = make_fn(o)
        htorch.hpu.synchronize()
    samples = []
    for _ in range(outer):
        htorch.hpu.synchronize()
        t0 = time.perf_counter()
        o = None
        for _ in range(chain):
            o = make_fn(o)
        htorch.hpu.synchronize()
        samples.append((time.perf_counter() - t0) / chain)
    return S.median(samples)


def run(chain=50, outer=12, geoms=("w13", "w2"), seed=0):
    import numpy as np
    import torch
    import habana_frameworks.torch as htorch
    dev = torch.device("hpu")
    print("=" * 96)
    print(f"ON-CARD MBU v3 AMORTIZED-LAZY (device-bound) peak={PEAK_HBM_TBPS/1e12:.2f}TB/s "
          f"chain={chain} outer={outer} lazy={htorch.is_lazy()}")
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
        codes, scale, w_packed, zp = build(K, N, groups, seed)
        wbytes = w_packed.size * BYTES_I32
        bf16_out = K * N * 2

        w = torch.from_numpy(w_packed).to(dev)
        s = torch.from_numpy(scale).to(torch.bfloat16).to(dev)
        z = torch.from_numpy(zp).to(dev)
        htorch.hpu.synchronize()

        # A. int4 READ BW — reduce reads every weight byte; accumulate to chain
        def mk_read(prev):
            r = w.to(torch.int32).abs().sum()
            return r if prev is None else (r + prev * 0)
        t_read = amortized(mk_read, htorch, chain, outer)
        mbu_read = wbytes / (t_read * PEAK_HBM_TBPS)

        # sanity convert
        wb0 = torch.ops.hpu.convert_from_uint4(w, s, z, torch.bfloat16, None)
        htorch.hpu.synchronize()
        zc = ((torch.from_numpy(zp).view(torch.int32).to(torch.int64).reshape(groups, N // NIB, 1)
               >> (4 * torch.arange(NIB))) & 0xF).to(torch.uint8).reshape(groups, N).numpy()
        grp = np.arange(K) // GS
        ref = (codes.astype(np.float32) - zc[grp].astype(np.float32)) * scale[grp]
        rel = float(np.linalg.norm(wb0.to(torch.float32).cpu().numpy() - ref) /
                    (np.linalg.norm(ref) + 1e-9))

        # B. convert_from_uint4 device BW
        def mk_conv(prev):
            r = torch.ops.hpu.convert_from_uint4(w, s, z, torch.bfloat16, None)
            return r if prev is None else r  # each independent; chain via re-launch
        t_conv = amortized(mk_conv, htorch, chain, outer)
        mbu_conv_total = (wbytes + bf16_out) / (t_conv * PEAK_HBM_TBPS)
        mbu_conv_int4 = wbytes / (t_conv * PEAK_HBM_TBPS)

        print(f"  [sanity] convert relNorm {rel:.3e} ({'OK' if rel<1e-2 else 'BAD'})")
        print(f"  A int4 READ        {t_read*1e3:.4f} ms  read-MBU {mbu_read:.3f}  (int4 {wbytes/1e6:.2f}MB)")
        print(f"  B convert_from_uint4 {t_conv*1e3:.4f} ms  int4-read-MBU {mbu_conv_int4:.3f} "
              f"| r+w-MBU {mbu_conv_total:.3f} (out {bf16_out/1e6:.1f}MB bf16)")

        # C. STRIDE TEST at M=1 and M=16: K-strided [K,N] vs K-contiguous [N,K].T
        Wkn = wb0.contiguous()          # [K,N]
        Wnk = wb0.t().contiguous()      # [N,K]
        htorch.hpu.synchronize()
        stride_res = {}
        for M in (1, 16):
            xM = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
            htorch.hpu.synchronize()
            # match check
            a = torch.matmul(xM, Wkn)
            b = torch.matmul(xM, Wnk.t())
            htorch.hpu.synchronize()
            mm = float((torch.linalg.norm((a - b).to(torch.float32)) /
                        (torch.linalg.norm(a.to(torch.float32)) + 1e-9)).item())

            def mk_b1(prev, _x=xM):
                r = torch.matmul(_x, Wkn)
                return r if prev is None else r

            def mk_b2(prev, _x=xM):
                r = torch.matmul(_x, Wnk.t())
                return r if prev is None else r
            tb1 = amortized(mk_b1, htorch, chain, outer)
            tb2 = amortized(mk_b2, htorch, chain, outer)
            # GEMM reads the bf16 weight (dominant) once per call
            mbu1 = bf16_out / (tb1 * PEAK_HBM_TBPS)
            mbu2 = bf16_out / (tb2 * PEAK_HBM_TBPS)
            ratio = mbu2 / mbu1 if mbu1 > 0 else float("nan")
            print(f"  C M={M:2d} STRIDE (match {mm:.0e}): strided[K,N] {tb1*1e3:.4f}ms MBU {mbu1:.3f}"
                  f"  | contig[N,K].T {tb2*1e3:.4f}ms MBU {mbu2:.3f}  -> x{ratio:.2f}")
            stride_res[M] = dict(mbu_strided=mbu1, mbu_contig=mbu2, ratio=ratio,
                                 t_strided_ms=tb1 * 1e3, t_contig_ms=tb2 * 1e3, match=mm)

        # D. FULL convert+GEMM (M=1) device step
        xM1 = torch.randn(1, K, dtype=torch.bfloat16, device=dev)
        htorch.hpu.synchronize()

        def mk_full(prev):
            wb = torch.ops.hpu.convert_from_uint4(w, s, z, torch.bfloat16, None)
            r = torch.matmul(xM1, wb)
            return r if prev is None else r
        t_full = amortized(mk_full, htorch, chain, outer)
        print(f"  D FULL convert+GEMM(M=1) {t_full*1e3:.4f} ms/step (device-bound, amortized)")

        out[gn] = dict(mbu_read=mbu_read, mbu_conv_int4=mbu_conv_int4,
                       mbu_conv_total=mbu_conv_total, t_conv_ms=t_conv * 1e3,
                       t_full_ms=t_full * 1e3, sanity_relNorm=rel, stride=stride_res)
        del w, s, z, wb0, Wkn, Wnk
        htorch.hpu.synchronize()

    print("\n" + "=" * 96)
    print("v3 SUMMARY (device-bound; the layout lever = STRIDE ratio >1)")
    for gn, d in out.items():
        s1 = d["stride"][1]["ratio"]
        s16 = d["stride"][16]["ratio"]
        print(f"  {gn}: int4-read-MBU {d['mbu_read']:.3f} | convert r+w-MBU {d['mbu_conv_total']:.3f}"
              f" | STRIDE M=1 x{s1:.2f}  M=16 x{s16:.2f} | full-step {d['t_full_ms']:.4f}ms")
    print("=" * 96)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--chain", type=int, default=50)
    ap.add_argument("--outer", type=int, default=12)
    ap.add_argument("--geoms", default="w13,w2")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    res = run(chain=a.chain, outer=a.outer,
              geoms=tuple(x.strip() for x in a.geoms.split(",") if x.strip()))
    if a.json:
        import json
        json.dump(res, open(a.json, "w"), indent=2)
        print(f"  wrote {a.json}")


if __name__ == "__main__":
    main()
