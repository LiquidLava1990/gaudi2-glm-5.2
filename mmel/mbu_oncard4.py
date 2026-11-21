#!/usr/bin/env python3
"""On-card MBU v4 — FORCED-HBM, anti-cache, anti-DCE (Task #2 recalibration, final rigor).

v3 (amortized-lazy) gave MBU > 1.0 (impossible for real BW) and SIZE-INDEPENDENT convert time —
both signatures of (a) the resident weight being served from Gaudi-2's 48 MB SRAM cache (a single
12.58 MB expert weight FITS in SRAM, so the warmed re-read never hits HBM) and (b) chained op
outputs being dead-code-eliminated (never written to HBM). To measure the TRUE HBM read bandwidth
the live serve pays (where 78 layers x 32 experts evict SRAM constantly), v4:

  * ANTI-CACHE: allocate a POOL of `pool` distinct weight tensors whose TOTAL bytes >> 48 MB SRAM,
    and cycle through them so each read is a cold HBM read (the serve's real condition).
  * ANTI-DCE: accumulate every op output into a persistent buffer that is read back (.item()) at
    the end, so the compiler cannot elide the writes.
  * The STRIDE TEST (the actual lever) over the pool: K-strided [K,N] vs K-contiguous [N,K].T,
    same values, forced HBM, amortized -> the apples-to-apples ratio that decides the lever.

This is the honest BW the recalibration needs. Triple-checked (warm, median, re-run). The layout's
byte-correctness is already PROVEN (v2 gate relNorm 0.0). --selftest card-free."""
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
SRAM_MB = 48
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


def selftest():
    print("=== mbu_oncard4 SELFTEST (card-free) ===")
    np = _np()
    c = np.random.default_rng(7).integers(0, 16, (256, 128), dtype=np.uint8)
    w = pack_int4_along_out(c)
    P = w.view(np.uint32).astype(np.uint64).reshape(256, 16, 1)
    sh = (4 * np.arange(8, dtype=np.uint64)).reshape(1, 1, 8)
    assert np.array_equal(((P >> sh) & 0xF).astype(np.uint8).reshape(256, 128), c)
    # pool sizing math
    for gn, g in GEOMS.items():
        wb = (g["K"] * g["N"] * 2) / 1e6
        need = int(np.ceil(2 * SRAM_MB / wb))
        print(f"  [ok] {gn}: one bf16 weight {wb:.1f}MB -> pool>={need} to exceed {SRAM_MB}MB SRAM")
    print("=== SELFTEST PASS ===")
    return 0


def run(pool=8, chain=64, outer=12, geoms=("w13", "w2"), seed=0):
    import numpy as np
    import torch
    import habana_frameworks.torch as htorch
    dev = torch.device("hpu")
    print("=" * 96)
    print(f"ON-CARD MBU v4 FORCED-HBM peak={PEAK_HBM_TBPS/1e12:.2f}TB/s pool={pool} chain={chain} "
          f"outer={outer} lazy={htorch.is_lazy()}")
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
        bf16_one = K * N * 2
        pool_mb = pool * bf16_one / 1e6
        print(f"\n--- {gn}: K={K} N={N} groups={groups} | pool {pool}x{bf16_one/1e6:.1f}MB="
              f"{pool_mb:.0f}MB ({'>SRAM' if pool_mb > SRAM_MB else 'FITS-SRAM!'}) ---")

        # POOL of distinct bf16 weights (anti-cache). Build from int4 so values are realistic.
        rng = np.random.default_rng(seed)
        Wkn_pool, Wnk_pool = [], []
        w_int4_list, scale_list, zp = [], [], None
        for p in range(pool):
            codes = rng.integers(0, 16, (K, N), dtype=np.uint8)
            scale = bf16(rng.random((groups, N), dtype=np.float32) * 0.02 + 1e-3)
            wpk = torch.from_numpy(pack_int4_along_out(codes)).to(dev)
            spk = torch.from_numpy(scale).to(torch.bfloat16).to(dev)
            if zp is None:
                zp = torch.from_numpy(sym_zero_packed(groups, N)).to(dev)
            wb = torch.ops.hpu.convert_from_uint4(wpk, spk, zp, torch.bfloat16, None)
            Wkn_pool.append(wb.contiguous())
            Wnk_pool.append(wb.t().contiguous())
            w_int4_list.append(wpk)
            scale_list.append(spk)
        htorch.hpu.synchronize()
        wbytes = w_int4_list[0].numel() * BYTES_I32

        acc = torch.zeros(1, N, dtype=torch.float32, device=dev)   # anti-DCE accumulator
        x1 = torch.randn(1, K, dtype=torch.bfloat16, device=dev)

        def amort(step):
            # warm
            for _ in range(3):
                for i in range(chain):
                    step(i)
                htorch.hpu.synchronize()
            sm = []
            for _ in range(outer):
                htorch.hpu.synchronize()
                t0 = time.perf_counter()
                for i in range(chain):
                    step(i)
                htorch.hpu.synchronize()
                sm.append((time.perf_counter() - t0) / chain)
            _ = acc.sum().item()                                  # force the writes (anti-DCE)
            return S.median(sm)

        # A. int4 READ BW over the pool (cold HBM reads). reduce -> reads every byte.
        ai_acc = torch.zeros(1, dtype=torch.float32, device=dev)

        def step_read(i):
            nonlocal ai_acc
            ai_acc = ai_acc + w_int4_list[i % pool].to(torch.float32).sum().reshape(1)
        t_read = amort(step_read)
        _ = ai_acc.item()
        mbu_read = wbytes / (t_read * PEAK_HBM_TBPS)

        # B. convert_from_uint4 over the pool
        def step_conv(i):
            nonlocal acc
            wb = torch.ops.hpu.convert_from_uint4(w_int4_list[i % pool], scale_list[i % pool],
                                                  zp, torch.bfloat16, None)
            acc = acc + torch.matmul(x1, wb)                      # consume the full bf16 (anti-DCE)
        t_conv = amort(step_conv)
        mbu_conv_total = (wbytes + bf16_one) / (t_conv * PEAK_HBM_TBPS)
        mbu_conv_int4 = wbytes / (t_conv * PEAK_HBM_TBPS)

        print(f"  A int4 READ        {t_read*1e3:.4f} ms  read-MBU {mbu_read:.3f}")
        print(f"  B convert+consume  {t_conv*1e3:.4f} ms  int4-read-MBU {mbu_conv_int4:.3f} "
              f"| r+w-MBU {mbu_conv_total:.3f}")

        # C. STRIDE TEST over the pool (the lever). bf16 GEMM, forced HBM, consumed.
        stride_res = {}
        for M in (1, 16):
            xM = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
            accM = torch.zeros(M, N, dtype=torch.float32, device=dev)
            # match check
            a = torch.matmul(xM, Wkn_pool[0])
            b = torch.matmul(xM, Wnk_pool[0].t())
            htorch.hpu.synchronize()
            mm = float((torch.linalg.norm((a - b).to(torch.float32)) /
                        (torch.linalg.norm(a.to(torch.float32)) + 1e-9)).item())

            def step_b1(i):
                nonlocal accM
                accM = accM + torch.matmul(xM, Wkn_pool[i % pool])

            def step_b2(i):
                nonlocal accM
                accM = accM + torch.matmul(xM, Wnk_pool[i % pool].t())

            # reuse amort but with accM consumption
            def amortM(step):
                for _ in range(3):
                    for i in range(chain):
                        step(i)
                    htorch.hpu.synchronize()
                sm = []
                for _ in range(outer):
                    htorch.hpu.synchronize()
                    t0 = time.perf_counter()
                    for i in range(chain):
                        step(i)
                    htorch.hpu.synchronize()
                    sm.append((time.perf_counter() - t0) / chain)
                _ = accM.sum().item()
                return S.median(sm)
            tb1 = amortM(step_b1)
            tb2 = amortM(step_b2)
            mbu1 = bf16_one / (tb1 * PEAK_HBM_TBPS)
            mbu2 = bf16_one / (tb2 * PEAK_HBM_TBPS)
            ratio = mbu2 / mbu1 if mbu1 > 0 else float("nan")
            print(f"  C M={M:2d} STRIDE (match {mm:.0e}): strided[K,N] {tb1*1e3:.4f}ms MBU {mbu1:.3f}"
                  f" | contig[N,K].T {tb2*1e3:.4f}ms MBU {mbu2:.3f}  -> x{ratio:.2f}")
            stride_res[M] = dict(mbu_strided=mbu1, mbu_contig=mbu2, ratio=ratio, match=mm,
                                 t_strided_ms=tb1 * 1e3, t_contig_ms=tb2 * 1e3)

        out[gn] = dict(pool_mb=pool_mb, mbu_read=mbu_read, mbu_conv_int4=mbu_conv_int4,
                       mbu_conv_total=mbu_conv_total, t_conv_ms=t_conv * 1e3, stride=stride_res)
        del Wkn_pool, Wnk_pool, w_int4_list, scale_list, acc
        htorch.hpu.synchronize()

    print("\n" + "=" * 96)
    print("v4 SUMMARY (FORCED-HBM; lever = STRIDE ratio >1)")
    for gn, d in out.items():
        print(f"  {gn} (pool {d['pool_mb']:.0f}MB): int4-read-MBU {d['mbu_read']:.3f} | "
              f"convert r+w-MBU {d['mbu_conv_total']:.3f} | STRIDE M=1 x{d['stride'][1]['ratio']:.2f}"
              f" M=16 x{d['stride'][16]['ratio']:.2f}")
    print("=" * 96)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pool", type=int, default=8)
    ap.add_argument("--chain", type=int, default=64)
    ap.add_argument("--outer", type=int, default=12)
    ap.add_argument("--geoms", default="w13,w2")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    res = run(pool=a.pool, chain=a.chain, outer=a.outer,
              geoms=tuple(x.strip() for x in a.geoms.split(",") if x.strip()))
    if a.json:
        import json
        json.dump(res, open(a.json, "w"), indent=2)
        print(f"  wrote {a.json}")


if __name__ == "__main__":
    main()
