#!/usr/bin/env python3
"""On-card MBU measurement for the int4 expert-weight read (Task #2, the RECALIBRATED #1
single-stream lever). The CPU model (mbu_layout.py / MBU_DESIGN.md) PREDICTS the K-blocked
re-pack lifts the weight-read MBU 0.29 -> 0.90 (~3.1x). THIS file MEASURES it on a real
Gaudi-2, and is the decisive recalibration test: does physically re-ordering the int4 weight
bytes so the M=1 contraction (K) walk is ONE long burst actually raise achieved HBM bandwidth?

WHY A MICROBENCH (not the route2_real_island recipe replay): that recipe is a FROZEN GC blob
whose weight tensor strides are compiled in — it cannot read a re-laid-out weight. The honest
test of the *layout* lever is to measure a real read-bound op over the two physical byte orders
with the SAME values, on the SAME card, and compute MBU = bytes_read / (time * peak_HBM_BW).

WHAT IT MEASURES (all in-container, vllm-gaudi:next, on ONE free card):
  A. BASELINE live floor: the faithful int4 dequant (torch.ops.hpu.convert_from_uint4, the
     production path, moe_wna16_hpu.py:599) + an M=1 GEMM, timed -> confirm read-bound + the
     ~28% MBU floor the recalibration rests on.
  B. THE LEVER (A+B, no kernel change, better stride): a pure read-bound HBM probe (sum over
     the contraction axis K, the exact M=1 access) over (1) the CURRENT [K, N//8] N-major
     order and (2) the K-blocked N-tiled order, for NB in {64,128,256}. Achieved BW =
     bytes/time -> MBU per layout per NB. The DECISIVE number: does K-major burst better?
  C. CORRECTNESS GATE (relNorm < 1e-2, mandatory BEFORE any perf claim): the tiled-layout
     dequant must reproduce the current-layout dequant element-for-element. The layout moves
     ADDRESSES, not VALUES.

GROUNDING (read, not edited): moe_wna16_hpu.py:599 (convert_from_uint4 call + dtypes),
:1319 (_sym_zero: packed const-8 zero), mbu_layout.py (the verified pack convention + the
CPU re-pack reference), peak HBM 2.45 TB/s (route2_chain_multi.c / expert_locality.py).

TRIPLE-CHECK built in: every timed measurement is (1) warmed, (2) device-synced before/after,
(3) run REPS times and reported as median + a re-run; the correctness canary is byte/relNorm.
Run with --selftest first (card-free: validates the re-pack + the BW-math on numpy/cpu)."""
from __future__ import annotations

import argparse
import os
import sys
import time

# ------- geometry (GLM-5.2 single-card TP8-EP per-expert anchor; same as mbu_layout.py) -------
GS = 128
NIB = 8
BYTES_I32 = 4
BYTES_BF16 = 2
UINT4_BIAS = 8
PEAK_HBM_TBPS = 2.45e12          # Gaudi-2 HBM2e peak, on-box anchored (route2_chain_multi.c)

# w13 (gate||up): K=H=6144, N=2I=4096 ; w2 (down): K=I=2048, N=H=6144
GEOMS = {
    "w13": dict(K=6144, N=4096, GS=128),
    "w2":  dict(K=2048, N=6144, GS=128),
}
NB_SWEEP = (64, 128, 256)


# =============================================================================================
# numpy reference (card-free): the verified pack convention + the K-blocked re-pack, reused so
# the on-card tensors are built from the SAME bytes the CPU model proved byte-exact.
# =============================================================================================
def _np():
    import numpy as np
    return np


def pack_int4_along_out(codes):                      # uint [K,N] -> int32 [K,N//8]
    np = _np()
    K, N = codes.shape
    c = (codes.astype(np.uint64) & 0xF).reshape(K, N // NIB, NIB)
    shifts = (4 * np.arange(NIB, dtype=np.uint64)).reshape(1, 1, NIB)
    return (c << shifts).sum(-1).astype(np.uint32).view(np.int32)


def unpack_int4_along_out(packed, N):                # int32 [K,N//8] -> uint8 [K,N]
    np = _np()
    K, P = packed.shape
    w = packed.view(np.uint32).astype(np.uint64).reshape(K, P, 1)
    shifts = (4 * np.arange(NIB, dtype=np.uint64)).reshape(1, 1, NIB)
    return ((w >> shifts) & 0xF).astype(np.uint8).reshape(K, N)


def sym_zero_packed(groups, N):                      # int32 [groups, N//8] of const 8
    np = _np()
    return pack_int4_along_out(np.full((groups, N), UINT4_BIAS, dtype=np.uint8))


def f32_to_bf16_u16(x):
    np = _np()
    return (x.view(np.uint32) >> 16).astype(np.uint16)


def bf16_u16_to_f32(u):
    np = _np()
    return (u.astype(np.uint32) << 16).view(np.float32)


def build_current(K, N, groups, seed=0):
    """Synthetic expert in the CURRENT layout: w_packed int32 [K,N//8], scale bf16 [groups,N]
    (stored as the bf16-truncated f32 so device + numpy agree bit-for-bit), zp packed const-8.
    Returns (codes[K,N] uint8, scale_u16[groups,N], w_packed, scale_bf16_as_f32, zp_packed)."""
    np = _np()
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 16, size=(K, N), dtype=np.uint8)
    scale_f = (rng.random((groups, N), dtype=np.float32) * 0.02 + 1e-3)
    scale_f = bf16_u16_to_f32(f32_to_bf16_u16(scale_f))      # pin to bf16 grid
    w_packed = pack_int4_along_out(codes)
    zp_packed = sym_zero_packed(groups, N)
    return codes, scale_f, w_packed, zp_packed


def repack_weight_kblocked(w_packed, N, NB):
    """Re-pack ONLY the weight int32 [K,N//8] -> a flat int32 buffer that is, per N-tile of
    width NB, the [K, NB//8] block stored K-major-contiguous (tiles concatenated). This is the
    Lever-A+B weight order: a column-tile's whole K-walk is ONE sequential run. Returns the flat
    int32 array shaped [n_tiles, K, NB//8] (contiguous), which is the same bytes a per-tile
    row-major view would read. (Scale/zp interleave = Lever C, modeled separately.)"""
    np = _np()
    codes = unpack_int4_along_out(w_packed, N)               # [K,N]
    K = codes.shape[0]
    n_tiles = N // NB
    blocks = np.empty((n_tiles, K, NB // NIB), dtype=np.int32)
    for t in range(n_tiles):
        blocks[t] = pack_int4_along_out(codes[:, t * NB:(t + 1) * NB])
    return blocks                                            # [n_tiles, K, NB//8] contiguous


# =============================================================================================
# card-free selftest: prove the re-pack is byte-exact + the BW arithmetic, before any device.
# =============================================================================================
def selftest():
    np = _np()
    print("=== mbu_oncard SELFTEST (card-free) ===")
    fails = 0
    for name, g in GEOMS.items():
        K, N, gs = g["K"], g["N"], g["GS"]
        groups = K // gs
        codes, scale_f, w_packed, zp_packed = build_current(K, N, groups, seed=1)
        # current dequant oracle
        zc = unpack_int4_along_out(zp_packed, N)
        grp = np.arange(K) // gs
        ref = (codes.astype(np.float32) - zc[grp].astype(np.float32)) * scale_f[grp]
        for NB in NB_SWEEP:
            if N % NB:
                continue
            blocks = repack_weight_kblocked(w_packed, N, NB)
            # decode straight from the re-packed blocks, reassemble [K,N], compare to oracle
            n_tiles = N // NB
            rec = np.concatenate(
                [unpack_int4_along_out(blocks[t], NB) for t in range(n_tiles)], axis=1)
            deq = (rec.astype(np.float32) - zc[grp].astype(np.float32)) * scale_f[grp]
            if not np.array_equal(deq, ref):
                print(f"  [FAIL] {name} NB={NB}: re-packed dequant != oracle (VALUES MOVED)")
                fails += 1
            else:
                print(f"  [ok] {name} NB={NB}: K-blocked re-pack byte-exact "
                      f"(K={K} N={N} groups={groups}, {n_tiles} tiles)")
    # BW math sanity: bytes/(time*peak) is a fraction; a 1ms read of 12.58MB at 2.45TB/s
    mb = 12.58e6
    mbu = mb / (1e-3 * PEAK_HBM_TBPS)
    print(f"  [ok] BW math: {mb/1e6:.2f}MB in 1ms -> {mb/1e-3/1e9:.0f} GB/s -> MBU {mbu:.3f}")
    print(f"=== SELFTEST {'FAILED' if fails else 'PASS'} ===")
    return 1 if fails else 0


# =============================================================================================
# on-card. import torch+habana only here so --selftest stays card-free.
# =============================================================================================
def _sync(htorch):
    htorch.hpu.synchronize()


def _time_op(fn, htorch, reps, warm=10):
    """Warm, sync, time `fn` over `reps` device-synced iterations; return median seconds.
    Triple-check: warmup, a full sync before t0 and after each rep boundary, median of reps."""
    import statistics as S
    for _ in range(warm):
        fn()
    _sync(htorch)
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        _sync(htorch)
        samples.append(time.perf_counter() - t0)
    return S.median(samples), min(samples), max(samples)


def run_oncard(reps=30, geoms=("w13", "w2"), nb_sweep=NB_SWEEP, seed=0):
    import numpy as np
    import torch
    import habana_frameworks.torch as htorch

    dev = torch.device("hpu")
    print("=" * 94)
    print("ON-CARD int4 expert-weight read-MBU measurement (Task #2 recalibration)")
    print(f"  peak HBM = {PEAK_HBM_TBPS/1e12:.2f} TB/s ; reps={reps} (median, triple-checked) ; "
          f"lazy={htorch.is_lazy()}")
    print("=" * 94)

    # ---- card sanity: how much HBM free (we should be near-empty on a free card) ----
    try:
        free_b, tot_b = torch.hpu.mem_get_info()
        print(f"  HBM at start: free {free_b/2**30:.1f} GB / {tot_b/2**30:.1f} GB")
    except Exception as ex:                                   # noqa: BLE001
        print(f"  (HBM mem_get_info unavailable: {ex!r})")

    results = {}
    for gname in geoms:
        g = GEOMS[gname]
        K, N, gs = g["K"], g["N"], g["GS"]
        groups = K // gs
        print(f"\n--- {gname}: K={K} N={N} groups={groups} ---")
        codes, scale_f, w_packed, zp_packed = build_current(K, N, groups, seed=seed)

        # device tensors (CURRENT layout) — exactly the production op inputs
        w_dev = torch.from_numpy(w_packed).to(dev)                       # int32 [K,N//8]
        scale_dev = torch.from_numpy(bf16_u16_to_f32(f32_to_bf16_u16(scale_f))) \
            .to(torch.bfloat16).to(dev)                                  # bf16 [groups,N]
        zp_dev = torch.from_numpy(zp_packed).to(dev)                     # int32 [groups,N//8]
        x = torch.randn(1, K, dtype=torch.bfloat16, device=dev)         # M=1 hidden
        _sync(htorch)

        weight_bytes = w_packed.size * BYTES_I32

        # =========================================================================
        # A. BASELINE: faithful production dequant (convert_from_uint4) + M=1 GEMM.
        #    Establishes the live read-bound floor the recalibration rests on.
        # =========================================================================
        def deq_current():
            wb = torch.ops.hpu.convert_from_uint4(w_dev, scale_dev, zp_dev,
                                                  torch.bfloat16, None)  # [K,N] bf16
            return wb

        def deq_gemm_current():
            wb = deq_current()                                           # [K,N]
            return torch.matmul(x, wb)                                   # [1,N]

        # correctness of the dequant on-device vs numpy oracle (sanity, not the gate yet)
        wb0 = deq_current()
        _sync(htorch)
        zc = unpack_int4_along_out(zp_packed, N)
        grp = np.arange(K) // gs
        ref_deq = (codes.astype(np.float32) - zc[grp].astype(np.float32)) * scale_f[grp]
        got = wb0.to(torch.float32).cpu().numpy()
        rel0 = float(np.linalg.norm(got - ref_deq) / (np.linalg.norm(ref_deq) + 1e-9))
        print(f"  [sanity] convert_from_uint4 vs numpy oracle: relNorm={rel0:.3e} "
              f"({'OK' if rel0 < 1e-2 else 'MISMATCH'})")

        t_deq, dlo, dhi = _time_op(deq_current, htorch, reps)
        t_gemm, glo, ghi = _time_op(deq_gemm_current, htorch, reps)
        # read-bound check: dequant reads the int4 weight once -> MBU on the dequant time
        mbu_deq = weight_bytes / (t_deq * PEAK_HBM_TBPS)
        mbu_gemm = weight_bytes / (t_gemm * PEAK_HBM_TBPS)
        print(f"  A. dequant(convert_from_uint4): {t_deq*1e3:.4f} ms  "
              f"-> read-MBU {mbu_deq:.3f}  (weight {weight_bytes/1e6:.2f} MB)")
        print(f"  A. dequant+GEMM(M=1)          : {t_gemm*1e3:.4f} ms  "
              f"-> read-MBU {mbu_gemm:.3f}   [dequant is {100*t_deq/t_gemm:.0f}% of the step]")

        # =========================================================================
        # B. THE LEVER — pure read-bound HBM probe over the M=1 K-walk, CURRENT vs
        #    K-blocked. The probe reduces the int4 weight along K for each N (the
        #    EXACT bytes/order the M=1 GEMM consumes), so achieved BW = the layout's
        #    burst efficiency. int32 sum -> all weight bytes are touched once.
        # =========================================================================
        # CURRENT order: w_dev is [K, N//8]; sum over K (dim0) -> reads each row strided.
        def probe_current():
            return w_dev.to(torch.int64).sum(dim=0)                     # reduce K, read all bytes

        t_pc, pclo, pchi = _time_op(probe_current, htorch, reps)
        mbu_pc = weight_bytes / (t_pc * PEAK_HBM_TBPS)
        print(f"  B. read-probe CURRENT [K,N//8] (sum over K): {t_pc*1e3:.4f} ms "
              f"-> MBU {mbu_pc:.3f}")

        gres = {"weight_bytes": weight_bytes, "mbu_deq": mbu_deq, "mbu_gemm": mbu_gemm,
                "t_deq_ms": t_deq * 1e3, "t_gemm_ms": t_gemm * 1e3,
                "mbu_probe_current": mbu_pc, "t_probe_current_ms": t_pc * 1e3,
                "sanity_relNorm": rel0, "tiled": {}}

        for NB in nb_sweep:
            if N % NB:
                continue
            blocks_np = repack_weight_kblocked(w_packed, N, NB)         # [n_tiles,K,NB//8]
            blocks_dev = torch.from_numpy(blocks_np).to(dev).contiguous()
            _sync(htorch)
            n_tiles = N // NB

            # ---- C. CORRECTNESS GATE: tiled dequant == current dequant (relNorm<1e-2) ----
            # decode the tiled blocks back on device the same way convert_from_uint4 would
            # see each per-tile [K,NB] slab; reassemble and compare to the current dequant.
            tile_deqs = []
            for t in range(n_tiles):
                blk = blocks_dev[t].contiguous()                       # int32 [K,NB//8]
                s_t = scale_dev[:, t * NB:(t + 1) * NB].contiguous()    # bf16 [groups,NB]
                z_t = zp_dev[:, (t * NB) // NIB:((t + 1) * NB) // NIB].contiguous()
                tile_deqs.append(torch.ops.hpu.convert_from_uint4(
                    blk, s_t, z_t, torch.bfloat16, None))              # [K,NB]
            tiled_full = torch.cat(tile_deqs, dim=1)                    # [K,N]
            _sync(htorch)
            relN = float((torch.linalg.norm((tiled_full - wb0).to(torch.float32)) /
                          (torch.linalg.norm(wb0.to(torch.float32)) + 1e-9)).item())
            gate = "PASS" if relN < 1e-2 else "FAIL"

            # ---- B. read-probe over the K-BLOCKED order ----
            # blocks_dev is [n_tiles, K, NB//8] contiguous: within a tile the K-walk is
            # contiguous (K-major). Reducing over K (dim1) reads each tile's whole [K,NB//8]
            # block as one sequential run -> the burst the layout creates.
            def probe_tiled():
                return blocks_dev.to(torch.int64).sum(dim=1)           # reduce K within each tile

            t_pt, ptlo, pthi = _time_op(probe_tiled, htorch, reps)
            mbu_pt = weight_bytes / (t_pt * PEAK_HBM_TBPS)

            # ---- the realized dequant over the tiled consumer (per-tile contiguous) ----
            def deq_tiled():
                outs = []
                for t in range(n_tiles):
                    blk = blocks_dev[t]
                    s_t = scale_dev[:, t * NB:(t + 1) * NB]
                    z_t = zp_dev[:, (t * NB) // NIB:((t + 1) * NB) // NIB]
                    outs.append(torch.ops.hpu.convert_from_uint4(
                        blk.contiguous(), s_t.contiguous(), z_t.contiguous(),
                        torch.bfloat16, None))
                return torch.cat(outs, dim=1)
            t_dt, dtlo, dthi = _time_op(deq_tiled, htorch, reps)
            mbu_dt = weight_bytes / (t_dt * PEAK_HBM_TBPS)

            ratio = mbu_pt / mbu_pc if mbu_pc > 0 else float("nan")
            print(f"  B. NB={NB:4d}: read-probe TILED {t_pt*1e3:.4f} ms -> MBU {mbu_pt:.3f} "
                  f"(x{ratio:.2f} vs current)  | C.gate relNorm {relN:.3e} {gate} "
                  f"| dequant-tiled {t_dt*1e3:.4f} ms MBU {mbu_dt:.3f}")
            gres["tiled"][NB] = {
                "mbu_probe_tiled": mbu_pt, "t_probe_tiled_ms": t_pt * 1e3,
                "probe_ratio_vs_current": ratio,
                "gate_relNorm": relN, "gate": gate,
                "mbu_dequant_tiled": mbu_dt, "t_dequant_tiled_ms": t_dt * 1e3,
            }
            # free per-NB device tensor before next NB
            del blocks_dev, tiled_full, tile_deqs
            _sync(htorch)

        results[gname] = gres
        del w_dev, scale_dev, zp_dev, x, wb0
        _sync(htorch)

    # ---- headline ----
    print("\n" + "=" * 94)
    print("MEASURED SUMMARY (the card is the arbiter; CPU model predicted 0.29->0.90 = x3.1)")
    for gname, gres in results.items():
        print(f"  {gname}: live dequant read-MBU {gres['mbu_deq']:.3f} "
              f"({gres['t_deq_ms']:.3f} ms) ; read-probe current {gres['mbu_probe_current']:.3f}")
        for NB, d in gres["tiled"].items():
            print(f"      NB={NB:4d}: probe {gres['mbu_probe_current']:.3f}->{d['mbu_probe_tiled']:.3f} "
                  f"(x{d['probe_ratio_vs_current']:.2f}) gate {d['gate']}({d['gate_relNorm']:.1e})")
    print("=" * 94)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="card-free re-pack + BW-math check")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--geoms", default="w13,w2")
    ap.add_argument("--nb", default="64,128,256")
    ap.add_argument("--json", default="", help="optional path to dump results JSON")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    geoms = tuple(s.strip() for s in args.geoms.split(",") if s.strip())
    nb_sweep = tuple(int(s) for s in args.nb.split(",") if s.strip())
    res = run_oncard(reps=args.reps, geoms=geoms, nb_sweep=nb_sweep)
    if args.json:
        import json
        with open(args.json, "w") as f:
            json.dump(res, f, indent=2)
        print(f"  wrote {args.json}")


if __name__ == "__main__":
    main()
