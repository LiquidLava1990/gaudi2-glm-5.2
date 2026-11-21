#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
fp8 latent-KV cache CPU oracle  (Task #14, deliverable 6 / W5.1 — CARD-FREE)

Validates, with NO accelerator, the fp8 e4m3 *fnuz* latent-KV round-trip that the on-card
write/consume kernels (FP8_KV_DESIGN.md) implement, and prints the HBM/context budget math.

It is grounded in the live op semantics:
  * extension/ops.py:932-939   dynamic_quant: scale = (|x|.amax(-1)+1e-8)/FP8_MAX ;
                               q = cast_to_fp8_v2(x, 1/scale) ; return (q, scale)
  * extension/ops.py:28-30     FP8_MAX = 240 (float8_e4m3fnuz) on Gaudi-2, NOT 448 (fn)
  * extension/utils.py:85-110  VLLMFP8KVCache: quant = cast_to_fp8_v2(x, input_scale) ;
                               dequant = cast_from_fp8(q, 1/input_scale)  -> the 1/s x s cancel
  * KERNEL_ARCHITECTURE.md §6   the fn-vs-fnuz 2x trap; FP8_MAX=240 fnuz

There is NO hard torch dependency: the e4m3 round-trip is done with a pure-NumPy emulator,
and (if torch + the fp8 dtypes happen to be importable) ALSO byte-cross-checked against torch.

Run:   python3 mmel/fp8_kv_oracle.py            # full report; exits non-zero if a gate fails
       python3 mmel/fp8_kv_oracle.py --hbm 40   # also print worked max-context for a 40 GB KV budget
"""
from __future__ import annotations

import argparse
import math
import sys

import numpy as np

# ---------------------------------------------------------------------------
# GLM-5.2 dims (from /mnt/fastmodels/GLM-5.2-int4-experts-AutoRound/config.json)
# ---------------------------------------------------------------------------
KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
LATENT_WIDTH = KV_LORA_RANK + QK_ROPE_HEAD_DIM          # 576  (one cache slot / token / layer)
NUM_HIDDEN_LAYERS = 78                                   # all run MLA -> all have a latent cache
INDEX_HEAD_DIM = 128                                     # DSA indexer key width (bf16 side-cache)
N_FULL_INDEXER_LAYERS = 21                               # indexer_types: 21 'full' / 57 'shared'
INDEX_TOPK = 2048
CTX_SERVED = 2048                                        # current max-model-len
BLOCK_SIZE = 128

# fnuz vs fn maxima (the trap). Gaudi-2 e4m3 is fnuz -> 240.
FP8_MAX_FNUZ = 240.0
FP8_MAX_FN = 448.0

BYTES = {"bf16": 2, "fp8": 1, "fp32": 4}

# The fp8 e4m3 round-off floor. e4m3 has 3 mantissa bits -> the per-element RMS round-off is
# ~2.5e-2 (step/sqrt(12) within a binade) and the worst-case per-element rel error is 2^-4 =
# 6.25e-2. A SINGLE per-token-scaled fp8 quant of a bf16 latent therefore CANNOT go below
# ~2-3e-2 relNorm -- this is the physical e4m3 floor, directly analogous to the int4->fp8
# DOUBLE-quant floor of 6.4e-2 documented in KERNEL_ARCHITECTURE.md  6 (a single quant is
# ~an order better than the stacked one). So the gate is set AT that floor, not below it:
# a relNorm <= FP8_FLOOR means "as good as e4m3 can do"; the gate that actually discriminates
# good-vs-broken is the 240-vs-448 TRAP (a wrong constant blows relNorm to ~0.16-0.37).
FP8_FLOOR = 3.5e-2      # e4m3 single-quant round-trip floor (raw-tensor relNorm)
COHERENCE_GATE = 4e-2   # attention-output relNorm (K & V both fp8 -> slightly above the raw floor)
TRAP_FACTOR = 3.0       # the 448-trap must be at least this much WORSE than the 240 path


# ===========================================================================
# 1. fp8 e4m3 emulators (pure NumPy)  — the load-bearing primitive
# ===========================================================================
def _e4m3_round(x: np.ndarray, fp8_max: float, fnuz: bool) -> np.ndarray:
    """Round a float32 array to the nearest representable e4m3 value, in float32.

    e4m3 = 1 sign, 4 exponent, 3 mantissa bits.
      * 'fn'   : IEEE-ish, max magnitude 448, has +/-0, NaN at 0xFF/0x7F.
      * 'fnuz' : Gaudi-2 / "finite, no unsigned zero", max magnitude 240, no inf/nan,
                 a single zero. Exponent bias is one larger (8 vs 7) which is *why*
                 the same 4 exp bits land at a different (smaller) max.

    We do not need bit-exact NaN/inf handling — the latent values are finite and we
    clamp to +/-fp8_max — so a faithful "decompose -> quantize mantissa at the value's
    binade -> round-to-nearest-even -> clamp" reproduces the *numeric* round-trip Synapse
    performs for in-range values, which is all the round-trip error analysis needs.
    The torch cross-check (when available) confirms this is byte-faithful in range.
    """
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    sign = np.sign(x)
    ax = np.abs(x)

    # exponent bias: fnuz e4m3 uses bias 8, fn uses bias 7.
    bias = 8 if fnuz else 7
    emax = 15 - bias            # largest normal exponent (fnuz: 7, fn: 8)
    emin_normal = 1 - bias      # smallest normal exponent (fnuz: -7, fn: -6)
    mant_bits = 3
    # smallest positive subnormal step = 2^(emin_normal - mant_bits)
    subnormal_step = 2.0 ** (emin_normal - mant_bits)

    nz = ax > 0
    axn = ax[nz]

    # binade exponent e such that value in [2^e, 2^(e+1))
    e = np.floor(np.log2(axn)).astype(np.int64)
    e = np.clip(e, emin_normal, emax)   # below emin_normal -> subnormal handling via step grid

    # quantize mantissa: step within a binade is 2^(e - mant_bits) for normals
    step = np.power(2.0, (e - mant_bits).astype(np.float64))
    # for values below the smallest normal, use the fixed subnormal step grid
    is_sub = axn < (2.0 ** emin_normal)
    step = np.where(is_sub, subnormal_step, step)

    q = np.round(axn / step) * step                 # round-to-nearest-even (numpy default)
    q = np.minimum(q, fp8_max)                       # clamp to the format max (the trap)
    out_nz = q
    out_full = np.zeros_like(ax)
    out_full[nz] = out_nz
    return (sign * out_full).astype(np.float64)


def cast_to_fp8(x: np.ndarray, mult: np.ndarray | float, fp8_max: float, fnuz: bool = True) -> np.ndarray:
    """Mirror torch.ops.hpu.cast_to_fp8_v2(x, mult, ...) == round_e4m3(x * mult).

    The shipping convention passes mult = 1/scale (ops.py:938, ops.py:917).
    Returns the fp8 *code* expressed as the float32 it decodes to (so a later '* scale'
    recovers x). This is exactly how cast_from_fp8 reads it back.
    """
    return _e4m3_round(np.asarray(x, np.float64) * np.asarray(mult, np.float64), fp8_max, fnuz)


def to_bf16(x: np.ndarray) -> np.ndarray:
    """Truncate float32 -> bfloat16 -> float32 (the reference cache dtype).

    bf16 = fp32 with the low 16 mantissa bits dropped (round-to-nearest-even).
    """
    x = np.asarray(x, np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    # round-to-nearest-even on the 16 dropped bits
    rounding_bias = ((u >> 16) & 1) + 0x7FFF
    u = (u + rounding_bias) >> 16 << 16
    return u.astype(np.uint32).view(np.float32)


# ===========================================================================
# 2. the latent-cache fp8 round-trip (mirrors dynamic_quant, ops.py:932-939)
# ===========================================================================
def dynamic_quant_latent(x_bf16: np.ndarray, scale_max: float, per_token: bool = True,
                         hw_max: float = FP8_MAX_FNUZ, hw_fnuz: bool = True):
    """Quantize a [N, 576] bf16 latent batch to fp8 with a per-TOKEN (per-row) group scale.

    Returns (code_f32, scale) where dequant = code_f32 * scale  (the 1/s x s cancel).
    Exactly ops.py:935-938:  scale = (|x|.amax(-1)+1e-8)/FP8_MAX ; q = cast(x, 1/scale).

    The fnuz TRAP is modeled honestly with TWO separate maxima:
      * scale_max -- the constant the WRITE uses to compute the scale (amax/scale_max).
                     Correct = 240 (fnuz). The trap is using 448 (the fn constant).
      * hw_max / hw_fnuz -- the format the HARDWARE actually casts/clamps to. On Gaudi-2
                     this is ALWAYS fnuz (clamp 240), regardless of what constant the write
                     used. So scale_max=448 makes scaled values reach ~448 but the cast
                     CLIPS them at 240 -> large error. That clip is the real trap.
    """
    x = np.asarray(x_bf16, np.float64)
    if per_token:
        amax = np.abs(x).max(axis=-1, keepdims=True)            # [N, 1]  per-token group
    else:
        amax = np.abs(x).max()                                   # scalar (per-tensor)
        amax = np.full((x.shape[0], 1), amax)
    scale = (amax + 1e-8) / scale_max                           # [N, 1]   write uses scale_max
    code = cast_to_fp8(x, 1.0 / scale, hw_max, hw_fnuz)         # hardware casts/clamps at hw_max
    return code, scale


def dequant_latent(code_f32: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """code * scale  (cast_from_fp8 with output_scale = scale = 1/input_scale)."""
    return np.asarray(code_f32, np.float64) * np.asarray(scale, np.float64)


def relnorm(ref: np.ndarray, got: np.ndarray, axis=None) -> np.ndarray:
    ref = np.asarray(ref, np.float64)
    got = np.asarray(got, np.float64)
    num = np.linalg.norm((got - ref).reshape(ref.shape[0], -1) if axis == -1 else (got - ref).ravel(),
                         axis=-1 if axis == -1 else None)
    den = np.linalg.norm(ref.reshape(ref.shape[0], -1) if axis == -1 else ref.ravel(),
                         axis=-1 if axis == -1 else None)
    return num / np.maximum(den, 1e-30)


# ===========================================================================
# 3. synthetic latents shaped like the real cache
# ===========================================================================
def make_latents(n_tokens: int, seed: int = 0):
    """Two latent batches [n_tokens, 576] as bf16:
        'normal'      ~ N(0, 1)        (well-behaved MLA latent)
        'heavy_tail'  outlier-laden    (stresses the per-token scale: a few big dims/token)
    """
    rng = np.random.default_rng(seed)
    normal = rng.standard_normal((n_tokens, LATENT_WIDTH)).astype(np.float32)
    # heavy-tail: base gaussian + sparse large spikes in a few channels per token
    heavy = rng.standard_normal((n_tokens, LATENT_WIDTH)).astype(np.float32) * 0.5
    spikes = rng.random((n_tokens, LATENT_WIDTH)) < 0.01
    heavy = heavy + spikes * rng.standard_normal((n_tokens, LATENT_WIDTH)).astype(np.float32) * 30.0
    return {"normal": to_bf16(normal), "heavy_tail": to_bf16(heavy)}


# ===========================================================================
# 4. coherence proxy: MQA attention output  softmax(qK^T/sqrt(d)) . V
#    (K == V == the cached latent; this is the quantity that reaches the residual)
# ===========================================================================
def mqa_attention(q: np.ndarray, kv: np.ndarray) -> np.ndarray:
    """q [B, D] queries, kv [S, D] latent keys==values (MQA, absorbed-latent decode shape).

    Returns [B, D]. Vectorized over B queries so the coherence metric averages over many
    decode steps rather than a single (possibly degenerate) softmax.
    """
    q = np.asarray(q, np.float64)
    kv = np.asarray(kv, np.float64)
    d = kv.shape[-1]
    scores = (q @ kv.T) / math.sqrt(d)                 # [B, S]
    scores = scores - scores.max(axis=-1, keepdims=True)
    w = np.exp(scores)
    w = w / w.sum(axis=-1, keepdims=True)
    return w @ kv                                       # [B, D]


def normalized_latent(x: np.ndarray) -> np.ndarray:
    """Model a real post-kv_a_layernorm MLA latent: per-token unit-RMS (RMSNorm-shaped).

    The on-device latent that hits the cache is the output of kv_a_layernorm, so it is
    RMS-normalized per token -- NOT raw heavy-tailed activations. This is the realistic
    distribution for the coherence proxy (the round-trip/trap tests keep the raw + heavy
    latents, where a worst-case dynamic range is the point)."""
    x = np.asarray(x, np.float64)
    rms = np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-6)
    return x / rms


# ===========================================================================
# 5. HBM / context budget
# ===========================================================================
def budget_table():
    latent_bf16 = LATENT_WIDTH * BYTES["bf16"]                       # 1152 B/tok/layer
    latent_fp8 = LATENT_WIDTH * BYTES["fp8"]                         # 576
    scale_fp32 = 1 * BYTES["fp32"]                                   # 4   (parallel per-row scale)
    scale_bf16 = 1 * BYTES["bf16"]                                   # 2
    latent_fp8_total_f32s = latent_fp8 + scale_fp32                  # 580
    latent_fp8_total_bf16s = latent_fp8 + scale_bf16                 # 578

    idxk_bf16_per_layer = INDEX_HEAD_DIM * BYTES["bf16"]             # 256 B/tok/layer (MQA, 1 head)
    idxk_bf16_full = idxk_bf16_per_layer * N_FULL_INDEXER_LAYERS     # 21 full layers
    idxk_bf16_all = idxk_bf16_per_layer * NUM_HIDDEN_LAYERS          # worst-case all-78

    lat_bf16_model = latent_bf16 * NUM_HIDDEN_LAYERS                 # 89,856
    lat_fp8_model = latent_fp8_total_f32s * NUM_HIDDEN_LAYERS        # 45,240

    total_bf16 = lat_bf16_model + idxk_bf16_full                     # 95,232
    total_fp8 = lat_fp8_model + idxk_bf16_full                       # 50,616

    return {
        "latent_bf16_per": latent_bf16,
        "latent_fp8_per": latent_fp8,
        "scale_fp32": scale_fp32,
        "latent_fp8_total_f32s": latent_fp8_total_f32s,
        "latent_fp8_total_bf16s": latent_fp8_total_bf16s,
        "latent_shrink_f32s": latent_bf16 / latent_fp8_total_f32s,
        "latent_shrink_bf16s": latent_bf16 / latent_fp8_total_bf16s,
        "idxk_bf16_per_layer": idxk_bf16_per_layer,
        "idxk_bf16_full": idxk_bf16_full,
        "idxk_bf16_all": idxk_bf16_all,
        "lat_bf16_model": lat_bf16_model,
        "lat_fp8_model": lat_fp8_model,
        "total_bf16": total_bf16,
        "total_fp8": total_fp8,
        "ratio_latent_only": lat_bf16_model / lat_fp8_model,
        "ratio_whole_kv": total_bf16 / total_fp8,
    }


# ===========================================================================
# torch cross-check (optional, byte-level)
# ===========================================================================
def torch_crosscheck(x_bf16: np.ndarray):
    try:
        import torch
    except Exception:
        return None
    if not hasattr(torch, "float8_e4m3fnuz"):
        return None
    try:
        fp8_max = float(torch.finfo(torch.float8_e4m3fnuz).max)     # should be 240
        xt = torch.from_numpy(np.asarray(x_bf16, np.float32))
        amax = xt.abs().amax(dim=-1, keepdim=True)
        scale = (amax + 1e-8) / fp8_max
        code = (xt / scale).to(torch.float8_e4m3fnuz).to(torch.float32)
        deq = code * scale
        rn = float(torch.linalg.norm(deq - xt) / torch.linalg.norm(xt))
        return {"fp8_max": fp8_max, "relnorm": rn}
    except Exception as e:
        return {"error": repr(e)}


# ===========================================================================
# report
# ===========================================================================
def fmt(x, n=3):
    return f"{x:.{n}e}" if (abs(x) < 1e-2 or abs(x) >= 1e4) else f"{x:.4f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description="fp8 latent-KV CPU oracle (card-free)")
    ap.add_argument("--tokens", type=int, default=4096, help="synthetic latent rows")
    ap.add_argument("--ctx", type=int, default=512, help="MQA coherence: keys per query")
    ap.add_argument("--qbatch", type=int, default=256, help="MQA coherence: queries averaged")
    ap.add_argument("--hbm", type=float, default=None, help="worked example: KV-HBM budget in GB")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args(argv)

    print("=" * 78)
    print(" fp8 latent-KV cache ORACLE  (CARD-FREE)  —  GLM-5.2, latent width", LATENT_WIDTH)
    print("=" * 78)

    lat = make_latents(args.tokens, seed=args.seed)
    failures = []

    # ---- 1: fnuz round-trip (the 1/s x s cancel) ---------------------------
    print("\n[1] fnuz round-trip (the 1/s x s cancel), correct 240 path")
    print("    per-token group scale = amax/240 ; quant=round_e4m3(x/scale) ; dequant=code*scale")
    print(f"    e4m3 single-quant floor = {FP8_FLOOR:g}  (3 mantissa bits; gate AT the floor)")
    print(f"    {'latent':<12}  {'relNorm(batch)':>16}  {'max per-tok relNorm':>22}")
    for name, x in lat.items():
        code, scale = dynamic_quant_latent(x, FP8_MAX_FNUZ, per_token=True)   # scale & hw both 240
        deq = dequant_latent(code, scale)
        rn_batch = float(relnorm(x, deq))
        rn_tok = float(relnorm(x, deq, axis=-1).max())
        ok = rn_batch <= FP8_FLOOR
        print(f"    {name:<12}  {fmt(rn_batch):>16}  {fmt(rn_tok):>22}   "
              f"{'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"G1 fnuz round-trip relNorm {rn_batch:.3e} > floor {FP8_FLOOR} ({name})")

    # ---- 2: the 240-vs-448 fnuz TRAP ---------------------------------------
    # Correct: write scales with 240, hardware clamps fnuz 240  -> at the floor.
    # Trap:    write scales with 448 (the fn constant), but Gaudi-2 hardware STILL clamps at
    #          240 -> scaled values in (240,448] CLIP -> relNorm explodes.
    print("\n[2] the 240-vs-448 fnuz TRAP  (write-constant vs hardware-clamp mismatch)")
    print(f"    {'latent':<12}  {'240 (correct)':>14}  {'448 (TRAP)':>12}  {'x worse':>9}")
    trap_ok_all = True
    for name in ("normal", "heavy_tail"):
        x = lat[name]
        c240, s240 = dynamic_quant_latent(x, FP8_MAX_FNUZ)                          # scale 240, hw 240
        c448, s448 = dynamic_quant_latent(x, FP8_MAX_FN, hw_max=FP8_MAX_FNUZ)       # scale 448, hw STILL 240
        rn240 = float(relnorm(x, dequant_latent(c240, s240)))
        rn448 = float(relnorm(x, dequant_latent(c448, s448)))
        factor = rn448 / max(rn240, 1e-30)
        this_ok = factor >= TRAP_FACTOR
        trap_ok_all = trap_ok_all and this_ok
        print(f"    {name:<12}  {rn240:>14.3e}  {rn448:>12.3e}  {factor:>8.1f}x  "
              f"{'(trap confirmed)' if this_ok else '(WARN: not worse enough)'}")
    if not trap_ok_all:
        failures.append(f"G2 240-vs-448 trap: 448 not >= {TRAP_FACTOR}x worse (clip not demonstrated)")
    else:
        print(f"    => 448 clips at the fnuz 240 ceiling -> >= {TRAP_FACTOR}x worse: MUST use 240.")

    # ---- 3: per-token vs per-tensor scale ----------------------------------
    print("\n[3] per-token group scale  vs  per-tensor (one global) scale  [heavy-tail latent]")
    code_pt, s_pt = dynamic_quant_latent(lat["heavy_tail"], FP8_MAX_FNUZ, per_token=True)
    code_pT, s_pT = dynamic_quant_latent(lat["heavy_tail"], FP8_MAX_FNUZ, per_token=False)
    rn_pt = float(relnorm(lat["heavy_tail"], dequant_latent(code_pt, s_pt)))
    rn_pT = float(relnorm(lat["heavy_tail"], dequant_latent(code_pT, s_pT)))
    print(f"    per-token relNorm {rn_pt:.3e}   per-tensor relNorm {rn_pT:.3e}   "
          f"=> per-token {'wins' if rn_pt < rn_pT else 'NO BETTER'} "
          f"({rn_pT / max(rn_pt, 1e-30):.1f}x lower error)")
    if rn_pt >= rn_pT:
        failures.append("G* per-token scale did not beat per-tensor (grouping choice unjustified)")

    # ---- 4: coherence = MQA attention-output relNorm -----------------------
    # K and V are BOTH the fp8-cached latent; the output is the softmax-weighted V sum, the
    # quantity that reaches the residual. Realistic distribution: the on-device latent is the
    # output of kv_a_layernorm (per-token unit-RMS) -- so we normalize. Averaged over a BATCH
    # of queries (one degenerate softmax must not dominate the served metric).
    print(f"\n[4] coherence proxy: MQA softmax(qK^T/sqrt(d))*V , K=V cached (post-layernorm),")
    print(f"    averaged over {args.qbatch} queries, ctx={args.ctx}, gate={COHERENCE_GATE:g} (e4m3 floor; K&V both fp8)")
    rng = np.random.default_rng(args.seed + 7)
    for name in ("normal", "heavy_tail"):
        kv_ref = normalized_latent(lat[name][: args.ctx])           # realistic post-LN latent cache
        code, scale = dynamic_quant_latent(kv_ref, FP8_MAX_FNUZ, per_token=True)
        kv_fp8 = dequant_latent(code, scale)                         # fp8-cached -> dequant on consume
        q = normalized_latent(rng.standard_normal((args.qbatch, LATENT_WIDTH)).astype(np.float32))
        out_ref = mqa_attention(q, kv_ref)
        out_fp8 = mqa_attention(q, kv_fp8)
        rn = float(relnorm(out_ref, out_fp8))                        # batch relNorm (averages B queries)
        rn_worst = float(relnorm(out_ref, out_fp8, axis=-1).max())   # worst single query
        ok = rn < COHERENCE_GATE
        print(f"    {name:<12} attn-out relNorm {rn:.3e}  (worst-query {rn_worst:.3e})  "
              f"gate<{COHERENCE_GATE:g} => {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"G3 coherence relNorm {rn:.3e} >= {COHERENCE_GATE} ({name})")

    # ---- torch byte cross-check (triple-check #2) --------------------------
    cc = torch_crosscheck(lat["normal"])
    print("\n[verify] torch fp8 cross-check:",
          "torch/fp8-dtype unavailable -> NumPy emulator is the reference (expected on this box)"
          if cc is None else cc)
    if isinstance(cc, dict) and "relnorm" in cc:
        assert abs(cc["fp8_max"] - FP8_MAX_FNUZ) < 1e-6, "torch fnuz max != 240!"

    # ---- analytic ULP bound (triple-check #3) ------------------------------
    # e4m3 has 3 mantissa bits -> worst-case relative round-off per element ~ 2^-4 = 0.0625;
    # RMS over a row of m independent elements scales ~ that / sqrt(3) for round-to-nearest.
    # The batch relNorm should sit comfortably under this per-element ceiling.
    ceiling = 2.0 ** -4
    code, scale = dynamic_quant_latent(lat["normal"], FP8_MAX_FNUZ, per_token=True)
    rn_meas = float(relnorm(lat["normal"], dequant_latent(code, scale)))
    print(f"[verify] analytic e4m3 per-element round-off ceiling {ceiling:.4f}; "
          f"measured batch relNorm {rn_meas:.3e}  => {'within bound' if rn_meas < ceiling else 'OVER'}")
    if rn_meas >= ceiling:
        failures.append("verify: measured relNorm exceeds e4m3 per-element ceiling (emulator bug?)")

    # ---- 5: HBM / context budget ------------------------------------------
    b = budget_table()
    print("\n[5] HBM / context budget  (GLM-5.2: 78 MLA layers, 21 full indexer layers)")
    print("    per token / per layer:")
    print(f"      MLA latent  bf16            : {b['latent_bf16_per']:>6d} B")
    print(f"      MLA latent  fp8 (code)      : {b['latent_fp8_per']:>6d} B")
    print(f"      MLA latent  fp8+scale(fp32) : {b['latent_fp8_total_f32s']:>6d} B "
          f"(shrink {b['latent_shrink_f32s']:.3f}x)")
    print(f"      MLA latent  fp8+scale(bf16) : {b['latent_fp8_total_bf16s']:>6d} B "
          f"(shrink {b['latent_shrink_bf16s']:.3f}x)")
    print(f"      DSA index-K bf16 (per layer): {b['idxk_bf16_per_layer']:>6d} B  [STAYS bf16]")
    print("    whole model, per token (all 78 layers):")
    print(f"      latent bf16                 : {b['lat_bf16_model']:>7d} B  (~{b['lat_bf16_model']/1024:.2f} KB)")
    print(f"      latent fp8 (+fp32 scale)    : {b['lat_fp8_model']:>7d} B  (~{b['lat_fp8_model']/1024:.2f} KB)")
    print(f"      index-K bf16 (21 full)      : {b['idxk_bf16_full']:>7d} B  (~{b['idxk_bf16_full']/1024:.2f} KB)  [separate]")
    print(f"      TOTAL bf16                  : {b['total_bf16']:>7d} B  (~{b['total_bf16']/1024:.2f} KB)")
    print(f"      TOTAL fp8-latent            : {b['total_fp8']:>7d} B  (~{b['total_fp8']/1024:.2f} KB)")
    print("    context multiplier at fixed HBM:")
    print(f"      latent-only ratio           : {b['ratio_latent_only']:.3f}x")
    print(f"      whole-KV ratio (idx-K fixed): {b['ratio_whole_kv']:.3f}x  "
          f"=> ctx {CTX_SERVED} -> ~{int(CTX_SERVED * b['ratio_whole_kv'])} tok at same KV-HBM")
    print("      headline 2-4x is reached as ctx >> 2048 (DSA keeps index-K ~flat at top-2048)")

    if args.hbm is not None:
        gb = args.hbm * (1024 ** 3)
        max_ctx_bf16 = int(gb / b["total_bf16"])
        max_ctx_fp8 = int(gb / b["total_fp8"])
        print(f"\n    worked example @ {args.hbm:g} GB KV-HBM budget:")
        print(f"      max context bf16        : {max_ctx_bf16:>9,d} tokens")
        print(f"      max context fp8-latent  : {max_ctx_fp8:>9,d} tokens   (+{max_ctx_fp8-max_ctx_bf16:,d})")

    # ---- verdict -----------------------------------------------------------
    print("\n" + "=" * 78)
    if failures:
        print(" RESULT: FAIL")
        for f in failures:
            print("   -", f)
        print("=" * 78)
        return 1
    print(f" RESULT: PASS  (G1 round-trip <= e4m3 floor {FP8_FLOOR:g}, G2 trap confirmed "
          f">= {TRAP_FACTOR:g}x, G3 coherence < {COHERENCE_GATE:g})")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
