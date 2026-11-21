#!/usr/bin/env python3
# ==================================================================================================
# concurrency_ceiling_model.py — CARD-FREE answer to "why can't we just run c50 and max the box to
# 95%?" for GLM-5.2 (int4 experts) on 8x Gaudi-2. Computes the TWO real ceilings from RAW config +
# the MEASURED champion sweep, and shows which one binds at c50.
#
#   (A) KV-CAPACITY ceiling  — from config.json MLA latent (kv_lora_rank=512 + qk_rope=64 = 576/
#       tok/layer x 78 layers = 89,856 B/tok bf16, REPLICATED per-card under TP=8). Anchored to the
#       serve-doc arithmetic: 256 seqs x 2048 ctx = 43.9 GiB (glm52-fp8kv.env) vs ~25 GiB pool.
#   (B) COMPUTE / OP ceiling — from the measured glm52-triple-c128 per-user decode rate: step is FLAT
#       ~175 ms across c5..c32 (all-expert int4 dequant READ + host-orchestration floor, batch-
#       independent), CROSSES OVER at b*~34 (MME compute overtakes the read floor), grows to 308 ms
#       at c128, then the W4A8 monolithic op COLLAPSES at c256 (425->197 decode tok/s, per-user 0.35,
#       wall 800 s) — an op/recipe cliff, NOT KV (c256@ctx1024 fp8-KV = ~11 GiB << pool).
#
# VERDICT the model proves: at c50 NEITHER KV (8.6/25 GiB) NOR admission (max-num-seqs 128) binds.
# c50 sits just past the compute crossover; the step is ~64% fixed orchestration+read that does NOT
# overlap the MME, so MME util is only ~36% (= the owner's "~37% AIP / idle MME"). You raise both
# throughput AND util by ADDING concurrency to c128 (decode 253->416, util 36%->59%), NOT by sitting
# at c50. "95% MME util" is unreachable at ANY batch: the job is HBM-bandwidth + host-orchestration
# bound, not FLOP-bound, and the op caps at c128. The box "max" is c128 aggregate, ~70% above c50.
#
# RUN:  python3 concurrency_ceiling_model.py --validate        (pure python, no numpy/torch)
# ==================================================================================================
from __future__ import annotations

from dataclasses import dataclass, replace

GIB = 1024 ** 3

# ============================ RAW CONFIG (GLM-5.2-int4-experts-AutoRound/config.json) ==============
KV_LORA_RANK = 512          # config.json:108
QK_ROPE_HEAD_DIM = 64       # config.json:207
LATENT_WIDTH = KV_LORA_RANK + QK_ROPE_HEAD_DIM           # 576  — MLA cache slot / tok / layer
NUM_HIDDEN_LAYERS = 78      # config.json:199  (ALL are MLA attention; first_k_dense_replace=3 is MLP-only)
INDEX_HEAD_DIM = 128        # config.json:18   (DSA indexer key dim, MQA 1 head)
N_FULL_INDEXER_LAYERS = 21  # indexer_types: "full" count (rest "shared" reuse it)
BYTES = {"bf16": 2, "fp8": 1, "fp32": 4}

# Per-token KV footprint (PER CARD — MLA latent is REPLICATED across TP=8, NOT sharded;
# proven by serve-doc: 256 x 2048 x 89,856 = 43.9 GiB == the per-card OOM point in glm52-fp8kv.env).
LAT_BF16 = LATENT_WIDTH * BYTES["bf16"] * NUM_HIDDEN_LAYERS          # 89,856 B/tok
LAT_FP8 = (LATENT_WIDTH * BYTES["fp8"] + BYTES["fp32"]) * NUM_HIDDEN_LAYERS  # 45,240 B/tok (+fp32 row scale)
IDXK_BF16 = INDEX_HEAD_DIM * BYTES["bf16"] * N_FULL_INDEXER_LAYERS   # 5,376 B/tok (stays bf16 even w/ fp8-KV)

# The vLLM KV pool the serve docs measure (~25 GiB/card @ util 0.9) accounts the LATENT only; the
# indexer K-cache is a separate hpu-dsa-ext allocation. So max-concurrency vs the pool uses latent.
POOL_GIB_DEFAULT = 25.0     # glm52-fp8kv.env "KV pool ~25 GiB/card" @ gpu-mem-util 0.9
WEIGHTS_GIB_PER_CARD = 52.5 # glm52-w4a8-c64-fit.env "weights ~52.5 GiB" (int4 experts + fp8-other graft)
HBM_GIB_PER_CARD = 96.0     # Gaudi-2


# ==================================================================================================
#  (A) KV-CAPACITY CEILING
# ==================================================================================================
def kv_bytes_per_tok(dtype: str = "bf16", include_indexer: bool = False) -> int:
    lat = LAT_BF16 if dtype == "bf16" else LAT_FP8
    return lat + (IDXK_BF16 if include_indexer else 0)


def kv_demand_gib(concurrency: int, ctx: int, dtype: str = "bf16", include_indexer: bool = False) -> float:
    return concurrency * ctx * kv_bytes_per_tok(dtype, include_indexer) / GIB


def kv_max_concurrency(ctx: int, pool_gib: float = POOL_GIB_DEFAULT, dtype: str = "bf16") -> float:
    return pool_gib * GIB / (ctx * kv_bytes_per_tok(dtype, include_indexer=False))


def kv_max_ctx_for_concurrency(concurrency: int, pool_gib: float = POOL_GIB_DEFAULT, dtype: str = "bf16") -> float:
    return pool_gib * GIB / (concurrency * kv_bytes_per_tok(dtype, include_indexer=False))


# ==================================================================================================
#  (B) COMPUTE / OP CEILING  — fit to the MEASURED glm52-triple-c128 per-user decode step
#     step_ms(b) = max(read_floor_ms, mme_per_tok_ms * b) + fixed_ms       (for decode batch b >= 2)
#  Calibration (bench/ar_out/glm52-triple-c128_c*.json, per_user_decode_tok_s median -> step):
#     c5 172.4 | c10 174.2 | c20 177.3 | c32 179.5 | c64 216.9 | c128 307.7  (ms)   FLAT then GROW.
#  -> read_floor 49 (max-arm, batch-scaled MME-fill) , mme 1.42 ms/tok , fixed 126 (all-expert int4
#     dequant READ + ~1000 host syncs/launches, batch-INDEPENDENT, does NOT overlap the MME).
#  CROSSOVER b* = read_floor/mme ~= 34.5 : below it the step is read/host-floored (adding streams ~
#     FREE); above it the MME compute binds and the step grows ~linearly. SS (b=1) is a DIFFERENT
#     path (routed: only 8 experts) -> 63 ms / 15.8 tok/s, modeled separately.
# ==================================================================================================
@dataclass(frozen=True)
class ConcModel:
    read_floor_ms: float = 49.0     # batch-scaled arm (MME / attention fill) — the part that GROWS
    mme_per_tok_ms: float = 1.42    # MME GEMM growth per batched decode token (W4A8 int4->fp8 path)
    fixed_ms: float = 126.0         # all-expert int4 dequant READ + host orchestration — FIXED vs batch
    ss_step_ms: float = 63.3        # b=1 routed single-stream (8 experts) — measured 15.8 tok/s
    op_ceiling_batch: int = 128     # the W4A8 monolithic op COLLAPSES past this (measured c256 cliff)

    def step_ms(self, b: int) -> float:
        if b <= 1:
            return self.ss_step_ms
        return max(self.read_floor_ms, self.mme_per_tok_ms * b) + self.fixed_ms

    def agg_decode_tok_s(self, b: int) -> float:
        return b / self.step_ms(b) * 1000.0

    def crossover_batch(self) -> float:
        """b* where MME compute overtakes the fixed read/host floor — the device-saturation knee."""
        return self.read_floor_ms / self.mme_per_tok_ms

    def mme_util_frac(self, b: int) -> float:
        """Fraction of the decode step the MME is actually filled (= the 'AIP/util' the owner watches).
        The complement is the fixed all-expert read + host orchestration that the MME can't fill."""
        if b <= 1:
            return 0.10
        return min(self.read_floor_ms, self.mme_per_tok_ms * b) / self.step_ms(b) \
            if self.mme_per_tok_ms * b < self.read_floor_ms \
            else (self.mme_per_tok_ms * b) / self.step_ms(b)


def conc_fp8kv_envelope(c: ConcModel) -> ConcModel:
    """fp8-KV does NOT change the step (compute path identical); it 2x's the KV pool -> lets the SAME
    c1..128 curve run at 2x context or admits streams ONLY if the op could go past op_ceiling. It can't
    (op caps c128), so fp8-KV's real value is long-context, not more short-ctx streams. Modeled as
    raising op_ceiling is WRONG -> we deliberately do NOT raise it; envelope is a KV-side lever."""
    return c  # identity on the compute curve — the win is in kv_* (pool x2), proven in the validators


# ==================================================================================================
#  VALIDATORS (LOUD _pass gates; anchored to RAW config + MEASURED serve numbers)
# ==================================================================================================
def v1_kv_latent_math_matches_servedoc() -> dict:
    """RAW MLA math reproduces the serve-doc per-card OOM anchor: 256 seqs x 2048 ctx -> 43.9 GiB."""
    demand = kv_demand_gib(256, 2048, "bf16")
    out = {"lat_bf16_B_per_tok": LAT_BF16, "lat_fp8_B_per_tok": LAT_FP8,
           "demand_256x2048_GiB": demand, "servedoc_GiB": 43.9}
    out["_pass"] = (LAT_BF16 == 89856 and abs(demand - 43.9) < 0.2)
    return out


def v2_c50_is_NOT_kv_bound_short_ctx() -> dict:
    """At c50 / ctx<=2048 the KV demand is a small fraction of the ~25 GiB pool -> KV is NOT the cap.
    KV only binds c50 above ~6K (bf16) / ~12K (fp8) context."""
    d2048 = kv_demand_gib(50, 2048, "bf16")
    maxctx_bf16 = kv_max_ctx_for_concurrency(50, POOL_GIB_DEFAULT, "bf16")
    maxctx_fp8 = kv_max_ctx_for_concurrency(50, POOL_GIB_DEFAULT, "fp8")
    out = {"c50_ctx2048_demand_GiB": d2048, "pool_GiB": POOL_GIB_DEFAULT,
           "frac_of_pool": d2048 / POOL_GIB_DEFAULT,
           "c50_kv_bound_above_ctx_bf16": maxctx_bf16, "c50_kv_bound_above_ctx_fp8": maxctx_fp8}
    out["_pass"] = (d2048 < 9.0 and out["frac_of_pool"] < 0.40
                    and maxctx_bf16 > 5500 and maxctx_fp8 > 11000)
    return out


def v3_kv_ceiling_exceeds_op_ceiling_short_ctx() -> dict:
    """At the served ctx (1024-2048) the KV ceiling (146-292 streams) is FAR above the op ceiling
    (128) -> the OP, not KV, is what caps concurrency at short context. fp8-KV ~doubles the KV
    ceiling (envelope) but cannot lift the op cap."""
    kv2048_bf16 = kv_max_concurrency(2048, POOL_GIB_DEFAULT, "bf16")
    kv1024_bf16 = kv_max_concurrency(1024, POOL_GIB_DEFAULT, "bf16")
    kv2048_fp8 = kv_max_concurrency(2048, POOL_GIB_DEFAULT, "fp8")
    out = {"kv_max_c_ctx2048_bf16": kv2048_bf16, "kv_max_c_ctx1024_bf16": kv1024_bf16,
           "kv_max_c_ctx2048_fp8": kv2048_fp8, "op_ceiling": ConcModel().op_ceiling_batch,
           "fp8_envelope_x": kv2048_fp8 / kv2048_bf16}
    out["_pass"] = (kv2048_bf16 > 128 and kv1024_bf16 > 256
                    and 1.8 < out["fp8_envelope_x"] < 2.05)
    return out


def v4_step_flat_then_crossover_matches_measured() -> dict:
    """The measured champion step is FLAT ~175 ms c5..c32 then GROWS — proving a batch-INDEPENDENT
    fixed read/host floor + a compute crossover at b*~34 (NOT pure host-orchestration, which would
    stay flat at all b; NOT pure compute, which would grow from b=2)."""
    c = ConcModel()
    pred = {b: c.step_ms(b) for b in (5, 32, 64, 128)}
    meas = {5: 172.4, 32: 179.5, 64: 216.9, 128: 307.7}
    err = {b: abs(pred[b] - meas[b]) for b in meas}
    out = {"crossover_b": c.crossover_batch(), "pred_step_ms": pred, "meas_step_ms": meas,
           "max_err_ms": max(err.values())}
    out["_pass"] = (30 <= c.crossover_batch() <= 40 and max(err.values()) < 22.0
                    and abs(pred[5] - pred[32]) < 12)  # flat region: c5~c32
    return out


def v5_agg_decode_curve_matches_measured() -> dict:
    """agg_decode(b) reproduces the measured champion sweep within ~10%, and shows aggregate KEEPS
    RISING c50->c128 (the box 'max' is c128, ~70% above c50) — so c50 is NOT the maxed operating point."""
    c = ConcModel()
    meas = {32: 176.3, 64: 277.7, 128: 425.5}     # glm52-triple-c128_c*.json aggregate_decode_tok_s
    pred = {b: c.agg_decode_tok_s(b) for b in meas}
    err = {b: abs(pred[b] - meas[b]) / meas[b] for b in meas}
    c50, c128 = c.agg_decode_tok_s(50), c.agg_decode_tok_s(128)
    out = {"pred_decode": pred, "meas_decode": meas, "max_rel_err": max(err.values()),
           "agg_c50": c50, "agg_c128": c128, "c128_over_c50_pct": (c128 / c50 - 1) * 100}
    out["_pass"] = (max(err.values()) < 0.10 and (c128 / c50 - 1) > 0.5)  # c128 >50% above c50
    return out


def v6_util_caps_well_below_95() -> dict:
    """MME util = compute fraction of the step. At c50 ~36% (= owner's '~37% AIP'); rises to ~59% at
    c128 but CANNOT reach 95% — the fixed all-expert read + host orchestration (126 ms) never overlaps
    the MME. 95% FLOP-util is intrinsically unreachable: the job is HBM-bandwidth/host bound."""
    c = ConcModel()
    u = {b: c.mme_util_frac(b) for b in (40, 50, 128)}
    out = {"mme_util_c40": u[40], "mme_util_c50": u[50], "mme_util_c128": u[128]}
    out["_pass"] = (0.28 < u[40] < 0.42 and u[128] < 0.70 and u[50] > u[40])
    return out


def v7_c256_collapse_is_op_not_kv_or_compute() -> dict:
    """The smooth compute model would predict c256 decode ~ b/step ~ 500+ tok/s; the MEASURED c256 is
    197 (collapse). And c256@ctx1024 fp8-KV demand ~11 GiB << 25 pool -> NOT KV. => the cap past c128
    is the W4A8 monolithic OP (decode-T recipe/HBM cliff), a tunable op limit, not a capacity wall."""
    c = ConcModel()
    smooth_c256 = c.agg_decode_tok_s(256)            # if the op held
    meas_c256 = 196.7                                # glm52-triple-c256_c256.json
    kv_c256 = kv_demand_gib(256, 1024, "fp8")        # the champion runs ctx1024 + fp8-KV
    out = {"smooth_model_c256_decode": smooth_c256, "measured_c256_decode": meas_c256,
           "c256_ctx1024_fp8_KV_GiB": kv_c256, "pool_GiB": POOL_GIB_DEFAULT}
    out["_pass"] = (smooth_c256 > 450 and meas_c256 < 250 and kv_c256 < POOL_GIB_DEFAULT)
    return out


def validate(verbose: bool = True) -> dict:
    results = {
        "v1_kv_latent_math_matches_servedoc": v1_kv_latent_math_matches_servedoc(),
        "v2_c50_is_NOT_kv_bound_short_ctx": v2_c50_is_NOT_kv_bound_short_ctx(),
        "v3_kv_ceiling_exceeds_op_ceiling_short_ctx": v3_kv_ceiling_exceeds_op_ceiling_short_ctx(),
        "v4_step_flat_then_crossover_matches_measured": v4_step_flat_then_crossover_matches_measured(),
        "v5_agg_decode_curve_matches_measured": v5_agg_decode_curve_matches_measured(),
        "v6_util_caps_well_below_95": v6_util_caps_well_below_95(),
        "v7_c256_collapse_is_op_not_kv_or_compute": v7_c256_collapse_is_op_not_kv_or_compute(),
    }
    all_pass = all(r.get("_pass", False) for r in results.values())
    results["_summary"] = {"verdict": "PASS" if all_pass else "FAIL"}
    if verbose:
        c = ConcModel()
        P = print
        P("=" * 100)
        P("concurrency_ceiling_model — why c50 isn't 'the box maxed to 95%' (GLM-5.2 / 8x Gaudi-2)")
        P("=" * 100)
        P(f"RAW KV: MLA latent {LATENT_WIDTH} x {NUM_HIDDEN_LAYERS} layers = {LAT_BF16:,} B/tok bf16 "
          f"({LAT_FP8:,} fp8) PER CARD (TP-replicated) ; +indexer {IDXK_BF16:,} B/tok (bf16)")
        v1 = results["v1_kv_latent_math_matches_servedoc"]
        P(f"[V1] KV math: 256x2048 = {v1['demand_256x2048_GiB']:.1f} GiB == serve-doc 43.9 -> "
          f"{'PASS' if v1['_pass'] else 'FAIL'}")
        v2 = results["v2_c50_is_NOT_kv_bound_short_ctx"]
        P(f"[V2] c50@ctx2048 KV = {v2['c50_ctx2048_demand_GiB']:.1f} GiB = {v2['frac_of_pool']*100:.0f}% "
          f"of {v2['pool_GiB']:.0f} GiB pool (KV-binds only >ctx {v2['c50_kv_bound_above_ctx_bf16']:.0f} "
          f"bf16 / {v2['c50_kv_bound_above_ctx_fp8']:.0f} fp8) -> NOT KV-bound -> "
          f"{'PASS' if v2['_pass'] else 'FAIL'}")
        v3 = results["v3_kv_ceiling_exceeds_op_ceiling_short_ctx"]
        P(f"[V3] KV ceiling ctx2048={v3['kv_max_c_ctx2048_bf16']:.0f} ctx1024={v3['kv_max_c_ctx1024_bf16']:.0f} "
          f"streams >> op ceiling {v3['op_ceiling']} ; fp8-KV envelope x{v3['fp8_envelope_x']:.2f} -> "
          f"{'PASS' if v3['_pass'] else 'FAIL'}")
        v4 = results["v4_step_flat_then_crossover_matches_measured"]
        P(f"[V4] step FLAT ~175ms c5..c32 then crossover b*={v4['crossover_b']:.0f}, grows to 308ms@c128 "
          f"(max err {v4['max_err_ms']:.0f}ms) -> {'PASS' if v4['_pass'] else 'FAIL'}")
        v5 = results["v5_agg_decode_curve_matches_measured"]
        P(f"[V5] agg-decode fit <{v5['max_rel_err']*100:.0f}%: c50={v5['agg_c50']:.0f} -> c128="
          f"{v5['agg_c128']:.0f} (+{v5['c128_over_c50_pct']:.0f}%) = box max is c128 NOT c50 -> "
          f"{'PASS' if v5['_pass'] else 'FAIL'}")
        v6 = results["v6_util_caps_well_below_95"]
        P(f"[V6] MME util: c40={v6['mme_util_c40']*100:.0f}% (=owner's ~37% AIP) c50={v6['mme_util_c50']*100:.0f}% "
          f"c128={v6['mme_util_c128']*100:.0f}% -> 95% UNREACHABLE (HBM/host-bound) -> "
          f"{'PASS' if v6['_pass'] else 'FAIL'}")
        v7 = results["v7_c256_collapse_is_op_not_kv_or_compute"]
        P(f"[V7] c256: smooth-model {v7['smooth_model_c256_decode']:.0f} vs MEASURED "
          f"{v7['measured_c256_decode']:.0f} (KV only {v7['c256_ctx1024_fp8_KV_GiB']:.0f} GiB) -> "
          f"collapse is the OP, tunable -> {'PASS' if v7['_pass'] else 'FAIL'}")
        P("-" * 100)
        P("BINDING CONSTRAINT AT c50 : NOT KV (8.6/25 GiB), NOT admission (max-num-seqs 128). c50 sits")
        P("  just past the compute crossover (b*~34); step ~64% FIXED all-expert-read+host-orchestration")
        P("  that the MME can't fill -> ~36% util. Fill it by ADDING concurrency to c128 (the op ceiling):")
        P("  decode 253->416 tok/s, util 36%->59%. 95% FLOP-util is intrinsic-unreachable (bandwidth-bound).")
        P("LEVERS: (1) run c128 not c50 (+70% agg, the actual 'max'); (2) fp8-KV = 2x KV envelope for")
        P("  LONG context (not more short-ctx streams - op caps c128); (3) ctx-for-batch trade (ctx1024");
        P("  already 2x's KV headroom); (4) raise the op ceiling past c128 (chunk decode-T / per-bs auto-")
        P("  switch routed<=64 vs monolithic) to fix the c256 collapse - the only true 'more streams' path.")
        P(f"VERDICT : {results['_summary']['verdict']}")
        P("=" * 100)
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="card-free KV-capacity + compute-crossover ceiling model")
    ap.add_argument("--validate", action="store_true", default=True)
    ap.add_argument("--ctx", type=int, default=None, help="report KV max-concurrency at this context")
    ap.add_argument("--pool-gib", type=float, default=POOL_GIB_DEFAULT)
    ap.add_argument("--dtype", choices=["bf16", "fp8"], default="bf16")
    args = ap.parse_args()
    if args.ctx:
        mc = kv_max_concurrency(args.ctx, args.pool_gib, args.dtype)
        print(f"KV max-concurrency @ ctx={args.ctx} pool={args.pool_gib}GiB dtype={args.dtype}: "
              f"{mc:.1f} streams  ({kv_bytes_per_tok(args.dtype):,} B/tok)")
    res = validate()
    raise SystemExit(0 if res["_summary"]["verdict"] == "PASS" else 1)
