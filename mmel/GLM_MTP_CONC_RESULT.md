# GLM-5.2 native MTP AT CONCURRENCY — measurement (2026-06-26)

**The experiment (user ask: "glm also needs mtp head on during concurrency"):** does GLM-5.2's
native depth-3 MTP head net a throughput WIN at concurrency vs the no-MTP int4 baseline?

**Config:** `models/glm52-mtp-conc.env` — derived from the proven `glm52-mtp-bsgt1` (depth-3
deepseek_mtp, routed-BSGT1 int4-verify) with ONLY the concurrency widenings: max-num-seqs 32,
ctx 2048, `HPU_MOE_FUSED_X_BUF_T=128` (covers verify T=bs*4=128), KBUCKET to the verify-T grid,
SKIP_WARMUP + util 0.82, `HPU_ASYNC_SPEC` unset (the conc-MTP safe path).

**Driver:** `mmel/conc_mtp_driver.py` (sustains exactly C concurrent streams, client-side agg
tok/s over a steady window) + `conc_engine_metrics.sh` (engine's own gen-throughput + accept-len).

**Honest prior expectation (from the routed-BSGT1 ledger):** the routed-gather win is largest at
low T and the MTP-verify batch (bs*4) saturates the distinct-expert union to all-32-local by
c≈16 → win expected LARGEST at c≤8, tapering toward the no-MTP baseline as c→32.

## Engagement / correctness gate — ALL PASS (2026-06-26, clean cache)
- [x] MTP accept-len **2.04–2.57** > 1.0 (head accepting; per-position 0.75/0.22/0.12 depth-3)
- [x] routed-engaged banner at T>1: `fused_moe SEQUENTIAL op engaged ... (K=32, T=128)` on all 8 ranks
- [x] c1 greedy coherent + matches baseline: " Paris. Distance from Paris to Lyon is 391 km" + 17×23=391

## Measurement method (the trustworthy metric)
- **ENGINE steady-median agg tok/s** = vLLM's own `Avg generation throughput` at `Running=C` (server-side
  accepted-token count, same source as the M3 conc-MTP result). This is the headline.
- The client driver (`conc_mtp_driver.py`) under-counts at high C (32 Python threads → GIL-bound on SSE
  drain), so its agg is a LOWER BOUND, not the headline. Reported for cross-check only.
- Thorough per-bucket warmup (70s) kills the SKIP_WARMUP mid-stream-compile contamination of the 1st pass.

## Results — MTP-ON (engine steady-median, clean cache `mtp_conc_sweep2.out`)

| C | MTP-on agg tok/s (median / max) | accept-len | client-agg (GIL-bound LB) |
|---|---|---|---|
| 1  | 9.6 / **14.5** (median deflated by accept-swing; SS rate ≈14.5) | 2.04 | 4.9 |
| 8  | **33.2** / 45.3 | 1.64 | 19.6 |
| 16 | **69.2** / 100.7 | 1.51 | 41.4 |
| 32 | **127.2** / 173.6 | 1.71 | 68.3 |

Throughput scales strongly with concurrency. **no-MTP control on the SAME driver is running now** —
the ledger's old int4 curve (c16=23.9) is a DIFFERENT regime (accept 1.51× can't explain a 2.9× ratio),
so only the same-driver A/B below is trustworthy.

## Results — NO-MTP control (same driver/env, MTP off; `nomtp_conc_sweep2.out`; ZERO accept lines = clean isolation)

| C | MTP-on (median) | no-MTP (median) | MTP/no-MTP | accept | note |
|---|---|---|---|---|---|
| 1  | 9.6 (max 14.5) | 7.4 (max 14.6) | ~1.0 at SS (maxes equal) | 2.04 | MTP ~flat at SS (verify cost ≈ accept gain; matches banked 15.3 vs 14.5) |
| 8  | 33.2 | 29.6 | **1.12×** | 1.64 | weak/noisy (n_steady 7–8) |
| 16 | 69.2 | 47.2 | **1.47×** | 1.51 | robust (median+max agree) |
| 32 | 127.2 | 89.6 | **1.42×** | 1.71 | robust (median+max agree) |

Cross-check: the no-MTP curve (c1=7.4, c16=47.2, c32=89.6) tracks the known int4 ramp (c64≈123, c128≈247),
validating the driver+method. The ledger's old "c16=23.9" was a DIFFERENT regime (do not compare to it).

## Verdict + TRUST — **SOLID** (engagement-proven, clean-cache, same-driver A/B)
**GLM-5.2 native MTP-at-concurrency is a REAL, MODEST WIN: ~1.4× at c16–c32** (driven by accept 1.5–1.7),
~flat at single-stream (verify cost cancels accept gain at bs=1). NOT the 2–3× the rough pass teased.
- **Shippable** for the c8–c32 regime (stack on routed-BSGT1). UNTESTED at c64–c128 — the MTP verify
  batch = c×4 grows expensive there, so the win likely TAPERS; the no-MTP routed-BSGT1 (264@c128) is
  probably still best at high c. Measure c64/c128 before claiming MTP there.
- The conc-MTP fix that made this work at batch: `HPU_ASYNC_SPEC` unset (platform auto-downgrades async
  under spec; forcing =1 GC-crashes the on-device async-spec prepare at batch) — same fix as M3 eagle3.
