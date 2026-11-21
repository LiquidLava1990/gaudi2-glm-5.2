# GLM-5.2 — tray-readiness runbook

**Goal:** GLM-5.2 built + quantized (int4 experts + fp8 non-expert Linears + fp8 native MTP head),
every optimization (DSA IndexShare, fused int4 MoE kernel, native MTP) adapted to work post-quant,
timings traced — all the **fabric-independent software done + validated**, so it serves at full speed
the moment the new tray (clean fabric) lands. Started 2026-06-16.

## The precision scheme (user directive)
| tier | format | how |
|---|---|---|
| routed experts | **int4** (AutoRound `auto_round:auto_gptq`) | only thing that fits (~348G; fp8 experts = 725G > HBM) |
| non-expert big Linears (MLA proj, shared expert, dense MLP 0–2) | **fp8** per-tensor e4m3 | saves ~28G + native Gaudi-2 fp8 MME (faster than bf16/int8) |
| native MTP head (layer 78) | **fp8** per-tensor e4m3 | accept-preserving (5.1 oracle 73.3%==73.3%); deeper draft than 5.1 |
| DSA indexer, router gate, norms, embed/lm_head | **bf16/fp16** | tiny + precision-sensitive (zai's own FP8 keeps these out) |

Everything **pre-quantized on disk** — no numeric conversion at load (the "too slow" int4→fp8-at-load
path is NOT used). Mixed-load dispatch is PROVEN (GLM-5.1 fp8 MTP graft, ITER-4 live).

## Artifacts (all written + card-free validated)
```
glm52/quant/quantize_glm52_int4.py        stage ① int4 experts        (--dry-run PASS: only experts int4)
glm52/quant/quantize_glm52_fp8_other.py   stage ② fp8 non-expert      (--plan PASS, --validate PASS 2.6e-2)
glm52/quant/quantize_glm52_mtp_head.py    fp8 native MTP head (L78)    (--plan locked; populates when L78 lands)
glm52/build_glm52.sh                       gated build (waits download -> 3 stages -> self-check)  [RUNNING detached]
hpu-moe-ext/hpu_moe_ext/glm52_fp8_other_graft.py   whole-model fp8 load dispatch  (--selftest PASS 8/7)
hpu-moe-ext/hpu_moe_ext/mtp_fp8_graft.py           MTP head graft (REUSED unchanged from 5.1)
hpu-dsa-ext/hpu_dsa_ext/glm_moe_dsa_wire.py        DSA IndexShare cadence  (17/17 wire tests; == real config)
hpu-dsa-ext/hpu_dsa_ext/hpu_indexer_op_forward.py  IndexShare runtime wire (_indexshare_skip_topk)
models/glm52-mtp-fp8.env                   serve env (int4 + fp8-other + fp8-MTP + DSA IndexShare)
glm52/bench/glm52_indexshare_check.py      IndexShare fired-count gate  (--selftest PASS: 21=PASS, 75=FAIL)
glm52/bench/trace_glm52.sh                  one-command timing/correctness trace
```

## What runs WITHOUT the tray (already happening / done)
- **Build** (`build_glm52.sh`, detached): auto-runs the int4 + fp8 + MTP quant in the m3calib CPU venv
  the moment the BF16 download to `/mnt/data1/GLM-5.2` completes. Card-free. Logs -> `glm52/build.log`.
  Post-quant LOUD self-check enforces the 3-tier contract.
- **All correctness** is validated card-free (see "card-free gates" below). The DSA IndexShare cadence
  was checked against GLM-5.2's **real shipped `indexer_types`** (21 full / 57 shared, exact match).

## On-card bring-up sequence (when the tray lands)
Serve env: `models/glm52-mtp-fp8.env` (starts EAGER for correctness; LAZY delta documented in-file for speed).
Bring up ONE variable at a time (the proven discipline), confirming each gate:
1. **int4 only + coherence** → "Paris". (Suspects if scrambled: HPU_GLM_ROPE_NEOX / NORM_OFFSET — but 5.2
   is rope_interleave=true + norms-bf16, so these stay OFF unlike 5.1. Verify here.)
2. **+ `HPU_FP8_OTHER_GRAFT`** → still coherent (fp8 non-expert Linears load).
3. **+ `HPU_MTP_FP8_GRAFT` + `--speculative-config deepseek_mtp`** → accept fires (~72%).
4. **+ `HPU_DSA_SPARSE=1`** → `trace_glm52.sh` IndexShare check shows **~21 fires/forward** (NOT ~75) on a
   >2048-tok prompt; generations stay coherent.
5. **flip LAZY + speed knobs** (`PT_HPU_LAZY_MODE=1`, `PT_HPU_ENABLE_LAZY_COLLECTIVES=true`,
   `HPU_MOE_FUSED_OP=1`) → re-validate coherence/fired; measure tok/s (`trace_glm52.sh`).

## Expected-perfect signals
| signal | expected | fabric? |
|---|---|---|
| coherence | "Paris" | independent |
| IndexShare fired/forward | ~21 (not 75) | independent |
| MTP accept | ~72%, accept-len ~1.6 (depth-1); sweep n_spec 1/3/5 | independent |
| per-step budget | dequant ~0 ms (fused int4 K-kernel), collective small | needs clean window |
| tok/s | structural peak × ~1.6 (MTP); **FABRIC is the ceiling** (new tray = the lever) | hardware |

## Speed model (ADJUSTED) — the V1-engine round-trip is the wall, not dtype
Single-stream is gated by vLLM's **V1 per-token round-trip** (multiproc IPC EngineCore↔Worker +
autoregression: token N+1 input = token N output → no pipelining; device ~19% busy, ~81% idle in the
round-trip — py-spy proven). It is NOT the quant: **dequant ≈ 0 ms/step** (fused int4 K-kernel). Levers, ranked:
1. **MTP depth** (primary, fabric-independent) — one speculative forward → K tokens per round-trip. 5.1
   capped at depth-1 (accept fell off a1 61%→a2 32%); **5.2's deeper head may net depth>1** — sweep
   `num_speculative_tokens` 1/3/5 via `trace_glm52.sh`. The one NEW speed lever 5.2 unlocks.
2. **Round-trip reduction** — `HPU_AR_NO_MARKSTEP=1` (lazy), `async-scheduling` (on); runner work:
   fuse the 156 all_reduces/token + remove the sampler host-sync.
3. **Fabric** (the new tray) — the dominant ceiling (the 8-way all-reduce latency lives here).
NOT a lever: fp8/hybrid experts — the dequant tax that motivated it is gone; experts are int4 for FIT
(374 GB vs 725 GB fp8 — fp8 experts don't clear 768 GB with KV room).

## Open / verify-on-card (flagged, not assumed)
- **rope/norm fixes differ from 5.1** — 5.2 is interleaved-rope + bf16-norms, so `HPU_GLM_ROPE_NEOX`
  and `HPU_GLM_NORM_OFFSET` are OFF in the env. Confirm coherence; toggle if scrambled.
- **`num_speculative_tokens`** — 5.1 found depth-2 net-flat; 5.2's head is built for deeper drafting.
  Start 1, sweep 1/3/5 via the trace.
- **lazy + DSA** — DSA-sparse is eager-proven; lazy+DSA is the documented remaining piece (step 5).
- **mixed int4+fp8 load** — the shape is proven (5.1 ITER-4); first 5.2 serve confirms it end-to-end.

## Card-free gates (all GREEN as of 2026-06-16)
`int4 --dry-run` (experts-only, 3 asserts) · `fp8-other --plan` + `--validate` (2.6e-2) ·
`mtp-head --plan` (locked) · `fp8-other graft --selftest` (8 fp8 / 7 passthrough) ·
`glm_moe_dsa_wire` 17/17 (cadence == real `indexer_types`) · `indexshare_check --selftest` ·
`build_glm52.sh` + `trace_glm52.sh` syntax. Re-run them all with `glm52/validate_all.sh`.
