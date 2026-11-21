# Megakernel-consolidation / "the graph for SS+concurrency" — SETTLED VERDICT + landed CPU gates

**Date:** 2026-06-28. Card-free (build+test on CPU; cards later). 14-agent investigation + direct
read of the contradicting on-card profiles. This supersedes the C40 profile's "full-forward graph
capture = the fix" recommendation and corrects the roadmap's blanket "consolidation = STOP".

## The verdict (why the literal "graph" is dead, and what the real levers are)

The decode device is **~83% BUSY**, not idle — proven on the **device clock**, not AIP:
- `DEVICE_WALL_DIG.md`: the profiler window holds 19 layers at 907µs/layer, device 84% busy, max
  inter-kernel gap 32µs; **907µs × 75 layers = 68.0ms = the measured 68.8ms step** (self-validating).
- `SINGLE_STREAM_IDLE_ANALYSIS.md` (the "21% busy → host-fence wall" doc) carries its **own on-card
  RETRACTION banner** — it was wrong.
- AIP reads 17% because it tracks the MME (an idle 1-row GEMM at bs=1); the binding engine is the
  **TPC all-expert int4→bf16 dequant (35.6ms/step long pole)**.
- On-card **FED chain** (host fences → 1, byte-exact) = **61.5ms**, recovering ~0 vs 68.8 — direct
  proof that capture / fence-collapse / owned-forward / megakernel **consolidation are ~FLAT**.

So: **whole-step graph capture, the eager owned-forward, the N≥60 mega-recipe, and collective-overlap
are all dead** (they attack idle that isn't there). External confirmation: NVIDIA's own docs — CUDA
graphs only help CPU-bound workloads; this stack is host-idle + collectives already in-graph.

### The REAL levers (device-compute, validated in `device_compute_lever_model.py`)
- **SS (single-stream):** dequant levers are **mostly tapped** (shipped routed-SS = 15.8, not the
  ~30 projected — the gather + 78-layer serial-dep floor dominates). The ONLY real SS lever is the
  **accept-multiplier: verify-the-union spec** (PLD∪ngram∪MTP, K tokens verified in ONE forward,
  free on the idle MME) → ~16 × ~1.9-2.26 → **~30-55 effective tok/s**. *(Owned by the other build
  window — `hpu_eagle_tree.py` + `mmel/tree_verify/` scaffold.)*
- **CONCURRENCY:** mostly TAPPED — **W4A8 int4→fp8 is shipped (+52%@c128 = 304/425dec)**. The one
  cheap untested residual: **wire the BUILT MLA megakernel into the W4A8 champion** (the MoE-mono and
  MLA-decode megakernels are independent monkeypatches that have **never been captured together**).
  Honest payoff **~3-8%** (Amdahl: counts collapse but device GEMM+dequant invocations stay ~90%).

## Landed, validated CPU artifacts (this window — all `--validate` PASS in m3calib venv)

| file | what it proves (card-free) |
|---|---|
| `device_compute_lever_model.py` | The payoff arbiter. Reproduces every measured anchor: 14.5 baseline, FED-chain 16.3 (capture FLAT/dead), routed-SS 15.8 (dequant tapped), accept-multiplier → 30-36, W4A8 c128 304/+52%, MLA-wire +3-8%. Supersedes the wrong `wholestep_payoff_model.py` (built on the 82%-idle artifact → "consolidation recovers 139ms" = GIGO). |
| `consolidation_count_model.py` | Stage0 (W4A8 mono) reproduces the C40 census (10,864 distinct / 1,397 recipes / 497 sync within 0-1.6%); wiring MLA mega (Stage1) → 6,663; +C/D glue (Stage2) → 1,789 distinct / 81 sync. Monotone. Encodes the honesty inversion: distinct→16% but invocations stay 90% (device floor) ⇒ wall-clock ~3-8%. |
| `mla_bgt1_gate.py` | The **bs>1 byte-exact gate the MLA megakernel patch never ran**. B∈{1,32,64,128}: numpy block_table/pad_mask builder == production torch byte-for-byte; gather+mask+SDPA vs dense relNorm ~1e-16; cross-seq isolation + width-invariance. Adversarial: 4 injected bugs rejected, 3 seeds. **This must pass before any on-card `HPU_MLA_MEGAKERNEL=1` engage.** |

## On-card Stage-1 battery (STAGED — run when on cards; do NOT run now)

Stage-1 is **one env flag, zero new C++** — the cheapest decisive concurrency test:
1. Serve env = the `glm52-triple-c128` champion (W4A8 mono + fp8KV) **+ `HPU_MLA_MEGAKERNEL=1`**
   + `HPU_MLA_MEGAKERNEL_VERIFY=1` for bring-up.
2. Gates (triple-check rule): `[MLA-MEGAKERNEL] engaged` grep ×8 ranks (silent stock fallback = false
   null); on-device VERIFY relNorm < 1e-2; greedy byte-exact vs champion; lazy-capture survival.
3. Measure: c32/c64/c128 step + AIP vs the W4A8 champion (the bar, NOT stock). **Expect ~3-8%.**
4. Re-profile (`HPU_PROFILE_DECODE`) → confirm `sync`/`recipes` drop per `consolidation_count_model`.
5. **Kill-threshold:** if Stage-1 < 1.03× at c32 AND sync doesn't drop, the gap isn't fence-bound —
   revert to champion. (Stage-2 C/D glue megakernels only if Stage-1 wins.)

## Cross-window split
- **Other window:** verify-the-union (the SS accept-multiplier, the bigger win).
- **This window:** the consolidated-megakernel forward (concurrency residual) — CPU gates landed above.
