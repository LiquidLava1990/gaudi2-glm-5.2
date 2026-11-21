# CONCURRENCY RUN PLAN — one execute-ready plan for the concurrency lane

**Date:** 2026-06-22 · **Scope:** CARD-FREE consolidation (no card touched, no in-flight files
edited). This assembles the already-designed concurrency multipliers into a **drop-in on-card run
plan** that takes GLM-5.2 from the measured **972 tok/s @ c=256** toward the **~1300–1800** band and,
with the engine fence-deletion stacked, toward the **~1700–2200 device roofline**.

> **This file does NOT re-derive anything.** Every lever, number, and mechanism is consolidated from:
> `mmel/concurrency_design.md` (route-b fp8 + EP-overlap + async — agent aea56844),
> `mmel/BATCHED_MOE_FIX.md` (the bs>1 `_co` fix — agent a56179ce),
> `mmel/COLLECTIVE_SEQ_DESIGN.md` + `collective_seq.{c,h}` (W7 on-device all-reduce — agent a2b48eb2),
> `mmel/conc_{fp8_dequant,async_overlap,ep_overlap,discriminator}.py`,
> `minimax-m3/notes/reviews/fp8-push-concurrency.md` (the M3 measured 39.9/63.4/90),
> `MMEL_BUILD_STATUS.md`, and the live measurements in `mmel/decisive_v2_results.txt` /
> `mmel/conc_int4_run.log`.

---

## 0. The single most important fact (read this first)

**The c=256 wall above 972 tok/s is HOST/SYNC-bound, not read-bound and not device-compute-bound.**

- The stock int4 all-expert op **already reads each expert once per STEP** (`ops.py:1486`), so the
  972 is **not** per-token-read-limited (`BATCHED_MOE_FIX.md` §4: per-step read ceiling ≥13k tok/s).
- The wall is the **~633 per-recipe reclaim fences/step (synchronizeEvent, ~50% of the step)** plus
  the AccThread serial recipe issue — the all-reduce *wire* time is only **~0.5%** of the step
  (`hpu_communicator.py:56-59` leakmap). Fences, not bytes.
- **Corroborating live data (single-stream, the same machine):** `decisive_v2_results.txt` —
  idle host-CPU is **8.0 cores of HCCL/async-sched SPIN even with zero requests**; under decode the
  device AIP is ~17–19% and the step is 68.6 ms with `exec_med=0.0ms` (i.e. the device is idle
  almost the whole step, waiting on the host). That is the host/sync signature.

**Consequence for ranking:** the biggest concurrency lever is the one that removes the per-token
expert-stage **serialization** (route-b on-the-fly fp8 — it makes the batch lever *live* again), and
the biggest **ceiling-raiser** is the engine that **deletes the fences** (MMEL collective_seq +
fence-deletion). fp8 widens the batch the device can chew; the engine removes the host barrier that
caps how fast steps issue. They stack.

---

## 1. RANKED CONCURRENCY LEVERS (measured / expected gain, highest leverage first)

| # | Lever | Mechanism (one line) | Gain | Evidence | Status |
|---|---|---|---|---|---|
| **1** | **route-b on-the-fly int4→fp8** | keep int4 resident, materialize fp8 per routed/all expert per step → native fp8 MME at ~2×; the per-token int4→bf16 dequant tax (~98% of decode) is gone → **`max-num-seqs` becomes a live lever again** | **3.6–5×** (M3-measured **39.9/63.4/90 tok/s @ c=10/30/50** vs int4 **10.6/17.4/17.6**) | `fp8-push-concurrency.md`; `concurrency_design.md` §(a) | **config EXISTS** — `models/glm52-fp8routeb.env` (`HPU_MOE_FP8_FUSED=1`, int4-resident, mns=256). On-card A/B not yet run for GLM. **THE HEADLINE.** |
| **2** | **async scheduling** | overlap host prep(N+1) ∥ forward(N) and output-copy(N) ∥ forward(N+1); the fixed host critical path is hidden + amortized as batch widens | **1.25–1.72×** (additive on top of #1) | `concurrency_design.md` §(c); `conc_async_overlap.py` sim | **wired** — `--async-scheduling` already in `glm52-fp8routeb.env`; `HPU_ASYNC_REPLAY=1` on asyncsnap image. **Risk: destabilizes at c100/200** (qwen EP-s256 → 0 tok/s) — the sweep brackets the stable ceiling. |
| **3** | **W7 on-device collective-seq (MMEL)** | replace the per-layer all-reduce host `mark_step` barrier with an on-device SOB/monitor/FENCE → kills the per-collective host fence at batch (156 AR/step) | part of the **~2× fence-deletion** (the ~50% fence-wall) | `COLLECTIVE_SEQ_DESIGN.md`; W0 proved 8→1 fences, 2.1–2.7× wall on silicon | **DESIGNED + compiles**; mechanism proven (= W1 PART-B). On-card T2–T5 queued. **The CEILING-RAISER** (toward the roofline). **MMEL-coupled** (only pays jointly with fence-deletion). |
| **4** | **batched-MoE bs>1 fix (`_co`)** | offset-0 clone the SEQUENTIAL-op expert feed → kills the relNorm-1e11 at batch>1; makes ANY bs>1 routed path usable + cuts the small-batch/MTP-verify forward | **correctness** (unlocks bs>1) + **~1.5–2.7×** at **small batch only** (bs≤8 / MTP-verify) | `BATCHED_MOE_FIX.md` §1A,§4 | **patch ready** (`conc_moe_bsgt1_co.patch`); gate `HPU_MOE_ROUTED_BSGT1`+bucket already in tree. **NOT a c≥16 throughput multiplier** (union saturates E=32 by bs≈16). |
| **5** | **EP fused-gather (P1)** | fuse the 3 sequential `dispatch_tensor` all_gathers (`hpu_fp8.py:239/242/245`) into ONE gather of `[x\|ids\|weights]` → 3 fences/layer → 1 | small (attacks fence count, ~2 fences/layer; collective bytes are ~0.5%) | `concurrency_design.md` §(b); `conc_ep_overlap.py` DAG | **designed** (P1 legal, DAG-verified). Latency-under-load smoother, not a throughput multiplier alone. **MMEL-coupled** for the full fence-deletion (P2). |
| **6** | **multi-stream / stream-packing** | more in-flight decode streams to fill the engines once #1 removes the serialization | the *consumer* of #1's headroom (mns 64→128→256 + ctx-for-batch trade) | `fp8-push-concurrency.md` ("trades context for concurrency") | **config knobs** — `max-num-seqs`, `max-model-len`, `VLLM_DECODE_BS_BUCKET_MAX`, util 0.94. Not a separate kernel; the sweep dimension. |

**One-line ranking rationale:** #1 is the only lever with a **measured multiplier on this exact
stack**; #2 is the proven additive overlap; #3 is the ceiling-raiser (the engine's biggest value,
toward the roofline) but is MMEL-coupled and queued; #4 is correctness + a small-batch win
(honestly *not* a high-c multiplier); #5 is a fence smoother; #6 is the dimension that consumes #1's
headroom. **#1 × #2 × #6 is the deployable-today stack; #3 (+#5 P2) is the engine stack on top.**

---

## 2. THE bs>1 `_co` PATCH (ready-to-apply — DO NOT APPLY NOW)

**File:** `mmel/conc_moe_bsgt1_co.patch` (full BEFORE/AFTER + apply steps + adversarial check).

**The edit, in one sentence:** in `hpu-moe-ext/hpu_moe_ext/fused_expert_routed.py`, the T>1
SEQUENTIAL branch feeds the K experts as `.unbind(0)` **views** (non-zero `storage_offset`); the
kernel's `reinterpret_cast int32→uint4` reads the wrong base → relNorm≈1e11. **Wrap the 6
weight/scale/zp `.unbind(0)` lists in `_co`/`_cs`** (the offset-0 clone helpers the eager loop and
the T==1 path already use):

```python
# BEFORE (the defect — offset views straight in):
            out = single_op(
                x_op,
                list(w13p.unbind(0)), list(s13b.unbind(0)), list(z13.unbind(0)),
                list(w2p.unbind(0)), list(s2b.unbind(0)), list(z2.unbind(0)),
                rws)
# AFTER (offset-0 clones — the proven discipline):
            out = single_op(
                x_op,
                [_co(t) for t in w13p.unbind(0)], [_cs(t) for t in s13b.unbind(0)], [_co(t) for t in z13.unbind(0)],
                [_co(t) for t in w2p.unbind(0)],  [_cs(t) for t in s2b.unbind(0)],  [_co(t) for t in z2.unbind(0)],
                rws)
```

**Why NOT now (the brief's constraint):** the live single-stream decisive test + the in-flight build
agents use `fused_expert_routed.py` on the card. **Apply only when the card is free for the bs>1 /
MTP-verify step (Step B1 below) AND the in-flight agents have released the file.**

**The gate (default-byte-identical):** the change is inside the `T>1` SEQUENTIAL branch only; the
`T==1` single-recipe path is untouched, and with `HPU_MOE_ROUTED_BSGT1` unset the T>1 path is never
taken → byte-identical serve. The `HPU_MOE_ROUTED_BSGT1`=1 gate + the K-bucket + the sentinel-K
remap are **already in the tree** (`moe_wna16_hpu.py`); the `_co` clone is the one remaining edit.

**Adversarial check (triple-check rule):** keep a no-clone copy so Step B1 can A/B with-clone
(relNorm<1e-2) vs without-clone (relNorm≫1) and **prove** the clone is the fix, not a coincidence.

---

## 3. THE ON-CARD SWEEP HARNESS (the host-CPU-vs-AIP discriminator, assembled)

**File:** `mmel/conc_sweep.sh` (executable; bash + embedded-python syntax-checked card-free).

**What it does, per concurrency level c ∈ {1,16,64,128,256}:** captures the **decisive trio** —
1. **aggregate tok/s** (steady-state, streamed-token counter),
2. **per-step ms** (the engine's own `[step-timer]`, already wired in
   `glm52-fp8routeb-timed.env` / `glm52-conc-timed.env`),
3. the **host-CPU-vs-AIP discriminator, IDLE-SUBTRACTED** — the exact method that made the
   single-stream verdict decisive (`decisive_v2_hostcpu.sh`): measure the IDLE host-CPU floor once
   (it is ~8 cores of HCCL/async-sched spin even with no requests) and **subtract** it, so
   `active = decode_hostCPU − idle_hostCPU` attributes the bottleneck.

**Verdict logic (in the harness):**
- `active ≫ 0` (≥1 core added by load) → **HOST/SYNC-bound** → the engine helps (fence-deletion,
  collective_seq, fused-gather, async overlap).
- `active ≈ 0` AND AIP high (>70%) → **DEVICE-bound** → fp8 / wider batch helps (route-b).
- `active ≈ 0` AND AIP low/mid (~40–60%, not rising) → **DEVICE-SERIAL-per-microbatch** → the batch
  is not filling the engines (bucket/grid; the bs>1 `_co` regime).

**Reuse (not duplication):** it RE-RUNS `mmel/conc_discriminator.py` (the af357231 run was
started then **killed after C=1** — see `conc_int4_run.log` / `conc_int4_results.json`, which show a
single C=1 sample of **+5.25 active cores during decode** — the host/sync signature — before the JSON
crashed at `agg=0 / errors`). The harness adds a **bad-run guard** (flags `agg=0 & errors>0` as a
wrong-key/model run, not a datapoint), pulls per-step ms from the container log, and logs the
**fabric delta** (socket-0 `local_faults`/toggles, t0 vs t1) so a fabric-capped climb is caught.

**The companion A/B already exists:** raw int4-vs-fp8 aggregate tok/s is `glm52/ab_fp8routeb_conc.sh`
(`int4 | fp8otf | fp8res`). Run that for the throughput A/B; run `conc_sweep.sh` for the bottleneck
attribution. Step 0 cross-checks the two tok/s sources agree.

**Run:**
```bash
cd $HOME/AI
./containers.sh on glm52-fp8routeb-timed         # route-b fp8 + step-timer
# (wait healthy ~190s)
bash mmel/conc_sweep.sh --cname vllm-glm52-fp8routeb-timed --api localhost:8000 \
     --key EMPTY --model glm52 --levels 1,16,64,128,256
# control curve:
./containers.sh off ; ./containers.sh on glm52-conc-timed ; (wait) ; \
  bash mmel/conc_sweep.sh --cname vllm-glm52-conc-timed --api localhost:8000 --key EMPTY --model glm52 --tag int4
```

---

## 4. BUILD ORDER → 1300–1800 (then the engine to the roofline)

> **HARD GATES before any step (memory rules, the harness checks them):** drain serves + cards idle
> (affinity-deadlock); clean fabric — idle×2 with `local_faults`/toggles Δ≈0 on socket-0 over **180s**
> (the flap has *delayed onset*; a fresh-boot snapshot lies — `gaudi-fabric-defect-rma`); triple-check
> every run (engage-confirm + measure + re-run/baseline) and change (build + adversarial + byte-exact).
> Run **SERIAL** — one serve on the 8 cards at a time.

### Step 0 — int4 control + the discriminator baseline (establishes the wall)
- Serve `glm52-conc-timed` (int4, step-timer). Run `conc_sweep.sh --tag int4` at c={1,16,64,128,256}.
- **Expect:** mns inert past ~64 (the int4 curve), aggregate ~**972 @ c=256**, and the discriminator
  reading **HOST/SYNC-bound** at the c=256 knee (active cores ≫ 0). This is the number #1 must beat
  and the attribution that says the engine (Step 3) is the ceiling-raiser.

### Step 1 — route-b on-the-fly fp8 (the headline, deployable today) → **~1300–1800**
- Serve `glm52-fp8routeb` (TWO-HOP default — `HPU_MOE_FP8_DIRECT` unset — avoids the fn-vs-fnuz 2×
  bug). **Gate first:** 3 canary prompts byte-coherent (`ab_fp8routeb_conc.sh` does the coherence
  curl), relNorm sane.
- Run `glm52/ab_fp8routeb_conc.sh fp8otf` (raw tok/s A/B vs int4) **and** `conc_sweep.sh` (attribution).
- **Expect:** the M3-shaped 3.6–5× *relative to the int4 control*. On GLM (plain SILU → the fast
  batched intrinsic, vs M3's handicapped Python swigluoai loop) it should **equal or beat** M3's
  curve → **972 × ~1.4–1.9 at the same c, climbing → ~1300–1800 at the c≈80–128 knee.** Watch the
  discriminator flip toward DEVICE-bound as fp8 removes the serialization.
- **1b (DIRECT, follow-up):** `HPU_MOE_FP8_DIRECT=1` (load-time precomputed per-channel `s_fp8`) — A/B
  must be ≥ TWO-HOP (one fewer hop) and byte-near (relNorm within a few e-3). Gate: DIRECT==TWO-HOP.
- **1c config sweep (lever #6):** on the fp8 winner, `max-num-seqs` 64→128→256,
  `VLLM_DECODE_BS_BUCKET_MAX` to match, trade `max-model-len` 8192→4096→3072 for batch, util 0.94,
  with `max_model_len × max_num_seqs ≲ KV_pool_toks`. Target the c≈80–128 knee. Expect the climb to
  flatten at **serialized prefill**, not KV.

### Step 2 — async scheduling (additive) → stacks on Step 1
- **Guard check FIRST:** read the live image — stock has `assert not use_async_spec_decode`; only the
  asyncsnap image allows async+spec. Do NOT enable both on stock (`conc_async_overlap.py` models this).
- `--async-scheduling` is already on in `glm52-fp8routeb.env`; sweep c={30,50,100,200} and **find the
  stable ceiling** — watch for the c100/200 instability (qwen EP-s256 → 0 tok/s). A/B async-on vs -off.
- `HPU_ASYNC_REPLAY=1` (asyncsnap image, lazy capture): A/B sync→async replay; byte-exact gate.
- **Expect:** 1.25–1.72× on top of Step 1 where the host critical path is still exposed; **diminishing
  once Step 3 deletes the fences** (async hides the host wait; the engine removes it).

### Step 3 — MMEL on-device collective-seq + fence-deletion (the ceiling-raiser) → **toward 1700–2200**
- This is the engine's biggest value and the path **toward the roofline**. It is **queued behind the
  card-free design** (`COLLECTIVE_SEQ_DESIGN.md` §6 T2–T5; mechanism = W1 PART-B, proven on silicon
  8→1 fences, 2.1–2.7× wall). MMEL-coupled: `HPU_AR_COMM_MARKSTEP=0` only pays jointly with the
  MoE-monolithic + layer-boundary breakers gone.
- **5a (cheap, do with Step 3):** EP fused-gather P1 — fuse the 3 `dispatch_tensor` all_gathers into
  one (3 fences/layer → 1). Gate: byte-exact (same gathered values). Measure the **fence-count drop**,
  not just wall (`conc_ep_overlap.py` reports fence count as the decisive metric).
- **Expect:** the ~50% fence-wall removed ≈ **~2×** on the host-bound portion, stacking with the fp8
  batch. This is what turns the ~1300–1800 (Step 1×2) into the **~1700–2200 roofline** band.

### Step 4 — the stacked number + the triple-check
- route-b fp8 (Step 1) × async (Step 2) × fused-gather+fence-deletion (Step 3) at the c≈80–128 knee.
- Record the **decisive trio per c: aggregate tok/s, per-step fence count, fabric Δ.**
- **Triple-check the winner:** re-run `conc_sweep.sh` at the knee only, confirm tok/s + verdict
  reproduce, byte-exact canaries, before recording as the serve config.
- **Optionally** apply the bs>1 `_co` patch (Step B1) if the small-batch/MTP-verify path is wanted
  alongside — but it is **not** a c≥16 throughput multiplier; keep the stock all-expert op at high c
  (the A/B in `BATCHED_MOE_FIX.md` §6 Step 3 settles which op wins at concurrency).

### Step B1 — (parallel, small-batch only) bs>1 `_co` fix validation
- When the card is free and `fused_expert_routed.py` is released: apply `conc_moe_bsgt1_co.patch`,
  build the SEQUENTIAL lazy .so, run `test_fused_moe_routed.py 4 6144 2048 128 32 16 8` → relNorm<1e-2,
  plus the **adversarial no-clone** run (must reproduce relNorm≫1). Then the MTP-verify serve A/B
  (`BATCHED_MOE_FIX.md` §6 Step 2). This is the single-stream/MTP lever, orthogonal to the c-sweep.

---

## 5. THE HONEST CEILING

| Band | What gets you there | Confidence |
|---|---|---|
| **972 @ c=256** (today) | int4 all-expert, host/sync-bound | **MEASURED** (live) |
| **~1300–1800** at c≈80–128 | **route-b on-the-fly fp8 (#1) × async (#2) × batch (#6)** | **HIGH** — M3 measured 3.6–5× on the same int4 stack; GLM's plain-SILU intrinsic ≥ M3's handicapped loop. The 972→1800 is ~1.4–1.9× at the same c, which is the *conservative* end of M3's 3.6–5×. |
| **~1700–2200** (device roofline) | **+ MMEL collective-seq + fence-deletion (#3) + fused-gather (#5)** | **MEDIUM** — the ~50% fence-wall is real and measured; W0 proved 2.1–2.7× wall on silicon for the fence-deletion; but the full-forward on-device collective is **queued** (T2–T5) and MMEL-coupled. This is the engine's biggest value and the reason it exists. |

**The roofline (why ~1700–2200 is the ceiling, not higher):** the device read-ceiling is
~13k tok/s (`BATCHED_MOE_FIX.md` §4: ~19 ms/step routed-union read at c=256), so reads are NOT the
cap. The cap is the **compute + the irreducible per-step device work once the host fences are gone**:
the MoE GEMMs (even at fp8 ~2×), MLA decode, DSA indexer/sparse-attn, and the all-reduce *bytes*
(~0.5% but non-zero). MMEL deletes the **host** serialization (the ~50% fence-wall) but cannot delete
the **device** compute — so the ceiling is "the step with zero host idle," which the W0/leakmap
numbers put at roughly **2× the host-bound 972-class** = the ~1700–2200 band. Beyond that needs
per-layer kernel work (fused MLA tail, DSA fusion — the MMEL W4/W5 surfaces), a separate lane.

**The fabric caveat (NOT a current blocker):** a degraded fabric caps **~11–27 tok/s regardless of
concurrency** (`PROJECT_FINDINGS`; `gaudi-fabric-defect-rma`). The sweep MUST run on a clean-fabric
idle box and the harness logs the socket-0 `local_faults`/toggles Δ (180s, delayed-onset). **As of
this plan the fabric is C6-fixed/fine for the sweep** — but the deep-concurrency 8-way collective is
exactly where a flap would surface, so the t0/t1 fabric delta is a hard gate at the knee: if the
climb plateaus at ~11–27, STOP and flag hardware — no software beats a flapping 8-way collective.

---

## 6. FILES IN THIS PREP (all NEW; no in-flight file edited)

| File | What it is |
|---|---|
| `mmel/CONCURRENCY_RUNPLAN.md` | this plan (ranked levers, patch pointer, harness, build order, ceiling) |
| `mmel/conc_moe_bsgt1_co.patch` | the bs>1 `_co` offset-clone fix — **ready-to-apply, NOT applied** (full BEFORE/AFTER + apply steps + adversarial check) |
| `mmel/conc_sweep.sh` | the on-card sweep harness — drives `conc_discriminator.py` (agg tok/s + AIP + idle-subtracted host-cores) + step-timer ms + fabric Δ, emits the decisive-trio table + verdict |

**Consolidated-from (read-only, not edited):** `concurrency_design.md`, `BATCHED_MOE_FIX.md`,
`COLLECTIVE_SEQ_DESIGN.md`, `collective_seq.{c,h}`, `conc_{fp8_dequant,async_overlap,ep_overlap,
discriminator}.py`, `models/glm52-fp8routeb*.env`, `models/glm52-conc-timed.env`,
`glm52/ab_fp8routeb_conc.sh`, `minimax-m3/notes/reviews/fp8-push-concurrency.md`, `MMEL_BUILD_STATUS.md`,
`decisive_v2_results.txt`, `conc_int4_run.log`.

**Not touched (per the brief):** `fused_expert_routed.py` (the patch is staged, not applied), the int4
kernel, `mmel/ab_*`, the unpack kernel, the parallel-verify files, `mla_decode*`, `route2_chain*`,
`capture_*.py`. No card touched.
