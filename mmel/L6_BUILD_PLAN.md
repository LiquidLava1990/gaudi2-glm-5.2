# L6 BUILD PLAN — wire the proven MMEL engine into the LIVE serve (lever #8)

**Status:** CARD-FREE plan + prep. No card acquired, no vLLM serve, no `--device`. Every
on-card step below is a *ready hand-off* (a command + a gate), NOT run here. Date 2026-06-22.

**Mandate:** produce the concrete, ordered BUILD PLAN to drive the captured 1-fence-per-layer
MMEL engine from the live vLLM decode behind `MODERN_MOE_EXEC`, with an A/B-byte-exact-vs-bridge
harness and explicit measured gates — and tie it to the NEW on-card evidence that re-opens the
wire-in as the *primary* single-stream lever.

> **Read order:** this plan supersedes the *strategic verdict* of `L6_WIREIN_DESIGN.md §8` /
> `RUN_CHAIN.md STEP-6` ("do NOT wire in for single-stream") on the basis of NEW discriminator
> data (§0 below); it does **not** change their *engineering* (the seam, the harness, the gates
> are all reused verbatim). The two are reconciled honestly in §0 and §6 — and the whole thing
> is **measured-gated**, never declared.

---

## 0. THE NEW EVIDENCE — why the wire-in is back on the table for single-stream

`L6_WIREIN_DESIGN.md §8` parked the single-stream wire-in on a single load-bearing claim: the
68.8 ms step is **device-serial-BUSY** (the int4 dequant+GEMM across 78 layers), and the fences
the engine deletes already overlap → fence-collapse recovers ~0. That claim has now been
**tested by its own discriminators and the premise it rested on is falsified.**

**The discriminator runs (all on-card, triple-checked, all 8 ranks identical, clean 8×768 release):**

| run | dequant work / step | gap_med | tok/s | file |
|---|---|---:|---:|---|
| BASE2 / TOPK8 / KBUCKET-off (route 8, baseline) | 8 experts | **68.8 ms** | 14.5 | `ab_BASE2.txt`, `ab_TOPK8.txt` |
| **TOPK4** (`num_experts_per_tok:4` = **HALF** the dequant) | 4 experts | **73.4 ms** | 13.6 | `ab_TOPK4.txt` |
| **KBUCKET=1:8** (routed-9 dequant+gather — the §0 "Lever 1") | 9 of 32 | **68.8 ms** | 14.5 | `ab_KBUCKET.txt` |
| ALL32 (force all 32 = 4× dequant) | 32 experts | **169 ms** | 5.9 | `ab_ALL32.txt` |

**What this proves (the top_k discriminator the task names):**

1. **Cutting the routed dequant work does NOT cut the bs=1 step.** TOPK4 halves the dequant and
   is *slightly slower* (73.4 vs 68.8). KBUCKET (routed-9, the move `SINGLESTREAM_FORWARD_LEVERS
   §0` predicted would take the step 58.1→~28-34 ms / ~26 tok/s) lands **flat at 68.8 ms**. The
   predicted "device-compute-bound, cuttable" floor was **measured and did not happen.**
2. **The dequant only scales the step in the ALL32 regime** (8→32 = 2.46× slower, the known dead
   "force-all-32" lever). Between routed-4 and routed-8 the step is **invariant to dequant work**
   → at routed-≤8 the bs=1 floor is **NOT proportional to device dequant compute**. It is
   **structural** — per-step issue + the 78-layer serial-dependency + fence/launch structure.
3. This is exactly the `DEQUANT_KERNEL_DIG.md §7` "refutation that must be beaten" — and the
   routed-*work*-reduction (which the 2026-06-20 batched test never did) was run, and **the step
   stayed flat.** The refutation was not beaten; it was **confirmed.** The dequant-compute lever
   stack (TOPK-down #3, KBUCKET #1, faster-unpack #2, fp8-direct #3) is **dead for single-stream.**

**The honest consequence — the wall flips from "compute" to "structure":** with the compute-cut
levers empirically dead, the ONLY remaining single-stream lever that can touch the floor is the
one that attacks the **per-step structure**: collapse the per-layer host fences AND overlap the
per-layer collective AND pipeline layer k+1's issue under layer k's compute. That is precisely
the MMEL engine (L3 fence-collapse + L2c/L2a/L2b megakernels + **W7 collective-seq** + async/
overlap). **The wire-in is the structural lever; the structural wall is now the only one left.**

**But stay honest about §8's counter-measurement (it is real and it BOUNDS the payoff):** the
fence-deleted FED chain standalone ran **61.5 ms vs 68.8 ms** (`RUN_CHAIN.md` STEP-4) → fence-
collapse *alone* is ~10% (~7 ms). And host-CPU≈idle during decode (`decisive_v2_results.txt`)
says the host is **blocked on device completion, not CPU-spinning on launches** → there is no big
pile of host-launch wall to delete. So **fence-collapse alone is modest.** The wire-in only
becomes a *large* single-stream win if the structure-collapse goes **past** the 61.5 ms fence-
free floor by *also* overlapping the collective (151 all-reduces/step, on the critical path per
§8's own trace) and pipelining the 78-layer issue so the device stops idling *within* its serial
chain (AIP ~17% ⇒ ~83% of the device window is per-layer-dependency + HBM-read stall, some of
which async layer-overlap can fill). **That is a measured-gated bet, not a declared win** — §6
sizes it honestly and gates it on W4.2 (recipe count) AND W4.3 (tok/s).

**Net framing for this plan:** the compute-cut path is closed; the structural path is open and is
the engine's home turf. We build the wire-in, but we build it **with the structure-collapse levers
that §8 never tested together** (fences + collective-overlap + async-pipeline), and we gate every
claim on the live step-timer. If fences-only lands ~61 ms (≈15-16 tok/s) and the collective/async
overlap doesn't move it further, that is the honest ceiling and we say so; if the overlap fills the
within-chain idle, the upside is real. **Measure, don't model.**

---

## 1. BUILT-vs-NEEDED GAP (check-existing-first: what already exists, byte-exact-proven)

Everything in the engine **below** the live decode loop is built and on-card byte-exact. The L6
*seam* (the Python that routes live decode to it) is also built and card-free-green. What is
**NOT** built is the one device artifact the seam calls: the captured 1-fence-per-layer recipe
**driven from inside a live vLLM decode step** (today it lives only in the standalone C harness).

### 1.1 BUILT + on-card byte-exact-proven (DO NOT rebuild — map only)

| layer | artifact | proof | path |
|---|---|---|---|
| L1 sync core | csengine raw-CS submit (open CS ioctl, on-device SOB/monitor) | W1 on-card: 3-engine PDMA→MME→TPC chain, **1 host wait**; ABI static-asserted | `csengine/libcsengine.{c,h,a,so}`, `cs_poc`, `w1_test` |
| L2b | int4 fused-expert MoE island (SRAM-resident, routed-K single-recipe) | HW-validated 5/5 families, relNorm 4.2e-3; serves 397B e2e | `hpu-moe-ext/.../opbackend/build/libmoe_fused_expert{,_lazy}.so`; `cap_routed/` |
| L2a | MLA-decode megakernel (paged gather + absorb + sdpa + o-proj, one recipe) | on-card relNorm 4.19e-3 vs fp64 MLA oracle; paged gather byte-exact | `opbackend/mla/build/libmla_decode{,_lazy}.so`; `cap_mla{,_paged}/` |
| L2c | DSA indexer + sparse-attn (IndexShare cadence) | on-card Jaccard ~1.0; eager serve e2e | `hpu-dsa-ext/`; `glm_moe_dsa_wire.py` |
| L2d | RMSNorm island; q/kv/o projection GEMM islands | each byte-exact vs CPU fp32 oracle (relNorm 4.7e-6 / 4.4e-7 / 9.3e-9) | `cap_norm/`, `cap_qproj/`, `cap_kvproj/`, `cap_oproj/` |
| **L3** | **fence-collapse: chain N islands/types behind 1 host fence** | **633→1**; N=2/4/8 INDEP+FED; norm→MLA→norm→MoE; **FULL FED layer (7 islands, 1 fence, relNorm 0.0, cmp+sha256)** | `mmel/route2_chain{,_multi}.c`; `RUN_CHAIN.md` STEP-1..5 |
| W7 | on-device collective-seq (overlap the per-layer all-reduce, KEEP HCCL) | built card-free; design + on-card test plan | `mmel/collective_seq.{c,h}`; `COLLECTIVE_SEQ_DESIGN.md` |
| **L5** | **ExecConfig adapter** (`from_hf`, `layer_is_dense`, family/dsa/mtp) | **card-free PASS: all 4 real config.json families, 28 fields, layer_is_dense matches stock for every layer** | `mmel/exec_config.py`; `test_exec_config.py` |
| **L6 seam** | hook funnel + install/uninstall + signature guard + A/B harness + self-test | **card-free PASS 7/7** (reads real `hpu_model_runner.py:634` + `deepseek_v2.py:1084` text) | `vllm-gaudi-patch/v1/worker/mmel_l6_exec.py` |

### 1.2 NEEDED for L6 (the gap — ordered, with the one hard unknown named)

| # | needed | why it's not done | risk |
|---|---|---|---|
| **G1** | **`run_chained_decoder_layer` real body** — the captured 1-fence layer recipe, driven from live decode (replaces the `MMELChainNotWiredError` stub) | the chain exists only in the standalone C harness reading captured island dirs; it has never been invoked from inside a vLLM `DecoderLayer.forward` with live KV/positions/residual | **HIGH (the core)** — the islands were captured from FIXED inputs; live decode feeds per-step latent KV + paged block tables + variable positions. The recipe geometry must be bucket-stable (the static-shape work, L4/W4.1) |
| **G2** | **one-line wire** into `apply_model_specific_patches` (`hpu_model_runner.py:634`) | the seam ships card-free and does NOT touch the runner; the import+call is queued for the on-card step | LOW (3-line local import+call, §2.2 of the design; default-off no-op) |
| **G3** | **structure-collapse beyond fences**: drive W7 collective-seq + async layer-pipeline from the chained forward | proven as primitives, never composed into the live decode loop | MED — this is the part that decides whether the payoff beats the 61.5 ms fence-only floor |
| **G4** | **bucket/capture integration**: the chained recipe must be what `wrap_in_hpu_graph` captures, per warmup bucket, with `bypass_hpu_graphs`/`HPUBucketingManager` intact | the seam swaps `.forward` BEFORE `_maybe_wrap_in_hpu_graph` (`:4756`), which is correct; the open question is whether the custom recipe captures clean across the bucket grid (W4.1 static-shape, the named DSA mixed-shape risk) | MED-HIGH (`synStatus 26` / `[SHAPE AGNOSTIC]` is the standing open risk) |

**Gap in one line:** the engine is **built and byte-exact**; L5+L6-seam are **green card-free**;
the missing piece is **G1 (drive the captured layer from live decode)** + **G3 (add collective/
async overlap)**, both gated by **G4 (clean bucketed capture)**. G2 is trivial.

---

## 2. THE INTEGRATION POINT (where the engine meets the live decode)

Confirmed against the real source this pass:

- **Seam:** `apply_model_specific_patches(model_runner)` — `hpu_model_runner.py:634` (verified).
  The sanctioned per-model-type patch hook (already used for Llama4/mamba/chunked-attn), takes
  `model_runner`, mutates `model_runner.model` in place, returns nothing. Our hook
  `mmel_l6_apply_patches(model_runner)` mirrors that shape exactly.
- **Order:** the hook runs at model-load, **before** `_maybe_wrap_in_hpu_graph` (called `:4756`,
  def `:855`). So the `.forward` we swap is **what the bridge captures** → we own the replayed
  recipe; the bridge keeps launch/sync/HCCL (the correct division of labor; the csengine raw-CS
  over-reach is explicitly NOT taken on the collective — W7 keeps HCCL, §1 of `collective_seq.h`).
- **Swap target:** `DeepseekV2DecoderLayer.forward` — `deepseek_v2.py:1084` (class) / `:1168`
  (forward), signature `(positions, hidden_states, residual, llama_4_scaling)` (verified; the
  seam's `_assert_stock_signature` fails LOUD on drift). One class covers GLM-5.2 / DeepSeek-V3 /
  Kimi (all subclass `DeepseekV2ForCausalLM`); matched **by class name**, not isinstance.
- **Per-layer mark_step:** `modify_model_layers` (`:499`) installs a per-decoder-layer
  `mark_step` forward-hook — this is a recipe boundary the engine wants coalesced (L4/W4.2:
  skip it for our model types or `VLLM_CONFIG_HIDDEN_LAYERS=78`).
- **Gate:** `MODERN_MOE_EXEC=1` (+ optional `MODERN_MOE_EXEC_FAMILIES=glm_moe_dsa`). **Default
  off ⇒ the serve is byte-for-byte stock and the swap is never installed** (the funnel's gate 1).

The funnel (`mmel_l6_apply_patches`, already built) bails LOUD at each stage: flag-off → no-op;
no model/config → WARNING; `ExecConfig.from_hf` fails → WARNING; family out of scope → INFO;
**chain-not-wired → WARNING + refuse to install** (it will not install a forward that would raise
at decode); all-clear → install + return True. `chain_is_wired()` flips true when G1 lands (the
chain module deletes `run_chained_decoder_layer._mmel_stub` or exports `MMEL_CHAIN_WIRED=1`) — **no
edit to `mmel_l6_exec.py` is needed to flip the stub to real.**

---

## 3. THE ORDERED BUILD PLAN

Critical path: **B0 → B1 → B2 → B3(gate: count) → B4(gate: tok/s) → B5(structure) → B6(triple-check)**.
B1/B2 are card-free; B3+ acquire ONE card at a time (verify 8×768 between; never back-to-back).

### B0 — Card-free prep (DONE this pass / finish here)
- L6 seam self-test 7/7 **PASS**; L5 adapter 4-family **PASS**; both `py_compile` clean (verified
  this pass). The serve-gate scaffold (`MODERN_MOE_EXEC` funnel) is complete and default-off-safe.
- **Deliverable here:** the queued one-line wire as a *ready diff* (§5 below), NOT applied to
  `hpu_model_runner.py`. Plus the on-card run scripts staged (§4 harness).

### B1 — Land the FED chain as a callable, live-fed layer recipe (G1) — the core build
This is the real body of `run_chained_decoder_layer`. It is the largest item and it is where the
standalone harness becomes a serve component.
- **B1.1** Re-capture the layer islands **with the live decode tensor contract** (per-step latent
  KV write + paged block table from the runner's KV metadata, live positions/residual), not the
  fixed capture inputs. Reuse `capture_*_island.py` (norm/qkvo/mla_paged/routed) but bind to the
  live shapes per warmup bucket. **Gate:** each island byte-exact vs its CPU/eager oracle on the
  live shapes (the established per-island relNorm bars: norm 3.2e-3, mla 4.19e-3, proj <1e-5,
  routed 4.2e-3).
- **B1.2** Assemble the FULL FED layer chain (`norm→q/kv-proj→MLA-paged→o-proj→norm→MoE`, the
  STEP-4 topology: linear spine fed live, pre-attn branch staged) as the body of
  `run_chained_decoder_layer(layer, positions, hidden_states, residual, *, exec_cfg, ...)`,
  honoring the stub's contract: **I/O identical to stock**, **no host sync inside** (no `.item()`;
  route-fold stays on-device), **dense-vs-MoE = `exec_cfg.layer_is_dense(layer.layer_idx)`** (the
  L5 oracle, already cross-checked). Flip `chain_is_wired()` true.
- **B1.3** DSA select threaded when `exec_cfg.has_dsa` (GLM-5.2): the indexer `.so` (L2c) fires on
  the full layers, the shared `topk_indices_buffer` is reused on shared layers (IndexShare cadence).
- **Risk/de-risk:** the islands were proven byte-exact from fixed inputs; the live-fed re-capture
  is the new surface. De-risk per-island first (B1.1) before the chain (B1.2). Worst case: keep a
  residual data-dependent step as an eager island (correct, captures the rest) and accept a higher
  segment count — the design's named fallback (§3.2 of the design doc).

### B2 — Apply the one-line wire (G2) — trivial, deferred to on-card
Add the local import + call to `apply_model_specific_patches` (`hpu_model_runner.py:634`); the diff
is exactly §5 below. Card-free to write; takes effect only with `MODERN_MOE_EXEC=1`.

### B3 — Flag-off regression + flag-on install smoke + recipe-COUNT gate (W4.2)
- **B3.1 Flag-off (byte-for-byte):** serve `glm52-b1` with `MODERN_MOE_EXEC` unset; confirm the
  hook logs/installs **nothing** and a fixed-seed greedy completion is **byte-identical** to the
  pre-wire baseline (the canonical safety gate — the wire must be invisible when off).
- **B3.2 Flag-on install smoke:** `MODERN_MOE_EXEC=1 MODERN_MOE_EXEC_FAMILIES=glm_moe_dsa`;
  confirm "N layers on OUR chained-exec path", N == `num_hidden_layers` (78), and the serve starts
  (warmup + `wrap_in_hpu_graph` capture succeed with the swapped forward — this is the G4 capture
  gate; the **named open risk** is the DSA mixed-shape `synStatus 26` / `[SHAPE AGNOSTIC]` crash at
  a bucket boundary — W4.1 static-shape is the lever if it trips).
- **B3.3 COUNT gate (W4.2, the FIRST measured gate):** count recipe submissions/forward via the
  established py-spy/strace `WAIT_CS` method. **Target: ~135 → toward 1-8.** *This is the gate the
  design says to pass BEFORE claiming any speed* — if the count does not drop, the capture is still
  fragmenting (G4 not met) and B4 is moot until it does.

### B4 — Byte-exact greedy A/B (the correctness gate) + single-stream tok/s (W4.3, the decisive number)
- **B4.1 A/B (the gate):** run the `MmelGreedyABHarness` (already built) in `coherent=True` over a
  held-out greedy prompt set; assert **every** layer `mismatching_bytes == 0` (or relNorm < 1e-2)
  AND the **final token stream equals stock**. Mismatch → harness keeps stock output + logs LOUD;
  a non-zero fail count is a bring-up bug, not a ship.
- **B4.2 tok/s (W4.3, decisive):** `HPU_STEP_TIMER=1`, single-stream `glm52-b1`, ON vs the stock
  baseline (`ab_BASE2.txt` = 68.8 ms / 14.5 tok/s). Record gap_med (all 8 ranks) AND the host/
  device split. **The honest expectation band is in §6** — fences-only ≈ 61.5 ms (~15.9 tok/s);
  the upside above that depends entirely on B5.

### B5 — Structure-collapse BEYOND fences (G3) — the part §8 never tested, the real upside
Fence-collapse alone is ~10% (B4). The single-stream *upside* lives here, and it is the lever the
top_k discriminator implicates (structural, not compute):
- **B5.1 W7 collective-seq:** overlap the per-layer all-reduce (151/step, on the §8 critical path)
  via the built `collective_seq.{c,h}` — observe the HCCL completion on a SOB, gate the next
  compute op on it, **NO host barrier, KEEP HCCL** (no raw-CS collective). **Gate:** byte-exact +
  the all-reduce no longer a host `mark_step` barrier; step-timer delta measured.
- **B5.2 async layer-pipeline:** overlap layer k+1's issue under layer k's compute (the chain is
  in-order on one stream; the next multiplier). Two routes: a 2nd Synapse stream with
  `synStreamWaitEvent` (the `--pipe` mechanism, proven to fire in `RUN_CHAIN.md` STEP-5) OR the
  csengine raw-CS SOB/monitor (W1-proven). **Gate:** AIP-util rises (device idle-within-chain
  filled) AND step-timer drops; byte-exact.
- **Honest gate:** B5 is where the bet is decided. If B5.1+B5.2 fill the within-chain device idle
  (AIP 17%→materially higher with gap_med dropping), the structural wall yields and single-stream
  moves well past 61.5 ms. If they do not (device genuinely serial-dependent layer-to-layer with
  nothing to overlap at bs=1), then fences-only (~61.5 ms) is the honest single-stream ceiling for
  the engine, and the 40+ path is the **accept multiplier** (MTP parallel tree-verify, the separate
  banked lever) × this collapsed forward — NOT the wire-in alone. **State the result either way.**

### B6 — Triple-check + READY gate
Re-run B3.1 (flag-off byte-identical) and B4.1/B4.2 (A/B + tok/s) a second time from a COLD serve;
baseline the numbers; only then mark the L6 wire-in `READY`. Per the standing triple-check rule.

---

## 4. THE A/B-BYTE-EXACT-VS-BRIDGE VALIDATION HARNESS (built; staged for on-card)

The harness is **already built** in `mmel_l6_exec.py` (`MmelGreedyABHarness`, card-free unit-tested
as T6) and is the reusable engine at decoder-layer granularity:
- `compare_layer(layer, positions, hidden_states, residual)` runs BOTH the stashed
  `_mmel_stock_forward` and `run_chained_decoder_layer` on **cloned** inputs (no residual-buffer
  aliasing), computes `ABResult`: exact `mismatching_bytes` on served-dtype tensors (`view(uint8)`),
  `rel_norm = ||got-ref||/||ref||`, `max_abs`, verdict `passed = byte_exact OR rel_norm < tol`
  (tol 1e-2, the established MoE bar).
- **Coherence policy:** `coherent=True` (default) logs LOUD, records, **returns the STOCK output**
  so a numeric drift can't corrupt a live generation; `coherent=False` raises (strict bring-up gate).
- Summary line mirrors the existing verify logs (`bytes=… mismatching_bytes=0 relNorm=0.0000e+00`).

**Serve-level A/B driver (to STAGE, not run):** reuse `ab_verify.sh` / `ab_arm.sh` (greedy canaries
— France / primes / 17+26 / one-ocean-sentence) with `MODERN_MOE_EXEC` toggled ON vs OFF, parsing
`HPU_STEP_TIMER` from the container logs (the exact pattern `ab_BASE2.txt`/`ab_TOPK8.txt` already
use). Engagement proof line required: `"N layers on OUR chained-exec path"` with N=78. Clean-release
gate after every arm: `hl-smi … | grep -c 768MiB` == 8 before the next card-acquiring run.

---

## 5. THE QUEUED ONE-LINE WIRE (ready diff — NOT applied here)

Append to the body of `apply_model_specific_patches` in `vllm-gaudi-patch/worker/hpu_model_runner.py`
(`:634`), after the existing `apply_hpu_llama4_post_load_patches(model_runner.model)` line:

```python
    # --- MMEL L6 wire-in (default off => no-op, stock byte-for-byte) ---
    from vllm_gaudi.v1.worker.mmel_l6_exec import mmel_l6_apply_patches
    mmel_l6_apply_patches(model_runner)
```

Local import (a CPU box lacking the module never trips); guaranteed no-op when `MODERN_MOE_EXEC`
is unset. This is the ENTIRE runner edit. Apply it at B2, on-card.

---

## 6. THE HONEST SINGLE-STREAM PAYOFF ESTIMATE (with reasoning — do not overclaim)

**The budget, from the on-card numbers (not modeled):**

| component of the 68.8 ms step | ms | source | recoverable by the engine? |
|---|---:|---|---|
| total served step (baseline) | **68.8** | `ab_BASE2.txt` (all 8 ranks, n=2200) | — |
| device-busy window (AIP-corroborated) | ~14-20 | AIP 17% × 68.8 ≈ 14 ms union; `RUN_CHAIN.md` STEP-6 | **NO** — irreducible device compute (and the dequant-cut levers are dead, §0) |
| fence-collapse delta (engine, fences-only) | **~7** (68.8→61.5) | `RUN_CHAIN.md` STEP-4 standalone FED chain | **YES** — but this is the *modest* part |
| per-step structure: 78-layer serial issue + 151 all-reduces + per-layer mark_step + within-chain device idle | **~40-47** (the residual: 61.5 − ~14-20 device) | §8 trace (`ExecuteCachedGraph` 55.9 ms blocked; AR 151/step on critical path; AIP ~83% of window is dependency/read-stall) | **PARTIALLY** — this is the bet; how much depends on B5 (collective-overlap + async-pipeline filling the within-chain idle) |

**The three honest scenarios (gated, not predicted):**

1. **Fences-only (floor, HIGH confidence):** `run_chained_decoder_layer` collapses the per-layer
   fences but B5 doesn't fill the within-chain idle → **~61.5 ms ≈ 15.9 tok/s** (the standalone FED
   chain number, now *served*). A ~**+10%** single-stream gain. This is the floor the engine clears
   essentially for free, and it is *more* than §8 credited (§8 said ~0 because it scored fences
   against the wrong baseline — but §8 is right that fences-alone is small).
2. **Structure-collapse partial (MEDIUM confidence, the realistic target):** B5.1 (collective-
   overlap, removes the 151 host-barriered all-reduces) + B5.2 (async layer-pipeline, fills *some*
   of the within-chain device idle: AIP 17% says ~80% of the device window is stall, of which the
   layer-to-layer dependency portion is fillable by overlapping the next layer's independent issue/
   read) → plausibly **~45-55 ms ≈ 18-22 tok/s**, a **~1.3-1.5×** single-stream gain. This is the
   honest center of the bet. **It is NOT the 26 tok/s the falsified `SINGLESTREAM_FORWARD_LEVERS §0`
   table claimed** (that table assumed the dequant-cut, which is dead) — it is a *structural* gain.
3. **Structure-bound ceiling (the risk):** the device is genuinely serial layer-to-layer with
   nothing to overlap at bs=1 (layer N+1 truly needs layer N's full output, the §8 read) → B5 moves
   little past 61.5 ms. Then **the engine's single-stream contribution is the ~+10% fence floor**,
   and the 40+ single-stream path is **NOT the wire-in** — it is the **accept multiplier** (MTP
   parallel tree-verify on the native 2.26 head, the separately-banked lever) riding this collapsed,
   fence-free forward. The wire-in *enables* that (it owns the forward the tree-verify rides) but
   does not by itself deliver 40+.

**The load-bearing honest statement:** of the 68.8 ms, **~14-20 ms is irreducible device compute**
(and §0 just proved you cannot cut it by doing less dequant), **~7 ms is recoverable by fence-
collapse alone**, and **~40-47 ms is per-step structure** that the engine *can* attack but whose
*recoverable fraction is the measured-gated unknown* — bounded below by ~0 (if device-serial-bound,
scenario 3) and plausibly ~half (if collective+async overlap fills the within-chain idle, scenario
2). **Do not claim the 40+ from the wire-in.** The defensible single-stream claim is: **fence-floor
~16 tok/s (HIGH), structural target ~18-22 tok/s (MEDIUM, gated on B5), and the engine is the
*only* surviving single-stream lever** now that the compute-cut path is empirically dead — with the
40+ headline owned by **(this collapsed forward) × (accept multiplier)**, gated on W4.2 + W4.3 + B5.

**Where the wire-in's value is unambiguous (not a bet):** (a) **control/generality** — one owned
layer routes 4 families, landed the moment B1+B2 ship; (b) **concurrency** — the fence/structure
collapse amortizes across the batch (the engine's biggest measured value, 972→~1300-1800 territory,
§5 of the SoT); (c) it is the **substrate the accept multiplier requires** (tree-verify needs to own
the forward). The single-stream number is the honest, gated bet; these three are not.

---

## 7. BLOCKERS (dig deeper — find the way)

| blocker | severity | the way through |
|---|---|---|
| **G4 capture: DSA mixed-shape `synStatus 26` / `[SHAPE AGNOSTIC]`** at a bucket boundary (the named standing risk) | HIGH (could block B3.2) | W4.1 static-shape: static gather widths (`index_topk+1`), key-pad to 128 multiples, pow2 kk, CPU-built metadata moved-to-device once, eager-island only where a residual data-dependent step can't be made static (the 4 DSA serve-bug fixes are the template). Worst case: eager-island the residual, accept higher count, ship the rest. |
| **G1 live-fed re-capture** (islands proven from fixed inputs; live decode feeds per-step KV/positions) | HIGH (the core build) | de-risk per-island first (B1.1) on the live shapes before the chain; the paged-MLA island already does its OWN block-gather from a flat cache by a block table (`cap_mla_paged/`), which is exactly the live-decode contract — that de-risks the hardest island. |
| **Payoff bounded by within-chain device-serial** (scenario 3) | MED (caps the single-stream win, not correctness) | this is *why* B5 exists and is gated separately; if it caps at ~16 tok/s, pivot the single-stream 40+ claim to the accept multiplier × this forward, and bank the wire-in's control/generality/concurrency value (all real). |
| **Two-image ABI drift** (OpBackend builds vs `:next`; vLLM bump can drift the FusedMoE/MLA signatures) | LOW-MED | bridge tag pinned `v1.24.0-1007` (apt-mark hold); the L6 seam is thin Python against named seams (`apply_model_specific_patches`, the stock decoder signature) with a LOUD `_assert_stock_signature` guard → a bump is a small contained re-home. |
| **Churn/affinity deadlock** on rapid card acquire | OPERATIONAL | ONE card-acquiring container at a time; verify 8×768 between every run; never back-to-back (the standing churn-safety rule). |

**No blocker is final.** The compute path is closed and that *clarifies* the target: the structural
wall is the only single-stream lever left, the engine is built to attack exactly it, and the one
real unknown (how much of the ~40-47 ms structure is recoverable) is settled by **running B3→B5 with
the step-timer**, not by argument. The seam, the harness, the L5 adapter, and every island are
green; the build is B1 (live-fed chain) → B2 (one line) → measure.

---

## 8. FILES

- `mmel/L6_BUILD_PLAN.md` — this plan. **NEW, this pass.**
- Reused, UNCHANGED (mapped, not rebuilt): `vllm-gaudi-patch/v1/worker/mmel_l6_exec.py` (seam +
  harness + stub, self-test 7/7), `mmel/exec_config.py` (L5, 4-family PASS),
  `mmel/route2_chain{,_multi}.c` (fence-collapse, STEP-1..5 byte-exact),
  `mmel/collective_seq.{c,h}` (W7), `csengine/libcsengine.*` (W1 sync core),
  `hpu-moe-ext/.../opbackend/build/*.so` + `opbackend/mla/build/*.so` (the islands),
  `mmel/cap_{norm,qproj,kvproj,mla,mla_paged,oproj,routed}/` (captured islands),
  `vllm-gaudi-patch/worker/hpu_model_runner.py` (seam target `:634` — the one-line wire is the
  queued §5 diff, NOT applied here), `Gaudi2_Kernel/MODERN_MOE_EXECUTION_LAYER_DESIGN.md` (§1.L6).
- Evidence cited: `ab_BASE2.txt`, `ab_TOPK4.txt`, `ab_TOPK8.txt`, `ab_KBUCKET.txt`, `ab_ALL32.txt`
  (the discriminators), `RUN_CHAIN.md` (STEP-1..6), `L6_WIREIN_DESIGN.md` (§8), `DEQUANT_KERNEL_DIG.md`
  (§7), `SINGLESTREAM_FORWARD_LEVERS.md` (§0, the now-falsified compute-cut table),
  `decisive_v2_results.txt` (host-CPU≈idle).
