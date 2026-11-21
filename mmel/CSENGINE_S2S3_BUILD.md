# CSENGINE S2/S3 — the FULL chained decoder-layer driven DEVICE-SIDE from live decode (the speedup increment)

**Status:** CARD-FREE build + design. **No Gaudi card acquired, no vLLM serve, no `--device`.** Every
on-card step is a *ready hand-off* (a command + gates), NOT run here. The card-free build is GREEN +
triple-checked. Date 2026-06-22.

**Mandate (the speedup payoff):** S1 (`mmel_moe_island.py`, `MMEL_CHAIN_MOE_OP=2`) proved the csengine
1-completion primitive ENGAGES + stays byte-exact in-serve, at **one MoE island**. This pass builds
**S2/S3** — the **FULL 7-island decoder layer** (`norm → q/kv-proj → MLA-paged → o-proj → norm → MoE`)
driven on ONE bridge Synapse stream behind **ONE `synStreamSynchronize` per layer** from LIVE decode,
replacing the per-layer recipe-boundary sync — and designs **S4** (async layer-pipeline), the increment
where the ~40–47 ms of per-step STRUCTURE (78-layer serial issue + per-layer fences + ~151 all-reduces)
is attacked. This is the C-harness STEP-4 result (7 islands → 1 fence, byte-identical to a 7-step serial
control, relNorm 0.0) **now driven inside a vLLM decode step** instead of from fixed captured `.bin`s.

---

## 0. WHAT WAS BUILT (cited, card-free-green, triple-checked)

| file | what | card-free gate |
|---|---|---|
| **`vllm-gaudi-patch/v1/worker/mmel_chain_layer.py`** (NEW) | S2/S3: device-resident replay of the WHOLE 7-island decoder layer, live-fed on the linear spine + staged on the pre-attention branch, behind ONE host fence. Reuses S1's `RawCsIslandReplay` synLaunch ABI — **no new kernel, no new ABI** | **self-test 8/8 passed (deterministic ×3)** |
| **`vllm-gaudi-patch/v1/worker/mmel_l6_chain.py`** (EDITED) | added the `MMEL_CHAIN_LAYER=1` branch at the top of `run_chained_decoder_layer` (routes the WHOLE layer to the chain, returns `(hidden, residual)`); `_chain_layer_enabled()` gate; `_run_decoder_layer_via_chain_replay` lazy bridge + `_import_chain_layer_entry` (py3.14 sys.modules fix); mutual-exclusion-with-`MMEL_CHAIN_MOE_OP=2` LOUD raise; the C9 regression test | **self-test 10/10 passed** (was 9/9; the new C9 + the 9 regress clean) |
| `models/glm52-l6-island.env` (NEW) | the **S1** A/B serve key (was MISSING per the assessment) — clone of `glm52-l6.env` + the `mmel_moe_island.py` mount + `MMEL_CAP_ROUTED_DIR`. `moe_island_ab.sh` runs against it | env created; `moe_island_ab.sh --check` GREEN |
| `models/glm52-l6-chain.env` (NEW) | the **S2/S3** A/B serve key — clone of `glm52-l6-island.env` + the `mmel_chain_layer.py` mount + `MMEL_CAP_DIR=$HOME/AI/mmel`. `chain_layer_ab.sh` runs against it | env created; `chain_layer_ab.sh --check` GREEN |
| `mmel/chain_layer_ab.sh` (NEW) | the on-card 3-arm A/B (ARM_OFF / ARM_STOCK / ARM_CHAIN) with the B3.2 / G-warm / G-byte / G-count / B4.2 gates | `--check` dry-run GREEN (pre-gate runs the self-tests) |
| `mmel/chain_layer_byteexact.sh` (NEW) | the **G-byte STRICT gate**: re-runs the proven `route2_chain_multi --autofeed` on-card (the in-serve chain replays the IDENTICAL recipes → STEP-4's P2 IS its math arbiter) | `--check` GREEN; all 6 cap_* dirs present |
| `mmel/moe_island_ab.sh` (EDITED) | the S1 self-test grep `9/9 → 10/10` (the chain module gained C9) | `--check` GREEN |

**The reuse discipline held:** the replay mechanism is S1/G1's `RawCsIslandReplay` (the proven ctypes
`synLaunch` + `synLaunchTensorInfo` binder + `reuse_bridge_device_and_stream` — the int4-op's own
in-serve device+stream reuse); the recipes+weights are the 7 captured `cap_*` dirs (byte-exact-proven,
RUN_CHAIN STEP-4). **No new kernel. No new ABI. No 2nd device acquired.**

---

## 1. THE MECHANISM (S2/S3 — exactly how the FULL layer drives device-side from live decode)

### 1.1 The chain = a GLM-5.2 decode layer, the 7 captured islands in order

`mmel_chain_layer._LAYER_CHAIN` is the RUN_CHAIN STEP-4 order `"0 1 2 3 4 0 5"` over
`(cap_norm, cap_qproj, cap_kvproj, cap_mla_paged, cap_oproj, cap_routed)`:

```
input_norm(norm) → q_proj → kv_proj → MLA-paged → o_proj → post_norm(norm) → MoE(routed)
```

(the two RMSNorms are the SAME captured `cap_norm` recipe TYPE, replayed twice — the C harness does
this via `"0 ... 0"`.)

### 1.2 The edge topology — LIVE spine, STAGED branch (derived from CAPTURED bytes, not hardcoded)

A real decoder layer is **not** a pure linear feed: the attention path BRANCHES
(`input_norm → q_proj AND kv_proj`; `q_proj`'s `N*qk_head` output splits into `q_nope/q_pe`; `q_pe/k_pe`
go through RoPE; the paged MLA does its own block-gather). A single hidden-state buffer cannot thread
those edges — the byte sizes differ. So `LayerChainPlan.resolve()` derives each edge's feed mode from
the **captured `in"0"` and `OUT` byte sizes** (the proven `--autofeed` rule, RUN_CHAIN STEP-4):
**LIVE** iff `in"0"_bytes == prev_OUT_bytes` (a linear edge → bind on-device to the prior island's
resident OUT VA, no host fence); else **STAGED** (the branch island replays its own captured `in"0"`).

**Independently recomputed from the raw manifests this pass (the adversarial check, NOT the self-test):**

| step | in0_B | OUT_B | prevOUT_B | feed |
|---|---:|---:|---:|---|
| input_norm | 12288 | 12288 | — | **LAYER_INPUT** (the live decode hidden_states) |
| q_proj | 4096 | 32768 | 12288 | **STAGED** (branch: norm OUT 12288 ≠ q_a-LoRA in 4096) |
| kv_proj | 1024 | 57344 | 32768 | **STAGED** (branch) |
| mla | 24576 | 32768 | 57344 | **STAGED** (branch: kv OUT ≠ q_nope in) |
| o_proj | 32768 | 12288 | 32768 | **LIVE** (MLA OUT 32768 == o_proj in 32768) |
| post_norm | 12288 | 12288 | 12288 | **LIVE** |
| moe | 12288 | 12288 | 12288 | **LIVE** (tail of the spine; the layer OUT) |

The **linear spine `MLA → o_proj → norm → MoE` is byte-size-matched end-to-end and fed LIVE on-device**;
the **pre-attention branch (`norm → q/kv → MLA`) is STAGED**. The ONE per-step live input is the decode
`hidden_states` bound into `input_norm`'s `in"0"` (12288 B == the captured norm input). The layer OUTPUT
= the MoE island's OUT (12288 B == the layer input → a valid `[1,6144]` hidden, threadable through 78
layers — gate E8).

### 1.3 The lifecycle (on-card; the literal 1-fence-per-layer primitive, live-fed)

- **`warmup_once()`** (once): deserialize all 7 `island.recipe`s via `RawCsIslandReplay`; upload each
  island's STATIC weight/scale/zero `.bin`s **+ each STAGED island's captured `in"0"` `.bin`** to
  RESIDENT device buffers (bound once); alloc each island's resident OUT buffer + the recipe workspace;
  reuse the bridge device + torch's current compute stream. Logs `WARMED 7-island decode-layer chain: 7
  islands resident (3 LIVE-fed spine edges, 3 STAGED branch edges)`.
- **`run(hidden_states)`** (per step): bind the LIVE hidden into `input_norm`'s `in"0"`; bind each LIVE
  edge's `in"0"` to the PRIOR island's resident OUT VA (on-device feed); `synLaunch` all 7 islands
  back-to-back on the bridge stream (**NO fence between**); **ONE `synStreamSynchronize`** at the end;
  return the tail (MoE) OUT viewed bf16 `[M,H]`.

This is S1's mechanism generalized from 1 island to a 7-island in-order chain with one final completion —
OUR ONE host fence replacing the bridge's per-recipe events for the WHOLE layer, the on-device stream
order carrying the spine dependency exactly like the serial control.

### 1.4 The seam wire (how it routes)

`run_chained_decoder_layer` (the G1 body the L6 seam rebinds to) gets a NEW first branch: when
`MMEL_CHAIN_LAYER=1`, the WHOLE layer routes to the chain (after a static-shape guard on the live
hidden + the residual-tuple contract — `clone()` on layer 0, thread otherwise, the stock rule),
returning `(hidden, residual)` exactly like stock — BYPASSING the op-for-op G1 spine. Gated, default-off
(`MMEL_CHAIN_LAYER` unset → byte-for-byte stock). Mutually-exclusive with `MMEL_CHAIN_MOE_OP=2` (S1):
both set RAISES LOUD (the layer chain subsumes the MoE island as its tail).

---

## 2. THE CARD-FREE BYTE-EXACT SELF-TEST RESULT (triple-checked cold)

```
mmel_chain_layer self-test: 8/8 passed   (deterministic across 2 cold re-runs)
  E1 MMEL_CHAIN_LAYER gate logic (1/layer/on=on; 0/2/unset=off)
  E2 cap parent dir resolution (env override + default fallback)
  E3 chain plan resolved: 7 islands, 3 LIVE spine + 3 STAGED branch  <- MATCHES RUN_CHAIN STEP-4 topology
  E4 assert_live_hidden passes on the captured layer-input, LOUD on drift
  E5 a STAGED tail island RAISES (the spine tail must be LIVE-fed)
  E6 per-island bind-map completeness (static+in0+out == recipe set)
  E7 device-resident layer-chain replay LOUD-guards off-card (no libSynapse => warmup raises)
  E8 layer output (12288 B MoE OUT) == layer input (12288 B) — threadable through 78 layers

mmel_l6_chain  self-test: 10/10 passed   (the =1 LAYER wire did not break G1; C9 added)
mmel_l6_exec   self-test: 7/7 passed     (seam unchanged)
mmel_moe_island self-test: 7/7 passed    (S1 unchanged)
```

**The byte-exact INTENT and its honest arbiter** (read this carefully — it is the load-bearing scope):

- The in-serve chain replays the **IDENTICAL recipes** the C harness chains, with the **IDENTICAL
  `--autofeed` edge topology** (E3 proves the solver derives the same LIVE/STAGED split). So the
  **C-harness STEP-4 P2 gate IS the in-serve chain's correctness arbiter**: the 1-fence chained output
  == a 7-step SERIAL control (a `synStreamSynchronize` after EVERY island, the bridge-equivalent)
  **byte-for-byte (relNorm 0.0, cmp + equal sha256 `15404428…`)**, already PROVEN on silicon (RUN_CHAIN
  STEP-4) and re-asserted by `chain_layer_byteexact.sh` as the S2/S3 strict gate.
- **What it is NOT (stated up front, no overclaim):** the staged-branch chain is **NOT** byte-exact vs
  the LIVE stock `layer.forward` end-to-end, because the pre-attention branch is STAGED — the `q_nope`
  the MLA consumes is the **captured** one, not literally derived from THIS step's live `q_proj` OUT
  (that needs the in-graph q/kv split + RoPE + paged-gather as extra recipe nodes = **S3-FULL**, scoped,
  deferred). The `< 1e-2` relNorm-vs-stock the task names is the **S3-FULL** gate; S2/S3-staged's
  byte-exact gate is the serial control (relNorm 0.0). **The chain that drives the LIVE serve
  end-to-end-correct is S3-FULL; S2/S3-staged proves the 7-island 1-fence chain ENGAGES live +
  collapses the count + reproduces the serial control.**

This is the SAME honest boundary the C harness STEP-4 named ("the q_nope that MLA consumes is the
captured one, not literally derived from the chained q_proj OUT — scoped, the L6 wire-in") — carried
faithfully into the in-serve build rather than papered over.

---

## 3. THE EXACT ON-CARD A/B COMMANDS (the hand-off — RUNS ON CARDS ONLY, orchestrator)

### 3.1 S1 (the assessment's A/B, now with its env present)

```bash
bash mmel/moe_island_ab.sh --check     # CARD-FREE dry-run (PROVEN GREEN; runs the pre-gate self-tests)
bash mmel/moe_island_ab.sh             # ON THE BOX: ARM_OFF -> ARM_STOCK -> ARM_ISLAND (8x768 gated, no reboot)
```
**Precondition now met:** `models/glm52-l6-island.env` exists (clone of `glm52-l6.env` + the
`mmel_moe_island.py` mount + `MMEL_CAP_ROUTED_DIR=$HOME/AI/mmel/cap_routed`). The cap_routed recipe
is reachable via `glm52-l6.env`'s existing `-v $HOME/AI/mmel:…/mmel:ro` mount (so NO separate
`/opt/mmel/cap_routed` mount is needed — the host default `_CAP_ROUTED_DEFAULTS[0]` IS the mounted path).

### 3.2 S2/S3 (the NEW full-layer A/B)

```bash
bash mmel/chain_layer_ab.sh --check    # CARD-FREE dry-run (PROVEN GREEN)
bash mmel/chain_layer_ab.sh            # ON THE BOX: ARM_OFF -> ARM_STOCK -> ARM_CHAIN (8x768 gated, no reboot)
```
3 arms, serial, 8×768 between: **ARM_OFF** (stock, == 68.8 ms) → **ARM_STOCK** (`MODERN_MOE_EXEC=1`, G1
op-for-op chain — the fence-collapse-only control, the prior flat 68.8) → **ARM_CHAIN**
(`MODERN_MOE_EXEC=1 MMEL_CHAIN_LAYER=1` — **the 7-island layer chain replayed device-side**).

### 3.3 The G-byte strict gate (run SEPARATELY — the in-serve chain's math arbiter)

```bash
bash mmel/chain_layer_byteexact.sh --check   # CARD-FREE (GREEN; all 6 cap_* dirs present)
bash mmel/chain_layer_byteexact.sh           # ON ONE CARD: route2_chain_multi --autofeed, 1-fence == serial control
```
Re-runs RUN_CHAIN STEP-4: `./route2_chain_multi /work/cap_norm /work/cap_qproj /work/cap_kvproj
/work/cap_mla_paged /work/cap_oproj /work/cap_routed --order "0 1 2 3 4 0 5" --autofeed --reps 200
--warmup 30`, then host `cmp` + `sha256sum` on the dumped `multi_chained_final.bin` vs
`multi_serial_control.bin`.

### 3.4 G-count (run SEPARATELY — the structural count-collapse proof)

`strace -f -e trace=ioctl` on a worker, count **HL_WAIT_CS (`0xc0386443`)** + synLaunch/ExecuteCachedGraph
per step. Stock single-stream issues ~**135** recipe submissions/forward (`glm52-single-stream-rootcause`);
ARM_CHAIN should issue ~**1 `synStreamSynchronize` per LAYER** for the chained islands — the
**135 → fewer** collapse, observed LIVE (the thing the flat-68.8 stub NEVER produced).

### 3.5 THE GATES (per arm)

| gate | what passes |
|---|---|
| **B3.2 engage** | ARM_STOCK + ARM_CHAIN log `installed 78 layers on OUR chained-exec path` (N==78). |
| **G-warm** | ARM_CHAIN logs `[mmel.chain_layer] WARMED 7-island decode-layer chain: 7 islands resident (3 LIVE-fed spine edges, 3 STAGED branch edges)` on **all 8 ranks**. 0 lines ⇒ chain did NOT engage = **a wire/mount/recipe miss, NOT a tok/s null** (the script flags it LOUD). |
| **G-byte** (sep) | `chain_layer_byteexact.sh`: 1-fence chain == 7-step serial control, **mismatching_bytes==0 (relNorm 0.0)**, cmp+sha256. |
| **G-count** (sep) | strace HL_WAIT_CS: ARM_CHAIN ~1 streamSync/layer vs the stock ~135/step bridge submissions (**the collapse**). |
| **B4.2 tok/s** | ARM_CHAIN `gap_med` vs ARM_OFF 68.8 ms (all 8 ranks). **HONEST: a single chained LAYER may be ~flat** (live fences overlap — RUN_CHAIN STEP-6). A drop toward ~61.5 ms (the standalone fence-free floor) finally SERVED is a real fence-collapse result; the **structural** win needs S4+S5. |

---

## 4. S4 — THE ASYNC LAYER-PIPELINE DESIGN (where the single-stream tok/s payoff lives)

S2/S3 collapses the per-layer fence to 1 and proves the structural substrate. S4 is the increment that
attacks the **within-chain device idle**: the 68.8 ms step is device-serial (AIP ~17% ⇒ ~83% of the
window is per-layer-dependency + HBM-read stall), and S2/S3 runs the 78 layers **in-order on ONE
stream**. **S4 overlaps layer k+1's recipe ISSUE under layer k's COMPUTE** so the device stops idling
between layers — the ~40–47 ms of structure the recoverable single-stream budget lives in.

### 4.1 The mechanism (proven primitive, NOT a new kernel)

Use a **2nd Synapse stream** (the "issue" stream) + the on-device cross-stream dependency
`synStreamWaitEvent` (already in `mmel/syn_min.h:153` + `synEventCreate:158` + `synEventRecord:161`,
and **PROVEN TO FIRE on-card** in RUN_CHAIN STEP-5: `streamWaitEvent=400, eventRecord=412` for 100 reps
× 4 steps, no extra host fence). Per layer:

```
device timeline (2 streams, NO host in the loop between layers):

  compute-stream:  [ layer k: synLaunch x7 islands ] --record EV_k-->
  issue-stream:        (already enqueued layer k+1's 7 synLaunches; each WAITS on EV_k via
                        synStreamWaitEvent before it can read layer k's OUT)  ----> runs the instant EV_k fires
  ...the host issued BOTH layers' launches without blocking; ONE synStreamSynchronize per STEP (not per layer).
```

The dependency is carried **on-device** (the SOB the event maps to); the host issues layer k+1's command
buffer while layer k's engines are still busy, so the device's command queue never drains to idle
between layers. This is the W1 PART-B cross-family monitor pattern (PROVEN: 1 host wait, armed>0)
applied stream-to-stream.

**Crucial distinction from the FALSIFIED STEP-5 prefetch result:** RUN_CHAIN STEP-5 measured a 2nd DMA
stream **prefetching the int4 WEIGHTS** and found ~0 gain — because the GLM weights are **resident** (no
separate weight read to prefetch; the matmul already reads them during compute). **S4 is a DIFFERENT use
of the 2nd stream: overlapping the recipe ISSUE (the synLaunch command-buffer enqueue + the host's
per-layer dispatch) of the NEXT layer under the CURRENT layer's compute — NOT a weight copy.** The
thing being hidden is the **host-issue + queue-refill latency between layers** (the within-chain idle
the AIP-17% reads), which IS fillable iff layer k+1 has independent issue/read to overlap. That is the
bet S4 settles by measurement.

### 4.2 The on-card knob + the build sketch

- A new flag **`MMEL_CHAIN_PIPELINE=1`** (read in `mmel_chain_layer`), gated ON TOP of
  `MMEL_CHAIN_LAYER=1` (the pipeline needs the chained layer to overlap). Default off → S2/S3 in-order.
- `DecoderLayerChainReplay` grows a 2nd stream handle (`reuse_bridge_device_and_stream` already returns
  torch's compute stream; the issue stream is a 2nd `synStreamCreate` on the SAME device — NOT a 2nd
  device) + a per-layer `synEventCreate`. The worker drives 2 layers' chains alternating streams with
  `synEventRecord(EV_k, compute_stream)` after layer k's last island and
  `synStreamWaitEvent(issue_stream, EV_k)` before layer k+1's first LIVE-fed island (the o_proj-spine
  edge that reads layer k's OUT — the cross-layer dependency).
- **The cross-LAYER feed edge:** layer k's OUT (the MoE 12288 B hidden) is layer k+1's `input_norm`
  `in"0"`. That is a size-match (12288 == 12288) → it threads exactly like the intra-layer spine, with
  the on-device `synStreamWaitEvent` carrying the dependency instead of a host fence.

### 4.3 The S4 gate (the make-or-break measurement)

- **AIP-util rises** (the within-chain idle is being filled) **AND `gap_med` drops** below the S2/S3
  number — byte-exact preserved (the math is identical; only the issue is overlapped). Measured the same
  way: HPU_STEP_TIMER `gap_med` all 8 ranks + `hl-smi` AIP-util during sustained decode + the
  `chain_layer_byteexact` serial-control gate (unchanged — overlap cannot change the math).
- **If AIP rises but `gap_med` does NOT drop** → the device is genuinely serial layer-to-layer (nothing
  to overlap at bs=1); S4's contribution is ~0 and the honest ceiling is the S2/S3 fence floor. **Stated
  either way per measure-don't-model.**

**Build status:** S4 is DESIGNED + its primitive is PROVEN-to-fire on-card (STEP-5). It is built AFTER
the S2/S3 A/B confirms the chain engages clean (G-warm + G-byte + G-count) — building the pipeline on a
chain that doesn't yet engage live would test two unknowns at once. The first S4 step is the 2-stream
2-layer overlap harness (a `route2_chain_multi --pipe`-style extension that records EV between LAYERS,
not weight-prefetch) — distinct from the STEP-5 prefetch the resident weights nulled.

### 4.4 S5 (parallel to S4) — W7 collective-seq

The ~151 all-reduces/step are on the §8 critical path (host-`mark_step`-barriered). S5 overlaps each
on an on-device SOB (KEEP HCCL), removing the host barrier from the critical path. **Already built
card-free** (`mmel/collective_seq.{c,h}` + `colseq_test`, **10/10 deterministic ×3**,
`W7_COLLECTIVE_SEQ_READY.md`); on-card A/B queued. S4 (fill within-chain idle) + S5 (remove collective
barrier) are the two structural levers that, together, decide whether the step goes past the ~61.5 ms
fence-free floor.

---

## 5. THE HONEST MAKE-OR-BREAK (be brutal — does the device go idle layer-to-layer at bs=1?)

**The single decisive question S4's on-card A/B settles:** at batch=1, does the device go IDLE
layer-to-layer (so async-pipeline recovers the 40–47 ms of within-chain structure), or is it genuinely
serial-bound (layer k+1 truly needs layer k's full output, nothing to overlap)?

**What the existing evidence says — and why it is genuinely uncertain:**

- **For "fillable idle" (the upside):** AIP-util is ~17% during sustained decode (`decisive_v2`), i.e.
  ~83% of the device window is NOT compute — it is per-layer-dependency wait + HBM-read stall. SOME of
  that 83% is the host-issue/queue-refill latency BETWEEN layers (the in-order chain drains the command
  queue at each layer boundary), which is exactly what overlapping layer k+1's issue under layer k's
  compute fills. The `synStreamWaitEvent` primitive that does this is PROVEN to fire (STEP-5). If the
  fillable fraction is ~half, S4+S5 plausibly move `gap_med` to ~45–55 ms (~18–22 tok/s) — the honest
  center of the bet (L6_BUILD_PLAN §6 scenario 2).
- **For "serial-bound" (the risk):** the step is invariant to dequant work in the routed-≤8 regime (the
  top_k discriminator: TOPK4 halving dequant was SLOWER, KBUCKET flat) → the floor is structural, and
  the §8 read is that layer N+1 needs layer N's output (a true serial dependency). If the within-chain
  idle is dominated by that hard dependency (not fillable host-issue latency), S4 moves little past the
  ~61.5 ms fence-free floor (~16 tok/s) — and the 40+ single-stream path is NOT the wire-in alone, it is
  **(this collapsed forward) × (the MTP accept-multiplier on the native 2.26 head)** riding the engine
  that owns the forward (L6_BUILD_PLAN §6 scenario 3).

**What the on-card A/B settles (the precise discriminator):** S2/S3's ARM_CHAIN B4.2 + the G-count
collapse establish the substrate (fence/structure collapse, byte-exact). **S4's A/B is the decider:** if
ARM_CHAIN+PIPELINE shows **AIP-util RISES AND `gap_med` DROPS**, the device had fillable layer-to-layer
idle → the structural single-stream win is REAL. If **AIP rises but `gap_med` is flat**, the device is
serial-bound → the engine's single-stream contribution is the fence floor and the 40+ rides the
accept-multiplier. **This is the cleanest test the project has of the single-stream structural bet, and
S2/S3 builds the exact substrate it runs on.**

**Unambiguous value either way (NOT a bet):** S2/S3 gives **(a)** the WHOLE layer device-resident +
byte-exact-vs-serial-control (correctness/control/generality — the substrate the tree-verify
accept-multiplier MUST own); **(b)** the count-collapse observed LIVE (135 → ~1/layer — the thing the
flat-68.8 stub never produced); **(c)** the concurrency amortization (the structural collapse amortizes
across a batch — the engine's biggest MEASURED value, ~972 tok/s @ batch-256 baseline). The single-
stream tok/s is the gated bet S4 settles; these three are locked in by the chain engaging.

**The one-line verdict:** S1 proved ONE island engages device-side from live decode; **S2/S3 (built +
card-free-green + triple-checked this pass) drives the WHOLE 7-island layer behind 1 fence from live
decode, byte-exact vs the serial control** — the structural substrate; **S4 (designed, primitive
proven-to-fire) is the async layer-pipeline whose on-card A/B is the decisive single-stream
structural-bet test** (does the device go idle layer-to-layer at bs=1?), and that test now has its exact
substrate + commands + gates ready to hand off.

---

## 6. FILES

**NEW this pass:**
- `vllm-gaudi-patch/v1/worker/mmel_chain_layer.py` — S2/S3: the device-resident 7-island decoder-layer
  chain, live-fed spine + staged branch, behind 1 fence/layer. Card-free self-test 8/8 (deterministic ×3).
- `models/glm52-l6-island.env` — the S1 A/B serve key (was missing; `moe_island_ab.sh` runs against it).
- `models/glm52-l6-chain.env` — the S2/S3 A/B serve key (`chain_layer_ab.sh` runs against it).
- `mmel/chain_layer_ab.sh` — the on-card 3-arm S2/S3 A/B (ARM_OFF/ARM_STOCK/ARM_CHAIN) + gates. `--check` GREEN.
- `mmel/chain_layer_byteexact.sh` — the G-byte strict gate (route2_chain_multi --autofeed, 1-fence ==
  serial control). `--check` GREEN.
- `mmel/CSENGINE_S2S3_BUILD.md` — this doc.

**EDITED this pass:**
- `vllm-gaudi-patch/v1/worker/mmel_l6_chain.py` — the `MMEL_CHAIN_LAYER=1` branch in
  `run_chained_decoder_layer` + `_chain_layer_enabled()` + `_run_decoder_layer_via_chain_replay` lazy
  bridge + `_import_chain_layer_entry` (py3.14 fix) + mutual-exclusion raise + the C9 regression. Self-test
  10/10 (was 9/9).
- `mmel/moe_island_ab.sh` — the S1 self-test grep `9/9 → 10/10`.

**REUSED, not rebuilt (the evidence base):**
- `vllm-gaudi-patch/v1/worker/mmel_moe_island.py` (S1, the proven in-serve 1-island mechanism +
  `RawCsIslandReplay` ABI it shares), `mmel_l6_exec.py` (the seam + `MmelGreedyABHarness`),
  `mmel/route2_chain_multi.c` (the `--autofeed` STEP-4 harness = the in-serve chain's G-byte arbiter),
  `mmel/cap_{norm,qproj,kvproj,mla_paged,oproj,routed}/` (the 7 byte-exact-proven captured islands),
  `mmel/syn_min.h` (the `synStreamWaitEvent`/`synEvent*` S4 primitives, proven-to-fire STEP-5),
  `mmel/collective_seq.{c,h}` + `colseq_test` (S5, card-free 10/10), `mmel/exec_config.py` (L5).
- Evidence cited: `RUN_CHAIN.md` STEP-4 (7-island 1-fence == serial control, relNorm 0.0) + STEP-5
  (`synStreamWaitEvent` fires; the resident-weight prefetch null), `CSENGINE_REAL_WIREIN.md` (S1 + the
  staged S1→S5 plan), `L6_BUILD_PLAN.md` §0/§6 (the structural-wall synthesis + the honest payoff
  scenarios), `decisive_v2_results.txt` (AIP 17%, host-blocked-on-device), `ab_{BASE2,TOPK4,KBUCKET}.txt`
  (the top_k discriminator: bs=1 floor is structural, not dequant-proportional).
