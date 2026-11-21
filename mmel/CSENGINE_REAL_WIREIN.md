# CSENGINE REAL WIRE-IN — readiness verdict, the 68.8 ms accounting, and the FIRST increment that actually engages the device-resident engine

**Status:** CARD-FREE assessment + build. **No card acquired, no vLLM serve, no `--device`.** Every
on-card step is a *ready hand-off* (a command + gates), NOT run here. Date 2026-06-22.

**Mandate (the box owner's push, paraphrased):** "we did a full rebuild — there's no way we can't
get single-stream + concurrency faster." THE GAP this doc names and starts to close: **the csengine
has NEVER actually driven a live serve step.** The L6 wire-in that measured "flat 68.8 ms" was a
byte-exact RE-COMPOSITION of the IDENTICAL stock submodules in Python — the engine's device-resident
command-buffer execution was never engaged. This doc proves that precisely, quantifies what is (and
is not) recoverable, and ships the minimal **real** wire-in that engages the proven device-resident
recipe replay from live decode, with the exact on-card A/B.

---

## 0. THE READINESS VERDICT (what truly runs device-side today vs the stub)

### 0.1 The "flat 68.8 ms" measured a STUB — confirmed by reading the code

The serve A/B (`l6_wirein_ab_SUMMARY.txt`, 2026-06-22) is unambiguous on engagement and on the null:

```
ARM_OFF  (MODERN_MOE_EXEC unset): gap_med=68.8ms  fwd/s=14.53
ARM_ON   (MODERN_MOE_EXEC=1):     gap_med=68.8ms  fwd/s=14.52   <- 78 layers ENGAGED on all 8 TP ranks
[mmel.l6][ENGAGE] ... installed 78 layers on OUR chained-exec path ...
B4.2: ARM_OFF gap_med=68.8ms | ARM_ON gap_med=68.8ms  => fences-only/structure not collapsed
```

**But ARM_ON did NOT engage the csengine.** Reading `vllm-gaudi-patch/v1/worker/mmel_l6_chain.py`
(the G1 body that the seam rebinds the stub to), the path that actually ran is:

| step in `run_chained_decoder_layer` | what it calls | device-resident? |
|---|---|---|
| input RMSNorm | `layer.input_layernorm(...)` — **stock submodule** | NO |
| attention | `layer.self_attn(...)` — **stock submodule** | NO |
| post-attn RMSNorm | `layer.post_attention_layernorm(...)` — **stock submodule** | NO |
| MoE (`MMEL_CHAIN_MOE_OP` unset) | `_run_moe_block` → `layer.mlp(hidden_states)` — **stock submodule** | NO |
| MoE (`MMEL_CHAIN_MOE_OP=1`) | `_moe_routed_via_our_op` → **RAISES** ("not bound + on-card-validated yet") | — |
| `RawCsIslandReplay` (the ACTUAL csengine mechanism) | **built as a scaffold; the forward NEVER calls it** (`mmel_l6_chain.py`: "G1's default forward does NOT call it") | — |

So the G1 forward re-issues the **identical stock submodules** with only the per-OP `mark_step`
removed. **Every per-layer `ExecuteCachedGraph` host relaunch, the in-graph all-reduces, and the
per-layer `mark_step` forward-hook all REMAIN.** The bridge re-inserts an event at every recipe
boundary regardless. That is why ARM_ON == ARM_OFF: the measurement tested "remove the per-op
mark_step inside a Python forward," which the bridge nullifies — it did **not** test the engine.

**This is exactly the project's own standing warning** (`glm52-mmel-rebuild.md`): "TEST IN THE ENGINE
HARNESS, NOT THE OLD STACK — a new engine piece tested bolted into the stock stack can null/fail
purely because the old pieces around it MASK it." The flat 68.8 ms is that masked null, not an engine
verdict.

### 0.2 The make-or-break (route-2) IS PROVEN — but only in the standalone C harness

The device-resident primitive the engine rests on **is proven on silicon**, in isolation. Hard on-disk
evidence (not just the markdown): `mmel/cap_routed/`, `cap_mla/`, `cap_qproj/kvproj/oproj/` hold the
captured `island.recipe` blobs + the bridge `out_ref.bin` oracle + the **`fed_chained_final.bin` and
`fed_serial_control.bin`** outputs that the byte-exact `cmp`/sha256 gate compared — and they are
**root-owned** (written by an in-container run, 2026-06-21 12:19–14:58). `RUN_CHAIN.md` STEP-1..5
records, with interposer-measured fence counts and equal sha256:

| proof (standalone C harness, on a free Gaudi-2, in-container) | result |
|---|---|
| **route-2 1-island** (`route2_real_island.c`): replay ONE real bridge int4-MoE recipe on OUR Synapse stream | **1 host fence/step, byte-exact** vs `out_ref` (the early `run3.log` FAIL was an empty-oracle iteration, since fixed) |
| **N-island chain** (`route2_chain.c`): N copies on ONE stream | N=2/4/8 → **1 fence** (`synStreamSynchronize=1, launches=N`), byte-identical, triple-checked |
| **multi-type** (`route2_chain_multi.c`): norm→MoE→norm | **1 fence** across the cross-type OUT→IN handoff, byte-exact |
| **FULL decoder layer**: norm→q/kv-proj→MLA(paged)→o-proj→norm→MoE = **7 islands** | **1 fence**, 1-fence chain == 7-step serial control **byte-IDENTICAL** (relNorm 0.0, equal sha256 `15404428…`) |
| **W6 number** | **0.788 ms/FED-full-layer × 78 ≈ 61.5 ms/step ≈ 16.3 tok/s** (a per-layer×78 SPINE projection, NOT served) |

**Verdict:** the engine's fence-deletion primitive (replay a real recipe on our own stream behind
ONE completion, byte-exact) is **PROVEN on silicon**. The full-layer chain (7 islands → 1 fence,
byte-identical) is **PROVEN on silicon**. **What is NOT done: connecting either to a live serve step.**

### 0.3 The supporting layers — built + their state

| layer | artifact | proven? |
|---|---|---|
| W1 sync core | `csengine/libcsengine.{c,h,a,so}` + `cs_poc` + `w1_test` — open `HL_CS` ioctl, on-device SOB/monitor/FENCE, staged→1 completion, mapped-CQ busy-poll | **on-card: PART-B 3-engine PDMA→MME→TPC chain, 1 host wait, monitors armed>0** (PART-D `cseng_staged` bug deferred — not on the load-bearing path) |
| W7 collective-seq | `mmel/collective_seq.{c,h}` + `colseq_test` — overlap the per-layer all-reduce on an on-device SOB, KEEP HCCL (the `COLLECTIVE_WAIT` flag is a verified `-EINVAL` stub on G2 → uses plain-WAIT-on-collective-SOB) | **card-free self-test 10/10 deterministic; on-card A/B queued** |
| L5 adapter | `mmel/exec_config.py` — `from_hf`, `layer_is_dense`, family/dsa/mtp | **card-free PASS, 4 real config families** |
| L6 seam | `mmel_l6_exec.py` — install/uninstall swap, signature guard, `MmelGreedyABHarness`, unconditional ENGAGE/SKIP banner | **card-free PASS 7/7** |
| islands | `hpu-moe-ext` int4 MoE `.so` + `mla/` MLA-decode `.so` + `cap_*` captured recipes | **on-card byte-exact, 5/5 families** |

**The engine half is built and (in isolation) proven. The serve half — driving any of it from a live
decode step — is the gap. The L6 wire-in that exists drives a Python re-issue of stock submodules,
not the engine.**

---

## 1. THE 68.8 ms ACCOUNTING — and the internal contradiction that matters

The project has **three** device-wall readings of the same 68.8 ms step, and they conflict. Reconciling
them is load-bearing for whether the engine can help single-stream at all.

### 1.1 The three readings (with provenance + the falsification timeline)

| reading | claim | what it rests on | status |
|---|---|---|---|
| **`SINGLE_STREAM_IDLE_ANALYSIS.md`** | ~52 ms is recoverable host launch+fence → 35–45 tok/s | the Kineto trace (471 `ExecuteCachedGraph`, ~573 fences/step) | **SELF-REFUTED at its own header** (2026-06-21): the live IDLE-vs-DECODE host-CPU contrast shows decode adds ~0 net host work → the 53 ms `ExecuteCachedGraph` is the host **blocked on device**, not CPU-spinning |
| **`DEVICE_WALL_DIG.md`** | 57.2 ms (83%) is irreducible device compute (TPC int4 dequant 35.6 ms the long pole); micro-gaps 10.8 ms (fusion ceiling); host overhead ~0 → engine recovers ~0 | a 19-layer profiler-flush window projected ×75 (907 µs/layer), AIP-17%-is-artifact argument | **its own falsifiable prediction was FALSIFIED** (see next row) |
| **`L6_BUILD_PLAN.md §0` (NEWEST, 2026-06-22)** | the bs=1 wall is **STRUCTURAL, not dequant-proportional** | the **top_k discriminator** ran on-card | **the live discriminator** |

**The decisive top_k discriminator (`ab_*.txt`, all 8 ranks, triple-checked):**

| run | dequant work | gap_med | tok/s |
|---|---|---:|---:|
| BASE2 / TOPK8 (routed-8) | 8 experts | **68.8 ms** | 14.5 |
| **TOPK4** (HALF the dequant) | 4 experts | **73.4 ms** (SLOWER!) | 13.6 |
| **KBUCKET 1:8** (routed-9, less gather) | 9 of 32 | **68.8 ms** (FLAT) | 14.5 |
| ALL32 (4× dequant) | 32 experts | **169 ms** | 5.9 |

`DEVICE_WALL_DIG.md` explicitly **predicted** KBUCKET routed-9 → ~37 ms / 26 tok/s ("if ON collapses
the step → Lever 1 is the win"). It ran the next day and landed **flat at 68.8 ms**. **Halving the
dequant (TOPK4) made the step SLOWER.** If 35.6 ms of the 68.8 ms were really TPC-dequant, cutting it
in half would cut ~17 ms — it did the opposite. **So "57.2 ms irreducible device compute via dequant"
is falsified as a single-stream lever.** The step is invariant to dequant work in the routed-≤8 regime.

### 1.2 The honest synthesis (what the 68.8 ms actually is)

Combining the *surviving* facts (the self-refutations and the discriminator remove the rest):

- **Host is NOT CPU-bound.** Live IDLE host-CPU (942%) ≥ DECODE host-CPU (805%) — decode adds ~0 net
  host work; the host thread is **blocked on device completion** in `ExecuteCachedGraph` (55.9 ms),
  not spinning on launches. (`decisive_v2_results.txt`, `SINGLE_STREAM_IDLE_ANALYSIS.md` header.)
- **Fences already OVERLAP.** 554 `synchronizeEvent`/step sum to 248 ms = 3.6× the 68.8 ms wall →
  they are off the critical path (GC-thread-drained), confirming `csengine/ARCHITECTURE.md` §0's
  "most 633 are GC-thread drained." (`STACK_COLLAPSE_MAP.md`.)
- **Step is NOT dequant-compute-proportional** in the routed-≤8 regime (the discriminator).
- **AIP reads ~17%** but that is an MME-weighted duty-cycle artifact (1-row GEMM at bs=1); it does
  NOT mean 83% host-idle. The device is busy *within its own 78-layer serial dependency chain* +
  HBM-read stalls.

**⇒ The 68.8 ms is STRUCTURAL: the 78-layer serial-dependency issue + per-layer recipe-boundary
sync + per-layer collective + the device idling *within* that serial chain (layer N+1 waits on layer
N).** This is the per-step STRUCTURE — which the engine's device-resident single-command-buffer with
on-device SOB sync is built to attack.

### 1.3 The recoverable budget — bounded honestly (do NOT overclaim)

| component of the 68.8 ms | ms | recoverable by a device-resident CB? | confidence |
|---|---:|---|---|
| irreducible device compute (real MME+TPC work, dequant-invariant in-regime) | **~14–20** (AIP-union; `RUN_CHAIN` STEP-6) | **NO** — the dequant-cut levers are dead (§1.1) | HIGH |
| **fence-collapse alone** (the per-layer recipe-boundary events) | **~7** (68.8→61.5, the served-vs-standalone delta) | **YES, but this is the MODEST part** — proven by the standalone FED chain (61.5 ms) | HIGH |
| **per-step STRUCTURE**: 78-layer serial issue + ~151 all-reduces (on the §8 critical path) + per-layer mark_step + device idle *within* the serial chain | **~40–47** (the residual: 61.5 − ~14–20 device) | **PARTIALLY — this is the bet.** How much depends on collective-overlap (W7) + async layer-pipeline filling the within-chain idle | MEDIUM, **measured-gated** |

**The load-bearing honest statement:** of the 68.8 ms, **~14–20 ms is irreducible device compute**
(and the discriminator proved you can't cut it by doing less dequant), **~7 ms is recoverable by
fence-collapse alone**, and **~40–47 ms is per-step structure** the engine *can* attack but whose
**recoverable fraction is the measured-gated unknown** — bounded below by ~0 (if the device is
genuinely serial layer-to-layer with nothing to overlap at bs=1) and plausibly ~half (if W7
collective-seq + async pipeline fill the within-chain idle).

**The crucial caveat the prior "do NOT wire in" verdict (RUN_CHAIN STEP-6) missed:** that verdict was
made on the `DEVICE_WALL_DIG`/idle-analysis readings **before** the discriminator falsified the
device-compute story, AND it scored fence-collapse-ALONE (which IS small) — it never tested the
device-resident path that collapses **structure** (fences + collective + serial-issue) together,
because that path was never wired. **The "engine recovers ~0" conclusion is itself unproven for the
engine** — every flat serve run tested bridge-level mechanisms or the G1 torch-recompose, none of
which engage the device-resident command buffer. **This is precisely why the real wire-in must be
built and measured, not argued.**

---

## 2. THE STAGED REAL-WIRE-IN PLAN (each step engages MORE of the engine, each on-card-gated)

The engine's value compounds across these stages; each is independently measurable + abortable. The
KILL-THRESHOLD is the project's: a **clean full-engine** measurement < ~1.4× on a real layer falsifies
2× → fall back to head + fp8-route-B. An in-stock isolated null (like the flat 68.8) does NOT count.

| stage | what it engages | gate | this pass |
|---|---|---|---|
| **S1. ONE real recipe device-side, live-fed** | the routed int4-MoE block replayed on the bridge stream behind 1 `synStreamSynchronize` (the csengine 1-completion primitive, live) — replacing `layer.mlp` | (G-warm) replay engages on 8 ranks; (G-coherent) byte-correct text; (G-byte) replay==`layer.mlp` & ==`out_ref.bin` relNorm 0; (G-count) MoE issues ~1 synLaunch+1 sync vs the stock bridge launches | **BUILT + card-free-gated (this pass)** — see §3 |
| **S2. FULL layer device-side, live-fed** | chain norm→attn→norm→MoE on ONE stream from live decode = the C-harness 1-fence/layer, now served. Needs the BRANCH-edge bridge (q/kv split + RoPE + paged gather as in-graph nodes — the design's scoped item; the raw byte-handoff can't cross the [1,16384]→[1,6144] split) | 1 fence/layer in the LIVE step (strace `synStreamSynchronize`); byte-exact A/B; gap_med vs 68.8 | next increment |
| **S3. 78-layer chain** | the whole forward driven from ONE device command sequence (the `RawCsIslandReplay` chained across all 78 layers, one completion/step) | recipe/WAIT_CS count ~135 → toward 1–8 (the design target); byte-exact; gap_med | after S2 |
| **S4. async layer-pipeline** | overlap layer k+1's issue under layer k's compute (2nd Synapse stream + `synStreamWaitEvent`, proven to fire in `RUN_CHAIN` STEP-5, OR libcsengine raw-CS SOB) — fills the within-chain device idle | AIP-util rises (idle filled) AND gap_med drops; byte-exact | after S3 |
| **S5. W7 collective-seq** | the ~151/step all-reduces overlapped on an on-device SOB (KEEP HCCL); removes the host-barriered collective from the critical path | byte-exact + the all-reduce no longer a host `mark_step` barrier; gap_med delta | parallel to S4 |

**S4+S5 are where the structural single-stream win (if any) lives.** S1–S3 establish correctness +
the count-collapse + the substrate; the tok/s payoff is gated on S4+S5 filling the ~40–47 ms of
structure. **Stated either way per the measure-don't-model rule.**

**Concurrency lane (orthogonal, the engine's biggest *measured* value):** the device-serial floor
amortizes across a batch (rootcause: ~972 tok/s @ batch-256). The same device-resident CB serves
bs>1 with submit-count 1/step → fence/structure collapse amortizes across the batch. That lane does
not wait on the single-stream bet.

---

## 3. THE FIRST INCREMENT BUILT THIS PASS (S1 — the first thing that ACTUALLY engages the engine)

**`vllm-gaudi-patch/v1/worker/mmel_moe_island.py`** (new) + a 1-branch wire into
`mmel_l6_chain._run_moe_block`, gated behind a **new** `MMEL_CHAIN_MOE_OP=2`.

### 3.1 What it does (the literal device-resident replay, live-fed)

The routed int4-MoE block is the ideal first island: a SINGLE-buffer recipe (no branch edge), the
dominant per-layer device cost, already captured + byte-exact-proven (`cap_routed`). Its contract
(from `cap_routed/manifest.txt`): **57 input tensors** — tensor `"0"` (12288 B = [1,6144] bf16
hidden_states, the ONLY per-step LIVE input) + **56 STATIC** int4 expert weight/scale/zero tensors —
and ONE output tensor `"57"` ([1,6144] bf16). `mmel_moe_island.MoeBlockIslandReplay`:

- **`warmup_once()`** (on-card, once): deserialize `island.recipe` via the proven
  `mmel_l6_chain.RawCsIslandReplay` (reusing its ctypes synLaunch ABI — **no new ABI**); upload the
  56 static weight `.bin`s to **resident** device buffers (bound once); alloc the resident output +
  workspace; grab the bridge's OWN device + compute stream (`reuse_bridge_device_and_stream` — you
  must NOT acquire a 2nd device, the proven int4-op mechanism).
- **`run(hidden_states)`** (per step): bind the LIVE `hidden_states.data_ptr()` as the recipe's `"0"`
  input (the ONLY per-step change), `synLaunch` on the bridge stream, **ONE `synStreamSynchronize`**,
  return the device output shaped [M,H]. **This is the csengine 1-completion primitive driven from
  live decode** — our completion replacing the bridge's per-recipe event for the MoE block, the math
  (GC int4 kernel) byte-identical.

### 3.2 Hardening (the project's no-slop / LOUD bar)

- **NO accelerator at import** — torch/habana/ctypes-libSynapse imported lazily inside on-card
  methods; the manifest parser + bind contract + shape guards are card-free unit-tested.
- **LOUD, never silent** — missing recipe/lib/weight, shape drift, ambiguous live-input, or an
  incomplete bind-map all RAISE with the exact fix. A wrong weight-bind crashes a bring-up gate; the
  seam's `MmelGreedyABHarness` coherent wrapper keeps the live serve safe (falls back to stock on a
  numeric mismatch — a drift can't corrupt a generation).
- **Static-shape** — the recipe replays at the captured [M,H]; a live tensor whose geometry would
  re-fire it is REFUSED (the `synStatus 26` guard).
- **REUSE, not rebuild** — replay mechanism = `RawCsIslandReplay` (already built); recipe+weights =
  `cap_routed` (already byte-exact-proven). No new kernel, no new ABI.
- **A self-test caught a real bug:** the OUT tensor `57` has no input `.bin` (the recipe computes it;
  the oracle is `out_ref.bin`). The first existence-check wrongly required `57.bin`; fixed to require
  only IN_FILE bins + the `out_ref.bin` oracle. (D3 green after the fix.)
- **A py3.14 path-import hazard fixed:** the sibling path-import of a dataclass module derefs `None`
  in the frozen `@dataclass` machinery unless the module is registered in `sys.modules` before exec;
  fixed in both `_import_island_entry` and `_import_chain_symbols`.

### 3.3 Card-free validation (this pass, triple-checked cold)

```
py_compile OK (mmel_l6_exec.py + mmel_l6_chain.py + mmel_moe_island.py)
mmel_moe_island self-test: 7/7 passed   (D1 gate / D2 dir / D3 real-manifest parse / D4 shape guard /
                                          D5 ambiguous-input RAISES / D6 bind completeness / D7 off-card LOUD)
mmel_l6_chain  self-test: 9/9 passed    (regression — the =2 wire did not break G1)
mmel_l6_exec   self-test: 7/7 passed    (seam unchanged)
```
Adversarial checks pass: the `=2` branch is positioned after the route_fold static guard and BEFORE
both the `=1` op-swap and the `=0` stock fallback; `=2` does NOT hard-require the routed torch `.so`
(it drives the recipe, not the op); route_fold passes for GLM's real (256, 8) geometry so it won't
false-block. The `=2` island entry imports cleanly by package AND by path.

### 3.4 THE EXACT ON-CARD A/B (the hand-off — `mmel/moe_island_ab.sh`, RUNS ON CARDS ONLY)

```bash
# CARD-FREE dry-run (safe anywhere; runs the pre-gate = both self-tests):
bash mmel/moe_island_ab.sh --check       # PROVEN GREEN this pass

# ON THE BOX (orchestrator only; ONE card-acquiring container at a time, 8x768 gated, no reboot):
bash mmel/moe_island_ab.sh
```

Three arms, serial, 8×768 between: **ARM_OFF** (stock, == 68.8 ms) → **ARM_STOCK**
(`MODERN_MOE_EXEC=1`, MoE via stock submodule — the fence-collapse-only control, the prior 68.8) →
**ARM_ISLAND** (`MODERN_MOE_EXEC=1 MMEL_CHAIN_MOE_OP=2` — **the routed-MoE replayed device-side**).

**Gates:** (G-warm) ARM_ISLAND log shows `[mmel.moe_island] WARMED routed-island replay: ... 56 static
weights resident ... 1 synLaunch + 1 synStreamSynchronize/step` on all 8 ranks (else replay did NOT
engage = a **wire/mount/recipe miss, NOT a tok/s null** — the script flags it LOUD); (G-coherent)
ARM_ISLAND greedy text == ARM_OFF to the token; (G-byte, run separately) `MmelGreedyABHarness`
routed-MoE replay == `layer.mlp` mismatching_bytes==0, AND replay == `cap_routed/out_ref.bin` relNorm
0; (G-count, run separately) `strace -e trace=ioctl` HL_WAIT_CS (`0xc0386443`) + synLaunch/
ExecuteCachedGraph per step — ISLAND MoE ~1 synLaunch+1 streamSync vs the stock submodule's bridge
launches (the count-collapse proof); (B4.2) ARM_ISLAND gap_med vs 68.8 ms.

**Precondition (the orchestrator must add):** `models/glm52-l6-island.env` = a clone of
`glm52-l6.env` with TWO mounts — `mmel_moe_island.py` → the in-container
`vllm_gaudi.v1.worker` package, and `mmel/cap_routed` → `/opt/mmel/cap_routed`, plus
`-e MMEL_CAP_ROUTED_DIR=/opt/mmel/cap_routed`. Without them, `=2` RAISES at the first MoE step (LOUD;
the coherent wrapper keeps the serve up) and ARM_ISLAND fails G-warm (correctly: not engaged).

---

## 4. THE HONEST MAKE-OR-BREAK (be brutal)

**What S1 WILL prove (the mechanism make-or-break for the SERVE):**
1. **(G-byte) Correctness** — that a real GLM decode recipe replayed on OUR own stream from LIVE
   decode is byte-identical to the stock submodule. This is the load-bearing unknown that separates
   "proven in the C harness with fixed inputs" from "works in the serve with live tensors." If it
   passes, the device-resident path is correct end-to-end in-serve for the first time.
2. **(G-count) Count-collapse** — that the MoE block issues 1 synLaunch + 1 stream-sync instead of
   the bridge's per-recipe launches. This is the engine's primitive, observed live.

**What S1 will likely NOT prove (and we say so up front):** a single-island device-resident replay
will **probably not cut the single-stream step** (~flat 68.8 ms), because on the live serve the
per-recipe fences already OVERLAP (§1.2) and the step is device-serial-bound. **The tok/s win, if it
exists, is at S4+S5** (async pipeline + collective-seq filling the ~40–47 ms of within-chain
structure) on top of the S2/S3 chained forward — NOT a single island. **Do not read a flat ARM_ISLAND
tok/s as a failure of the engine; read it as the expected single-island result, with the mechanism +
correctness + count now PROVEN in-serve (which the flat-68.8 stub never were).**

**The real make-or-break for the 40+ claim** (the deepest honest statement): it is **S4+S5**, and it
is genuinely uncertain. Either the device has fillable within-chain idle at bs=1 (layer k+1 has
independent issue/read to overlap layer k's compute) — then async+collective-seq move gap_med
materially below 61.5 ms and the structural single-stream win is real; OR the device is truly serial
layer-to-layer with nothing to overlap at bs=1 — then the engine's single-stream contribution is the
~7 ms fence floor (~16 tok/s) and **the 40+ single-stream path is the accept-multiplier (MTP parallel
tree-verify) riding this collapsed forward, not the wire-in alone.** The engine still owns
unambiguous value either way: **(a)** correctness/control/generality (one device-resident layer, 4
families); **(b)** **concurrency** (the structural collapse amortizes across a batch — the biggest
measured value); **(c)** it is the **substrate the accept-multiplier requires** (tree-verify must own
the forward). S1 is step 1 of making any of that real instead of a Python re-issue of stock.

**The one-line verdict:** the rebuild is real and its core primitive is silicon-proven — but it had
**never driven a serve step**; the "flat 68.8" that seeded the doubt measured a stub, not the engine;
S1 (built + card-free-gated this pass) is the first increment that actually engages the device-
resident execution from live decode, and the staged S2→S5 path is where the structural single-stream
bet is settled by measurement.

---

## 5. FILES

**NEW this pass:**
- `vllm-gaudi-patch/v1/worker/mmel_moe_island.py` — S1: device-resident routed-MoE recipe replay,
  live-fed (the FIRST real engagement of the csengine from a serve step). Card-free self-test 7/7.
- `mmel/moe_island_ab.sh` — the exact on-card 3-arm A/B hand-off (ARM_OFF/ARM_STOCK/ARM_ISLAND) with
  the G-warm/G-coherent/G-byte/G-count/B4.2 gates. `--check` dry-run PROVEN GREEN.
- `mmel/CSENGINE_REAL_WIREIN.md` — this assessment.

**EDITED this pass:**
- `vllm-gaudi-patch/v1/worker/mmel_l6_chain.py` — added the `MMEL_CHAIN_MOE_OP=2` branch in
  `_run_moe_block` → `_run_routed_moe_via_island_replay` (lazy bridge to the island module);
  `_moe_island_replay_enabled()` gate; py3.14 path-import `sys.modules` fix. Regression: 9/9 still green.

**MAPPED, not rebuilt (the evidence base):**
- `MMEL_BUILD_STATUS.md`, `csengine/ARCHITECTURE.md` (the W0–W7 plan + the airtight CS-layer
  feasibility), `csengine/libcsengine.{c,h}` + `cs_poc` + `w1_test` (W1 on-card), `RUN_CHAIN.md`
  (STEP-1..6, the route-2 + chaining on-card proofs + the STEP-6 "do NOT wire in" verdict made on
  the pre-discriminator readings), `mmel/cap_*` (the captured byte-exact islands),
  `mmel/route2_chain{,_multi}.c` (the standalone harness proofs), `mmel/collective_seq.{c,h}` +
  `colseq_test` (W7), `mmel/exec_config.py` (L5), `mmel_l6_exec.py` (seam + A/B harness).
- Evidence cited: `l6_wirein_ab_SUMMARY.txt` / `ab_L6ON.txt` / `ab_L6OFF.txt` (the flat-68.8 stub
  null), `ab_BASE2/TOPK4/TOPK8/KBUCKET/ALL32.txt` (the top_k discriminator), `DEVICE_WALL_DIG.md`
  (the falsified 57.2 ms device-bound reading), `SINGLE_STREAM_IDLE_ANALYSIS.md` (the self-refuted
  52 ms reading), `STACK_COLLAPSE_MAP.md` (the fence-overlap), `decisive_v2_results.txt` (the live
  host-CPU-vs-AIP contrast), `L6_BUILD_PLAN.md §0` (the structural-wall synthesis).
