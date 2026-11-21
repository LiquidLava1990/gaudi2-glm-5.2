# MMEL L6 — Serve Wire-In Design (proven kernels → live vLLM decode)

**Task #11.** The integration seam that drives the engine's chained execution
from the **live vLLM decode**, behind a `MODERN_MOE_EXEC` flag — the
`apply_model_specific_patches` hook that swaps `DeepseekV2DecoderLayer.forward`
(for the GlmMoeDsa family) to call our chained-execution path, plus a byte-exact
greedy A/B harness vs the stock bridge.

- **Code:** `vllm-gaudi-patch/v1/worker/mmel_l6_exec.py` (this commit).
- **Grounds in:** `Gaudi2_Kernel/MODERN_MOE_EXECUTION_LAYER_DESIGN.md` §1.L6 /
  §5 / §6; `vllm-gaudi-patch/worker/hpu_model_runner.py:634`
  (`apply_model_specific_patches`); `_src/.../deepseek_v2.py:1084/1168`
  (`DeepseekV2DecoderLayer` + `.forward`); the **already-built** L5 adapter
  `mmel/exec_config.py` (`ExecConfig.from_hf`, `MODERN_MOE_FAMILIES`).
- **Status:** card-free scaffolding. The chained-exec body is a **clearly-stubbed
  seam** (`run_chained_decoder_layer` → raises `MMELChainNotWiredError`); it is
  wired once the on-card FED chain lands. `MODERN_MOE_EXEC` defaults **off** ⇒ the
  serve is byte-for-byte stock and the stub is unreachable in production.

---

## 1. Where this sits (the L6 picture)

```
proven on-card                          THIS TASK (L6 seam)              live serve
──────────────                          ──────────────────              ──────────
int4 fused MoE .so  (L2b) ┐
DSA indexer .so     (L2c) ├─► chained-exec FED chain ──► run_chained_decoder_layer
DSA sparse-attn .so (L2a) ┘     (lands later, on-card)        │ (STUB today)
                                                              ▼
ExecConfig.from_hf  (L5) ───────────────────────────► _mmel_decoder_forward
  mmel/exec_config.py                                         │  swaps
                                                              ▼
apply_model_specific_patches(model_runner)  ◄── mmel_l6_apply_patches(model_runner)
  hpu_model_runner.py:634                          (the hook this task writes)
                                                              │
                          runs BEFORE _maybe_wrap_in_hpu_graph (:5112)
                                                              ▼
                                  wrap_in_hpu_graph captures OUR recipe
```

The seam is **thin Python against named, stable symbols** — exactly the L6
strategy in the design (§4 risk note: "the integration layer (L6) is thin Python
against named seams"). All the heavy lifting (the device recipe) is downstream in
the FED chain; L6 only *routes* to it and *proves it equals stock*.

---

## 2. The hook (seam B: per-decoder-layer `.forward` swap)

### 2.1 Why `apply_model_specific_patches`

Confirmed by reading the runner (`hpu_model_runner.py`):

- **`:634`** `def apply_model_specific_patches(model_runner):` — the sanctioned
  per-model-type patch point. Already used for Llama4 (`patch_llama4_get_attn_scale`,
  `apply_hpu_llama4_post_load_patches`), mamba (`_init_mamba_split_weights`), and
  chunked-attn (`maybe_set_chunked_attention_layers`). It **takes `model_runner`,
  mutates `model_runner.model` in place, returns nothing** — our hook mirrors that
  shape exactly.
- **Called at `:4740` / `:5096`** during model load, **before**
  `_maybe_wrap_in_hpu_graph` (`:5112`). So a `.forward` we swap here is what
  `wrap_in_hpu_graph` captures — we own the replayed recipe, the bridge still owns
  launch/sync/HCCL (the correct division of labor; §5).
- The design notes the precedent: the existing `layer_prune_patch` already
  monkeypatches `DeepseekV2(Model|DecoderLayer).forward` at this seam, proving a
  `.forward` swap is honored (vLLM's `@support_torch_compile` wrapper sets
  `do_not_compile=True` and just calls `self.forward`).

### 2.2 The wire-in (one added block in the stock hook)

`mmel_l6_apply_patches(model_runner)` is appended to the stock hook body:

```python
def apply_model_specific_patches(model_runner):
    maybe_set_chunked_attention_layers(model_runner)
    patch_llama4_get_attn_scale(model_runner.model)
    _init_mamba_split_weights(model_runner.model)
    from vllm_gaudi.models.llama4 import (apply_hpu_llama4_post_load_patches, is_hpu_llama4_model)
    model_runner._has_heterogeneous_layers = is_hpu_llama4_model(model_runner.model)
    apply_hpu_llama4_post_load_patches(model_runner.model)
    # --- MMEL L6 wire-in (default off => no-op, stock byte-for-byte) ---
    from vllm_gaudi.v1.worker.mmel_l6_exec import mmel_l6_apply_patches
    mmel_l6_apply_patches(model_runner)
```

This one-line import+call is the **only** edit to the runner, and it is deferred
to the on-card wire step (this task ships the seam **card-free** and does not
touch `hpu_model_runner.py`). The import is local so a CPU box that lacks the
module never trips, and the call is a guaranteed no-op when the flag is off.

### 2.3 What the hook does (gating order; each path is LOUD)

`mmel_l6_apply_patches` is the decision funnel. Every bail prints its exact
reason; the default-off path is a clean no-op that never raises into a serve:

1. **flag off** (`MODERN_MOE_EXEC` unset) → return `False`. The common case.
2. **no model / no HF config** → `WARNING`, no-op.
3. **`ExecConfig.from_hf` fails** → `WARNING`, no-op (a non-modern model lands
   here; we never crash a serve because *we* couldn't classify it).
4. **family not in scope** → `INFO`, no-op. (`MODERN_MOE_EXEC_FAMILIES` can scope
   the wire-in to a subset, e.g. `glm_moe_dsa`, while families come up one-by-one.)
5. **on-card chain not wired** (`chain_is_wired()` is `False`) → **`WARNING`**,
   no-op. We refuse to install a forward that would raise at decode; the operator
   is told loudly to build the FED-chain image or unset the flag.
6. **all clear** → `install_modern_moe_exec_layer(model, exec_cfg)`, return `True`.

### 2.4 The swap (`install_modern_moe_exec_layer`)

- Walks `model.modules()`, matches `DeepseekV2DecoderLayer` **by class name** (not
  `isinstance`) so the seam is not coupled to one import path — the served class
  may be vLLM's bundled copy or our `_src` mirror; the GlmMoeDsa / DeepSeek-V3 /
  Kimi families all build this exact layer (they subclass
  `DeepseekV2ForCausalLM`).
- **Signature guard:** before swapping, asserts the stock
  `DeepseekV2DecoderLayer.forward` params are exactly
  `(positions, hidden_states, residual, llama_4_scaling)` — a vLLM bump that
  drifts the signature fails **LOUD** at wire-in (`MMELWireInError`) instead of
  silently mis-binding.
- Per layer: stash `layer._mmel_stock_forward` (for A/B + the coherence
  fallback), stash `layer._mmel_exec_cfg`, rebind `layer.forward` to
  `_mmel_decoder_forward`. **Idempotent** (already-swapped layers skipped).
- `uninstall_modern_moe_exec_layer` restores stock (tests / A/B teardown).

### 2.5 The swapped forward (`_mmel_decoder_forward`)

Signature-**exact** mirror of the stock forward
(`deepseek_v2.py:1168`):

```python
def _mmel_decoder_forward(self, positions, hidden_states, residual=None,
                          llama_4_scaling=None):
    return run_chained_decoder_layer(self, positions, hidden_states, residual,
                                     exec_cfg=self._mmel_exec_cfg,
                                     llama_4_scaling=llama_4_scaling)
```

Returns `(hidden_states, residual)` exactly like stock. It is the single point
that delegates to the chained-execution seam.

---

## 3. The chained-execution seam (the stub, and its contract)

`run_chained_decoder_layer(layer, positions, hidden_states, residual, *,
exec_cfg, llama_4_scaling=None)` is the seam the swapped forward calls. **Today
it raises `MMELChainNotWiredError`** — clearly stubbed, marked with
`run_chained_decoder_layer._mmel_stub = True` so `chain_is_wired()` can detect
its absence *without* executing any device code.

When the on-card FED chain lands, this function gets its real body. The stub
documents the contract the real body MUST honor so the swap stays
**byte-exact-capable** and the speed goal holds:

- **I/O identical to stock:** `(positions, hidden_states, residual)` in,
  `(hidden_states, residual)` out; `llama_4_scaling` threaded unchanged.
- **No host sync inside** — no `.item()`; routing top-k stays on-device (reuse
  `fused_expert_routed` route folding). This is the dispatch-collapse goal.
- **Per-bucket fixed shapes preserved** (`HPUBucketingManager`, runner `:1294`)
  and `bypass_hpu_graphs` semantics intact (`:3743`) — the recipe is captured by
  `wrap_in_hpu_graph` *after* the swap.
- **Dense vs MoE per layer** = `exec_cfg.layer_is_dense(layer.layer_idx)` (the L5
  oracle, already cross-checked against the stock decision in
  `test_exec_config.py`).
- **Composition (L3):** RMSNorm → MLA (+DSA select when `exec_cfg.has_dsa`) →
  RMSNorm → MoE/dense-MLP, built from the proven int4 expert op (L2b) + DSA
  indexer/sparse-attn `.so` (L2c/L2a).

**Flipping the stub to real needs no edit to `mmel_l6_exec.py`:** the real
implementation either deletes the `_mmel_stub` marker or sets
`MMEL_CHAIN_WIRED=1`; `chain_is_wired()` honors both, so gate (5) opens
automatically once the image carries the chain.

---

## 4. The byte-exact greedy A/B harness (`MmelGreedyABHarness`)

The project's non-negotiable correctness contract (DESIGN §1.L6: "every step
gated on a **byte-exact greedy A/B vs the stock path**"; the `HPU_MOE_FUSED_VERIFY`
pattern; the triple-check rule). The harness is the reusable engine at
decoder-layer granularity.

- **`compare_layer(layer, positions, hidden_states, residual)`** runs BOTH the
  stashed stock forward and `run_chained_decoder_layer` on **cloned** inputs (so
  the shared residual buffer can't alias), then computes an `ABResult`:
  exact **`mismatching_bytes`** on the served-dtype tensors (`view(uint8)`),
  **`rel_norm`** `= ||got-ref|| / ||ref||`, **`max_abs`**, and the verdict
  `passed = byte_exact OR rel_norm < tol` (default tol `1e-2`, matching the
  established MoE relNorm bar).
- **Coherence policy (`on_mismatch`)** — `coherent=True` (default): log **LOUD**,
  record, **return the STOCK output** so a numeric drift can't corrupt a live
  generation ("stay-coherent-on-mismatch"). `coherent=False`: raise (strict gate
  for a bring-up test).
- The numeric path imports torch **lazily** (card only); the **verdict + fallback
  logic is pure Python** and is unit-tested card-free (T6 below).

A/B summary line mirrors the existing verify logs (e.g.
`bytes=… mismatching_bytes=0 |ref|=… relNorm=0.0000e+00 maxAbs=0.0000e+00`).

---

## 5. Card-free validation (this task's gate)

`mmel_l6_exec.py` is `py_compile`-clean (no accelerator at import: torch/habana
imported lazily inside the functions that use them) and ships a `__main__`
self-test (7 checks, exit 0 = all pass), run with the CPU venv:

```
$HOME/.venvs/m3calib/bin/python \
    $HOME/AI/vllm-gaudi-patch/v1/worker/mmel_l6_exec.py
```

| # | Check | Grounds against |
|---|-------|-----------------|
| T1 | runner hook is `apply_model_specific_patches(model_runner)` **and** our hook's params are exactly `["model_runner"]` | the real `hpu_model_runner.py` text |
| T2 | `_mmel_decoder_forward` params == stock `(positions, hidden_states, residual, llama_4_scaling)` | `deepseek_v2.py` text + `STOCK_DECODER_FORWARD_PARAMS` |
| T3 | **default-off ⇒ no-op**, zero layers swapped | fake runner/model |
| T4 | flag-on but **chain-not-wired ⇒ no-op**, refuses to install | `chain_is_wired()` stub |
| T5 | install/uninstall swap correct + **idempotent**; swapped forward hits the stub (`MMELChainNotWiredError`) | fake 4-layer tree |
| T6 | A/B verdict (byte-exact / relNorm-tol / coherent-fallback / strict-raise) | pure-Python, no torch |
| T7 | design-doc **L6 section present** (tokens: `L6`, `apply_model_specific_patches`, `MODERN_MOE_EXEC`, `DeepseekV2DecoderLayer`, `byte-exact`) | `MODERN_MOE_EXECUTION_LAYER_DESIGN.md` |

This satisfies the "verify the seam matches the runner's patch-hook signature +
the design-doc L6 section" requirement **without a card**.

---

## 6. On-card wire + measure steps (QUEUED — not run here)

Run on the box, against the live GLM-5.2 serve, in order. Each is gated by the
project's triple-check rule (engage-confirm + measure + re-run/baseline).

1. **Land the FED chain** so `chain_is_wired()` flips true (delete the `_mmel_stub`
   marker or export `MMEL_CHAIN_WIRED=1` from the chain module).
2. **Add the one-line wire** to `apply_model_specific_patches`
   (`hpu_model_runner.py:634`, §2.2). Diff = exactly the local import + call.
3. **Flag-off regression (byte-for-byte):** serve GLM-5.2 with `MODERN_MOE_EXEC`
   unset; confirm the hook logs nothing / installs nothing and greedy output is
   **byte-identical** to the pre-wire baseline (capture a fixed-seed greedy
   completion before and after — must match to the token).
4. **Flag-on install smoke:** `MODERN_MOE_EXEC=1
   MODERN_MOE_EXEC_FAMILIES=glm_moe_dsa`; confirm the hook logs "N layers on OUR
   chained-exec path", N == `num_hidden_layers`, and the serve starts (warmup +
   `wrap_in_hpu_graph` capture succeed with the swapped forward).
5. **Byte-exact greedy A/B (the gate):** with the harness in `coherent=True`,
   run a held-out greedy prompt set; assert **every** layer's
   `mismatching_bytes == 0` (or `relNorm < 1e-2`) and the **final token stream
   equals stock**. Any mismatch → harness keeps stock output + logs LOUD; treat a
   non-zero fail count as a bring-up bug, not a ship.
6. **Single-stream measure:** tok/s at batch=1 vs the stock baseline (the
   dispatch-collapse payoff); record device-step ms (the host/device split from
   `glm52-single-stream-rootcause`).
7. **Throughput sanity:** tok/s @ concurrency vs baseline (must not regress).
8. **Triple-check:** re-run 3 + 5 a second time from a cold serve; baseline the
   numbers; only then mark the L6 wire-in `READY`.

---

## 7. Files

- `vllm-gaudi-patch/v1/worker/mmel_l6_exec.py` — the seam (hook, swap, stub,
  harness, self-test). **NEW, this task.**
- `mmel/L6_WIREIN_DESIGN.md` — this doc. **NEW, this task.**
- Reused, unchanged: `mmel/exec_config.py` (L5), `worker/hpu_model_runner.py`
  (the seam target — **not** edited here; the one-line wire is queued for the
  on-card step), `_src/.../deepseek_v2.py` (the swap-target signature),
  `Gaudi2_Kernel/MODERN_MOE_EXECUTION_LAYER_DESIGN.md` (§1.L6 spec).

---

## 8. ON-CARD PROFILE-FIRST VERDICT (2026-06-21): DO NOT WIRE IN for single-stream

Before flipping the stub to real (§6 step 3), the task ran the decisive PROFILE-FIRST
measurement (the MBU lesson: measure before investing). **Result: the L6 wire-in cannot
help bs=1 single-stream — the seam stays card-free / default-off / stubbed.**

**Measured (on-card, in-container `vllm-gaudi:next`, config `glm52-b1` no-MTP single-stream,
8 cards 768 MiB before+after, triple-checked):**
- **REAL served single-stream = 68.6–68.8 ms/step = 14.5 tok/s ENGINE** (step-timer n=600→1100,
  all 8 ranks identical; the prior `~16 tok/s` was a standalone-harness ×78 projection, never
  served).
- **Attribution (trustworthy host-wall timeline):** the step = host blocked in
  `ExecuteCachedGraph` (55.9 ms, 455 calls/step) waiting on REAL device-serial work (int4 MoE
  dequant+GEMM `fused_kernel_*_bf16` ~1676 calls/step + routed gather + 151 all-reduces across
  the 78-layer dependency chain). Actual host op-time is only ~3.8 ms/step.
- **The fences the FED chain deletes are OFF the critical path:** `synchronizeEvent` = 554
  calls/step but its OVERLAPPING sum (248 ms) is 3.6× the 68.8 ms wall ⇒ they overlap each
  other + the compute (the csengine "most 633 are GC-thread drained, wall-win ≪ naive" claim,
  now confirmed on the live serve). hl-smi AIP-util ~17% = device idle WITHIN its own serial
  chain (nothing to overlap at batch=1), not a host-feed gap.

**Why the wire-in is ~0 tok/s here:** `run_chained_decoder_layer` would collapse the per-layer
host fences (byte-exact, proven in `RUN_CHAIN.md` STEP-1..5). But you cannot recover wall time
from fences that already overlap. This CONVERGES with 7 prior independent on-serve mechanisms
(`glm52-single-stream-rootcause`: run-ahead / async-output / `.nosync` StepMarker-drop /
AccThread / busy-poll / launchq / SFG), **all FLAT at 68.8 ms** (unconfounded after the
-O0→-O3 bridge fix). It is exactly the design-doc §3.1 / W4.3 hedge: *count drops but tok/s
doesn't ⇒ the residual wall (device-serial 78-layer chain) is the real lever.*

**The seam remains correct + ready** as integration plumbing, and would matter for a regime
where the fences ARE serial — an eager (non-graph-captured) forward, or the **bs>1 MTP-verify**
where intra-step parallelism EXISTS to overlap (the live 40+ path). For **bs=1 single-stream it
is NOT the lever** and we do not wire it for that purpose.

### §8.1 DECISIVE RE-CONFIRMATION 2026-06-21 (the host-CPU-vs-AIP contrast — the tiebreak the trace couldn't give)

A follow-up task forced the contradiction with the idle-analysis (`SINGLE_STREAM_IDLE_ANALYSIS.md`,
which read the SAME trace and claimed the 52 ms IS recoverable host launch+fence overhead → 35–45
tok/s). The trace genuinely **cannot** decide it: the device HW window (pid 0) is on a separate
clock, flushed ~51 ms AFTER the host trace ends, with ZERO host↔device overlap (verified directly).
So I MEASURED it live (in-container `vllm-gaudi:next`, stock `glm52-b1` no-MTP, 8 cards 768 MiB
before+after, re-run/triple-checked; `mmel/decisive_singlestream_test.sh`,
`mmel/decisive_v2_hostcpu.sh`, results `mmel/decisive_*_results.txt`):

| state | AIP-util | host worker CPU (100%=1 core) | reading |
|---|---|---|---|
| server IDLE (0 requests) | 0% | **942 % (~9.4 cores)** | pure SPIN (HCCL-lazy progress + async-sched poll) |
| sustained DECODE (run 1) | 26% | 1374 % | (mis-read as "host pegged"; it's spin + decode) |
| sustained DECODE (run 2) | 17% | **805 %** | **LOWER than idle** |
| DECODE re-run (triple-check) | 19% | 945 % (med 807 ≈ idle 804) | reproduced |

**The decisive fact: DECODE host-CPU ≈/< IDLE host-CPU.** Decode adds ~0 net host CPU. If the
step were host-launch-bound (idle-analysis), a launch thread would PEG *above* idle pushing the
53 ms of `ExecuteCachedGraph`; instead host CPU does not rise. ⇒ the 53 ms `ExecuteCachedGraph` is
the host lazy thread **BLOCKED on device completion, not CPU-spinning**. The "host barely works /
3.8 ms aten" claim in the original §8 understated host CPU but the *conclusion* is confirmed and
now PROVEN by the idle-baseline subtraction (the discriminator neither prior analysis ran).

**Step-timer (all 8 ranks, n=600): gap_med 68.5–68.8 ms = 14.5–14.58 tok/s** — re-confirmed the
served number to the decimal, AND the step-timer NOW fires (the `glm52-b1.env` from `containers.sh`
lacks `HPU_STEP_TIMER`; added it via `models/glm52-b1timed.env`).

**Corroboration (independent):** AIP 17% ≈ 14.15 ms device-union ÷ 68.8 ms = 20.6% (device busy ~its
whole window; the rest is its own per-layer serial-dependency + HBM-read wait). And the standalone
FED chain with fences ALREADY deleted is 61.5 ms = 16.3 tok/s (`RUN_CHAIN.md` STEP-4) — NOT the
25–28 ms the idle-analysis predicted. Three lines converge: **device-serial, not host-fence.**

**Verdict UNCHANGED and now triple-confirmed: do NOT wire the L6 chain for bs=1 single-stream
(recovers ~0).** The L6 profile (aae7d96f) was right; the idle-analysis (a0052e88) was wrong on its
load-bearing claim. Honest single-stream lever stays **MTP parallel-verify ×accept** (device gets
the parallel work for free) + the head multiplier; CONCURRENCY (fp8 route-b) is the surer 40+.

**Honest next single-stream lever (NOT this seam):** MTP-verify (int4-bs>1, banked at 15.3
tok/s) × a higher-accept head (the multiplier: at the 137 ms MTP step, accept 5≈36 / 6≈44
tok/s) — `glm52-single-stream-rootcause` + `head_factory`. CONCURRENCY (fp8 route-b, M3 89@c50)
is the surer 40+. Full data + tables: `RUN_CHAIN.md` §STEP-6; trace at
`/mnt/data1/recipe_cache/glm52-b1/decode_prof/glm_decode.json`.
