# WHOLE-FORWARD-CAPTURE REBUILD ("Build B") — design, feasibility, first increment

**Status:** DESIGN ONLY. No live code edited. No card / docker run. Card-free reasoning,
every claim cited to file:line on this host. Written to be implemented from.

**Date:** 2026-06-24.

**One-sentence thesis:** the PROVEN byte-exact, 1-fence-per-layer static-tier chain
(`route2_chain_multi.c`, P1/P2/P3 all PASS standalone) is DEAD in-serve only because the raw
`synLaunch` runs *inside* vLLM's per-forward `wrap_in_hpu_graph` capture; Build B makes our chain
run **outside** that capture by driving the decode forward EAGERLY (`bypass_hpu_graphs=True`, a
first-class documented opt-out) so the supported route-2 chain finally executes in-serve — at the
cost of losing the bridge's HPU-graph replay for the attention path. **Feasibility verdict is
nuanced and stated bluntly in §1: the mechanism is feasible, the *net single-stream win is almost
certainly ≤0* on this hardware, and the honest reason to build it is concurrency / a future regime,
not bs=1.**

---

## 0. The exact problem, restated against the code

The capture-foreignness wall is not folklore — it is a specific branch in the bridge:

- The served model is wrapped: `self.model = _maybe_wrap_in_hpu_graph(self.model, ...)`
  (`vllm-gaudi-patch/worker/hpu_model_runner.py:4821`; the prompt's "~:5112" is the `_src`
  mirror, `_src/vllm_gaudi/v1/worker/hpu_model_runner.py:5112` — both are the same seam).
- `_maybe_wrap_in_hpu_graph` (`hpu_model_runner.py:869-872`) returns
  `htorch.hpu.wrap_in_hpu_graph(HpuModelAdapter(...), disable_tensor_cache=True)` **in lazy mode**
  (`htorch.utils.internal.is_lazy()`), else the bare `HpuModelAdapter` (eager/compile mode).
- On the **first decode**, the wrapped module hits the `cached is None` branch and runs
  `orig_fwd(*args, **kwargs)` *between* `graph.capture_begin()` and `graph.capture_end()`
  (`habana_frameworks/torch/hpu/graphs.py:697-709`, mirror on this host at
  `dsa_e2e/build_stage/opbackend/bridge/python_packages/habana_frameworks/torch/hpu/graphs.py`).
  A raw-ctypes `synLaunch(cap_*/island.recipe)` issued during capture is foreign to the capture
  engine → `synLaunch status=1` (synInvalidArgument), every rank, recipe-independent (memory
  `glm52-mmel-rebuild` 2026-06-22-PM + 2026-06-24 RE-CONFIRMED; the lazy-VA mark_step/clone fix
  did not help — it is capture-foreignness, not a VA bug).

So the proven chain (`route2_chain_multi.c`, byte-exact relNorm 0.0, P1 host_fences==1, `RUN_CHAIN.md`
STEP-1..6) can only run where there is no surrounding capture: standalone (proven) or **in an eager
decode forward**. Build B is "make the decode an eager forward we own."

---

## 1. FEASIBILITY FIRST (the make-or-break) — ranked, brutally honest

There are exactly three ways to get our raw-`synLaunch` chain to run in-serve. They map onto the
three options the task names. I rank them by feasibility × effort and state the honest ceiling.

### The single load-bearing fact that decides all three

`bypass_hpu_graphs=True` is a **documented, first-class per-call escape** in the wrapper:

> `graphs.py:676` — *"If `bypass_hpu_graphs=True` is present in kwargs the original fwd is called
> instead"*, implemented at `graphs.py:681-683`:
> ```python
> if kwargs.pop("bypass_hpu_graphs", False):
>     CachedParams.bypass_hpu_graphs += 1
>     return orig_fwd(*args, **kwargs)          # <-- NO capture, NO replay, pure eager
> ```

And it is **already wired into the live decode**: `_execute_model_generic` sets
`additional_kwargs.update({"bypass_hpu_graphs": not use_graphs})` (`hpu_model_runner.py:3535`,
`_src` mirror `:3743`) and threads it into `self.model.forward(... **additional_kwargs)`
(`hpu_model_runner.py:3551-3558`). `use_graphs` comes from `_use_graphs(attn_metadata, batch_size)`
(`hpu_model_runner.py:4933-4946`), which already returns `False` (→ `bypass_hpu_graphs=True`) when
`self.model_config.enforce_eager` is set (`:4934-4935`) or for over-threshold prefills.

**Consequence:** when a decode runs with `bypass_hpu_graphs=True`, `orig_fwd` runs OUTSIDE the
capture (`graphs.py:683` returns before `capture_begin`). A raw `synLaunch` issued there is NOT
inside a capture → the `status=1` wall is gone. This is the whole game. Everything below is about
HOW we get the decode to take that branch and what it costs.

---

### Option (a) — DRIVE THE EXISTING EAGER PATH (enforce_eager / per-bucket bypass). **RANK 1.**

**What it is.** Do NOT fork anything. Make `_use_graphs` return `False` for the *decode* buckets we
chain (so `bypass_hpu_graphs=True` is threaded automatically at `:3535`), and run our route-2
static-tier chain inside the already-installed `_mmel_decoder_forward` swap
(`mmel_l6_chain.py:run_chained_decoder_layer`, swapped in via `apply_model_specific_patches`,
`hpu_model_runner.py:4805` / `:634`). The chain's `synLaunch` now executes outside any capture.

**Feasibility: HIGH. This is the only option that needs no vllm-gaudi fork.** Two sub-variants:

- **(a1) Global `enforce_eager=True`** — flips `use_hpu_graph=False` (`hpu_model_runner.py:1313`),
  makes `_use_graphs`→False for everything (`:4934`), and makes `_maybe_wrap_in_hpu_graph` return
  the bare adapter (`:871-872`, the `is_lazy()` path still wraps but every call bypasses; in
  torch.compile mode it is never wrapped). Simplest. **Cost: ALL 78 layers run eager — the whole
  forward loses HPU-graph replay**, not just our static tier. The guide's exact caveat
  (memory `glm52-mmel-rebuild` 2026-06-22-PM: *"It can ONLY run EAGER (`bypass_hpu_graphs` =
  all-78-layers eager, slower until the chain is enormous)"*). This is real: today the decode is
  *already* device-serial at 68.8 ms/step with the graph replaying the bucketed attention; making
  the attention eager **adds host dispatch back** on the very path that the graph was hiding.

- **(a2) Surgical per-bucket bypass** — keep `enforce_eager=False` (prefill + warmup keep graphs),
  but override `_use_graphs` for the **decode M=1 buckets we chain** so only those decodes go eager.
  Mechanism: in `apply_model_specific_patches` (our hook), monkeypatch `runner._use_graphs` to
  return `False` for `(is_prompt=False, batch_size==1)` when `MMEL_WHOLEFWD=1`, else delegate to the
  stock method. This confines the eager penalty to single-stream decode (which is the only regime we
  are trying to change) and keeps prefill/concurrency on the fast graph path. **This is the
  recommended starting point.**

**Honest ceiling of (a):** the eager forward re-introduces host dispatch for attention + norms + the
projections — exactly the work the graph replay was collapsing. The static-tier chain deletes the
*per-recipe host fences* inside our tier, but the eager attention island now dispatches op-by-op on
the host with NO graph. Net could easily be **slower** than stock until the chained tier is large
enough that the deleted fences outweigh the re-added eager dispatch. Given the on-card verdict that
the fences are **already off the critical path** at bs=1 (`L6_WIREIN_DESIGN.md` §8;
`RUN_CHAIN.md` STEP-6: 554 `synchronizeEvent`/step sum to 248 ms = 3.6× the 68.8 ms wall → they
overlap), deleting them recovers ~0 while eager-attention *adds* host time. **(a) is the cheapest to
try and the most likely to net-lose at bs=1 — which is itself a decisive, cheap measurement.**

### Option (b) — CUSTOM RUNNER / OWN THE CAPTURE (replace `_maybe_wrap_in_hpu_graph`). **RANK 2.**

**What it is.** The task's "own the whole-forward capture." Two flavors:

- **(b1) A custom `HpuModelAdapter.forward`** that, for our model types + decode buckets, branches to
  a fully custom forward that drives the static tier via our chain and the attention via the stock
  bucketed submodule calls, then — critically — is STILL wrapped by `wrap_in_hpu_graph` but exposes
  the chain to the capture in a capturable form. **This does NOT work for raw `synLaunch`** (it is
  the foreign op the capture rejects), so (b1) collapses into either (a) [bypass the capture] or (c)
  [make the chain a capturable op]. The design doc already names this seam — *"(C) whole-forward —
  branch in `HpuModelAdapter.forward` (`:774/821`) to a fully custom forward (L4)"*
  (`MODERN_MOE_EXECUTION_LAYER_DESIGN.md:360`) — but note it presumes the interior is **capturable
  ops**, not raw synLaunch.

- **(b2) A genuinely custom capture engine** — replace `htorch.hpu.wrap_in_hpu_graph` with our own
  capture that records the whole forward into ONE static command buffer with on-device SOB sync
  (the csengine vision, `csengine/ARCHITECTURE.md` §3). This is the *real* Build B in its maximal
  form and the only one that could beat device-serial. **Feasibility: LOW on a supported path,
  and PARTIALLY BLOCKED by proven facts:**
  - We cannot extract/relocate the GC recipe's QMAN packets into our own CB — **route-1 is rejected
    with kernel/header proof** (`W2_SCOPE.md` §A-D: no `syn*` API returns the executable packet
    stream; submission is owned by SCAL which has no public header). So a "single static CB for the
    whole forward" cannot be built from the bridge's recipes.
  - The on-device-collective trick that would make a single-CB forward fast is **dead silicon on
    Gaudi-2**: `gaudi2_collective_wait_create_jobs` returns `-EINVAL`
    (`/usr/src/habanalabs-1.24.0-1007/.../gaudi2/gaudi2.c:12139`; memory `glm52-mmel-rebuild`
    2026-06-22-LATER). `HL_CS_FLAGS_COLLECTIVE_WAIT` is a no-op here → no in-kernel
    compute-overlapped TP=8 all-reduce.

  So (b2)'s deepest form is **not buildable with supported APIs** on this box; the achievable (b2) is
  "drive the GC recipes via `synLaunchWithExternalEvents` on OUR stream with ONE completion-group per
  step" (route-2, `W2_SCOPE.md` "What this means" §). That is exactly the `route2_chain_multi.c`
  mechanism — i.e. (b2)-realizable == (a)-with-our-own-stream, **still requiring the eager bypass**
  to escape the surrounding `wrap_in_hpu_graph`. **(b) does not buy a way around the capture that (a)
  doesn't already give for free; it only adds a vllm-gaudi worker fork.** Forking the worker
  (`_maybe_wrap_in_hpu_graph` is a module-level function, monkeypatchable WITHOUT a fork — see §3)
  is therefore **not warranted**.

**Verdict on (b): the parts that are feasible reduce to (a); the parts that would beat device-serial
(own-CB whole-forward + on-device collectives) are blocked by route-1-rejected + dead-silicon
collectives. Do NOT fork vllm-gaudi's worker for this.**

### Option (c) — MAKE THE CHAIN A CAPTURABLE OP (LazyOp / OpBackend). **RANK: this is BUILD A.**

**What it is.** Instead of raw `synLaunch`, express the static tier as a **LazyOp + OpBackend custom
op** that emits IR nodes the GC compiles and `wrap_in_hpu_graph` captures (zero synLaunch). This is
exactly how the *proven-in-serve* int4 fused-MoE kernel already works (memory
`fused-moe-kernel-validated`; `glm52-mmel-rebuild` 2026-06-22-PM: *"the int4 op runs under hpu-graph
because it's a LazyOp+OpBackend"*). The fence-collapse then happens **inside the bridge's own
capture** — no eager penalty, no capture-foreignness.

**This is NOT Build B. It is Build A.** It does not "own the decode loop"; it lets vLLM keep owning
it and slots a fatter capturable op in. **Boundary stated explicitly:** the instant the chain is a
capturable op, the surrounding `wrap_in_hpu_graph` is welcome and the eager bypass is unnecessary.
Build A subsumes most of B's *value* (§5) at a fraction of B's risk — but it requires building the
static tier as a single fused OpBackend kernel (a per-decoder-layer megakernel,
`MODERN_MOE_EXECUTION_LAYER_DESIGN.md:358` option (B)), which is real kernel work, not chain
assembly.

### Ranking summary

| option | escapes capture? | needs vllm fork? | eager penalty? | feasibility | net SS win likely |
|---|---|---|---|---|---|
| **(a2) per-bucket bypass** | yes (eager decode) | **no** (monkeypatch) | yes, decode-only | **HIGH** | **≤0 at bs=1**, plausibly >0 at bs>1 |
| (a1) enforce_eager | yes | no | yes, ALL layers | HIGH | <0 (worst) |
| (b1) custom adapter.forward | no for synLaunch → reduces to (a)/(c) | no (monkeypatch) | as (a) | MED | same as (a) |
| (b2) own-CB whole-forward | yes | yes (worker) | n/a | **LOW / partially BLOCKED** | unknown; route-1 rejected, collectives dead |
| **(c) LazyOp megakernel = Build A** | n/a (stays captured) | no | **none** | MED (kernel work) | the better bet; see §5 |

**THE FEASIBILITY VERDICT (no hand-waving):** Build B is **feasible to RUN** via (a2) with zero fork —
the eager bypass is a documented, already-wired escape. Build B is **very unlikely to WIN at bs=1**
because (i) the fences it deletes are already off the critical path on the live serve (measured
three independent ways, `L6_WIREIN_DESIGN.md` §8.1), and (ii) eager decode re-adds the host dispatch
the graph was hiding. The maximal Build B (own the capture into one CB) is **blocked by
route-1-rejected + dead Gaudi-2 collectives**. **Recommended: build the (a2) increment as a decisive
*measurement* (it is cheap and settles whether eager+chain can ever beat graph+device-serial), then
pivot the engineering effort to Build A (option c) for concurrency.**

---

## 2. ARCHITECTURE for the chosen path (a2) — the TIERED static-tail chain in an eager decode

The correct shape is already designed and card-free byte-exact-vs-stock: `CSENGINE_STATIC_CHAIN.md`.
Build B = run that shape in an **eager decode**. The non-negotiable constraint the task names is
honored by construction: **MLA + DSA stay on the stock bucketed path; only the shape-static tier is
chained.**

### 2.1 The two tiers and why the split is forced

A captured attention recipe goes stale because the KV length grows every step and vLLM compiles a
different recipe per context bucket; `hpu-dsa-ext` ships `glm_mla_decode_cache_fix` precisely because
capture freezes `slot_mapping` liveness. So:

- **Tier-DYNAMIC (stays stock, NEVER chained as a frozen recipe):** `input_norm` (fused-add, needs
  the live residual), `self_attn` = MLA + DSA paged-KV read + per-step KV write. These run as the
  stock op-for-op submodule calls inside our forward (`mmel_l6_chain.py:run_chained_decoder_layer`
  already does this: *"input_norm → self_attn[MLA+DSA, paged read, per-step KV write] → fused-add
  post_attention_layernorm — all STOCK, byte-exact, context-correct"*, `CSENGINE_STATIC_CHAIN.md`
  §1.2). They are context-dynamic; a frozen captured recipe is wrong the moment KV grows (this is
  the documented reason the all-7 chain crashed, `CSENGINE_STATIC_CHAIN.md` §0).

- **Tier-STATIC (our route-2 chain):** `o_proj`, `post_attention_layernorm` (where capturable),
  and the **MoE block** — all PURE functions of (live input, static weights), shape-stable per M=1
  decode bucket. These are `[o_proj, post_norm, MoE]` = `_SUBCHAIN_B`
  (`mmel_chain_layer.py:_SUBCHAIN_B`, `CSENGINE_STATIC_CHAIN.md` §1.1).

### 2.2 The tier hand-off (byte-exact, already proven)

The live attention output feeds the static chain's input `0` byte-for-byte. This is **already
proven card-free**: `o_proj` is a `RowParallelLinear` GEMM `out = in @ W.T`; re-running the identical
GEMM reproduces the bridge's captured `cap_oproj/out_ref.bin` (the stock o_proj's own output) to
**relNorm 1.05e-08** (`CSENGINE_STATIC_CHAIN.md` §2, test E14). The chain mechanism is the
`route2_chain_multi.c` `--autofeed` linear spine: `o_proj OUT (12288) == post_norm in0 (12288) ==
MoE in0 (12288)`, every internal edge LIVE, `SubChainBPlan._sanity()` RAISES on any non-LIVE edge
(`CSENGINE_STATIC_CHAIN.md` §1.1). P1/P2 standalone: 1 host fence, byte-identical to a serial
control (`RUN_CHAIN.md` STEP-4: 7-island full layer, 1 fence, relNorm 0.0, sha256 ×3).

### 2.3 The honest reachability boundary (do NOT overclaim)

At the **live** decoder seam, `o_proj` runs INSIDE `self_attn` (`deepseek_v2.py:570` /
`oot_mla.py:260` return the POST-o_proj output), so the reachable static tail is the **MoE block
only** (the dominant dispatch share); o_proj already ran correctly inside stock attention
(`CSENGINE_STATIC_CHAIN.md` §2.1 "Net:"). And `post_attention_layernorm` is a **2-input fused-add
rms_norm** (`deepseek_v2.py:1203`), NOT the plain single-input `cap_norm` recipe — so it stays stock
(needs the live residual). **Net reachable Build-B static tier in-serve = the MoE block**, driven by
the proven S1 island replay (`mmel_moe_island._run_routed_moe_via_island_replay`, A/B'd vs
`layer.mlp`), engaged only on the captured M=1 decode bucket. This is what `MMEL_CHAIN_STATIC`
already wires (`mmel_l6_chain.py:1185` `STATIC-ENGAGE`). **Build B does not widen the reachable tier;
it changes the EXECUTION CONTEXT (eager, capture-escaped) so the MoE-tail island replay's
`synLaunch` actually runs instead of `status=1`-ing.**

### 2.4 The MoE-routing correctness gate (the trap that killed the prior "byte-exact")

The captured `cap_routed` recipe **freezes the per-token MoE routing** (binds the experts once at
warmup) → INCORRECT for the dynamic K-of-256 MoE; its "byte-exact" was only ever vs a same-frozen
serial control (memory `glm52-mmel-rebuild` 2026-06-22-PM). Build B MUST NOT ship the frozen-routing
island as the live MoE. The correct engagement is the int4 LazyOp fused-MoE (which DOES route live
and DOES run under capture) — which means **the MoE tier, to be both correct and capturable, is
already Build A.** Build B's distinct contribution is therefore narrow: it only matters for ops that
(i) cannot yet be a LazyOp and (ii) are shape-static. Spell this out as a build gate (§4) so we do
not re-ship a frozen-routing "win."

### 2.5 Where our engine drives it (the loop we own)

In the eager decode, `_mmel_decoder_forward` (the `.forward` swap installed by
`apply_model_specific_patches`) IS the per-layer driver. Per layer it:
1. runs Tier-DYNAMIC stock (`input_norm`, `self_attn` MLA+DSA, fused-add post-norm) — op-for-op,
   context-correct, on the bridge's stream;
2. binds the live post-norm hidden into the static tier's input `0`;
3. `synLaunch`es the static-tier islands back-to-back on the **bridge's own stream**
   (`mmel_l6_chain.py:1332-1409` already implements the in-serve `synLaunch` against the bridge
   stream + `.data_ptr()` device VA), ONE `synStreamSynchronize` for the tier;
4. returns `(hidden_states, residual)` exactly like stock.

The cross-stream / on-device SOB sync (`libcsengine` W1) is only needed if we ever overlap layer
k+1's static tier under layer k's attention (S4) — out of scope for the first increment.

---

## 3. The integration point (exact file:line) + what must change

**No vllm-gaudi fork. Two monkeypatches from our existing hook + one env knob.** All installed from
`apply_model_specific_patches` (`hpu_model_runner.py:634`, called at `:4805`), the sanctioned
per-model patch seam already used by Llama4/mamba/our L6 wire-in.

1. **The `.forward` swap (already exists).** `mmel_l6_apply_patches(model_runner)` swaps
   `DeepseekV2DecoderLayer.forward` → `_mmel_decoder_forward` → `run_chained_decoder_layer`
   (`L6_WIREIN_DESIGN.md` §2; `mmel_l6_exec.py` / `mmel_l6_chain.py:802`). **Unchanged.**

2. **NEW — force the eager bypass for our decode buckets.** In our hook, when `MMEL_WHOLEFWD=1`,
   wrap `runner._use_graphs` (`hpu_model_runner.py:4933`):
   ```python
   _stock_use_graphs = model_runner._use_graphs
   def _wholefwd_use_graphs(attn_metadata, batch_size):
       if (attn_metadata is not None and not attn_metadata.is_prompt
               and batch_size == 1):           # decode M=1 only
           return False                         # → bypass_hpu_graphs=True at :3535
       return _stock_use_graphs(attn_metadata, batch_size)
   model_runner._use_graphs = _wholefwd_use_graphs
   ```
   This is the ENTIRE mechanism by which the chain escapes the capture. `:3535` already does
   `additional_kwargs.update({"bypass_hpu_graphs": not use_graphs})` and threads it to
   `self.model.forward` (`:3551-3558`); `graphs.py:681-683` then runs `orig_fwd` outside the capture.
   **It is a monkeypatch of a bound method — no fork.**

3. **OPTIONAL — coalesce the per-layer `mark_step` so the eager forward is not segmented at every
   layer.** `modify_model_layers` registers a `forward_hook` that calls `htorch.core.mark_step()`
   after each decoder layer (`hpu_model_runner.py:499-514`), driven by `VLLM_CONFIG_HIDDEN_LAYERS`
   (`:4807`). In eager mode each `mark_step` is a host-side segment boundary. Set
   `VLLM_CONFIG_HIDDEN_LAYERS=<num_hidden_layers>` (or skip the hook for our model type in our patch)
   to stop fragmenting the eager forward — exactly the lever the design doc names
   (`MODERN_MOE_EXECUTION_LAYER_DESIGN.md:284-285`). **Env-only; no code change required.**

4. **The chain wired-state gate.** `chain_is_wired()` (`mmel_l6_exec.py` §3) must be true; the in-serve
   `synLaunch` surface already lives in `mmel_l6_chain.py:1332-1409`.

**Files touched at wire time:** the one-line import+call appended to `apply_model_specific_patches`
(`L6_WIREIN_DESIGN.md` §2.2) — already designed, still card-free. The `_use_graphs` monkeypatch lands
inside `mmel_l6_apply_patches` (our module), so **`hpu_model_runner.py` itself gains exactly the one
line it was already going to gain.** Everything else is in `vllm-gaudi-patch/v1/worker/mmel_*.py`,
which are bind-mounted (`models/glm52-l6-static.env`, `CSENGINE_STATIC_CHAIN.md` §1.3).

---

## 4. FIRST buildable increment + on-card milestone

**Increment B-1: one decoder layer's MoE tier driven by our chain inside an eager M=1 decode,
byte-exact vs stock, with the WAIT_CS/step delta measured.** This is the smallest thing that proves
the capture escape works in-serve (the whole point of Build B).

### Scope (deliberately minimal)
- `MMEL_WHOLEFWD=1` installs the `_use_graphs` monkeypatch (§3.2) so M=1 decode goes eager.
- `MMEL_CHAIN_STATIC=1` engages the MoE-tail island replay (`mmel_l6_chain.py:1185`) — the SAME
  reachable tier as today, now executing because the `synLaunch` is no longer inside a capture.
- Attention (MLA+DSA), both norms, o_proj: **stock, unchanged, context-correct.**
- Prefill, warmup, concurrency (bs>1): **untouched** (the monkeypatch returns to stock `_use_graphs`).

### The on-card gates (override-proof, the box owner's bar — orchestrator runs, NOT this design)
Reuse `static_chain_ab.sh` (`CSENGINE_STATIC_CHAIN.md` §3) with one new arm:
1. **G-engage (the make-or-break for B):** with `MMEL_WHOLEFWD=1`, the first M=1 decode logs the
   island replay running **without** `synLaunch status=1` (a LOUD success breadcrumb; a `status=1`
   is a HARD fail = the escape did not work). This is the single fact Build B exists to flip.
2. **G-warm (HARD ≥8):** `[mmel.moe_island] WARMED routed-island replay` on all 8 ranks +
   `[mmel.l6_chain][STATIC-ENGAGE]`; `<8` HARD-aborts (a 0-WARMED is a FALSE FLAT).
3. **G-byte-vs-STOCK:** ARM (`MMEL_WHOLEFWD + MMEL_CHAIN_STATIC`) greedy MUST MATCH ARM_OFF
   end-to-end (attention stock; MoE tier byte-exact-A/B'd vs `layer.mlp`). Card-free arbiter = the
   E14 o_proj byte-exact proof (`CSENGINE_STATIC_CHAIN.md` §2). **AND** the routing-freeze gate
   (§2.4): assert the engaged MoE is the live-routing op, not the frozen `cap_routed` (else the
   "match" is the frozen-vs-frozen false signal).
4. **G-count (the Build-B-specific signal):** `DRM_IOCTL_HL_WAIT_CS` (0xc0386443) per step — Build B
   should DROP the MoE-tier fences (now actually deleted on-device, not status=1'd). Counted at the
   kernel ioctl boundary so no library can fake it (`CSENGINE_STATIC_CHAIN.md` §3 G-count).
5. **G-poison:** `MMEL_CHAIN_POISON=1` → greedy MUST garble (proves the DEVICE output is served, not
   a silent stock fallback).
6. **B4.2 tok/s (the honest one):** `gap_med` ARM vs ARM_OFF 68.8 ms, **on `bench/realprompt.txt`
   602-tok decode rate** (the standing directive, memory `glm52-mmel-rebuild` 2026-06-24). **EXPECT
   ≤ baseline at bs=1** (the eager attention re-adds host dispatch; the deleted fences were already
   off the critical path). A drop is the REAL result and the kill-signal for Build-B-on-single-stream.

### Definition of done for B-1
G-engage PASS (no `status=1`) + G-byte/G-poison PASS (correct + actually-served) + B4.2 number
recorded with its honest sign. **B-1 is a MEASUREMENT, not a ship:** it answers "can the proven chain
run in-serve at all (yes, via eager)?" and "does it help bs=1 (measure)?" The triple-check rule
applies (engage-confirm + measure + cold re-run/baseline).

---

## 5. Realistic ceiling, biggest risk, and whether Build A subsumes Build B

### 5.1 Achievable fence-collapse % (given attention stays bucketed)
Per layer, stock issues ~135 host-fenced recipe submissions (`glm52-single-stream-rootcause`); the
**MoE intra-expert loop + projections + norms** dominate, attention is ~1 fused `mla_decode`
dispatch (`RUN_CHAIN.md:159-160`, `CSENGINE_STATIC_CHAIN.md` §4). The reachable in-serve static tier
is the **MoE block** (§2.3). So Build B can collapse the MoE-block submissions toward 1/MoE while
attention+norms+o_proj stay stock. **Standalone, the fully-assembled 7-island layer is 1 fence vs 7,
and 0.788 ms vs 1.064 ms = 1.35×** (`RUN_CHAIN.md` STEP-4). **But on the LIVE serve the achievable
wall-clock collapse is ~0 at bs=1**, because:
- the fences are off the critical path (overlapping sum 248 ms ≫ 68.8 ms wall, `L6_WIREIN_DESIGN.md`
  §8; AIP-util ~17% = device idle in its own 78-layer serial dep chain, not host-starved);
- eager decode re-adds host dispatch for the dynamic tier that the graph was hiding.
**Honest number: fence-collapse % achievable on bs=1 single-stream ≈ the same ~10% ceiling the
fully-fence-free standalone chain already showed (61.5 ms vs 68.8 ms, `glm52-mmel-rebuild`
2026-06-22-LATER), MINUS the eager-dispatch penalty → net plausibly ≤0.** This is not pessimism; it
is the convergent on-card result of 7+ independent mechanisms all measured FLAT.

### 5.2 The biggest risk
**The eager forward is net-slower than the stock graph-replayed forward at bs=1** — i.e. Build B
*works* (escapes capture, byte-exact) but *loses* tok/s, because trading "graph-replayed bucketed
attention + off-critical-path fences" for "eager attention + deleted-but-already-overlapping fences"
moves host work onto the wall. The B-1 milestone (§4, gate 6) is designed to expose exactly this
sign, cheaply, before any further B investment. Secondary risk: the routing-freeze trap (§2.4)
producing a false byte-exact "win" — gated by G-byte's live-routing assertion.

### 5.3 Does Build A subsume most of Build B's value? — **YES, for the realistic objective.**
Build A (option c: the static tier as a LazyOp/OpBackend megakernel captured by the bridge) delivers
the **same fence/dispatch collapse INSIDE the capture** — no eager penalty, no capture-foreignness,
and it is the path that is *already proven to run in-serve* (the int4 fused-MoE LazyOp,
`fused-moe-kernel-validated`). The concurrency lever the whole rebuild actually wants — fold
route→gather→experts into a graph-internal megakernel so the data-dependent MoE `index_select` is
captured (`glm52-mmel-rebuild` 2026-06-22-LATER "the fused-layer MEGAKERNEL ... is the concurrency
build") — is **Build A, not Build B.** Build B's unique residue is narrow: ops that are shape-static
but cannot (yet) be a LazyOp, where eager execution is the only way to run our chain. On this
hardware that residue does not contain a single-stream win (§5.1) and the concurrency win lives in
Build A's capturable megakernel.

### 5.4 Recommendation
- **Build the (a2) B-1 increment as a decisive cheap MEASUREMENT** (it is ~no new code beyond the
  `_use_graphs` monkeypatch + reusing `static_chain_ab.sh`): prove the capture escape works in-serve
  (flips `status=1`→runs) and record the honest bs=1 sign. If B-1's tok/s is ≤ baseline (expected),
  **Build B is settled as not-the-single-stream-lever** and we stop, having spent almost nothing.
- **Put the engineering weight on Build A** (LazyOp static-tier megakernel) for the CONCURRENCY lane,
  and the **higher-accept MTP/EAGLE-3 head** for the single-stream lane — the two levers every
  on-card measurement converges on (`glm52-mmel-rebuild` 2026-06-24 "the only 2× path is the
  whole-forward-capture rebuild" refers to the **capturable** megakernel, i.e. Build A's interior,
  NOT raw-synLaunch Build B).
- **Keep Build B's eager-bypass as standing plumbing** for the one regime where it could pay: an
  eager bs>1 MTP-verify where intra-step parallelism EXISTS to overlap and the fences ARE serial
  (`L6_WIREIN_DESIGN.md` §8 closing). Not single-stream.

---

## 6. Citations index (every load-bearing claim)
- Capture seam: `hpu_model_runner.py:4821` (`_maybe_wrap_in_hpu_graph`), `:869-872` (def),
  `_src/.../hpu_model_runner.py:5112` (mirror = the prompt's ~:5112).
- Eager opt-out: `graphs.py:676,681-683` (bypass_hpu_graphs runs orig_fwd, no capture);
  already wired `hpu_model_runner.py:3535` + threaded `:3551-3558`; decision `_use_graphs`
  `:4933-4946`; `enforce_eager` `:1313,:4934`.
- First-decode-inside-capture (the wall): `graphs.py:697-709`.
- Patch seam: `apply_model_specific_patches` `hpu_model_runner.py:634`, called `:4805`.
- Per-layer mark_step segmentation: `modify_model_layers` `:499-514`, `VLLM_CONFIG_HIDDEN_LAYERS`
  `:4807`.
- Proven chain: `route2_chain_multi.c` (P1 `:638-674`, P2 fed/serial-control `:742-868`, P3
  `:676-710`); `RUN_CHAIN.md` STEP-4 (7-island, 1 fence, relNorm 0.0, 1.35×) + STEP-6 (live serve
  68.8 ms, fences overlap).
- Tiered shape + byte-exact-vs-stock: `CSENGINE_STATIC_CHAIN.md` §0-§4 (E14 o_proj relNorm 1.05e-8,
  MoE-block reachable, routing-freeze boundary §2.1).
- Route-1 rejected / route-2 committed: `W2_SCOPE.md` §A-G.
- csengine CS layer + on-device sync: `csengine/ARCHITECTURE.md` §1-§6; `libcsengine.h` (staged,
  mapped-CQ, SOB sync).
- L6 verdict (off-critical-path fences, do-not-wire-for-SS): `L6_WIREIN_DESIGN.md` §8/§8.1.
- Capture-foreignness + dead collectives + routing-freeze: memory `glm52-mmel-rebuild` 2026-06-22-PM,
  2026-06-22-LATER (`gaudi2.c:12139` `-EINVAL`), 2026-06-24.
- In-serve synLaunch surface (built): `mmel_l6_chain.py:1332-1409`.
- L4 design precedent (option C, keep bypass_hpu_graphs): `MODERN_MOE_EXECUTION_LAYER_DESIGN.md:257-288,
  355-367`.
