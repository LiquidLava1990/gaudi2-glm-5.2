# ENGAGE HARDENING — kill the silent-fallback class

**Date:** 2026-06-22  **Agent:** CPU-only audit + hardening (no cards, no serve, no docker --device).
**Directive:** "make sure everything in the engine and design actually engages, and fix it if it
doesn't — make loud fails for everything that can fail."

We have been repeatedly burned by SILENT FALLBACKS measured as the fast path → false conclusions,
hours of circling. This change makes **every** fast-path-vs-fallback decision OBSERVABLE (a one-shot
LOUD `[ENGAGE-FALLBACK]` log), adds an **opt-in STRICT mode** (`HPU_ENGINE_STRICT=1`) that converts an
*unintended* fallback into a hard worker crash, and prints a one-block **ENGAGE-MANIFEST** of the TRUE
resolved fast-path state (default ON) so a human/test sees engagement at a glance.

**Default behavior is byte-identical** (strict OFF → only the added log lines change; manifest is pure
output). All 7 files `py_compile` clean and the 37 existing card-free self-tests still pass.

---

## 0. New shared module

`hpu-moe-ext/hpu_moe_ext/engage_manifest.py` — tiny, dependency-free, **CPU-importable** (no torch /
habana at import). Owns the two env gates and three primitives:

| symbol | what |
|---|---|
| `engage_fallback(site, fast, reason, slow, *, intended, strict_env)` | one-shot-per-`site` LOUD `[ENGAGE-FALLBACK]` WARNING; **raises `EngineStrictError` iff `HPU_ENGINE_STRICT` set AND `intended=True`** |
| `emit_manifest(rank, fields, *, once_key)` | one-shot-per-(rank,key) `[ENGAGE-MANIFEST rankR]` block of resolved state (default ON; `HPU_ENGAGE_MANIFEST=0` silences) |
| `strict_enabled()` / `manifest_enabled()` | the two gates |

`intended` is the load-bearing arg: **True** = the user explicitly asked for this fast path (its flag
is set) so the fallback is *unintended* (strict raises); **False** = a legitimate delegation
(prefill→stock, genuinely-ineligible op, flag deliberately off) → the **allowlist** that prevents
strict from false-failing.

The engine-chain files (`vllm_gaudi.v1.worker.*`) reach this module across packages via `_engage()` —
a dual-path resolver (installed pkg → `/opt/hpu-moe-ext` in-container → host tree), degrading to an
inert log-only shim (strict disabled) if not found, so the serve never *hard-depends* on the diagnostic.

---

## 1. FALLBACK AUDIT TABLE (every fast-path-vs-fallback decision; SILENT? = before this change)

### MoE — `hpu-moe-ext/hpu_moe_ext/moe_wna16_hpu.py`

| # | file:line (site) | FAST path | FALLBACK path | was SILENT? | now: `intended` |
|---|---|---|---|---|---|
| 1 | `apply_monolithic` ~L1968 routed gate `(not _fp8_layer) and _routed_ok and gptq_sym` | routed/fused gather (K≤_ROUTED_K) | all-expert op (dequant ALL E) when `T*top_k>K` or `_ROUTED_K=0` | **YES** (no log; the all-32-not-8 trap) | manifest field `MoE=` + `bs>1=` show the resolved route; the AWQ/non-silu sub-causes log at source (#3,#5,#7) |
| 2 | `import` ~L893 `_FUSED_OP and _ROUTED_K<=0` | `HPU_MOE_FUSED_OP` routed fused op | stock all-expert (the routed gate never admits → the fused op NEVER runs) | warned, **no strict** | **True** (`HPU_MOE_FUSED_OP`) |
| 3 | `_fused_moe_routed` ~L1633 `w13z is None` | `HPU_MOE_FUSED_OP` fused op | stock `_routed_moe` | **YES** (bare `return None`) | **False** (AWQ genuinely ineligible) |
| 4 | `_fused_moe_routed` ~L1636 `act != "silu"` | fused op | stock `_routed_moe` | **YES** | **False** (non-silu ineligible) |
| 5 | `_fused_moe_routed` ~L1667 stacked-zp absent | persistent `_alloc_fused_zp` leaf | in-forward `.contiguous()` zp (multi-bucket FATAL @ 2nd bucket) | warned, **no strict** | **True** (`HPU_MOE_FUSED_OP`) — regression |
| 6 | `_fp8_fused_moe_routed` ~L1720 `w13z/w2z None` | `HPU_MOE_FP8_FUSED` fused fp8 op | stock int4 op (int4 live) | **YES** | **False** (AWQ) |
| 7 | `_fp8_fused_moe_routed` ~L1722 `act != "silu"` | fused fp8 op | stock int4 op | **YES** | **False** (non-silu) |
| 8 | `_fp8_fused_moe_routed` ~L1736 stacked-zp absent | `_alloc_fused_zp` leaf | in-forward zp (multi-bucket-unsafe) | warned, **no strict** | **True** (`HPU_MOE_FP8_FUSED`) — regression |
| 9 | `_fused_monolithic` ~L1805 `w13z is None` | `HPU_MOE_FUSED_MONOLITHIC` op | stock all-expert | **YES** | **False** (AWQ) |
| 10 | `_fused_monolithic` ~L1808 `act != "silu"` | monolithic op | stock all-expert | **YES** | **False** (non-silu) |
| — | `apply_monolithic` ~L1942 `_FP8_FUSED` returns None → int4 | (dispatch fall-through) | — | logged at source (#6/#7 + `.so` in fp8 loader) | — |
| — | `_FUSED_VERIFY`/`_ROUTED_VERIFY`/`_FUSED_MONOLITHIC_VERIFY` mismatch → return stock | verify A/B | stock (stay-coherent) | already LOUD (`[*-verify] MISMATCH`) | left as-is (a real numeric mismatch, distinct class) |

> NOTE the dispatch-level "K clamps E=32" all-expert path (#1) is *correctness-required* at `T*top_k>K`
> — it is not itself a bug, but it WAS invisible. The manifest's `MoE=` and `bs>1=` fields now make the
> resolved route (routed-8 vs all-32, and the bs>1 admission/KBUCKET) visible per rank.

### Fused-op loader — `hpu-moe-ext/hpu_moe_ext/fused_expert_routed.py`

| # | site | FAST | FALLBACK | was SILENT? | `intended` |
|---|---|---|---|---|---|
| 11 | `_load_single_recipe_op` `.so` missing | single-recipe capture-safe op | per-expert **in-graph-clone loop** (multi-bucket FATAL under lazy) | warned, **no strict** | **True** (`HPU_MOE_FUSED_OP`) |
| 12 | `_load_single_recipe_op` op not registered | same | same | **YES** (bare `return None`) | **True** |
| 13 | `fused_moe_routed` x_buf absent **under capture** | persistent static-input x_buf | in-forward clone/raw-view (2nd-bucket FATAL) | warned, **no strict** | **True** iff `HPU_MOE_FUSED_X_BUFFER!=0`; **False** if `=0` (deliberate bisect) |
| 14 | `_load_batched_op` `.so` missing | `HPU_MOE_FUSED_BATCHED` (K*14→16 launches) | SEQUENTIAL op (correct, slower) | warned, **no strict** | **True** (`HPU_MOE_FUSED_BATCHED`) |
| 15 | `_load_batched_op` op not registered | same | same | **YES** | **True** |

### fp8 loader — `hpu-moe-ext/hpu_moe_ext/fp8_routed_moe.py`

| # | site | FAST | FALLBACK | was SILENT? | `intended` |
|---|---|---|---|---|---|
| 16 | `_load_fp8_fused_op` `.so` missing | `HPU_MOE_FP8_FUSED` fused fp8 op | int4 path (**FALSE NULL** in fp8 A/B) | warned, **no strict** | **True** (`HPU_MOE_FP8_FUSED`) |
| 17 | `_load_fp8_fused_op` OSError (wrong-frontend `.so` for mode) | same | int4 (FALSE NULL) | error-logged, **no strict** | **True** |
| 18 | `_load_fp8_fused_op` loaded but op not registered | same | int4 (FALSE NULL) | warned, **no strict** | **True** |
| — | `fp8_fused_moe` `act!="silu"` / `op is None` returns None | — | caller falls back | covered upstream (#6/#7) / at #16-18 | not double-logged |

### Engine chain — `vllm-gaudi-patch/v1/worker/mmel_l6_chain.py`

| # | site | FAST | FALLBACK | was SILENT? | `intended` |
|---|---|---|---|---|---|
| 19 | `run_chained_decoder_layer` `MMEL_CHAIN_LAYER=1` covered-bucket | 7-island device chain | G1 spine (prefill/non-M=1) | INFO breadcrumb only | **manifest** `engine-chain=LAYER-7island(ENGAGED…)` on engage |
| 20 | …same, **DELEGATE** path | (engage) | G1 spine | INFO only | **False** for routine non-M=1; **True** only if the capture plan is **UNDECIDABLE** (`_captured_plan_undecidable()` → the 0-WARMED false-flat) |
| 21 | `_run_moe_block` `MMEL_CHAIN_STATIC=1` covered | device MoE-island tail | stock `layer.mlp` | INFO only | **manifest** `engine-chain=STATIC-tail(ENGAGED…)` on engage |
| 22 | …same, **DELEGATE** path | (engage) | stock `layer.mlp` | INFO only | **False** routine non-M=1; **True** only if plan UNDECIDABLE (0-WARMED guard) |
| 23 | `_run_moe_block` `MMEL_CHAIN_MOE_OP=2` (S1 island) | device island replay | — (always engages) | — | **manifest** `engine-chain=MoE-island(S1…)` |
| — | `_run_moe_block` baseline (`MMEL_CHAIN_MOE_OP` unset) → `layer.mlp` | — | stock (documented baseline) | by design | left as-is (`intended=False` baseline) |
| — | `_moe_routed_via_our_op` (`MMEL_CHAIN_MOE_OP=1`) | int4 op-swap | **raises `MMELChainError`** (unbound) | already LOUD (hard raise) | left as-is |
| — | `_ensure_ops_loaded` routed `.so` missing under `MMEL_CHAIN_MOE_OP=1` | routed op | **raises `MMELOpMissingError`** | already LOUD | left as-is |
| — | `_run_decoder_layer_via_chain_replay` / island bridge: chain module not importable | device chain | **raises `MMELChainError`** | already LOUD | left as-is |

> The engine chain's per-forward DELEGATE is a *legitimate* route (prefill→stock is the explicit
> 2026-06-22 0-WARMED fix). The dangerous case is "the chain engages on ZERO forwards for the whole run"
> — that is the false-flat, and it is caught by the UNDECIDABLE-plan strict guard (#20/#22), which fires
> intended=True **only** when the capture plan can never resolve, never on a routine prefill.

### DSA (sparse-attn indexer vs dense)
Not reachable in these 6 files — the DSA indexer/dense gate lives in the hpu-dsa-ext / MLA path, not in
the MoE/attention files in scope. The MoE manifest carries no DSA field by default; the engine-chain
manifest's `StaticShape` already computes `index_topk_pad`/`kk` (the captured DSA static-shape fixes)
and a future DSA wire-in can add a `DSA=sparse|dense` field via the same `emit_manifest` once it is
reachable here. **No silent DSA fallback was found in these files.**

---

## 2. ENGAGE-MANIFEST design + where it prints

Two manifests, each one-shot per `(rank, once_key)`:

**MoE manifest** (`once_key="moe"`) — `moe_wna16_hpu._emit_moe_engage_manifest(layer, T)`, called at the
TOP of the **first** `apply_monolithic` forward (per rank). Resolves the SAME predicates the dispatch
uses, from THIS layer's **load-time** attributes (`_fp8_w13`, `_hpu_routed_w13_zp`, `_hpu_fused_x_buf`,
`_hpu_local_experts`) + the module flags — so it is ground truth, not env intent. Fields:

```
[ENGAGE-MANIFEST rank0] MoE=ROUTED-FUSED-op(K=8) | fp8=OFF | bs>1=all-expert(T>1 -> K clamps E=32) | x_buf=resident(8, 6144) | STRICT=off
```
- `MoE=` ∈ {`ROUTED-FUSED-op(K)`, `ROUTED-gather(K)`, `FUSED-fp8-op[(int4 live)]`,
  `fp8-resident-allexpert(K clamps E=N)`, `FUSED-MONOLITHIC-op`, `stock-int4-all-expert`,
  `stock-int4 (AWQ -> … ineligible)`}
- `fp8=` ∈ {`FUSED-DIRECT`, `FUSED-2hop`, `resident-allexpert`, `OFF`}
- `bs>1=` ∈ {`admitted(KBUCKET 1:8,2:8,4:16)`, `admitted(conservative K=min(E,T*top_k))`,
  `all-expert(T>1 -> K clamps E=N)`} — the KBUCKET / MTP-verify lever, resolved
- `x_buf=` ∈ {`resident[shape]`, `in-forward-clone (NOT multi-bucket-safe)`, `n/a (no fused op)`}
- `STRICT=` ∈ {`ON`, `off`}

**Engine-chain manifest** (`once_key="engine-chain"`) — emitted at the ENGAGE/DELEGATE breadcrumb in
`mmel_l6_chain` (sites #19-23). One line stating which engine path drove (or why it can't):
```
[ENGAGE-MANIFEST rank0] engine-chain=STATIC-tail(ENGAGED M=1 decode, attn on stock) | STRICT=off
```
or, on the 0-WARMED regression:
```
[ENGAGE-MANIFEST rank0] engine-chain=STATIC-tail(REQUESTED but plan UNDECIDABLE -> delegating ALL forwards to stock) | STRICT=ON ...
```

`rank` = `layer.ep_rank` (MoE) / `layer.layer_idx` (chain). Default ON; `HPU_ENGAGE_MANIFEST=0` silences.

---

## 3. STRICT-mode raises added (cited) — `HPU_ENGINE_STRICT=1`

Each `engage_fallback(..., intended=True)` becomes a hard `EngineStrictError` under strict. The full set
(the UNINTENDED fallbacks — the user asked for the fast path but it didn't engage):

| site (id above) | env enforced | raises when |
|---|---|---|
| `moe_wna16.import:fused-op-needs-routed-k` (#2) | `HPU_MOE_FUSED_OP` | `HPU_MOE_FUSED_OP=1` but `HPU_MOE_ROUTED_K` unset/0 |
| `moe_wna16._fused_moe_routed:zp-in-forward` (#5) | `HPU_MOE_FUSED_OP` | persistent stacked-zp leaf absent at decode (load-time alloc didn't run) |
| `moe_wna16._fp8_fused_moe_routed:zp-in-forward` (#8) | `HPU_MOE_FP8_FUSED` | same, fp8 path |
| `fused_expert_routed._load_single_recipe_op:so-missing` / `:no-register` (#11/#12) | `HPU_MOE_FUSED_OP` | the capture-safe single-recipe `.so` is absent/unregistered (→ multi-bucket-FATAL loop) |
| `fused_expert_routed.fused_moe:x-buf-absent-under-capture` (#13) | `HPU_MOE_FUSED_X_BUFFER` | x_buf absent under capture **and** `HPU_MOE_FUSED_X_BUFFER!=0` |
| `fused_expert_routed._load_batched_op:so-missing` / `:no-register` (#14/#15) | `HPU_MOE_FUSED_BATCHED` | batched `.so` absent/unregistered |
| `fp8_routed._load_fp8_fused_op:so-missing` / `:so-linkgap` / `:no-register` (#16/#17/#18) | `HPU_MOE_FP8_FUSED` | the fused-fp8 `.so` is absent / wrong-frontend / unregistered (the FALSE-NULL class) |
| `mmel_l6_chain._run_moe_block:static-plan-undecidable` (#22) | `MMEL_CHAIN_STATIC` | the capture plan can NEVER resolve (0-WARMED false-flat) |
| `mmel_l6_chain.run_chained_decoder_layer:layer-plan-undecidable` (#20) | `MMEL_CHAIN_LAYER` | same, all-7 chain |

Pre-existing hard raises kept as-is (already LOUD, distinct class): `_load_fused_op` `.so`-missing
(`RuntimeError`), `_moe_routed_via_our_op` unbound, `_ensure_ops_loaded` routed-`.so`-missing under
op-swap, the `*-verify` mismatch (returns stock + LOUD), the FP8/FREE_INT4 layout `RuntimeError`s.

---

## 4. ALLOWLIST of legitimate delegations (`intended=False` → never strict-raises)

These are genuine "X not applicable here" / deliberate-off, NOT "user wanted X but got fallback":

1. **AWQ per-expert zp** ineligibility for every fused/routed/monolithic/fp8 op (#3, #6, #9 + the
   `_fp8_fused_moe_routed` AWQ) — the ops are GPTQ-symmetric only; AWQ genuinely cannot use them.
2. **non-silu activation** ineligibility (#4, #7, #10) — the fused graphs hard-code `silu(gate)*up`.
3. **`HPU_MOE_FUSED_X_BUFFER=0`** (#13) — a deliberate bisect toggle disabling the buffer.
4. **Engine-chain per-forward prefill / non-M=1 DELEGATE** (#20, #22 routine case) — the explicit
   0-WARMED fix; a *decidable* plan simply isn't this bucket. Only the UNDECIDABLE plan is intended=True.
5. **Baseline `MMEL_CHAIN_MOE_OP` unset → `layer.mlp`** — the documented byte-exact A/B baseline.
6. The correctness-required **`T*top_k>K` → all-expert** dispatch (#1) — not a fallback bug, made
   visible via the manifest rather than raised.

This split is unit-tested (`engage_manifest` T3): strict + intended=True raises naming the env; strict +
intended=False does NOT raise; strict-off never raises.

---

## 5. py_compile + self-test results

```
ALL 7 py_compile OK   (engage_manifest, moe_wna16_hpu, fused_expert_routed, fp8_routed_moe,
                       mmel_l6_chain, mmel_chain_layer, mmel_moe_island)
engage_manifest self-test : 4/4 passed
mmel_moe_island self-test : 7/7 passed
mmel_chain_layer self-test: 15/15 passed
mmel_l6_chain self-test   : 11/11 passed   (= 37 pre-existing self-tests still green)
```
Run env: `$HOME/.venvs/m3calib/bin/python` (Python 3.14.4), CPU-only, no card touched.
(`__pycache__` is root-owned in the image tree → compile with `PYTHONPYCACHEPREFIX=/tmp/mmel_pycache`.)

End-to-end strict behavior verified through the engine bridge: `HPU_ENGINE_STRICT=1` →
intended=True raises `EngineStrictError` (names the env); intended=False does NOT raise; strict-off
only logs. Manifest verified to emit one block per rank, render resolved fields, and silence under
`HPU_ENGAGE_MANIFEST=0`. The `_engage()` bridge resolves the real shared module from the host path
(and the inert shim path is exercised by the missing-module case).

**Default-off byte-identical:** with `HPU_ENGINE_STRICT` unset and `HPU_ENGAGE_MANIFEST` at its default,
NO control flow changes vs before — the only delta is the added one-shot log lines (the manifest block +
any `[ENGAGE-FALLBACK]` that fires). The strict raises are reached ONLY when the env is set.

---

## 6. USAGE — trustworthy A/Bs (run with strict + read the manifest)

**For EVERY A/B, set `HPU_ENGINE_STRICT=1`** so a non-engaging fast path CRASHES instead of silently
slow-pathing (the false-flat that caused the circling):

```bash
# serve env (models/*.env): add to the run you are A/B-ing the fast path on
HPU_ENGINE_STRICT=1          # an UNINTENDED fast-path fallback HARD-FAILS the worker
HPU_ENGAGE_MANIFEST=1        # (default ON) print the resolved-state banner per rank
```

**Confirm engagement — grep the manifest** (one block per TP rank at first forward):
```bash
grep -E "\[ENGAGE-MANIFEST rank[0-9]+\]" <serve.log>
# e.g.  [ENGAGE-MANIFEST rank0] MoE=ROUTED-FUSED-op(K=8) | fp8=OFF | bs>1=all-expert(...) | x_buf=resident(8, 6144) | STRICT=ON
#       [ENGAGE-MANIFEST rank0] engine-chain=STATIC-tail(ENGAGED M=1 decode, attn on stock) | STRICT=ON
```
If the `MoE=` field is `stock-int4-all-expert` when you expected `ROUTED-FUSED-op`, the fast path is NOT
engaged — and with `HPU_ENGINE_STRICT=1` the worker would already have crashed at the cause.

**Catch a non-engaging fast path — grep the fallback log** (fires once per site per rank):
```bash
grep -E "\[ENGAGE-FALLBACK\]" <serve.log>
# [ENGAGE-FALLBACK] FAST PATH HPU_MOE_FP8_FUSED fused fp8 op (.so) NOT taken (library not found ...) -> running int4 path ... intended=True  -- HPU_ENGINE_STRICT=1: RAISING ...
```

**Diagnose the 0-WARMED engine-chain false-flat** — a manifest line
`engine-chain=...(REQUESTED but plan UNDECIDABLE -> delegating ALL forwards ...)` (and, under strict, a
crash) means the capture plan can't resolve → the chain never engages → re-capture / fix `MMEL_CAP_DIR`.

**To allow a known fallback** (e.g. you intentionally run the int4 path while the fp8 `.so` is building):
unset `HPU_ENGINE_STRICT` — the fallback then only logs (one-shot) and the serve runs. The manifest
still shows the real route, so the A/B is still honest, just not enforced.
