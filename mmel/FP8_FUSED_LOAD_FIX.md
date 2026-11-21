# FP8-FUSED LOAD FIX — why `HPU_MOE_FP8_FUSED=1` silently did NOT engage, and the fix

**Date:** 2026-06-22  **Agent:** CPU-only fp8-fused load-fix  **Safety:** card-free only
(no `--device`, no vLLM serve; the `.so` load was reproduced card-free inside
`vllm-gaudi:next` WITHOUT any Gaudi card).

---

## TL;DR (the 50x-prize unblock)

The fused fp8 op **`.so` was never the problem.** It builds, dlopens, and registers
`torch.ops.hpu_moe_ext_fp8.fused_expert_fp8` **perfectly** under lazy mode (proven
card-free below). The op **silently did not load on-card because its loader was NEVER
CALLED** — the dispatch gate `if _FP8_FUSED and _FP8_EXPERTS:` requires BOTH flags, and
the failing single-stream A/B set **only `HPU_MOE_FP8_FUSED=1`**, NOT its hard
prerequisite **`HPU_MOE_FP8_EXPERTS=1`**. With `_FP8_EXPERTS=False` the entire
fused-fp8 block is skipped → no `_load_fp8_fused_op()` call → no "loaded FUSED fp8 op"
banner → no `[ENGAGE-FALLBACK]` → the layer silently ran the **stock int4 all-expert
path (the ~68.8 ms / all-32 dequant fallback)**.

**Two fixes:**
1. **Config:** the on-card command must set `HPU_MOE_FP8_EXPERTS=1` ALONGSIDE
   `HPU_MOE_FP8_FUSED=1` (single-stream `glm52-b1timed.env` set NEITHER; concurrency
   `glm52-fp8routeb-timed.env` already sets BOTH correctly).
2. **Hardening (the real bug — a silent-no-op was possible):** added an **import-time
   LOUD + strict-hard-fail guard** in `moe_wna16_hpu.py` so `HPU_MOE_FP8_FUSED=1`
   WITHOUT `HPU_MOE_FP8_EXPERTS=1` can never again silently measure the int4 fallback.
   Mirrors the existing `HPU_MOE_FUSED_OP`-needs-`HPU_MOE_ROUTED_K` guard.

---

## 1. The exact cause (cited)

### Evidence A — the failing serve log set only ONE of the two required flags
`$HOME/AI/mmel/ab_FP8FUSED.txt` line 13 (the resolved compute-knob set):
```
compute knobs now: HPU_MOE_FP8_FUSED=1 HPU_MOE_FUSED_OP=1 HPU_MOE_ROUTED_K=8 MAX_EXPERTS_PER_SLICE=64 PT_HPU_LAZY_MODE=1
```
`grep -E "FP8_EXPERTS|HPU_MOE_FP8_EXPERTS" ab_FP8FUSED.txt` → **NO match.** And the result
was a flat `gap_med=68.8ms step=68.8ms fwd/s=14.53` (lines 36–74) — the all-32 int4
dequant floor. There is **no** "loaded FUSED fp8 op" banner and **no** `[ENGAGE-FALLBACK]`
anywhere in the log (the dispatch never ran).

### Evidence B — the dispatch gate requires BOTH flags
`hpu-moe-ext/hpu_moe_ext/moe_wna16_hpu.py:1950`:
```python
if _FP8_FUSED and _FP8_EXPERTS:
    fp8_fused = self._fp8_fused_moe_routed(layer, x, tid, tw_, act)   # this calls _load_fp8_fused_op
    ...
```
With `_FP8_EXPERTS = os.environ.get("HPU_MOE_FP8_EXPERTS") == "1"` (line 311) being
`False`, the block is skipped → `_fp8_fused_moe_routed` (which is the ONLY caller of
`fp8_routed_moe._load_fp8_fused_op`) is never invoked. The loader, its banner, and its
own loud fallbacks all live INSIDE that never-entered path. Same `_FP8_EXPERTS and ...`
gate in `_emit_moe_engage_manifest` (lines 909, 926) and the load-time
`process_weights_after_loading` (`if not _FP8_EXPERTS: return`, line 581).

### Evidence C — the env that drove the A/B
`$HOME/AI/models/glm52-b1timed.env` (single-stream) `MODEL_ENV` sets **neither**
`HPU_MOE_FP8_EXPERTS` nor `HPU_MOE_FP8_FUSED`. The `HPU_MOE_FP8_FUSED=1` in the log came
from the harness overlaying it via `MODEL_ENV_EXTRA` (`containers.sh:26`,
`[ -n "${MODEL_ENV_EXTRA:-}" ] && MODEL_ENV="$MODEL_ENV ${MODEL_ENV_EXTRA}"`) — but the
overlay forgot `-e HPU_MOE_FP8_EXPERTS=1`. (`glm52-fp8routeb-timed.env` for concurrency
DOES set both: `... -e HPU_MOE_FP8_EXPERTS=1 -e HPU_MOE_FP8_FUSED=1 -e HPU_MOE_FP8_FREE_INT4=0 ...`.)

### Why `HPU_MOE_FP8_EXPERTS` is the required master enable (not a typo to drop)
`HPU_MOE_FP8_EXPERTS` is the master fp8 enable. Under `HPU_MOE_FP8_FUSED` it does NOT
build the separate resident-fp8 tensors — the fused op dequants the **live int4** weights
in-graph — but it still GATES the path: it triggers `_alloc_fused_zp` (the stacked
GPTQ-sym zero-points the op `index_select`s; gate includes `_FP8_FUSED`, line 523) and the
dispatch. So `HPU_MOE_FP8_FUSED` genuinely **requires** `HPU_MOE_FP8_EXPERTS`
(documented at `moe_wna16_hpu.py:312` "requires HPU_MOE_FP8_EXPERTS=1", but never
enforced — until this fix).

**Ruled OUT** (the suspected lazy-vs-eager symbol class did NOT fire — the loader never ran):
no dlopen error, no `EagerOpBase::validate_inputs` undefined, no missing `.so`. Both
`.so`s exist and post-date their source (built Jun 22 07:34–07:35; source Jun 21 23:54).

---

## 2. The `.so` is correct — card-free LOAD + REGISTER proof

Reproduced inside `vllm-gaudi:next` with **`PT_HPU_LAZY_MODE=1` and NO `--device`**
(card-free), driving the **production loader** `fp8_routed_moe._load_fp8_fused_op`:

```
=== ENV: PT_HPU_LAZY_MODE=1  is_lazy=True ===
_load_fp8_fused_op() returned: hpu_moe_ext_fp8.fused_expert_fp8
REGISTERED torch.ops.hpu_moe_ext_fp8.fused_expert_fp8 = True
SCHEMA: hpu_moe_ext_fp8::fused_expert_fp8(Tensor x, Tensor w13_packed, Tensor w13_scale,
  Tensor w13_zp, Tensor w2_packed, Tensor w2_scale, Tensor w2_zp, Tensor router_weight,
  Tensor? w13_fp8_scale=None, Tensor? w2_fp8_scale=None) -> Tensor
second _load_fp8_fused_op() == hpu_moe_ext_fp8.fused_expert_fp8   (idempotent)
CARD-FREE LOAD+REGISTER PROOF: PASS
```
And the loader's INFO banner DOES fire when reached:
```
INFO:vllm:hpu-moe-ext: loaded FUSED fp8 op torch.ops.hpu_moe_ext_fp8.fused_expert_fp8
  from .../libmoe_fused_expert_fp8_lazy.so (in-graph int4->fp8 dequant + native fp8 MME...)
```
This is the banner that was ABSENT in `ab_FP8FUSED.txt` — its absence == the loader was
never reached, exactly as diagnosed.

**The lazy/eager split works** (the loader picks the right `.so` by `is_lazy()`):
- `libmoe_fused_expert_fp8_lazy.so` → references `habana_lazy::*` only; loads + registers
  under lazy. (`nm -C` shows `TORCH_LIBRARY_init_hpu_moe_ext_fp8`,
  `habana_lazy::fused_expert_fp8_hpu`, schema string all present.)
- `libmoe_fused_expert_fp8.so` (eager) → correctly **FAILS** to load under lazy. Raw
  `dlopen` surfaces the link-gap:
  `undefined symbol: _ZN6habana18IndexAddSharedMetaE...` (the eager-plugin class absent
  in the lazy backend). The loader's OSError guard (`moe_wna16`/`fp8_routed_moe`) classifies
  this and loud-falls-back / strict-raises.

**Card-free numeric gate (the 8e-2 fp8 correctness bar):**
`python3 tests/fp8_experts_numeric_cardfree.py` → **ALL GATES PASS (REL_TOL=0.08)**:
scale-cancel round-trip exact + bias-invariant (relNorm 0.029, GEMM drift 0.0); the
int4→bf16→fp8 path coherent (relNorm 0.070 ≤ 0.08); the int4→fp8-DIRECT 2x bug
reproduced + rejected (norm ratio 2.003x); `FP8_MAX = fnuz max (240)` confirmed.

---

## 3. The fix (the hardening — a silent no-op is no longer possible)

**File:** `hpu-moe-ext/hpu_moe_ext/moe_wna16_hpu.py` — added an **import-time guard**
right after the existing `HPU_MOE_FUSED_OP`-needs-`HPU_MOE_ROUTED_K` guard (~line 982),
mirroring it exactly:

```python
if _FP8_FUSED and not _FP8_EXPERTS:
    engage_fallback(
        "moe_wna16.import:fp8-fused-needs-fp8-experts",
        fast="HPU_MOE_FP8_FUSED fused fp8 op (torch.ops.hpu_moe_ext_fp8.fused_expert_fp8)",
        reason="HPU_MOE_FP8_EXPERTS is unset so the fused-fp8 dispatch gate "
               "(`_FP8_FUSED and _FP8_EXPERTS`) is never entered -- the op's .so is "
               "never loaded and no banner/fallback ever fires",
        slow="stock int4 all-expert mixture_of_experts (the per-step-dequant path the "
             "fp8 op was supposed to ELIMINATE -> a FALSE NULL in any fp8 A/B)",
        intended=True,
        strict_env="HPU_MOE_FP8_FUSED (also set HPU_MOE_FP8_EXPERTS=1)")

# + an analogous guard: HPU_MOE_FP8_DIRECT=1 requires HPU_MOE_FP8_FUSED=1
if _FP8_DIRECT and not _FP8_FUSED:
    engage_fallback("moe_wna16.import:fp8-direct-needs-fp8-fused", ... intended=True, ...)
```

Behavior (uses the existing `engage_manifest.engage_fallback`):
- Always: a one-shot LOUD `[ENGAGE-FALLBACK] FAST PATH ... NOT taken (...) -> running
  stock int4 ... intended=True` at import.
- `HPU_ENGINE_STRICT=1`: raises `EngineStrictError` naming **both** envs → the worker
  crashes instead of silently benchmarking int4.
- Valid config (`FP8_FUSED=1 + FP8_EXPERTS=1`): **silent, byte-identical** — no warn, no
  raise. Default serve (both off): silent.

**No `.so` rebuild and no loader/registration change were needed** — the `.so` and the
loader were already correct. The fix is purely the missing config-prerequisite guard.
The Python edit takes effect on the next container start (the serve does
`pip install --no-deps -e /opt/hpu-moe-ext`, `containers.sh:81`).

### Card-free validation of the guard
`/tmp/test_fp8_guard.py` (replicates the exact predicate + `engage_fallback` call):
```
(A) FP8_FUSED=1 alone, strict OFF -> LOUD [ENGAGE-FALLBACK] fp8-fused-needs-fp8-experts, NO raise   OK
(B) FP8_FUSED=1 alone, strict ON  -> EngineStrictError naming HPU_MOE_FP8_FUSED + HPU_MOE_FP8_EXPERTS  OK
(C) FP8_FUSED=1 + FP8_EXPERTS=1, strict ON -> NO warn, NO raise (byte-identical)                    OK
(D) FP8_DIRECT=1 without FP8_FUSED, strict ON -> RAISE                                              OK
(E) all OFF (default serve) -> silent                                                              OK
ALL FP8 GUARD TESTS PASSED
```
`engage_manifest.py` self-test: 4/4 PASS. `py_compile` of all three changed files: OK.

### What `[ENGAGE-MANIFEST]` now shows when it engages
Once `HPU_MOE_FP8_EXPERTS=1 + HPU_MOE_FP8_FUSED=1` are both set, the first-forward manifest
(`_emit_moe_engage_manifest`, lines 909/926) resolves:
```
[ENGAGE-MANIFEST rankR] MoE=FUSED-fp8-op | fp8=FUSED-2hop | bs>1=... | x_buf=resident(8,6144) | STRICT=ON
```
(`fp8=FUSED-DIRECT` if `HPU_MOE_FP8_DIRECT=1` is also set.) `fp8=FUSED-*` is the
"FUSED-ON" signal the prompt asked for. With ONLY `HPU_MOE_FP8_FUSED=1` it would show
`fp8=OFF` / `MoE=stock-int4-all-expert` — which is precisely the false-null the import
guard now also turns into a hard crash under strict.

---

## 4. Strict-mode ON-CARD commands (engage-or-crash)

Both add `HPU_ENGINE_STRICT=1 HPU_ENGAGE_MANIFEST=1`. The recipe cache auto-wipes on any
knob change (`containers.sh envknob_guard()` → `rm -rf "$RECIPE_CACHE/$key"/*`), so
"fresh cache" is automatic when the new knobs change the fingerprint. **Run on the box
(these DO use the cards — they are the on-card validation, not part of this CPU-only fix).
Engage = manifest `fp8=FUSED-*` + the "loaded FUSED fp8 op" banner + the per-step int4
dequant gone; otherwise STRICT crashes the worker.**

### (a) SINGLE-STREAM — `glm52-b1timed` (env sets NEITHER fp8 flag → overlay BOTH)
```bash
cd $HOME/AI
MODEL_ENV_EXTRA="-e HPU_MOE_FP8_EXPERTS=1 -e HPU_MOE_FP8_FUSED=1 -e HPU_MOE_FP8_FREE_INT4=0 -e HPU_ENGINE_STRICT=1 -e HPU_ENGAGE_MANIFEST=1" \
  ./mmel/ab_arm.sh glm52-b1timed FP8FUSED_STRICT
```
(`ab_arm.sh` → `containers.sh on glm52-b1timed`, which applies `MODEL_ENV_EXTRA`. Equivalent
manual: `MODEL_ENV_EXTRA="..." ./containers.sh on glm52-b1timed`.) `HPU_MOE_FP8_FREE_INT4=0`
keeps int4 resident — the fused op dequants int4 in-graph and needs it live.

Verify after start:
```bash
docker logs vllm-glm52-b1timed 2>&1 | grep -E "ENGAGE-MANIFEST|loaded FUSED fp8 op|ENGAGE-FALLBACK|ENGAGE-STRICT"
docker logs vllm-glm52-b1timed 2>&1 | grep "\[step-timer\]" | tail -6
```
- ENGAGE: `[ENGAGE-MANIFEST ...] MoE=FUSED-fp8-op | fp8=FUSED-2hop | ... | STRICT=ON` +
  `loaded FUSED fp8 op ... libmoe_fused_expert_fp8_lazy.so`.
- DISENGAGE (e.g. a forgotten flag): `EngineStrictError [ENGAGE-STRICT] ... was REQUESTED
  ... HPU_ENGINE_STRICT=1` → worker dies. No silent int4.

**Expected step:** the per-step int4 dequant on the critical path is **~20.8 ms exposed
(35.2 ms total), all-32 experts** (`DEQUANT_KERNEL_DIG.md` §"int4→bf16 dequant (TPC)
20.8 ms" / `SINGLE_STREAM_IDLE_ANALYSIS.md`). The fused fp8 op fuses that dequant into the
GEMM recipe (GC-captured/SRAM-resident, zero per-step dequant), so the **~68.8 ms step
should drop by the exposed-dequant pole toward the ~40–50 ms band** (the fp8 MME also runs
~2x). The decisive read is the `[step-timer] gap_med` no longer pinned at 68.8 ms; treat
**< ~50 ms** as engaged, **flat 68.8 ms** as the (now strict-crashing) fallback.

### (b) CONCURRENCY — `glm52-fp8routeb-timed` (env ALREADY sets both fp8 flags → only add strict/manifest)
```bash
cd $HOME/AI
MODEL_ENV_EXTRA="-e HPU_ENGINE_STRICT=1 -e HPU_ENGAGE_MANIFEST=1" \
  ./mmel/ab_arm.sh glm52-fp8routeb-timed FP8FUSEDCONC_STRICT
```
(or drive the concurrency sweep: `MODEL_ENV_EXTRA="-e HPU_ENGINE_STRICT=1 -e HPU_ENGAGE_MANIFEST=1"
./mmel/run_conc_sweep_v2.sh glm52-fp8routeb-timed`.) This env already has
`HPU_MOE_FP8_EXPERTS=1 HPU_MOE_FP8_FUSED=1 HPU_MOE_FP8_FREE_INT4=0` — strict just makes any
residual disengagement crash.

Verify: same `grep` as above on `vllm-glm52-fp8routeb-timed`. ENGAGE = manifest
`fp8=FUSED-*` + banner; the per-step dequant gone at concurrency too (the fused op replaces
the all-expert int4 dequant the stock path runs every forward at bs>1).

---

## Files
- **Fixed:** `$HOME/AI/hpu-moe-ext/hpu_moe_ext/moe_wna16_hpu.py` (import-time guard ~L982)
- Loader (unchanged, proven correct): `$HOME/AI/hpu-moe-ext/hpu_moe_ext/fp8_routed_moe.py`
  (`_load_fp8_fused_op` ~L588, banner ~L685)
- `.so` (unchanged, proven correct): `.../tpc_kernel/opbackend/build/libmoe_fused_expert_fp8_lazy.so`
  (+ eager `libmoe_fused_expert_fp8.so`); built by `tpc_kernel/opbackend/build_fp8_lazy.sh` / `build_fp8.sh`
- Card-free gate: `$HOME/AI/hpu-moe-ext/tests/fp8_experts_numeric_cardfree.py` (PASS)
- Guard test (this session): `/tmp/test_fp8_guard.py` (5/5 PASS)
- Failing serve evidence: `$HOME/AI/mmel/ab_FP8FUSED.txt`
- Envs: `$HOME/AI/models/glm52-b1timed.env` (single-stream, no fp8 flags),
  `$HOME/AI/models/glm52-fp8routeb-timed.env` (concurrency, both fp8 flags set)
- Dequant-cost citation: `$HOME/AI/mmel/DEQUANT_KERNEL_DIG.md`,
  `$HOME/AI/mmel/SINGLE_STREAM_IDLE_ANALYSIS.md`
