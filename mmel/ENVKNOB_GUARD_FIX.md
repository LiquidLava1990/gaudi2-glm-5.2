# ENV-KNOB Fingerprint Guard — closing the recipe-cache stale-replay across ENV-ONLY changes

Date: 2026-06-22  (CPU/code-only fix; NO cards, NO vLLM serve, NO `docker --device`. Files + bash only.)

## TL;DR — THE override the box owner suspected

`serve.sh` / `containers.sh` launch with HPU recipe-cache **validation OFF**:
`PT_HPU_RECIPE_CACHE_CONFIG=/recipe_cache/<key>,false,8192` (the `,false,` = no re-validate, for
fast warm restarts). The cache is keyed **by model only**. The compute-selecting env knobs
(`HPU_MOE_FUSED_OP`, `HPU_MOE_ROUTED_K/_KBUCKET/_BSGT1`, `HPU_MOE_FP8_EXPERTS/_FUSED/_DIRECT/_FREE_INT4`,
`HPU_MOE_FUSED_X_BUFFER`/`_X_BUF_T`, `HPU_LAYER_FUSE`, `HPU_AR_NO_MARKSTEP`, `MODERN_MOE_EXEC`,
`MMEL_*`, `PT_HPU_LAZY_MODE`, `num_experts_per_tok` via `--hf-overrides`) are read at **module import**
into globals that decide **which graph is captured**.

The pre-existing **STALE-RECIPE GUARD** (`find -newer`) wipes the cache only when a `.py`/`.so` is
newer than the cached recipe. It does **NOT** wipe when an **env var changes between serves**. So
flipping a knob against a warm cache **REPLAYS THE OLD GRAPH** → identical step time → the change
**silently never takes effect**. Every env-only A/B run against a warm cache was contaminated; the
fp8 / routed-K / top-k levers in particular were measured as "flat" when in fact they never ran.

**This fix adds an orthogonal ENV-KNOB FINGERPRINT guard that wipes the cache when (and only when)
the compute-selecting knob set changes.** It composes cleanly with the existing file-based guard.

## The gap (precise)

| guard | fires on | misses |
|---|---|---|
| file-based STALE-RECIPE GUARD (already present, extended by a prior agent) | a watched `.py`/`.so` newer than the newest cached recipe | an **env-only** knob flip — no file changed, so `find -newer` is empty → stale graph replays |

The recipe cache is keyed by `<key>` with validation off, so any serve of that key whose knobs
differ from the warm cache's knobs replays the wrong graph. Nothing was watching the *env*.

## The fingerprint design

Defined once in **`common.env`** (sourced by BOTH serve paths; functions are inert until called) as
two functions, then called once in each serve path. Single source of truth → zero parity drift
between the two load-bearing scripts.

1. **`envknob_fingerprint <MODEL_ENV> <VLLM_ARGS>`** — prints the sorted `KEY=VAL` list of exactly
   the compute-selecting knobs THIS serve passes:
   - greps whitelisted `-e KEY=VAL` tokens out of the **resolved** `MODEL_ENV` (i.e. AFTER
     `MODEL_ENV_EXTRA` is appended — so sweep-injected knobs are captured), and
   - pulls the `num_experts_per_tok` integer out of the **resolved** `VLLM_ARGS`' `--hf-overrides`
     JSON (AFTER `VLLM_ARGS_OVERRIDE` — so the top-k A/B is captured).
   - `set -e` safe: every `grep` is `|| true` inside a subshell, terminated by `sort -u`.
2. **`envknob_guard <cache_dir> <label> <MODEL_ENV> <VLLM_ARGS>`** — hashes the fingerprint
   (`sha256sum | cut -c1-16`), compares to a **sentinel** dotfile `<cache_dir>/.envknobs_hash`:
   - sentinel **missing/empty** (first-ever serve) → write it, **NO wipe** (a fresh cache has nothing
     stale): `ENV-KNOB GUARD: first compute-knob fingerprint for <key> = <hash> (recorded; no wipe)`.
   - sentinel **differs** → LOUD log + wipe the recipe files (preserving the sentinel) + rewrite it:
     `ENV-KNOB CHANGE detected for <key> -> wiping stale recipes (was <old> now <new>)` followed by
     `  compute knobs now: <the sorted KEY=VAL list>`.
   - sentinel **matches** → keep the warm cache (silent).
   - `set -e` safe; no-ops cleanly if `<cache_dir>` doesn't exist.

### Why it's scoped (a benign env diff must NOT cold-wipe)
The whitelist contains **only knobs that change the captured graph**. **Deliberately EXCLUDED**
(so flipping them keeps the warm cache): `HPU_STEP_TIMER*`, `HPU_PROFILE_*`, `HPU_*_DUMP*`,
`*_GRAFT`/`*_REPACK*` paths, `VLLM_*_TIMEOUT*`, `VLLM_SKIP_WARMUP`, log toggles, PIDs/timestamps.
A knob being **absent** vs **present** is itself part of the hash (flip ON adds a line, flip OFF
removes it), so 0→1 and 1→absent both trip the wipe.

### Composition with the file-based guard (no double-wipe, no masking)
- The sentinel is a **dotfile** → it survives the file-guard's `rm -rf <dir>/*` (default glob skips
  dotfiles) AND the env-guard wipes with `find ... ! -name '.envknobs_hash' -exec rm -rf {} +`.
  Both guards only ever remove **non-dotfile recipes**; neither destroys the other's state.
- **Masking fix (regression I had to close):** the env-guard rewrites the sentinel every serve, so
  the sentinel would be the *newest* file in the cache dir. The file-guard's `cache_ref`/`cref`
  (`find ... -printf '%T@ %p' | sort -rn | head`) would then point at the sentinel and could **miss
  a real source edit** (a `.so` older than the sentinel but newer than the recipes). Fixed by adding
  `! -name '.envknobs_hash'` to the file-guard's `find` in **both** scripts — it now keys off the
  newest **recipe**, exactly as before, immune to the sentinel.

## The knob list hashed

ENV knobs (matched as `-e KEY=VAL` in the resolved `MODEL_ENV`; `MMEL_` is a wildcard
`MMEL_[A-Z0-9_]+`):

```
HPU_MOE_FUSED_OP          HPU_MOE_FUSED_BATCHED        HPU_MOE_FUSED_MONOLITHIC
HPU_MOE_FUSED_MONOLITHIC_CHUNK   HPU_MOE_FUSED_MONO_MARKSTEP   HPU_MOE_FUSED_X_BUFFER
HPU_MOE_FUSED_X_BUF_T     HPU_MOE_FUSED_VERIFY
HPU_MOE_ROUTED_K          HPU_MOE_ROUTED_KBUCKET       HPU_MOE_ROUTED_BSGT1   HPU_MOE_ROUTED_VERIFY
HPU_MOE_FP8_EXPERTS       HPU_MOE_FP8_EXPERTS_VERIFY   HPU_MOE_FP8_FUSED      HPU_MOE_FP8_DIRECT
HPU_MOE_FP8_FREE_INT4
HPU_LAYER_FUSE            HPU_AR_NO_MARKSTEP           HPU_ASYNC_SPEC         HPU_DSA_SPARSE
HPU_SKIP_MOE_LAYERS       HPU_SKIP_LAYERS              MAX_EXPERTS_PER_SLICE
MODERN_MOE_EXEC           MODERN_MOE_EXEC_FAMILIES     MMEL_*                 PT_HPU_LAZY_MODE
```
VLLM_ARGS knob: `num_experts_per_tok` (extracted from `--hf-overrides '{"num_experts_per_tok":N}'`).

## Where it lives (cited lines)

- **`$HOME/AI/common.env`** (the shared defs):
  - `__MMEL_ENVKNOB_RE` whitelist regex — common.env ~:31
  - `envknob_fingerprint()` — common.env ~:38-46
  - `envknob_guard()` — common.env ~:52-71
- **`$HOME/AI/serve.sh`**:
  - file-guard `find` now excludes the sentinel — **serve.sh:54** (`! -name '.envknobs_hash'`)
  - **`envknob_guard "$RECIPE_CACHE/$MODEL" "$MODEL" "$MODEL_ENV" "$VLLM_ARGS"`** — **serve.sh:71**
    (right after the file-based guard at 55-60, before the `$DOCKER run` at 84; `MODEL_ENV` resolved
    at serve.sh:18, `VLLM_ARGS` at serve.sh:17)
- **`$HOME/AI/containers.sh`** (`_create`):
  - file-guard `find` now excludes the sentinel — **containers.sh:52** (`! -name '.envknobs_hash'`)
  - **`envknob_guard "$RECIPE_CACHE/$key" "$key" "$MODEL_ENV" "$VLLM_ARGS"`** — **containers.sh:67**
    (right after the file-based guard at 53-57, before the `$DOCKER create` at 70; `_cfg "$key"`
    resolved `MODEL_ENV`+`VLLM_ARGS` at containers.sh:23-26)

Both guards run **before** any container is launched; the file-guard runs first (computes its ref
from the recipes), then the env-guard writes/compares the sentinel.

## Validation (CPU only — no cards, no serve)

- `bash -n serve.sh` → OK; `bash -n containers.sh` → OK; `bash -n common.env` → OK.
- Sourced the REAL `common.env` under `set -euo pipefail` (no abort); `envknob_guard` returns 0
  in every path (never aborts the caller).
- **5 required simulations** (sandbox cache dir, real env-file MODEL_ENV strings):
  - **(A) same knobs twice → KEEP** cache (recipes preserved, no wipe). PASS
  - **(B) flip `HPU_MOE_FP8_DIRECT` 0→1 → WIPE** (recipes removed, LOUD log, sentinel updated). PASS
  - **(C) flip `num_experts_per_tok` 8→4 → WIPE** (and `8`, `4`, absent are three DISTINCT
    fingerprints — verified). PASS
  - **(D) first serve → write sentinel, NO spurious wipe** (pre-seeded warm cache kept). PASS
  - **(E) benign unrelated env diff** (only `HPU_STEP_TIMER`/`HPU_MTP_DUMP`/`*_GRAFT` path flipped)
    **→ KEEP** (volatile-only diff does not change the hash). PASS
- Edge cases: empty `MODEL_ENV`+`VLLM_ARGS` (records empty-fp sentinel, no crash); non-existent
  cache dir (clean no-op return 0); BOTH guards firing same serve (sentinel survives, env-guard
  still wipes); **masking edge** (a newer sentinel no longer hides a stale `.so` from the
  file-guard — `cache_ref` now picks the recipe, not the sentinel). All PASS.

## Prior FLAT results now SUSPECT (stale-replay-contaminated)

Criterion: an **env-only A/B** (knob flipped via `MODEL_ENV_EXTRA` / `VLLM_ARGS_OVERRIDE`) run
against a **warm cache with NO explicit wipe**, on a **model key reused** across runs. The A/B
drivers that do **NOT** wipe the cache: `mmel/ab_arm.sh`, `mmel/ab_fp8B.sh`, `mmel/ab_verify.sh`,
`mmel/ab_greedy.sh`, `mmel/probe_arm.sh`, `mmel/conc_sweep.sh`, `mmel/run_conc_sweep_v2.sh`. (Only
`mmel/l6_wirein_ab.sh` and `mmel/tree_measure.sh` wipe — they documented this exact gap.)

**EMPIRICAL PROOF of contamination** — four runs that reused key `glm52-b1timed` (separate labels,
different intended compute paths, no wipe between them) report a **bit-identical** steady-state
`gap_med`:

| result file | label | key | steady gap_med | verdict |
|---|---|---|---|---|
| `ab_BASE2.txt`      | BASE2     | glm52-b1timed | **68.8ms** | first to warm the cache (the real measurement) |
| `ab_ROUTED8.txt`    | ROUTED8   | glm52-b1timed | **68.8ms** | **SUSPECT** — identical → replayed BASE2's graph, routed-8 likely never recompiled |
| `ab_TOPK8.txt`      | TOPK8     | glm52-b1timed | **68.8ms** | **SUSPECT** — identical → replayed the warm graph |
| `ab_FENCEFREE.txt`  | FENCEFREE | glm52-b1timed | **68.8ms** | **SUSPECT** — identical → fence-free change likely never took effect |
| `ab_TOPK4.txt`      | TOPK4     | glm52-b1timed | 73.4ms | shifted (top-k=4 changed the routed bucket enough to miss the warm recipe) — but value is unreliable because the *baseline* it's compared against (TOPK8) is itself a stale replay |

(`exec_med=0.0ms`, identical `gap_med` to the third decimal across four distinct "configs" = the
signature of a stale-recipe replay. The four were NOT measuring four graphs; they measured one.)

Other no-wipe runs on **distinct** keys (each its own cache) — not cross-contaminated *between*
labels, but **suspect on any re-run of the same key after an env edit** (the cache from the prior
run of that key replays):

| result file | label | key | status |
|---|---|---|---|
| `ab_FP8B.txt` / `ab_FP8B2.txt` | FP8B / FP8B2 | glm52-b1fp8timed | **SUSPECT** — same key, two runs (23:41 then 00:37), no wipe → FP8B2 replayed FP8B's graph unless the env was byte-identical. **The fp8 lever A/Bs are the headline casualty.** |
| `ab_KBUCKET.txt` | KBUCKET | glm52-b1kbucket | SUSPECT if the key was served more than once across a KBUCKET env edit |
| `ab_ALL32.txt` | ALL32 | glm52-b1all32 | distinct key; clean vs the b1timed set, but suspect on its own re-run |
| `probe_PROBE.txt` | PROBE | glm52-b1probe | distinct key; suspect on re-run after edit |
| `verify_ROUTEDvsALL32.txt` | VERIFY | glm52-b1verify | distinct key; suspect on re-run after edit |

### What is NOT contaminated by THIS bug
- **`ab_L6OFF.txt` / `ab_L6ON.txt`** (key `glm52-l6`) — `l6_wirein_ab.sh` explicitly
  `rm -rf $L6_CACHE/*` before each arm. **CLEAN.**
- **`glm52-mtp-tree`** results — `tree_measure.sh` wipes per-budget. **CLEAN.**
- **`glm52-eagle*`** (never warmed a cache; always cold-compiled). **CLEAN.**
- Any run that explicitly `rm -rf`'d the cache first, or that used a **distinct key per arm AND was
  served exactly once** (first compile = real). The bug only bites a **warm** cache reused across an
  env-only knob change.

## Re-measure priority (on-card, when cards are free — out of scope here)

1. **The fp8 lever A/Bs** (`ab_FP8B*`, and any `HPU_MOE_FP8_EXPERTS/_FUSED/_DIRECT` flip) — the
   task's prime suspect; re-run each arm against a fresh cache (the new guard now does this
   automatically on the knob flip).
2. **ROUTED8 / TOPK8 / FENCEFREE on `glm52-b1timed`** — all read 68.8ms = BASE2's replay; their true
   numbers are unknown. Re-run; the guard now wipes on each knob change.
3. **TOPK4 vs TOPK8** — re-establish a clean top-k=8 baseline (its 68.8ms was a replay) before
   trusting the 73.4ms top-k=4 number.

Going forward the manual wipes in `l6_wirein_ab.sh` / `tree_measure.sh` are belt-and-suspenders; the
env-knob guard now covers the bare `serve.sh` / `containers.sh on` paths and every env-only A/B
driver that does not wipe.

## Files changed
- `$HOME/AI/common.env`   — added `__MMEL_ENVKNOB_RE`, `envknob_fingerprint()`, `envknob_guard()`.
- `$HOME/AI/serve.sh`     — call `envknob_guard` (serve.sh:71); file-guard `find` excludes sentinel (serve.sh:54).
- `$HOME/AI/containers.sh`— call `envknob_guard` (containers.sh:67); file-guard `find` excludes sentinel (containers.sh:52).
