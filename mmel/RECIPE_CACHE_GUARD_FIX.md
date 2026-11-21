# Recipe-Cache STALE-REPLAY Guard Fix — the real "stock stack overrides our changes"

Date: 2026-06-22  (CPU/code-only fix; no cards, no serve, no docker --device touched)

## TL;DR

The closest thing to "Intel's stock stack silently reverting our changes" is a **stale-recipe
replay**. `serve.sh` + `containers.sh` run with HPU recipe-cache **validation OFF**
(`PT_HPU_RECIPE_CACHE_CONFIG=".../<key>,false,8192"`) for fast warm restarts. With validation
off, a recipe compiled *before* a code change is **replayed verbatim** — the new code never
re-traces, so it **never executes on device**. Both scripts have a STALE-RECIPE GUARD that wipes
the per-model cache when mounted plugin source is newer than the newest cached recipe — BUT the
guard only watched `hpu-moe-ext` / `hpu-dsa-ext` (+ `hpu-m3-ext` in containers.sh). It did **not**
watch the code we inject over the in-image vLLM-Gaudi plugin via `EXTRA_MOUNTS`. So edits to our
**patched runner, the L6 engine seam, the eagle/tree proposers, and the async plugin tree** were
invisible to the guard and could silently replay stale graphs.

## The gap (exact lines, pre-fix)

`serve.sh` STALE-RECIPE GUARD watched only:
```
find "$HERE/hpu-moe-ext/hpu_moe_ext" "$HERE/hpu-dsa-ext/hpu_dsa_ext" \( -name '*.py' -o -name '*.so' \) -newer "$cache_ref"
```
`containers.sh` `_create` guard watched only:
```
find "$HERE/hpu-moe-ext" "$HERE/hpu-dsa-ext" "$HERE/hpu-m3-ext" \( -name '*.py' -o -name '*.so' \) -newer "$cref"
```

Neither watched the host code mounted over `/opt/vllm-gaudi/vllm_gaudi`. That mounted code is where
many of our levers live, injected per-model via `EXTRA_MOUNTS`:

| env | mounts over the in-image plugin (`/opt/vllm-gaudi/vllm_gaudi`) |
|---|---|
| `glm52-l6` | `vllm-gaudi-patch/worker/hpu_model_runner.py` (patched runner), `v1/worker/mmel_l6_chain.py` (G1 seam flip), `v1/worker/mmel_l6_exec.py` (L6 seam + A/B) |
| `glm52-mtp-tree` | `vllm-gaudi-patch/v1/spec_decode/hpu_eagle_tree.py` (tree proposer), `worker/hpu_model_runner.py` |
| `glm52-eagle*` (mc4,d1,d5,d7,base) | `vllm-gaudi-patch/v1/spec_decode/hpu_eagle_factoryeagle.py` |
| `glm52-async` | **whole tree** `_src/vllm_gaudi` -> `/opt/vllm-gaudi/vllm_gaudi` |
| `glm52-asyncsnap` | **whole tree** `_src/_vllm_gaudi_asyncsnap` -> `/opt/vllm-gaudi/vllm_gaudi` |
| `minimax-m3-eagle` | `vllm-gaudi-patch/worker/hpu_model_runner.py`, `worker/hpu_input_batch.py`, `platform/platform.py` |

Note two distinct injection shapes: (a) individual `vllm-gaudi-patch/*.py` **file** mounts, and
(b) whole-**tree** `_src/vllm_gaudi*` mounts (the async port). A name-only match on
`vllm-gaudi-patch` would have missed (b) entirely.

## The fix

Both guards now also watch the host code each model actually mounts over the in-image plugin.
The discriminator is the **mount DESTINATION** `/opt/vllm-gaudi/vllm_gaudi` (robust: catches BOTH
the `vllm-gaudi-patch/*.py` file-mounts AND the whole-tree `_src/vllm_gaudi*` mounts, regardless of
host source name). Extraction pulls the host SRC side of every matching `-v SRC:DST[:opts]` token:

```sh
# serve.sh (~:42-50)
WATCH_SRCS=("$HERE/hpu-moe-ext/hpu_moe_ext" "$HERE/hpu-dsa-ext/hpu_dsa_ext")
for _ps in $(printf '%s\n' ${EXTRA_MOUNTS:-} | grep -oE '[^ ]+:/opt/vllm-gaudi/vllm_gaudi[^ ]*' | sed 's/:.*//' | sort -u); do
  [ -e "$_ps" ] && WATCH_SRCS+=("$_ps")
done
cache_ref=$(find "$RECIPE_CACHE/$MODEL" -type f -printf '%T@ %p\n' 2>/dev/null | sort -rn | awk 'NR==1' | cut -d' ' -f2-)
if [ -n "$cache_ref" ] && [ -n "$(find "${WATCH_SRCS[@]}" \( -name '*.py' -o -name '*.so' \) -newer "$cache_ref" -print -quit 2>/dev/null)" ]; then
  echo "STALE-RECIPE GUARD: ... -> wiping it (forces recompile)"
  rm -rf "${RECIPE_CACHE:?}/${MODEL:?}"/*
fi
```
`containers.sh` `_create` (~:39-51) gets the identical extension into its `_watch` array
(retaining its existing `hpu-m3-ext`). `EXTRA_MOUNTS` is in scope there because `_cfg "$key"`
sources the env before the guard runs.

### Why this is correct and SCOPED
- **Scoped per-model**: only paths *this* env mounts are added. A model that mounts no plugin
  override (e.g. `glm52`, `glm52-b1*`, `glm52-conc*`) adds nothing -> its warm cache is untouched.
- **Recursive into trees**: `find` descends the whole-tree `_src/vllm_gaudi` mount, so a deep edit
  (e.g. `v1/worker/runner.py`) trips the guard.
- **set -e safe**: the `grep` (non-zero on no-match) is inside a `for`-list `$(...)`, so its exit
  status is not the controlling status — verified it does not abort under `set -euo pipefail`.
- **Empty/edge safe**: `${EXTRA_MOUNTS:-}` + the `[ -e "$_ps" ]` existence check + bash array
  handle empty `EXTRA_MOUNTS` and non-existent sources without breaking `find`.

### Validation (CPU only)
- `bash -n serve.sh` -> OK ; `bash -n containers.sh` -> OK.
- Simulated the exact guard block under `set -euo pipefail` across cases:
  A) patch-file runner mount, NEW -> **WIPE** (contamination caught);
  B) async whole-tree mount, deep file NEW -> **WIPE** (the bigger vector, now caught);
  C) only an OLD mounted file, cache newer -> **keep** (no false wipe / scoped);
  D) non-plugin `EXTRA_MOUNTS` -> **keep**, `find` still runs on ext dirs;
  E) empty `EXTRA_MOUNTS` -> **keep**, no crash.
  All passed.

## Which prior on-card results may be stale-replay-contaminated

Criterion: a `vllm-gaudi-patch` / `_src/vllm_gaudi*`-mounting env served **without an explicit cache
wipe**, where the mounted code was edited after the recipe was minted. State of the on-disk caches
(2026-06-22):

| env | cache newest | mounted-code newest | verdict |
|---|---|---|---|
| `glm52-l6` | 06-22 07:41 | runner 06-22 07:49 | **A/B CLEAN** — `l6_wirein_ab.sh` explicitly wipes (`rm -rf $L6_CACHE/*`, lines ~97-104) before the run; it even documents this exact gap. The bare on-disk cache is now 8 min stale, but no result depended on it post-edit. |
| `glm52-mtp-tree` | (no cache dir) | — | **CLEAN** — never warmed; `tree_measure.sh` wipes per-budget (lines ~109-155). Always cold-compiled = always reflected code. |
| `glm52-eagle*` (mc4/d1/d5/d7/eagle) | (no cache dir) | — | **CLEAN** — never warmed; always cold-compiled. |
| `glm52-async` | 06-20 23:55 | `_src` 06-20 12:39 | **LIKELY CLEAN at last run** (cache newer than code), but NO auto-guard protected it — any *earlier* async-iteration run that reused a pre-edit cache without a manual wipe is SUSPECT. Re-confirm any async tok/s number that wasn't taken immediately after a wipe. |
| `glm52-asyncsnap` | 06-20 01:18 | `_src` 06-20 01:09 | Same as async — cache 9 min newer than code at last warm (clean at last run), but unguarded during iteration. SUSPECT for any earlier reuse. |
| `minimax-m3-eagle` | **06-16 18:14** | runner **06-22 07:49** | **HIGHEST RISK on disk** — cache is **6 days older** than the mounted runner. If this env was re-served bare (plain `serve.sh`, no wipe) after the runner changed, it **replayed the old runner**. Any m3-eagle result taken after ~06-16 without a wipe should be re-run. (With the new guard, the next serve auto-wipes it.) |

### What is NOT contaminated
- The **engine A/B (`glm52-l6`)** — explicitly wiped; task's assumption confirmed.
- `glm52-mtp-tree` and all `glm52-eagle*` — never warmed a cache (always cold).
- All non-plugin-mounting envs (`glm52`, `glm52-b1*`, `glm52-conc*`, dsa/mtp baselines, etc.) — the
  bug only affects models that inject code over `/opt/vllm-gaudi/vllm_gaudi`; these don't.
- `glm52-asyncdeep` — mounts a patched `.so` under `hpu-moe-ext/.../patched_artifacts/`, which is
  ALREADY covered by the existing `hpu-moe-ext` watch (so it was never in the gap).

## Recommended follow-up (on-card, when cards are free — out of scope here)
- The guard now auto-wipes on next serve for any model whose mounted plugin code is newer. The one
  cache that should be treated as definitively stale and re-measured is **minimax-m3-eagle**.
- Going forward the manual wipes in `l6_wirein_ab.sh` / `tree_measure.sh` are belt-and-suspenders;
  the auto-guard now covers the bare `serve.sh` / `containers.sh on` paths they could not.

## Files changed
- `$HOME/AI/serve.sh`  (STALE-RECIPE GUARD, ~lines 37-56)
- `$HOME/AI/containers.sh`  (`_create` STALE-RECIPE GUARD, ~lines 39-57)
