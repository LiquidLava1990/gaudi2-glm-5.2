# TREE-BUILD CRASH FIX — on-card tree construction (single-stream ×accept lever)

Date: 2026-06-22 · env `glm52-mtp-tree` · CPU-only fix (no Gaudi, no serve touched).

> **UPDATE 2026-06-22 (SECOND crash — the real one; supersedes the recursion framing below).**
> The recursion fix in the lower sections IS correct AND **IS live in the served container** (proven
> byte-exact, below). The re-run crash that was reported as "the SAME recursion in the wrong copy" was a
> **MISDIAGNOSIS** — there is **NO path divergence**. Read the second section first.

---

## §0  SECOND CRASH — WARMUP `IndexError` (NOT recursion; NOT a path divergence)

### The actual crash (re-run, container `vllm-glm52-mtp-tree`, started 12:40:43Z = AFTER the 07:39 EDT fix)

```
hpu_eagle.py:149  propose            -> self._propose_tree     (called ONCE)
hpu_eagle.py:358  _propose_tree      -> build_tree_oncard      (called ONCE)
tree_serve_hook.py:240 build_tree_oncard -> build_tree_from_proposals
tree_build.py:96  build_tree_from_proposals -> level_topk_tokens[j](path[parent])   (== cb)
tree_serve_hook.py:235 cb           -> lps = [float(lp[t]) for t in toks]
IndexError: index 1128808320 is out of bounds for dimension 0 with size 154880
```

This is a **single, non-recursive call chain** ending in an `IndexError`. It is NOT the old recursion:
* each frame (`propose`, `_propose_tree`, `build_tree_oncard`, `build_tree_from_proposals`, `cb`) appears
  **exactly once** per traceback — there is **zero** `RecursionError` anywhere in the log.
* the "repeated tracebacks" the report read as recursion are the **8 TP workers each crashing once** (7–8
  identical `Traceback` blocks, one per `Worker_TPx`), plus the multiproc executor re-rendering the stack.
* the crash is at **`Prompt warmup processing: 0%`** — i.e. inside `warmup_model -> _execute_dummy_scenario
  -> sample_tokens -> propose_eagle_prefill`, the **compile-only warmup** forward.

### Why the line numbers (235 / 240) "look like the fixed file" — because the served code IS the fixed file

The report claimed 231-vs-235 proved two different file versions. It does not. In the **fixed** host file:
* `tree_serve_hook.py:231` = `logits, _h = mtp_head_step(h, tok, pos)`  ← the one head step (the recursion fix)
* `tree_serve_hook.py:235` = `lps = [float(lp[t]) for t in toks]`        ← the crash line (a SEPARATE bug)
* `tree_serve_hook.py:240` = `return build_tree_from_proposals(...)`

All three match the served stack frames. The served `cb` calls `mtp_head_step` (recursion fixed), then
crashes one line later on `lp[t]`. **Same file, second bug.**

### Path-divergence audit (the recurring class — checked, and CLEAN here)

| served target | comes from (env `glm52-mtp-tree.env` mount) | byte-exact vs host? |
|---|---|---|
| `/opt/tree_verify/tree_serve_hook.py` | `-v $HOME/AI/mmel/tree_verify:/opt/tree_verify:ro` | **MATCH** sha256 `292fd962…` |
| `/opt/vllm-gaudi/.../hpu_eagle.py` (the proposer) | `-v …/vllm-gaudi-patch/v1/spec_decode/hpu_eagle_tree.py:…/hpu_eagle.py` | **MATCH** sha256 `9688ef6e…` |

* The image has **NO baked-in `/opt/tree_verify`** (`docker run --entrypoint sh … 'ls /opt/tree_verify'` →
  absent). `/opt/tree_verify` is **mount-only** → it is ALWAYS the host `mmel/tree_verify`. There is no
  second copy, no copy-step, no image bake. The prior recursion fix to `mmel/tree_verify/tree_serve_hook.py`
  **DID reach the served path** (host mtime 07:39 EDT; the crashed container started 08:40 EDT with that file).
* The proposer’s `_propose_tree` at `hpu_eagle.py:358` is **OUR** `hpu_eagle_tree.py:358` (byte-exact), not
  the image’s stock `hpu_eagle.py` (the stock has no `_propose_tree`). It calls `build_tree_oncard` **once**.

### Root cause of the `IndexError`

`cb` did `toks = top.indices.tolist(); lps = [float(lp[t]) for t in toks]` — re-indexing the log-softmax
`lp` by the topk **indices**. During warmup the head runs **compile-only** (`hpu_eagle*.py:164` comment:
*"compile only mode for warmup will not do any real computations"*) and returns **uninitialized** logits;
`torch.topk(...).indices.tolist()` then yields **garbage host values** (the crash saw `1128808320`, also
`964940160`, ≫ vocab 154880). Re-indexing `lp[garbage]` → `IndexError`, killing all 8 workers in warmup.

The **stock depth-3 chain survives warmup** because it only does `logits.argmax(dim=-1)` — an **on-device
reduction**, never `.tolist()`-ing topk indices and never re-indexing in Python. The tree path was the only
one doing a host re-index, so it was the only one that crashed on warmup garbage.

### The fix (CPU-only, `mmel/tree_verify/tree_serve_hook.py` `cb`, lines ~229–267)

Restructured `cb` to mirror the stock path’s warmup-tolerance:
1. **Take logprobs from `torch.topk(lp).values`** — `lp = log_softmax(logits)` is strictly monotonic in
   `logits`, so `topk(lp)` has the **same indices** as `topk(logits)` and `top.values` **are** exactly
   `[lp[t] for t in toks]`. **Numerically identical**, but the fragile Python re-index `lp[t]` is **gone**.
2. **LOUD-clamp the token ids into `[0, V)`** — on the real path topk indices are always in range (no-op);
   on the compile-only warmup path a garbage index is clamped to `0` and a **one-shot WARNING** is printed
   (`[tree_serve_hook.cb] WARNING: topk returned out-of-vocab token id … Clamping to 0.`). Warmup completes
   (its tree is discarded anyway); a TRUE corruption on a real decode still surfaces (the warning fires)
   instead of a cryptic deep `IndexError`.

OFF-path byte-identity preserved: `HPU_TREE_VERIFY` unset never enters this code → byte-identical to the
depth-3 chain. Only `tree_serve_hook.py` `cb` + the selftest changed; `tree_build.py`, `tree_verify.py`,
and the proposer `hpu_eagle_tree.py` are **unchanged**.

### Triple-check (CPU-only)

1. **py_compile**: `tree_serve_hook.py`, `tree_build.py`, `tree_verify.py`, `tree_verify_selftest.py` all
   compile clean (m3calib venv) **and** the served file compiles under the **container** `python3 3.12.3`.
2. **Full self-test** `run_offcard_gates.sh` → **ALL GATES PASS**, run **3× back-to-back**, deterministic.
3. **NEW regression gate (J) `test_oncard_warmup_garbage_tolerance`**: monkeypatches `torch.topk` to return
   the exact garbage id `1128808320` (the warmup failure shape) and drives the REAL `build_tree_oncard` —
   asserts **no exception**, all node tokens **clamped into `[0, V)`**, tree still **T=45** (build completed),
   and the EXECUTABLE source **no longer re-indexes `lp[t]`** / **uses `topk(lp).values`**.
4. **Served-path proof (card-free, NO `--device`)**: mounting `$HOME/AI/mmel/tree_verify ->
   /opt/tree_verify` exactly as the env does, the in-container file’s `cb` calls `mtp_head_step` + uses
   `top.values.tolist()` + clamps + has **zero** `_propose_tree`; **sha256 byte-exact** vs the host file.

### CORRECTED on-card measure command + MANDATORY pre-flight (for the orchestrator)

The fix is **mount-delivered** — no rebuild, no env change. Same launch as before:

```bash
cd $HOME/AI && bash mmel/tree_measure.sh
```

**PRE-FLIGHT — run this card-free BEFORE trusting any serve (proves the container will load the fixed cb):**

```bash
# (A) the served hook has the FIXED cb (mtp_head_step + topk(lp).values + clamp, NO _propose_tree, NO float(lp[t])):
docker run --rm -v $HOME/AI/mmel/tree_verify:/opt/tree_verify:ro --entrypoint sh vllm-gaudi:next -c '
  grep -q "top.values.tolist" /opt/tree_verify/tree_serve_hook.py \
   && grep -q "0 <= t < V" /opt/tree_verify/tree_serve_hook.py \
   && ! grep -qE "float\(lp\[t\]\) for t" /opt/tree_verify/tree_serve_hook.py \
   && [ "$(grep -c _propose_tree /opt/tree_verify/tree_serve_hook.py)" = "0" ] \
   && echo "PREFLIGHT-HOOK OK" || echo "PREFLIGHT-HOOK FAIL"'

# (B) the proposer mounted AS hpu_eagle.py is OUR tree proposer (has _propose_tree -> build_tree_oncard ONCE):
docker run --rm -v $HOME/AI/vllm-gaudi-patch/v1/spec_decode/hpu_eagle_tree.py:/opt/vllm-gaudi/vllm_gaudi/v1/spec_decode/hpu_eagle.py \
  --entrypoint sh vllm-gaudi:next -c '
  grep -q "def _propose_tree" /opt/vllm-gaudi/vllm_gaudi/v1/spec_decode/hpu_eagle.py \
   && [ "$(grep -c "build_tree_oncard(" /opt/vllm-gaudi/vllm_gaudi/v1/spec_decode/hpu_eagle.py)" -ge 1 ] \
   && echo "PREFLIGHT-PROPOSER OK" || echo "PREFLIGHT-PROPOSER FAIL"'
```

Both must print `… OK`. If either FAILs, the mount source diverged — STOP, do not trust the measure.
Then watch the warmup: a one-shot `[tree_serve_hook.cb] WARNING: topk returned out-of-vocab token id …
Clamping to 0.` during warmup is **expected and benign**; the SAME warning during a real decode (after
`health=200`, mid-generation) means the MTP head output is corrupt → investigate, do not trust accept.

---

## §1  FIRST CRASH (recursion) — original fix, retained for history

## Symptom (crash log `bnvig715c.output`)

The on-card tree-verify accept measure ENGAGED correctly
(`HPU_TREE_VERIFY=1 ENABLED widths=(4,2,2,1) depth=4 full_T=45`, runner consuming the plan,
`HPU_TREE_VERIFY_ONCARD=1` active) but the engine core crashed during the on-card tree
**construction** in a recursive frame chain:

```
hpu_eagle.py:358  _propose_tree            (the mounted proposer hpu_eagle_tree.py)
  -> tree_serve_hook.py:240  build_tree_oncard
    -> tree_build.py:96      build_tree_from_proposals
      -> tree_serve_hook.py:235  cb        <-- the per-level proposal callback
        -> hpu_eagle.py:358  _propose_tree <-- RE-ENTERS the whole tree build  ==> INFINITE RECURSION
```

The leaf exception type/message was truncated in the log, but the alternating
`cb -> _propose_tree -> build_tree_oncard -> build_tree_from_proposals -> cb` frames are the
signature of an unbounded recursion (stack blow-up) inside the engine-core worker.

## Root cause

`build_tree_from_proposals` is a **level-iterative** builder: for each depth level `j` and each
parent in the current frontier it calls the level callback `level_topk_tokens[j](parent_path)` to
get THAT parent's top-`widths[j]` child tokens (one draft-head forward). It must be given a callback
that does **one single-level proposal** (the eagle/MTP head forward for the current frontier node).

In the crashing (now-superseded) version, the level callback `cb` re-entered the proposer's
`_propose_tree`, which calls `build_tree_oncard`, which rebuilds the **entire tree** — so every node
spawned a fresh full-tree build, and each of those nodes spawned another, etc. → unbounded recursion
→ engine-core crash. The callback rebuilt the whole tree instead of proposing one frontier's children.

## The fix (already restructured on-disk; this task PROVES + hardens it)

`mmel/tree_verify/tree_serve_hook.py` — `build_tree_oncard` (lines 182–241):

* The per-level callback `cb` (lines **229–236**) now does exactly **one draft-head step** for the
  current frontier node and returns its top-`b` children + logprobs — it calls the head closure
  `mtp_head_step` (line **231**), **never** `_propose_tree`:

  ```python
  def cb(parent_path, b=b):
      h, tok, pos = _state_for_path(parent_path)      # memoized; recurses on PATH PREFIX (depth<=4)
      logits, _h = mtp_head_step(h, tok, pos)         # ONE head forward for this frontier node
      lp  = torch.log_softmax(logits.float(), dim=-1)
      top = torch.topk(logits, k=min(b, logits.shape[-1]), dim=-1)
      toks = top.indices.tolist()
      lps  = [float(lp[t]) for t in toks]
      return toks, lps                                # children of the current frontier — NOT a tree
  ```

* `build_tree_from_proposals` (`tree_build.py:91–108`) drives `len(widths)` depth levels iteratively
  (`for j, b in enumerate(widths): for parent in frontier: level_topk_tokens[j](path[parent])`). The
  only legitimate recursion is `_state_for_path` walking a **path prefix** (depth ≤ `len(widths)` = 4),
  fully memoized in `state_cache` — O(depth), not per-node tree rebuild.

* The head-closure contract is matched EXACTLY by the proposer: `build_tree_oncard` calls
  `mtp_head_step(parent_hidden, parent_token, position) -> (logits[V], hidden[H])`
  (`tree_serve_hook.py:220, 231`); the proposer defines exactly that closure
  (`hpu_eagle_tree.py:315` def, `:345` `return node_logits, node_hidden`) and passes it as
  `mtp_head_step=head_step` with all kwargs aligned (`hpu_eagle_tree.py:358–366`). No arity/shape gap.

**OFF-path byte-identity preserved:** only `tree_verify_selftest.py` was edited (a test + one import).
The three production modules (`tree_build.py`, `tree_verify.py`, `tree_serve_hook.py`) and the proposer
(`hpu_eagle_tree.py`) are UNCHANGED — `HPU_TREE_VERIFY` unset stays byte-identical to the depth-3 chain.

## Triple-check

1. **py_compile**: all 4 card-free modules compile clean (Python 3.14 venv `m3calib`, CPU torch 2.12).
2. **Full self-test** (`tree_verify_selftest.py`, gates A–I): **90 PASS / 0 FAIL**, deterministic across
   two back-to-back runs. Canonical runner `tree_verify/run_offcard_gates.sh` → ALL GATES PASS.
3. **NO-RECURSION PROOF** — new regression gate **(I) `test_oncard_no_recursion`** exercises the REAL
   `build_tree_oncard` with a counting mock `mtp_head_step` (the exact call path that crashed; the older
   suite only tested `build_tree_from_proposals` directly and never hit `build_tree_oncard`):
   * completes under `sys.setrecursionlimit(120)` — the old per-node-rebuild bug would `RecursionError`
     long before T=45 nodes; **completing == structurally no per-node tree recursion**;
   * **head-step calls = 57 ≤ linear bound 94 (= 2·T + depth)** → O(T), NOT exponential/per-subtree
     (a full-tree rebuild per node would be super-linear); and ≥ 44 (#non-root nodes) so the head was
     really driven;
   * built tree `T=45 == full widths node count`, `max_depth=4 == len(widths)`;
   * head-step called with the contract signature (int token, int pos, `[H]` hidden);
   * `build_tree_oncard`'s tree == `build_tree_from_proposals` fed the SAME per-level top-b (the wrapper
     maps the head into the generic builder correctly);
   * source guard: `build_tree_oncard` does not call `_propose_tree` nor recurse into itself.

## Corrected on-card measure command

(Unchanged from the planned command — the recursion fix unblocks it; touches the 8 Gaudi cards, run at
true idle by the orchestrator, SERIAL.)

```bash
cd $HOME/AI && \
MODEL_ENV_EXTRA="-e HPU_TREE_VERIFY_KVCOMMIT=measure-only -e HPU_TREE_VERIFY_PROBE=1" \
  bash mmel/tree_measure.sh
```

* `HPU_TREE_VERIFY_PROBE=1` → the runner logs the per-step `[TREE-ACCEPT]` accept-len.
* `HPU_TREE_VERIFY_KVCOMMIT=measure-only` → lets the FIRST tree step's accept be measured WITHOUT the
  (not-yet-built) per-layer scratch→committed KV/index commit (the runner LOUD-refuses a real
  multi-step generation otherwise, to avoid silent KV corruption).

### What `[TREE-ACCEPT]` should now show

Each prompt's first tree decode step now emits (was never reached before — the build crashed first):

```
[TREE-ACCEPT] Tsum=45 step_accepted_len=[N] running_mean_accept_len=X.XXX (native ref 2.26; this step's verify ran as ONE bs=45 forward).
```

GATE (Lever D): `running_mean_accept_len > 2.26` (native depth-3 chain), target ~2.85 (HEAD_ACCEPT_MAX
central band). If `<= 2.26` the tree lost → keep native (floor rule).

## Remaining blocker (SEPARATE known gap — NOT this fix)

The measure is **single-step**: after `_tree_verify_decode` emits `[TREE-ACCEPT]` and returns, the
follow-on `propose_eagle_decode` raises a LOUD `AssertionError` (`hpu_model_runner.py:7061`) because
re-driving the eagle drafter from the tree-shaped hidden (the "next-tree feed") is not wired, and the
per-layer MLA-latent + DSA-index scratch→committed KV commit (`HPU_TREE_VERIFY_KVCOMMIT=scratch-commit`,
`hpu_model_runner.py:7012`) is not implemented. So:

* **measure-only emits the accept-len correctly for each prompt's FIRST tree step** — which is exactly
  the Lever-D gate quantity — then stops LOUD. That is sufficient for the accept measure.
* A CONTINUOUS serve (and tok/s step (b), and the knee probe (c) past the first step) needs the
  next-tree-feed + the KV/index commit. Those are owned by a separate lane and are orthogonal to this
  recursion fix.
* Measure-harness note: the tree path does NOT go through vLLM's rejection sampler, so vLLM's spec
  counters are not incremented — read the accept gate from the `[TREE-ACCEPT]` log lines, not from
  `serve_accept_glm52.py`'s vLLM-counter readout.

## Files

* `mmel/tree_verify/tree_serve_hook.py` — `build_tree_oncard` / `cb` (the recursion-safe level callback),
  lines 182–241. **PRODUCTION; UNCHANGED by this task** (the fix was already on-disk; proven here).
* `mmel/tree_verify/tree_build.py` — `build_tree_from_proposals` (level-iterative builder), lines 66–113.
* `mmel/tree_verify/tree_verify_selftest.py` — **EDITED**: +`test_oncard_no_recursion` (gate I) +import.
* `vllm-gaudi-patch/v1/spec_decode/hpu_eagle_tree.py` — `_propose_tree` (:245) builds the head closure
  and calls `build_tree_oncard` ONCE per request (:358). **UNCHANGED.**
* `vllm-gaudi-patch/worker/hpu_model_runner.py` — `_tree_verify_decode` (:6890) emits `[TREE-ACCEPT]`
  (:6987); KV-commit / next-tree-feed boundaries (:7002, :7061). **UNCHANGED.**
