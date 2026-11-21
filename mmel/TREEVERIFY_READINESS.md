# GLM-5.2 TREE-VERIFY accept-multiplier — readiness report

**Date:** 2026-06-23  **Lever:** single-stream accept-multiplier (tree-verify on the native fp8 MTP head)
**Scope:** read-only assessment. No serve started, no file edited.
**Verdict (TL;DR): NO-GO for a "win" cycle, conditional GO for ONE diagnostic cycle.** The code is
complete and default-safe and the in-flight pollution fix is wired + ON, but the lever was NEVER
text-verified and the last recorded on-card state was **garbage output at a FALSE-high accept (2.85)**.
Even if it cohered, the modeled ceiling is ~20 tok/s (≈1.3×) because Pass B doubles the step. Spend a
cycle only as the decisive coherence probe on the committed-KV-loop bug, not expecting a shippable gain.

---

## 1. Is the code complete + default-safe?

### `HPU_TREE_POLLUTION_FIX` — present and defaults ON ✓
- Read at `vllm-gaudi-patch/v1/spec_decode/hpu_eagle_tree.py:395`:
  `os.environ.get("HPU_TREE_POLLUTION_FIX", "1").strip() in _TRUTHY` → **default `"1"` (ON)** under the tree
  path. It is read *inside* `mtp_head_step` (the per-node head closure), so it only ever engages when the
  tree branch is already active; the stock OFF path is untouched.
- Two-part fix, both in `hpu_eagle_tree.py:395-408`:
  1. `read_pos = base_pos if _poll_fix else clamped` (`:396`) — every tree node reads context metadata built
     at the **committed root position** `base_pos`, so all nodes see the identical committed prompt KV (the
     candidate's own token enters via `input_ids`, its rope position via `input_positions`).
  2. KV-WRITE redirect to the reserved pad block (`:399-408`):
     `_pad_slot = _PAD_BLOCK_ID*block_size + (clamped % block_size)`, assigned over
     `attn_metadata.slot_mapping`. Speculative sibling writes can no longer land in (or be read back from) a
     real committed slot.
- The diagnosis the fix targets is documented inline at `hpu_eagle_tree.py:383-394` (sibling/ancestor
  speculative writes landing in real committed slots, last-sibling-wins → "real content, wrong order").

### `HPU_FSDPA_BIAS_AUTHORITATIVE` — present and WIRED ✓ (non-obvious; verified)
- The flag is **not** read anywhere in the mounted runner/proposer. It is implemented as a monkeypatch
  module: `hpu-dsa-ext/hpu_dsa_ext/tree_verify_bias_authoritative.py`. `register()` (`:80-122`) is a NO-OP
  unless the flag is set; when set it swaps `vllm_gaudi.extension.ops._fsdpa_prompt_attention` so
  `is_causal` is dropped whenever an explicit `attn_bias` is present (`:104-106`).
- It is invoked from the plugin entry-point: `hpu_dsa_ext/__init__.py:115-116` calls
  `tree_verify_bias_authoritative.register()` unconditionally (the env-gating is inside `register()`),
  during `hpu_dsa_ext.register()`. That registers via the `vllm.general_plugins` entry-point
  `"05.hpu_dsa_ext" = "hpu_dsa_ext:register"` (`hpu-dsa-ext/pyproject.toml:12-13`), which is **pip-installed
  into the `vllm-gaudi:next` image** (`Dockerfile.vllm-gaudi-lazy:18`, `cd /opt/vllm-gaudi && pip install -e .`
  + the dsa-ext install in the lazy image), so it auto-loads on serve — no per-env mount needed.
  `models/glm52-mtp-tree-fix.env` sets `-e HPU_FSDPA_BIAS_AUTHORITATIVE=1`.
- Why it is required: with no `QUANT_CONFIG` (`USING_INC=False`), the in-image `_fsdpa_prompt_attention`
  only drops `is_causal` under INC, so the kernel double-applies a causal triangle over the non-square
  `[Tsum, ctx+Tsum]` tree geometry **on top of** the ancestor bias → wrong/truncated context per row →
  garbage that self-verifies (rationale in `tree_verify_bias_authoritative.py:1-65`).

### Default-safety (never-regress bar) — holds ✓
- `_TREE_VERIFY = HPU_TREE_VERIFY unset/0` (`hpu_eagle_tree.py:72`) → the gated branch is never entered;
  `propose()` is character-for-character stock. Tree helpers are imported **lazily** only inside the gated
  branch (`hpu_eagle_tree.py:324-331`), so a stock/CPU serve without `/opt/tree_verify` still imports clean.
- Runner consume is double-gated: `_tree_consume_active` (`hpu_model_runner.py:6859-6889`) returns True
  only when `HPU_TREE_VERIFY_ONCARD=1` AND a valid `ok` plan is stashed AND it is a non-warmup pure-decode
  step AND `n_trees==1` (bs>1 raises LOUD).
- Bias-authoritative default-OFF is byte-identical: a standard `--no-enable-prefix-caching` prefill carries
  NO explicit bias (`set_attn_bias` early-returns `None`), so the drop never fires
  (`tree_verify_bias_authoritative.py:48-61`).

### Incompleteness / TODO scan
- **No `TODO`/`FIXME`/`XXX`/`NotImplementedError` in the pollution-fix region** (`hpu_eagle_tree.py:380-530`)
  or across `mmel/tree_verify/*.py`.
- `HPU_TREE_VERIFY_KVCOMMIT` has three branches (`hpu_model_runner.py:7024-7142`): `measure-only`,
  `scratch-commit` (raises `NotImplementedError` — the real per-layer MLA+DSA-index copy is unbuilt), and
  `commit-direct` (the **leashed Pass-B re-decode** used by this env — wired and complete). The env uses
  `commit-direct`, so the unimplemented `scratch-commit` path is not on the critical path.
- **Known-not-fixed bug (the actual blocker):** per `memory/tree-verify-dsa-blocked.md`, depth-1 commit
  (`HPU_TREE_COMMIT_DEPTH1`, gate at `hpu_model_runner.py:7066`) is **STILL garbage** with all fixes ON →
  the remaining bug is isolated to the **re-seed / committed-KV reconciliation loop** (the context the next
  step reads is corrupted), NOT the bias and NOT the multi-token path-commit. The pollution fix + its
  scratch-KV redirect did **not** make it cohere. So the code is "complete" but **not correct**.

---

## 2. EXACT on-card test recipe

The env is fully consolidated — no `MODEL_ENV_EXTRA` is required for the default (fix-ON) run.

```bash
cd $HOME/AI

# (0) preconditions: cards idle, 8x768 HBM free, ONE model at a time, recipe cache wiped for this model
#     (CRITICAL: serve.sh/containers.sh only auto-wipes on hpu-moe/dsa-ext changes, NOT on the mounted
#      .py — a stale recipe will REPLAY the old graph and the tree code never executes; see
#      ONCARD_MEASURE_PLAN.sh:82-88 and memory/recipe-cache-stale-replay).
rm -rf /mnt/data2/recipe_cache/glm52-mtp-tree-fix/*

# (1) serve the consolidated verify env (commit-direct continuous serve + both fixes ON)
./containers.sh on glm52-mtp-tree-fix
#   logs: docker logs -f vllm-glm52-mtp-tree-fix

# To A/B the bias fix OFF (reproduce the documented garbage), a LATER -e wins + the env-knob guard
# wipes the recipe so the A/B is not stale-replayed:
#   MODEL_ENV_EXTRA="-e HPU_FSDPA_BIAS_AUTHORITATIVE=0" ./containers.sh on glm52-mtp-tree-fix
# To run the depth-1 isolation (commit only the bonus — the decisive coherence probe):
#   MODEL_ENV_EXTRA="-e HPU_TREE_COMMIT_DEPTH1=1 -e HPU_TREE_TRACE=1" ./containers.sh on glm52-mtp-tree-fix
```

Wait for ready, then confirm engagement:
```bash
for i in $(seq 1 120); do curl -sf http://<SERVER_IP>:8000/health && break || sleep 10; done
docker logs vllm-glm52-mtp-tree-fix 2>&1 | grep -iE "HPU_TREE_VERIFY=1 ENGAGED|BIAS_AUTHORITATIVE|TREE-ACCEPT|assert|FATAL|MISMATCH"
```

**Drive a multi-step generation that produces JUDGEABLE TEXT** — `commit-direct` is exactly the mode that
makes the runner emit real continuous text (Pass A verify + Pass B commit + next-tree-feed). Use the
streaming ITL client (greedy, `ignore_eos`, raw `/v1/completions`, no chat template):
```bash
PY=$HOME/.venvs/m3calib/bin/python3
# generate a long deterministic completion and PRINT THE TEXT to judge coherence:
curl -s http://<SERVER_IP>:8000/v1/completions \
  -H "Authorization: Bearer ${VLLM_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"model":"glm52","prompt":"The capital of France is","max_tokens":64,"temperature":0,"ignore_eos":true}' \
  | $PY -c 'import sys,json; print(json.load(sys.stdin)["choices"][0]["text"])'

# tok/s (steady-state, ITL-based; pure client, no card):
$PY $HOME/AI/glm52/client_itl.py --n 256 --warmup 1 --runs 3
```

**Reading accept-len:** `serve_accept_glm52.py --single` reads vLLM's `spec_decode` counters — but the
tree path does **NOT** go through the rejection sampler, so **those counters are NOT incremented**
(`hpu_model_runner.py:7000-7011`). The authoritative accept signal is the **`[TREE-ACCEPT]` server-log
line** emitted by `HPU_TREE_VERIFY_PROBE=1` (already set in the env, `hpu_model_runner.py:7007-7011`):
```bash
docker logs vllm-glm52-mtp-tree-fix 2>&1 | grep "TREE-ACCEPT" | tail -20
#   [TREE-ACCEPT] Tsum=45 step_accepted_len=[...] running_mean_accept_len=2.847 (native ref 2.26 ...)
```

---

## 3. The dual gate that defeats the FALSE-garbage signal

Accept-len alone is a **liar** here: the verify accepts against the corrupted context, so it reads
2.847 (above native 2.26) on scrambled output (`memory/tree-verify-dsa-blocked.md`; runner note
`hpu_model_runner.py:7016` "accept is a FALSE signal"). **Both gates must pass:**

**Gate A — accept-len > 2.26 (mechanism delivers):**
- `docker logs ... | grep "TREE-ACCEPT"` → `running_mean_accept_len` must exceed **2.26** (target ~2.85).
- Source of truth = the `[TREE-ACCEPT]` log (NOT `serve_accept_glm52.py`, which sees zero on this path).

**Gate B — output is COHERENT English/code (defeats the false signal):**
- Print the generated TEXT (the `curl | json text` command above). It must be **fluent, on-topic, correctly
  ordered** — e.g. prompt "The capital of France is" → "**Paris**…" continuing sensibly.
- FAIL signatures from the recorded garbage state (`memory/tree-verify-dsa-blocked.md`): real words
  **scrambled** ("real content, wrong order"), a recurring **injected "1" / underscore token**, and
  **degenerate repetition**. Any of these = NO-GO even if Gate A reads high.
- **BYTE-EXACT cross-check (the honest gate, `ONCARD_MEASURE_PLAN.sh:146-148`):** with `temperature 0` +
  `ignore_eos`, the tree's greedy text MUST be **byte-identical** to the native depth-3 baseline
  (`glm52-mtp-bsgt1`) for the same prompt — the tree only changes HOW MANY tokens commit per step, never
  WHICH. Diff the two streams; any divergence is a verify/accept/KV bug → STOP. This is the test that the
  pollution/re-seed fix has actually fixed the committed-KV loop, and it cannot be faked by a high accept.

Decision rule: **ship-readiness requires A AND B AND byte-exact.** History says B currently fails.

---

## 4. Expected tok/s if accept holds

`tok/s ≈ accepted_len ÷ step_time`. The step is **two device-serial forwards** under `commit-direct`:
- Pass A = the bs=Tsum int4-fused MTP-verify forward (~**137 ms** per the lever notes / MTP_VERIFY_FUSED_FIX).
- Pass B = the leashed re-decode over the accepted chain (`hpu_model_runner.py:7040-7115`) — **doubles the
  step** (≈ another ~137 ms, modeled), because it is a second full prefill-shaped forward each step.

| accept-len | Pass A only (~137 ms) | Pass A + Pass B (~274 ms, commit-direct) |
|-----------:|----------------------:|-----------------------------------------:|
| 2.26 (native ref) | ~16.5 tok/s | ~8.2 tok/s |
| 2.85 (target)     | ~20.8 tok/s | **~10.4 tok/s** |

- Against the native single-stream baseline of **~14.5 tok/s**, the realistic `commit-direct` continuous
  serve (with Pass B) is **flat-to-slower** unless Pass B is eliminated or overlapped.
- The optimistic ceiling (Pass A only, i.e. a real scratch→committed KV commit replacing Pass B) is
  **~20 tok/s (≈1.3-1.4×)**. This matches `memory/tree-verify-dsa-blocked.md` ("ceiling ~20 tok/s, could
  be flat/slower") and `ONCARD_MEASURE_PLAN.sh:140-152` ("the tree alone caps ~23 tok/s; 36-44 needs tree ×
  ENGINE"). The 40+ single-stream prize is **not** reachable on this lever alone.

---

## 5. GO / NO-GO recommendation

**NO-GO as a shippable-win cycle. Conditional GO for exactly ONE diagnostic cycle** if (and only if) the
operator wants to close out the committed-KV-loop bug with a decisive coherence read.

Rationale:
- **Correctness is unproven and last-known-bad.** The lever has NEVER been text-verified; the last recorded
  on-card state is scrambled output at a FALSE-high accept, with the bug isolated (but not fixed) to the
  re-seed / committed-KV loop. The pollution fix + its scratch-KV redirect did not cohere
  (`memory/tree-verify-dsa-blocked.md`).
- **EV is modest even if fixed.** Pass B doubles the step → realistic `commit-direct` is flat/slower;
  best-case (Pass-A-only with a real KV commit) is ~20 tok/s ≈ 1.3×. Not the 40+ single-stream prize, which
  belongs to the engine lane / MMEL rebuild.
- The banked win from this whole push is elsewhere: routed-BSGT1 +15% concurrency
  (`memory/glm52-concurrency-routed-bsgt1-win`).

If a cycle is spent, the highest-information run is the **depth-1 + trace** isolation
(`MODEL_ENV_EXTRA="-e HPU_TREE_COMMIT_DEPTH1=1 -e HPU_TREE_TRACE=1"`): if depth-1 (single-token commit) is
STILL garbage, the bug is definitively the committed-KV reconciliation the next step reads — use the
`[TREE-TRACE readA]` vs `[TREE-TRACE commit]` slot comparison (`hpu_model_runner.py:6934-6945`,
`:7128-7134`) to confirm whether `READ(ctx_len-1)` matches the prior step's commit WRITE slot, plus chase
the recurring "1" token (a node-index/position leaking into the token stream).

### Single biggest risk
**The FALSE-garbage signal.** Accept-len reads ~2.85 (above native 2.26) on scrambled output because the
verify accepts against a self-corrupted context. **Never call this lever ready on accept-len alone** — the
coherence + byte-exact gate (§3) is mandatory and is exactly the gate the prior teardown happened before
applying. A green accept number is the trap that makes this look done when it is not.

---

### Key files (all absolute)
- `$HOME/AI/vllm-gaudi-patch/v1/spec_decode/hpu_eagle_tree.py` — proposer + pollution fix (`:395-408`),
  re-seed (`:99-153`), trace (`:105-114`, `:411-421`).
- `$HOME/AI/vllm-gaudi-patch/worker/hpu_model_runner.py` — consume gate (`:6859-6889`), Pass A verify
  (`:6891-7011`), commit-direct Pass B (`:7040-7142`), KVCOMMIT branches (`:7024-7039`).
- `$HOME/AI/hpu-dsa-ext/hpu_dsa_ext/tree_verify_bias_authoritative.py` — the FSDPA fix (`register()`
  `:80-122`); wired at `$HOME/AI/hpu-dsa-ext/hpu_dsa_ext/__init__.py:115-116`.
- `$HOME/AI/models/glm52-mtp-tree-fix.env` — the consolidated verify config.
- `$HOME/AI/mmel/tree_verify/{tree_build,tree_verify,tree_serve_hook}.py` — card-free tree machinery
  (`build_tree_full_bias` past-mask at `tree_serve_hook.py:427-499`).
- `$HOME/AI/mmel/tree_verify/ONCARD_MEASURE_PLAN.sh` — the dry/RUN_ONCARD bring-up + A/B plan.
- `$HOME/AI/glm52/{client_itl.py,serve_accept_glm52.py}` — tok/s ITL client + accept harness
  (note: accept harness reads spec_decode counters the tree path does NOT increment — use `[TREE-ACCEPT]`).
