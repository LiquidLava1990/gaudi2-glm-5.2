# Native MTP-head self-feed dump — the HEAD-TTT OPTION A unblock (capture hook + on-card path)

> ## ✅ 2026-06-23 — v6: the RESIDUAL-vs-NATIVE objective (the on-card NO-OP, root-caused + fixed)
> **On-card binding test:** clean serve-ab (alpha verified A=0.000, B=1.000) → arm A (native) and arm B
> (adapter alpha=1) BOTH accept-len **2.339, 440 steps — IDENTICAL**. The adapter is a NO-OP at serve. The
> +28% proxy did NOT translate. **CAUSE (confirmed analytically):** the v5 dump captured native DRAFTS but
> NOT native LOGITS, so the adapter trained as a STANDALONE predictor (argmax(adapter)≈target) — but it is
> WIRED as a RESIDUAL (`argmax(native_logits + alpha*adapter_logits)`). A standalone-CE adapter added to
> CONFIDENT native logits flips ~0% at alpha=1 (proven: standalone-99.9%-acc adapter → 0% flips → sum accept
> == native). The proxy measured the WRONG objective.
> **THE FIX (v6):**
> - **Capture native's DEPTH-1 TOP-K logits+ids** (`HPU_MTP_SELFFEED_NLOG_TOPK=64`, ~0.1 GB; full V is 46 GB)
>   by teeing the MTP head's `compute_logits` during propose (`hpu_eagle` L66). New dump keys
>   `native_topk_logits[N,Kn]`, `native_topk_ids[N,Kn]` (v5 token-stream keys kept).
> - **Train the TRUE residual objective** (`ttt_train.residual_loss`): CE over {native top-K ∪ target} using
>   the SUM logits `native + adapter` → the adapter learns a CALIBRATED shift that FIXES native-WRONG cases
>   without breaking native-RIGHT. `alpha` is FROZEN at 1.0 during training (free alpha just sharpens the
>   train CE → over-corrects); an L2 (`--res-reg`, default 0.02) keeps the residual calibrated. Gates on
>   `residual_accept` (the real serve metric: argmax(native+adapter) vs argmax(native)) on HELD-OUT.
> - **bs=1 dump** (`max-num-seqs 1`) to match the single-stream serve regime (native a1 at bs=1 ≈0.7 vs the
>   batched 0.40 the v5 dump used).
> - **CARD-FREE proof:** untrained adapter = no-op (|sum−native|≈1.4pp); after residual training the SUM
>   LIFTS above native on a clean HELD-OUT test (native 36.2% → sum 39.1%, +3.0pp; in-sample +15pp); the
>   gate's best-val model carries the lift; the FINAL verdict says "LIFTS native (ship; sweep serve alpha)".
>   Full chain (hook native-topk capture → 7-key schema → load_verify_steps → _train_residual) validated.
> - **The serve wiring was CORRECT all along** (`mtp_residual_adapter.py` L169: `summed = native +
>   alpha*ares`); only the TRAINING objective was wrong. Never-regress floor intact (alpha=0 == native).
> - **Honest caveat:** the held-out LIFT MAGNITUDE on the synthetic is modest; the real lift is the on-card
>   empirical result (depends on whether the seed hidden carries the signal to predict native's corrections).
>   The objective + gate are now CORRECT (vs the guaranteed-no-op v5 proxy). On-card: train-adapter (v6 dump),
>   then serve-ab sweeping HPU_MTP_ADAPTER_ALPHA ∈ {0.5,1,1.5,2}; ship only if accept-len beats native.

**What this delivers (card-free, this run):** the missing CAPTURE that unblocks HEAD_TTT.md §4 OPTION A —
a flag-gated hook that taps the native GLM-5.2 MTP head's `propose()` path and dumps, per on-policy decode
step, the exact tuples needed to (a) MEASURE the native head's self-feed drift `dd` off-card, and (b) TTT a
seed-matched head/adapter on the head's REAL drift. Every prior dump held the TARGET's distribution and
observed NOTHING about the native head's own drafts; this is the first capture of the drafter's self-feed.

**Date:** 2026-06-22 (built) / **2026-06-23 (TWO capture bugs found on the first real on-card dump + fixed).**
**CARD-FREE built + validated.** The on-card steps are HANDED OFF (scripts below), not run here (single-tenant
card; HARD SAFETY). Does NOT edit `HEAD_TTT.md` / `head_ttt_projection.py`.

> ## ⚠️ 2026-06-23 — the first on-card dump caught a SECOND (deeper) bug + corrected the accept anchor
> The on-card dump RAN. The serve's own vLLM metrics showed the native head WORKING ("Per-position
> acceptance rate: 0.44, 0.13, 0.04", accept-len ~1.5) — but the analyzer on the shard reported a1≈0.44%
> (~random). NOT a dead head: a **capture↔analyzer misalignment** that the `last_token_indices` seed fix
> (bug #1) did not cover. Root cause (proven on the persisted shard `/mnt/data1/recipe_cache/mtp_selffeed/
> shard_00000.pt`, 4103 steps, by exhaustive offset/transpose/regroup sweep — NO shift recovered the serve
> rate): the dump captured ONE seed per decode STEP (`target_ids` via `last_token_indices`), but each step
> commits **1+accepted TOKENS**, so the seed stream sorted by step is a **variable-stride SUBSAMPLE** of the
> real generation (decoding it gives jumbled text). The analyzer's cross-step join `native_draft[i,j] ==
> target_ids@(pos+1+j)` therefore compared drafts against the WRONG tokens → ~random.
> **THE FIX (2026-06-23):** capture the rejection sampler's per-step signal — `target_verify[N,K+1]` (the
> committed grid = the TARGET's argmax per draft slot) + `accepted[N]` (= `valid_count-1`, both already on
> the runner under async-spec). Per-depth accept is then **per-step, self-contained**: `a_{j+1} =
> mean(accepted>j) = mean(native_draft[:,j]==target_verify[:,j])`. The cross-step positional join is
> abandoned. CARD-FREE proof: synthetic dump planted [0.44,0.13,0.04] → analyzer recovers [0.4414,0.1277,
> 0.0395] by BOTH forms (they agree). This also fixes TTT: the trainer now trains PER STEP against
> `target_verify` (the serve's acceptance label), not the broken seq-contiguity next-seed token.
>
> ## ✅ 2026-06-23 — v5: the WALL-FREE token-stream capture (the spec-decode signal is DEAD; pivot won)
> After 4 rounds chasing the spec-decode accept signal (cross-step join → async grid → rejection tee →
> engage-async), on-card proof showed `use_async_spec_decode` is **None even with HPU_ASYNC_SPEC=1 +
> --async-scheduling** — the async-spec path genuinely will not engage for deepseek_mtp on this build, so
> `target_verify`/`_async_spec_grid` is a permanent WALL. **The pivot (coordinator's, correct): drop the
> spec signal entirely.** For temp=0 GREEDY decode the committed token at any absolute position p IS the
> target's argmax there — and the dump ALREADY captures the real parts (the DBG confirmed `seed_hidden`,
> `seed_tok0`, `draft0` are all real). So v5 captures ONLY the model-output token stream: per decode step
> per request — `seed_token`, `seed_hidden`, `native_draft[K]`, the **TRUE absolute token position**
> (`decode_data.position_ids[last_token_indices]`, runner L7105 — NOT a per-step counter), and a stable
> `req_id`. The accept LABEL is **reconstructed OFF-CARD** (`native_selffeed_accept.py`): group by `seq_id`,
> sort by absolute position, fill the gap between consecutive seeds (gap = accepted+1) with the accepted
> drafts → a GAPLESS `token[r,p]` → `a_k = mean(native_draft[r,p,k-1] == token[r,p+k])` (the serve's greedy
> per-position accept) and `label[r,p,k]=token[r,p+k]` (the adapter's full TTT target, 100% of rows).
> - **Schema (v5):** `hidden, target_ids, native_draft[K], positions(ABSOLUTE), seq_ids`. No async-spec, no
>   rejection_sample tee, no `target_verify`/`accepted` (all removed). Dump env: no `HPU_ASYNC_SPEC` / no
>   `--async-scheduling`. The hook reconstruction is REQUIRED-absolute-position (LOUD-skips if missing — no
>   silent per-step-counter fallback, which was the original subsample bug).
> - **CARD-FREE proof:** simulated realistic greedy spec-decode capture (seeds at gap'd positions + drafts)
>   → analyzer reconstructed the gapless stream (8958 positions from 5981 subsampled seeds) and recovered
>   `[0.4409, 0.1328, 0.0428]` vs planted `[0.44,0.13,0.04]`, accept-len 1.502; the FULL chain through the
>   REAL hook `_capture`→`_flush`→analyzer + the adapter train (reconstructed labels) + eval all pass; the
>   measured-native floor comes out a1=44.6% on a planted-0.44 stream.
> - **THE ONLY proof that counts is on-card:** the DBG must show `abs_pos0=…` advancing by accepted+1 (not a
>   step counter), and `derive` → a1~0.44. The hook LOUD-skips if absolute position is unavailable.
>
> ## ⚠️ (superseded) 2026-06-23 — v1-v4: the accept signal needs the ASYNC-SPEC path (FAILED on-card)
> The accept signal (`target_verify`/`accepted`/`target_argmax`) was None/-1 sentinels (a1=0) across the
> first re-dumps. Root cause (`platform.py` L248-253): the platform ENABLES async-spec ONLY when BOTH
> `--async-scheduling` AND `HPU_ASYNC_SPEC=1`; with either missing it forces async OFF for spec →
> `use_async_spec_decode=False` (`hpu_model_runner.py` L1305) → the runner NEVER populates
> `_async_spec_grid`/`_async_spec_valid_count` (L4469/4475, inside `if use_async_spec_decode`) → the capture
> read None. The DBG showed real `draft0` (the hook WAS wrapped/drafting) — only the grid was missing.
> - **v3 (FAILED on-card):** detoured to tee the grid from `rejection_sample`'s return (claimed
>   async-independent). The tee INSTALLED (banner ×8) but its grid state still read None at propose time
>   on-card — the sync rejection grid was not reachable as assumed. Demoted to a documented FALLBACK.
> - **v4 (THE FIX) = engage the documented async path:** dump env now sets BOTH `HPU_ASYNC_SPEC=1`
>   (`MODEL_ENV`) AND `--async-scheduling` (`VLLM_ARGS`) → `use_async_spec_decode=True` → the spec block
>   stashes `_async_spec_grid` ([num_seqs,max_spec+1] committed grid) + `_async_spec_valid_count`
>   ([nd]=accepted+1). The hook reads `_async_spec_grid` as PRIMARY (grid=`target_verify`,
>   accepted=`valid_count-1`), the `rejection_sample` tee as FALLBACK + the full `target_argmax` source, and
>   logs `accept-signal source={async_grid|rejection_tee|none}` per step so the on-card DBG is
>   self-diagnosing. Device grid → `.cpu()` after `mark_step()`.
> - **Seed stays aligned on the async branch (the critical re-check):** async `prepare_inputs` uses
>   `num_accepted = valid_count`; the hook's re-run passes the SAME `_async_spec_valid_count`, so
>   `last_token_indices[i] = i*step + accepted_i` (= `i*step + valid_count_i-1`) — the captured
>   seed_hid/seed_tok align 1:1 with `draft_token_ids[:nd]`. Verified card-free (8-way batch, exact match).
> - **CARD-FREE proof:** drove the async-path grid+valid_count through the REAL hook
>   `_capture`→`_flush`→analyzer → recovered a1=43.2% with **0 sentinels** + `target_argmax` 100% labeled.
> - **THE ONLY proof that counts is the on-card DBG** showing `verify0`/`accepted0` ≠ -1 and
>   `source=async_grid`. If async STILL doesn't populate the grid, the source-log will say so (the next
>   diagnostic step is then the rejection-sampler call path, but the async path is the documented consumer).
>
> ## ⚠️ The accept ANCHOR was a back-fit, not a measurement — corrected
> The "native a1=0.69 / accept-len 2.26" in HEAD_TTT/HEAD_ACCEPT_MAX was **back-fitted from an assumed 2.26**
> (HEAD_TTT.md:207 says so explicitly), never measured. The serve's REAL per-position accept is
> **[0.44, 0.13, 0.04] → accept-len ≈ 1.50** (matches the serve's logged mean). So: (a) the **0.65-0.73
> derive-gate band is WRONG** — relaxed to "≥~0.40 at this max-num-seqs=8 serve; <0.05 == broken dump"; and
> (b) the **2.26 ship-bar is an unmeasured/optimistic anchor** — the honest bar is "beat the MEASURED native
> accept-len (~1.50) by a clear margin," with native-floor protection. The TTT lever now has a REAL baseline
> to lift, which is the genuine deliverable of this whole effort. (a1≈0.44 may rise a few pts at bs=1; a
> bs=1 re-dump can pin that anchor, but the lever is the same.)

---

## 1. The tap point (verified against the on-card runner + proposer)

**Hook:** `$HOME/AI/hpu-moe-ext/hpu_moe_ext/native_selffeed_dump.py` (NEW). Registered in
`hpu_moe_ext/__init__.py register()` right after `decode_dump_patch.install()`, mirroring that hook's
gate + structure exactly. **Gated `HPU_MTP_SELFFEED_DUMP=1`; OFF by default = byte-identical to stock**
(the wrapped methods short-circuit on the env gate before any work).

**Tap = `HPUModelRunner.propose_eagle_decode`** (the runner method that builds the drafter inputs and calls
`self.drafter.propose`), in `$HOME/AI/vllm-gaudi-patch/worker/hpu_model_runner.py` ~L6781-6836. The
hook wraps it: after the original returns the native head's drafts, it re-derives the SAME seed gather
(host-cheap index ops, NO second model forward), does `htorch.core.mark_step()` (flush the replay so the
device tensors hold the live per-step values, not the frozen `disable_tensor_cache` buffers), then captures.
This site is chosen because at the end of `propose_eagle_decode` every needed quantity is already aligned,
decode-only by construction (prefill has a separate `propose_eagle_prefill` path), and on the host side of
the per-step boundary:

| captured | source in `propose_eagle_decode` | what it is |
|---|---|---|
| **seed hidden** | `target_hidden_states` (L6828→L6831, unsqueeze(1)) = `hidden_states[hidden_states_indices]` | the EXACT `[nd,1,H]` the native head drafts FROM. native MTP ⇒ `use_aux_hidden_state_outputs=False` ⇒ width **H=6144** (the final hidden, NOT the 3H EAGLE-3 aux) |
| **seed token** | `target_token_ids` (L6821) = `decode_sampled_token_ids[hidden_states_indices]` | the committed token at this step (what the head drafts from) |
| **seed token** (FIXED) | `target_token_ids.view(-1)[last_token_indices]` | `[nd]` = the PER-REQUEST seed (the row `propose()` itself seeds from). NOT `hsi[:nd]` (bug #1). |
| **native drafts** | the RETURNED `draft_token_ids` (`[:num_decodes]`) | `[nd, K]` = the native head's OWN argmax at draft depths 1..K |
| **accept signal** (FIXED, bug #2) | `_async_spec_grid[:nd]` + `_async_spec_valid_count[:nd]-1` | `[nd,K+1]` rejection grid + `[nd]` accepted-count = the serve's per-step acceptance (the measurement) |
| **full TTT label** (FIXED, bug #2) | `target_probs.argmax(-1)` teed from `rejection_sample`, `view(nd,-1)` | `[nd,K]` = the TARGET's argmax per slot incl. reject-slot corrections (the LIFT signal for TTT) |
| **seq_id / position** | `self.input_batch.req_ids` (decode-first) | per-request STEP grouping, same semantics as `decode_dump_patch` |

Two tap sites, both gated + teed (no re-forward, no math change ⇒ byte-identical when the dump is OFF):
(1) `propose_eagle_decode` (seed/drafts/grid/accepted), (2) `rejection_sample` (full target argmax). Capture
is non-warmup + rank0-only + decode-only. LOUD on: draft not 2-D (multi-cand/tree — unsupported), K drift,
seed-row shortfall, missing `propose_eagle_decode` (runner drift), or grid unavailable (non-async serve →
accept sentinel -1). The stale-recipe guard (`containers.sh`) watches `hpu-moe-ext/`, so editing the hook
AUTO-wipes the recipe; the dump script ALSO force-wipes.

## 2. The dump schema (strict SUPERSET of `mtp_dump` ⇒ `ttt_train.py` reads it as-is)

One shard = `torch.save` of:

| key | shape | dtype | meaning |
|---|---|---|---|
| `hidden` | `[N, H]` (H=6144) | f32 | the native head's SEED input hidden (n_aux=0 seed) |
| `target_ids` | `[N]` | i64 | committed/seed token at each step (the on-policy committed sequence) |
| **`native_draft`** | `[N, K]` (K=3) | i64 | the native head's OWN drafts at depths 1..K (per STEP) |
| **`target_verify`** | `[N, K+1]` | i64 | **(2026-06-23 fix)** the rejection grid = TARGET's committed tokens this step (accepted slots only; reject/trailing == -1) |
| **`accepted`** | `[N]` | i64 | **(2026-06-23 fix)** #drafts accepted this step = `valid_count-1`; the ground-truth accept count |
| **`target_argmax`** | `[N, K]` | i64 | **(2026-06-23 fix)** FULL per-slot target argmax = the COMPLETE TTT label (incl. the correction at reject slots that `target_verify` masks) |
| `target_ids` | `[N]` | i64 | the per-STEP SEED token (one token/step; **a variable-stride subsample**, NOT the per-token stream) |
| `positions` | `[N]` | i64 | per-request STEP counter (a step index, not a token position) |
| `seq_ids` | `[N]` | i64 | per-request id (for TTT run grouping) |

**Per-depth accept is measured PER STEP** (the 2026-06-23 fix): `a_{j+1} = mean over steps of (accepted > j)`
`= mean(native_draft[:,j] == target_verify[:,j])` — exactly the serve's "Per-position acceptance rate".
The OLD cross-step join (`native_draft[i,j] == committed@(p+1+j)`) was **WRONG** — `target_ids` is the
per-step seed (a subsample), so `p+1+j` doesn't point at the j-th token after the seed → ~random rates
(the bug the first on-card dump caught). The dump carries NO topk; TTT uses **hard-CE on `target_argmax`**
(the full per-slot label).

**Off-card analyzer** (NEW, validated): `$HOME/AI/head_factory/factory/native_selffeed_accept.py` —
reports the native head's `a1..aK`, served accept-len `1 + a1 + a1*a2 + …`, and the fitted multiplicative
drift `dd` (geo-mean `a_{j+1}/a_j`). This **turns HEAD_TTT's `dd=0.819` FIT into a MEASUREMENT** and gates
that `a1` lands in the native band (~0.65-0.73) or the dump is bad (int4 leak / unhealthy serve).

## 3. The three ready on-card commands (HANDED OFF — do NOT run from a CPU agent)

Orchestrator runbook: `$HOME/AI/head_factory/glm52/native_selffeed_runbook.sh` (steps run SERIALLY;
the card is single-tenant). Free the card (`./containers.sh off ...`) between serve and train steps.

```bash
# (1) DUMP — serve the fp8 MTP graft + the native_selffeed hook, drive the on-policy corpus (temp=0 greedy):
bash head_factory/glm52/native_selffeed_runbook.sh dump
#     -> serves models/glm52-mtp-selffeed-dump.env (fp8 graft, NOT int4; deepseek_mtp d3 + HPU_MTP_SELFFEED_DUMP=1)
#        force-wipes the recipe, pushes corpus.py 600 (>=150k native decode steps),
#        writes shards {hidden, target_ids, native_draft[3], positions, seq_ids} -> /mnt/data1/recipe_cache/mtp_selffeed

# (2) DERIVE — OFF-CARD gate: MEASURE the native head's a1..aK + dd (a1 must be ~0.65-0.73 or STOP):
bash head_factory/glm52/native_selffeed_runbook.sh derive

# (3) TRAIN — on-card TTT, warm-start head_d1.pt (n_aux=0 native-final-hidden head), unroll K self-feed steps
#     along the head's OWN measured drift  (ensure the serve is OFF first):
bash head_factory/glm52/native_selffeed_runbook.sh train
#     -> /opt/hf/factory/ttt_train.py --config config.train.d1.host.json --warm-start head_d1.pt
#        --ttt-steps 3 --hard-w 1.0 (no topk in the native dump) -> head_factory/glm52/head_native_ttt.pt

# (4) EVAL — OFF-CARD ship gate: eval_head --self-feed; ship ONLY if accept-len > 2.26 AND dd improved:
bash head_factory/glm52/native_selffeed_runbook.sh eval
#     -> if accept-len < 2.26: KEEP NATIVE (floor rule).
#        if it beats native: stack the WINNER tree on the native fp8 MTP lane (HEAD_ACCEPT_MAX §5):
#        HPU_TREE_VERIFY=1 HPU_TREE_WIDTHS=4,2,2,1 HPU_TREE_BUDGET=32  on glm52-mtp-fp8other-d3 (fp8, NOT int4).
```

## 4. Honest scope of the on-card train (the remaining build)

HEAD_TTT.md A.2's true OPTION A is a residual ADAPTER wired INTO the native-head forward — a serve-side
change that is **NOT yet built**. STEP 3 trains the closest card-runnable proxy: a seed-matched `n_aux=0`
head TTT'd on the NATIVE head's MEASURED drift. This is a strict improvement over the dead from-scratch lane
(it is fit to the real native trajectory, and its self-feed unroll is now validated against the native head's
own drafts via the dump), but if it still loses to native at eval, the remaining lever is the on-card adapter
wiring (A.2). The **DUMP + DERIVE** steps are the genuine unblock either way: they deliver the first
measurement of the native head's `dd` and the on-policy data to train against it.

## 4b. CRITICAL FIX — the seed-gather bug (2026-06-23, found by source-verifying the tap)

**The hook as first written captured the WRONG seed rows** and would have silently corrupted every dump
(near-random a1, misaligned with `native_draft`). Found + fixed this run by tracing the real runner source.

- **The bug:** the hook gathered the seed via `hidden_states[hidden_states_indices]` then took `[:num_decodes]`.
  But `hidden_states_indices` (hsi) returned by `drafter.prepare_inputs` is the **FLAT drafter-grid** gather,
  length `num_decodes*(max_draft+1)` with `-1` padding for rejected slots — **NOT one row per request.**
  `[:num_decodes]` therefore grabs the first `num_decodes` rows of the *early requests'* draft-expansion grid
  (e.g. for an 8-way decode it captured rows `[0,1,31,31,4,5,6,31]` instead of the true per-request seeds
  `[1,6,8,15,19,20,25,30]`), **misaligned with `draft_token_ids[:num_decodes]`** (which IS per-request).
- **The fix:** `prepare_inputs` ALSO returns `last_token_indices` (lti) — the **per-request** seed row
  (len == `num_decodes`), the exact row `propose()` itself seeds from (`hpu_eagle` L65/76/83) and the row
  aligned 1:1 with the returned drafts. The hook now gathers `seed_tok`/`seed_hid` at `lti`, not `hsi[:nd]`.
- **Proven CARD-FREE** (mirrors the runner + `hpu_eagle.prepare_inputs` index math byte-for-byte):
  the buggy gather matches the true per-request seed in **0/4** cases (varied/all-accept/all-reject/nd=8);
  the lti fix matches in **4/4** — AND on the **async (`num_accepted`) branch** the dump env actually uses
  (`--async-scheduling`+spec ⇒ `use_async_spec_decode=True`), where the seed row is `i*step + accepted_i`.
- **Also verified side-effect-free:** `hpu_eagle.prepare_inputs` is PURE (builds index lists + new tensors,
  returns `common_attn_metadata` unchanged, no model forward, no KV write), so the hook's re-run is inert;
  the async path re-`.tolist()`s the tiny `[nd]` `_async_spec_valid_count` (a redundant warm re-sync, ~8 ints,
  negligible). The signature bind is correct: `prepare_inputs(...,num_accepted=None)` has 4 params after self,
  so the hook's `len>=4` branch fires and passes `async_vc`, matching the live call.

## 5. Card-free validation done (triple-checked)

- `py_compile` clean: `native_selffeed_dump.py` (incl. the seed-gather fix), `native_selffeed_accept.py`,
  patched `__init__.py`, `ttt_train.py`, `eval_head.py`.
- **Seed-gather fix proven** (§4b): buggy 0/4, fixed 4/4 sync + async branch (index-trace vs the real source).
- **Full chain re-validated on the FIXED schema:** synthesized a schema-faithful native dump with the
  correct seed alignment, planted a1/a2/a3 = 70/45/20% → analyzer recovered 71.3/45.7/21.6% (MC noise);
  `ttt_train.build_seqs` grouped it (have_topk=False ⇒ hard-CE), `ttt_loss` finite + differentiable
  (grad-norm>0, all finite); `eval_head._build_seqs` read the same schema. STEP-3/STEP-4 paths exercised.
- `bash -n` clean: `native_selffeed_runbook.sh`; env file sources with all keys
  (`HPU_MTP_SELFFEED_DUMP=1`, `HPU_MTP_FP8_GRAFT=/models/glm52-fp8-l78`, `deepseek_mtp`).
- Analyzer validated on TWO synthetic schema-faithful dumps: (i) planted a1=1.0/a2=0.5/a3=0.0 → derived
  exactly (accept-len 2.50, dd 0.50); (ii) **harder** — 2 seqs, a position GAP, rows SHUFFLED, planted
  a1=0.70/a2=0.40/a3=0.15 → recovered 69.8/36.3/11.8% across the correct **3 contiguous runs** (the gap
  split seq0 in two), proving the lexsort regroup + contiguity-break + per-depth masking are sound.
- `ttt_train.py` confirmed to READ the native dump schema (`_load_shards(..., n_aux=0)` → `hidden[N,H]`,
  `target_ids`, `positions`, `seq_ids`; no topk → hard-CE), and the trainer self-test runs end-to-end.

## 5c. A.2 RESIDUAL ADAPTER — the deep single-stream lever (2026-06-23, CARD-FREE BUILT)

Now that the seed-matched proxy trained to ~35% depth-1 (BELOW the measured native ~44%), the real lever
is the A.2 residual adapter: a thin lift wired INTO the native MTP head's draft path that can only IMPROVE
on native (never regress). Built card-free, ready to train on the clean re-dump's `target_argmax`.

- **Architecture** (`head_factory/factory/residual_adapter.py`): a `ResidualAdapter` = the proven `DraftHead`
  body + a learned scalar `alpha` gate. Its logits are **ADDED** to the native head's logits before argmax:
  `committed_draft = argmax(native_logits + alpha*adapter_logits)`. It runs in PARALLEL on the SAME seed the
  native head drafts from (the dumped `hidden` + committed token), self-feeding its OWN hidden at depth 2..K
  — so the per-step `target_argmax` trainer (`ttt_train.py --adapter`) trains it EXACTLY as it serves.
- **Never-regress GUARANTEE (proven):** serve knob `HPU_MTP_ADAPTER_ALPHA=0` ⇒ residual logits EXACTLY 0 ⇒
  served draft == native byte-exact. The binding ship gate is the on-card A/B (adapter ON vs alpha=0); worst
  case we ship alpha=0 == native. (alpha=0 → 0 residual is asserted card-free.)
- **Serve wiring** (`hpu_moe_ext/mtp_residual_adapter.py`, gate `HPU_MTP_ADAPTER=<adapter.pt>`, OFF=stock):
  wraps `HpuEagleProposer.propose`; at entry seeds the adapter from `target_hidden_states[last_token_indices]`
  + `target_token_ids[last_token_indices]`, then for the duration of that propose call monkeypatches
  `self.model.compute_logits` to return `native + alpha*adapter`, advancing the adapter's self-feed by the
  SUMMED argmax (the committed draft) each depth. Restored after; never raises into the serve. fp8-rounds the
  body linears at load (no bf16). Card-free-validated: drafts == argmax(native+alpha·adapter) at every depth;
  alpha=0 == native; self-feed advances (seed → own hidden) matching `verify_unroll_loss`.
- **Training** (`ttt_train.py --adapter --alpha-init 1.0 --warm-start head_d1.pt`): reuses the per-step
  verify-label path; body warm-starts from `head_d1.pt`, alpha trains off 1.0. The run prints the MEASURED
  NATIVE floor (the bar, ~1.50) each epoch. CARD-FREE-validated: alpha=0 identity, body warm-start (0 missing),
  train→save→serve-reload→fp8 all pass; on a learnable target the adapter lifts 0.3% → 44%.
- **Serve env**: `models/glm52-mtp-adapter.env` (native fp8 MTP graft + adapter gate, `max-num-seqs 1`
  single-stream). Runbook steps: `train-adapter` (on-card) + `serve-ab` (on-card A/B: ON vs alpha=0).

## 6. Files

- **NEW hook (flag-gated, OFF=stock):** `hpu-moe-ext/hpu_moe_ext/native_selffeed_dump.py`
  (+ one-line register in `hpu-moe-ext/hpu_moe_ext/__init__.py`). **2026-06-23: seed-gather FIX + accept-signal
  (`target_verify`/`accepted`/`target_argmax`) + rejection_sample tee.** The recipe guard watches
  `hpu-moe-ext/` so edits auto-wipe the recipe on next serve.
- **NEW A.2 adapter (CARD-FREE):** `head_factory/factory/residual_adapter.py` (the `ResidualAdapter`),
  `hpu_moe_ext/mtp_residual_adapter.py` (serve wiring, + register in `__init__.py`),
  `models/glm52-mtp-adapter.env` (serve env), `ttt_train.py --adapter` (training), runbook
  `train-adapter`/`serve-ab` steps. Serve gate `HPU_MTP_ADAPTER` (OFF=native), `HPU_MTP_ADAPTER_ALPHA`
  (0=native floor / A-B knob).
- **NEW off-card analyzer:** `head_factory/factory/native_selffeed_accept.py`.
- **NEW dump-serve env:** `models/glm52-mtp-selffeed-dump.env` (fp8 MTP graft + hook + head_factory mount).
- **NEW orchestrator runbook:** `head_factory/glm52/native_selffeed_runbook.sh` (dump/derive/train/eval).
- **Reused (read-only / hand-off):** `head_factory/factory/ttt_train.py`, `head_factory/factory/eval_head.py`,
  `head_factory/glm52/config.train.d1.host.json`, `head_factory/glm52/head_d1.pt`,
  `models/glm52-mtp-fp8other-d3.env`. **Untouched (owned by other lanes):** `mmel/HEAD_TTT.md`,
  `mmel/head_ttt_projection.py`.
- **Dump dir:** `/recipe_cache/mtp_selffeed` → host `/mnt/data1/recipe_cache/mtp_selffeed`.
