# VALIDATION_READY — the ONE gate to run after ANY MoE/engine/dequant lever change

**Purpose.** The single, ready, churn-safe on-serve validation run that proves a lever
change **did not break coherence or quality**. Run it after **every** KBUCKET /
fp8-direct / tree-verify / engine / dequant change before trusting that lever's tok/s.
A fast config that has silently lost coherence is worse than no change — this is the
gate that catches it.

It binds two card-free-validated harnesses to a live serve:

1. **GENERALITY** — `generality_sweep.py`: the ONE megakernel set resolves + the
   per-family node-plans (incl. the Qwen3 **GQA** attention chain) are self-consistent
   for all 4 families. Card-free, **green**. Promotes to silicon A/B per family.
2. **QUALITY** — `eval_quality.py`: reasoning pass-rate + coherence+degeneration +
   perplexity, **A/B vs the int4 baseline**. Proves the served config is *good*, not
   just fast + byte-exact to a quantized reference.

> Companion to `GENERALITY.md`, `EVAL_QUALITY.md`, `VALIDATION_RUNPLAN.md`. Where an
> emitted/illustrative command differs from what is *runnable today*, **this file
> wins** and flags the gap. Read `VALIDATION_RUNPLAN.md` for the full per-family
> on-card step list + the churn-safety rules; this file is the **lever-gate TL;DR**.

---

## 0. STATUS — verified card-free 2026-06-22 (re-run any time, no card)

| harness | check | result |
|---|---|---|
| generality | `py_compile generality_sweep.py` | **OK** (m3calib, py3.14) |
| generality | full sweep (torch CPU) | **exit 0** — all 5 families clean; **Qwen3 GQA attn gate now GREEN** (was SKIP) |
| generality | `--no-routing` (torch-less) | **exit 0** |
| generality | adversarial: GQA dim-drift + corrupted GQA chain | **both FAIL LOUD** (gate has teeth) |
| **GQA oracle** | `gqa_decode_oracle.py` (4th-family attn, NEW) | **exit 0** — dense==materialized 0, fp32 chain 0, bf16 5.0e-3 (<1e-2), paged-gather exact |
| **GQA oracle** | adversarial: wrong rope/broadcast/norm-order | **all CAUGHT** |
| **GQA capture** | `capture_gqa_island.py --self-test` (NEW) | **exit 0** — comparand correct |
| quality | `py_compile eval_quality.py` | **OK** |
| quality | `eval_quality.py --self-test --ab` | **exit 0** — good PASSES, bad FAILS, A/B flags B |
| quality | unreachable endpoint | **exit 2** (distinct from served-but-bad = exit 1) |

**Re-run the whole readiness suite (card-free) before any device step:**
```bash
cd $HOME/AI/mmel
$HOME/.venvs/m3calib/bin/python -m py_compile \
  generality_sweep.py eval_quality.py gqa_decode_oracle.py capture_gqa_island.py
$HOME/.venvs/m3calib/bin/python generality_sweep.py            # exit 0 expected
$HOME/.venvs/m3calib/bin/python gqa_decode_oracle.py           # exit 0 expected
$HOME/.venvs/m3calib/bin/python capture_gqa_island.py --self-test  # exit 0
$HOME/.venvs/m3calib/bin/python eval_quality.py --self-test --ab   # exit 0 expected
```

---

## ⚠️ CHURN-SAFETY (non-negotiable — read before touching the card)

From hard-won box state (memory: gaudi-kernel-affinity-deadlock,
gaudi-fabric-defect-rma, gaudi-scaleout-nic-lockup):

- **SERIAL only.** One device/serve job at a time. **No rapid container churn** — it
  wedges the scheduler (`affine_move_task`); only a **reboot** clears it. `serve.sh`
  uses `CONTAINER=vllm-active` (one model at a time) + a graceful `safe_stop`.
- **TRUE idle only.** Before bringing a serve up, confirm the card is idle:
  ```bash
  hl-smi | grep -E "AIP|%"                 # all cards near 0% util / no live PID
  docker ps --filter name=vllm-active      # no active serve unless it's YOURS
  ```
- **Never `rm -f` a running container** — let `serve.sh`'s `safe_stop` do it.
- **STOP on the first gate miss** — a coherence/quality regression must never be
  masked by a later step or the tok/s headline.
- **Fabric:** a port-10 flap can escalate to a host crash (2026-06-21). If a TP=8 run
  trips a NIC storm, **stop**, don't retry into it.

---

# THE LEVER GATE — run this after a lever change

`A` = the **int4 baseline** (the known-good reference). `B` = the **new lever config**.
The gate = generality re-confirm (engine still serves all families) **+** quality A/B
(B is as good as A). One box ⇒ one serve at a time ⇒ run A, save its JSON, then B.

### Which `B` env for which lever (the model-key after `serve.sh`)

| lever changed | B env (`./serve.sh <key>`) | A baseline env |
|---|---|---|
| **KBUCKET** (K-bucketed dequant) | `glm52-b1kbucket` (single-stream) / `glm52-c50` (conc) | `glm52-b1` / `glm52-c50-fixed` |
| **fp8-direct** (direct fp8 expert path) | `glm52-fp8direct` / `glm52-fp8routeb` | `glm52-c50-fixed` |
| **tree-verify** (MTP tree verification) | `glm52-mtp-tree` / `glm52-b1fverify` | `glm52-mtp` / `glm52-b1` |
| **engine / L6 wire-in** (csengine path) | `glm52-l6` | `glm52-base` |
| **default single-stream** | `glm52-b1` | `glm52-stock` (stock bridge) |

> All envs serve `SERVED_NAME=glm52`, port `8000` (`common.env`). `glm52-c50-fixed`
> exists and is the recorded conc baseline. The host **m3calib** venv has no
> `openai`/`requests` but `eval_quality.py` is **pure stdlib (urllib)** so it runs
> there fine — verified.

---

### STEP 1 — card-free re-confirm (no card; proves the harnesses are green on the box)
```bash
cd $HOME/AI/mmel
$HOME/.venvs/m3calib/bin/python generality_sweep.py            # exit 0
$HOME/.venvs/m3calib/bin/python eval_quality.py --self-test --ab   # exit 0
```
**Gate:** both exit 0. If either fails, fix the harness before any serve. *(The
generality sweep now also runs the Qwen3 GQA attention chain — a lever that touched
attention/dequant shows up here too.)*

### STEP 2 — establish / reuse the int4 baseline `A` (skip if `quality_int4.json` exists)
```bash
cd $HOME/AI
hl-smi | grep -E "AIP|%" ; docker ps --filter name=vllm-active   # confirm idle
./serve.sh glm52-c50-fixed          # the int4 baseline A (SERVED_NAME=glm52, :8000)
docker logs -f vllm-active          # wait for "Application startup complete", Ctrl-C
source common.env
curl -s http://$BIND_IP:$PORT/v1/models -H "Authorization: Bearer $API_KEY" | head  # sanity
cd $HOME/AI/mmel
$HOME/.venvs/m3calib/bin/python eval_quality.py \
  --base-url http://$BIND_IP:$PORT/v1 --api-key $API_KEY \
  --model glm52 --suite all --label-a int4 --json quality_int4.json ; echo "exit=$?"
```
**Gate:** **OVERALL: PASS (exit 0)** — reasoning ≥80%, coherence ≥80, ppl ≤12 (or
SKIPPED if logprobs hidden). Keep `quality_int4.json` — it is `A` for every A/B.

### STEP 3 — bring up the lever config `B` (swap serves; serve.sh auto-stops A)
```bash
cd $HOME/AI
./serve.sh <B-env-from-the-table>   # e.g. glm52-b1kbucket / glm52-fp8direct / glm52-l6
docker logs -f vllm-active          # wait for startup, Ctrl-C
```

### STEP 4 — run the gate on `B` (single-endpoint quality run, saved as B)
```bash
cd $HOME/AI/mmel && source ../common.env
$HOME/.venvs/m3calib/bin/python eval_quality.py \
  --base-url http://$BIND_IP:$PORT/v1 --api-key $API_KEY \
  --model glm52 --suite all --label-a "$B_LABEL" --json quality_B.json ; echo "exit=$?"
```
**Gate (absolute):** B must itself **PASS** the absolute bars (reasoning ≥80%,
coherence ≥80, ppl ≤12). A FAIL here = the lever broke the serve; **STOP**.

### STEP 5 — the A/B regression gate (THE acceptance test: B is as good as A)
One box ⇒ sequential ⇒ diff the two saved JSONs against the A/B caps:
```bash
cd $HOME/AI/mmel
$HOME/.venvs/m3calib/bin/python - <<'PY'
import json
A=json.load(open("quality_int4.json"))["a"]; B=json.load(open("quality_B.json"))["a"]
ra,rb=A["reasoning"]["pass_pct"], B["reasoning"]["pass_pct"]
ca,cb=A["coherence"]["score"],   B["coherence"]["score"]
pa,pb=A["perplexity"], B["perplexity"]
ok=True
d=ra-rb; print(f"reasoning  A={ra} B={rb} drop={d:+.1f} (cap 5)"); ok&= d<=5
d=ca-cb; print(f"coherence  A={ca} B={cb} drop={d:+.1f} (cap 5)"); ok&= d<=5
if pa.get("available") and pb.get("available"):
    rel=pb["perplexity"]/pa["perplexity"]; print(f"perplexity A={pa['perplexity']} B={pb['perplexity']} ratio={rel:.3f} (cap 1.05)"); ok&= rel<=1.05
else: print("perplexity: SKIPPED (logprobs unavailable on one side)")
print("A/B GATE:", "PASS — lever held coherence+quality" if ok else "FAIL — lever REGRESSED, do not ship")
import sys; sys.exit(0 if ok else 1)
PY
echo "exit=$?"
```
**Gate:** exit 0 ⇒ B kept coherence + quality (reasoning/coherence drop **≤ 5 pts**,
ppl ratio **≤ 1.05**). Only now is B's tok/s trustworthy.

*(Side-by-side alternative — only if a 2nd serve is on the tailnet — runs the built-in
A/B in one shot: `eval_quality.py --base-url …A… --base-url-b …B… --label-a int4
--label-b $B_LABEL --json quality_ab.json`; gate = exit 0.)*

### STEP 6 — (optional, deeper) per-family generality A/B on the engine
If the lever was an **engine** change (not just a dequant knob), promote the generality
gate to silicon: run the per-family on-card steps `generality_sweep.py` emits
(`plan_on_card_sweep`) — GLM/Kimi MLA-decode + route-fold A/B, Qwen3 route-fold, and
the **Qwen3 GQA-decode A/B** (step 10, blocked on the follow-on kernel — see below).
See `VALIDATION_RUNPLAN.md` Part A for the runnable dim-flag commands + per-step gates.

### STEP 7 — record
Keep `quality_int4.json` + `quality_B.json` (+ the A/B verdict) next to the lever's
tok/s + byte-exact numbers, so the lever decision carries **quality** evidence, not
just speed. `relNorm`/byte-exact alone never proves coherence.

---

## RUN ORDER (serial, idle, STOP on first miss)
```
STEP 1 card-free re-confirm (no card)
 └─ STEP 2 serve A (glm52-c50-fixed) → quality_int4.json   [skip if it exists]
     └─ STEP 3 serve B (lever env)  → STEP 4 quality_B.json (absolute gate)
         └─ STEP 5 A/B diff (regression gate — THE acceptance test)
             └─ STEP 6 per-family generality A/B   [engine changes only]
                 └─ STEP 7 record
```

---

## GATES (single source of truth = `BARS` in eval_quality.py)

| gate | bar | when |
|---|---|---|
| `reasoning_pass_pct` | **≥ 80%** | absolute (A and B) |
| `coherence_score` | **≥ 80%** | absolute (A and B); + degeneration detector on every output |
| `perplexity` | **≤ 12.0** | absolute; **SKIPPED** (not failed) if logprobs hidden |
| `ab_reasoning_drop` | **≤ 5 pts** | A/B (B ≥ A − 5) |
| `ab_coherence_drop` | **≤ 5 pts** | A/B (B ≥ A − 5) |
| `ab_perplexity_rel` | **≤ 1.05** | A/B (B ≤ 1.05 × A); tighten toward 1.02 once a clean A is on record |

Exit codes (both harnesses): **0** pass · **1** served-but-degraded (gate failed) ·
**2** harness/connection error (endpoint unreachable). Use them to fail the queued run
LOUDLY (DSA build-quality bar).

---

## THE 4th-FAMILY GQA COVERAGE (task #9 — the closed generality gap)

Qwen3-MoE is **GQA** (32 q / 4 kv heads, head_dim 128, per-head q/k RMSNorm, NeoX
full-head rope) — the MLA-decode megakernel/oracle **cannot** serve or grade it (no
latent to absorb, different rope, a norm node MLA lacks). Previously Qwen3 attention
was **structural-only** in the generality gate. **Now closed (card-free):**

- **`gqa_decode_oracle.py`** (NEW) — the byte-faithful CPU fp32/bf16 GQA-decode oracle,
  pinned to the runnable `modeling_qwen3_moe.Qwen3MoeAttention` (norm→NeoX-rope→
  repeat_kv→SDPA, scale `head_dim**-0.5`, head `h` reads kv head `h // 8`). Four bands
  green; **adversarial teeth** verified (wrong rope style / wrong kv-broadcast /
  norm-after-rope / equal-heads / PAIRWISE-rope all CAUGHT).
- **generality_sweep.py** now **drives the GQA chain for Qwen3** (`drive_gqa_chain`),
  with the same config↔oracle dim-drift guard the MLA path has. Qwen3's report line is
  now a real `GQA:` gate (`dense==mat / chain_fp32 / chain_bf16`), **not** `MLA: SKIP`.
  A corrupted GQA chain or a dim drift makes the **whole sweep FAIL LOUD**.
- **`capture_gqa_island.py`** (NEW) — the on-card GQA-decode capture, structured
  byte-for-byte like `capture_mla_island.py` (same 4-file recipe contract, same
  relNorm gate vs the oracle). `--self-test` is **card-free + green** today.
- The emitted on-card sweep now has a **Qwen3 GQA-decode A/B** step (step 10).

**BLOCKER (honest, the only one):** the fused `gqa_decode` OpBackend kernel **.so is
not built yet** (only `mla_decode` is, in `opbackend/mla/`). The on-card GQA-decode
A/B (and the `capture_gqa_island.py` device path) **LOUD-BLOCK** (exit 2) until
`opbackend/gqa/` is built — they do **not** silently grade against a wrong comparand.
Everything card-free is **ready and green**: the CPU oracle (the A/B target), the
capture harness, and the generality-gate integration. **Build `opbackend/gqa/` to
promote Qwen3 attention to a live silicon A/B.** Until then Qwen3 attention is covered
card-free (oracle + sweep) + the served-coherence quality gate above (run `B` against a
Qwen3 serve env, `--model` = its served name).

## OTHER FLAGGED GAPS (carried from VALIDATION_RUNPLAN.md — unchanged)
2. Sweep's emitted capture `cmd` strings are a **spec** — capture scripts take dim
   flags, not `--model/--ab-vs/--seqlens`. Use `VALIDATION_RUNPLAN.md` Part A dim-flag
   commands; use the emitted `gate`/`why` as the criterion.
3. **`mmel/run_chain.py` does not exist** — the emitted e2e steps (13–15) are BLOCKED;
   use the **quality A/B above** as the served-coherence gate, or build the runner.
4. Device **router A/B** + **DSA warmup-grid** drive lack capture-script flags — both
   are **CPU-green** in `generality_sweep`; re-confirm DSA live via the existing e2e
   path (`Gaudi2_Kernel/PROJECT_FINDINGS.md §7`) or add the flags.
5. **DeepSeek is synthetic** (no checkpoint on box) — its on-card steps are
   structural-only unless a checkpoint is fetched to `/mnt/fastmodels`.
