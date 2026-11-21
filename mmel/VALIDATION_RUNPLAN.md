# MMEL VALIDATION RUN PLAN — drop-in on-card / on-serve steps

**One purpose:** the exact, ordered, churn-safe steps to run the **two** MMEL
validation harnesses the moment a card/serve frees:

1. **GENERALITY** — `generality_sweep.py` (4-family: GLM-5.2 / DeepSeek-V3 /
   Kimi-K2.7 / Qwen3-MoE, + a DS-V3.2-DSA variant). Proves the ONE megakernel set
   resolves + node-plans are self-consistent for every family (card-free, already
   green) and then promotes each gate to **silicon** A/B vs the stock path.
2. **QUALITY** — `eval_quality.py` (3-axis: reasoning / coherence+degeneration /
   perplexity, A/B-capable). Proves a served config is **good**, not just fast +
   byte-exact to a quantized baseline.

This file is the **authoritative runnable** companion to `GENERALITY.md` and
`EVAL_QUALITY.md`. Where their emitted/illustrative commands differ from what is
*actually runnable today*, **this file wins** and the gap is flagged loudly.

---

## 0. READINESS — verified card-free 2026-06-22 (re-run any time, no card)

| harness | check | result |
|---|---|---|
| generality | `python -m py_compile generality_sweep.py` | **OK** (m3calib, py3.14) |
| generality | full sweep `generality_sweep.py` (torch CPU) | **exit 0**, GATE PASS, all 5 families clean |
| generality | torch-less `generality_sweep.py --no-routing` | **exit 0** (routing SKIPPED cleanly) |
| quality | `python -m py_compile eval_quality.py` | **OK** |
| quality | `eval_quality.py --self-test --ab` | **exit 0** — good PASSES, bad FAILS, A/B flags B |
| quality | unreachable endpoint → exit 2 | **confirmed** (Errno 111 → exit 2) |

Deps confirmed present: all 3 real configs (GLM-5.2, Qwen3-30B-A3B, Kimi-K2.7),
all 5 imported modules (`exec_config` / `shape_contract` / `mla_decode_oracle` /
`moe_route_fold` / `test_exec_config`), `numpy 2.4.6` + `torch 2.12.0+cpu` in the
m3calib venv. Serve infra: `serve.sh` + `common.env` (`BIND_IP=<SERVER_IP>`
`PORT=8000` `API_KEY=...` `CONTAINER=vllm-active`, **one model at a time**),
`SERVED_NAME=glm52` in the serve envs.

**Re-run readiness (card-free) before any device step:**
```bash
cd $HOME/AI/mmel
$HOME/.venvs/m3calib/bin/python -m py_compile generality_sweep.py eval_quality.py
$HOME/.venvs/m3calib/bin/python generality_sweep.py            # exit 0 expected
$HOME/.venvs/m3calib/bin/python eval_quality.py --self-test --ab   # exit 0 expected
```

---

## CHURN-SAFETY RULES (read before touching the card — non-negotiable)

These come from hard-won box state (memory: gaudi-kernel-affinity-deadlock,
gaudi-fabric-defect-rma, gaudi-scaleout-nic-lockup):

- **SERIAL only.** One device job at a time. **No rapid container churn** — it
  wedges the scheduler (`affine_move_task`) and only a **reboot** clears it.
- **True idle only.** Before any capture/serve, confirm the card is idle (the
  single-stream test + builds named in the task must have finished). Check:
  ```bash
  hl-smi | grep -E "AIP|%"        # all cards near 0% util / no live PID
  docker ps --filter name=vllm-active   # no active serve unless it's YOURS
  ```
- **Never `rm -f` a running container.** `serve.sh` already does a graceful
  `safe_stop`; let it. Bringing up a new serve auto-stops the old one (one
  `CONTAINER=vllm-active`).
- **STOP on the first gate miss.** A family/quality regression must never be
  masked by a later step.
- **Fabric:** a port-10 flap can escalate to a host crash (memory:
  gaudi-fabric-defect-rma 2026-06-21). If a TP=8 run trips a NIC storm, **stop**,
  don't retry into it.

On-card venv for capture/chain steps: **`HPU_DSA_READY=1 $HOME/.venvs/hf/bin/python`**
(in-container for serve; the capture islands run on the host hf venv against the
Synapse runtime — see each capture script's header).

---

# PART A — GENERALITY SWEEP (on-card, per family)

The card-free gate (`generality_sweep.py`) is **already green** and emits a 15-step
on-card sweep via `plan_on_card_sweep()`. Run `generality_sweep.py` to print the
full step list with each step's `gate`/`why`.

### ⚠️ GAP — the emitted `cmd` strings are a SPEC, not directly runnable today

`plan_on_card_sweep()` prints commands like
`capture_mla_island.py --model … --ab-vs flat_pa_mla --seqlens …` and
`python -m mmel.run_chain …`. **Those flags / that module do not exist yet:**

- `capture_mla_island.py` takes **dim flags** (`--N --P --R --L --V --B --S
  --interleave --theta --paged --block-size`), **not** `--model/--ab-vs/--seqlens/
  --synthetic-config/--dsa/--warmup-grid/--probe-offgrid`. It does its A/B
  **internally**: one capture → on-card byte-exact relNorm vs the bridge MLA oracle
  (the `flat_pa_mla` comparand is built in-script).
- `capture_routed_island.py` takes `--M --H --I --GS --K --distinct-experts`, **not**
  `--model/--ab-vs/--tokens`.
- **`mmel/run_chain.py` does not exist** and `mmel/` has **no `__init__.py`**, so
  `python -m mmel.run_chain` cannot run. (`RUN_CHAIN.md` is a design doc, not a
  module.) The end-to-end coherence steps (13–15) need that runner built first —
  treat them as **BLOCKED pending a `run_chain` driver**, or substitute the
  existing `route2_chain_multi` C harness for the chaining measurement.

**So:** the emitted steps are the **intent + gate spec**; the **runnable**
per-family commands are the dim-flag invocations below (derived from
`mla_decode_oracle`'s per-family `MlaDims` and each config's H/I/K). Run those; use
the emitted `gate`/`why` as the pass criterion.

### Per-family dims (source of the runnable commands)

MLA-decode island (`capture_mla_island.py`) — from `mla_decode_oracle.*_MLA`:

| family | N | P (qk_nope) | R (qk_rope) | L (kv_lora) | V (v_head) | interleave | theta |
|---|---|---|---|---|---|---|---|
| GLM-5.2 | 64 | 192 | 64 | 512 | 256 | 1 | 8.0e6 |
| Kimi-K2.7 | 64 | 128 | 64 | 512 | 128 | 1 | 5.0e4 |
| DeepSeek-V3(.2) | 128 | 128 | 64 | 512 | 128 | 1 | 1.0e4 |

Routed MoE island (`capture_routed_island.py`) — from each config:

| family | H (hidden) | I (expert_inter) | K (top_k) | experts | scoring | grouped |
|---|---|---|---|---|---|---|
| GLM-5.2 | 6144 | 2048 | 8 | 256 | sigmoid | no |
| Kimi-K2.7 | 7168 | 2048 | 8 | 384 | sigmoid | no |
| Qwen3-MoE | 2048 | 768 | 8 | 128 | softmax | no |

> Note: the *routed island* op is the **int4 expert GEMM** recipe (single-K
> recipe); the **router math** (sigmoid/softmax, grouped top-k, bias, renorm,
> scaling) is the part the generality sweep validated on CPU (`moe_route_fold`,
> idx-set exact + relNorm 0 for all families). A device A/B of the *router* needs a
> routed-island flag the script doesn't expose yet — until it does, the router A/B
> stays at the **CPU oracle** level (already green) and the on-card routed-island
> step validates the **int4 GEMM recipe mint** for that family's H/I/K.

### A.0 — re-confirm the card-free gate on the box first
```bash
cd $HOME/AI/mmel
$HOME/.venvs/m3calib/bin/python generality_sweep.py            # exit 0 expected
```
**Gate:** exit 0; all families resolve + node-plans consistent. *(Confirms the
harness is green before any device op — emitted step 01.)*

### A.1 — GLM-5.2 MLA-decode island (the silicon baseline; emitted step 02)
```bash
cd $HOME/AI/mmel
HPU_DSA_READY=1 $HOME/.venvs/hf/bin/python capture_mla_island.py \
  --N 64 --P 192 --R 64 --L 512 --V 256 --interleave 1 --theta 8.0e6 \
  --B 1 --S 128
# wider context (the seqlens the spec wants): re-run with --S 1024 then --S 2048,
# and add --paged --block-size 128 for the paged-gather variant.
```
**Gate (emitted step 02):** on-card relNorm(fused mla_decode vs bridge MLA oracle)
**< 1e-2** on real GLM dims (the script prints `relNorm=… EXACT/OK/MISMATCH`; OK is
< 1e-2). Re-proves the silicon baseline so a per-family regression is unambiguous.

### A.2 — GLM-5.2 routed-island int4 GEMM (router A/B is CPU-green; emitted step 03)
```bash
HPU_DSA_READY=1 $HOME/.venvs/hf/bin/python capture_routed_island.py \
  --M 1 --H 6144 --I 2048 --K 8 --distinct-experts
```
**Gate:** the int4 expert-GEMM recipe mints + the script's on-card byte-exact
check passes for GLM's H/I/K. Router-math A/B (idx-set exact + weight relNorm
< 1e-2 vs stock grouped/softmax) is **already green on CPU** (`generality_sweep`);
promote to device only once `capture_routed_island.py` grows a router-A/B flag.

### A.3 — Kimi-K2.7 MLA-decode island (emitted step 08)
```bash
HPU_DSA_READY=1 $HOME/.venvs/hf/bin/python capture_mla_island.py \
  --N 64 --P 128 --R 64 --L 512 --V 128 --interleave 1 --theta 5.0e4 \
  --B 1 --S 128
```
**Gate:** relNorm < 1e-2 vs the bridge MLA oracle, Kimi dims.

### A.4 — Kimi-K2.7 routed-island int4 GEMM (emitted step 09)
```bash
HPU_DSA_READY=1 $HOME/.venvs/hf/bin/python capture_routed_island.py \
  --M 1 --H 7168 --I 2048 --K 8 --distinct-experts
```
**Gate:** int4 GEMM recipe mints + byte-exact for Kimi H/I/K.

### A.5 — Qwen3-MoE routed-island int4 GEMM (emitted step 10) — **the GQA odd-one-out, MoE side**
```bash
HPU_DSA_READY=1 $HOME/.venvs/hf/bin/python capture_routed_island.py \
  --M 1 --H 2048 --I 768 --K 8 --distinct-experts
```
**Gate:** int4 GEMM recipe mints + byte-exact for Qwen3 H/I/K. The **softmax**
router math is CPU-green (relNorm 0, 8-node plan, no host sync).

### A.6 — ⚠️ Qwen3-MoE has **NO MLA-decode step — it needs its own GQA decode kernel**

**This is the headline generality gap. Flag it loudly.** Qwen3-MoE is **GQA**
(32 q-heads / 4 kv-heads, `head_dim` set, `kv_lora_rank=None`, per-head q/k
RMSNorm, NeoX rotate-half rope). The MMEL MLA-decode megakernel
(`capture_mla_island.py` / `torch.ops.hpu_mla_ext.mla_decode`) implements the
**MLA absorb path** (latent KV → absorb W_UK → in-graph rope → dense SDPA →
V-up). **None of that applies to GQA:** there is no latent to absorb, kv is
materialized per-head, and the rope style differs (NeoX vs GLM's pairwise). So:

- There is **no MLA decode A/B for Qwen3** in the sweep (correctly omitted — steps
  for Qwen3 are routed-island A.5 + end-to-end coherence A.9 only).
- A GQA-decode A/B is a **separate follow-on kernel + a separate CPU oracle**
  (the current `mla_decode_oracle` does **not** cover GQA — it would mis-grade).
  **Do not** reuse `capture_mla_island.py` for Qwen3; its dims/rope/absorb are
  MLA-shaped and would produce a meaningless comparand.
- **TODO before Qwen3 attention can be silicon-validated:** build a
  `capture_gqa_island.py` (or a `--gqa` mode) + a GQA decode CPU oracle (GQA
  SDPA with kv-head broadcast + per-head q/k norm + NeoX rope). Until then,
  Qwen3 attention coverage is **structural only** (config/shape gates, which pass).

### A.7 — DeepSeek-V3 / DS-V3.2-DSA — **BLOCKED: no checkpoint on box**
DeepSeek is **synthetic** (no DS checkpoint on `/mnt/fastmodels`). The card-free
gate validates its config/shape/MLA-chain/route node-plans from canonical dims
(cross-checked vs `mla_decode_oracle.DEEPSEEK_V3_MLA` + `test_exec_config`), but
there is **no real-weight on-card run**. Emitted steps 04–07, 12 are tagged
`[BLOCKED: synthetic]`.

- **To run the structural island sanity anyway** (recipe-mint + relNorm-vs-CPU on
  tiny random weights), use the DeepSeek dim row: `capture_mla_island.py --N 128
  --P 128 --R 64 --L 512 --V 128 --interleave 1 --theta 1.0e4 --B 1 --S 128`.
  This proves the **shapes/recipes mint** for DS dims (structural), **not**
  coherence.
- **To upgrade to a real gate:** fetch a DeepSeek-V3 (or V3.2-DSA) checkpoint to
  `/mnt/fastmodels`, re-point the `FamilyCase` to `real:<path>`, re-run the
  card-free gate, then run A.1-style capture with the DS dims.

### A.8 — DSA indexer warmup-grid drive (GLM-5.2; emitted step 11)
**⚠️ also a spec cmd (`--dsa --warmup-grid --probe-offgrid` are not
`capture_mla_island.py` flags).** The shape-contract behavior this step gates is
**already CPU-proven** in `generality_sweep` (18 buckets, `off_grid_raises=True`,
pow2-kk holds, seq1900 sparse=1920 vs seq2000 sparse=2048 → distinct recipes — the
bucket-40/77 crash class). The **live** indexer drive belongs to the DSA e2e path
already validated separately (memory: glm51-dsa, "DSA SPARSE e2e-VALIDATED
2026-06-10", `Gaudi2_Kernel/PROJECT_FINDINGS.md §7`); re-confirm there, or build the
`--warmup-grid` driver into a capture script. **Gate:** every registered bucket
mints; off-grid 1234 is **REFUSED** at the shape-contract gate (no `[SHAPE
AGNOSTIC]`/synStatus-26 worker death); pow2-kk holds for seq < index_topk.

### A.9 — end-to-end short-decode coherence (GLM-5.2 / Kimi / Qwen3; emitted 13–15)
**⚠️ BLOCKED pending `mmel/run_chain.py`** (the module the steps call does not
exist; `mmel/` is not a package). Two ways forward:
- **(preferred, available now)** Use **PART B** (`eval_quality.py`) against a live
  `serve.sh` of each checkpoint — it *is* the served-coherence gate (reasoning +
  coherence + degeneration + perplexity, A/B vs stock). For GLM-5.2 run B against
  `glm52-*`; for Kimi/Qwen3 bring up their serve env (or the stock bridge) and
  point `--model` at the served name.
- **(to match the emitted spec exactly)** build a `run_chain` driver that decodes
  N tokens through the fused engine + the needle probe + per-token relNorm vs stock
  vLLM, then run steps 13–15 verbatim.

**Gate (13–15):** coherent output; needle recall **==** the stock-vLLM control on
the same checkpoint; per-token relNorm within the bf16 band.

### Generality run order (serial, idle, STOP on first miss)
```
A.0 (card-free re-confirm)
 └─ A.1  GLM-5.2  MLA island        [baseline — must pass first]
     └─ A.2  GLM-5.2  routed island
         └─ A.3  Kimi     MLA island
             └─ A.4  Kimi     routed island
                 └─ A.5  Qwen3    routed island      (no MLA — see A.6)
                     └─ A.8  GLM-5.2 DSA warmup-grid  (or re-confirm via §7)
                         └─ A.9  end-to-end coherence  (via PART B, or run_chain)
DeepSeek A.7  — BLOCKED (synthetic); structural-only if desired.
Qwen3 attention A.6 — BLOCKED on a GQA decode kernel+oracle (build first).
```

---

# PART B — QUALITY EVAL (on-serve)

`eval_quality.py` is **card-free-validated** (`--self-test --ab` → exit 0; gate has
teeth: good PASSES, bad FAILS, A/B flags B). It needs only a **live serve**, not a
card directly. Pure stdlib — runs on the host unchanged.

### Pass bars (sane — single source of truth is `BARS` in `eval_quality.py`)

| gate | bar | sanity |
|---|---|---|
| `reasoning_pass_pct` | **≥ 80%** | 12 easy few-shot arithmetic/word problems; a healthy int4 model clears them. **Sane.** |
| `coherence_score` | **≥ 80%** | 10 format/length/JSON/word-limit constraints **+** degeneration detector on every output; allows a couple stylistic misses, hard floor on collapse. **Sane.** |
| `perplexity` | **≤ 12.0** | 6 held-out English sentences; strong-model prose ppl is low single digits, 12 leaves quant/tokenizer margin. **SKIPPED (not failed)** if the endpoint hides logprobs. **Sane.** |
| `ab_reasoning_drop_pct_max` | drop **≤ 5 pts** | B may be at most 5 pts below A. **Sane.** |
| `ab_coherence_drop_pct_max` | drop **≤ 5 pts** | B may be at most 5 pts below A. **Sane.** |
| `ab_perplexity_rel_max` | ratio **≤ 1.05** | B ppl ≤ 1.05× A. **Sane** (tighten toward 1.02 once a clean A baseline is on record). |

Degeneration thresholds: one whitespace token > **35%** of output, or distinct/total
< **0.30** → degenerate. Conservative (won't false-alarm on lists/code). **Sane.**

Exit codes: **0** all gates pass · **1** a gate failed (served but degraded) · **2**
harness/connection error (endpoint unreachable). All three confirmed card-free.

### B.0 — re-confirm the suite card-free (no card)
```bash
cd $HOME/AI/mmel
$HOME/.venvs/m3calib/bin/python eval_quality.py --self-test --ab   # exit 0 expected
```

### B.1 — bring a GLM-5.2 serve up (host, card idle)
```bash
cd $HOME/AI
./serve.sh glm52-c50-fixed          # int4 experts, SERVED_NAME=glm52, port 8000
#   single-stream config instead: ./serve.sh glm52-b1
docker logs -f vllm-active          # wait for "Application startup complete", then Ctrl-C
```
*(One model at a time — `CONTAINER=vllm-active`. `serve.sh` gracefully stops any
active serve + has a serialize-lock + deadlock guard.)*

### B.2 — sanity the endpoint (fast)
```bash
cd $HOME/AI && source common.env
curl -s http://$BIND_IP:$PORT/v1/models -H "Authorization: Bearer $API_KEY" | head
```

### B.3 — run the quality suite (single endpoint = the int4 baseline "A")
```bash
cd $HOME/AI/mmel && source ../common.env
$HOME/.venvs/m3calib/bin/python eval_quality.py \
  --base-url http://$BIND_IP:$PORT/v1 --api-key $API_KEY \
  --model glm52 --suite all --json quality_int4.json ; echo "exit=$?"
```
**Expect OVERALL: PASS (exit 0).** Investigate any FAIL **before** trusting any
tok/s number. Keep `quality_int4.json` — it is the A baseline for the A/B.

> The host venv (m3calib) has no `openai`/`requests`, but `eval_quality.py` is pure
> stdlib (urllib) so it runs there fine. Use whichever python is on `PATH`; m3calib
> is verified. Logprobs/perplexity: vLLM serves `prompt_logprobs` on
> `/v1/completions`; if a config hides it the ppl gate logs **SKIPPED** and
> reasoning+coherence still bind.

### B.4 — A/B: int4 vs int4+fp8 (the real acceptance test) — **once the fp8 path exists**
**Gated on the in-flight fp8 KV / int4+fp8 work** (do not block on it). When an
int4+fp8 serve env is ready, A/B it vs the saved int4 baseline. One box → one
serve at a time, so go **sequential**:
```bash
# A already saved as quality_int4.json (B.3). Now swap to the fp8 config:
cd $HOME/AI && ./serve.sh <glm52-int4fp8-env>   # the fp8 KV / int4+fp8 env, when it lands
docker logs -f vllm-active   # wait for startup, Ctrl-C
cd $HOME/AI/mmel && source ../common.env
$HOME/.venvs/m3calib/bin/python eval_quality.py \
  --base-url http://$BIND_IP:$PORT/v1 --api-key $API_KEY \
  --model glm52 --suite all --json quality_fp8.json ; echo "exit=$?"
```
Then diff against the A/B caps. Two ways:
- **Sequential (this box):** compare the two JSONs' `reasoning.pass_pct`,
  `coherence.score`, `perplexity.perplexity` vs the `ab_*` caps by hand / a small
  diff.
- **Side-by-side (only if a 2nd serve is on the tailnet):** run the built-in A/B in
  one shot:
  ```bash
  $HOME/.venvs/m3calib/bin/python eval_quality.py \
    --base-url   http://$BIND_IP:$PORT/v1 --model   glm52 --label-a int4 \
    --base-url-b http://<hostB>:8000/v1   --model-b glm52 --label-b int4+fp8 \
    --api-key $API_KEY --json quality_ab.json ; echo "exit=$?"
  ```
**Gate:** B passes the absolute bars **and** A/B regression caps (reasoning/coherence
drop ≤ 5 pts; ppl ratio ≤ 1.05). Exit 0 = int4+fp8 is as good as int4.

### B.5 — record
Keep `quality_int4.json` / `quality_fp8.json` (+ `quality_ab.json`) next to the
tok/s + byte-exact results so the served-config decision carries **quality**
evidence, not just speed.

### Quality run order
```
B.0 (card-free re-confirm)
 └─ B.1 serve up (glm52-c50-fixed) → B.2 sanity → B.3 run (save quality_int4.json = A)
     └─ B.4 swap to int4+fp8 serve → run (quality_fp8.json = B) → A/B diff   [when fp8 lands]
         └─ B.5 record
```

---

## SUMMARY OF FLAGGED GAPS (the honest list)

1. **Qwen3-MoE needs its own GQA decode kernel + oracle** (A.6) — the MLA
   megakernel/oracle do **not** cover GQA; Qwen3 attention is structural-only until
   a `capture_gqa_island.py` + GQA decode oracle is built. **Headline generality
   gap.**
2. **The sweep's emitted `cmd` strings are a SPEC, not runnable today** — capture
   scripts take dim flags, not `--model/--ab-vs/--seqlens/--dsa/--warmup-grid`. Use
   the **dim-flag commands in Part A** (derived here from the per-family `MlaDims` +
   configs); use the emitted `gate`/`why` as the criterion.
3. **`mmel/run_chain.py` does not exist** (and `mmel/` is not a package) → the
   end-to-end coherence steps (13–15) are **BLOCKED**; use Part B
   (`eval_quality.py`) as the served-coherence gate, or build the runner.
4. **Device router A/B + DSA warmup-grid drive lack capture-script flags** — both
   are **CPU-green** in `generality_sweep` (router relNorm 0 / idx-set exact;
   shape-contract off-grid-raises + pow2-kk). Re-confirm DSA live via the existing
   e2e path (`PROJECT_FINDINGS §7`) or add the flags.
5. **DeepSeek is synthetic** (no checkpoint on box) — steps 04–07/12 BLOCKED;
   structural-only unless a checkpoint is fetched to `/mnt/fastmodels`.
6. **int4+fp8 quality A/B (B.4) is gated on the in-flight fp8 path** — run it the
   moment that serve env lands; do not block the int4 baseline (B.3) on it.

Items 1 and 3 are **build-first** (a kernel/oracle, a runner). Items 2, 4, 5, 6 are
**run-now** with the substitutions above. Both harnesses themselves are **green and
execute-ready.**
