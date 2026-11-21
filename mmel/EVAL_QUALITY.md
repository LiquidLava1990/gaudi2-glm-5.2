# EVAL_QUALITY — served-QUALITY suite for GLM-5.2 int4(+fp8) / MMEL engine

**Task #15 deliverable (card-free).** Confirms a served config produces **good** output —
not merely *fast* output that is *byte-exact to a quantized baseline*. tok/s and
byte-exact-vs-stock prove "same as the (already-quantized) reference"; they do **not**
prove the reference is coherent, follows instructions, or kept its accuracy through
int4 / fp8 / the new execution engine. This suite hits a running OpenAI-compatible
vLLM endpoint and scores three independent quality axes, with an A/B mode and loud
pass/fail gates.

- Suite + runner: [`eval_quality.py`](eval_quality.py)
- Pure stdlib (urllib + threads). **No `openai` / `requests`** — those live only in the
  serve container; this runs on the host (card-free) and at serve time unchanged.
- Reuses the project's established patterns: urllib OpenAI client (`bench/serve_baseline.py`),
  substring grading + `_strip_think` for reasoning models (`bench/accuracy_probe.py`),
  thread-pool concurrency (`bench/bench_client.py`).

---

## What it measures (3 suites)

| Suite | Signal | How | Output |
|---|---|---|---|
| **reasoning** | few-shot in-context reasoning / arithmetic-word-problem accuracy | 12 cases, each with a 3-shot preamble, `temperature=0`, graded by substring against accepted answers after `</think>` | `pass_pct` |
| **coherence** | instruction-following + non-degeneration | 10 format/length/content-constrained prompts, each with a programmatic checker (exact word, JSON keys, list count, word-limit, YES/NO, antonym, translation, coherent continuation) **plus** a degeneration detector on every output | `score` (0–100) |
| **perplexity** | calibration on held-out natural prose | 6 held-out English sentences scored via `/v1/completions` `echo=True` + `prompt_logprobs` (teacher-forced per-token NLL → perplexity) | `perplexity` |

**Degeneration detector** (the classic quant-collapse failure substring grading misses):
flags output where one whitespace token is >35% of the text, or distinct/total token
ratio <0.30. A coherence case only passes if it *both* follows the instruction *and*
is non-degenerate.

**Why these three together:** reasoning catches accuracy loss; coherence catches
"fluent but ignores the instruction" *and* repetition collapse; perplexity is a
graded, continuous calibration signal that moves before the discrete pass/fail metrics
do — a small int4→fp8 ppl bump is an early-warning even when pass-rates still look fine.

---

## Pass bars

Single source of truth is the `BARS` dict in `eval_quality.py`. Absolute floors for a
**good** int4(+fp8) GLM-5.2 serve:

| Gate | Bar | Rationale |
|---|---|---|
| `reasoning_pass_pct` | **≥ 80%** | These are easy few-shot problems; a healthy model clears them. <80% ⇒ real accuracy damage. |
| `coherence_score` | **≥ 80%** | Format/length adherence + no collapse. Allows a couple of stylistic misses; a hard floor against degeneration. |
| `perplexity` | **≤ 12.0** | English prose ppl for a strong model is low single digits; ≤12 leaves margin for tokenizer/quant noise. **Skipped (not failed)** if the endpoint doesn't expose logprobs — the gate logs `SKIPPED` and the other two still bind. |

**A/B relative regression caps** (only in A/B mode — B = the new config, e.g. int4+fp8 or engine):

| Gate | Cap | Meaning |
|---|---|---|
| `ab_reasoning_regression` | drop **≤ 5 pts** | B's reasoning ≥ A's − 5 |
| `ab_coherence_regression` | drop **≤ 5 pts** | B's coherence ≥ A's − 5 |
| `ab_perplexity_regression` | ratio **≤ 1.05** | B's ppl ≤ 1.05 × A's |

The A/B caps are the real acceptance test for "int4+fp8 (or the engine) is as good as
the int4 (or stock-bridge) baseline." Tighten `ab_perplexity_rel_max` toward 1.02 once
a clean A baseline is on record.

**Exit code:** `0` all gates pass · `1` a gate failed (served but degraded) · `2`
harness/connection error (endpoint unreachable — distinct from "served but bad").
Use it to fail CI / the queued run loudly (DSA build-quality bar).

---

## How to run

### Card-free dry-run (no serve, no card) — what was validated for this deliverable
```bash
cd $HOME/AI/mmel
python eval_quality.py --self-test          # good endpoint passes, bad endpoint fails
python eval_quality.py --self-test --ab     # also exercises the A/B regression gate
```
The self-test spins up an **in-process mock** OpenAI-compatible server (canned chat +
completions-with-logprobs), then runs the full pipeline — requests, grading,
perplexity math, scoring, A/B, gates — against a **good** endpoint (must PASS) and a
deliberately **degraded** one (must FAIL). A suite that only ever passes is worthless,
so the self-test asserts the gate has teeth.

### Single endpoint (one live serve)
```bash
source $HOME/AI/common.env     # exports API_KEY, BIND_IP, PORT
python eval_quality.py \
  --base-url http://$BIND_IP:$PORT/v1 --api-key $API_KEY \
  --model glm52 --suite all --json $HOME/AI/mmel/quality_int4.json
```

### A/B between two serves (int4 vs int4+fp8, or stock-bridge vs engine)
Two endpoints simultaneously (different host/port), or sequentially reusing one host:
```bash
python eval_quality.py \
  --base-url   http://$BIND_IP:$PORT/v1 --model   glm52 --label-a int4 \
  --base-url-b http://$BIND_IP:8001/v1  --model-b glm52 --label-b int4+fp8 \
  --api-key $API_KEY --json $HOME/AI/mmel/quality_ab.json
```
Single-box note: the serve uses one fixed container (`CONTAINER=vllm-active`, one model
at a time — see `common.env` / `serve.sh`). For A/B on this box, run config A → save its
JSON → swap to config B → run B, then diff (or pass A's saved report as the baseline). A
true side-by-side needs the second serve on another port/host on the tailnet.

### Flags
`--suite {all,reasoning,coherence,perplexity}` · `--workers N` (concurrent reqs/suite,
default 4) · `--timeout S` · `--json PATH` · `--label-a/--label-b` (report labels).

---

## Dry-run result (recorded — card-free, this deliverable)

`python eval_quality.py --self-test --ab` → **SELF-TEST: PASS** (exit 0):
- **good** mock: reasoning **100.0%**, coherence **100.0**, ppl **1.801** (over 87 tokens) — all 3 absolute gates PASS.
- **bad** mock (`"the the the…"`, ignores instructions): reasoning **0.0%**, coherence **0.0**, ppl **34.411** — all 3 gates FAIL (degeneration detector + ppl blow-up fire). Confirms the gate has teeth.
- **A/B** (good vs bad): all 3 regression gates correctly FLAG B (drop 100 pts; ppl ratio 19.1×).

Also verified via the real CLI over HTTP (not just in-process): single GOOD → exit 0;
A/B good-vs-bad → exit 1; unreachable endpoint → exit 2; perplexity-unavailable →
gate SKIPS (does not block); `--json` reports written with `gates` + `bars`.
`python -m py_compile eval_quality.py` → OK.

---

## ON-SERVE RUN STEPS (queued — needs a live serve / card)

> The accelerator is in use / the on-serve run is queued. Run these once a GLM-5.2
> int4(+fp8) serve is up. The harness itself needs no card.

1. **Bring a serve up** (host, card available):
   ```bash
   cd $HOME/AI
   ./serve.sh glm52-c50-fixed          # int4 experts, SERVED_NAME=glm52, port 8000
   #   (int4+fp8 / engine config: swap to the matching models/*.env once L6-wired)
   docker logs -f vllm-active          # wait for "Application startup complete"
   ```
2. **Sanity the endpoint** (optional, fast):
   ```bash
   source common.env
   curl -s http://$BIND_IP:$PORT/v1/models -H "Authorization: Bearer $API_KEY" | head
   ```
3. **Run the quality suite** (single endpoint):
   ```bash
   cd $HOME/AI/mmel && source ../common.env
   python eval_quality.py --base-url http://$BIND_IP:$PORT/v1 --api-key $API_KEY \
     --model glm52 --json quality_int4.json ; echo "exit=$?"
   ```
   Expect **OVERALL: PASS** (exit 0). Investigate any FAIL before trusting tok/s numbers.
4. **A/B the new config vs the int4 baseline** (the real acceptance test):
   - If A's `quality_int4.json` exists, stop this serve, start the int4+fp8 / engine
     serve, run again writing `quality_fp8.json`, then compare the two JSONs' `reasoning.pass_pct`,
     `coherence.score`, `perplexity.perplexity` against the A/B caps above.
   - Or, with two serves on the tailnet, run the single A/B command (see "A/B" above).
5. **Record** the resulting `quality_*.json` + the PASS/FAIL next to the tok/s and
   byte-exact results, so Task #15 carries served-QUALITY evidence, not just speed.

### Notes / gotchas for the live run
- **Perplexity needs logprobs.** vLLM serves `prompt_logprobs` on `/v1/completions`; if a
  config disables it the perplexity gate logs `SKIPPED` (reasoning + coherence still gate).
  To force-enable, ensure the serve allows prompt logprobs (no `--disable-log-...` that
  blocks it). The harness already tolerates its absence.
- **`temperature=0`** throughout → deterministic, so A/B deltas are real signal.
- **Reasoning models / `<think>`.** GLM emits `<think>…</think>`; grading strips it.
  `max_tokens` is 256 for graded cases — generous for terse answers; raise if a config's
  reasoning block is so long it truncates the post-think answer.
- **Concurrency.** `--workers 4` is gentle; raise for a faster pass on a throughput config,
  lower to 1 for a strict single-stream measure.
- **One model at a time on this box** (`CONTAINER=vllm-active`); plan A/B as sequential
  serves unless a second endpoint is on the tailnet.
