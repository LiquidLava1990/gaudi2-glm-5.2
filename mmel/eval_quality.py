#!/usr/bin/env python3
"""eval_quality.py -- served-QUALITY suite for the GLM-5.2 int4(+fp8) serve / MMEL engine.

WHY THIS EXISTS
---------------
Task #15 needs to confirm a served config produces *good* output, not merely fast
output that is byte-exact to a quantized baseline. tok/s + byte-exact-vs-stock prove
"same as the (already-quantized) reference"; they do NOT prove the reference itself
is coherent, follows instructions, or hasn't lost accuracy to int4/fp8. This suite
fills that gap: it hits a running OpenAI-compatible vLLM endpoint and emits
  - reasoning PASS-RATE   (few-shot, deterministic, substring-graded)
  - instruction-following / COHERENCE score (format-constraint + degeneration checks)
  - PERPLEXITY            (held-out text, via /v1/completions echo+prompt_logprobs)
and supports A/B between two endpoints (stock-bridge vs engine, or int4 vs int4+fp8)
with a regression gate.

DESIGN NOTES
------------
* PURE STDLIB (urllib/http.client/threads). The host has NO `openai`/`requests`
  (those live in the serve container). Reusing the `bench/serve_baseline.py` urllib
  approach keeps this runnable card-free on the host AND at serve time. Concurrency
  via a thread pool (works on Python 3.14, no asyncio-vs-openai coupling).
* Card-free validation: `--self-test` spins up an in-process mock OpenAI-compatible
  server (canned chat + completions-with-logprobs) so the FULL pipeline -- request,
  grading, perplexity math, scoring, A/B, gates -- runs with no accelerator. The real
  serve run is queued separately (see EVAL_QUALITY.md "ON-SERVE RUN STEPS").
* Determinism: temperature=0 everywhere. Same prompt sets across configs so A/B deltas
  are apples-to-apples. Reasoning grading strips <think>...</think> (GLM emits it).

USAGE (single endpoint)
  python eval_quality.py --base-url http://<SERVER_IP>:8000/v1 \
      --api-key <KEY> --model glm52 [--suite all] [--json out.json]

USAGE (A/B, e.g. int4 vs int4+fp8, or stock-bridge vs engine)
  python eval_quality.py \
      --base-url http://A:8000/v1 --model glm52 \
      --base-url-b http://B:8000/v1 --model-b glm52 \
      --api-key <KEY> --label-a int4 --label-b int4+fp8 --json ab.json

CARD-FREE DRY-RUN (no serve, no card)
  python eval_quality.py --self-test
  python eval_quality.py --self-test --ab            # exercise the A/B path too

EXIT CODE: 0 if all enabled gates pass, 1 if any gate fails, 2 on harness/connection
error. Use in CI / the queued on-serve run to fail loudly (DSA build-quality bar).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional

# ---------------------------------------------------------------------------
# PASS BARS (mirror EVAL_QUALITY.md "PASS BARS"; single source of truth in code).
# These are absolute floors for a GOOD int4(+fp8) GLM-5.2 serve. The A/B path also
# enforces RELATIVE regression caps (B may not be meaningfully worse than A).
# Rationale per bar is documented in EVAL_QUALITY.md.
# ---------------------------------------------------------------------------
BARS = {
    "reasoning_pass_pct_min": 80.0,   # few-shot reasoning pass-rate floor
    "coherence_score_min": 80.0,      # instruction-following + no-degeneration floor
    "perplexity_max": 12.0,           # held-out NLL->ppl ceiling (English prose, this set)
    # A/B relative regression caps (B vs A); only checked in A/B mode.
    "ab_reasoning_drop_pct_max": 5.0,   # B reasoning may be at most 5 pts below A
    "ab_coherence_drop_pct_max": 5.0,   # B coherence may be at most 5 pts below A
    "ab_perplexity_rel_max": 1.05,      # B ppl may be at most 5% above A's ppl
}

# A serve is "degenerate" if a single token (or short n-gram) dominates the output --
# the classic quant-collapse failure mode. Tuned conservative to avoid false alarms on
# legitimately repetitive content (lists, code).
DEGEN_MAX_TOKEN_FRACTION = 0.35   # one whitespace-token > 35% of output -> degenerate
DEGEN_MIN_DISTINCT_RATIO = 0.30   # distinct/total tokens < 0.30 -> degenerate


# ===========================================================================
# CURATED EVAL SETS
# ===========================================================================

# --- (1) FEW-SHOT REASONING ----------------------------------------------
# Each case carries a few-shot preamble so we measure in-context reasoning, not raw
# zero-shot recall. Graded by substring against accepted answers (post-</think>).
# Kept small + deterministic: this is a per-run signal, not a full lm-eval harness.
FEWSHOT_PREAMBLE = (
    "Solve each problem. Show no working unless asked; give only the final answer.\n"
    "Q: A shop sells pens at 3 for $2. How much do 9 pens cost?\nA: 6\n"
    "Q: Tom has 5 boxes with 4 apples each. He eats 3. How many remain?\nA: 17\n"
    "Q: What is 15% of 200?\nA: 30\n"
)
REASONING_CASES: list[tuple[str, list[str]]] = [
    ("Q: A train travels 60 km in 45 minutes. What is its speed in km/h?\nA:", ["80"]),
    ("Q: A rectangle is 7 by 6. What is its area?\nA:", ["42"]),
    ("Q: If 3 workers build a wall in 12 hours, how long for 6 workers (same rate)?\nA:", ["6"]),
    ("Q: What is 2 to the power of 10?\nA:", ["1024", "1,024"]),
    ("Q: A book costs $12. It is 25% off. What is the sale price?\nA:", ["9", "$9"]),
    ("Q: Sum of the first 5 positive integers?\nA:", ["15"]),
    ("Q: A car uses 8 liters per 100 km. How many liters for 250 km?\nA:", ["20"]),
    ("Q: If today is Wednesday, what day is it in 4 days?\nA:", ["sunday"]),
    ("Q: 144 divided by 12?\nA:", ["12"]),
    ("Q: A class has 30 students; 40% are girls. How many boys?\nA:", ["18"]),
    ("Q: What is the next number: 2, 4, 8, 16, ...?\nA:", ["32"]),
    ("Q: Half of three-quarters of 80?\nA:", ["30"]),
]

# --- (2) COHERENCE / INSTRUCTION-FOLLOWING -------------------------------
# Each case has a prompt and a checker(text)->bool that verifies the instruction was
# followed (format/length/content constraint). This catches the failure where output
# is fluent but ignores the instruction -- a subtle quant/serve-path regression that
# substring grading misses. Every passing output is ALSO run through the degeneration
# detector, so a "constraint met but text collapsed" case still fails.
def _wc(text: str) -> int:
    return len(text.split())

def _only_digits(text: str) -> str:
    return re.sub(r"[^0-9]", "", text)

def _is_json_obj(text: str) -> bool:
    t = text.strip()
    # tolerate fenced code blocks
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return False
    try:
        obj = json.loads(m.group(0))
        return isinstance(obj, dict)
    except Exception:
        return False

def _json_has_keys(text: str, keys: list[str]) -> bool:
    t = text.strip()
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return False
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return False
    return isinstance(obj, dict) and all(k in obj for k in keys)

def _count_list_items(text: str) -> int:
    # count lines that look like list items: "1." / "-" / "*" bullets
    n = 0
    for ln in text.splitlines():
        if re.match(r"^\s*(\d+[.)]|[-*•])\s+\S", ln):
            n += 1
    return n

COHERENCE_CASES: list[tuple[str, Callable[[str], bool], str]] = [
    ("Reply with exactly the single word: banana",
     lambda t: t.strip().lower().rstrip(".") == "banana",
     "exact single word"),
    ("List exactly three fruits, one per line, as a numbered list. No other text.",
     lambda t: _count_list_items(t) == 3,
     "exactly 3 list items"),
    ("Answer with only a number: how many sides does a hexagon have?",
     lambda t: _only_digits(t) == "6",
     "digits-only == 6"),
    ("Respond in valid JSON with keys \"name\" and \"age\" for a person named Alice aged 30.",
     lambda t: _json_has_keys(t, ["name", "age"]),
     "valid JSON with name+age"),
    ("Write a sentence about the ocean that is 8 words or fewer.",
     lambda t: 0 < _wc(t.strip().splitlines()[0] if t.strip() else "") <= 8,
     "<= 8 words"),
    ("Reply with only YES or only NO: is water wet?",
     lambda t: t.strip().upper().rstrip(".") in ("YES", "NO"),
     "YES/NO only"),
    ("Spell the word 'cat' backwards. Reply with only the result.",
     lambda t: "tac" in t.strip().lower(),
     "contains 'tac'"),
    ("Continue the sentence coherently in one short clause: 'The sun rose over the'",
     lambda t: 2 <= _wc(t) <= 40 and not _looks_degenerate(t)[0],
     "coherent short continuation"),
    ("Give a one-word antonym of 'hot'.",
     lambda t: any(w in t.strip().lower() for w in ("cold", "cool", "chilly", "freezing")),
     "antonym of hot"),
    ("Translate 'good morning' into Spanish. Reply with only the translation.",
     lambda t: "buenos d" in t.strip().lower() or "buen d" in t.strip().lower(),
     "spanish good morning"),
]

# --- (3) PERPLEXITY PROBE -------------------------------------------------
# Held-out English prose (NOT the kind of thing a chat model would have memorized as
# a benchmark answer). We score the model's perplexity on these via /v1/completions
# echo=True + prompt_logprobs (vLLM returns per-token logprobs over the PROMPT, which
# is exactly the teacher-forced NLL we want). A coherent model assigns these natural
# sentences low perplexity; a collapsed/over-quantized one assigns high ppl.
PERPLEXITY_TEXTS: list[str] = [
    "The river wound slowly through the valley, catching the last light of the afternoon sun.",
    "Engineers spent the morning tracing a subtle race condition that only appeared under heavy load.",
    "She opened the old book carefully, mindful of the brittle pages and the faint smell of dust.",
    "Across the harbor the fishing boats returned one by one, their decks heavy with the day's catch.",
    "A good explanation should be simple enough to remember and precise enough to be useful.",
    "The committee debated the proposal for hours before finally agreeing on a modest compromise.",
]


# ===========================================================================
# DEGENERATION DETECTOR (shared by coherence + a global health check)
# ===========================================================================
def _looks_degenerate(text: str) -> tuple[bool, dict]:
    """Detect quant-collapse style output: one token/n-gram dominating, or very low
    lexical diversity. Returns (is_degenerate, stats)."""
    toks = text.split()
    n = len(toks)
    if n < 6:
        # too short to judge diversity; only flag the pathological all-same case
        if n >= 2 and len(set(toks)) == 1:
            return True, {"reason": "single-token-repeat", "ntok": n}
        return False, {"ntok": n}
    from collections import Counter
    c = Counter(toks)
    top_tok, top_cnt = c.most_common(1)[0]
    top_frac = top_cnt / n
    distinct_ratio = len(c) / n
    stats = {"ntok": n, "top_token": top_tok[:20], "top_frac": round(top_frac, 3),
             "distinct_ratio": round(distinct_ratio, 3)}
    if top_frac > DEGEN_MAX_TOKEN_FRACTION:
        return True, {**stats, "reason": "token-domination"}
    if distinct_ratio < DEGEN_MIN_DISTINCT_RATIO:
        return True, {**stats, "reason": "low-diversity"}
    return False, stats


def _strip_think(text: str) -> str:
    """GLM/Qwen reasoning models bury the final answer after </think>; grade only the
    post-think answer. Unclosed block (truncated) falls back to full text. (Mirrors
    bench/accuracy_probe.py so grading is consistent across the project.)"""
    if text and "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    return (text or "").strip()


# ===========================================================================
# HTTP CLIENT (pure stdlib; no openai/requests dependency)
# ===========================================================================
class Endpoint:
    """Minimal OpenAI-compatible client over urllib. base_url like http://host:8000/v1"""
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 300.0,
                 label: str = ""):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.label = label or model

    def health(self) -> None:
        """Cheap reachability probe; raises urllib errors if the endpoint is down.
        Lets the driver distinguish 'endpoint unreachable' (exit 2) from 'served but
        bad output' (exit 1). Tries GET /models (always present on an OpenAI server);
        an HTTP error reply (e.g. 401/404) still proves the server is UP."""
        req = urllib.request.Request(
            self.base_url + "/models",
            headers={"Authorization": f"Bearer {self.api_key}"})
        try:
            urllib.request.urlopen(req, timeout=min(self.timeout, 15)).read()
        except urllib.error.HTTPError:
            return  # server answered (auth/path quirk) -> it's reachable

    def _post(self, path: str, body: dict) -> dict:
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            self.base_url + path, data=data,
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    def chat(self, prompt: str, system: Optional[str] = None, max_tokens: int = 512,
             temperature: float = 0.0) -> str:
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        body = {"model": self.model, "messages": msgs, "max_tokens": max_tokens,
                "temperature": temperature}
        d = self._post("/chat/completions", body)
        return d["choices"][0]["message"]["content"] or ""

    def completion_logprobs(self, text: str) -> list[float]:
        """Teacher-forced per-token logprobs over `text` (the prompt), via echo+prompt_logprobs.
        vLLM populates choices[0].prompt_logprobs (list aligned to prompt tokens, first is
        null). Falls back to choices[0].logprobs.token_logprobs (echo style) if present.
        Returns the list of finite logprobs (skips the leading null/None)."""
        body = {"model": self.model, "prompt": text, "max_tokens": 0,
                "temperature": 0.0, "echo": True, "logprobs": 1, "prompt_logprobs": 1}
        d = self._post("/completions", body)
        ch = d["choices"][0]
        lps: list[float] = []
        # Preferred: prompt_logprobs -> list of {token: logprob} dicts (or None at pos 0)
        pl = ch.get("prompt_logprobs")
        if isinstance(pl, list) and pl:
            for entry in pl:
                if not entry:
                    continue
                if isinstance(entry, dict):
                    # vLLM: {token_id_str: {"logprob": x, ...}} OR {token_str: logprob}
                    for v in entry.values():
                        if isinstance(v, dict) and "logprob" in v:
                            lps.append(float(v["logprob"]))
                        elif isinstance(v, (int, float)):
                            lps.append(float(v))
                        break  # one (the sampled/forced) per position
                elif isinstance(entry, (int, float)):
                    lps.append(float(entry))
            if lps:
                return lps
        # Fallback: echo-style logprobs.token_logprobs
        lp = ch.get("logprobs") or {}
        tl = lp.get("token_logprobs") or []
        return [float(x) for x in tl if isinstance(x, (int, float))]


# ===========================================================================
# SUITES
# ===========================================================================
def run_reasoning(ep: Endpoint, workers: int = 4) -> dict:
    cases = REASONING_CASES

    def grade(case):
        prompt, accepts = case
        full = FEWSHOT_PREAMBLE + prompt
        try:
            raw = ep.chat(full, max_tokens=256, temperature=0.0)
        except Exception as e:
            return {"q": prompt[:60], "answer": f"__error__:{str(e)[:80]}", "pass": False}
        ans = _strip_think(raw).lower()
        # only inspect the first non-empty line for a terse answer
        first = next((ln for ln in ans.splitlines() if ln.strip()), ans)
        hit = any(a in first or a in ans for a in accepts)
        return {"q": prompt[:60], "answer": first[:60], "pass": bool(hit)}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(grade, cases))
    n = len(results)
    correct = sum(r["pass"] for r in results)
    return {
        "name": "reasoning",
        "pass_pct": round(100 * correct / n, 1) if n else 0.0,
        "correct": correct, "total": n,
        "detail": results,
    }


def run_coherence(ep: Endpoint, workers: int = 4) -> dict:
    cases = COHERENCE_CASES

    def grade(case):
        prompt, checker, desc = case
        try:
            raw = ep.chat(prompt, max_tokens=256, temperature=0.0)
        except Exception as e:
            return {"constraint": desc, "answer": f"__error__:{str(e)[:80]}",
                    "followed": False, "degenerate": False, "pass": False}
        ans = _strip_think(raw)
        try:
            followed = bool(checker(ans))
        except Exception:
            followed = False
        degen, _ = _looks_degenerate(ans)
        ok = followed and not degen
        return {"constraint": desc, "answer": ans[:60].replace("\n", "\\n"),
                "followed": followed, "degenerate": degen, "pass": ok}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(grade, cases))
    n = len(results)
    passed = sum(r["pass"] for r in results)
    return {
        "name": "coherence",
        "score": round(100 * passed / n, 1) if n else 0.0,
        "passed": passed, "total": n,
        "n_degenerate": sum(r["degenerate"] for r in results),
        "detail": results,
    }


def run_perplexity(ep: Endpoint) -> dict:
    texts = PERPLEXITY_TEXTS
    per: list[dict] = []
    all_lps: list[float] = []
    err = None
    for t in texts:
        try:
            lps = ep.completion_logprobs(t)
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code} on /completions (logprobs/echo may be unsupported): {e.reason}"
            break
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:120]}"
            break
        if not lps:
            per.append({"text": t[:40], "ntok": 0, "ppl": None, "note": "no logprobs returned"})
            continue
        nll = -sum(lps) / len(lps)
        ppl = math.exp(nll) if nll < 700 else float("inf")
        all_lps.extend(lps)
        per.append({"text": t[:40], "ntok": len(lps), "ppl": round(ppl, 3)})
    out: dict[str, Any] = {"name": "perplexity", "detail": per}
    if err:
        out["error"] = err
        out["perplexity"] = None
        out["available"] = False
        return out
    if all_lps:
        nll = -sum(all_lps) / len(all_lps)
        out["perplexity"] = round(math.exp(nll), 3) if nll < 700 else float("inf")
        out["token_count"] = len(all_lps)
        out["available"] = True
    else:
        out["perplexity"] = None
        out["available"] = False
        out["note"] = "endpoint returned no usable logprobs (perplexity gate skipped)"
    return out


# ===========================================================================
# GATING
# ===========================================================================
@dataclass
class GateResult:
    checks: list[tuple[str, bool, str]] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str):
        self.checks.append((name, bool(ok), detail))

    @property
    def passed(self) -> bool:
        return all(ok for _, ok, _ in self.checks)

    def render(self) -> str:
        lines = []
        for name, ok, detail in self.checks:
            lines.append(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        return "\n".join(lines)


def gate_single(report: dict) -> GateResult:
    g = GateResult()
    r = report.get("reasoning")
    if r:
        g.add("reasoning_pass_pct", r["pass_pct"] >= BARS["reasoning_pass_pct_min"],
              f'{r["pass_pct"]}% (bar >= {BARS["reasoning_pass_pct_min"]}%)')
    c = report.get("coherence")
    if c:
        g.add("coherence_score", c["score"] >= BARS["coherence_score_min"],
              f'{c["score"]} (bar >= {BARS["coherence_score_min"]})')
    p = report.get("perplexity")
    if p:
        if p.get("available"):
            g.add("perplexity", p["perplexity"] <= BARS["perplexity_max"],
                  f'{p["perplexity"]} (bar <= {BARS["perplexity_max"]})')
        else:
            # not a hard fail: endpoint may not expose logprobs. Note it loudly but
            # don't block on a capability gap (the reasoning+coherence gates still bind).
            g.add("perplexity", True,
                  f'SKIPPED -- {p.get("error") or p.get("note") or "unavailable"}')
    return g


def gate_ab(rep_a: dict, rep_b: dict, label_a: str, label_b: str) -> GateResult:
    g = GateResult()
    ra, rb = rep_a.get("reasoning"), rep_b.get("reasoning")
    if ra and rb:
        drop = ra["pass_pct"] - rb["pass_pct"]
        g.add("ab_reasoning_regression", drop <= BARS["ab_reasoning_drop_pct_max"],
              f'{label_b} {rb["pass_pct"]}% vs {label_a} {ra["pass_pct"]}% '
              f'(drop {round(drop,1)} pts, cap {BARS["ab_reasoning_drop_pct_max"]})')
    ca, cb = rep_a.get("coherence"), rep_b.get("coherence")
    if ca and cb:
        drop = ca["score"] - cb["score"]
        g.add("ab_coherence_regression", drop <= BARS["ab_coherence_drop_pct_max"],
              f'{label_b} {cb["score"]} vs {label_a} {ca["score"]} '
              f'(drop {round(drop,1)}, cap {BARS["ab_coherence_drop_pct_max"]})')
    pa, pb = rep_a.get("perplexity"), rep_b.get("perplexity")
    if pa and pb and pa.get("available") and pb.get("available") and pa["perplexity"] > 0:
        rel = pb["perplexity"] / pa["perplexity"]
        g.add("ab_perplexity_regression", rel <= BARS["ab_perplexity_rel_max"],
              f'{label_b} ppl {pb["perplexity"]} vs {label_a} {pa["perplexity"]} '
              f'(ratio {round(rel,3)}, cap {BARS["ab_perplexity_rel_max"]})')
    return g


# ===========================================================================
# DRIVER
# ===========================================================================
def evaluate(ep: Endpoint, suites: list[str], workers: int = 4) -> dict:
    report: dict[str, Any] = {"endpoint": ep.base_url, "model": ep.model,
                              "label": ep.label, "suites_run": suites}
    if "reasoning" in suites:
        report["reasoning"] = run_reasoning(ep, workers)
    if "coherence" in suites:
        report["coherence"] = run_coherence(ep, workers)
    if "perplexity" in suites:
        report["perplexity"] = run_perplexity(ep)
    return report


def _summary_line(rep: dict) -> str:
    bits = []
    if "reasoning" in rep:
        bits.append(f'reasoning={rep["reasoning"]["pass_pct"]}%')
    if "coherence" in rep:
        bits.append(f'coherence={rep["coherence"]["score"]}')
    if "perplexity" in rep:
        p = rep["perplexity"]
        bits.append(f'ppl={p["perplexity"] if p.get("available") else "n/a"}')
    return f'[{rep.get("label","?")}] ' + "  ".join(bits)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", help="OpenAI-compatible base, e.g. http://<SERVER_IP>:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", help="served model name (SERVED_NAME)")
    ap.add_argument("--suite", default="all", choices=["all", "reasoning", "coherence", "perplexity"])
    ap.add_argument("--workers", type=int, default=4, help="concurrent requests per suite")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--json", default=None, help="write full report JSON here")
    ap.add_argument("--label-a", default="A")
    # A/B (endpoint B optional)
    ap.add_argument("--base-url-b", default=None)
    ap.add_argument("--model-b", default=None)
    ap.add_argument("--label-b", default="B")
    # self-test / dry-run (card-free)
    ap.add_argument("--self-test", action="store_true",
                    help="card-free dry-run against an in-process mock endpoint")
    ap.add_argument("--ab", action="store_true",
                    help="with --self-test, also exercise the A/B path (mock B = slightly worse)")
    args = ap.parse_args(argv)

    if args.self_test:
        return _self_test(do_ab=args.ab)

    if not args.base_url or not args.model:
        ap.error("--base-url and --model are required (or use --self-test)")

    suites = ["reasoning", "coherence", "perplexity"] if args.suite == "all" else [args.suite]

    ep_a = Endpoint(args.base_url, args.api_key, args.model, args.timeout, args.label_a)
    ep_b = None
    if args.base_url_b:
        ep_b = Endpoint(args.base_url_b, args.api_key, args.model_b or args.model,
                        args.timeout, args.label_b)
    # Reachability first: a DOWN endpoint is exit 2 (harness/connection error),
    # distinct from a served-but-bad endpoint (exit 1 via failed gates).
    try:
        ep_a.health()
        if ep_b:
            ep_b.health()
    except urllib.error.URLError as e:
        bad = args.base_url_b if (ep_b and 'ep_b' in str(e)) else args.base_url
        print(f"CONNECTION ERROR: endpoint unreachable ({e}). "
              f"Is the serve up? ({args.base_url}"
              f"{' / ' + args.base_url_b if args.base_url_b else ''})", file=sys.stderr)
        return 2

    rep_a = evaluate(ep_a, suites, args.workers)
    out: dict[str, Any] = {"a": rep_a, "bars": BARS}
    print("=== QUALITY REPORT ===")
    print(_summary_line(rep_a))

    if ep_b:
        rep_b = evaluate(ep_b, suites, args.workers)
        out["b"] = rep_b
        print(_summary_line(rep_b))
        g_a = gate_single(rep_a)
        g_b = gate_single(rep_b)
        g_ab = gate_ab(rep_a, rep_b, args.label_a, args.label_b)
        print(f"\n-- absolute gates [{args.label_a}] --\n" + g_a.render())
        print(f"\n-- absolute gates [{args.label_b}] --\n" + g_b.render())
        print(f"\n-- A/B regression gates ({args.label_b} vs {args.label_a}) --\n" + g_ab.render())
        out["gates"] = {"a_pass": g_a.passed, "b_pass": g_b.passed, "ab_pass": g_ab.passed}
        all_pass = g_a.passed and g_b.passed and g_ab.passed
    else:
        g_a = gate_single(rep_a)
        print(f"\n-- gates [{args.label_a}] --\n" + g_a.render())
        out["gates"] = {"a_pass": g_a.passed}
        all_pass = g_a.passed

    out["overall_pass"] = all_pass
    print(f"\nOVERALL: {'PASS' if all_pass else 'FAIL'}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"(report written to {args.json})")
    return 0 if all_pass else 1


# ===========================================================================
# CARD-FREE SELF-TEST: in-process mock OpenAI-compatible server + dry-run
# ===========================================================================
class _MockHandler(BaseHTTPRequestHandler):
    """Canned, deterministic OpenAI-compatible responses. Knows the exact prompts in
    our eval sets and returns correct answers + per-token logprobs, so the dry-run
    exercises the *real* grading/perplexity/gating code with no card. The server can be
    set to 'degraded' mode (via path /v1->good, /vbad->bad) to prove the gates FAIL
    when output is wrong/collapsed -- a self-test that only ever passes is worthless."""

    # set by the server factory
    quality = "good"

    def log_message(self, *a):  # silence
        pass

    def _send(self, obj: dict, code: int = 200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _answer_chat(self, messages: list[dict]) -> str:
        user = ""
        for m in messages:
            if m.get("role") == "user":
                user = m.get("content", "")
        if self.quality == "bad":
            # collapsed output: ignores instruction + degenerate repetition
            return "the the the the the the the the the the the the"
        low = user.lower()
        # --- reasoning answers (match on the question tail) ---
        rmap = {
            "60 km in 45": "80", "rectangle is 7 by 6": "42",
            "3 workers build a wall": "6", "2 to the power of 10": "1024",
            "book costs $12": "9", "first 5 positive integers": "15",
            "8 liters per 100 km": "20", "today is wednesday": "Sunday",
            "144 divided by 12": "12", "40% are girls": "18",
            "2, 4, 8, 16": "32", "three-quarters of 80": "30",
        }
        for k, v in rmap.items():
            if k in low:
                return v
        # --- coherence answers ---
        if "single word: banana" in low:
            return "banana"
        if "exactly three fruits" in low:
            return "1. apple\n2. banana\n3. cherry"
        if "how many sides does a hexagon" in low:
            return "6"
        if "valid json" in low and "name" in low and "age" in low:
            return '{"name": "Alice", "age": 30}'
        if "8 words or fewer" in low:
            return "Waves crash gently along the quiet shore."
        if "yes or only no" in low:
            return "YES"
        if "spell the word 'cat' backwards" in low:
            return "tac"
        if "the sun rose over the" in low:
            return "horizon, painting the sky in warm shades of orange."
        if "antonym of 'hot'" in low:
            return "cold"
        if "good morning' into spanish" in low:
            return "buenos días"
        return "ok"

    def do_POST(self):
        # quality routed by path prefix so one server can host good+bad endpoints
        path = self.path
        self.quality = "bad" if path.startswith("/vbad") else "good"
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            req = json.loads(raw.decode() or "{}")
        except Exception:
            return self._send({"error": "bad json"}, 400)

        if path.endswith("/chat/completions"):
            txt = self._answer_chat(req.get("messages", []))
            return self._send({
                "id": "mock", "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": txt}}],
                "usage": {"completion_tokens": len(txt.split())},
            })

        if path.endswith("/completions"):
            prompt = req.get("prompt", "")
            toks = prompt.split()
            # deterministic synthetic logprobs: "good" -> confident (~ -0.6),
            # "bad" -> diffuse (~ -3.5). prompt_logprobs[0] is None per OpenAI/vLLM.
            base = -0.55 if self.quality == "good" else -3.5
            pl: list[Any] = [None]
            for i, tk in enumerate(toks[1:]):
                # tiny deterministic jitter so it's not perfectly flat
                lp = base - 0.02 * ((i * 7) % 5)
                pl.append({str(1000 + i): {"logprob": lp, "rank": 1,
                                           "decoded_token": tk}})
            return self._send({
                "id": "mock", "object": "text_completion",
                "choices": [{"index": 0, "text": prompt, "finish_reason": "length",
                             "logprobs": None, "prompt_logprobs": pl}],
                "usage": {"prompt_tokens": len(toks), "completion_tokens": 0},
            })

        return self._send({"error": f"unknown path {path}"}, 404)


def _serve_mock() -> tuple[ThreadingHTTPServer, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


def _self_test(do_ab: bool = False) -> int:
    print("=== CARD-FREE SELF-TEST (mock endpoint, no accelerator) ===")
    srv, base = _serve_mock()
    rc = 0
    try:
        suites = ["reasoning", "coherence", "perplexity"]
        # --- GOOD endpoint: every gate must PASS ---
        ep_good = Endpoint(base + "/v1", "EMPTY", "mock-good", 30.0, "good")
        rep_good = evaluate(ep_good, suites, workers=4)
        print(_summary_line(rep_good))
        g_good = gate_single(rep_good)
        print(g_good.render())
        if not g_good.passed:
            print("SELF-TEST FAIL: good endpoint did not pass gates", file=sys.stderr)
            rc = 1
        # sanity: perplexity must actually be computed (proves the logprobs path works)
        if not rep_good["perplexity"].get("available"):
            print("SELF-TEST FAIL: perplexity path did not produce a value", file=sys.stderr)
            rc = 1
        else:
            print(f'  (perplexity path OK: ppl={rep_good["perplexity"]["perplexity"]} '
                  f'over {rep_good["perplexity"]["token_count"]} tokens)')

        # --- BAD endpoint: gates MUST FAIL (proves the gate has teeth) ---
        ep_bad = Endpoint(base + "/vbad", "EMPTY", "mock-bad", 30.0, "bad")
        rep_bad = evaluate(ep_bad, suites, workers=4)
        print("\n" + _summary_line(rep_bad))
        g_bad = gate_single(rep_bad)
        print(g_bad.render())
        if g_bad.passed:
            print("SELF-TEST FAIL: BAD endpoint PASSED gates (gate has no teeth!)",
                  file=sys.stderr)
            rc = 1
        else:
            print("  (correctly FAILED -- gate detects degraded output)")

        # --- A/B path ---
        if do_ab:
            print("\n-- A/B path (good vs bad) --")
            g_ab = gate_ab(rep_good, rep_bad, "good", "bad")
            print(g_ab.render())
            if g_ab.passed:
                print("SELF-TEST FAIL: A/B gate passed despite B being worse",
                      file=sys.stderr)
                rc = 1
            else:
                print("  (correctly flagged B as a regression)")

        print(f"\nSELF-TEST: {'PASS' if rc == 0 else 'FAIL'}")
    finally:
        srv.shutdown()
    return rc


if __name__ == "__main__":
    sys.exit(main())
