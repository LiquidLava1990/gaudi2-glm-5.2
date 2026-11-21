#!/usr/bin/env python3
"""STDLIB-ONLY concurrent load generator (no openai dep) for the dequant gate.

Fires --concurrency parallel streaming /v1/completions requests (urllib + threads;
the GIL releases during socket I/O so requests are genuinely concurrent). Purpose:
drive SUSTAINED batch decode so the on-device [step-timer] + board watts reflect
batch=concurrency. Reports aggregate tok/s + mean inter-token latency as JSON with
the SAME keys bench_client.py used, so the gate parser is unchanged. Greedy +
ignore_eos so every gen reaches max_tokens. Raw /v1/completions (no chat template)."""
import argparse, json, threading, queue, time, statistics, urllib.request

PROMPTS = [
    "Explain in detail how a CPU branch predictor works and why it matters.",
    "Write a long, well-commented Python function returning the nth Fibonacci number.",
    "Summarize the causes and consequences of the 2008 financial crisis in depth.",
    "Describe quicksort, its time complexity, and the inputs that degrade it.",
    "Explain TCP vs UDP, congestion control, and head-of-line blocking thoroughly.",
    "Give a detailed, practical tutorial on reducing LLM inference latency.",
    "Compare tensor, data, and pipeline parallelism for large-model serving.",
    "Write an essay explaining distributed consensus and the Raft protocol.",
]

def stream_one(base, key, model, prompt, n):
    body = json.dumps({"model": model, "prompt": prompt, "max_tokens": n,
                       "temperature": 0, "stream": True, "ignore_eos": True,
                       "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/completions", data=body,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; last = t0; itl = []; ntok = 0; ct = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"): continue
            p = line[5:].strip()
            if p == "[DONE]": break
            now = time.perf_counter()
            try: o = json.loads(p)
            except Exception: continue
            if o.get("usage") and not o.get("choices"):
                ct = o["usage"].get("completion_tokens"); continue
            ch = o.get("choices") or []
            if not ch: continue
            txt = ch[0].get("text", "")
            if txt == "" and ch[0].get("finish_reason") is None: continue
            if ttft is None: ttft = now - t0
            else: itl.append(now - last)
            last = now; ntok += 1
    return {"dur": time.perf_counter() - t0, "ttft": ttft or 0.0, "ntok": ct or ntok, "itl": itl}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--num-prompts", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    q = queue.Queue()
    for i in range(a.num_prompts): q.put(i)
    res = []; lock = threading.Lock()
    def work():
        while True:
            try: i = q.get_nowait()
            except queue.Empty: return
            pr = PROMPTS[i % len(PROMPTS)] + (" (variant %d)" % i)
            try:
                r = stream_one(a.base_url, a.api_key, a.model, pr, a.max_tokens); r["ok"] = True
            except Exception as e:
                r = {"ok": False, "err": str(e)[:200], "dur": 0.0, "ttft": 0.0, "ntok": 0, "itl": []}
            with lock: res.append(r)
            q.task_done()
    t0 = time.perf_counter()
    ts = [threading.Thread(target=work) for _ in range(a.concurrency)]
    for t in ts: t.start()
    for t in ts: t.join()
    wall = time.perf_counter() - t0
    ok = [r for r in res if r.get("ok")]; fail = [r for r in res if not r.get("ok")]
    tot = sum(r["ntok"] for r in ok)
    tpots = [statistics.mean(r["itl"]) * 1000 for r in ok if r["itl"]]
    out = {"concurrency": a.concurrency, "ok": len(ok), "fail": len(fail),
           "wall_s": round(wall, 2), "total_output_tokens": tot,
           "throughput_tok_s": round(tot / wall, 1) if wall else 0,
           "mean_tpot_ms": round(statistics.mean(tpots), 2) if tpots else None,
           "ttft_p50_s": round(statistics.median(sorted(r["ttft"] for r in ok)), 3) if ok else None}
    if fail: out["sample_error"] = fail[0].get("err")
    print(json.dumps(out, indent=2))
    if a.json:
        with open(a.json, "w") as f: json.dump(out, f)

if __name__ == "__main__":
    main()
