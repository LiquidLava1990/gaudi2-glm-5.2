#!/usr/bin/env python3
"""GLM MTP-at-concurrency load driver — sustain exactly C concurrent streaming
generations and measure the CLIENT-SIDE aggregate output tok/s over a steady window.

Pairs with the engine's own '/metrics' SpecDecoding accept-len + 'Avg generation
throughput' (read separately from the container log) — same aggregate the M3
conc-MTP result used. This is a pure CLIENT (no card use).

Design: a fixed pool of C worker threads, each looping fire->drain->refire for the
whole duration, so the in-flight count stays pinned at C. We bucket received tokens
by arrival time and report agg tok/s over [warmup, end] (excludes the prefill ramp).

Usage (ON-CARD against the live server):
  python3 mmel/conc_mtp_driver.py --conc 8 --secs 70 --warmup 15
"""
import argparse, json, threading, time, sys
import urllib.request

def worker(url, key, model, prompt, maxtok, deadline, stop_evt, tok_times, lock):
    body_tmpl = {"model": model, "max_tokens": maxtok, "temperature": 0,
                 "stream": True, "ignore_eos": True,
                 "stream_options": {"include_usage": True}}
    while time.perf_counter() < deadline and not stop_evt.is_set():
        body = dict(body_tmpl); body["prompt"] = prompt
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                for raw in resp:
                    if time.perf_counter() >= deadline or stop_evt.is_set():
                        break
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        obj = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    ch = obj.get("choices") or []
                    if not ch:
                        continue
                    txt = ch[0].get("text", "")
                    if txt == "" and ch[0].get("finish_reason") is None:
                        continue
                    now = time.perf_counter()
                    with lock:
                        tok_times.append(now)
        except Exception as e:
            sys.stderr.write(f"[worker] {type(e).__name__}: {e}\n")
            time.sleep(0.5)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="<SERVER_IP>:8000")
    p.add_argument("--key", default="${VLLM_API_KEY}")
    p.add_argument("--model", default="glm52")
    p.add_argument("--conc", type=int, required=True)
    p.add_argument("--secs", type=float, default=70.0, help="total drive seconds")
    p.add_argument("--warmup", type=float, default=15.0, help="ramp seconds excluded from the rate window")
    p.add_argument("--maxtok", type=int, default=1900)
    p.add_argument("--prompt", default="Write a long detailed technical essay about the history and future of computing, covering architectures, languages, and systems:")
    args = p.parse_args()
    url = f"http://{args.host}/v1/completions"

    tok_times = []; lock = threading.Lock(); stop_evt = threading.Event()
    t0 = time.perf_counter(); deadline = t0 + args.secs
    threads = [threading.Thread(target=worker, args=(url, args.key, args.model,
                    args.prompt, args.maxtok, deadline, stop_evt, tok_times, lock),
                    daemon=True) for _ in range(args.conc)]
    for t in threads: t.start()
    for t in threads: t.join(timeout=args.secs + 30)
    stop_evt.set()

    # steady-window aggregate: tokens that arrived in [t0+warmup, t0+secs]
    w_lo = t0 + args.warmup; w_hi = deadline
    with lock:
        steady = [x for x in tok_times if w_lo <= x <= w_hi]
        total = len(tok_times)
    win = max(1e-9, w_hi - w_lo)
    agg = len(steady) / win
    print(f"CONC={args.conc} secs={args.secs:.0f} warmup={args.warmup:.0f} maxtok={args.maxtok}")
    print(f"  total_chunks={total}  steady_chunks={len(steady)}  window={win:.1f}s")
    print(f"  AGG_TOKS_PER_S(client,steady)={agg:.1f}")

if __name__ == "__main__":
    main()
