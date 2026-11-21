#!/usr/bin/env python3
"""TRUE steady-state client tok/s via streaming SSE inter-token latency.

Settles the "engine vs client tok/s gap": a NON-streaming curl divides total
tokens by a wall that INCLUDES prefill + TTFT + connection setup, which deflates
the apparent per-token rate on short gens. The correct client metric is the
median INTER-TOKEN latency measured on a stream=true response, EXCLUDING the
first chunk (prefill/TTFT). This script reports BOTH so the artifact is visible.

Talks raw SSE (requests, stream=True, no SDK) to /v1/completions so there is no
chat-template token inflation and no client-library buffering. Greedy + ignore_eos
so the gen is deterministic and reaches max_tokens.

Usage (run ON-CARD against the LIVE server; this is a pure CLIENT, no card use):
  python3 $HOME/AI/glm52/client_itl.py --n 200 --warmup 1 --runs 3
  python3 $HOME/AI/glm52/client_itl.py --model glm52 --n 200
"""
import argparse, json, statistics, sys, time
import urllib.request

def stream_once(url, key, model, prompt, n):
    body = json.dumps({
        "model": model, "prompt": prompt, "max_tokens": n,
        "temperature": 0, "stream": True, "ignore_eos": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(
        url, data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    tok_times = []          # perf_counter timestamp of each token-bearing chunk
    ntok = 0
    completion_tokens = None
    last = t0
    # urlopen + readline gives us SSE lines as they arrive (no client buffering)
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            now = time.perf_counter()
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            # usage-only final chunk carries the authoritative token count
            if obj.get("usage") and not obj.get("choices"):
                completion_tokens = obj["usage"].get("completion_tokens")
                continue
            ch = obj.get("choices") or []
            if not ch:
                continue
            txt = ch[0].get("text", "")
            if txt == "" and ch[0].get("finish_reason") is None:
                continue
            if ttft is None:
                ttft = now - t0
            else:
                tok_times.append(now - last)   # inter-chunk delta (excludes TTFT)
            last = now
            ntok += 1
    wall = time.perf_counter() - t0
    return {
        "wall_s": wall, "ttft_s": ttft or wall,
        "chunks": ntok, "completion_tokens": completion_tokens or ntok,
        "itl": tok_times,
    }

def summarize(r, n_requested):
    ct = r["completion_tokens"]
    wall = r["wall_s"]; ttft = r["ttft_s"]
    itl = r["itl"]
    # APPARENT (the user's flawed method): all tokens / full wall incl prefill+TTFT
    apparent = ct / wall if wall else 0
    # STEADY-STATE (correct): tokens after the first / (wall - ttft)
    steady_wall = wall - ttft
    steady = (ct - 1) / steady_wall if steady_wall > 0 else 0
    # Also report from per-chunk ITL median (robust to one slow chunk)
    med_itl = statistics.median(itl) if itl else 0
    itl_toks = (1.0 / med_itl) if med_itl else 0
    return apparent, steady, itl_toks, med_itl, ttft, wall, ct

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="<SERVER_IP>:8000")
    p.add_argument("--key", default="${VLLM_API_KEY}")
    p.add_argument("--model", default="glm52")
    p.add_argument("--n", type=int, default=200, help="max_tokens (use >=200 so prefix overhead is small)")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--prompt", default="Write a long detailed essay about the history of computing:")
    args = p.parse_args()
    url = f"http://{args.host}/v1/completions"

    for _ in range(args.warmup):
        try: stream_once(url, args.key, args.model, "warmup", 32)
        except Exception as e: print(f"warmup failed: {e}", file=sys.stderr)

    apparents, steadies, itls = [], [], []
    for i in range(args.runs):
        r = stream_once(url, args.key, args.model, args.prompt, args.n)
        ap, st, it, med, ttft, wall, ct = summarize(r, args.n)
        apparents.append(ap); steadies.append(st); itls.append(it)
        print(f"run {i+1}: completion_tokens={ct} wall={wall:.2f}s ttft={ttft:.2f}s | "
              f"APPARENT(non-stream-equiv)={ap:.1f} tok/s | STEADY-STATE={st:.1f} tok/s | "
              f"median-ITL={med*1000:.1f}ms -> {it:.1f} tok/s")
    print("\n=== SUMMARY (median of runs) ===")
    print(f"  APPARENT (tokens/full-wall, the FLAWED metric): {statistics.median(apparents):.1f} tok/s")
    print(f"  STEADY-STATE (excludes prefill/TTFT, TRUE client): {statistics.median(steadies):.1f} tok/s")
    print(f"  from median inter-token latency: {statistics.median(itls):.1f} tok/s")
    print("  -> Compare STEADY-STATE to engine (accept/gap_med). If within ~5-10%%, the gap is a")
    print("     measurement artifact (prefill+TTFT in the non-streaming wall), NOT a client overhead.")

if __name__ == "__main__":
    main()
