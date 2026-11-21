"""In-serve spec-decode accept measurement for GLM-5.2 (eagle head OR native MTP).
Reads vllm spec_decode counters before/after a code/reasoning batch -> per-position accept,
MEAN ACCEPT-LEN (the single-stream lever), and aggregate tok/s. Model name = glm52.

  python3 glm52/serve_accept_glm52.py                 # batch (concurrency) accept
  python3 glm52/serve_accept_glm52.py --single        # one stream at a time (single-stream accept-len)
"""
import argparse, json, time, urllib.request

API = "<SERVER_IP>:8000"; KEY = "${VLLM_API_KEY}"
H = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}


def metrics():
    r = urllib.request.Request(f"http://{API}/metrics", headers={"Authorization": f"Bearer {KEY}"})
    m = urllib.request.urlopen(r, timeout=20).read().decode()
    out = {}
    for l in m.splitlines():
        if l.startswith("#") or not l.strip():
            continue
        if any(t in l for t in ("spec_decode", "num_accepted", "num_draft", "drafts", "accepted_tokens",
                                "draft_tokens", "num_drafts")):
            try:
                k = l.split("{")[0] if "{" in l else l.split()[0]
                out[k] = out.get(k, 0.0) + float(l.split()[-1])
            except Exception:
                pass
    return out


PROMPTS = [
    "Write a Python function to merge two sorted linked lists and explain the complexity.",
    "Explain step by step how a B-tree insertion splits a full node, then give pseudocode.",
    "Implement an LRU cache with O(1) get and put; walk through the data structures.",
    "Write a bash script that finds files over 100MB modified in the last 7 days, sorted by size.",
    "As an agent with tools search(q) and read(url), plan the calls to answer who founded Redis and when.",
    "Refactor nested callbacks into async/await in JavaScript and explain why it's clearer.",
    "Prove that the square root of 2 is irrational.",
    "Write a Dockerfile for a Python FastAPI app with a multi-stage build; explain each stage.",
]


def fire(p, mt=128):
    body = json.dumps({"model": "glm52", "prompt": p, "max_tokens": mt, "temperature": 0, "ignore_eos": True}).encode()
    r = urllib.request.Request(f"http://{API}/v1/completions", data=body, headers=H)
    t = time.time()
    d = json.loads(urllib.request.urlopen(r, timeout=900).read())
    return d["usage"]["completion_tokens"], time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true", help="fire one request at a time (single-stream accept-len)")
    ap.add_argument("--mt", type=int, default=128)
    a = ap.parse_args()
    s0 = metrics()
    print("spec_decode metrics present:", sorted(s0.keys()) or "(none yet)", flush=True)
    t0 = time.time(); toks = 0
    if a.single:
        from concurrent.futures import ThreadPoolExecutor  # noqa: F401  (kept for symmetry)
        for i, p in enumerate(PROMPTS):
            tk, dt = fire(p, a.mt); toks += tk
            print(f"  req {i+1}/{len(PROMPTS)}: {tk} tok in {dt:.1f}s ({tk/dt:.1f} tok/s)", flush=True)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=len(PROMPTS)) as ex:
            for tk, dt in ex.map(lambda p: fire(p, a.mt), PROMPTS):
                toks += tk
    wall = time.time() - t0
    s1 = metrics()
    # vllm v1 spec metrics: vllm:spec_decode_num_accepted_tokens_total, ..._num_draft_tokens_total,
    # ..._num_drafts_total. mean-accept-len = accepted/drafts + 1 (the bonus token); per-pos = accepted/draft.
    def pick(*frags):
        for k in s1:
            if all(f in k for f in frags):
                return k
        return None
    akey = pick("accepted", "token") or pick("accept")
    dkey = pick("draft", "token")
    nkey = pick("num_drafts") or pick("drafts")
    print(f"\n=== GLM-5.2 spec-decode — LIVE ({'single-stream' if a.single else 'concurrent'}) ===", flush=True)
    print(f"tok/s aggregate = {toks/wall:.1f}  ({toks} tok, {wall:.1f}s, {len(PROMPTS)} reqs)", flush=True)
    acc = (s1.get(akey, 0) - s0.get(akey, 0)) if akey else 0
    draft = (s1.get(dkey, 0) - s0.get(dkey, 0)) if dkey else 0
    ndr = (s1.get(nkey, 0) - s0.get(nkey, 0)) if nkey else 0
    if akey and dkey:
        print(f"accepted_tokens={acc:.0f}  draft_tokens={draft:.0f}  per-position accept = {acc/max(draft,1)*100:.1f}%", flush=True)
    if akey and nkey and ndr > 0:
        # mean accept-LEN = (accepted draft tokens + 1 bonus) per draft step
        print(f"num_drafts(steps)={ndr:.0f}  MEAN ACCEPT-LEN = {acc/ndr + 1:.3f}  (native ref 2.26)", flush=True)
    if not (akey and dkey):
        print(f"spec_decode counters not found; keys={sorted(s1.keys())}", flush=True)


if __name__ == "__main__":
    main()
