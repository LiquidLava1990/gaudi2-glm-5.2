#!/usr/bin/env python3
"""CONCURRENCY discriminator for glm52 serve.

Applies the SAME host-worker-CPU(idle-subtracted)-vs-AIP discriminator that resolved the
single-stream dispute (decisive_v2) to CONCURRENCY. Run while a vllm-<cname> container serves.

For each concurrency level C: launch C steady-state decode streams (ignore_eos, long max_tokens),
let them reach steady decode, then sample BOTH:
  * AIP util (hl-smi, mean over 8 cards)
  * host worker-CPU% (sum of the container's worker python procs, in cores*100), via host /proc
and compute aggregate output tok/s over the steady window.

The IDLE host-CPU baseline (server up, NO requests) is measured ONCE up front and SUBTRACTED
-> "active host-CPU" = decode_hostCPU - idle_hostCPU. This subtraction is what made the
single-stream verdict decisive (async-sched/HCCL spin pegs ~9 cores even at IDLE).

VERDICT logic per level (active = idle-subtracted host-CPU, in cores):
  active >> 0 (many cores added by load)            -> HOST/SYNC-bound (launch/dispatch on path)
  active ~ 0  AND AIP high (>70%)                    -> DEVICE-bound (compute/read is the limit)
  active ~ 0  AND AIP low/mid (~40-60%, not rising)  -> DEVICE-SERIAL-per-microbatch (batch not filling engines)

Usage:
  conc_discriminator.py --cname vllm-glm52-conc-timed --api <SERVER_IP>:8000 \
     --key <KEY> --model glm52 --levels 1,16,64,128,256 --json out.json
"""
import argparse, asyncio, json, time, statistics as st, subprocess, os, sys, threading
from openai import AsyncOpenAI

HZ = os.sysconf("SC_CLK_TCK")

# ----- host-side samplers (run in a thread; identical method to decisive_v2_hostcpu.sh) -----
def _aip():
    try:
        o = subprocess.run(["hl-smi", "--query-aip=index,utilization.aip",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5).stdout
        return [float(l.split(",")[1]) for l in o.splitlines() if "," in l]
    except Exception:
        return []

def _wpids(cname):
    try:
        t = subprocess.run(["docker", "top", cname, "-eo", "pid,comm"],
                           capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return []
    out = []
    for ln in t.splitlines()[1:]:
        p = ln.split(None, 1)
        if len(p) >= 2 and any(k in p[1] for k in ("python", "pt_main", "VLLM", "ray")):
            out.append(p[0])
    return out

def _ticks(pids):
    d = {}
    for p in pids:
        try:
            with open(f"/proc/{p}/stat") as f:
                pr = f.read().split()
            d[p] = int(pr[13]) + int(pr[14])
        except Exception:
            pass
    return d

def sample(cname, dur):
    """Sample AIP + host worker-CPU for dur seconds. Returns (aip_mean, hostcpu_total_pct, n)."""
    pids = _wpids(cname)
    prev = _ticks(pids); tprev = time.time(); t0 = time.time()
    tot = []; aips = []
    while time.time() - t0 < dur:
        time.sleep(0.25)
        a = _aip(); cur = _ticks(pids); now = time.time(); dt = now - tprev
        if dt > 0:
            s = 0.0
            for p in pids:
                if p in cur and p in prev:
                    s += (cur[p] - prev[p]) / HZ / dt * 100.0
            tot.append(s)
        prev = cur; tprev = now
        if a:
            aips.append(st.mean(a))
    m = lambda x: st.mean(x) if x else 0.0
    return m(aips), m(tot), len(tot)

# ----- async steady-state load -----
LONGPROMPT = ("Write an extremely long, detailed, technical essay about distributed consensus "
              "algorithms, log-structured merge trees, and storage engine internals. Go into "
              "exhaustive depth and never stop, covering every subsystem in turn:")

class Load:
    """Keeps exactly C decode streams in flight (re-launches as they finish) until stop()."""
    def __init__(self, client, model, max_tokens):
        self.client = client; self.model = model; self.max_tokens = max_tokens
        self.stop_flag = False; self.tok = 0; self.lock = asyncio.Lock(); self.done = 0; self.err = 0
        # NEW (agg-0-at-high-C fix): track how many streams have actually started DECODING
        # (emitted >=1 chunk) and how many are in flight, so run_level can open the measure
        # window ONLY once steady decode is reached (a blind sleep(warm) is not enough at
        # C>=64: 64-256 simultaneously-submitted long-prompt reqs are still in chunked prefill
        # when the old window sampled -> 0 chunks arrived -> agg read EXACTLY 0.0 with err=0).
        self.started = 0          # distinct streams that have emitted their first token
        self.in_flight = 0        # streams currently open (post-create, pre-finish)
        self._seen = set()        # idx that have already counted toward `started`
        self.last_err = None      # first exception repr (surfaced; never silently eaten)

    async def _one(self, idx):
        self.in_flight += 1
        try:
            stream = await self.client.completions.create(
                model=self.model, prompt=LONGPROMPT + f" (stream {idx})",
                max_tokens=self.max_tokens, temperature=0.0, stream=True,
                extra_body={"ignore_eos": True})
            async for ch in stream:
                if self.stop_flag:
                    break
                if ch.choices and ch.choices[0].text:
                    # INCREMENT PER CHUNK (one chunk == one decoded token in vLLM stream).
                    # Steady-state throughput must count tokens AS THEY STREAM, not at request
                    # completion (a max_tokens=1500 stream takes ~100s to finish; at low C no
                    # request completes inside the measure window -> the old completion-only
                    # counter read 0). The window snapshot below isolates the steady decode rate.
                    self.tok += 1
                    if idx not in self._seen:
                        self._seen.add(idx); self.started += 1
            async with self.lock:
                self.done += 1
        except Exception as e:
            async with self.lock:
                self.err += 1
                if self.err <= 3:        # surface the FIRST few causes instead of silently eating them
                    self.last_err = repr(e)[:200]
        finally:
            self.in_flight -= 1

    async def worker(self, idx):
        i = idx
        while not self.stop_flag:
            await self._one(i); i += 1000


async def _await_steady(load, C, warm_s, log):
    """Open the measure window only AFTER decode is actually flowing.

    Waits until a QUORUM of the C streams have each emitted >=1 token AND the global token
    counter is advancing (true steady decode), capped at warm_s seconds. Returns the number
    of streams that reached decode. This replaces the blind `sleep(warm_s)` that let the
    window sample mid-prefill at high C (the agg==0.0 bug). The event loop is yielded to on a
    tight 0.2s cadence so the C streaming sockets get serviced while we wait.
    """
    quorum = max(1, int(C * 0.8))      # 80% of streams decoding == steady enough to measure
    t0 = time.perf_counter(); last_tok = -1; stable = 0
    while time.perf_counter() - t0 < warm_s:
        await asyncio.sleep(0.2)
        adv = load.tok > last_tok       # counter advanced since last poll == tokens are flowing
        last_tok = load.tok
        if load.started >= quorum and adv:
            stable += 1
            if stable >= 5:             # ~1s of confirmed advancing decode at quorum -> steady
                break
        else:
            stable = 0
    waited = time.perf_counter() - t0
    log(f"        warm: {load.started}/{C} streams decoding, in_flight={load.in_flight}, "
        f"tok={load.tok} after {waited:.1f}s (quorum>={quorum})")
    return load.started


async def run_level(client, model, cname, C, warm_s, win_s, max_tokens, log):
    load = Load(client, model, max_tokens)
    # STAGGERED launch: submitting 256 long-prompt prefills in one tick collides them in the
    # prefill budget and delays first-token; a tiny stagger lets the scheduler interleave decode.
    workers = []
    for i in range(C):
        workers.append(asyncio.create_task(load.worker(i)))
        if C > 16 and (i % 16 == 15):
            await asyncio.sleep(0.05)
    # ramp to steady decode (first-token barrier, NOT a blind sleep) — the agg-0-at-high-C fix
    started = await _await_steady(load, C, warm_s, log)

    # measure window: snapshot the streamed-token counter on the EVENT LOOP (so the streaming
    # callbacks keep firing) and run the blocking host sampler in an EXECUTOR thread so it can
    # never starve the loop. agg = (tok_end - tok_start) / wall over the actual streaming window.
    loop = asyncio.get_event_loop()
    samp_fut = loop.run_in_executor(None, sample, cname, win_s)   # AIP + host-CPU, non-blocking
    tok_start = load.tok
    t0 = time.perf_counter()
    # drive the loop on a 0.1s cadence for the full window so chunks are counted in real time
    while time.perf_counter() - t0 < win_s:
        await asyncio.sleep(0.1)
    wall = time.perf_counter() - t0
    toks = load.tok - tok_start
    agg = toks / wall if wall else 0
    aip_mean, host_pct, n_samp = await samp_fut                   # join the sampler

    load.stop_flag = True
    # let in-flight finish quickly
    try:
        await asyncio.wait_for(asyncio.gather(*workers, return_exceptions=True), timeout=120)
    except asyncio.TimeoutError:
        for w in workers:
            w.cancel()
    no_decode = (started < max(1, int(C * 0.8)))   # never reached steady decode in warm_s
    out = {"C": C, "agg_tok_s": round(agg, 1), "aip_mean": round(aip_mean, 1),
           "hostcpu_total_pct": round(host_pct, 0), "hostcpu_cores": round(host_pct/100, 2),
           "win_s": win_s, "samples": n_samp, "errors": load.err,
           "started": started, "tok_in_window": toks, "no_steady_decode": no_decode}
    if getattr(load, "last_err", None):
        out["first_err"] = load.last_err
    flag = ""
    if no_decode:
        flag = f"  <-- NO STEADY DECODE (only {started}/{C} streaming in {warm_s:.0f}s warm; raise --warm)"
    elif load.err:
        flag = f"  <-- {load.err} ERRORS (first: {getattr(load,'last_err','?')})"
    log(f"  [C={C:>3}] agg={out['agg_tok_s']:>7} tok/s | AIP={out['aip_mean']:>4}% | "
        f"hostCPU={out['hostcpu_total_pct']:>5}%(={out['hostcpu_cores']}c) | "
        f"started={started}/{C} tok_win={toks} n={n_samp} err={load.err}{flag}")
    return out

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cname", required=True)
    ap.add_argument("--api", required=True)         # ip:port
    ap.add_argument("--key", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--levels", default="1,16,64,128,256")
    ap.add_argument("--warm", type=float, default=8.0)
    ap.add_argument("--win", type=float, default=12.0)
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    client = AsyncOpenAI(base_url=f"http://{a.api}/v1", api_key=a.key, timeout=600)
    log = lambda *x: print(*x, flush=True)
    levels = [int(x) for x in a.levels.split(",") if x.strip()]

    # IDLE baseline (server up, NO requests) — the subtraction floor
    log("--- IDLE host-CPU baseline (no requests, 6s) ---")
    ia, ih, inn = sample(a.cname, 6.0)
    idle_cores = ih/100
    log(f"  [IDLE] AIP={ia:.1f}% hostCPU={ih:.0f}%(={idle_cores:.2f} cores) n={inn}")

    results = {"idle_aip": round(ia,1), "idle_hostcpu_pct": round(ih,0),
               "idle_cores": round(idle_cores,2), "levels": []}
    for C in levels:
        r = await run_level(client, a.model, a.cname, C, a.warm, a.win, a.max_tokens, log)
        r["active_hostcpu_pct"] = round(r["hostcpu_total_pct"] - ih, 0)
        r["active_cores"] = round(r["active_hostcpu_pct"]/100, 2)
        log(f"        -> active(idle-subtracted) hostCPU = {r['active_hostcpu_pct']}%(={r['active_cores']} cores)")
        results["levels"].append(r)
        await asyncio.sleep(2.0)  # settle between levels

    log("\n=== SUMMARY (C, agg tok/s, AIP%, active-hostCPU cores) ===")
    for r in results["levels"]:
        log(f"  C={r['C']:>3}  agg={r['agg_tok_s']:>7}  AIP={r['aip_mean']:>4}%  "
            f"active-host={r['active_cores']:>5}c  (raw-host={r['hostcpu_cores']}c)")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, indent=2)
        log(f"wrote {a.json}")

if __name__ == "__main__":
    asyncio.run(main())
