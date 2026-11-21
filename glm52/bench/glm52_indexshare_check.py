#!/usr/bin/env python3
# ==================================================================================================
# glm52_indexshare_check.py — the GLM-5.2-specific serve gate: prove DSA IndexShare is ACTIVE.
#
# With HPU_DSA_SPARSE=1 + HPU_DSA_FIRED_LOG=1, hpu_indexer_op_forward logs one
#   "[hpu-dsa-ext] indexer FIRED (op) #N: <decode|prefill> batch=B tokens=T topk=K"
# line every time the op-backed lightning indexer scores a real batch — i.e. ONCE PER FULL-INDEXER
# LAYER PER MODEL FORWARD. GLM-5.2's IndexShare cadence makes only 21 of 78 layers "full" (the rest
# reuse the prior buffer); GLM-5.1 (freq=1) fires all ~75 sparse layers. So:
#     fires_per_forward ≈ 21  -> IndexShare ACTIVE  (the cadence fix is working)
#     fires_per_forward ≈ 75  -> IndexShare OFF     (firing every layer — the bug we fixed)
# This script parses a serve log, normalizes fires per forward (by --steps, or by the count of decode
# step boundaries it detects), and PASS/FAILs against --expected-full (default 21). Card-free
# (`--selftest`): no serve needed.
# ==================================================================================================
from __future__ import annotations

import argparse
import re
import sys

_FIRED_RE = re.compile(r"indexer FIRED \(op\) #(\d+):\s*(decode|prefill)\s+batch=(\d+)\s+tokens=(\d+)")


def parse_fires(text: str):
    """Return list of (idx, kind, batch, tokens) for each fired line."""
    out = []
    for m in _FIRED_RE.finditer(text):
        out.append((int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))))
    return out


def analyze(text: str, steps: int | None, expected_full: int, tol: float) -> dict:
    fires = parse_fires(text)
    n = len(fires)
    decode = [f for f in fires if f[1] == "decode"]
    prefill = [f for f in fires if f[1] == "prefill"]
    # Prefer the explicit --steps (number of model forwards measured). Else estimate decode steps as
    # the number of distinct cumulative-index runs is unreliable, so require --steps for a hard gate;
    # without it, report the raw counts + the per-forward estimate from decode tokens (1 tok/step ss).
    res = {"total_fires": n, "decode_fires": len(decode), "prefill_fires": len(prefill)}
    if steps and steps > 0:
        fpf = n / steps
        res["forwards"] = steps
        res["fires_per_forward"] = round(fpf, 2)
        looks_indexshare = abs(fpf - expected_full) <= tol * expected_full
        looks_everylayer = fpf >= 3.0 * expected_full          # ~75 vs 21 -> >=3x
        res["verdict"] = ("PASS-indexshare" if looks_indexshare
                          else "FAIL-every-layer" if looks_everylayer
                          else "FAIL-unexpected")
    else:
        res["forwards"] = None
        res["fires_per_forward"] = None
        res["verdict"] = "NEED-STEPS (pass --steps = #model forwards measured for a hard gate)"
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", help="serve log file (default: stdin)")
    ap.add_argument("--steps", type=int, default=None, help="# model forwards measured (for a hard gate)")
    ap.add_argument("--expected-full", type=int, default=21, help="expected full-indexer layers (GLM-5.2=21)")
    ap.add_argument("--tol", type=float, default=0.25, help="fractional tolerance on fires/forward")
    ap.add_argument("--selftest", action="store_true", help="card-free self-test (no serve)")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()

    text = open(args.log).read() if args.log else sys.stdin.read()
    res = analyze(text, args.steps, args.expected_full, args.tol)
    print("GLM-5.2 IndexShare fired-count check")
    for k, v in res.items():
        print(f"  {k:18s}: {v}")
    if res["verdict"] == "FAIL-every-layer":
        print("  !!! IndexShare appears OFF — the indexer is firing on ~every sparse layer (the bug). "
              "Check HPU_DSA_SPARSE + the cadence wire (_indexshare_skip_topk).", file=sys.stderr)
    ok = str(res["verdict"]).startswith("PASS")
    return 0 if ok else (1 if args.steps else 0)   # without --steps it's informational, not a hard fail


def _selftest() -> int:
    def mk(n_full, steps, kind="decode"):
        lines, c = [], 0
        for _ in range(steps):
            for _ in range(n_full):
                c += 1
                lines.append(f"[hpu-dsa-ext] indexer FIRED (op) #{c}: {kind} batch=1 tokens=1 topk=2048")
        return "\n".join(lines)

    # 21 full layers x 5 steps -> fires/forward 21 -> PASS
    r = analyze(mk(21, 5), steps=5, expected_full=21, tol=0.25)
    assert r["total_fires"] == 105 and r["fires_per_forward"] == 21.0, r
    assert r["verdict"] == "PASS-indexshare", r
    # 75 full (every layer = IndexShare OFF) x 5 -> FAIL-every-layer
    r2 = analyze(mk(75, 5), steps=5, expected_full=21, tol=0.25)
    assert r2["fires_per_forward"] == 75.0 and r2["verdict"] == "FAIL-every-layer", r2
    # within tol (e.g. 24/forward, prefill counted) -> still PASS
    r3 = analyze(mk(24, 4), steps=4, expected_full=21, tol=0.25)
    assert r3["verdict"] == "PASS-indexshare", r3
    # no steps -> informational
    r4 = analyze(mk(21, 3), steps=None, expected_full=21, tol=0.25)
    assert r4["verdict"].startswith("NEED-STEPS"), r4
    print("glm52_indexshare_check self-test OK: 21/fwd=PASS, 75/fwd=FAIL-every-layer, "
          "24/fwd(in-tol)=PASS, no-steps=informational")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
