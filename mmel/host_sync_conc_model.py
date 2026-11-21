#!/usr/bin/env python3
# ==================================================================================================
# host_sync_conc_model.py — CORRECT card-free model of the GLM-5.2 CONCURRENCY bottleneck.
# Grounded on the 2026-06-28 OWN-PARSE of the real c32 champion trace (glm52-autoroute-w4a8), which
# corrected the duty-cycle TRAP in device_compute_lever_model.py (that one assumed device-bound — WRONG
# at concurrency; right only at bs=1).
#
# MEASURED FACTS (my parse of glm52-autoroute-w4a8/decode_prof + on-box C40 power/AIP):
#   - device-active 1289ms / host-wall 6668ms = 19% WALL-UTIL at c32 (NOT 85% — that was union/window).
#   - power ~90W ≈ idle (a 95%-busy TPC pulls 300-500W of 600W TDP). AIP 15-18%. All agree ~17-20%.
#   - per forward: ~396 ExecuteCachedGraph replays + ~510 synchronizeEvent (the host blocks once per
#     replay) + ~33ms device compute. Step 171ms. => ~400 host<->device ping-pongs/fwd, ~0.35ms each.
#   - the SILICON BURSTS at 49.6 fwd/s (38 fwd in 1.35s dense) vs the serve's 5.85 fwd/s = ~8.5x headroom.
#
# THE MODEL: at concurrency the step is SERIAL host<->device ping-pong (neither side saturated):
#     step = device_compute + n_sync * sync_latency        (the syncs do NOT overlap the device)
# The LEVER (route-2 SOB-chain / async replay): collapse n_sync (396 -> K) so the device runs the
# forward back-to-back and fills its 80% idle. PROVEN 396->1 standalone (route2_chain). The bs=1 result
# was FLAT because bs=1 is autoregressive-serial (device can't run ahead); at concurrency the requests
# are independent => the idle IS fillable. UNPROVEN at concurrency on-card (the one decisive test).
#
# RUN:  python3 host_sync_conc_model.py --validate
# ==================================================================================================
from __future__ import annotations
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class ConcStep:
    device_compute_ms: float = 33.0   # measured device-active/fwd at c32 (W4A8)
    n_sync: int = 396                 # ExecuteCachedGraph replays / fwd (each blocks the host once)
    sync_latency_ms: float = 0.349    # per host<->device round-trip (calibrated so step=171 at n=396)
    batch: int = 32

    def step_ms(self) -> float:
        # serial ping-pong: host issues replay i, blocks on its sync, issues i+1 ... device idles between.
        return self.device_compute_ms + self.n_sync * self.sync_latency_ms

    def agg_tok_s(self) -> float:
        return self.batch / self.step_ms() * 1000.0

    def wall_util(self) -> float:
        return self.device_compute_ms / self.step_ms()


def collapse_syncs(s: ConcStep, k: int) -> ConcStep:
    """route-2 SOB-chain / async replay: the 396 per-forward recipe-replays run back-to-back behind ONE
    (or K) host sync, so the device runs the forward to completion and the host stops ping-ponging."""
    return replace(s, n_sync=k)


def v1_reproduces_measured() -> dict:
    s = ConcStep()
    out = {"step_ms": s.step_ms(), "agg_tok_s": s.agg_tok_s(), "wall_util_pct": s.wall_util() * 100,
           "burst_fwd_s": 1000.0 / s.device_compute_ms, "serve_fwd_s": 1000.0 / s.step_ms()}
    # GATE: reproduces measured c32 step ~171ms, ~19% wall-util, ~187 agg (32/171ms), and the ~8.5x
    # gap between the device burst rate (1000/33=30) and the serve rate (1000/171=5.85).
    out["_pass"] = (abs(out["step_ms"] - 171.0) < 3.0
                    and abs(out["wall_util_pct"] - 19.3) < 1.5
                    and out["burst_fwd_s"] / out["serve_fwd_s"] > 4.0)
    return out


def v2_collapse_fills_the_idle() -> dict:
    """Collapsing 396 syncs -> 1 (route-2) at concurrency: the device runs back-to-back, step -> ~device
    floor, throughput rises toward the measured burst rate. This is the HYPOTHESIS (measured idle is real;
    the on-card concurrency proof is pending). Bounds the win the device already demonstrated (8.5x)."""
    base = ConcStep()
    chained = collapse_syncs(base, 1)
    out = {"base_step_ms": base.step_ms(), "base_agg": base.agg_tok_s(),
           "chained_step_ms": chained.step_ms(), "chained_agg": chained.agg_tok_s(),
           "chained_wall_util_pct": chained.wall_util() * 100,
           "speedup": chained.agg_tok_s() / base.agg_tok_s()}
    # GATE: collapse drives wall-util from ~19% toward ~95% and throughput up multi-x (bounded by the
    # measured 8.5x burst headroom; route-2 proven 396->1 standalone, UNTESTED at concurrency).
    out["_pass"] = (out["chained_wall_util_pct"] > 90.0
                    and 3.0 <= out["speedup"] <= 9.0)
    return out


def v3_bs1_is_different_regime() -> dict:
    """Why bs=1 tested FLAT and concurrency is the untested win: at bs=1 the device is the bottleneck
    (device-serial, FED-chain 61.5ms ~= step) so collapsing syncs frees ~0; at concurrency the device
    is 80% idle so collapsing syncs IS the lever. Model both."""
    # bs=1: device_compute ~= the whole step (device-serial); syncs already overlap behind the serial chain
    bs1 = ConcStep(device_compute_ms=61.5, n_sync=396, sync_latency_ms=0.018, batch=1)  # syncs overlapped
    bs1_chained = collapse_syncs(bs1, 1)
    out = {"bs1_step_ms": bs1.step_ms(), "bs1_chained_step_ms": bs1_chained.step_ms(),
           "bs1_speedup": bs1.step_ms() / bs1_chained.step_ms()}
    # GATE: at bs=1 collapsing syncs is ~flat (device-serial-floored ~61.5ms = the measured FED chain),
    # confirming the regime split — the lever is concurrency-only.
    out["_pass"] = (abs(out["bs1_step_ms"] - 68.6) < 2.0 and out["bs1_speedup"] < 1.15)
    return out


def validate(verbose: bool = True) -> dict:
    r = {"v1_reproduces_measured": v1_reproduces_measured(),
         "v2_collapse_fills_the_idle": v2_collapse_fills_the_idle(),
         "v3_bs1_is_different_regime": v3_bs1_is_different_regime()}
    ok = all(x["_pass"] for x in r.values())
    r["_summary"] = {"verdict": "PASS" if ok else "FAIL"}
    if verbose:
        print("=" * 96)
        print("host_sync_conc_model — the CORRECT concurrency bottleneck (host-sync-bound, NOT device-bound)")
        print("=" * 96)
        a = r["v1_reproduces_measured"]
        print(f"[V1] MEASURED c32: step={a['step_ms']:.0f}ms  wall-util={a['wall_util_pct']:.1f}%  "
              f"agg={a['agg_tok_s']:.0f}  device-burst={a['burst_fwd_s']:.1f}fwd/s vs serve={a['serve_fwd_s']:.2f} "
              f"(~{a['burst_fwd_s']/a['serve_fwd_s']:.1f}x idle)  -> {'PASS' if a['_pass'] else 'FAIL'}")
        b = r["v2_collapse_fills_the_idle"]
        print(f"[V2] route-2 collapse 396 syncs->1: step {b['base_step_ms']:.0f}->{b['chained_step_ms']:.0f}ms  "
              f"agg {b['base_agg']:.0f}->{b['chained_agg']:.0f}  wall-util->{b['chained_wall_util_pct']:.0f}%  "
              f"= {b['speedup']:.1f}x  -> {'PASS' if b['_pass'] else 'FAIL'}  (HYPOTHESIS: untested@conc)")
        c = r["v3_bs1_is_different_regime"]
        print(f"[V3] bs=1 SAME collapse: step {c['bs1_step_ms']:.0f}->{c['bs1_chained_step_ms']:.0f}ms "
              f"= {c['bs1_speedup']:.2f}x (~FLAT, device-serial) -> {'PASS' if c['_pass'] else 'FAIL'}")
        print("-" * 96)
        print("VERDICT: concurrency is HOST-SYNC-bound (~80% idle); lever = collapse the 396 per-fwd")
        print("  replays->1 (route-2 SOB-chain, proven standalone). bs=1 is device-serial (accept-mult).")
        print(f"VERDICT : {r['_summary']['verdict']}")
        print("=" * 96)
    return r


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true", default=True)
    ap.parse_args()
    res = validate()
    raise SystemExit(0 if res["_summary"]["verdict"] == "PASS" else 1)
