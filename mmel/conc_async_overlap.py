#!/usr/bin/env python3
# ==================================================================================================
# conc_async_overlap.py  —  Task #8 (c): ASYNC SCHEDULING — overlap host scheduling with device compute.
#
# CARD-FREE design + DEPENDENCY MODEL + SIMULATOR. Async scheduling attacks the host-dispatch wall
# (single-stream decode idles the device ~85-98%/step: 91,020 kernel launches/token, Optimization
# Guide §A). It overlaps the HOST critical path (input prep for step N+1, output copy/sampler of
# step N) BEHIND the device forward, so as the batch widens the FIXED host cost is hidden AND amortized.
#
# THE TWO WIRED KNOBS (this is wiring + a sweep prior, NOT a new kernel):
#   1. --async-scheduling (V1 path; hpu_model_runner.py:1250 use_async_scheduling) — HOST-overlap:
#        async-output buffer (:1255-1257, pinned) defers the prev step's output materialization off
#        the critical path; input prep for N+1 overlaps N's device work.
#   2. HPU_ASYNC_REPLAY=1 (_vllm_gaudi_asyncsnap/...:855-863) — DEVICE-overlap:
#        wrap_in_hpu_graph(asynchronous=True) flips captured-graph replay from SYNCHRONOUS (worker
#        blocks in replayV3 until the forward drains -> the 190ms MTP floor, 82% idle) to ASYNC
#        (replay queues + returns -> worker issues forward N+1 while N runs on device).
#
# THE HARD GATE (must not be violated):
#   use_async_spec_decode = use_async_scheduling and speculative_config is not None  (:1260), with
#   `assert not self.use_async_spec_decode` (:1262) in STOCK. So async-scheduling + spec-decode TOGETHER
#   is asserted-OFF unless the asyncsnap deferred-host-materialization path (_async_spec_*, :1329-1352)
#   is the live image. This file MODELS that guard and asserts a bad config is caught card-free.
#
# GROUNDING:
#   * _src/vllm_gaudi/v1/worker/hpu_model_runner.py:1250-1262 — use_async_scheduling, async-output
#       buffer, the async-spec guard + assert
#   * _src/_vllm_gaudi_asyncsnap/v1/worker/hpu_model_runner.py:855-863 — HPU_ASYNC_REPLAY
#   * Gaudi2_Kernel/Gaudi2_Optimization_Guide.md §A — host-dispatch root cause; --async-scheduling is
#       the V1 overlap path; the c100/200 instability (qwen36_tp8_ep_s256 -> 0 tok/s)
#   * Gaudi2_Kernel/PROJECT_FINDINGS.md §C — sampler 6.1ms/tok, async-output .synchronize 4.2ms/tok
#
# RUN:  python3 conc_async_overlap.py --validate   (card-free; pipeline DAG + overlap simulator + guard)
# ==================================================================================================
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# ==================================================================================================
#  THE PER-STEP PIPELINE  (host vs device stages) — the dep model async scheduling reshapes
# ==================================================================================================
# Per decode step the work is:
#   prep_N (HOST)  ->  forward_N (DEVICE)  ->  sample_N (HOST, RAW on forward logits)  ->  copy_N (D2H)
# Async scheduling exploits two overlaps ACROSS steps:
#   (O1) prep_(N+1)  ||  forward_N        — inputs for N+1 don't need N's device output (greedy V1)
#   (O2) copy_N      ||  forward_(N+1)     — D2H on PDMA overlaps next forward on MME/TPC
# SAFE/UNSAFE edges (the dependency analysis):
#   SAFE  : prep_(N+1) overlaps forward_N           (block tables/positions are scheduler-side)
#   SAFE  : copy_N overlaps forward_(N+1)            (different engines)
#   UNSAFE: sample_N after forward_N                 (RAW on logits — can't overlap; CAN fold into graph)
#   UNSAFE(spec): prep_(N+1) needs N's ACCEPTED COUNT -> O1 breaks under spec unless deferred-materialized

@dataclass(frozen=True)
class Stage:
    name: str
    where: str   # "host" | "device" | "copy"


_STAGES: Dict[str, Stage] = {
    "prep":    Stage("prep", "host"),       # _prepare_inputs (positions/slot_mapping/block tables)
    "forward": Stage("forward", "device"),  # the captured graph replay
    "sample":  Stage("sample", "host"),     # sampler + logits tail
    "copy":    Stage("copy", "copy"),       # async output D2H (.synchronize+.tolist)
}

# Intra-step RAW edges (consumer <- producer)
_INTRA_EDGES: List[Tuple[str, str]] = [
    ("forward", "prep"),     # forward needs prepared inputs
    ("sample", "forward"),   # sampler needs forward logits (RAW — the un-overlappable one)
    ("copy", "sample"),      # output copy needs the sampled ids
]

# Cross-step overlap edges (what async scheduling ALLOWS to run concurrently). These are NOT data
# deps; they are SCHEDULING freedoms that are legal because no RAW edge connects them.
_OVERLAP_PAIRS_GREEDY: List[Tuple[str, str]] = [
    ("prep@N+1", "forward@N"),   # O1
    ("copy@N", "forward@N+1"),   # O2
]


# ==================================================================================================
#  THE GUARD  (async + spec) — modeled so a bad config is caught card-free
# ==================================================================================================
def async_spec_allowed(async_scheduling: bool, spec_enabled: bool, deferred_materialization: bool) -> bool:
    """Mirror hpu_model_runner.py:1260-1262. async+spec together is ALLOWED only if the asyncsnap
    deferred-host-materialization path is present (deferred_materialization=True). On stock it is
    asserted-off. Returns True iff the config is legal to run."""
    use_async_spec = async_scheduling and spec_enabled
    if not use_async_spec:
        return True               # no conflict (either async-only or spec-only or neither)
    return deferred_materialization  # async+spec only legal with the deferred path (asyncsnap)


# ==================================================================================================
#  OVERLAP SIMULATOR  (predict overlapped vs serial wall — a sweep PRIOR, not a measurement)
# ==================================================================================================
@dataclass
class StepTimes:
    """Per-step stage times (ms). Defaults reflect the host-bound single-stream regime (Guide §A /
    PROJECT_FINDINGS §C): host work (prep+sample+copy) dominates; device forward is small at bs=1
    but GROWS with batch while host stays ~fixed."""
    prep_ms: float = 6.0       # _prepare_inputs host loop (grows weakly with batch)
    forward_ms: float = 8.0    # device forward (bs=1 host-bound floor; scale up for batch via factor)
    sample_ms: float = 6.1     # sampler + logits tail (PROJECT_FINDINGS §C: ~50% of host-serial dead time)
    copy_ms: float = 4.2       # async output .synchronize()+.tolist() (§C)

    def serial_wall(self) -> float:
        """No overlap: prep -> forward -> sample -> copy, all on the critical path."""
        return self.prep_ms + self.forward_ms + self.sample_ms + self.copy_ms

    def async_sched_wall(self, buffer_depth: int = 1) -> float:
        """--async-scheduling: prep@N+1 hides behind forward@N (O1) and copy@N hides behind
        forward@N+1 (O2). The steady-state per-step wall becomes the MAX of the overlapped lanes:
            host lane  = prep + sample        (prep of next overlaps this forward; sample is RAW post-forward)
            device lane= forward
            copy lane  = copy                  (overlaps next forward)
        Steady-state step = max(device, host_serial_remainder) where the un-hideable host remainder is
        the RAW sample (post-forward) + whatever prep/copy can't hide. With depth>=1 the copy hides;
        prep@N+1 hides; so the floor is forward + sample (sample is RAW, can only be removed by folding
        into the graph — a separate lever). buffer_depth<1 would re-serialize copy."""
        if buffer_depth < 1:
            return self.serial_wall()
        # sample is RAW on forward (cannot overlap its own forward); prep(next) and copy hide.
        return self.forward_ms + self.sample_ms

    def async_replay_wall(self) -> float:
        """HPU_ASYNC_REPLAY: the forward replay itself queues+returns, so the device-starve gap
        between replays is removed (the 190ms-style idle). Models as the device forward fully
        overlapping the host issue of the next forward -> the wall approaches max(host, device)
        rather than host+device. Combined with --async-scheduling the floor is max(forward, sample)."""
        # with async replay AND async scheduling: device runs continuously; the only host serial cost
        # left on the critical path is the RAW sampler that gates the NEXT token.
        return max(self.forward_ms, self.sample_ms)


# ==================================================================================================
#  V3 VALIDATORS
# ==================================================================================================
def v3a_dependency_edges_correct() -> dict:
    """V3a — the intra-step RAW edges and the SAFE overlap pairs are exactly the ones the design
    claims: sample is RAW on forward (un-overlappable), prep@N+1 and copy@N are SAFE to overlap."""
    raw = set(_INTRA_EDGES)
    out = {
        "sample_raw_on_forward": ("sample", "forward") in raw,
        "copy_raw_on_sample": ("copy", "sample") in raw,
        "forward_raw_on_prep": ("forward", "prep") in raw,
        "O1_prep_next_overlaps_forward": ("prep@N+1", "forward@N") in _OVERLAP_PAIRS_GREEDY,
        "O2_copy_overlaps_next_forward": ("copy@N", "forward@N+1") in _OVERLAP_PAIRS_GREEDY,
        # sample must NOT be in the overlap set (it is the one that cannot hide)
        "sample_not_overlappable": ("sample@N", "forward@N") not in _OVERLAP_PAIRS_GREEDY,
    }
    out["_pass"] = all(out.values())
    return out


def v3b_async_spec_guard() -> dict:
    """V3b — the async+spec guard (hpu_model_runner.py:1260-1262) is modeled correctly:
       async-only OK; spec-only OK; async+spec on STOCK rejected; async+spec on asyncsnap OK."""
    out = {
        "async_only_ok": async_spec_allowed(True, False, False) is True,
        "spec_only_ok": async_spec_allowed(False, True, False) is True,
        "async_plus_spec_stock_REJECTED": async_spec_allowed(True, True, False) is False,
        "async_plus_spec_asyncsnap_ok": async_spec_allowed(True, True, True) is True,
        "neither_ok": async_spec_allowed(False, False, False) is True,
    }
    out["_pass"] = all(out.values())
    return out


def v3c_overlap_speedup_model() -> dict:
    """V3c — the simulator predicts a real speedup from async scheduling in the host-bound regime,
    and MORE as the batch widens (device forward grows, host stays ~fixed). Reports the per-step wall
    and speedup for bs=1 and a wide batch. A sweep PRIOR, not a measurement."""
    rows = {}
    # bs=1 (host-bound): host (prep+sample+copy=16.3) > device (8) -> overlap helps a lot.
    t1 = StepTimes()
    rows["bs1"] = {
        "serial_wall_ms": t1.serial_wall(),
        "async_sched_wall_ms": t1.async_sched_wall(buffer_depth=1),
        "async_replay_wall_ms": t1.async_replay_wall(),
        "depth0_reserializes": t1.async_sched_wall(buffer_depth=0) == t1.serial_wall(),
    }
    rows["bs1"]["sched_speedup"] = rows["bs1"]["serial_wall_ms"] / rows["bs1"]["async_sched_wall_ms"]
    rows["bs1"]["replay_speedup"] = rows["bs1"]["serial_wall_ms"] / rows["bs1"]["async_replay_wall_ms"]

    # wide batch: device forward grows ~6x (more tokens), host grows weakly. The fixed host cost is
    # hidden -> the win PERSISTS and the device lane dominates (the amortization argument).
    tw = StepTimes(prep_ms=9.0, forward_ms=48.0, sample_ms=7.0, copy_ms=5.0)
    rows["wide_batch"] = {
        "serial_wall_ms": tw.serial_wall(),
        "async_sched_wall_ms": tw.async_sched_wall(buffer_depth=1),
        "async_replay_wall_ms": tw.async_replay_wall(),
    }
    rows["wide_batch"]["sched_speedup"] = rows["wide_batch"]["serial_wall_ms"] / rows["wide_batch"]["async_sched_wall_ms"]

    # GATE: async scheduling gives >1x at bs=1, depth-0 reserializes (the buffer-depth bound is real),
    # and the win persists at wide batch.
    rows["_pass"] = (rows["bs1"]["sched_speedup"] > 1.0
                     and rows["bs1"]["depth0_reserializes"]
                     and rows["wide_batch"]["sched_speedup"] > 1.0)
    return rows


def validate(verbose: bool = True) -> dict:
    results = {
        "v3a_dependency_edges_correct": v3a_dependency_edges_correct(),
        "v3b_async_spec_guard": v3b_async_spec_guard(),
        "v3c_overlap_speedup_model": v3c_overlap_speedup_model(),
    }
    all_pass = all(r.get("_pass", False) for r in results.values())
    results["_summary"] = {"verdict": "PASS" if all_pass else "FAIL"}
    if verbose:
        print("=" * 96)
        print("conc_async_overlap V3 — async scheduling overlap DEPENDENCY MODEL + SIMULATOR (CARD-FREE)")
        print("=" * 96)
        print("Overlaps: O1 prep@N+1 || forward@N ; O2 copy@N || forward@N+1. RAW: sample@N <- forward@N.")
        print("-" * 96)
        a = results["v3a_dependency_edges_correct"]
        print(f"[V3a] dep edges correct: sample RAW on forward={a['sample_raw_on_forward']}  "
              f"O1={a['O1_prep_next_overlaps_forward']} O2={a['O2_copy_overlaps_next_forward']}  "
              f"sample NOT overlappable={a['sample_not_overlappable']}  -> {'PASS' if a['_pass'] else 'FAIL'}")
        b = results["v3b_async_spec_guard"]
        print(f"[V3b] async+spec guard: async-only={b['async_only_ok']} spec-only={b['spec_only_ok']} "
              f"async+spec STOCK rejected={b['async_plus_spec_stock_REJECTED']} "
              f"async+spec asyncsnap ok={b['async_plus_spec_asyncsnap_ok']}  -> {'PASS' if b['_pass'] else 'FAIL'}")
        c = results["v3c_overlap_speedup_model"]
        print("[V3c] overlap simulator (per-step wall, ms; PRIOR for the sweep):")
        for reg in ("bs1", "wide_batch"):
            r = c[reg]
            extra = f"  replay={r.get('async_replay_wall_ms', float('nan')):.1f}" if "async_replay_wall_ms" in r else ""
            print(f"      {reg:10s} serial={r['serial_wall_ms']:5.1f}  async-sched={r['async_sched_wall_ms']:5.1f}"
                  f"{extra}  sched-speedup={r['sched_speedup']:.2f}x")
        print(f"      depth-0 re-serializes (buffer bound is real) = {c['bs1']['depth0_reserializes']}  "
              f"-> {'PASS' if c['_pass'] else 'FAIL'}")
        print("-" * 96)
        print("NOTE: --async-scheduling can DESTABILIZE at deep concurrency (qwen36_tp8_ep_s256: c100/200")
        print("-> 0 tok/s). The sweep finds the STABLE ceiling. The RAW sampler floor (forward+sample) is")
        print("only removed by folding the sampler into the captured graph (a separate host-dispatch lever).")
        print(f"VERDICT : {results['_summary']['verdict']}")
        print("=" * 96)
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Task #8 (c): async scheduling overlap — card-free dependency model")
    ap.add_argument("--validate", action="store_true", default=True)
    ap.parse_args()
    res = validate()
    raise SystemExit(0 if res["_summary"]["verdict"] == "PASS" else 1)
