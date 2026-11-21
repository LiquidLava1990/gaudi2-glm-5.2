#!/usr/bin/env python3
"""ar_overlap_budget.py — the COLLECTIVE_SEQ make-or-break GATE (off-card, no card).

Pure post-processing of a Synapse/Kineto decode trace (the `glm_decode.json` that
`mmel/trace_c64.sh` writes). It answers the ONE question collective_seq turns on
(COLLECTIVE_SEQ_PLAN.md §A): at concurrency, is the device/host idle that follows each
TP=8 all-reduce **fence-bounded** (RECLAIMABLE by an on-device gate) or a **hard data
dependency** on the all-reduced tensor (NOT reclaimable — no sequencing trick can start
the consumer before the data it reads exists)?

Only fence-bounded idle is reclaimable by collective_seq. This tool measures it and
prints a GO/NO-GO so we DO NOT spend the wire effort on a dud.

──────────────────────────────────────────────────────────────────────────────────────
WHAT THE TRACE ACTUALLY LOOKS LIKE (verified on /mnt/data1/recipe_cache/*/glm_decode.json)
──────────────────────────────────────────────────────────────────────────────────────
Timestamps/durations are MICROSECONDS. The collective is NOT a single device kernel; it
surfaces as a HOST `hpu_op` event `hcclAllReduce` on the HCCL Synapse thread, and the
bridge brackets it with the *exact* event-driven sync primitives this lever is about:

    enqueueWithExternalEvents (acceN)   <- a layer compute recipe launch (producer)
    eventRecord (accel0)                <- record an event on its external output
    streamWaitEvent (accel0)            <- a DIFFERENT stream waits on it (device-side)
    hcclAllReduce            dur~17us   <- the collective (host launch/wait window)
    eventRecord (accel0)                <- record AR completion as an event
    streamWaitEvent (accel0)            <- the CONSUMER stream waits on AR (device-side)
    enqueueWithExternalEvents (acceN)   <- the next layer's compute recipe launch (consumer)

So the bridge already does P1-shaped event→stream waits (`streamWaitEvent` ==
`synStreamWaitEvent`, `enqueueWithExternalEvents` == `synLaunchWithExternalEvents`). The
reclaimable question is therefore precise: between an AR finishing and the next consumer
recipe launching, is the gap (a) bracketed by a `synchronizeEvent (accel0)` HOST fence
(a host round-trip the on-device gate deletes -> RECLAIMABLE), or (b) just the consumer
recipe launching as soon as the AR result is available, with no host-fence bubble
(data-dep -> NOT reclaimable)?

CLASSIFIER (per AR barrier, on the host op stream):
  gap = (next enqueueWithExternalEvents start) - (hcclAllReduce end)
  - if a `synchronizeEvent (accel0)` HOST fence falls inside [AR_end, consumer_start]:
        FENCE-BOUNDED  -> the gap is a host round-trip the gate removes -> RECLAIMABLE
  - else (no host fence in the gap; the consumer enqueue is the next thing):
        DATA-DEP       -> the consumer is waiting on the AR result itself -> NOT reclaimable

  reclaimable_ms/step = Σ (fence-bounded gaps) / n_steps
  data_dep_ms/step    = Σ (data-dep gaps)      / n_steps

This is deliberately CONSERVATIVE: a gap only counts as reclaimable if an actual host
`synchronizeEvent` is observed inside it. A gap with only device-side `streamWaitEvent`
(no host fence) is scored data-dep, because the bridge is ALREADY overlapping it on
device and collective_seq would buy nothing there.

USAGE (off-card; never touches the card):
    $HOME/.venvs/m3calib/bin/python mmel/ar_overlap_budget.py <glm_decode.json> [N_steps]

Exit code: 0 if it ran and printed a verdict; 2 if no AR events were found in the trace.

GO/NO-GO (must be BOTH; §A.1/§A.3):
  GO    iff reclaimable_ms/step  >=  ~20 ms  AND  the c64 HPU_AR_COMM_MARKSTEP=0 A/B
        moves the step (run separately — this tool measures the trace half only).
  NO-GO iff reclaimable < ~5 ms OR all data-dep (the strong prior: collective = 2.6%
        of the c64 step; the pole is the all-expert int4 dequant). Ship bsgt1 +15%.
"""
from __future__ import annotations

import bisect
import collections
import json
import sys

# Decision thresholds (COLLECTIVE_SEQ_PLAN.md §A.1 / §A.3 / §C.4).
GO_MS_PER_STEP = 20.0     # >= this reclaimable fence-bounded idle/step => the trace half says GO
NOGO_MS_PER_STEP = 5.0    # <  this (or all data-dep)               => NO-GO, ship bsgt1 +15%

# Host op-names in the Synapse Kineto trace (cat == 'hpu_op'), verified on-box.
AR_NAMES = ("hcclAllReduce",)                      # the TP=8 reduce (the barrier)
CONSUMER_LAUNCH_PREFIX = "enqueueWithExternalEvents"  # the next compute recipe launch
HOST_FENCE_NAMES = ("synchronizeEvent",)           # the HOST round-trip the gate deletes
DEVICE_WAIT_PREFIX = "streamWaitEvent"             # device-side wait (already overlapped)


def _load_events(path):
    d = json.load(open(path))
    return d.get("traceEvents", d if isinstance(d, list) else [])


def _name_matches(name, needles):
    return any(name == n or name.startswith(n) for n in needles)


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    path = argv[1]
    n_steps = int(argv[2]) if len(argv) > 2 else 40
    try:
        ev = _load_events(path)
    except (OSError, ValueError) as exc:
        print(f"ERROR: cannot load trace {path!r}: {exc}")
        return 2

    # HOST-side completed slices only (ph == 'X', cat == 'hpu_op'). The AR/fence/launch
    # serialization we care about all lives on the host Synapse threads (the device-side
    # streamWaitEvent already overlaps what it can; the lever can only delete a HOST fence).
    host = [e for e in ev
            if e.get("ph") == "X" and e.get("cat") == "hpu_op" and "ts" in e]
    if not host:
        print("ERROR: no host hpu_op events in trace (wrong file? expected glm_decode.json).")
        return 2
    host.sort(key=lambda e: e["ts"])

    ar = [(i, e) for i, e in enumerate(host)
          if _name_matches(e.get("name", ""), AR_NAMES)]
    if not ar:
        print("ERROR: no hcclAllReduce events found — is this a TP>1 decode trace?")
        return 2

    # Sorted start-times of host fences and consumer launches, for fast range queries.
    fence_starts = sorted(e["ts"] for e in host
                          if _name_matches(e.get("name", ""), HOST_FENCE_NAMES))
    launch_starts = sorted(e["ts"] for e in host
                           if (e.get("name", "") or "").startswith(CONSUMER_LAUNCH_PREFIX))
    devwait_starts = sorted(e["ts"] for e in host
                            if (e.get("name", "") or "").startswith(DEVICE_WAIT_PREFIX))

    if not launch_starts:
        print("ERROR: no enqueueWithExternalEvents (consumer recipe launches) in trace.")
        return 2

    def _next_after(sorted_starts, t):
        j = bisect.bisect_right(sorted_starts, t)
        return sorted_starts[j] if j < len(sorted_starts) else None

    def _any_in(sorted_starts, lo, hi):
        j = bisect.bisect_right(sorted_starts, lo)
        return j < len(sorted_starts) and sorted_starts[j] < hi

    reclaimable_us = 0.0
    data_dep_us = 0.0
    n_fence = 0
    n_datadep = 0
    n_nolaunch = 0
    gap_samples = []  # (gap_us, kind) for the audit print

    for _, e in ar:
        ar_end = e["ts"] + (e.get("dur", 0) or 0)
        consumer_start = _next_after(launch_starts, ar_end)
        if consumer_start is None:
            n_nolaunch += 1
            continue
        gap = consumer_start - ar_end
        if gap <= 0:
            # consumer launch overlaps/precedes AR end -> already overlapped, nothing to reclaim.
            data_dep_us += 0.0
            n_datadep += 1
            gap_samples.append((max(gap, 0.0), "data-dep(overlapped)"))
            continue
        # FENCE-BOUNDED iff a HOST synchronizeEvent falls inside the gap (a host round-trip
        # the on-device gate deletes). Otherwise the consumer launched as soon as the AR
        # result existed (device-side streamWaitEvent already handled it) => data-dep.
        if _any_in(fence_starts, ar_end, consumer_start):
            reclaimable_us += gap
            n_fence += 1
            gap_samples.append((gap, "fence-bounded"))
        else:
            data_dep_us += gap
            n_datadep += 1
            kind = "data-dep(devwait)" if _any_in(devwait_starts, ar_end, consumer_start) \
                else "data-dep(immediate)"
            gap_samples.append((gap, kind))

    reclaimable_ms_step = reclaimable_us / 1000.0 / n_steps
    data_dep_ms_step = data_dep_us / 1000.0 / n_steps
    n_ar = len(ar)

    # ── report ──────────────────────────────────────────────────────────────────────
    print(f"trace: {path}")
    ar_per_step = n_ar / n_steps
    print(f"N_steps={n_steps}  hcclAllReduce barriers={n_ar} "
          f"(~{ar_per_step:.0f}/step; GLM-5.2 = 156/step at 78 layers x 2 AR)")
    # Sanity: a real c64 GLM-5.2 decode capture should show ~156 AR/step. A much lower
    # number means N_steps is wrong OR the capture didn't span full steps (a partial
    # leakmap/batchtest trace) -> the ms/step figures are scaled by a wrong divisor.
    if ar_per_step < 100:
        print(f"  !! WARNING: only ~{ar_per_step:.0f} AR/step — expected ~156 for a full")
        print(f"     GLM-5.2 c64 decode capture. Either N_steps ({n_steps}) is too large,")
        print("     or this is a PARTIAL trace (e.g. a leakmap/batchtest capture, not the")
        print("     fresh mmel/trace_c64.sh output). The ms/step numbers below are scaled")
        print("     by N_steps and will be UNDER-reported if the window is wrong. Re-run on")
        print("     /mnt/data1/recipe_cache/glm_decode_prof_c64/glm_decode.json with the")
        print("     matching N (HPU_PROFILE_N, default 40) before trusting the verdict.")
    print()
    print("=== per-AR gap classification (AR_end -> next consumer recipe launch) ===")
    print(f"  FENCE-BOUNDED (RECLAIMABLE): {n_fence:5d} barriers  "
          f"=>  {reclaimable_ms_step:7.2f} ms/step")
    print(f"  DATA-DEP    (NOT reclaim.) : {n_datadep:5d} barriers  "
          f"=>  {data_dep_ms_step:7.2f} ms/step")
    if n_nolaunch:
        print(f"  (no consumer launch after AR: {n_nolaunch} — end-of-trace tail, ignored)")
    # audit: the kind histogram + a few largest gaps so the attribution is checkable.
    kinds = collections.Counter(k for _, k in gap_samples)
    print(f"  kind histogram: {dict(kinds)}")
    biggest = sorted(gap_samples, key=lambda x: -x[0])[:5]
    print("  largest gaps (us): " + ", ".join(f"{g:.1f}[{k}]" for g, k in biggest))
    print()
    print(f">>> reclaimable_ms/step = {reclaimable_ms_step:.2f}  "
          f"(data_dep_ms/step = {data_dep_ms_step:.2f})")
    print()

    # ── verdict ─────────────────────────────────────────────────────────────────────
    print("================= GATE VERDICT (trace half) =================")
    if reclaimable_ms_step >= GO_MS_PER_STEP:
        print(f"  TRACE-GO: reclaimable {reclaimable_ms_step:.1f} ms/step >= "
              f"{GO_MS_PER_STEP:.0f} ms threshold.")
        print("  ==> The host-fence idle around the AR barriers is a meaningful slice of")
        print("      the c64 step balloon. collective_seq CAN reclaim it IFF the second")
        print("      gate also passes:")
        print("      REQUIRED 2nd gate (§A.3): the c64 HPU_AR_COMM_MARKSTEP=0 A/B must")
        print("      move the step (run mmel/trace_c64.sh A/B; this tool does not).")
        print("  ==> If BOTH pass -> wire P1 via the bridge external-event (PLAN §B.2a),")
        print("      else finish L6 and wire there (§B.2/§B.3). Default-off, byte-exact.")
    elif reclaimable_ms_step < NOGO_MS_PER_STEP or n_fence == 0:
        print(f"  TRACE-NO-GO: reclaimable {reclaimable_ms_step:.1f} ms/step < "
              f"{NOGO_MS_PER_STEP:.0f} ms (or every AR is data-dep).")
        print("  ==> The AR fence is NOT on the c64 critical path; the consumer is gated")
        print("      by the all-reduced DATA, not a host round-trip. On-device sequencing")
        print("      buys ~nothing. This matches the strong prior (collective = 2.6% of")
        print("      the c64 step; the pole is the all-expert int4 dequant).")
        print("  ==> DO NOT WIRE collective_seq. Ship the deployed +15% glm52-conc-bsgt1")
        print("      ceiling; put effort into the owned forward / head (PLAN §C.4).")
    else:
        print(f"  TRACE-MARGINAL: reclaimable {reclaimable_ms_step:.1f} ms/step is in the")
        print(f"      grey band [{NOGO_MS_PER_STEP:.0f}, {GO_MS_PER_STEP:.0f}). Treat as")
        print("      NO-GO unless the c64 HPU_AR_COMM_MARKSTEP=0 A/B shows a clear step")
        print("      drop AND a re-trace reproduces the reclaimable figure. The prior")
        print("      says this is most likely a dud — demand the A/B before any wire.")
    print("=============================================================")
    print()
    print("HONEST CAVEAT: this is the TRACE half of a TWO-part gate. A high reclaimable")
    print("number here is necessary but NOT sufficient — the AR is a TP=8 DATA dependency")
    print("and prior comm-overlap attempts were duds. The c64 HPU_AR_COMM_MARKSTEP=0 A/B")
    print("(§A.3) is the second, decisive gate. Wire NOTHING until BOTH pass.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
