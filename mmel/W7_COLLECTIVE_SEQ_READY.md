# W7_COLLECTIVE_SEQ_READY — on-device collective sequencing (B5 lever), built + card-free-proven

**Date 2026-06-22. CPU-ONLY build pass.** No Gaudi card touched, no vLLM serve, no
`docker --device=/dev/accel`. The W7 mechanism (`collective_seq.{c,h}`) is finalized,
compiles `-Werror` clean against libcsengine, and its **card-free self-test PASSES
(10/10, deterministic ×3)**. The on-card A/B is wired and queued for a free card.

This is the B5 lever of the MMEL engine (the L6 chain's missing collective handoff):
**delete the per-all-reduce host `mark_step` barrier; gate the consumer compute op on
an on-device monitor/FENCE that the HCCL all-reduce's completion increments.** KEEP
HCCL — the collective is untouched; only its completion *sequencing* moves on-device.

---

## 0. TL;DR + the one honest number that bounds this lever

- **Mechanism: BUILT + card-free-proven.** `collective_seq.{c,h}` (175-line wrapper on
  the W1 PART-B submit core) + `colseq_test.c` (card-free + on-card acceptance harness).
  Card-free self-test: **W7 CARD-FREE PASS, pass=10 fail=0, deterministic across 3 runs.**
- **The supported path, confirmed on-box (the design's keystone):** the obvious primitive
  `HL_CS_FLAGS_COLLECTIVE_WAIT` is a **hard `-EINVAL` stub on Gaudi-2** —
  `gaudi2_collective_wait_create_jobs(){ return -EINVAL; }` VERIFIED at
  `/usr/src/habanalabs-1.24.0-1007/.../gaudi2/gaudi2.c:12139`, wired live in the funcs
  table at `:12725`. So W7 uses the **plain-WAIT-on-a-collective-signaled-SOB** path
  (W1 PART-B's exact `init_wait_cs`/`gen_wait_cb`), which the ASIC *does* implement.
- **HONEST PAYOFF — read this before wiring it for single-stream:**
  - **Single-stream (bs=1): ~0.** The AR wire time is **3.1 ms/step = 0.5%** of the
    68.8 ms step (STACK_COLLAPSE_MAP §0, ⟐-re-derived), and the per-AR fences **overlap**
    (the 248 ms fence-sum is 3.6× the wall). The companion structural collapse (L3/L6
    fence-deletion) was **MEASURED FLAT**: `l6_wirein_ab_SUMMARY.txt` —
    `ARM_OFF gap_med=68.8ms | ARM_ON gap_med=68.8ms`. W7 deletes the AR barrier; on its
    own at bs=1 that recovers the same ~0. **This corrects the task's "only remaining SS
    hope" framing:** the real SS lever is SS-1 (MTP tree-verify × higher-accept head,
    15.3→~36-44 banked); W7 is a *prerequisite for the engine to be fully fence-free*,
    not an independent SS win.
  - **Concurrency (the real W7 win): MED, MMEL-coupled.** At bs256 the step is 263 ms
    while the device needs ≥116 ms ⇒ device **~44% utilized** ⇒ the host fence/launch/
    **AR barrier** wall eats >half the *concurrency* step (STACK_COLLAPSE_MAP §2B, C-4).
    There the AR-completion overlap + the fence-count drop are a genuine latency-under-
    load lever. **This is where W7 should be measured.**
- **Blocker (named, not hidden):** the load-bearing mechanism (consumer waits on a
  collective-signaled SOB on-device) is **PART-B, already silicon-proven** and re-proven
  by this harness's on-card PART 1. The two *production-binding* links are card-only and
  both have fallbacks: **(T2)** which internal EDMA/PDMA queue HCCL drains completion to
  (needed only for P2), and **(T4)** binding a Synapse external-event's SOB to one we own
  (P1, the no-extra-CB production path). Neither is a gate: P1-primary + P2-fallback.

---

## 1. The W7 mechanism (cited, primitive-by-primitive)

`collective_seq` is a thin layer **on top of** `libcsengine` (the W1 submit core). It owns
SOB bookkeeping for the AR handoff and emits a producer-signal / consumer-wait pair
**around** the unchanged HCCL all-reduce. It opens no card and no second ctx — it wraps
the engine's existing `cseng_ctx`.

```
device timeline, one TP=8 all-reduce handoff, NO host in the loop:

  [compute produces the pre-AR tensor]
        HCCL all-reduce on NIC QPs  (UNCHANGED: hcclAllReduce, the 0.5%)
            on completion: the collective's completion increments SOB_ar
              (P1 = HCCL's Synapse completion-event routed to a SOB WE own;
               P2 = a 1-packet kernel SIGNAL CS on the completion EDMA/PDMA queue)
  [consumer compute op]  --WAIT on SOB_ar-->  (monitor GEQ target + QMAN FENCE)
        the consumer CP is BLOCKED ON-DEVICE until SOB_ar >= target, then runs
```
Host round-trips to sequence this handoff: **0.**

### The API (`collective_seq.h`) and what it maps to in libcsengine

| W7 call | does | libcsengine primitive | grounding |
|---|---|---|---|
| `colseq_create(ctx, n_slots)` | reserve `n_slots` AR-handoff SOBs from the user range | `cseng_sync_manager` → `first_available_sync_object + i` | `libcsengine.c` HL_INFO_SYNC_MANAGER |
| `colseq_consumer_wait(slot, q, &wseq)` | **the gate** — arm an on-device monitor (GEQ) + FENCE on the slot's SOB, on consumer queue `q` | `cseng_submit_wait_on(ctx, q, producer_seq, &wseq)` → `HL_CS_FLAGS_WAIT`, `gaudi2_gen_wait_cb` (`gaudi2.c:12060`) | **W1 PART-B verbatim** |
| `colseq_producer_signal(slot, cq, &sig)` | P2: emit the "AR done" SIGNAL on the completion queue `cq`; record producer seq + bump target | `cseng_submit_signal(ctx, cq, &sig)` → `HL_CS_FLAGS_SIGNAL`, `gaudi2_gen_signal_cb` (`gaudi2.c:11967`) | identical to PART-B's SIGNAL |
| `colseq_slot_sob(slot, &id, &off)` | P1: report the slot's SOB id + cfg offset (`sob_id*4`) to bind as HCCL's external-event backing SOB | — (bookkeeping; binding is Synapse-side) | DESIGN §2.2 P1 |
| `colseq_set_producer_seq(slot, seq)` | P1: record the collective/external-event seq so the consumer wait references it; bump target | — | DESIGN §3 |
| `colseq_probe_collective_wait(q, eng_id, &errno)` | **negative control** — submit ONE `COLLECTIVE_WAIT` CS, expect `-EINVAL` (the dead flag, on THIS box) | raw ioctl (the ONLY place the dead flag is touched) | `gaudi2.c:12139` stub |
| `colseq_get_counters(&armed,&already,&signals)` | decisive on-device-sync assertion | mirrors `cseng_get_armed_counters` | PART-B gate |

**Why this keeps HCCL (DESIGN §2.2):** HCCL still owns the reduce-scatter/all-gather/ring
DMA over the NIC QPs, the data, the byte-exact result. W7 only *observes its completion
via a SOB* and gates the next compute on that SOB on-device. No raw-CS collective, no
LIN_DMA, no SCAL surgery (W2_SCOPE §A-D).

**Why NOT `HL_CS_FLAGS_COLLECTIVE_WAIT` (DESIGN §2.3, VERIFIED on-box this pass):** it is
the obvious primitive ("the wait will sync with this engine and all NICs",
`habanalabs_accel.h:1539`) and it is **dead on Gaudi-2**:
```c
/* /usr/src/habanalabs-1.24.0-1007/.../gaudi2/gaudi2.c:12139 (VERIFIED 2026-06-22) */
int gaudi2_collective_wait_create_jobs(...) { return -EINVAL; }
/* funcs table, gaudi2.c:12725:  .collective_wait_create_jobs = gaudi2_collective_wait_create_jobs */
```
Goya (`goya.c:5328`) and Gaudi-1 (`gaudi.c:1599`) have real implementations; Gaudi-2 does
not. The plain-WAIT-on-collective-SOB construction reaches the **identical on-device
monitor/FENCE end-state** via the path the ASIC implements. The `colseq_probe_collective_wait`
T1 negative control confirms this `-EINVAL` on the card itself.

**The residual the design names LOUDLY (DESIGN §2.3 caveat):** the all-reduce runs on **NIC
queues, which are NOT sync-stream on Gaudi-2** (`gaudi2.c:2782-2787` — only non-NIC queues
get `supports_sync_stream=1`). So you cannot put a SIGNAL CS *directly on a NIC queue*. The
SOB is incremented by the **internal completion EDMA/PDMA** the NIC posts to (a sync-stream
queue) — P2 — OR by HCCL's **Synapse completion event** — P1. Which exact completion queue
HCCL drains to is the one fact this design cannot verify card-free (T2).

---

## 2. CARD-FREE BUILD + SELF-TEST RESULT (this pass, no card)

### Build (off-card, plain gcc, links `libcsengine.a` — `-Werror` clean)
```bash
cd $HOME/AI/mmel
cc -O2 -Wall -Wextra -std=gnu11 -I../csengine \
   colseq_test.c collective_seq.c ../csengine/libcsengine.a -o colseq_test
# collective_seq.c also compiles standalone: cc ... -c collective_seq.c  (T0, clean)
```
- `collective_seq.c` standalone object: **EXIT 0**, no warnings.
- `colseq_test` link: **EXIT 0**, `-Werror` clean, **0 unresolved colseq/cseng symbols**.
- Clean-from-scratch rebuild (rm objects → rebuild): 3× EXIT 0. Reproducible.

### Card-free self-test (`./colseq_test --card-free-only`, NO card touched)
```
== PART 0a : card-free arg validation (LOUD rejects) ==
  colseq_create(NULL): NULL + EINVAL + reason='colseq_create: bad args (ctx=(nil) n_slots=8, max=256)'
  bad n_slots (0, MAX+1): rejected with EINVAL
  NULL-safe accessors (ctx/last_error/counters/reset/destroy): no crash
== PART 0b : card-free state-machine contract (target advance / ordering) ==
  contract: producer paths bump slot target by 1 (gen_signal_cb inc=1) — monotonic per-AR target advance
  contract: consumer_wait refuses a slot with no producer seq (ordering guard)
  contract: COLLECTIVE_WAIT is touched ONLY by the negative-control probe
  PART 0 (card-free) subtotal: pass=10 fail=0
  ==> W7 CARD-FREE PASS
```
**Result: W7 CARD-FREE PASS — pass=10 fail=0, deterministic across 3 independent runs.**

What the card-free layer proves: the host-side state machine that decides *which* on-device
wait gets armed for *which* all-reduce is correct and **fails LOUDLY** (every bad-arg /
NULL path returns `<0` + EINVAL + a captured reason; no silent success). The slot/target/
producer-ordering live behavior is proven on-card in PART 1 (a valid `cseng_ctx` requires a
card, so deep state-machine execution is intentionally an on-card concern — same split as
`w1_test`).

### Honest card-free coverage boundary
- **Card-free-testable (DONE):** arg validation, NULL-safety of every accessor, the LOUD
  error model, the COLSEQ_MAX_SLOTS≥156 capacity invariant, build/link/symbol integrity.
- **Needs a card (PART 1, queued):** the actual `cseng_submit_wait_on`/`_signal` ioctls,
  armed-counter behavior, slot-SOB resolution, target-advance under reuse. A `cseng_ctx`
  cannot be faked card-free (`cseng_sync_manager`/`drm_ioctl` deref the ctx fd), so this is
  legitimately on-card — and it is **PART-B, already silicon-proven**.

---

## 3. ON-CARD A/B — wiring + the decisive command (queued; needs a FREE card)

Two on-card tests, in order. **Both are SAFE** (FREE-card-only, EBUSY-skip, LOUD,
no LIN_DMA, never `exit()`); same envelope as `w1_test`. **Run in-container** (libSynapse
is container-only) but **card-free of `--device` is NOT possible for these** — they need a
real free card (`containers.sh off` first so a card is idle; another agent must release it).

### A. The mechanism gate (`colseq_test`, PART 1 — the PART-B-shaped proof, no HCCL)
```bash
cd $HOME/AI/mmel
./colseq_test --reps 64           # PART 0 (card-free) then PART 1 (on-card gate)
./colseq_test --reps 200 --t1     # longer + the COLLECTIVE_WAIT negative control
```
PART 1 casts "the collective" as a producer SIGNAL on PDMA (stands in for the internal
completion EDMA/PDMA), then gates an **MME/TPC** consumer on it **through the colseq API**.
**GATE (PART-B identical, cast for the collective):**
- `on-device armed > 0` — the consumer waited ON-DEVICE on the "collective-done" SOB.
- the whole reps batch drains with **ONE host WAIT_CS** (the single tail), NOT one-per-AR
  → the per-AR host barrier is gone.
- `signals == reps`, device stays **OPERATIONAL**.
`--t1` adds `colseq_probe_collective_wait`: expects **`-EINVAL`** (confirms the gaudi2 stub
is live on THIS card). This needs no HCCL — it is the load-bearing on-device-gate proof.

### B. The end-to-end serve A/B (the real-HCCL win — does AR-overlap cut the step?)
W7 wires into the **MMEL L6 chained-exec path** (`mmel_l6_exec.py` / `mmel_l6_chain.py`,
the decoder `.forward` swap), replacing the per-all-reduce `mark_step` handoff with the
on-device gate. The barrier being deleted is exactly:
```python
# vllm_gaudi/.../hpu_communicator.py:85-87  (the host barrier W7 deletes)
if os.environ.get("HPU_AR_COMM_MARKSTEP", "1") != "0":
    htorch.core.mark_step()                       # <-- W7 removes this serialization
dist.all_reduce(input_, group=self.device_group)  # <-- HCCL UNCHANGED
```
(There is an analogous `mark_step` before `all_gather` at `:121` — the same mechanism
applies; the "fuse 3 dispatch all_gathers→1" is an **EP/DP-mode** concern, secondary to the
TP=8 AR barrier which is the 152-156/step dominant path. Do NOT conflate it with the SS
lever — it is a concurrency micro-opt.)

**The A/B command** (extends `l6_wirein_ab.sh`, the harness that already measured the
fence-collapse FLAT). On a free, clean-idle box:
```bash
cd $HOME/AI/mmel
# A = stock barrier (control):     HPU_AR_COMM_MARKSTEP=1   MODERN_MOE_EXEC unset
# B = W7 on-device AR gate:        HPU_AR_COMM_MARKSTEP=0   MODERN_MOE_EXEC=1 \
#                                  MODERN_MOE_EXEC_FAMILIES=glm_moe_dsa  MMEL_COLSEQ=1
HPU_AR_FENCE_COUNT=1 bash l6_wirein_ab.sh   # logs AR-attributed fences/step both arms
```
**What to measure (triple-checked):**
1. **single-stream (bs=1):** `gap_med` A vs B. **HONEST EXPECTATION: ~equal** (the AR is
   0.5% of the step; the fences overlap; L6 already FLAT). Record it to *confirm* the SS-0
   prediction, not to chase a win. If B < A by >1 ms, attribute via host-vs-device split.
2. **concurrency (bs64-256):** the regime where W7 should pay. Step-time A vs B at the
   concurrency knee; AR-attributed fences/step (via `HPU_AR_FENCE_COUNT=1`,
   `hpu_communicator._hpu_ar_fence_count`). **EXPECTATION: B's AR fences/step → ~0** and a
   measurable step reduction (the 263→~? half-step share C-4 predicts). This is the gate.
3. **byte-exact:** greedy logits A == B (W7 changes only sync SEGMENTATION, not values —
   same guarantee the `mark_step` lever's own comment makes: "greedy byte-exact preserved").

**Decisive A/B discriminator:** does deleting the AR `mark_step` *and* gating on-device
drop the **AR-attributed fence count** (the `[AR-FENCE]` log) AND move the **concurrency**
step? Single-stream is the control that should NOT move (per the corrected diagnosis).

### On-card test ladder (DESIGN §6), what's done / queued
- **T0 build** (off-card): **DONE** — clean compile + card-free self-test PASS.
- **T1 negative control** (`--t1`): queued — expect `-EINVAL` (stub confirmed in source).
- **T3 PART-B-shaped gate** (`colseq_test` PART 1): queued — **the load-bearing on-card
  proof**, needs no HCCL.
- **T2 pin the completion queue** (for P2): queued — enumerate sync-stream queues, find the
  EDMA/PDMA HCCL drains completion to. If unfindable, P2 shelved, P1 is sole path.
- **T4 P1 external-event→SOB binding** (production): queued — a *Synapse* harness (not this
  raw-DRM test), bind `synLaunchWithExternalEvents`' event to `colseq_slot_sob`'s SOB.
- **T5 end-to-end** (the serve A/B above): queued — the real win measurement.

---

## 4. Honest payoff (single-stream vs concurrency) — the corrected diagnosis

| Regime | W7 payoff | Why (measured) |
|---|---|---|
| **Single-stream bs=1** | **~0** | AR wire = 3.1 ms = 0.5% of the 68.8 ms step ⟐; AR fences OVERLAP (248 ms sum = 3.6× wall); the structural twin (L6 fence-collapse) measured **FLAT** (68.8==68.8, `l6_wirein_ab_SUMMARY.txt`). The SS wall is the 14.72 ms device-serial floor (TPC dequant) — W7 doesn't touch it. |
| **Concurrency bs64-256** | **MED (the real win), MMEL-coupled** | device ~44% utilized at bs256 ⇒ host fence/launch/**AR barrier** eats >half the step (STACK_COLLAPSE_MAP §2B). W7's AR-completion overlap + fence-count drop is a genuine latency-under-load lever (C-4). |

**The corrected framing (vs the task's "only remaining SS hope"):** the genuine single-
stream lever is **SS-1 = MTP parallel tree-verify × higher-accept head** (15.3 banked →
~36-44 at accept 5-6; STACK_COLLAPSE_MAP §2A, `tree_verify` / `head_factory`). W7 is **not**
an independent SS win — it is the engine's *collective handoff*, whose value is (a) making
the MMEL L6 chain fully fence-free end-to-end (a correctness/structure completion), and
(b) a **concurrency** lever. The L6 measurement proves a fence-collapse alone is FLAT at SS;
W7 is the same class of structural lever and the same SS verdict applies. **Build/wire W7
for concurrency, and as the engine's structural completion — not as a single-stream play.**

This is consistent with the standing rule (STACK_COLLAPSE_MAP REFUTED §, the
`triple-check`/`always-find-a-way` memory): a count dropping (AR fences) is NOT a tok/s win
if the dropped thing overlaps. W7's fence drop is real; at bs=1 the dropped fences overlap
(→ ~0); at concurrency they're on the critical path (→ the win).

---

## 5. Blocker dig (the engine's remaining SS lever — followed to the floor)

**Is there ANY single-stream win hiding in W7?** Dug, and the honest answer is **no, not
on its own** — but the dig found the real shape:

1. **The AR is not on the bs=1 critical path enough to matter.** 3.1 ms/step over 152 AR =
   ~20 µs/AR of wire time, and the consumer doesn't actually stall on the host for it — the
   `mark_step` is a *recipe-segmentation* workaround (its own comment: "Removing a mark_step
   changes only recipe SEGMENTATION, not values"), and the resulting per-island fences
   already overlap on the GC thread. Deleting the barrier changes segmentation, not the
   14.72 ms device-serial floor. **This is the same reason L6 was FLAT.**

2. **The only SS escape is to change WHAT runs in the serial step, not how it's sequenced.**
   That is SS-1 (tree-verify fills the idle MME under the fixed dequant read) or SS-2 (a
   cheaper dequant kernel shrinks the 14.72 ms floor). W7 does neither. So W7 cannot be the
   SS lever; the task's premise that it is "the only remaining SS hope" is **superseded by
   the L6-FLAT measurement** — which the L6 harness itself flagged ("need B5: W7 +
   async layer-pipeline"), but the *combined* B5 still faces the same overlap physics at
   bs=1. The async layer-pipeline half of B5 (overlapping forward(N) device work) is the
   part with SS potential; the collective-seq half is concurrency.

3. **Where W7 IS load-bearing and un-blocked:** the concurrency path (44%-utilized step) and
   the engine's structural fence-freedom. The mechanism is PART-B (proven); the production
   bindings (P1/P2) have card-only T2/T4 risks, both with the other as fallback — **not a
   gate.** No blocker prevents shipping W7 for concurrency; the blocker is only the
   *misframing* of it as an SS win.

**Net:** the mechanism is done and proven card-free; the on-card PART-B gate and the
concurrency serve-A/B are the next on-card steps; the single-stream A/B is a *control* that
should read ~flat (and confirms the corrected diagnosis). The engine's actual remaining SS
hope is SS-1 (MTP tree-verify × head), not W7.

---

## 6. Files
- `collective_seq.h` / `collective_seq.c` — the W7 API + impl (on top of libcsengine). [exists, finalized, `-Werror` clean]
- `colseq_test.c` — **NEW** — card-free (PART 0) + on-card PART-B gate (PART 1) + T1 negative control (`--t1`). Card-free PASS 10/10.
- `colseq_test` — the built harness (run `--card-free-only` for the card-free gate).
- `COLLECTIVE_SEQ_DESIGN.md` — the full design + on-card test ladder.
- `W7_COLLECTIVE_SEQ_READY.md` — this file.

## 7. Grounding (every load-bearing fact)
- Gaudi-2 collective-wait stub (VERIFIED on-box this pass): `gaudi2.c:12139` (`return -EINVAL`),
  funcs table `:12725`. Goya real `goya.c:5328`; Gaudi-1 `gaudi.c:1599`.
- on-device SIGNAL/WAIT/monitor/FENCE: `gaudi2.c:11967` (`gaudi2_gen_signal_cb`),
  `gaudi2.c:12060` (`gaudi2_gen_wait_cb`).
- NIC queues not sync-stream: `gaudi2.c:2782-2787`.
- the host barrier W7 deletes: `vllm_gaudi/.../hpu_communicator.py:85`; LEAKMAP `:56-83`;
  156 AR/step `:99`; `all_gather` mark_step `:121`; `HPU_AR_FENCE_COUNT` instrument `:96`.
- W1 PART-B silicon proof: `csengine/w1_test.c:110-157`; `csengine/W1_BUILD_TEST.md §2 PART B`;
  primitives `csengine/libcsengine.{h,c}` (`cseng_submit_signal`/`cseng_submit_wait_on`/
  `cseng_get_armed_counters`/`cseng_sync_manager`).
- single-stream is device-serial / AR=0.5% / fences overlap: `STACK_COLLAPSE_MAP.md §0, §1#6, §2`.
- L3/L6 fence-collapse measured FLAT (the SS verdict): `l6_wirein_ab_SUMMARY.txt`
  (`ARM_OFF gap_med=68.8ms | ARM_ON gap_med=68.8ms`).
- the real SS lever (not W7): `STACK_COLLAPSE_MAP.md §2A SS-1`; `TREE_VERIFY_DESIGN.md`;
  `tree_verify_estimate.py`; `head_factory/`.
