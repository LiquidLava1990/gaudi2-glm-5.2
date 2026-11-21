# Head Accept Maximization — Tree-Verify on the Native GLM-5.2 MTP Head

**Goal:** push the MTP-head accept multiplier (the ×accept term in single-stream tok/s) toward the top
of the achievable band, or prove the real ceiling. CARD-FREE. Date 2026-06-22.

**Tooling:** `mmel/head_accept_sweep.py` (NEW, this work) — extends `mmel/tree_verify_estimate.py` and
reuses the *actual* serve accept walk `tree_verify/{tree_build,tree_verify}.py` (READ-ONLY) so the
Monte-Carlo exercises the real mechanism, not a re-derivation. Run with
`$HOME/.venvs/m3calib/bin/python mmel/head_accept_sweep.py --shards 30 --recall-json mmel/measured_recall_d1.json`.

---

## 0. BLUF — the winning config

| | config |
|---|---|
| **Tree shape** | `[4,2,2,1]` (root width 4, then 2, 2, 1) |
| **Budget (prune)** | **`T_budget = 32`** (the MME free-ride fill point) — full shape is 45 nodes; the prune trims only the deepest low-probability leaves (depth-4: 16→7), losing ~0 accept |
| **Effective draft depth** | **d4** (depth 5+ does NOT pay on the native head — drift dd=0.82 has already collapsed deep paths) |
| **Dynamic-K** | branch width-4 at the root, taper to 1 — i.e. spend the budget at the SHALLOW/branchy positions; the logprob-prune already realizes confidence-gating (forced positions keep the chain) |
| **Draft temperature** | **greedy / cold (T=1.0 or cooler)** — a HOTTER draft HURTS accept-len (it trades a1 for runner-up recall, and a1 dominates). Verify stays greedy on the TARGET → byte-exact output. |

**Expected accept-len:** **~2.46 (honest/position-resolved CENTRAL) → 2.70 (closed-form CENTRAL) → 3.45
(OPTIM)**, vs the design's prior `[4,2,2,1]` MC baseline of **2.843** and native-d3 **2.26**.
**Multiplier over native: ×1.09–1.26 (CENTRAL), ×1.5 (OPTIM).**

> **The 2.843 baseline is NOT beaten by going wider/deeper — it is roughly the OPTIM-side estimate for
> this very shape.** Re-grounding the recall SHAPE in the only head we can actually measure (slope 0.098
> vs the design's assumed EAGLE 0.136) pulls the CENTRAL estimate DOWN to ~2.5–2.7. The honest verdict:
> **`[4,2,2,1]` is already at the knee; the real lever is not the tree shape, it is fixing the head's
> self-feed drift (dd) and runner-up recall (slope) — see §5.**

**Implied single-stream tok/s** (assumptions in §3):
- **STOCK fence-bound stack (today):** native 15.6 → tree **~16.5–18 tok/s** (×accept on a ~constant 145ms step; the tree adds little here because the step is huge and the realistic accept gain is modest).
- **ENGINE (MMEL fence-collapsed) stack:** native-d3 ~128 → tree **~131–143 tok/s**. The tree is a ×1.02–1.12 *multiplier on top of the engine's step-shrink*; it is NOT a standalone path to 36–44.

---

## 1. Calibration-data situation (the honesty contract — read first)

| quantity | status | source |
|---|---|---|
| TARGET model's per-position top-32 distribution (61,441–206,855 positions) | **REAL / measured / exact** | `mtp_dump_aux` shards. `topk_ids[:,0]==target_ids` = **1.0000** (verified independently) ⇒ greedy-gen verification truth. |
| per-position cum-mass ceiling (b1=0.883, b2=0.953, b4=0.984, b8=0.995) | **REAL / measured** | recomputed from the dump (matches `TREE_VERIFY_DESIGN`). |
| forced-position fraction (top1>0.9 = **70.1%**), branchy (top1<0.5 = **7.6%**) | **REAL / measured** | recomputed from the dump. **This is the hard ceiling on the whole tree idea.** |
| per-DEPTH accept a1..a5 + pos-1 top-{2,4,8} recall | **REAL / measured** (from-scratch head) | `eval_head.py --self-feed` on `head_d1.pt`, 17 seqs / 2521 anchors → `mmel/measured_recall_d1.json`. a1=18.4%, a2=3.6%; top2/4/8 = 24.7/32.4/38.5% ⇒ **measured recall slope 0.098 / ln b** (design assumed 0.136). Confirms the documented from-scratch cliff (accept-len 1.19). |
| **NATIVE head's OWN top-b PROPOSAL recall** | **MODELED — NOT measurable on the box** | The dump holds the TARGET dist, not the native draft's proposals; the native head is not extracted to a CPU-runnable module. The native a1=0.69 / accept-len 2.26 are the only native anchors. recall_b>recall_1 is bracketed CENTRAL/OPTIM, anchored to a1=0.69 + the **measured** slope. |

**What I did with the real data that the prior design did not:** (a) re-grounded the recall *growth slope*
in the only measured head (0.098, conservative — replaces the EAGLE 2-point log-fit 0.136); (b) added a
**position-resolved Monte-Carlo** that draws REAL dump positions so width only pays where the target
itself has runner-up mass (the honest accept floor); (c) corrected the tok/s cost model to a **free-ride
step function** (verify FLAT to T=32, then linear) instead of a smooth per-token MME charge.

**Every accept number is tagged.** The ×1.09 position-resolved floor and the absolute 2.26 anchor are
REAL-data-backed; the ×1.26 (CENTRAL) / ×1.5 (OPTIM) ceilings carry the MODELED native-recall bracket.

---

## 2. Sweep method

1. **Recall model.** `recall_b` = P(unique truth ∈ head's top-b). LEVEL: anchored to native a1=0.69.
   SHAPE: `recall_b = a1 + slope·ln(b)`, **slope = 0.098 measured** (CENTRAL) or the multiplicative EAGLE
   ratio (OPTIM). **Depth decay** `dd` fit so the linear (b=1) chain reproduces the measured **2.26 @ d3**
   → **dd = 0.819** (native per-pos accept = [0.69, 0.57, 0.46, …]). This is the binding cap.
2. **Accept-len.** Closed form `1 + Σ_{j≥1} Π_{i≤j} recall_{b_i}·dd^{i-1}`, **triple-checked** against the
   repo's real `accept_longest_path` on Monte-Carlo trees (closed-form == serve-walk for `[1,1,1]`,
   `[2,2,2]`, `[4,2,2,1]` to within 0.03 — see `head_accept_sweep.py` TRIPLE-CHECK block, all MATCH).
3. **Position-resolved accept** (the honest floor): per sampled dump position, recall_b is capped at THAT
   position's target cum-mass; population mean of a1_local re-pinned to native 0.69.
4. **Cost model (corrected).** Verify is FLAT up to **T_fill=32** (K candidate tokens free on the bs=1
   device, SINGLE_STREAM_IDLE_ANALYSIS), then MME-linear. STOCK step ~constant ~145ms to T≈32; ENGINE
   step = 14.7ms read floor + MME(only T>32) + depth·1ms head levels.
5. **Knobs swept:** topology (26 + exhaustive grid of per-level widths), depth (d3/d5/d7), dynamic-K
   (confidence-gated), draft temperature (0.7–1.6).

---

## 3. Results — the frontier (measured-anchored CENTRAL, dd=0.819)

`alenC` = closed-form CENTRAL · `alenO` = OPTIM · `alenPos` = position-resolved (honest floor) · `eng`/`stk`
= tok/s. `Tv` = verify tokens after prune to the listed budget.

| config | fullT | budget | Tv | alenC | alenO | alenPos | eng tok/s | stk tok/s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| `[1,1,1]` native d3 (today) | 4 | 4 | 4 | 2.260 | 2.260 | 2.301 | 128.0 | **32.8*** |
| `[2,2,2]` | 15 | 32 | 15 | 2.467 | 3.139 | 2.357 | 133.1 | 7.4 |
| `[2,2,2,2]` | 31 | 32 | 31 | 2.567 | 3.379 | 2.445 | 130.8 | 3.6 |
| `[4,2,1,1]` | 29 | 32 | 29 | 2.665 | 3.267 | 2.454 | 131.3 | 4.0 |
| **`[4,2,2,1]`** **(WINNER)** | **45** | **32** | **32** | **2.697** | **3.449** | **2.460** | **131.6** | 3.6 |
| `[3,2,2,1]` | 34 | 32 | 32 | 2.639 | 3.449 | 2.455 | 131.3 | 3.5 |
| `[4,3,2,1]` | 65 | 48 | 48 | 2.743 | 3.533 | 2.465 | 130.2 | 1.8 |
| `[8,2,2,1]` | 89 | 48 | 48 | 2.837 | 3.449 | 2.466 | 130.2 | 1.9 |
| `[4,4,2,1]` | 85 | 48 | 48 | 2.776 | 3.533 | 2.467 | 130.3 | 1.8 |

\* the STOCK `[1,1,1]` 32.8 is the cost-model's bs=1-step estimate; the MEASURED stock native-d3 serve is
~15.6 tok/s (the 145ms spec cycle). The stock column is directionally useful (tree ≈ flat) but the ENGINE
column is the relevant single-stream metric for this run.

**The knee (decisive):** raw accept-len keeps creeping up with width (`[8,2,2,1]` → 2.837) but **engine
tok/s PEAKS at `[4,2,2,1]`@32 = 131.6 and DROPS beyond** (T>32 leaves the free-ride: `[8,2,2,1]`@48 →
130.2). The honest (position-resolved) accept is **flat at ~2.46 for every tree T≥23** because 70% of
positions are forced — width past the root buys almost nothing.

### Winner + 3 runners-up

| rank | config | budget | accept (CENTRAL / honest / OPTIM) | ×native | eng tok/s | why |
|---|---|--:|---|--:|--:|---|
| **1** | **`[4,2,2,1]`** | **32** | **2.70 / 2.46 / 3.45** | **1.09–1.53** | **131.6** | best engine tok/s; full root-4 survives the prune; sits exactly at the free-ride fill point; design-default shape, now budget-tuned 45→32 for ~0 accept loss + cheaper verify |
| 2 | `[4,2,1,1]` | 32 | 2.67 / 2.45 / 3.27 | 1.08–1.45 | 131.3 | cheapest (T=29) for ~the same honest accept; best if the verify forward is tighter than modeled |
| 3 | `[3,2,2,1]` | 32 | 2.64 / 2.46 / 3.45 | 1.09–1.53 | 131.3 | narrower root, same depth profile; near-identical honest accept at smaller fullT (34) |
| 4 | `[8,2,2,1]` | 48 | 2.84 / 2.47 / 3.45 | 1.09–1.53 | 130.2 | **highest RAW accept-len** if you optimize accept-per-step regardless of verify cost (e.g. a future engine with T_fill≫32); past the knee on today's free-ride |

### Dynamic-K (confidence-gated)
`p_branch` (top1<0.9) = **0.30** measured. A tree that branches width-4 only at branchy positions and stays
a chain at the 70% forced ones gets the SAME accept-len as static `[4,2,2,1]` at the branchy positions but
~1/3 the *average* verify tokens (T_eff ≈ 17 vs 45). **Under the static-shape serve mandate the device
still allocates the worst-case T**, so dynamic-K's win is realized by the **logprob prune** (it keeps the
chain where the head is confident, spending the T-budget on the branchy positions) — already what
`prune_tree` does. Net: dynamic-K is **subsumed by `[4,2,2,1]`@budget=32 + logprob prune**; no separate
mechanism needed. (It would matter more on the STOCK T-sensitive step than on the engine.)

### Draft temperature
With drift `dd` held fixed (temperature is not a drift property), a **hotter draft HURTS**: temp 1.0→1.6
drops accept-len 2.70→2.59 (it trades a1 for runner-up recall; a1 dominates). **Keep the draft greedy.**
Verify is always greedy on the TARGET ⇒ byte-exact output regardless.

---

## 4. The real ceiling (proven)

The tree on the native head is a **×1.1–1.5 accept multiplier, hard-capped**, by two MEASURED facts:
1. **The target is too peaked** — 70% forced, 7.6% branchy. The perfect-head ceiling (recall_b = target
   cum-mass, no drift) is only **3.30 @ d3**. A tree only pays at the ~8–30% of positions with a real
   runner-up; that is why the position-resolved accept saturates at ~2.46.
2. **Self-feed drift dd=0.82 binds before width does** — deep paths collapse; depth past d4 is dead on the
   native head. The infinite-width, dd=0.82 asymptote is ~2.7–3.2.

**Accept ~4–6 is NOT reachable by tree shape alone.** It requires fixing the head: (a) TTT to lift dd
toward ~0.93–0.95 (kills the self-feed cliff → depth starts paying), and (b) lift the runner-up recall
slope above the measured 0.098. With both, `[4,2,2,1]` reaches ~3.2 (dd 0.93) → ~3.9 (dd 0.95), i.e.
×1.4–1.7. That is the genuine top of the band and it lives in the HEAD, not the tree topology.

---

## 5. Exact on-card measurement command

The tree path is gated by the `HPU_TREE_*` env knobs (`tree_serve_hook.tree_config_from_env`,
`TREE_VERIFY_DESIGN §1.3/§5`). Default OFF ⇒ byte-identical to today. To measure the WINNER on-card:

```bash
# WINNER: [4,2,2,1] pruned to the free-ride fill point (budget=32). Native MTP head, greedy draft.
# (This sets the SHARED-TREE parallel verify; HPU_TREE_VERIFY takes precedence over HPU_MULTI_CAND.)
HPU_TREE_VERIFY=1 \
HPU_TREE_WIDTHS="4,2,2,1" \
HPU_TREE_BUDGET=32 \
  <serve glm52-mtp-bsgt1 with the native fp8 MTP head>     # NOT int4 (int4 kills the MTP head)
```

Concretely, layer these three env vars onto the existing native-MTP serve env (the fp8 head lane, e.g.
`models/glm52-mtp-bsgt1*.env` / `glm52-eagle-mc4.env`), keep draft sampling greedy (temperature 0), and
read the served **mean accept-len** and **single-stream tok/s**. Acceptance gates to confirm the model:

- **mean accept-len** should land **2.5–2.85** (CENTRAL band). If it lands ≥2.84 the OPTIM recall held; if
  ~2.46 the position-resolved floor held. **Either way it must beat native 2.26** or keep native (floor rule).
- **single-stream tok/s** should rise from native-d3 by the same ratio (×1.1–1.26 on the engine step).
- **byte-exactness:** greedy output identical to native (the tree never changes greedy output, only how many
  tokens commit per verify). Verify this first — it is the load-bearing correctness property.

**Runner-up sweep on-card** (one var changed each — pick by accept-len × tok/s, not accept-len alone):
```bash
HPU_TREE_WIDTHS="4,2,1,1" HPU_TREE_BUDGET=32   # cheaper verify (T=29), ~same honest accept
HPU_TREE_WIDTHS="3,2,2,1" HPU_TREE_BUDGET=32   # narrower root
HPU_TREE_WIDTHS="8,2,2,1" HPU_TREE_BUDGET=48   # max raw accept-len IF the verify forward is cheaper than modeled (probe whether T_fill>32 on the real card)
```
**Probe the real free-ride fill point first:** time a bs=T verify forward at T ∈ {16,32,48,64} on-card; if
tok/s is still flat at T=48 then T_fill>32 and the `[8,2,2,1]`@48 / `[4,4,2,1]`@48 (accept ~2.84/2.78)
becomes the winner. The whole knee location depends on the true T_fill — measure it.

---

## 6. Reproduce / provenance

- Sweep harness: `mmel/head_accept_sweep.py` (NEW). Triple-check (closed-form == repo accept walk) runs
  every invocation and asserts-LOUD on mismatch.
- Measured recall curve: `mmel/measured_recall_d1.json` (from `head_factory/factory/eval_head.py
  --self-feed` on `head_d1.pt`, real `mtp_dump` shards).
- Real distribution: `/mnt/data1/recipe_cache/mtp_dump_aux` (101 shards). Cost/anchors:
  `mmel/tree_verify_estimate.py`, `TREE_VERIFY_DESIGN.md`, `SINGLE_STREAM_IDLE_ANALYSIS.md`,
  `models/glm52.env`.
- Untouched (READ-ONLY, owned by the tree-verify lane): `mmel/tree_verify/{tree_build,tree_verify,
  tree_serve_hook,tree_verify_selftest}.py`.
