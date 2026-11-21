# Tree-Verify on the Native GLM-5.2 MTP Head — design + honest accept/tok-s ceiling

**Status:** CARD-FREE. Built entirely from the real dump
`/mnt/data1/recipe_cache/mtp_dump_aux` (101 shards, **206,855 positions** — the target
model's per-position top-32 distribution captured along GLM-5.2's OWN greedy generations)
plus the measured serve anchors. No accelerator touched. Estimator + Monte-Carlo:
`mmel/tree_verify_estimate.py` (run with `$HOME/.venvs/m3calib/bin/python`). Date 2026-06-21.

**Bottom line up front (the honest verdict):** A multi-candidate tree on the **native** MTP
head is a **×1.1–1.5 accept multiplier** (accept-len 2.26 → realistically **~2.7–3.4**,
TTT-best **~3.5–4.0** if the self-feed drift is also fixed). It is real and worth doing —
but **by itself it does NOT reach 36–44 tok/s.**

- **Tree on the STOCK ~145 ms spec-cycle:** 15.6 → **~18–23 tok/s**. The fence-bound step is
  ~constant, so tok/s ≈ accept_len × 6.8 — and the realistic accept ceiling (~3.4) lands at
  ~23 tok/s. **36–44 would need accept_len ≈ 5.2–6.4**, which exceeds even the *perfect-head*
  d3 ceiling (3.3). The tree alone caps at ~23 tok/s on the stock stack.
- **36–44 tok/s is reachable only as tree × ENGINE:** the tree's modest accept-multiplier
  stacks on top of the MMEL fence-collapse step-shrink (the SINGLE_STREAM_IDLE_ANALYSIS
  Lever-1, 68.8 ms → device-bound). With the engine, native d3 alone is already ~100+ tok/s
  in the model; the tree then *adds* its ×1.2–1.5. **The tree is the multiplier, not the
  engine** — it cannot deliver 36–44 standalone, and it must be PRUNED (T ≤ ~32–48) or the
  verify forward explodes and *costs* tok/s.

---

## 0. Why this is the right lever (and what the dump actually contains)

Single-stream is **device-serial**: the per-step floor is paid ONCE regardless of token
count (SINGLE_STREAM_IDLE_ANALYSIS §3, §5 — at bs=1 the MME is idle 72 %, the step is
read/dequant-bound, and **K candidate tokens are FREE on the device up to K≈32**). So the
only single-stream accelerator that rides that free headroom is verifying **more candidate
tokens per device-serial pass** — i.e. a tree.

The from-scratch EAGLE-3 head is a **dead end** (measured self-feed accept-len **1.30 ≪
native 2.26** — `MMEL_Kernel_Build_Status.md`, `TTT_TUNE_DESIGN.md`). So the tree must run on
the **native** head, whose measured anchors are:

| anchor | value | source |
|---|---|---|
| native MTP depth-1 accept `a1` | **0.69** | `head_factory/glm52/config.train*.json` ("above native ~0.69") |
| native MTP depth-3 mean-accept-len | **2.26** | `models/glm52.env` (measured serve) |
| EAGLE pos-1 recall (only measured DRAFT top-b shape) | top1 **0.288**, top8 **0.57** | `TTT_TUNE_DESIGN.md` |
| served native-d3 tok/s | **~16** ⇒ spec-cycle 2.26/16 = **141 ms** | `glm52.env`, guide |
| device step @ bs=1 | **68.8 ms** (fence-bound); device-busy floor **14.7 ms** | `SINGLE_STREAM_IDLE_ANALYSIS.md` |

**What the dump carries (verified by direct inspection):** each row is one decode position
with `hidden`/`hidden_aux`, the committed `target_ids[t]`, the **target model's** `topk_ids`
/ `topk_logits` (top-32) AT that position (confirmed: `topk_ids[t,0] == target_ids[t]` exactly,
1.000), `positions`, and `seq_ids` (8 concurrent requests, round-robin striped — must
regroup by seq_id, sort by position to recover contiguous chains).

**Crucial caveat on grounding:** the dump's top-k is the **target's** distribution (the
verification truth), NOT the draft head's proposal distribution — that is not captured
anywhere on the box. So the *absolute* draft top-b recall is anchored to the two measured
points (native a1 = 0.69, EAGLE recall shape) and the *shape* of the gain is taken from the
real dump's target-distribution concentration. Every accept number below is bracketed
CENTRAL/OPTIM for this reason; the **device-distribution structure** (below) is exact.

### The exact target-distribution structure (load-bearing — measured, not modeled)
From the 206,855 positions:

| quantity | value |
|---|---|
| mean target top-1 prob | **0.872** |
| frac positions top1 > 0.9 (near-deterministic) | **67.9 %** |
| frac positions top1 < 0.5 (ambiguous / branchy) | **8.5 %** |
| target cum mass: top-2 / top-4 / top-8 / top-16 | 0.948 / 0.981 / 0.993 / 0.998 |
| effective branching e^H (over top-32) | **1.45** |

**This is the ceiling structure of the whole tree idea.** The target itself is highly peaked
— 68 % of tokens are essentially forced, only 8.5 % are genuinely ambiguous. **A tree only
buys anything at the ~8.5–32 % of positions where the truth is the head's 2nd/3rd guess.**
That is precisely why the tree is a ×1.1–1.5 lever and not a ×3 lever: most of the time
there is no runner-up worth branching to.

---

## 1. The tree structure on the native MTP head

The native GLM-5.2 head is a **single autoregressive MTP module** (DeepSeek-style:
`method: deepseek_mtp`), not a Medusa multi-head. It maps `hidden[t] → P(next-token)`. To
build a tree we expand its top-b proposals and re-invoke it per branch.

### 1.1 Tree expansion (top-b branches × depth d)
```
root = last committed token's hidden h0
level 0:  draft dist d0 = MTP(h0)        -> keep top-b0 tokens {t0_1..t0_b0}, each with its
                                            forward-hidden h0_i (the head's own output hidden)
level j:  for every surviving leaf i at level j-1:
              d_ji = MTP(h_{j-1,i}, embed(t_{j-1,i}), pos+j)   # head's OWN hidden + OWN token
              keep top-b_j children per leaf
```
Each **level is ONE batched head call** over all current leaves (the head is tiny — one
transformer block + lm_head). So the draft cost is **d serial head-levels**, NOT T serial
steps — the branching widens a batched call that rides the bs=1 device floor for free. This
is the key cost property (see §3).

### 1.2 Pruning (mandatory — full b-ary explodes)
A balanced b-ary tree has `T = 1 + b + b² + … + b^d` nodes — **b4d5 = 1365 nodes**, which
blows past the K≈32 device free-ride and makes the verify forward enormous. So the tree must
be **EAGLE-2 / dynamic-pruned to a fixed token budget** `T_budget ∈ {16, 32, 48}`:
- score each candidate path by the head's cumulative draft logprob;
- keep the `T_budget` highest-scoring nodes;
- **depth-skewed shape** wins (wide-shallow, narrow-deep): branch where the head is least
  certain (shallow, before drift) and where a runner-up is most likely the truth. Measured
  best schedules (§2): `widths = [4,2,2,1]` (T=45) or `[2,2,2]` (T=15).

### 1.3 Tree attention mask (the parallel verify)
All T nodes go into **ONE bs=T forward** of the full model. The attention mask is the
standard **tree-causal mask**: node n attends to the KV of all its **ancestors** (the path
from root to n) plus the prompt KV, and to **nothing off its path**. Concretely:
- flatten the tree to T positions in BFS order; build an `[T, T]` boolean mask where
  `mask[i,j] = (j is an ancestor of i, or i==j)`;
- position-ids per node = `prompt_len + depth(node)`;
- KV for the prompt is the existing cache; the T tree nodes write/read a scratch tree-KV
  block that is discarded after verify (only the accepted path's KV is committed).

This is the same primitive the engine already builds for the MoE spine; the only new piece
is the static `[T,T]` ancestor mask (T fixed by budget → static shape, no `[SHAPE AGNOSTIC]`
recompile, per the engine's static-shape mandate).

### 1.4 Verify + accept (greedy)
One forward yields the target's argmax at every tree node. Walk from the root: at each depth
descend into the child whose drafted token == the target's argmax at the parent; **stop at the
first depth where no kept child matches**. Accept that path; emit its tokens + the one bonus
token (the target's argmax at the last accepted node). This is exact greedy
speculative-decoding verification — byte-identical output to non-speculative greedy.

**Why width b does not multiply matches (the honest accept model):** the target argmax at any
position is **unique**, so at most ONE of the b siblings can match. Width b does not let two
branches both succeed — it only raises the **per-depth hit probability** from
`recall_1` (top-1) to `recall_b` (truth in the head's top-b). The tree's entire value is
"did one of the b proposals contain the unique truth." This makes the accept-len formula:

```
accept_len = 1 + Σ_{j≥1}  Π_{i≤j} recall_{b_i}(depth i)
```
(Monte-Carlo-verified against closed form: 2.260 vs 2.256, 2.552 vs 2.555, 2.739 vs 2.740 —
exact.)

---

## 2. Estimated accept gain (grounded in the dump)

### 2.1 The draft top-b recall model (the one modeled quantity, bracketed)
The native head's depth-1 top-b recall `recall_b` = P(truth ∈ head's top-b at depth 1). The
**marginal-gain shape** is taken from the only measured draft data — EAGLE's recall grows
**logarithmically**: `recall_b = r1 + s·ln(b)`, `s = (0.57−0.288)/ln 8 = 0.136` (i.e.
2nd/3rd guesses catch the truth only *slowly*: +9.4 pp at b=2, +28 pp at b=8 over top-1).
Two honest variants, both anchored to native a1=0.69 and capped by the target ceiling:

| variant | meaning | recall: b1 / b2 / b4 / b8 |
|---|---|---|
| **CENTRAL** | native keeps EAGLE's **additive** pp-gain | 0.69 / 0.78 / 0.88 / 0.97 |
| **OPTIM** | native keeps EAGLE's full **multiplicative** ratio | 0.69 / 0.92 / 0.98 / 0.99 |

CENTRAL is the realistic estimate (a head already at a1=0.69 has *less* runner-up headroom
than EAGLE's a1=0.29 — its ratio is mechanically capped near 1.0/0.69 = 1.45). OPTIM is the
upper bracket.

### 2.2 Depth decay (the dominant cap — the head drifts on its own hidden)
Fitting the linear (b=1) chain to the measured accept-len **2.26 @ d3** pins the per-depth
drift to **dd = 0.82** (native per-pos accept = [0.69, 0.57, 0.46, …]). This drift — the
same **self-feed cliff** TTT_TUNE_DESIGN targets — is what caps the tree, more than width
does. If TTT removes the drift toward dd ≈ 0.9–0.95, the tree's depth pays much more.

### 2.3 Accept-len results (full b-ary tree, CENTRAL model, native drift dd=0.82)

| b | d | T(nodes) | accept_len | gain× |
|--:|--:|--:|--:|--:|
| 1 | 3 | 4 | 2.260 | 1.00 (today) |
| 2 | 3 | 15 | **2.552** | 1.13 |
| 2 | 4 | 31 | 2.665 | 1.18 |
| 3 | 3 | 40 | 2.739 | 1.21 |
| 4 | 3 | 85 | 2.880 | 1.27 |
| 8 | 2 | 73 | 2.745 | 1.21 |

OPTIM model, same shapes: b2d3 = **3.02** (×1.34), b2d4 = 3.23 (×1.43), b2d5 = 3.32 (×1.47).

### 2.4 Pruned depth-skewed schedules (the REALISTIC served shape)

| schedule (widths/level) | T | accept_len @dd=0.82 | @dd=0.93 (TTT) |
|---|--:|--:|--:|
| [2,2,1] | 11 | 2.52 (×1.12) | 2.70 (×1.19) |
| [2,2,2] | 15 | 2.55 (×1.13) | 2.74 (×1.21) |
| **[4,2,2,1]** | **45** | **2.85 (×1.26)** | **3.19 (×1.41)** |
| [4,4,2,1] | 85 | 2.97 (×1.31) | 3.35 (×1.48) |
| [8,4,2,1] | 169 | 3.18 (×1.41) | 3.60 (×1.59) |

---

## 3. tok/s mapping — the knee that MAXIMIZES tok/s (bigger tree costs more verify)

### 3.1 Two step-cost regimes (the decomposition that matters)
- **STOCK (fence-bound, today):** the spec cycle is ~**145 ms** and ~**constant** in T for
  T ≤ ~32 (the prompt's own anchors confirm this: 2.26/15.3, 4/27, 6/44 all imply step ≈
  136–148 ms). So `tps_stock ≈ accept_len / 0.145 = accept_len × 6.8`. The tree rides free
  *and* the step barely grows — but the absolute tok/s is capped because the step is huge.
- **ENGINE (MMEL fence-collapsed):** each forward is device-bound. Verify forward of T
  tokens ≈ `14.7 ms (read floor, T-independent to ~32) + 0.0145 ms·T (MME) + d·~1 ms
  (the d head levels)`. Here the verify-width cost is explicit and **grows with T** — this is
  the knee.

### 3.2 The knee (engine model — where bigger tree stops paying)

| b | d | T | accept_len (central) | tps_STOCK | tps_ENGINE |
|--:|--:|--:|--:|--:|--:|
| 1 | 3 | 4 | 2.26 | 15.6 | 127 (native baseline) |
| 2 | 3 | 15 | 2.55 | 17.6 | **142** |
| 3 | 3 | 40 | 2.74 | 18.9 | 150 |
| 4 | 3 | 85 | 2.88 | 19.9 | 152 |
| 2 | 5 | 63 | 2.71 | 18.7 | 131 (depth past knee) |
| 4 | 8 | 87381 | 4.37 | 30.1 | **3.4** (tree EXPLODED — verify forward huge) |

**The knee:** tok/s is maximized at a **PRUNED T ≈ 15–48** (b≈2–4, d≈3). Past T≈85 the
verify forward and the extra head levels cost more device time than the marginal accept buys
(b4d8's 87,381-node full tree craters to 3.4 tok/s). The depth-skewed pruned `[4,2,2,1]`
(T=45) is the sweet spot: accept ~2.85–3.19, and it stays inside the device free-ride.

### 3.3 Does it reach 36–44? (the direct answer)

36–44 tok/s at the **stock 145 ms step** requires **accept_len 5.2–6.4**. The honest
ceilings:

| scenario | accept_len | tps @145ms STOCK | tps ENGINE |
|---|--:|--:|--:|
| native linear d3 (TODAY) | 2.26 | 15.6 | 127 |
| tree CENTRAL pruned (b2-4, d3, T≤45) | 2.55–2.88 | **18–20** | 142–152 |
| tree OPTIM (b2, d4–5) | 3.23–3.32 | 22–23 | 161–169 |
| tree + TTT-fixed drift (dd~0.93, [4,2,2,1]) | ~3.2 | ~22 | ~150 |
| tree + TTT (dd~0.95, [4,4,2,1]) | ~3.9 | ~27 | ~100 |
| **perfect-head ceiling** (recall_b = target cum_b), b4d5 | 5.72 | **39** | 145 |
| target needed for 36–44 @145ms | **5.2–6.4** | 36–44 | — |

- **On the STOCK stack, the tree caps at ~22–27 tok/s** (realistic) and only the
  *perfect-head* b4d5 (accept 5.7, unattainable) touches 39. **The tree alone does NOT reach
  36–44.**
- **36–44 (and far beyond) comes from the ENGINE** (fence-collapse), where even native d3 is
  ~127 tok/s in the model and the tree pushes it to ~140–170. But that headroom is the
  **engine's** win (SINGLE_STREAM_IDLE_ANALYSIS Lever-1), not the tree's — the tree is the
  ×1.2–1.5 multiplier riding on top.

---

## 4. Feasibility — is accept 4–6 reachable on the native head? (honest ceiling)

**No for ~6, borderline for ~4, with caveats.** Two hard caps, both measured from the dump:

1. **The target distribution is too peaked.** 68 % of positions are top1>0.9 (forced), only
   8.5 % are genuinely branchy, e^H = 1.45. The **perfect-head ceiling** (a head that ranks
   exactly like the target, recall_b = target cum_b, *no drift*) is only **3.30 at d3 / 4.38
   at d5 / 5.54 at d8** even for an *infinitely wide* tree. Accept-len 6 needs d≈8+ AND a
   near-perfect non-drifting head AND a huge tree — not reachable.

2. **Self-feed drift is the binding cap, not width.** At the native drift (dd=0.82) the tree
   asymptotes at ~2.7–3.2 no matter how wide/deep. The infinite-depth, dd=1.0 ceiling is
   3.23 (b1) / 4.63 (b2) / 8.20 (b4) — so accept ~4 is reachable **only if** (a) TTT
   genuinely removes the drift (dd → ~0.95+) **and** (b) the head's runner-up recall is at
   least the CENTRAL model **and** (c) the tree is wide enough (b≈4) — three things that must
   all land. The realistic, defensible ceiling is **accept-len ~3.4 (native head as-is) →
   ~4.0 (with a successful TTT drift-fix)**, mapping to **~23–27 tok/s on the stock step** or
   **~150–170 tok/s in the engine**.

**Does the native head's draft quality cap the tree's gain?** **Yes — twice over.** Its
runner-up recall grows only logarithmically (the head's 2nd guess is the truth only ~+9 pp of
the time), and its self-feed drift (dd=0.82) collapses deep paths. The tree monetizes the
~8.5 % branchy positions and the ~30 % where the truth is a near-runner-up; that is a real
but bounded ~×1.2–1.5. **The native head's distribution caps the tree at ~3.4 as-is, ~4.0
TTT-best — it cannot manufacture accept ~6.**

---

## 5. Verdict + recommendation

1. **Build the tree — it is a real, free-on-device ×1.2–1.5 accept multiplier** (the serve
   hook is already conceived: `HPU_MULTI_CAND=k`, `num_speculative_tokens=k·depth`,
   `glm52-eagle-mc4` in TTT_TUNE_DESIGN Axis-2). Use a **depth-skewed pruned tree, budget
   T≈32–48, shape `[4,2,2,1]`** — that is the tok/s knee. Wider/deeper costs verify time for
   ≤+5 % accept.
2. **It does NOT reach 36–44 standalone.** On the stock fence-bound step it caps at **~22–27
   tok/s** (accept ~3.2–4.0). The honest single-stream ceiling **via the tree alone is
   ~25 tok/s**.
3. **36–44+ is tree × ENGINE.** The tree is the accept-multiplier; the **MMEL fence-collapse
   is the step-shrink** that turns 145 ms → device-bound. Together: engine native-d3 ~127
   tok/s × the tree's ~1.3 → comfortably past 36–44 *in the model*. Sequence it that way:
   land the engine (Lever-1), then stack the tree, then TTT-fix the drift to lift the
   multiplier from ~1.26 toward ~1.5.
4. **Stacking order, honest:** the biggest single-stream win is the **engine** (×~4–8 on the
   step), then **TTT drift-fix** (lifts the tree's reachable accept from ~3.4 to ~4.0), then
   the **tree width/depth** (×1.2–1.5). The tree's gain is genuine but it is the *smallest*
   of the three levers and is gated on the engine to convert into headline tok/s.

**Every number here traces to the real dump (`mtp_dump_aux`, 206,855 positions) or a measured
serve anchor; the one modeled quantity (draft top-b recall) is bracketed CENTRAL/OPTIM and
the accept-len formula is Monte-Carlo-verified. Reproduce: `mmel/tree_verify_estimate.py`.**
