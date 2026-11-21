# Expert-locality caching for single-stream — analysis & verdict (Task #3)

**Date:** 2026-06-21 · **Mode:** card-free (CPU venv `$HOME/.venvs/m3calib`) ·
**Tool:** [`expert_locality.py`](expert_locality.py) (run it: `python expert_locality.py`,
unit tests `--selftest`).

## Hypothesis under test

At batch=1 decode, consecutive tokens *t* and *t+1* of the same sequence reuse
overlapping top-k experts per layer. If overlap is high, keep the hot experts
resident across tokens (an SRAM/HBM-resident hot-expert cache) → skip re-reading
them → fewer bytes/step → faster read-bound decode step.

To **validate** it we need, per `(layer, token)`, the set of top-k **expert ids**
(GLM-5.2: top-8 of **256** routed experts, on **75** MoE layers; M3: top-4 of 128,
60 layers). The metric is the Jaccard / intersection of token *t*'s vs *t+1*'s
top-8 set, per layer, averaged over consecutive same-sequence decode pairs.

---

## Finding 1 — the available dumps do NOT contain expert routing

`expert_locality.py classify_dump()` proves this reproducibly (it is not asserted).
Both dump locations the task points at are **MTP-head training dumps**, not MoE
routing traces:

| dump | keys | `topk_ids` id-range | target∈topk rate | verdict |
|---|---|---|---|---|
| `mtp_dump/shard_00000.pt` (older/stable) | hidden, target_ids, **topk_ids[1032,64]**, topk_logits, positions, seq_ids | `0 … 1.07e9`* | **1.000** | LM vocab top-k |
| `mtp_dump_aux/shard_00000.pt` (live; read via /tmp copy) | …+ **hidden_aux[2048,18432]**, topk_ids**[2048,32]** | `0 … 154 849` | **1.000** | LM vocab top-k |

\* the older shard is partly unfilled (`0x7F7F7F7F` pad sentinel); the valid rows
of `mtp_dump_aux` give the clean range `0…154849`.

Discriminators (all three agree):
- **id range** `topk_ids` reaches **154 849** — that is **vocab scale** (~155k tokens),
  not expert scale (GLM experts are `0..255`). A top-k over 256 experts could never
  produce an id of 154 849.
- **target-in-topk = 1.000** — every `target_ids[t]` (= `argmax(main_logits[t])`)
  appears inside `topk_ids[t]`. That is the unmistakable signature of an **LM head's
  vocab top-k** (the greedy next token is by construction a top logit). For expert
  routing there is no such relation (a token id vs an expert id).
- the shards carry a `hidden[*,6144]` / `hidden_aux[*,18432]` companion — the
  **lm_head input** the MTP draft is trained on.

This is exactly what the dump writer documents:
`$HOME/AI/minimax-m3/mtp/dump_m3_hidden.py` writes *"the (final_hidden,
target_id, position) triples that train + evaluate"* the MTP draft head —
`hidden` = post-final-norm stream feeding `lm_head`, `target_ids` = `argmax(main
logits)`, and `topk_ids/topk_logits` = the **top-k of the vocab logits**. No layer
axis, no expert ids.

**A grep across the whole repo found no expert-routing dump anywhere** (no
`selected_experts` / per-layer top-8 capture). The on-card `capture_routed_island.py`
*synthesizes* routing to capture the fused MoE recipe; it does not record real
routing decisions.

### Consequence

> **The hypothesis cannot be validated against existing data.** The required
> per-`(layer,token)` top-8-expert traces are not captured anywhere on the box.
> `overlap_stats()` — the exact metric — is implemented and **unit-proven on
> synthetic routing** (selftest cases A–D below), so it runs the moment a real
> routing dump exists. It cannot report a measured per-layer overlap today
> because the input does not exist.

The selftest verifies the metric is correct (so any future number it prints is
trustworthy):

```
[A] random routing     -> overlap 0.035  (~K/E = 0.031)      # zero-locality floor
[B] identical routing   -> overlap 1.000  extra/token 0.00    # perfect-locality ceiling
[C] half-reuse routing  -> overlap 0.500  extra/token 4.0/8   # known 50% reuse
[D] seq/position pairing-> 2 pairs (boundaries + gaps respected)
```

---

## Finding 2 — read-bound arithmetic: the *all-vs-active* question dominates

Computed by `readbound_model()` (GLM-5.2 int4: H=6144, I=2048, 256 experts,
top-8, 75 MoE layers; Gaudi-2 HBM ≈ 2.45 TB/s; weights only):

| quantity | GLM-5.2 | M3 |
|---|---|---|
| per-expert int4 weights | **18.87 MB** | 18.87 MB |
| **active top-k**, all layers/token | **11.3 GB → 4.62 ms → ~216 tok/s** ceiling | 4.53 GB → 1.85 ms → ~541 tok/s |
| **ALL E experts**, all layers/token | **362 GB → 147.9 ms → ~6.8 tok/s** | 145 GB → 59 ms → ~17 tok/s |

**The decisive observation:** GLM-5.2's measured single-stream is **~6 tok/s**
(per memory `glm52-single-stream-rootcause`: 194.8 ms/step). The **all-256-expert
dequant HBM floor is 6.8 tok/s** — essentially the same number. The live path is
reading **near the full all-expert volume per layer**, *not* the top-8. This is
consistent with the recorded reality that the **routed-K fused op is broken at
bs>1 / the live decode dequants all experts** (`gaudi-single-stream-speed`,
`glm52-single-stream-rootcause`: *"all-expert dequant; routed-K dead"*).

This reframes the whole hypothesis:

- A hot-expert cache is a **read-reduction on the *active* (top-k) path**. It can
  only pay off **after** the path is already reading just the routed top-8 (i.e.
  after the routed-K fused op works at decode). On today's all-expert path there
  is nothing token-to-token to cache — every layer already touches all 256
  experts every step, so "keep the hot ones resident" saves 0.
- **The dominant lever is all→active (≈22× on the MoE-read term: 362 GB → 11.3 GB
  for GLM), which is the routed-K op, *not* a locality cache.** That work is
  already the project's chosen path (the batched/sequential single-recipe
  `fused_moe` op in `hpu-moe-ext/.../fused_expert_routed.py`).
- Even granting an active path, the MoE read is **~4.6 ms of a ~195 ms step**.
  Single-stream is **host/launch-bound, not HBM-bound** (device only ~52 ms of
  the 195 ms; memory `glm52-single-stream-rootcause`). Shaving a fraction of the
  4.6 ms HBM term with a cache is **<2.5 % of the step** even at 50 % overlap.

---

## Verdict: **NOT worth building now** (locality cache is the wrong lever today)

Two independent reasons, either one sufficient:

1. **Unvalidated & unmeasurable.** No expert-routing dump exists, so the core
   premise (per-layer overlap rate) is unmeasured. The DSA build-quality bar
   forbids shipping on-card code gated on an unproven assumption.
2. **Wrong bottleneck even if locality is high.** The active-only MoE read is
   ~4.6 ms of a ~195 ms host-bound step (≈2.4 %). And on the *current* path the
   model already reads all 256 experts/layer, so there is nothing to cache until
   the routed-K op lands. The 22× read win is all→active (the routed-K op +
   async/overlap), which the project is already pursuing
   (`glm52-40plus-autonomous-run`: int4-verify → async+spec → higher-accept head).

**Recommendation:** deprioritize the hot-expert cache. Keep `expert_locality.py`
as the ready analyzer. Spend the effort on the routed-K fused op at decode +
async forward overlap + the higher-accept MTP head (the levers already chosen).
Revisit a hot-expert cache **only if** all three hold: (a) the routed-K active
path is live, (b) a real routing dump shows **per-layer overlap ≳ 0.5**, and
(c) profiling shows the MoE *read* (not host launch) is then the step's gate.

---

## IF revisited: what to capture, then the cache design (conditional)

### Step 0 — capture a real routing dump (the missing input; CPU-analyzable after)

Add a tap at the routing top-k. In the production routed path the global top-k
expert ids per token are computed right before the gather — in
`hpu-moe-ext/hpu_moe_ext/fused_expert_routed.py` they arrive as `topk_ids`
`[T, top_k]` (GLOBAL ids) into `fused_moe_routed(...)`; the per-layer call site is
`MoeWNA16HPUMethod` (the `moe_wna16_hpu.py` the file mirrors). The cheapest tap is
in the **model's MoE module forward**, where the gate produces `selected_experts`
before the expert call, accumulating per layer:

```python
# one-shot debug hook (NOT in the hot path of a real serve): per MoE layer,
# append the gate's top-k EXPERT ids. Shape the shard as overlap_stats wants.
#   buf.setdefault(layer_idx, []).append(selected_experts.detach().cpu())  # [T, top_k]
# at generate end:  topk_experts = torch.stack([torch.cat(buf[l]) for l in sorted(buf)])  # [L, T, K]
#   torch.save({"topk_experts": topk_experts, "seq_ids": seq_ids, "positions": positions},
#              "/mnt/data1/recipe_cache/expert_routing/shard_XXXXX.pt")
```

Run it for a few hundred **decode** tokens across a handful of sequences (the
overlap metric needs consecutive same-seq pairs — `positions[b]==positions[a]+1`).
Then **card-free**: `overlap_stats(topk_experts, seq_ids, positions)` reports the
per-layer overlap, Jaccard, and `extra/token = K*(1-overlap)`. That single number
decides everything below.

### Step 1 — cache design (ONLY if measured per-layer overlap ≳ 0.5)

- **What is cached:** *dequantized* (bf16) expert weights, per MoE layer. The win
  is skipping the int4→bf16 dequant **and** the HBM read of the packed bytes for a
  reused expert. Cache key = `(layer_idx, local_expert_id)`.
- **Size budget (per layer, GLM-5.2):** one dequantized expert in bf16 is
  `(H·2I + I·H)·2 B = (6144·4096 + 2048·6144)·2 ≈ 75 MB` — far too large for the
  24 MB Gaudi-2 SRAM. So the cache lives in **HBM** (dequant-once, reuse-resident),
  not SRAM; the saving is the **dequant compute + the int4-byte read**, not an
  SRAM-residency latency cliff. A whole layer's 8 active dequantized experts is
  ~600 MB; caching the **union of recently-hot experts per layer** (say 12–16 of
  256) is ~0.9–1.2 GB/layer × 75 = **68–90 GB** — only viable on the all-8-card
  set's aggregate HBM, and it competes with the model + KV cache. **This budget
  alone likely kills it** unless overlap is so high that a tiny per-layer cache
  (e.g. keep only the top-8 from the previous token = exactly `extra/token` misses)
  suffices.
- **Realistic shape:** a **previous-token cache** — per layer, hold last token's 8
  dequantized experts; this token reuses the `overlap·8` that recur and dequants
  only the `extra = (1-overlap)·8` new ones. No eviction policy needed (it is a
  size-8 ring keyed by id); memory is `8·75·75 MB ≈ 45 GB` for the *dequantized*
  form, still large → store **int4 packed** in the ring instead (the original
  bytes, 18.9 MB each → `8·75·18.9 MB ≈ 11 GB`, == the active-read volume itself)
  and skip only the **HBM read** of reused experts, re-dequant each step. That
  saves the **read** term (the 4.6 ms) by `overlap`, not the dequant.
- **Eviction:** if a larger per-layer set is kept, LRU by token-recency keyed on
  `local_expert_id`; the ring/previous-token form needs none.

### Step 2 — the kernel hook

The routed gather is `index_select(0, active)` over the stacked `[E, ...]` packed
weights in `fused_moe_routed` (`fused_expert_routed.py` L439–444), feeding the
single-recipe `torch.ops.hpu_moe_ext.fused_moe` op. The cache hook is **between
the gate's `active` (the K routed ids) and that gather**: split `active` into
`hit` (resident from last step) and `miss` (`extra`), `index_select` only the
`miss` rows from HBM, and feed the op a `[K,...]` stack assembled from the
resident buffer + the freshly-read misses. Because the fused op already takes the
K experts as `.unbind(0)` views / stacked `[K,...]` tensors, the assembled stack
is a drop-in for its existing input — **no new TPC kernel**, only a Python-side
gather split plus a persistent per-layer `[K,...]` resident buffer (the same
held-leaf static-input pattern the file already uses for `x_buf`, so it is
multi-bucket-capture-safe). That keeps it on the supported route-2 door.

### Step 3 — on-card validation (triple-check rule)

1. **Build:** rebuild `hpu-moe-ext` (`build.sh`) with the gather-split; `--selftest`
   the Python split logic card-free first.
2. **Correctness (byte-exact):** the cached path must produce the **same MoE output
   bytes** as the no-cache `fused_moe_routed` for the same `(active, weights)` —
   `cmp`/`sha256` of the `[T,H]` output, per the `RUN_CHAIN.md` byte-match
   discipline. A resident-vs-fresh expert is the *same bytes*, so identical output
   is the gate; any diff = a cache-coherence bug, fail LOUD.
3. **Independent adversarial check:** an oracle that recomputes the union/overlap
   from the gate ids and asserts `misses_read == extra` (no over- or under-read),
   and that a cache-disabled run (`HPU_MOE_EXPERT_CACHE=0`) reproduces stock.
4. **Perf:** serve tok/s with cache on vs off **and vs the no-MoE-cache routed-K
   baseline**, on a free card (one card-acquiring container at a time, verify HBM
   back to ~768 MiB between runs). Only accept if it beats the routed-K baseline by
   more than measurement noise — recall the MoE *read* is ~2.4 % of a host-bound
   step, so the realistic upside is small; the profile from
   `glm52-single-stream-rootcause` must first show the read term is the gate.

---

## Files

- [`expert_locality.py`](expert_locality.py) — the dump classifier, the
  `overlap_stats` metric (unit-proven), and the read-bound arithmetic. Card-free.
- Dumps inspected (read-only): `/mnt/data1/recipe_cache/mtp_dump`,
  `/mnt/data1/recipe_cache/mtp_dump_aux` (via /tmp copy).
- Grounding: `hpu-moe-ext/hpu_moe_ext/fused_expert_routed.py` (routing/top-k,
  the gather, the single-recipe op + the `x_buf` static-input pattern reused for
  the cache buffer), `minimax-m3/mtp/dump_m3_hidden.py` (the dump writer — confirms
  the shards are MTP-head data), `GLM-5.2 config.json` (256 experts / top-8 / 75
  MoE layers).
