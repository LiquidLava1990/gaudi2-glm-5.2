# L3 deeper megakernel fusion — the FUSED-LAYER recipe composition (Task #4)

Status: **CARD-FREE DESIGN** (off-card, 2026-06-21). No accelerator touched. This is a
*composition plan* for the next-level fusion, plus a code skeleton
(`fused_layer_skeleton.py`) and a card-free recipe-count projection — NOT a competing
chain harness. The on-card chaining agent owns `route2_chain*`, `capture_*.py`,
`mla_decode*`; this work is the **layer beyond** their per-island chaining.

Grounds in: `Gaudi2_Kernel/MODERN_MOE_EXECUTION_LAYER_DESIGN.md` §1.L3/L4 (the layered
architecture), the built megakernels (`mla_decode_backend_shared.h` = the MLA-decode
recipe; `moe_route_fold.py` = the route node-plan; `moe_fused_*_backend_shared.h` = the
int4 expert recipes; `in_graph_rope.py` = the rope node-chain; `shape_contract.py` = the
SIF-less static-shape contract), and the on-card chaining results (`RUN_CHAIN.md`,
`MMEL_BUILD_STATUS.md`).

---

## 0. The two orthogonal axes — what the chain already won, and what is LEFT

The single-stream wall is `~135 host-fenced recipe submissions / forward`
(`glm52-single-stream-rootcause`; DESIGN §0). A "recipe submission" is one
`synLaunch` + (today) one host fence. Collapsing it has **two independent levers**:

| Axis | Unit it removes | Owned by | Status |
|---|---|---|---|
| **A. FENCE-count** | the host `synStreamSynchronize` *around* each island | the on-card chaining agent (`route2_chain*`) | **PROVEN**: N islands on one in-order Synapse stream drain behind **1** fence (`RUN_CHAIN.md`: P1 = 1 fence for N=2/4/8 and for the 4-island `norm→MLA→norm→MoE` layer + 3-layer depth). |
| **B. LAUNCH/DISPATCH-count** | the `synLaunch` (recipe dispatch) *itself* | **THIS DESIGN (L3)** | the chain still issues **N `synLaunch`** — `route2_chain.c:543` is `for k in N: synLaunch(...)`, and `launches == N` is an explicit P1 gate (`:273/559`). The fences are gone; **the N dispatches remain.** |

The chain deletes the *waits between* islands. It does **not** reduce the *number of
recipes*. After the chain, a GLM-5.2 decode layer is still **N separate GC recipes**
(norm, q/kv-proj, MLA, o-proj, post-norm, MoE-route, MoE-experts, shared-expert, …),
each its own `synLaunch`, each with its own launch-args bind, workspace slice, and
recipe-cache lookup — just no fence between them.

**Axis B is what L3 owns**: compose those per-island recipes into **fewer, fatter
OpBackend recipes** so the layer emits fewer `synLaunch` calls. Each `synLaunch` carries
real host cost the chain does NOT remove: the per-launch tensor-info bind
(`SYN_FLAGS_TENSOR_NAME` resolves every external tensor by name, `route2_chain.c:531`),
the SCAL enqueue, the recipe-handle + workspace plumbing, and — at serve time, not in the
isolated chain harness — the bridge's per-recipe `input_hash` cache lookup
(`graphs.py:547`) and launch-arg marshalling. Fewer recipes ⇒ fewer of all of those, AND
fewer in-order serialization points on the AccThread (DESIGN §0: ~135 submissions drain
serially through 8 AccThreads — the *count* is the wall).

**The synergy (why both axes, not one):** Axis A makes the *remaining* recipe boundaries
free of host fences; Axis B *removes boundaries*. A fully-fused layer = **2–3 recipes**
(Axis B) chained behind **1 fence** (Axis A) = the DESIGN §1.L3 target
(`~2–3 captured dispatches + 1 collective`). Neither axis alone reaches it: chain-only
leaves ~N dispatches; fuse-only leaves a fence per remaining recipe. **This design is the
Axis-B half**, written to compose cleanly with the proven Axis-A chain.

---

## 1. The current per-layer island inventory (the chain's N — the baseline I cut)

A complete GLM-5.2 / DeepSeek-V3 / Kimi-K2.7 decoder layer
(`deepseek_v2.py:1168` forward, mirrored in `RUN_CHAIN.md` and `capture_qkvo_islands.py`):

```
input_layernorm
  -> fused_qkv_a_proj  (+ q_a_layernorm, kv_a_layernorm)   [GEMM islands]
  -> q_b_proj / kv_b_proj                                   [GEMM islands]
  -> MLA decode attention (absorb+rope+paged-gather+sdpa+V-up)   [mla_decode recipe]
  -> o_proj                                                 [GEMM island]
  -> (TP all-reduce on attn out)                            [collective]
  -> post_attention_layernorm
  -> MoE: gate-gemm -> top-k route -> int4 experts -> combine + shared-expert MLP
                                                            [route + experts + shared islands]
  -> (residual adds)
```

Counting **distinct GC recipes / `synLaunch` per layer** as the islands stand today
(each captured separately by `capture_*.py`, each `route2_chain.c:543` `synLaunch`):

| # | Island (current recipe) | Built artifact | Recipe? |
|---|---|---|---|
| 1 | `input_layernorm` (RMSNorm) | `cap_norm/` (`torch.ops.hpu.rms_norm`) | 1 |
| 2 | `fused_qkv_a_proj` (+ q_a/kv_a norm folded by the bridge today) | `capture_qkvo_islands.py` (fp8/bf16 GEMM) | 1 |
| 3 | `q_b_proj` | `capture_qkvo_islands.py` | 1 |
| 4 | `kv_b_proj` (absorb-source; W_UK_T/W_UV are derived from it) | `capture_qkvo_islands.py` | 1 |
| 5 | **MLA decode** (absorb→rope→gather→sdpa→V-up; ~20 internal nodes, all SRAM-resident) | `mla_decode_backend_shared.h` (`mla_decode` / `mla_decode_paged`) | 1 |
| 6 | `o_proj` | `capture_qkvo_islands.py` | 1 |
| 7 | `post_attention_layernorm` (RMSNorm) | `cap_norm/` | 1 |
| 8 | **MoE route** (gate-gemm→sigmoid→[group]→top-k→renorm→scale) | `moe_route_fold.py` node-plan (not yet a single .so; ~12–18 nodes) | 1 |
| 9 | **MoE experts** (int4 K-expert / monolithic; dequant→MME→SiLU→dequant→MME, SRAM-resident) | `moe_fused_*_backend_shared.h` | 1 |
| 10 | **shared-expert MLP** (n_shared=1 for the MLA families; gemm→SiLU→gemm) | (folds into expert combine; today a separate gemm chain) | 1 |

**Baseline N ≈ 10 distinct recipes / `synLaunch` per layer** for a *fully-built* layer
(the chain's STEP-3 measured 4 of these — norm/MLA/norm/MoE — because the projections +
route + shared were still in the bridge-equivalent baseline column, `RUN_CHAIN.md` "GAP
NOT CLOSED"). The bridge's *stock* path is worse (~6–8 fragmenting dispatches **+ the
intra-MoE per-expert dequant loop + mark_step**, DESIGN §0/§1.L3 — the loop alone is up
to ~512 ranks), which is why the per-forward total is ~135; the table above is the
*post-Axis-A island* count, i.e. what L3 starts from.

> The cleanest way to see the gap: the chain turned `~135 fenced submissions` into
> `~10 fenced-once submissions` *per layer* — but it is still **~10 `synLaunch` per layer
> × 78 layers ≈ 780 dispatches / forward**, drained behind ~78 fences (one per layer
> chain) instead of ~135. **L3 attacks the ~780.**

---

## 2. The fusion design — which islands collapse into ONE recipe, which stay separate

The composition rule is the one the int4 + DSA + MLA kernels already proved
(DESIGN §1.L1; `mla_decode_backend_shared.h` lines 16-22): **chain producer→consumer
nodes inside ONE `OpBackend::AddNode`, mark every intermediate NON-PERSISTENT
(`final_result_index = nullopt`), and the GC bundles the chain SRAM-resident** — no HBM
round-trip, ONE recipe, ONE `synLaunch`. The MLA kernel already does this across ~20
nodes (absorb bmm → rope elementwise → concat → sdpa_fwd → V-up bmm → reshape). The L3
question is **how far that same lever reaches across the layer's island boundaries.**

### The fusion barriers (what FORCES a recipe boundary — these set the floor)

A boundary is mandatory at exactly three kinds of edge:

1. **A collective.** The TP all-reduce is the bridge's HCCL op (we do NOT port collectives
   — DESIGN §1.L3, the csengine over-reach). It is a host-visible sync point ⇒ the recipe
   before it must materialize its output to a real (persistent) tensor the collective
   reads, and the recipe after it consumes the all-reduced tensor. **One unavoidable
   boundary per collective.** GLM-5.2 MoE is pure-EP (no down_proj all-reduce); the
   surviving collective is the **attention-output all-reduce at the attn→post-norm edge**
   (DESIGN §1.L3). So the layer splits into exactly **[attn block] | allreduce | [moe
   block]**.

2. **A data-dependent op the GC cannot fuse through without a graph break.** Two survive
   inside our kernels but are *internal* (already inside one recipe, not a boundary):
   - `sdpa_fwd` — the fused flash CGUID; it is a single node, fuses fine (proven inside
     `mla_decode`).
   - `topk` — the route's expert select. It is a CGUID and stays inside a recipe (the
     route node-plan is all tensor ops, `moe_route_fold.py` `assert_no_host_sync`), BUT it
     produces `topk_ids` (int32 indices) that the **expert stage** consumes as a *gather
     index*. Whether route+experts fuse into ONE recipe depends on whether the expert
     stage can consume a graph-internal index tensor (see §2.3) — this is the one
     genuinely new fusion the design must reason about, vs the proven MLA fuse.

3. **An int4/fp8 quantized weight GEMM with held-leaf weights under
   `disable_tensor_cache=True`.** The int4 expert recipe solved its own held-leaf hazard
   via the single-recipe TensorList op (DESIGN §3.6, `KERNEL_TECHNICAL.md` Gate 10). The
   quant dequant→MME is a *node chain* inside the expert recipe already; the boundary is
   only between *different* quant schemes (int4 experts vs fp8 projections) if their
   weights cannot co-reside — not a hard barrier, a build-ordering choice (§2.4).

Everything that is NOT one of those three edges is **fusable** — it is pure
producer→consumer dataflow over GUIDs the substrate already emits (gemm, batch_gemm,
rms_norm, mult/add/neg, slice/concat/reshape, sdpa_fwd, gather_fwd, sigmoid, dequant).

### The L3 composition — TWO fat recipes + ONE collective per layer

Collapse the 10 islands into the minimum the barriers allow:

```
                          R1 = ATTN-BLOCK MEGAKERNEL (one OpBackend recipe)
  hidden ──► [rms_norm(input)] ──► [fused_qkv_a_proj GEMM] ──► [q_a/kv_a rms_norm]
          ──► [q_b_proj GEMM] ──► [kv_b/absorb-source] ──► [MLA: absorb→rope→
              paged-gather→sdpa_fwd→V-up] ──► [o_proj GEMM] ──► attn_out
                          (ALL intermediates non-persistent → SRAM-resident chain;
                           attn_out is the ONE persistent output)
                                          │
                                  ┌───────▼────────┐
                                  │  TP all-reduce │   (bridge HCCL — the ONE collective)
                                  └───────┬────────┘
                                          │
                          R2 = MOE-BLOCK MEGAKERNEL (one OpBackend recipe)
  attn_out ─► [+residual] ─► [rms_norm(post_attn)] ─► [gate GEMM → sigmoid →
              (group) → topk → renorm → scale (route node-plan)] ─► [int4 experts:
              dequant→MME→SiLU→dequant→MME, gathered by topk_ids] ─► [shared-expert
              MLP gemm→SiLU→gemm] ─► [weighted combine + residual] ─► layer_out
                          (route topk_ids/weights stay graph-internal; ONE persistent
                           output = layer_out)
```

**Recipe count: 10 → 2 + 1 collective.** That is the DESIGN §1.L3 target
(`~2–3 captured dispatches + 1 collective`) realized as a concrete composition.

#### 2.1 R1 — the attention-block megakernel (fuse islands 1–6)

The MLA-decode kernel (`mla_decode_backend_shared.h`) is **already** the inner ~6 nodes
of R1 (absorb→rope→gather→sdpa→V-up, all SRAM-resident, the W2.2 recipe). R1 extends it
**outward** by prepending the norm + q/kv projections and appending o_proj **as nodes in
the same `AddNode`**, instead of as separate captured islands:

- prepend `rms_norm` (the `cap_norm` island's GUID) on `hidden` → normed (non-persistent).
- prepend the `fused_qkv_a_proj` GEMM (+ the q_a/kv_a per-lora RMSNorm, both folded — same
  norm GUID) → q_lora / kv_lora / qk_rope slices (non-persistent).
- prepend `q_b_proj` GEMM → q_nope/q_pe (the MLA kernel's existing `q_nope`/`q_pe` inputs
  become *internal* edges, not external launch tensors).
- the MLA inner chain runs verbatim (it is `emit_attn_chain`, already factored as a
  reusable member — `mla_decode_backend_shared.h:208`). W_UK_T/W_UV stay external weight
  leaves (held-leaf discipline, §2.4).
- append `o_proj` GEMM on the `[B,N*V]` MLA output → `attn_out [B,H]` (the ONE persistent
  result, `final_result_index = 0`).

Why this fuses with no new barrier: every step is gemm / rms_norm / the proven MLA chain;
none is a collective, a host-sync, or a held-leaf hazard the int4 op hasn't already
solved. The projections are fp8/bf16 GEMMs (`capture_qkvo_islands.py`); the absorb/V-up
are bf16 bmm; the norms are elementwise. **The SRAM win extends across the whole block**:
normed → q/kv → q_nope/q_pe → absorbed → attended → V → o all stay on-chip; only
`attn_out` lands in HBM (where the collective reads it). This is the *same* lever the MLA
kernel proved over its 20 nodes, applied to ~30 nodes.

> Fallback granularity (ship-in-order, no all-or-nothing): if a projection GEMM resists
> co-fusion under `disable_tensor_cache` (held-leaf fp8 weight class), keep it as a leading
> island and fuse from `q_nope` inward — R1 degrades from 1 recipe to 2 (proj-island +
> norm+MLA+o_proj), still better than the 6 it replaces. The skeleton encodes both.

#### 2.2 R2 — the MoE-block megakernel (fuse islands 7–10)

This is where the **one genuinely-new fusion** lives: route + experts in one recipe.

- `+residual` then `rms_norm(post_attn)` → normed (non-persistent; the residual add is the
  `add_fwd` GUID).
- the **route node-plan** (`moe_route_fold.py` `plan_route_nodes`) emitted as nodes:
  gate-gemm → sigmoid → (grouped: reshape/reducemax/scatter/topk) → topk → renorm → scale.
  Its output `topk_ids [T,top_k]` (int32) + `topk_weights [T,top_k]` (bf16) are
  **graph-internal** (the plan asserts `final_ids.graph_internal`,
  `moe_route_fold.py:333`).
- the **expert stage** consumes `topk_ids`/`topk_weights` *directly as graph-internal
  tensors*. The int4 routed op (`moe_fused_expert_routed_backend_shared.h`) already fuses
  the K experts + weighted sum into ONE recipe; the monolithic op
  (`moe_fused_monolithic_backend_shared.h`) does all-E with a dense `[E,T,1]` router
  weight. **Fusing route INTO the expert recipe = feeding `topk_ids`/`topk_weights` from
  internal nodes instead of from a precomputed Python tensor.**
- shared-expert MLP (n_shared=1) as `gemm→SiLU→gemm` nodes, combined into the same
  weighted sum → `layer_out [B,H]` (the ONE persistent result).

**The fusion hinge (the §3-named risk):** the stock path runs route, calls `.item()`-free
`select_experts`, builds the gather/weight tensors *in Python*, then launches the expert
op — **two recipes with a Python seam**. Fusing them means the expert stage must consume
the route's index tensor as a *graph-internal* gather index, with **bucket-static width**
(top_k is fixed = 8 for all four families → the gather width is a compile-time constant,
so the gather is static-shape; this is exactly `shape_contract.py`'s `top_k` recipe dim).
The monolithic variant **sidesteps the index entirely**: the route produces the dense
`[E,T,1]` router-weight matrix on-device (a `scatter` of `topk_weights` into expert slots,
all tensor ops), and the monolithic expert op consumes *that* — no gather index crosses a
boundary at all. **So R2 has two fuse strategies, ranked:**

- **R2-mono (lower risk, default for T=1 decode):** route → on-device dense `[E,T,1]`
  weight (scatter) → monolithic all-E expert recipe. No index tensor, no gather-width
  question; the route's only output is a dense weight tensor the monolithic op already
  takes. The whole MoE block is ONE recipe. Cost: all-E dequant (the monolithic op's known
  trade — DESIGN §1.L2b: "NOT a speedup vs the stock op", but the *recipe-count* win is the
  point, and at T=1 the all-E dequant is the same work the stock loop does, now in one
  recipe).
- **R2-routed (higher perf, the §3.3 hard item):** route → graph-internal
  `topk_ids`/`topk_weights` → routed K-expert recipe (only top_k experts dequant). Smaller
  compute, but requires the graph-internal index gather at bucket-static width and inherits
  the bs>1 break (§3.3 / `moe_route_fold` contract). Ship R2-mono first (correctness +
  recipe-count), swap to R2-routed when the on-card index-fuse + bs>1 fix land.

Either way **R2 = 1 recipe** (route+experts+shared all fused). The DESIGN's "route on
device, index tensors stay graph-internal" (`moe_route_fold.py` module docstring) is
*exactly* the precondition this fusion needs, and it is already designed + oracle-gated.

#### 2.3 SRAM-residency of intermediates — the explicit ledger

The fusion is only a win if the fused intermediates are SRAM-resident (else it is the same
HBM traffic in one recipe — no compute win, only the dispatch-count win). The ledger
(which tensors are non-persistent = GC-bundled in SRAM, which must persist = HBM):

| Tensor | R | Persistence | Why |
|---|---|---|---|
| normed(input), q_lora, kv_lora, qk_rope, q_nope, q_pe, ql_nope, latent, query, attn(sdpa out), V-up out | R1 | **non-persistent** | pure producer→consumer; GC SRAM-bundles (proven for the MLA inner chain) |
| **attn_out** | R1 out | **PERSISTENT (HBM)** | the collective reads it across the host-visible HCCL boundary |
| W_UK_T, W_UV, proj weights, gate weight, expert weights, shared weights | inputs | **PERSISTENT held-leaf** | weights; held across decode buckets (the Gate-10 discipline) |
| normed(post_attn), router logits, scores, topk_ids/weights (or dense `[E,T,1]`), expert h1/h2, shared h | R2 | **non-persistent** | route+expert dataflow; index/weight tensors graph-internal |
| **layer_out** | R2 out | **PERSISTENT (HBM)** | the next layer's input + the residual carry |

**Residency budget caveat (named, not assumed):** R1 fuses ~30 nodes; the int4 expert
recipe already flagged "K experts' dequant tiles co-resident in one recipe" as its TOP
risk (`moe_fused_expert_routed_backend_shared.h:23`). R1's SDPA over the gathered latent KV
(`[B,S,L+R]`, S = padded context) is the largest live tile. **The on-card gate measures
whether the GC keeps the chain SRAM-resident or spills** — if it spills, the fused recipe
is still a dispatch-count win (1 `synLaunch` vs 6) but loses the SRAM win on the spilled
edge; the design accepts that degradation (it is strictly ≥ the chain) and the build
measures it (§5). This is the one residency unknown the projection flags honestly.

#### 2.4 Where the collective sits, and the quant-scheme seam

- **Collective placement = the R1/R2 split point**, verbatim DESIGN §1.L3: one all-reduce
  at the attention-output boundary, the only host-visible sync inside the layer, staying
  the bridge's HCCL (not raw-CS). R1 ends at `attn_out`; the collective runs; R2 begins.
  At T=1 it is latency-bound (~12 KB, ~0.6 ms) and not the wall — the wall is the dispatch
  count R1/R2 remove. Pure-EP means **no second collective** in R2 (no down_proj
  all-reduce; `glm52-single-stream-rootcause`).
- **Quant seam:** R1's projections are fp8/bf16; R2's experts are int4 (+ fp8 shared). The
  int4 and fp8 dequant node-emitters are *different* (`moe_fused_expert_emit.h` vs the fp8
  backend), but they live in **different recipes** (R1 vs R2) — so there is no in-recipe
  mixed-quant hazard. Within R2, int4 experts + fp8 shared co-reside; the int4 op already
  co-loads with the fp8 .so without a duplicate-registration abort
  (`fused-moe-kernel-validated` memory: the .so is image-specific; build both into the
  serve image). This is a build-ordering item, not a fusion barrier.

---

## 3. The recipe-count projection (card-free — the deliverable number)

Per **decoder layer** (the unit L3 fuses), counting distinct GC recipes = `synLaunch`
dispatches and host fences:

| Path | `synLaunch` (recipes) / layer | host fences / layer | notes |
|---|---|---|---|
| **Stock bridge** | ~6–8 + intra-MoE per-expert loop (≤512 ranks) | ~6–8+ (a fence per recipe; ~135/forward total, `glm52-single-stream-rootcause`) | the data-dependent ops fragment + the per-layer `mark_step` hook |
| **Axis-A chain only** (current `route2_chain`, fully built) | **~10** (norm,qkv_a,q_b,kv_b,MLA,o,norm,route,experts,shared) | **1** (one stream-sync for the layer chain — `RUN_CHAIN.md` P1) | fences gone; **dispatches NOT reduced** |
| **L3 fused (this design), R2-mono** | **2** (R1 attn-block, R2 moe-block) **+ 1 collective** | 1 (the R1→R2 chain still rides Axis-A's single fence; the collective adds its own HCCL sync) | route folded into monolithic experts; no graph-internal index |
| **L3 fused, R2-routed** | **2 + 1 collective** | 1 | route folded into routed K-expert; needs graph-internal index + bs>1 fix (§4) |
| **L3 fallback** (a projection resists co-fuse) | **3 + 1 collective** (proj-island + R1' + R2) | 1 | still ≥ the chain; ships incrementally |

**Per forward (78 layers, GLM-5.2):**

| Path | `synLaunch` / forward | vs stock | vs chain |
|---|---|---|---|
| Stock bridge | ~135 (the measured wall) | — | — |
| Axis-A chain only | ~780 dispatches behind ~78 fences | fences −42% (135→78) | baseline for B |
| **L3 fused (R1+R2)** | **~156** dispatches (2×78) **+ ~78 collectives** behind ~78 fences | **dispatch ~5× fewer than chain** (780→156); **vs stock the *count of fused recipes* is ~2/layer, the wall the stock ~135 was paying piecemeal is now ~2 fat recipes/layer** | **5.0× fewer dispatches** |

> **The honest framing of the count.** "Stock ~135" and "chain ~780" are not the same unit
> as each other — the stock 135 already *includes* the per-expert dequant loop fragments
> counted as submissions, while the chain's 780 is the post-fusion island dispatches with
> the loop already collapsed into the int4 expert recipe. The apples-to-apples L3 claim is:
> **per layer, 10 captured island-recipes → 2 fused recipes (+1 collective)**, a **5×
> reduction in `synLaunch` per layer**, on top of the chain's fence-deletion. The
> single-stream tok/s consequence is NOT claimed here (it is the on-card W4.3 measurement —
> the project's standing rule: do not declare the speed win until measured,
> DESIGN §3.1). What is claimed card-free is the **dispatch-count reduction**, which is
> the quantity Axis B exists to move.

**Why 2 and not 1:** the collective is an irreducible boundary (we keep HCCL on the
bridge). One layer **cannot** be one recipe while the TP all-reduce sits inside it. The
floor for a TP=8 MoE layer with a bridge collective is **2 recipes + 1 collective** — and
this design hits the floor. (A single-recipe layer is only possible at TP=1 or with a
raw-CS on-device collective — the csengine over-reach the project explicitly declined,
DESIGN §1.L3.)

---

## 4. On-card build steps queued (what the next on-card agent runs)

These are *queued*, not run (card-free task). They extend the proven build/capture/chain
pipeline; each is byte-exact gated (the standing rule). They do **not** modify
`route2_chain*`, `capture_*.py`, or `mla_decode*` — they add new fused-recipe backends +
new captures.

1. **Build R1 (attn-block) backend** — a new `mla_attn_block_backend_shared.h` that
   *reuses* `MlaDecodeBase::emit_attn_chain` verbatim and prepends norm+qkv_a+q_b nodes /
   appends o_proj. Eager + lazy `.so` (the two-image discipline). **Gate:** CPU fp32 oracle
   (extend `mla_decode_oracle.py`'s chain to include the projections + norms) relNorm
   < 1e-2; then on-card vs the live MLA-attn block.
2. **Build R2 (moe-block) backend** — a new `moe_block_backend_shared.h` that emits the
   `moe_route_fold` node-plan + the monolithic (R2-mono) or routed (R2-routed) expert chain
   + shared MLP, ONE `AddNode`. **Gate:** route relNorm < 1e-2 (already passes card-free in
   `moe_route_fold._self_validate`) × the expert recipe's existing on-card validation;
   composed relNorm < 1e-2 vs stock `select_experts`+`mixture_of_experts`.
3. **Capture R1 + R2 as two islands** (new `cap_attn_block/`, `cap_moe_block/` via *new*
   capture helpers modeled on `capture_*.py` — NOT edits to them). Confirm each is **ONE**
   recipe via `_inspect_recipes.py` (one `.recipe`, the expected launch-tensor set).
4. **Recipe-count measurement (the decisive card-free→on-card bridge):** count `synLaunch`
   per layer for `[R1, allreduce, R2]` vs the current `[norm,MLA,norm,MoE,...]` chain using
   the chain harness's own `launches=` counter (`route2_chain.c:555`, `libsynfence.so`
   `MULTI_CHAIN_P1`). **Gate:** the fused layer reports **2 `synLaunch` (+ the collective)**
   vs the chain's ~10 — the projection in §3 confirmed on silicon.
5. **Chain the two fused recipes behind one fence** (hand off to the Axis-A agent's
   `route2_chain_multi` with `cap_attn_block cap_moe_block --order "0 1"`): proves R1+R2
   ride the proven single-fence path AND are 2 dispatches, not 10. **Gate:** P1 = 1 fence,
   `launches = 2`, byte-exact final == serial control.
6. **(stretch) Collapse the collective into the chain** as `[R1] [allreduce] [R2]` with the
   HCCL op between the two recipes on the stream — measure the layer step + the per-forward
   dispatch total. **Gate:** byte-exact TP=8; then W4.3-style single-stream tok/s (the
   measured number, not projected).

**Dependency order:** R1 and R2 build in parallel (different kernels, different agents,
like Phases 1/2 in DESIGN §2). Step 4 (the count) is the card-free claim's on-card
confirmation and gates 5/6. R2-mono ships before R2-routed (the bs>1 / graph-internal-index
hard item, §3.3 in the DESIGN).

---

## 5. What this design is NOT, and the residual unknowns (honest scope)

- **Not a new chain harness.** It composes islands into fewer recipes; the *chaining* of
  whatever recipes remain stays the Axis-A agent's `route2_chain*`. R1+R2 are designed to
  be chained by the existing harness (Step 5).
- **Not a claimed speedup.** The card-free deliverable is the **dispatch-count reduction
  (10→2 per layer, ~5×)**. The tok/s consequence is the on-card W4.3 measurement — the
  project has been burned by modeled-not-measured speed claims (DESIGN §3.1); this design
  states only the count, which is what is provable off-card.
- **Residual unknown 1 — SRAM spill on the fat R1 (§2.3).** The GC may spill the ~30-node
  R1 chain's largest tile (the gathered-latent SDPA). Worst case: R1 keeps the
  dispatch-count win but loses SRAM on one edge — strictly ≥ the chain, measured at gate 1.
- **Residual unknown 2 — graph-internal route index (R2-routed, §2.2).** Feeding
  `topk_ids` from internal nodes into the expert gather at bucket-static width is the new
  fusion; R2-mono (dense `[E,T,1]`, no index) is the de-risked default if it resists.
- **Residual unknown 3 — SIF-less shape robustness of the *fat* recipes.** R1/R2 are
  SIF-less custom recipes ⇒ the `shape_contract.py` discipline (static widths, pow2-kk,
  registered warmup buckets) applies to them too; the contract already covers the MoE
  `top_k`/`n_routed_experts` dims and the DSA key-pads. The fused recipes add no *new*
  data-dependent shape (the route's top_k is fixed; the MLA's S is the same padded context)
  — so the existing contract covers them, asserted at warmup (gate per §4.4).

The control + generality wins are **not** unknowns: R1/R2 are config-parameterized (every
dim from `ExecConfig`/shape, exactly like the kernels they fuse), so the *same* two fused
recipes cover DeepSeek-V3 / Kimi-K2.7 / GLM-5.2 (one `DeepseekV2DecoderLayer` family) and
Qwen3-MoE swaps R1's MLA for GQA + R2's sigmoid route for softmax — the composition is
identical (DESIGN §5).
