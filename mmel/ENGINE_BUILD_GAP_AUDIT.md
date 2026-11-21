# ENGINE BUILD GAP AUDIT — does the MMEL/csengine capture-replay handle a LIVE GLM-5.2 decode?

**Scope:** CPU-only, card-free architectural review. No Gaudi card acquired, no vLLM serve, no
`--device`. All claims cited to source files (absolute paths + line numbers). Date 2026-06-22.

**The question asked:** "Did we miss anything fundamental in the engine build?" The engine's
correctness was proven ONLY on STAGED inputs at FIXED shapes (the standalone C harness, byte-exact
vs a serial control replaying the SAME recorded inputs), yet it keeps failing to engage the LIVE
serve. **Hypothesis to confirm/refute:** the capture-replay handles the shape-STATIC islands (norms,
q/kv/o projections, MoE) but NOT the context-DYNAMIC attention (MLA + DSA), because the paged KV
context GROWS each decode step and vLLM BUCKETS it → attention needs a different recipe per
context-bucket + switching, which a single captured recipe cannot do.

---

## VERDICT (one line)

**HYPOTHESIS CONFIRMED, and it is stronger than stated.** The MLA+DSA attention recipe is
context-length-dependent and is already bucketed/recipe-switched in the live stack; the engine's
attention island is captured at a single FROZEN context (`S=128`, one block, a fixed flat KV cache +
a fixed 1-block block table, **and with no DSA indexer at all**), bound ONCE at warmup and replayed
unchanged. A single captured attention recipe physically cannot replay across a growing decode. This
is precisely why the build itself marks every attention branch edge "STAGED, not live-fed," and why
S2/S3 is explicitly **NOT** byte-exact vs the live `layer.forward`. The correct pivot is **chain the
shape-static islands device-side and keep the context-dynamic attention on the stock bucketed path**;
the recoverable per-layer launch/fence overhead lives overwhelmingly in the static islands, so this
captures ~all of the structural win while removing the unsound attention-capture surface.

---

## 1. WHAT THE BUILD ACTUALLY CAPTURES, AND AT WHAT CONTEXT/SHAPE

The chain is 7 islands in GLM-5.2 decode-layer order (`mmel_chain_layer.py:289-297`,
`_LAYER_CHAIN`):

```
input_norm(cap_norm) → q_proj(cap_qproj) → kv_proj(cap_kvproj) → mla(cap_mla_paged)
                     → o_proj(cap_oproj) → post_norm(cap_norm) → moe(cap_routed)
```

Each island is a bridge-compiled Synapse recipe + its captured input `.bin`s, replayed via
`mmel_l6_chain.RawCsIslandReplay` (the S1 ctypes `synLaunch` surface). Captured geometry, read
directly from the manifests:

| island | dir | captured geometry (from manifest header) | feed in the chain |
|---|---|---|---|
| input_norm | `cap_norm` | `M=1 H=6144` RMSNorm, in0=12288 B | **LAYER_INPUT** (live hidden) |
| q_proj | `cap_qproj` | `M=1 in=2048 out=16384` linear (q_b_proj) | **STAGED** |
| kv_proj | `cap_kvproj` | `M=1 in=512 out=28672` linear (kv_b_proj) | **STAGED** |
| **mla** | **`cap_mla_paged`** | **`N=64 P=192 R=64 L=512 V=256 B=1 S=128`** | **STAGED** |
| o_proj | `cap_oproj` | `M=1 in=16384 out=6144` linear | **LIVE** (spine) |
| post_norm | `cap_norm` | (same recipe as input_norm) | **LIVE** (spine) |
| moe | `cap_routed` | `M=1 H=6144 I=2048 top_k=8 n_routed=8` int4 | **LIVE** (spine, tail) |

The feed plan is derived from captured byte sizes by `LayerChainPlan.resolve()`
(`mmel_chain_layer.py:529-555`): an edge is **LIVE** iff `in0_bytes == prev_OUT_bytes`, else
**STAGED**. The result, asserted in the self-test (`_e3_resolve_chain_plan`, lines 910-932) and
independently recomputed in `CSENGINE_S2S3_BUILD.md:63-72`:

```
norm→q_proj  : 12288 → 4096   STAGED (branch)
q_proj→kv_proj: 32768 → 1024   STAGED (branch)
kv_proj→MLA  : 57344 → 24576  STAGED (branch)
MLA→o_proj   : 32768 → 32768  LIVE   (spine)
o_proj→norm  : 12288 → 12288  LIVE   (spine)
norm→MoE     : 12288 → 12288  LIVE   (spine)
```

**Only the linear spine `MLA → o_proj → post_norm → MoE` is fed live; the entire pre-attention
branch `norm → q/kv → MLA` is STAGED** — i.e. q_proj, kv_proj, and MLA replay their OWN captured
`.bin` inputs, NOT this step's live values (`mmel_chain_layer.py:685-692, 744-745`; warmup uploads
each STAGED island's captured `in"0"` to a resident buffer once; `run()` binds `rt.staged_in0`).

**The single per-step live input is `hidden_states` into `input_norm`'s in0 only** (12288 B == [1,6144]
bf16; `mmel_chain_layer.py:716-746`). `run_decoder_layer_via_chain_replay(layer, hidden_states)`
(line 835) does not even receive `positions`, `block_table`, `seq_len`, or KV metadata — its
signature is `(layer, hidden_states)`.

### 1.1 The MLA island is FROZEN context, by the build's own admission

`cap_mla_paged/manifest.txt` (the attention island's launch-tensor contract):

```
# island=mla quant=bf16 op=mla_decode_paged interleave=1
# N=64 P=192 R=64 L=512 V=256 B=1 S=128  fused MLA-decode attention island (out [B,N*V]=1x16384 bf16)
11  32768      OUT
0   24576      IN_FILE   (the fed q_nope edge — STAGED)
...
2   442368     IN_FILE
3   4          IN_FILE   <- block_table: 4 bytes = ONE int32 = ONE block
4   12582912   IN_FILE   <- flat paged KV cache (12.5 MB), captured ONCE
5   16777216   IN_FILE   <- 16 MB static tensor, captured ONCE
...
```

Per the chain's `static_in_names` rule (`mmel_chain_layer.py:411-416`), every IN except tensor `0`
is a **static weight bound once at warmup and never updated per step**. So tensors `3` (block table)
and `4`/`5` (the paged KV cache) are FROZEN at their capture-time values. The capture script's own
docstring (`capture_mla_island.py:30-49`) states the scope plainly:

> "the op consumes the per-query latent KV **ALREADY gathered** from the paged cache (latent_kv
> [B,S,L+R]); the paged BLOCK-GATHER (index_select on the flat cache by block_list) is the ONE
> remaining node before this op fully replaces `forward_mqa`."

and:

> "**`S=128` (one paged block of gathered context)** … A FED chain through MLA would also need the
> q/kv-projection + o_proj matmul islands … the chain proves the fence-deletion mechanism is
> type-agnostic."

i.e. the MLA island was captured at **exactly one 128-token block of context**, replayed at "the
INDEPENDENT shape" against "its own bridge out_ref" — never fed the live, growing KV. The C harness
that produced the "STEP-4 full layer" proof stages MLA for the same reason (`route2_chain_multi.c`:
the `kv_proj→MLA` edge is a size-mismatch branch → `g_step_feed[c]=0`; line 765 "a STAGED step reads
its own captured input"; lines 880-893 the "FULL decode layer" gate only requires `>=1 norm + >=1
mla + >=1 routed` *present*, not fed).

### 1.2 The DSA sparse path is NOT in the captured chain at all

`cap_mla_paged` is a plain dense `mla_decode_paged` recipe. There is **no indexer, no
`topk_indices`, no `sparse_attn`** in any of the 7 islands (grep of `capture_mla_island.py` /
`cap_mla_paged/manifest.txt` for indexer/sparse/dsa → nothing but a comment). But GLM-5.2 IS a DSA
model (`glm_moe_dsa`): the live attention is **sparse**, gated by an indexer that scores and selects
top-`index_topk=2048` keys over the context every step. The live model carries an `Indexer`
(`$HOME/AI/dsa_src/vllm_core_deepseek_v2.py:603`), a separate `DeepseekV32IndexerCache`
(line 574), a `SparseAttnIndexer` op (lines 74-75, 665), a `topk_indices_buffer` (line 649), and
`max_total_seq_len = get_max_prefill_buffer_size(...)` (line 664). **None of this exists in the
captured recipe.** The chain's captured MLA is the *dense control*, not the live DSA computation —
so even setting aside context-growth, the staged MLA island is not the operation the live serve runs.

---

## 2. THE DYNAMIC-ATTENTION QUESTION (the core) — CONFIRMED with cited code

**Does the attention recipe DEPEND on the context length / block_list / bucket? Yes, unambiguously,
on three independent axes.**

### (a) The paged KV read is data-dependent on the growing block table
`RUN_CHAIN.md:99-104` (the build's own analysis of why MLA was hard):

> "MLA decode (`HPUMLAImpl.forward_mqa`) … calls `HPUPagedAttention.forward_decode` — Python over
> `bmm`+`softmax`+paged-cache `index_select` keyed by `block_list`/`block_mapping`/`attn_bias`
> (**data-dependent paged gather, needs live KV metadata, graph-breaks**)."

The number of blocks in `block_list` grows by one roughly every `block_size` tokens; the gather
reads a different slice of the flat cache each step. The captured island freezes this to a 1-block,
S=128 snapshot (§1.1).

### (b) The DSA indexer + sparse-attn key axes are SEQ-LEN-BUCKETED and recipe-switched
This is the decisive evidence — the live stack already maintains a *family* of attention recipes
keyed on context length and switches between them. `GENERALITY.md:156-173` (the DSA shape-contract):

> "the harness drives the warmup grid `{1, 2, 8} × {128, 1024, 1900, 2000, 4096, 8192}` and resolves
> the `seq < index_topk` band where the indexer and sparse-attn key pads **diverge**:"

| seq_len | indexer `key_pad_len` (round_up→pow2) | `topk_width` (kk) | sparse `sparse_kv_pad` (round_up only) |
|---|---|---|---|
| 1900 | **2048** | 2048 | **1920** |
| 2000 | 2048 | 2048 | 2048 |
| 4096 | 4096 | 2048 | 4096 |

> "The `ShapeContract.recipe_key` includes **both** axes, so seq=1900 and seq=2000 … get **distinct
> recipes** — the exact `[SHAPE AGNOSTIC]` / synStatus-26 crash class the contract exists to kill.
> The off-grid probe (seq=1234) is **refused** at the gate for DSA families (`off_grid_raises=True`)."

So: (1) different context lengths route to different padded key geometries → **different compiled
recipes**; (2) an off-grid context is *refused* — a single recipe is known to be invalid off its
captured bucket. This is the literal statement that **a single captured attention recipe cannot
cover a growing decode**; the live serve switches recipes at each bucket boundary. The standing risk
is named verbatim in `L6_BUILD_PLAN.md:323`: "**DSA mixed-shape `synStatus 26` / `[SHAPE AGNOSTIC]`
at a bucket boundary** … HIGH (could block B3.2)."

### (c) The indexer K-cache GROWS with context and is full-scanned every step
`FP8_KV_DESIGN.md:175-178`: "The DSA indexer K-cache (128-wide, 21 full layers). **Full-scanned
every step** … only keeps `index_topk=2048` keys live" (line 278). The indexer's selected indices
are a function of the (growing) scored context; `Indexer.forward`
(`dsa_src/vllm_core_deepseek_v2.py:700-743`) builds `q_pe/k_pe` with **`rotary_emb(positions, …)`**
(per-step position-dependent) and returns `self.indexer_op(hidden_states, q_fp8, k, weights)`, which
inserts into the K-cache and selects top-k over all past tokens. A warmup-bound, frozen recipe
cannot reproduce this.

**Conclusion:** the hypothesis is confirmed at the most precise level the project has — the
`ShapeContract.recipe_key` table is direct proof that attention is per-bucket recipe-switched, and
the `cap_mla_paged` capture is a single frozen snapshot at one sub-bucket (S=128, dense, no indexer).
THAT is why the build marks the branch edges STAGED: not a temporary convenience, but because the
attention math is not a fixed-shape island. The honest build docs already concede the corollary
(`CSENGINE_S2S3_BUILD.md:132-139`): S2/S3 "is **NOT** byte-exact vs the LIVE stock `layer.forward`
end-to-end, because the pre-attention branch is STAGED."

### 2.1 Independent corroboration from the LIVE in-image code (not the mmel docs)

A separate card-free trace of the deployed `vllm_gaudi` + `hpu-dsa-ext` sources (the code that
actually runs in `vllm-gaudi:next` / `glm52-dsa.env`, extracted under `$HOME/AI/_src/` and
`$HOME/AI/hpu-dsa-ext/`) confirms every point from the live execution side:

- **Context-length → bucket → different recipe (the runner level):** each decode step the runner
  recomputes the block buffers and selects a bucket keyed on the number of blocks
  (`hpu_model_runner.py:2261-2299`: `block_bucket_size =
  bucketing_manager.find_decode_bucket(batch_size, actual_blocks_needed)[2]`, then
  `block_list = padding_fn(block_list, _PAD_BLOCK_ID)` pads to that bucket).
  `find_decode_bucket` (`extension/bucketing/common.py:310-334`) keys on `(batch_size, 1, num_blocks)`
  where `num_blocks` is the current context in blocks. **As context grows, `num_blocks` crosses a
  threshold → a different padded `block_list` length → a different compiled graph/recipe.** This is
  the live-stack mechanism behind the `ShapeContract.recipe_key` table above.
- **The paged latent KV cache + block table are PER-STEP inputs to the decode kernel:**
  `oot_mla.py:143` → `forward_mqa(...)` → `hpu_attn.py:320-335` passes
  `block_list=attn_metadata.block_list, block_mapping=..., block_groups=...` →
  `flat_pa_mla` (`extension/ops.py:157-206`) gathers `key` from the paged cache by `block_list`
  (`key = keys_fetch_func(key_cache.unflatten(0,(-1,block_size)), block_list)`). `block_list` is read
  fresh from `attn_metadata` each call. **Binding the cache + block table once at warmup replays a
  frozen context** — provably wrong.
- **Two per-step KV WRITES, both before attention, both keyed on the live `slot_mapping`:**
  (1) MLA latent write `oot_mla.py:135-137` `latent_cache_k(latent_vec_k, kv_cache[0], slot_mapping)`
  (an `index_copy_` at the current slot); (2) the DSA indexer K-cache write
  `IndexerKCache.insert(k, slot_mapping)` → `self.key.index_copy_(0, slots, k)`
  (`indexer_cache_hpu.py:385-403`, called each forward at `hpu_indexer_op_forward.py:223`). Both are
  in the model/impl forward, NOT inside the attention matmul op — exactly the per-step writes the
  captured chain has no node for.
- **The DSA indexer is context-dependent including its very existence:** the sparse path fires only
  when `max_seq_len > index_topk` (`hpu_indexer_op_forward.py:71-74` `indexer_fires`); for
  `ctx ≤ index_topk` it runs dense. The selected `topk_indices` are absolute positions in
  `[0, seq_len_r)` with a causal post-filter on `abs_pos[t]` (`hpu_indexer_op_forward.py:151-157`);
  `seq_lens` is "total context length per request (incl. current)"
  (`indexer_metadata_hpu.py:113-116`). The selection reads the indexer K-cache gathered over the
  **growing** context (`indexer_cache_hpu.py:406-418` `gather_blocks(block_list)`).
- **The decisive in-tree smoking gun:** `hpu-dsa-ext` ships `glm_mla_decode_cache_fix`
  (`hpu_dsa_ext/__init__.py:131-142`) **specifically because under lazy HPU-graph capture the
  per-step `slot_mapping` index loses liveness on replay and writes the captured slot.** The exact
  capture-replay-freezes-the-live-context hazard this audit identifies is already documented and
  patched in the live stack — independent confirmation that a once-bound attention recipe is wrong.

---

## 3. THE OTHER LIVE-DECODE GAPS the staged/fixed proof skipped

For each, the status in the *current* build (S2/S3, `MMEL_CHAIN_LAYER=1`):

| # | live-decode requirement | handled / staged / missing | evidence |
|---|---|---|---|
| (a) | **Per-step KV-cache WRITE** (the new token's K/V appended each step) | **MISSING** | The live KV write happens *inside* `self.self_attn(...)` — the paged-latent `index_copy` (`SINGLESTREAM_FORWARD_LEVERS.md:208-216`; `dsa_src/...DecoderLayer.forward`). The captured `cap_mla_paged` recipe only *reads* a frozen cache (tensors `3/4/5` static, §1.1); there is no per-step write node, and the DSA indexer K-cache insertion (`Indexer.forward → indexer_op`, "k quant is fused with cache insertion", `vllm_core_deepseek_v2.py:728`) is absent. A chain that wrote nothing would corrupt the history for every future token. Named as HIGH risk "G1 live-fed re-capture" (`L6_BUILD_PLAN.md:324`). |
| (b) | **Growing RoPE / position offset** each step | **MISSING** (staged) | `run()` ignores `positions` entirely (`mmel_chain_layer.py:716`, signature `run(hidden_states)`; entry `run_decoder_layer_via_chain_replay(layer, hidden_states)`, line 835). Live RoPE is applied inside attention/indexer with the current `positions` (`Indexer.forward: rotary_emb(positions, q_pe, k_pe)`, `vllm_core_deepseek_v2.py:719`). The captured MLA's RoPE is baked at the captured position. |
| (c) | **embed-in / final-norm / lm_head / sample-out hand-off** | **CORRECTLY OUTSIDE the chain** | The seam swaps only each `DeepseekV2DecoderLayer.forward` (`mmel_l6_exec.py:43-58, 277`, signature `positions, hidden_states, residual → hidden_states, residual`, per-layer via `apply_model_specific_patches`). Embedding, the model's final RMSNorm, lm_head, and the sampler are not in scope — the chain replaces the 78 layer bodies only and returns `(hidden, residual)` like stock. This boundary is sound. |
| (d) | **DSA sparse indexer state across steps** | **MISSING** | No indexer in the captured chain (§1.2). The live indexer maintains a per-layer growing K-cache + reused `topk_indices_buffer` on shared layers (IndexShare cadence; `L6_BUILD_PLAN.md:171-172`). The 21 "full" indexer layers each carry their own index-K cache (`FP8_KV_DESIGN.md:56,175`). |
| (e) | **bs>1 / spec-decode (MTP verify) interaction** | **MISSING / out of scope** | The chain is hard-gated to the M=1 single-stream decode bucket: `chain_layer_covers()` returns True only when the live hidden byte size == the captured 12288 B ([1,6144]) and False for [128,6144] prefill, [4,6144], etc. (`mmel_chain_layer.py:369-383`; `_e10`, lines 1100-1138). Any bs>1 or MTP-tree-shaped forward flows through the stock/G1 path. The MoE island itself is known-broken at bs>1 (memory: routed-K fused op dead at bs>1). So spec-decode/concurrency are explicitly delegated, not handled by the chain. |

The one thing the staged proof got right is (c): the layer-boundary cut (embed/lm_head/sampler
outside) is correct. (a), (b), (d) are all bound up with the same context-dynamic-attention problem;
(e) is consciously delegated.

---

## 4. THE DESIGN VERDICT — chain-static-only vs capture-attention-per-bucket

### 4.1 Quantify the recoverable overhead: static islands vs attention

The engine's win is the **host-fence / launch COUNT collapse**, not a compute change. Stock
single-stream issues ~**135 host-fenced recipe submissions per forward**
(`glm52-single-stream-rootcause`, cited `RUN_CHAIN.md:160-161, 211`); the chain collapses a layer to
**1 `synStreamSynchronize`** (`RUN_CHAIN.md:304`, interposer `synStreamSynchronize=1, launches=7`).
The build's own measurements show the per-layer chained step is **launch/HBM-read-bound once the
fences are gone, NOT fence-bound** (`RUN_CHAIN.md:200-201`), and the recoverable structure is the
per-layer host-issue + queue-refill between dispatches.

Per-layer chained cost breakdown (`RUN_CHAIN.md:154-159, 328, 352`):
- Full FED layer chained: **0.788 ms** (7 islands, 1 fence) → ×78 ≈ 61.5 ms ≈ 16.3 tok/s lower bound.
- The **MoE island dominates at ~0.52 ms**; the **two norms ~0.06 ms each**; o_proj alone is a
  192 MB-weight GEMM; q/kv projections are GEMMs. The MLA island is the remainder.
- The standalone all-island compute (1 fence) is **0.70 ms** and is already **~28% of peak HBM BW**,
  i.e. read-bound (`RUN_CHAIN.md:328, 337-338`).

**Where the recoverable launch/fence overhead lives:** of the ~135 stock submissions/forward, the
overwhelming majority are the **MoE intra-expert loop + the q/kv/o projection dispatches + the two
norms** — the *static* islands. The build states the MoE block alone is issued as multiple bridge
`ExecuteCachedGraph` launches + the intra-MoE loop, "each with its own host fence(s)"
(`RUN_CHAIN.md:159-160`; `mmel_moe_island.py:53-55`). The attention path is a *single* fused
`mla_decode` dispatch in the bridge today (it is "one recipe" once captured;
`capture_mla_island.py:18-22`) — so attention contributes **~1 of the ~135 host fences per layer**,
while the static islands (MoE loop + 3 projections + 2 norms) contribute the rest.

**Quantified split (from the build's own per-layer numbers):** the static islands
(norm×2 + q/kv/o proj + MoE) are ~6 of the 7 islands' time and the dominant share of the per-layer
dispatch count; the attention island is ~1 dispatch and a minority of compute. **Chaining the static
islands recovers essentially all of the fence-count collapse (135 → a small number/layer); leaving
attention on the stock bucketed path costs ~1 dispatch/layer back — a small fraction of the win.**

### 4.2 Is per-bucket attention capture feasible + worth it?

**Feasible but high-cost and fragile, and it is NOT what makes the speed.**
- The build already scoped it: B1.1 "Re-capture the layer islands **with the live decode tensor
  contract** (per-step latent KV write + paged block table … live positions/residual) … bind to the
  live shapes **per warmup bucket**" (`L6_BUILD_PLAN.md:159-164`) — i.e. one captured attention
  recipe *per* `(M, seq-bucket)` cell of the `{1,2,8} × {128,1024,1900,2000,4096,8192}` grid, plus
  the DSA indexer's diverging key-pad sub-buckets (seq=1900 vs 2000 are distinct, §2b). That is a
  large recipe matrix, each needing its own static KV-cache/block-table binding refreshed per step
  (defeating the "bound once at warmup" model — the cache and block table are exactly the things that
  change every step), plus per-step KV-write nodes, plus the indexer's growing K-cache.
- It re-introduces the named HIGH risks (G4 synStatus-26 at bucket boundaries, G1 live re-capture) as
  *load-bearing* rather than deferred.
- Per §4.1, it buys back only ~1 dispatch/layer of fence collapse — the attention is already a single
  fused dispatch in the stock path.

**Conclusion: per-bucket attention capture is not worth it as the primary path.** It is the unsound
surface that is blocking live engagement, for a small slice of the win.

### 4.3 Recommended pivot

**Chain the shape-static islands device-side; keep the context-dynamic attention (MLA + DSA) on the
stock bucketed path.** Concretely, restructure the layer chain into two device-resident static
sub-chains around a stock attention call:

```
  [ input_norm → q_proj → kv_a/kv_b proj ]   (static sub-chain A, 1 fence)
        → STOCK attention call (MLA + DSA indexer + paged read + per-step KV write,
          on vLLM's own bucketed recipe — correct, bucket-switching, KV-coherent)
  → [ o_proj → post_norm → MoE ]             (static sub-chain B, 1 fence; B tail = layer OUT)
```

This is sound because every island in A and B is genuinely fixed-shape at M=1 (norm 12288,
projections fixed in/out, MoE 12288) and *independent of context length* — they replay byte-exact
from a single capture, exactly as the C-harness proved. Attention stays where it is correct. The
fence count collapses from ~135/forward to ~2 static-chain fences + 1 stock-attention dispatch per
layer (≈3/layer) — capturing ~all of the structural launch-overhead win without the per-bucket
attention recipe matrix, the frozen KV cache, or the missing KV write.

Note the spine edges change: in the current 7-island chain the LIVE spine is `MLA→o_proj→norm→MoE`.
Under this pivot, sub-chain B's live input is the **stock attention output** (`[1,16384]` → o_proj
in0 32768 B — a size match, so o_proj is still LIVE-fed from the stock attn result), and sub-chain A
is fed the live `hidden_states` into `input_norm` (as today). The branch q_nope/q_pe split + RoPE
that the chain cannot thread is simply handled by the stock attention call, which already does it
correctly per bucket.

### 4.4 Concrete next build step

1. **Split `DecoderLayerChainReplay` into two static sub-chains** (`mmel_chain_layer.py`): chain-A =
   `[input_norm, q_proj, kv_proj]`, chain-B = `[o_proj, post_norm, moe]`, each its own
   `warmup_once()`/`run()` with its own single `synStreamSynchronize`. Drop `cap_mla_paged` from the
   device chain entirely.
2. **Seam wires three calls per layer** (`mmel_l6_exec._mmel_decoder_forward`): `h1 = chainA.run(h)`
   → `attn_out = layer.self_attn(positions, h1_split, …)` (the STOCK attention, including DSA, paged
   read, and the in-attention KV write — untouched, correct, bucketed) → `out = chainB.run(attn_out)`.
   Keep the M=1 coverage gate; bs>1 / prefill / MTP delegate to stock as today.
   - Caveat to resolve in this step: chain-A currently emits q_proj/kv_proj OUTs in the captured
     branch layout; verify the stock `self_attn` can be entered post-projection (or move the
     A/B split to `[input_norm]` and `[o_proj, post_norm, moe]` only, leaving the projections inside
     the stock attention call — strictly fewer static islands but still collapses the MoE+norm loop,
     which is the dominant dispatch count). The MoE+norm sub-chain B is the highest-value, lowest-risk
     piece and should land first.
3. **Re-gate**: G-warm (both sub-chains warm on all 8 ranks), G-byte (each static sub-chain
   byte-exact vs its serial control — unchanged C-harness arbiter, since these islands are exactly
   the proven fixed-shape ones), G-count (strace: ~135 → ~3/layer), B4.2 tok/s vs 68.8 ms. This A/B
   is now *honest end-to-end*: with stock attention in the loop, ARM_CHAIN can be byte-compared to
   stock `layer.forward` directly (the thing S2/S3 explicitly could not do).
4. Only after that engages clean, layer the async pipeline (S4) over the static sub-chains.

---

## 5. SUMMARY TABLE — live-decode requirement vs build status

| live GLM-5.2 decode requirement | current build (MMEL_CHAIN_LAYER=1) |
|---|---|
| norm / q,kv,o projections / MoE (fixed-shape at M=1) | **HANDLED** device-resident, byte-exact vs serial control |
| MLA attention math | **STAGED** — replays a frozen S=128, dense, captured snapshot |
| context-length / bucket dependence of attention | **NOT HANDLED** — single frozen recipe; live stack is per-bucket recipe-switched (`ShapeContract.recipe_key`) |
| DSA sparse indexer (scoring, top-k select) | **MISSING** — not in the captured chain at all |
| per-step paged KV read on the growing block_list | **STAGED** — frozen 1-block table + frozen flat cache |
| per-step KV-cache WRITE (new token K/V) | **MISSING** — captured recipe only reads a frozen cache |
| per-step RoPE / position offset | **STAGED** — `positions` not threaded into the chain |
| DSA indexer K-cache state across steps | **MISSING** |
| embed-in / final-norm / lm_head / sampler | **CORRECTLY OUTSIDE** the chain (per-layer seam) |
| bs>1 / MTP spec-decode verify | **DELEGATED** to stock (M=1 coverage gate) |

**The build did not miss this silently — it is honestly scoped (`CSENGINE_S2S3_BUILD.md:132-139`,
`L6_BUILD_PLAN.md:323-324`, `capture_mla_island.py:30-49`).** What is fundamental is that the
deferred "S3-FULL / B1.1 live re-capture" path — making the attention a live-fed captured recipe — is
**not just unbuilt, it is the wrong target**: attention is context-dynamic and per-bucket
recipe-switched, so it cannot be a single captured island and should stay on the stock bucketed path.
The engine's real value (fence-count collapse, control, concurrency amortization) is in the
shape-static islands, which the chain already proves. **Pivot to chain-static-only; do not pursue
per-bucket attention capture.**
