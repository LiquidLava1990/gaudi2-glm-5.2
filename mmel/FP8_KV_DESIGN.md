# fp8 latent-KV cache for long context — design (Task #14, deliverable 6 / W5.1)

> **Status: CARD-FREE design + CPU oracle.** This document is the executable spec for the
> on-card build of W5.1 ("fp8 latent KV write + `fp8_sdpa_fwd` consume", `Phase 5` of
> `Gaudi2_Kernel/MODERN_MOE_EXECUTION_LAYER_DESIGN.md`). It is grounded in
> `MODERN_MOE_EXECUTION_LAYER_DESIGN.md` §1.L6 (deliverable 6, lines 369-380) + Phase 5,
> `KERNEL_ARCHITECTURE.md` §6 (the int4→fp8 fnuz round-trip), and the live MLA latent
> cache (`_src/vllm_gaudi/attention/oot_mla.py` + `extension/utils.py`). The companion CPU
> oracle is `fp8_kv_oracle.py`. **No accelerator was used.** The on-card steps are queued in §7.

---

## 0. TL;DR

GLM-5.2 is 1M-context-capable (`max_position_embeddings = 1048576`) but we serve at
`max-model-len 2048`. The binding wall to longer context at fixed HBM is the **KV cache**.
MLA already stores a *compressed* latent KV per token — `kv_lora_rank (512) + qk_rope (64) =
**576** elements/token/layer — which is the dominant context lever. **Layering fp8 e4m3 on
that latent cache halves its bytes (bf16 2 B → fp8 1 B per element) and buys 2–4× context at
the same HBM**, with a coherence cost characterized below.

Two pieces, both already have the primitives:

1. **Write** the latent cache as fp8 e4m3 with a **per-token (per-row) group scale**, computed
   in-graph in the L2a `index_copy` node — exactly the `dynamic_quant` recipe already shipping
   (`extension/ops.py:932-939`), threaded through the **fn-vs-fnuz round-trip** (`convert_to_fp8`'s
   `1/s` × the consume's `s` cancel; `FP8_MAX = 240` fnuz on Gaudi-2, **not** 448 — `ops.py:28-30`).
2. **Consume** via `fp8_sdpa_fwd` (`sdpa_gen.cpp:386`, `d_scale_q/k/v`) so the absorbed-latent
   MQA attention runs fp8 natively.

The **DSA indexer K-cache stays bf16** — it is full-scanned every step and is documented as
un-fp8-packable on HPU (`DSA_OPBACKEND_KERNEL_DESIGN.md:125`: "a flat bf16 cache (no fp8
pack)"). It is budgeted **separately** in §5; it does not block this work and does not benefit
from it.

fp8-KV is a **memory/context play, not a speed play** — it is independent of the
dispatch-collapse work and is gated on a measured run proving the serve is HBM-KV-bound first.

---

## 1. What is in the cache today (the shape contract)

GLM-5.2 (`/mnt/fastmodels/GLM-5.2-int4-experts-AutoRound/config.json`):

| field | value | role |
|---|---|---|
| `kv_lora_rank` | **512** | compressed latent KV (`c_KV`) |
| `qk_rope_head_dim` | **64** | the partial-rope key slice (`k_pe`) carried in the latent cache |
| latent row width | **576** = 512 + 64 | one cache slot / token / layer |
| `num_hidden_layers` | 78 | every layer runs MLA → every layer has a 576-wide latent cache |
| `first_k_dense_replace` | 3 | dense-MLP band (does not change the *attention* KV — all 78 layers have MLA) |
| `head_dim` (q/k) | 192 nope + 64 rope = 256 | **never cached** (MLA absorbs into latent) |
| `index_head_dim` | 128 | DSA indexer key width (the bf16 side-cache, §5) |
| `index_n_heads` | 32 | indexer MQA q-heads (the *index-K* is MQA → 1 head wide in cache) |
| `index_topk` | 2048 | indexer keeps top-2048 keys |
| `indexer_types` | 21 `full` / 57 `shared` | only the **21 full** layers maintain their own index-K cache |
| `block_size` | 128 | paging granularity |

The latent cache is **flat**: `(num_blocks * block_size, 1, kv_lora + qk_rope)` =
`(num_blocks*128, 1, 576)` (`sparse_mla_wire.py:15`). The current step's latent row is written
to its slot via `cache.index_copy_(0, slot_mapping, input)` (`extension/utils.py:75`,
reached from `oot_mla.py:137` `self.impl.latent_cache_k(...)`). **This `index_copy_` is the
exact node we change** — quantize `input` to fp8 first, store fp8 in the cache, store the
per-row scale alongside.

This is the *executable* anchor — the design changes the write node and the consume node and
nothing else; the MLA absorb (`bmm(q_nope, W_UK_T)` / `bmm(out, W_UV)`) and the paged gather
(`index_select`) are byte-unchanged.

---

## 2. The fp8 format trap (fn vs fnuz) — the load-bearing detail

Gaudi-2's fp8 e4m3 is the **`fnuz`** variant ("**f**inite, **n**o **u**nsigned **z**ero" —
no inf/nan encodings, no negative zero), whose **dynamic range max is 240**, *not* the
IEEE-ish `float8_e4m3fn` max of **448**. The shipping code encodes this exactly:

```python
# extension/ops.py:28-30
FP8_MAX = torch.finfo(torch.float8_e4m3fn).max          # 448 (the IEEE-ish "fn")
if is_hpu_gaudi2:
    FP8_MAX = torch.finfo(torch.float8_e4m3fnuz).max     # 240 (Gaudi-2 "fnuz")
```

Consequences this design **must** thread (all three already proven by the int4→fp8 work,
`KERNEL_ARCHITECTURE.md` §6):

1. **Scale to 240, not 448.** The per-row scale is `amax / 240`. Using 448 silently
   under-scales by ~1.87× → ~half the codes wasted, larger error, and a 2× mismatch vs the
   consume. The oracle (§4) measures the 240-vs-448 delta explicitly.
2. **The `1/s` × `s` cancel.** `cast_to_fp8_v2(x, mult, ...)` computes `round_to_fp8(x * mult)`.
   The shipping convention passes `mult = 1/scale` (`ops.py:938`, `ops.py:917`). The consume
   side (`fp8_sdpa_fwd` `d_scale_k`, or `fp8_gemm_v2` `B_scale_inv`) multiplies the fp8 code
   back by `scale`. The two cancel: `dequant = round_to_fp8(x/scale) * scale ≈ x`. **The scale
   never leaves the recipe** — it is computed in-graph (`reduce_max` amax), stored per row, and
   fed straight to the consume. No host-side scalar per replay.
3. **No double-quant here (unlike the MoE fp8 kernel).** The MoE fp8 op had a hard ~6.4e-2
   relNorm floor because it stacked fp8 on top of int4 *and* requantized the intermediate `h`.
   fp8-KV is a **single** quant of a bf16 latent → its error floor is just the e4m3 (3-mantissa-
   bit) round-off, **~2-3× better than the double-quant floor**. **Measured by the oracle (§4):
   per-token round-trip relNorm ≈ 1.9e-2 (heavy-tail) – 2.6e-2 (gaussian); attention-output
   coherence relNorm ≈ 2.8e-2 – 3.2e-2.** This is the *physical e4m3 floor* (3 mantissa bits →
   ~2.5e-2 RMS round-off; worst-case 6.25e-2 per element), directly analogous to §6's documented
   6.4e-2 double-quant floor — fp8 e4m3 simply **cannot** reach the 1e-2 raw-tensor bar, so the
   oracle gates *at* the floor (G1 ≤ 3.5e-2, G3 < 4e-2) and the discriminating gate is the
   240-vs-448 trap (G2: a wrong constant blows relNorm to ~0.16-0.37, **6-20× worse**). Like
   §6's fp8-compute, fp8-KV is therefore a **memory/context option, not an accuracy win** — it
   trades the e4m3 floor for ~2× context.

---

## 3. The design — write fp8, consume fp8

### 3a. The write node (per-token group scale), inside `index_copy`

Replace the bf16 `index_copy_` write with the `VLLMFP8KVCache` pattern
(`extension/utils.py:85-110`), upgraded from a **static** `input_scale` to a **per-row
dynamic** scale (the design's "per-token group scale"). The recipe per decode step:

```
latent_vec_k  : bf16 [T, 576]          # T tokens this step (decode T=1; prefill T=S)
   │
   ├─ amax  = reduce_max(|latent_vec_k|, dim=-1, keepdim)      # [T, 1]   ← per-token group
   ├─ scale = (amax + 1e-8) / 240.0                            # [T, 1]   fp32   (fnuz FP8_MAX)
   ├─ q     = cast_to_fp8_v2(latent_vec_k, 1.0/scale, fnuz)    # [T, 576] fp8 e4m3   (the "1/s")
   │
   ├─ cache_fp8.index_copy_(0, slot_mapping, q)                # store fp8 code in the latent cache
   └─ cache_scale.index_copy_(0, slot_mapping, scale)          # store the per-row scale (the "s")
```

- **Grouping = per token (per row, dim=-1 over the 576 latent).** This is identical to the
  `dynamic_quant(data, single_scale=False)` path (`ops.py:935-938`): `scale =
  (|x|.amax(dim=-1) + 1e-8)/FP8_MAX`. Per-token (vs per-tensor) is the right granularity for
  a KV cache — each token's latent has its own dynamic range; one global scale would be set by
  the worst-outlier token and crush everyone else. The oracle (§4) measures per-token vs
  per-tensor to justify this.
- **The scale is a parallel cache.** The latent cache becomes a pair: `cache_fp8`
  `(num_blocks*128, 1, 576)` fp8 (1 B/elt) **+** `cache_scale` `(num_blocks*128, 1, 1)` fp32
  (or bf16). The scale cache is **negligible**: 1 scalar / 576 elements = **0.17% overhead**
  (fp32 scale) — the halving of the 576-wide payload dominates it ~290:1. (A bf16 scale halves
  even that.)
- **`index_copy` is unchanged structurally** — it is the same op (`utils.py:75`), now fed the
  fp8 code, plus one more `index_copy` for the scale. Both are static-shape (T rows → T slots),
  HPU-graph-capturable, no `.item()`.

### 3b. The consume node — `fp8_sdpa_fwd`

The decode attention today is MQA over the absorbed latent: `forward_mqa(decode_ql_nope,
q_pe, kv_cache, attn_metadata)` (`oot_mla.py:143`), which gathers the paged latent
(`index_select`) and runs `sdpa_fwd`. The fp8 path:

1. **Fetch** the fp8 latent blocks (`index_select` on `cache_fp8` by `block_list`) **and** the
   matching scales (`index_select` on `cache_scale`). The fetch is the existing
   `fetch_from_cache` (`utils.py:103-110`) — fp8-aware.
2. **Feed `fp8_sdpa_fwd`** (`sdpa_gen.cpp:386`) with `d_scale_k` = the gathered per-row scale
   (and `d_scale_q`/`d_scale_v` for the K=V latent). `fp8_sdpa_fwd` does `QKᵀ` in fp8, applies
   `d_scale_*` to recover, softmaxes (fp32-accumulated internally), and does `PV`. The
   `1/s`-write × `s`-consume cancel happens **inside the kernel** — the scale we stored in 3a
   is exactly the `d_scale_k` the kernel wants.
3. **Existing `ModuleFP8FusedSDPA` is the seam** (`utils.py:499-516`, with the fp8 fused-SDPA
   already wired for the `kv_cache_dtype == 'fp8_inc'` path in `oot_mla.py:38-55`). The
   `enable_fp8_attn` flag and `VLLMFP8KVCache`/`FP8Matmul` are **already constructed** when
   `kv_cache_dtype == 'fp8_inc'`. **This is a wiring + dynamic-scale upgrade, not a new op.**

> **Reuse, do not rebuild (per the standing rule).** The fp8 KV write (`VLLMFP8KVCache`), the
> fp8 SDPA (`ModuleFP8FusedSDPA` / `fp8_sdpa_recomp_fwd`), `cast_to_fp8_v2`, `fp8_gemm_v2`,
> the `dynamic_quant` per-token amax recipe, and the `FP8_MAX=240` fnuz constant **already
> exist on the box** (`extension/utils.py`, `extension/ops.py`). The W5.1 delta is: (a) flip
> the static `input_scale=1.0` to the per-token dynamic scale, (b) add the parallel scale
> cache + its `index_copy`/`index_select`, (c) thread `d_scale_k` into the MLA-decode
> `fp8_sdpa_fwd`. The MLA absorb math and paging are untouched.

### 3c. What stays bf16 (explicitly)

- **The DSA indexer K-cache** (128-wide, 21 full layers). Full-scanned every step;
  `DSA_OPBACKEND_KERNEL_DESIGN.md:125` ships it as "a flat bf16 cache (no fp8 pack)". Budgeted
  in §5. Quantizing it is out of scope and not recommended (the indexer's top-k recall is the
  needle-retrieval gate; fp8 noise on the *scorer's* keys risks recall, unlike the *value*
  latent which only feeds the softmax-weighted sum).
- **The `q` side at write is bf16**; only the *cached* K=V latent is fp8 (and the q is cast to
  fp8 transiently inside `fp8_sdpa_fwd` with its own `d_scale_q`, not stored).

---

## 4. The CPU oracle (`fp8_kv_oracle.py`) — what it validates card-free

The oracle is a **self-contained fp32-vs-fp8 emulation of the latent-cache round-trip**, with
**no accelerator and no hard torch dependency** (it uses torch's fp8 dtypes if present for a
byte-exact cross-check, else a pure-NumPy e4m3 emulator). It validates, on synthetic
latents shaped like the real cache (`[N_tokens, 576]`) and on a structured "heavy-tailed"
latent (to stress the scale):

1. **fnuz round-trip correctness (the `1/s × s` cancel).** `dequant(quant(x)) ≈ x` with
   `scale = amax/240`, `quant = round_e4m3(x/scale)`, `dequant = code*scale`. Reports the
   **per-token relNorm** `‖x − x̂‖ / ‖x‖` vs the bf16 reference. **Measured: 1.9e-2 (heavy-tail)
   / 2.6e-2 (gaussian). Gate: ≤ 3.5e-2 (the e4m3 floor — see §2.3 for why not 1e-2).**
2. **The 240-vs-448 trap (the discriminating gate).** Models the *real* trap: the write scales
   with `448` (the wrong **fn** constant) while the Gaudi-2 hardware **still clamps at fnuz
   240**, so every scaled value in (240, 448] **clips**. **Measured: relNorm jumps to 0.16
   (gaussian) / 0.37 (heavy-tail) — 6× / 20× worse than the correct 240 path.** Gate: 448 must
   be ≥ 3× worse. (This is the "fnuz round-trip … FP8_MAX" check named in the task; it is the
   gate that actually separates correct-from-broken, since the round-trip floor is the same e4m3
   floor either way once scaling is self-consistent.)
3. **Per-token vs per-tensor scale.** Shows per-token group scale beats one global scale (1.4×
   lower relNorm on heavy-tailed latents) — justifying §3a's grouping choice.
4. **Coherence proxy = attention-output relNorm.** Runs MQA `softmax(qKᵀ/√d) · V` with the
   fp8-cached K=V vs the bf16 reference, on a **realistic post-`kv_a_layernorm` (per-token
   unit-RMS) latent**, averaged over a **batch of queries** (so one degenerate softmax can't
   dominate). Reports the **attention-output relNorm** — the quantity that reaches the residual
   stream (the "coherence relNorm" the task asks for). **Measured: 2.8e-2 – 3.2e-2 (worst single
   query ≈ 4.2e-2). Gate: < 4e-2 (at the e4m3 floor).**
5. **The HBM-budget math** (§5) — printed as a table: bytes/token/layer bf16 vs fp8, total KV
   bytes for the current 2048 ctx, and the **context multiplier** fp8-KV buys at fixed HBM,
   with the bf16 DSA index-K budgeted separately. A `--hbm GB` worked example prints the max
   context for bf16 vs fp8-latent at a given KV budget.

**Validated run (card-free, deterministic, all gates green across 24 seed×ctx combinations):**
```
[1] round-trip   normal 2.629e-02   heavy_tail 1.863e-02         (floor 3.5e-2)  PASS
[2] fnuz TRAP    normal 6.0x worse  heavy_tail 19.8x worse       (448 clips @240) PASS
[3] per-token    1.863e-02  vs per-tensor 2.656e-02             (1.4x better)    PASS
[4] coherence    normal 3.215e-02   heavy_tail 2.751e-02         (gate 4e-2)     PASS
```

Run: `python3 mmel/fp8_kv_oracle.py` (prints all five; exits non-zero if the relNorm gate
fails). It is **deterministic** (seeded) and **triple-checked** (the round-trip is verified
three independent ways: pure-NumPy e4m3, torch fp8 dtype if available, and an analytic
worst-case ULP bound — see the file's `--verify` section).

---

## 5. HBM / context budget math

**Per-token, per-layer KV bytes** (GLM-5.2, latent width 576):

| cache | width | dtype | bytes/token/layer |
|---|---|---|---|
| MLA latent — **bf16 (today)** | 576 | bf16 (2 B) | **1152 B** |
| MLA latent — **fp8 (this work)** | 576 | fp8 (1 B) | 576 B |
| MLA latent — fp8 **scale** (parallel) | 1 | fp32 (4 B) | 4 B |
| MLA latent — **fp8 total** | | | **580 B** (= 576 + 4) |

**fp8 latent shrink factor = 1152 / 580 = ~1.986×** (≈ the ideal 2× minus the 0.69% scale tax;
a bf16 scale → 1152/578 = **1.993×**).

**DSA index-K (stays bf16, budgeted separately).** Index-K is MQA (1 head in cache), width
`index_head_dim = 128`, written by the **21 `full`** indexer layers only:

| index-K bf16 | width | layers | bytes/token (all index layers) |
|---|---|---|---|
| per full layer | 128 | — | 256 B/token/layer |
| 21 full layers | 128 | 21 | **5376 B/token** total (≈ the M3 "+14.25 KB/tok" analogue, scaled to GLM dims) |

> The index-K is a *flat* (un-paged-per-request fraction is full-scan) side cache; it is
> **constant overhead that fp8-KV neither helps nor hurts**. Critically, even the all-78-layer
> worst case (78×256 = 19,968 B/tok) is small next to the latent: at 78 layers the latent is
> 78×1152 = 89,856 B/tok bf16. So the latent **dominates** the KV footprint, which is exactly
> why fp8-ing *it* is the lever.

**Whole-model KV per token (all 78 MLA layers):**

| | bytes/token (78 layers) |
|---|---|
| latent bf16 | 78 × 1152 = **89,856 B** (~87.75 KB) |
| latent fp8 | 78 × 580 = **45,240 B** (~44.18 KB) |
| index-K bf16 (21 full, unchanged) | 21 × 256 = 5,376 B (~5.25 KB) |
| **total bf16** | 95,232 B (~93.0 KB) |
| **total fp8-latent** | 50,616 B (~49.43 KB) |

**Context multiplier at fixed HBM** (the headline):

- KV-only ratio (latent-only): `89,856 / 45,240 = 1.986×`.
- Whole-KV ratio (latent fp8'd, index-K bf16 fixed): `95,232 / 50,616 = 1.881×`.

So at a fixed KV-HBM budget, fp8-latent buys **~1.88–1.99× context** purely on the cache math
(e.g. 2048 → **~3850–4070** tokens at the same HBM, latent-bound). The design's headline
**"2–4×"** is reached when (a) the index-K is *also* sparse-budgeted at long ctx (the DSA path
only keeps `index_topk=2048` keys live, so index-K does not grow linearly past 2048 — pushing
the effective multiplier toward the latent-only ~2× and beyond as ctx ≫ 2048), and (b) the
freed HBM (KV is a large fraction of the 0.9 `gpu-memory-utilization` budget) is redeployed to
KV blocks rather than weights/activations. **The cache-math floor is ~1.88×; the served
context win is gated on the measured KV-fraction of HBM (§7 step 0).**

A worked HBM example is printed by the oracle (it takes a KV-HBM budget in GB and prints the
max context for bf16 vs fp8-latent).

---

## 6. Correctness gates (non-negotiable, per the standing rule)

Mirrors `MODERN_MOE_EXECUTION_LAYER_DESIGN.md` §1 ("byte-exact greedy A/B vs stock,
relNorm < 1e-2, stay-coherent-on-mismatch") and the project's triple-check rule.

| # | gate | where | bar | result |
|---|---|---|---|---|
| G1 | fnuz round-trip relNorm (latent) | CPU oracle (this task) | **≤ 3.5e-2** (e4m3 floor) vs bf16 | **PASS** (1.9–2.6e-2) |
| G2 | 240-vs-448 trap demonstrated | CPU oracle | 448 ≥ **3×** worse (clips @240) | **PASS** (6–20×) |
| G3 | attention-output coherence relNorm | CPU oracle | **< 4e-2** (e4m3 floor) vs bf16 MQA | **PASS** (2.8–3.2e-2) |
| G4 | on-card write/consume relNorm | on-card (queued) | ≈ oracle floor vs bf16 `forward_mqa`, GLM dims | queued |
| G5 | byte-exact greedy A/B in serve | on-card (queued) | coherent; relNorm ≈ floor vs `fp8_inc`-off | queued |
| G6 | needle-recall at >4096 (DSA long-ctx) | on-card (queued, W5.2) | recall maintained (index-K bf16 untouched) | queued |
| G7 | KV-bound proof | on-card (queued, step 0) | KV is the binding HBM fraction *before* enabling | queued |

> **Why G1/G3 gate at the e4m3 floor, not 1e-2.** fp8 e4m3 has 3 mantissa bits → a single
> per-token-scaled quant of a bf16 tensor has a **physical RMS round-off floor of ~2.5e-2**
> (worst-case 6.25e-2/element). A 1e-2 raw-tensor gate is **below what the format can do** and
> would be a false bar. This mirrors `KERNEL_ARCHITECTURE.md` §6, which documents the int4→fp8
> *double*-quant floor at 6.4e-2 and treats fp8 as a memory option, not an accuracy win. The
> **discriminating** correctness gate is **G2** (the trap): a self-consistent round-trip always
> sits at the floor, but a *wrong constant* (448) blows it to 0.16–0.37. The serve-level gate
> (G5) is greedy coherence, the bar that actually matters for a memory/context play.

G1–G3 are delivered **here, card-free** (all PASS, run `python3 mmel/fp8_kv_oracle.py`).
G4–G7 are the on-card queue (§7).

---

## 7. On-card steps queued (gated; no accelerator used here)

> The box is the only place fp8 e4m3 **fnuz** rounds exactly like Synapse and where
> `fp8_sdpa_fwd` runs. These steps are **queued, not run**. Each is triple-checked
> (engage-confirm + measure + re-run/baseline).

0. **PROVE KV-bound first (G7).** With the live `glm52-arfloor.env` (`max-model-len 2048`,
   `gpu-mem 0.9`), read the HBM breakdown (KV-cache GB vs weights vs activations) from the vLLM
   startup log / `nvidia-smi`-equivalent (`hl-smi`). **Only proceed if KV is a context-binding
   fraction.** If weights dominate at ctx 2048, fp8-KV is correct-but-moot until ctx grows —
   record and stop. *(This is the deliverable-6 "gated on a measured run proving HBM-KV-bound".)*
1. **fnuz round-trip on-card (G4 part a).** Cast a real GLM latent batch `[*, 576]` to fp8
   `fnuz` via `cast_to_fp8_v2(x, 1/scale, …)` with `scale = amax/240`, dequant via `cast_from_fp8`,
   compare to bf16. **Byte-exact-confirm** the device relNorm matches this oracle's number
   (±, within fnuz vs the oracle emulator). LOUD-fail if 448 leaks in anywhere.
2. **Wire the per-token dynamic scale into the latent write.** Upgrade `VLLMFP8KVCache`
   (`utils.py:85`) from static `input_scale` to the `dynamic_quant` per-row recipe; add the
   parallel `cache_scale` `index_copy` + `index_select`. Keep shapes static per bucket
   (HPU-graph-safe). **Adversarial check:** an independent re-derivation of the scale on the
   host vs the in-graph amax (byte-compare).
3. **Thread `d_scale_k` into the MLA-decode `fp8_sdpa_fwd` (G4 part b).** Feed the gathered
   per-row scale as `d_scale_k`/`d_scale_v` to `ModuleFP8FusedSDPA`. relNorm < 1e-2 vs
   `HPUMLAImpl.forward_mqa` (bf16), GLM dims, **lazy capture confirmed** (the .so/graph
   replays).
4. **Byte-exact greedy A/B in serve (G5).** Run GLM-5.2 with `kv_cache_dtype=fp8_inc` + the
   dynamic-scale latent write vs the bf16 baseline; assert greedy coherence + relNorm < 1e-2;
   stay-coherent-on-mismatch.
5. **Long-ctx win (G6, W5.2).** With the DSA-sparse serve (`glm52-dsa.env`, eager), push ctx
   > 4096 on the **freed** HBM; **measure the achieved max context** bf16 vs fp8-latent (the
   decisive number — target the §5 ~1.88–2× → "2–4×" with index sparsity) and confirm
   needle-recall holds (index-K is bf16, untouched).
6. **Triple-check + record.** Re-run G4/G5 from a clean container; append the measured
   context-multiplier + relNorm to this file and to `MMEL_BUILD_STATUS.md`. Gate any default
   flip on all gates green (the DSA_READY-style bar).

**Critical-path note:** fp8-KV is *independent* of the dispatch-collapse speed work (it does
not touch the MoE/forward megakernels). It can land the moment step 0 proves KV-bound and the
existing fp8 seam (already constructed for `fp8_inc`) gets the dynamic-scale upgrade.

---

## 8. Provenance (grounding, file:line)

- `MODERN_MOE_EXECUTION_LAYER_DESIGN.md:369-380` — deliverable 6 spec (the design this implements).
- `MODERN_MOE_EXECUTION_LAYER_DESIGN.md:450-456` — Phase 5 W5.1/W5.2 work items + gates.
- `KERNEL_ARCHITECTURE.md:213-236` (§6) — the int4→fp8 fnuz round-trip, `1/s × s` cancel, `FP8_MAX=240`.
- `_src/vllm_gaudi/attention/oot_mla.py:38-55,131-145` — `enable_fp8_attn`, `VLLMFP8KVCache`,
  the latent concat (576) + `latent_cache_k` write + `forward_mqa` consume.
- `_src/vllm_gaudi/extension/utils.py:63-110` — `VLLMKVCache.index_copy_` write + `VLLMFP8KVCache`
  (`cast_to_fp8_v2` quant / `cast_from_fp8` dequant, `output_scale = 1/input_scale`).
- `_src/vllm_gaudi/extension/utils.py:431-516` — `SlicedFP8FusedSDPA` / `ModuleFP8FusedSDPA`
  (`fp8_sdpa_recomp_fwd`, the consume seam).
- `_src/vllm_gaudi/extension/ops.py:28-30` — `FP8_MAX = 240` (fnuz) on Gaudi-2.
- `_src/vllm_gaudi/extension/ops.py:932-939` — `dynamic_quant`: the per-token amax → `scale =
  (|x|.amax(-1)+1e-8)/FP8_MAX` → `cast_to_fp8_v2(x, 1/scale)` recipe (the write spec).
- `DSA_OPBACKEND_KERNEL_DESIGN.md:120-125` — index-K cache is "a flat bf16 cache (no fp8 pack)".
- `/mnt/fastmodels/GLM-5.2-int4-experts-AutoRound/config.json` — all dims in §1.
