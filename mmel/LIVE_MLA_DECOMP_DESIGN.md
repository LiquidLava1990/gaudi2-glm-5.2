# LIVE_MLA_DECOMP_DESIGN — making the GLM‑5.2 route‑2 MLA chain CORRECT at concurrency (M=32)

Status: DESIGN (card‑free). No live‑worker edits in this doc. Effort: multi‑day (scoped §7).
Author context: corrects the `mmel_chain_layer.py` S2/S3 **staged** MLA island, which is byte‑exact
only vs a *same‑frozen* serial control, NOT vs the live stock decode. This doc specifies the
**live‑fed** decomposition that reproduces the stock GLM‑5.2 MLA decode op‑for‑op.

Sources read (ground truth, not guessed):
- MLA wrapper op sequence: `$HOME/AI/_src/vllm_attn/mla.py` `MultiHeadLatentAttentionWrapper.forward` (L119‑181)
- HPU MLA attn: `$HOME/AI/_src/vllm_gaudi/attention/oot_mla.py` `HPUMLAAttention.forward_impl` (L106‑145), `_v_up_proj` (L211)
- HPU MLA decode impl: `$HOME/AI/_src/vllm_gaudi/attention/backends/hpu_attn.py` `HPUMLAImpl.forward_mqa` (L309‑336), `latent_cache_k`/`process_weights_after_loading` (W_UK_T/W_UV absorb derive, L340‑348)
- Fused decode op + its frozen inputs: `$HOME/AI/mmel/capture_mla_island.py` (`torch.ops.hpu_mla_ext.mla_decode` / `mla_decode_paged`, schema‑input list, `_oracle`)
- Correctness oracle (live recompute): `$HOME/AI/mmel/owned_engine/owned_engine.py` `_mla_attn` (L355‑378) → `mla_decode_oracle.mla_decode_full_chain` (L534‑591) + `paged_block_gather_table` (L487‑525)
- Current frozen chain + edge topology: `$HOME/AI/vllm-gaudi-patch/v1/worker/mmel_chain_layer.py` (L23‑112, island list L371‑376)
- Dims: `/mnt/fastmodels/GLM-5.2-int4-experts-AutoRound/config.json`; bucket grid: `models/glm52-conc-apc.env`
- Parallelism: `$HOME/AI/_src/vllm_models/deepseek_v2.py` (Replicated vs Column vs RowParallel, L447‑492)

GLM‑5.2 dims: H=6144, num_heads=64, **TP=8 ⇒ N=8 heads/rank**, q_lora_rank=2048, kv_lora_rank(L)=512,
qk_nope_head_dim(P)=192, qk_rope_head_dim(R)=64, qk_head_dim=256, v_head_dim(V)=256, rope_theta=8e6,
**rope_interleave=true (PAIRWISE)**, block_size=128, 78 layers (layer 0‑2 dense, 3‑77 sparse‑MoE),
DSA indexer index_topk=2048 (index_topk_freq=4). Decode block buckets: MIN/STEP/MAX = 128/128/640.

---

## 0. The bug in one paragraph

The S2/S3 chain replays `norm→q_proj→kv_proj→MLA→o_proj→post_norm→MoE` behind one `synStreamSynchronize`,
but the **pre‑attention branch is STAGED**: the MLA island (`cap_mla_b32`, the fused
`mla_decode_paged` recipe) is replayed from fixed `.bin`s uploaded once — `q_nope`, `q_pe`,
`flat_cache` (KV), `block_table`, the rope tables `q_cos/q_sin/c_cos/c_sin`, and `pad_mask` are all
**constants**. Therefore the layer's attention output is a constant, independent of the live decode
token and independent of the growing KV. It matches a *same‑frozen* serial control (the C‑harness P2),
not the live stock forward. Three input classes carry the live signal and are exactly the ones frozen:
(a) `q_nope/q_pe` (token‑dependent, from `q_b_proj`), (b) `flat_cache` + `block_table` (KV‑growth‑dependent),
(c) `q_cos/q_sin` + `pad_mask` (position/ctx‑len‑dependent). The fix is to make those three classes LIVE.

---

## 1. The exact GLM‑5.2 MLA decode op‑sequence (layer‑input hidden → attention output)

GLM‑5.2 uses the q‑LoRA MLA wrapper path (`q_lora_rank=2048` is not None). Shapes are **per rank
(TP=8, N=8)** at M=32 tokens; bf16 unless noted. `(replicated)` = TP‑invariant (same on all ranks);
`(col)` = column/head‑sharded; `(row)` = row‑parallel (needs all‑reduce).

| # | op | weight kind | in → out (M=32, per rank) | touches dynamic KV? |
|---|------|-------------|---------------------------|---------------------|
| 0 | `input_layernorm` (RMSNorm) | static γ[6144] | [32,6144] → [32,6144] | no |
| 1 | `fused_qkv_a_proj` (Linear, **replicated**) | W[2624,6144] | [32,6144] → [32,2624] | no (weight‑GEMM) |
| 1s| split | — | [32,2624] → q_c[32,2048] ∥ kv_c[32,512] ∥ k_pe[32,64] | no |
| 2 | `q_a_layernorm` (RMSNorm) | static γ[2048] | q_c[32,2048] → [32,2048] | no |
| 3 | `q_b_proj` (Linear, **col**) | W[2048,2048] | [32,2048] → q[32, N·256=2048] | no (weight‑GEMM) |
| 4 | `kv_a_layernorm` (RMSNorm) | static γ[512] | kv_c[32,512] → kv_c_n[32,512] | no |
| 5 | reshape/split q | — | q→[32,8,256] → q_nope[32,8,192] ∥ q_pe[32,8,64] | no |
| 6 | **build latent row** | — | concat(kv_c_n[32,512], k_pe[32,64]) → lat_new[32,576] | no |
| 7 | **KV‑cache write** (`latent_cache_k` scatter) | — | scatter lat_new[32,576] into flat_cache[NB·128,576] at slot_mapping[32] | **WRITE** |
| 8 | **paged block‑GATHER** | — | flat_cache + block_table[32,MB] → latent_kv[32,S,576] | **READ (paged)** |
| 9 | absorb (`bmm q_nope·W_UK_T`) | static W_UK_T[8,192,512] | q_nope[32,8,192] → ql[32,8,512] | no |
| 10| RoPE(q_pe) | cos/sin@(ctx‑1) | q_pe[32,8,64] → q_pe_r[32,8,64] | no |
| 11| RoPE(cache_pe) | cos/sin@(0..S‑1) | latent_kv[...,512:] → roped | no |
| 12| core attention (MQA SDPA) | — | q=[ql∥q_pe_r][32,8,576] vs latent_kv[32,S,576], scale=(P+R)^-0.5, +pad_mask → attn_lat[32,8,512] | **READ** |
| 13| V‑up (`bmm attn·W_UV`) | static W_UV[8,512,256] | attn_lat[32,8,512] → [32,8,256] → [32, N·V=2048] | no |
| 14| `o_proj` (Linear, **row**) | W[6144,2048] | [32,2048] → [32,6144] **+ all‑reduce** | no (weight‑GEMM) |

Ops **9–13 are already FUSED into ONE GC recipe**: `torch.ops.hpu_mla_ext.mla_decode` (absorb→rope(q)
→rope(cache)→concat→SDPA(pad mask)→V‑up). With `mla_decode_paged`, op **8** (the gather) is folded in
as the op's node‑0 (`flat_cache` + `block_table` inputs; see `paged_block_gather_table`, oracle L487).
So the fused op's I/O contract (schema order, from `capture_mla_island.py`):

```
mla_decode_paged(q_nope, q_pe, flat_cache, block_table, W_UK_T, W_UV,
                 q_cos, q_sin, c_cos, c_sin, pad_mask, scale, interleave, block_size) -> attn_lat[B, N*V]
```

**Critical RoPE/cache convention (the deepest correctness fact).** The fused op stores/consumes the
cache pe **UN‑roped** and ropes it *at read* with `c_cos/c_sin` (oracle `mla_decode_full_chain` L560‑571;
`_oracle` L311‑315). The **stock** vllm path ropes `q_pe`/`k_pe` in the **wrapper** (`mla.py` L163‑166)
*before* the attn call and writes the **roped** k_pe to `kv_cache[0]` (`oot_mla.py` L131‑137). These are
two equivalent conventions for the K side (rope is position‑fixed per cached row), but they are
**byte‑distinct** in bf16 (rope at write vs at read rounds differently). §2/§3 pick the convention.

Weight‑GEMMs / norms (island‑friendly, static weight, M‑scaled act): ops 0,1,2,3,4,14.
Dynamic‑KV ops (the hard ones): 7 (write), 8 (gather), 12 (SDPA read) — all inside the fused op except
the write. `kv_b_proj` does **NOT** run in decode — it is pre‑absorbed at load into `W_UK_T`/`W_UV`
(`oot_mla.process_weights_after_loading` L188‑195), which enter the op as **static** weights. ⇒ the
current chain's `cap_kvproj`(=kv_b) island is **vestigial for decode** and must be dropped (see §2).

---

## 2. Frozen‑weight islands vs live‑data binding

**Frozen‑weight islands (static weight; correct as an island IFF fed the LIVE activation input):**

| island | weight (resident, upload once) | live activation input it must be bound to |
|--------|--------------------------------|-------------------------------------------|
| input_norm | γ_in[6144] | live decode `hidden_states` (the one per‑step layer input) |
| fused_qkv_a_proj | W[2624,6144] (replicated) | **NEW**: input_norm LIVE out |
| q_a_layernorm | γ_q[2048] | q_c = slice(fused_qkv_a LIVE out, 0:2048) |
| q_b_proj | W[2048,2048] (col) | q_a_layernorm LIVE out |
| kv_a_layernorm | γ_kv[512] | kv_c = slice(fused_qkv_a LIVE out, 2048:2560) |
| o_proj | W[6144,2048] (row) | mla_decode LIVE out (then all‑reduce) |

These are pure `y=f(x·W)`: bind the recipe's **activation‑input** launch‑tensor VA to the previous
island's **live output device buffer** (or a sub‑buffer slice), leave the weight VA at its resident
upload. No re‑capture of math needed — only the bind changes from `.bin` to live VA.

**Live‑data binding (touch the growing paged KV — correct only for a fixed gathered width S):**

The fused `mla_decode_paged` op. Its 11 launch tensors split into three feed classes:

- **LIVE‑activation** (bind to upstream live buffer): `q_nope` ← `q_b_proj` out `[:, :, :192]`,
  `q_pe` ← `q_b_proj` out `[:, :, 192:]` (UN‑roped — op ropes it).
- **LIVE‑KV / live‑metadata**: `flat_cache` ← the **resident growing latent cache** VA;
  `block_table` ← this step's `[B,MB]` block ids; `q_cos/q_sin` ← table row at live pos `ctx‑1`;
  `pad_mask` ← built from live `ctx_lens`.
- **STATIC**: `W_UK_T[8,192,512]`, `W_UV[8,512,256]` (resident); `c_cos/c_sin` for cache positions
  `0..S‑1` are **position‑only ⇒ static per S‑bucket** (resident, captured once per bucket).

**RoPE‑convention decision → two build options (recommend B):**

- **Option A — oracle‑faithful, engine owns an UN‑roped latent cache.** Resident `flat_cache[NB·128,576]`
  holds `[kv_c_n ∥ k_pe_unroped]`; capture a KV‑write scatter island (op 7); feed REAL `c_cos/c_sin`.
  Byte‑exact vs `owned_engine._mla_attn`. Cost: a **second** KV cache (≈1152 B/tok/layer ×78 ≈ 90 KB/tok —
  GLM KV is already tight) and the engine must own slot_mapping. ~1 ULP off stock (write‑rope vs read‑rope).
- **Option B (RECOMMENDED) — reuse vllm's existing ROPED paged cache.** Bind `flat_cache` to the live
  `kv_cache[0]` that the stock `latent_cache_k` already fills with **roped** k_pe; feed **identity**
  `c_cos=1,c_sin=0` (cache already roped ⇒ op passes it through) and **real** `q_cos/q_sin` (op ropes the
  live un‑roped `q_pe`). No duplicate cache, reuses vllm's slot_mapping/block_tables, and is **byte‑exact
  vs the stock decode** (cache roped exactly once, by vllm, exactly as stock). The only "live‑KV‑bind" is
  pointing the op's `flat_cache` input at the resident `kv_cache[0]` and `block_table` at
  `attn_metadata`. The op keeps its rope nodes but with identity cache‑tables (a no‑op, slightly wasteful);
  an optional `mla_decode_paged_nocacherope` variant deletes those two nodes.

Either way the **KV write (op 7)** must be inside the one‑fence region: Option B keeps vllm's
`latent_cache_k` as its own island (or, better, **fold the scatter‑write into the op as node‑0** so
update+gather+attend is one recipe — a kernel change, see §7). Picking **B** removes the duplicate‑cache
and read/write‑rope‑mismatch risks, so it is the recommended first build.

---

## 3. The live‑feed wiring (island‑by‑island input map)

One contiguous raw‑`synLaunch` chain on the bridge stream, ONE final `synStreamSynchronize`. Notation:
`LIVE(x)` = bind to the live device VA of x (possibly a sub‑buffer at a byte offset); `RES` = resident
upload‑once; `LIVE‑KV` = resident growing buffer; `META` = per‑step small tensor.

```
 in_norm    : in0 = LIVE(decode hidden_states[32,6144])      ; γ = RES
 qkv_a      : in0 = LIVE(in_norm.out[32,6144])               ; W = RES(replicated)   -> qkv_a.out[32,2624]
   (slices, zero‑copy sub‑buffers of qkv_a.out)  q_c = out[:, 0:2048]  kv_c = out[:, 2048:2560]  k_pe = out[:, 2560:2624]
 q_a_norm   : in0 = LIVE(q_c[32,2048])                       ; γ = RES               -> q_a_norm.out[32,2048]
 q_b        : in0 = LIVE(q_a_norm.out[32,2048])              ; W = RES(col)          -> q_b.out[32,2048] = q[32,8,256]
 kv_a_norm  : in0 = LIVE(kv_c[32,512])                       ; γ = RES               -> kv_c_n[32,512]
 lat_new    : concat(LIVE(kv_c_n[32,512]), LIVE(k_pe[32,64]))-> lat_new[32,576]      (a view/copy node)
 kv_write   : scatter lat_new[32,576] -> flat_cache at LIVE(slot_mapping[32])        (op 7; or fold into op)
 MLA(paged) : q_nope = LIVE(q_b.out[:, :, :192])    [32,8,192]
              q_pe   = LIVE(q_b.out[:, :, 192:])    [32,8,64]   (UN‑roped)
              flat_cache = LIVE‑KV(kv_cache[0] resident)        [NB*128,576]
              block_table= META(attn_metadata.block ids)        [32,MB]
              W_UK_T = RES[8,192,512] ; W_UV = RES[8,512,256]
              q_cos  = META(rope_tbl[ctx_len-1])  q_sin = META(...)  [32,1,64]
              c_cos  = RES_per_S  c_sin = RES_per_S               [S,64]  (Option B: identity)
              pad_mask = META(col<ctx_len ? 0 : -inf)             [32,1,1,S]
              -> MLA.out[32, N*V = 2048]
 o_proj     : in0 = LIVE(MLA.out[32,2048])                   ; W = RES(row)          -> o_proj.out[32,6144]
              (+ all‑reduce across 8 ranks — a COLLECTIVE, NOT in the single‑rank chain; see §7)
 attn_resid : hidden += o_proj.out          (spine, LIVE)
 post_norm  : LIVE(hidden) ; γ = RES                                                  -> normed2[32,6144]
 MoE        : LIVE(normed2) ...                                                       (existing spine)
```

The **branch splits** (`q_c|kv_c|k_pe`, and `q|nope|pe`) are not new islands — they are **offset
sub‑buffer binds**: the downstream island's activation‑input launch‑tensor VA is set to
`base_VA + byte_offset` of the producer's output. This is the same RawCsIslandReplay bind surface as the
spine, extended with an offset. No stock‑op interleave ⇒ no re‑introduced fence. **No `.bin` activation
remains** — every activation edge is a live VA; only weights, `W_UK_T/W_UV`, and `c_cos/c_sin` (Option B:
identity) are resident uploads.

`owned_engine._mla_attn` (L355‑378) is the **correctness oracle** for "live": it does
`q=matmul(normed,Wq)`, `new_latent=matmul(normed,Wkv_a)`, **scatters new_latent into cache at slot**, then
for each row recomputes `mla_decode_full_chain(q, cache[:ctx], kvb, qpos=ctx‑1, cpos=0..ctx‑1)` against the
**grown** cache every step. The live chain above must reproduce exactly this dataflow (write‑then‑attend
against the live grown cache), which the frozen chain does not.

---

## 4. Per‑KV‑bucket strategy

The gather+SDPA recipe is fixed at one gathered width **S** (= one block bucket). As decode KV grows past
a bucket, a **different‑S recipe** is required (the SDPA inner dim and `pad_mask`/`c_cos` widths change).

- **Buckets to capture** (align to `VLLM_DECODE_BLOCK_BUCKET_MIN/STEP/MAX=128/128/640`):
  `S ∈ {128,256,384,512,640}`, i.e. `MB = S/128 ∈ {1,2,3,4,5}`. One `mla_decode_paged` recipe per
  `(M=32, S)` ⇒ `cap_mla_b32_s128 … cap_mla_b32_s640` (5 recipes). `c_cos/c_sin` (positions `0..S‑1`)
  are resident **once per bucket**. (For ctx > 640 raise MAX or add buckets; cap at index_topk=2048 ⇒
  S≤2048, MB≤16 for the dense regime.)
- **Per‑step selection**: from the live batch, `S* = ceil(max_t ctx_len[t] / 128) * 128`, clamped to the
  captured set; the chain selects the `cap_mla_b32_s{S*}` island for this step (a host‑side integer pick of
  which recipe handle to `synLaunch`; the rest of the chain is S‑invariant). This mirrors how vllm already
  buckets `block_list` length per step.
- **Live‑KV addressing per bucket**: `flat_cache` is the SAME resident `kv_cache[0]` for every S (only the
  number of gathered blocks differs). The op's node‑0 gather reads `block_table[32, MB]` =
  `attn_metadata.block_list` reshaped/padded to `[32, S*/128]`; `block_usage`/validity is carried by
  `pad_mask` (`col<ctx_len ? 0 : -inf`), exactly as `paged_block_gather`/`build_paged_layout` (oracle
  L410‑484, L610‑653) construct it for the runnable worker. Padding blocks (`block_groups=-1`) contribute
  rows masked by `pad_mask`. The abs position of gathered row i is i for a contiguous single‑sequence
  decode ⇒ `c_cos[i]=table[i]` (Option A) or identity (Option B). **(DSA‑sparse caveat: when ctx>index_topk
  the indexer scatters the selected blocks; then gathered‑row abs positions are NOT 0..S‑1 and `c_cos/c_sin`
  must be gathered live by the selected positions — deferred, see §7.)**

---

## 5. Capture plan

**Existing islands are full‑model N=64 proof captures** (`cap_qproj_m32` out=16384, `cap_mla_b32` B=32 S=128
N=64, `cap_oproj_m32` in=16384). The live TP=8 serve runs **N=8 heads/rank** ⇒ every head‑sharded island
must be **re‑captured at per‑rank dims**. TP‑invariant islands (fused_qkv_a, both a‑norms, the latent
cache, `c_cos/c_sin`) are replicated.

**NEW islands the current 5‑island set is MISSING** (verified vs `cap_qproj_m32`=q_b, `cap_kvproj_m32`=kv_b,
`cap_mla_b32`=mla, plus `cap_norm`,`cap_oproj`):

| missing piece | how to capture | note |
|---------------|----------------|------|
| `fused_qkv_a_proj` GEMM [6144→2624] | `capture_qkvo_islands.py` extended with a `--proj qkv_a` (in=H, out=q_lora+kv_lora+R) | GLM fuses q_a+kv_a; replaces the two "q_a/kv_a" the task lists |
| `q_a_layernorm` RMSNorm[2048] | `capture_norm_island.py` --H 2048 | new |
| `kv_a_layernorm` RMSNorm[512] | `capture_norm_island.py` --H 512 | new |
| latent‑write scatter (op 7) | new tiny island OR fold into op node‑0 (preferred) | Option A needs it standalone; Option B reuses vllm's write |
| `q_cos/q_sin` live source | resident `rope_tbl[max_pos,64]` + 1‑row gather `table[ctx‑1]` | "RoPE island" = a table gather, not a math island (op fuses rope) |
| `pad_mask` live source | per‑step build `(col<ctx_len)?0:-inf` | small element‑wise island |

**Already covered inside the fused op (NO separate island needed):** the **gather** (`mla_decode_paged`
node‑0), **absorb** (W_UK_T bmm), **RoPE math**, **SDPA**, **V‑up** (W_UV bmm). The task lists "gather",
"RoPE", "V‑up" as missing — they are *captured already*, just inside `cap_mla_*`; what is missing is their
**live inputs** (q_cos/q_sin/pad_mask/block_table/flat_cache), handled by §3 binds + the two META islands.

**Capture command pattern** (mirror the working eager+lazy recipe‑cache capture; PT_HPU_LAZY_MODE=1 forces
the lazy bridge to JIT+serialize the recipe to `_rcache`; NO torch.compile):

```
# per‑rank dims: N = num_attention_heads/TP = 8 ; M=32
PT_HPU_LAZY_MODE=1 python capture_qkvo_islands.py --proj qkv_a --M 32 --config <glm cfg> --dir cap_qkva_m32   # NEW --proj
PT_HPU_LAZY_MODE=1 python capture_qkvo_islands.py --proj q  --M 32 --N 8 --dir cap_qproj_m32_tp8             # q_b, per‑rank
PT_HPU_LAZY_MODE=1 python capture_qkvo_islands.py --proj o  --M 32 --N 8 --dir cap_oproj_m32_tp8             # o_proj, per‑rank
PT_HPU_LAZY_MODE=1 python capture_norm_island.py  --H 2048 --M 32 --dir cap_qanorm_m32
PT_HPU_LAZY_MODE=1 python capture_norm_island.py  --H 512  --M 32 --dir cap_kvanorm_m32
# per‑S‑bucket MLA (N=8, B=32), one recipe each:
for S in 128 256 384 512 640; do
  PT_HPU_LAZY_MODE=1 python capture_mla_island.py --paged --N 8 --P 192 --R 64 --L 512 --V 256 \
       --B 32 --S $S --block-size 128 --interleave 1 --dir cap_mla_b32_s$S
done
```

`capture_qkvo_islands.py` needs a `--proj qkv_a` branch + an explicit `--N` override (today N is implied by
`q_out=N*qk_head`); `capture_mla_island.py` already takes `--N/--S/--paged`. Each capture keeps its own
`island.recipe`+`manifest.txt`+`<name>.bin`+`out_ref.bin` 4‑file contract, byte‑exact‑gated vs its CPU/fp64
oracle as today.

---

## 6. Byte‑exact validation plan (vs the STOCK decoder, not a frozen control)

**The discriminating property:** the new layer output must (i) **DEPEND on the live input token**, and
(ii) **GROW correctly with KV**. The frozen chain's output was input‑invariant; the new one must not be.
So every gate is a *difference* gate plus a *match* gate.

**CPU path — extend `owned_engine/validate.py`:**
- `owned_engine._mla_attn` already is the live oracle (write‑then‑attend vs grown cache). Add a gate
  **V7 live‑MLA‑decomp**: drive the decomposed island chain (in‑order norm→qkv_a→q_a_norm→q_b→kv_a_norm→
  write→MLA(S‑bucket)→o_proj) through the CPU `CpuBackend` capture/bind/replay and assert **byte‑equal**
  vs `eager_decode`'s MLA across N steps, B∈{1,8,32}, with **dynamic token** + **grown KV** (reuse V1's
  harness). 
- **V7a input‑sensitivity (teeth):** perturb the live decode token at step k; assert the chained layer
  output **changes** at ≥ that layer (catches a residual freeze). A frozen island fails this.
- **V7b KV‑growth:** assert attention output at step k uses ctx=ctx0+k rows (compare S‑bucket selection +
  `pad_mask` against `paged_block_gather`); assert the S‑bucket switch (128→256 at the boundary) is
  byte‑identical to the dense recompute.
- **V7c rope‑convention:** assert Option B (identity c_cos/c_sin + roped vllm cache) == fp64 oracle within
  the bf16 band, AND == stock `forward_impl` decode (the stock also ropes‑at‑write) — this is the
  convention‑match gate.
- Adversarial (mirror V2/V3): a **stale flat_cache bind** (last step's cache) or a **frozen q_pe** must
  DIVERGE and be caught.

**On‑card path:**
- Per‑island: the existing capture gate (recipe out == fp64/CPU oracle, relNorm ≤2e‑2) for every NEW island
  + the per‑S MLA recipes.
- Full live chain in‑serve: extend the `MmelGreedyABHarness` to A/B the **live stock `layer.forward`** vs
  the chained layer **on the same step inputs** (not a frozen serial control). Gate: relNorm 0.0 (or bf16
  band) for layer output, across a sweep of ctx lengths that cross each bucket boundary (127/128/129,
  255/256/257, …). Assert (i) two different live tokens → two different layer outputs (input‑sensitive),
  (ii) the per‑step `synStreamSynchronize` count is still 1 (count gate preserved). The prior frozen chain
  would pass relNorm vs a frozen control but FAIL the input‑sensitivity and the live‑stock A/B — the new
  one must pass all three.

---

## 7. Effort estimate + risks

**Scope: multi‑day** (realistically 3–5 focused on‑card days after the card‑free build). Breakdown:
- New captures + `capture_qkvo_islands.py --proj qkv_a`/`--N` + 2 norm captures + 5 per‑S MLA captures + per‑rank re‑capture of q_b/o/mla: ~1 day (mostly card‑gated capture runs).
- Live‑feed bind in `mmel_chain_layer.py`/`RawCsIslandReplay`: offset sub‑buffer binds, the per‑step META
  tensors (q_cos/q_sin/pad_mask), the live‑KV bind to `kv_cache[0]`, the per‑S recipe selection: ~1–2 days.
- KV‑write integration (Option B reuse vs fold‑into‑op) + the live‑stock A/B harness + bucket‑boundary
  validation: ~1–2 days.

**Hardest sub‑problems / where it can fail:**
1. **Live‑KV bind to the paged cache (highest risk).** The op's `flat_cache` launch‑tensor VA must point at
   the live resident `kv_cache[0]` (which the allocator/`process_weights` own), and `block_table` must be the
   live per‑step ids. If the recipe captured `flat_cache` as a fixed‑size section, binding a different
   resident VA must respect the section size/stride; a wrong stride silently reads garbage. Mitigation:
   capture against a `kv_cache`‑shaped buffer and bind by VA only; gate with V7b KV‑growth.
2. **Absorb/RoPE correctness (convention).** The write‑rope vs read‑rope split (§1) — feeding the wrong
   `c_cos/c_sin` (real vs identity) for the chosen cache convention gives a plausible‑but‑wrong output that
   only a fp64 + live‑stock A/B catches. Option B (identity cache‑rope on vllm's roped cache) minimizes this;
   V7c is the dedicated gate. PAIRWISE (interleave=1) vs NeoX must match GLM (config `rope_interleave=true`);
   one env (`glm51ar-lazy-abucket`) sets `HPU_GLM_ROPE_NEOX` — confirm the live serve's actual rope style and
   capture `--interleave` to match, else q/cache rope diverge.
3. **Per‑bucket switch.** A mid‑sequence `S` change (128→256) must not corrupt the cache layout or the
   `pad_mask`; the chain must atomically swap the MLA recipe handle and the resident `c_cos/c_sin`. Failure
   shows as a glitch exactly at ctx=128k+1. Gate: bucket‑boundary sweep (V7b + on‑card 127/128/129…).
4. **TP/parallelism boundaries.** `o_proj` is RowParallel ⇒ its all‑reduce is a **collective** that cannot
   live inside a single‑rank raw‑synLaunch chain; the chain must end the fused region at the pre‑all‑reduce
   o_proj output and hand to the collective‑seq path (`COLLECTIVE_SEQ_DESIGN.md`). Per‑rank N=8 captures are
   mandatory (existing N=64 captures are wrong for the serve). The MLA latent (512+64) is NOT head‑sharded ⇒
   `flat_cache`/`c_cos` are replicated (good — no per‑rank latent split).
5. **DSA sparsity (deferred).** This design targets the **dense** MLA decode (the `_mla_attn` oracle, ctx ≤
   index_topk). When ctx > 2048 the indexer (`indexer_types` full/shared, index_topk_freq=4) selects scattered
   blocks ⇒ `block_table` becomes the live `topk_indices_buffer` and `c_cos/c_sin` must be gathered by the
   selected positions (no longer static `0..S‑1`). This is a real second phase; scope the first build to
   ctx ≤ 2048 (dense‑equivalent) and gate the sparse extension separately.
6. **Throughput caveat (set expectations).** Per `MEMORY.md` + `validate.py` V6, the concurrency lever is the
   intra‑forward **sync/island collapse**, and a single chained layer may not move tok/s much by itself; the
   payoff is the whole‑forward chain (all 78 layers) × the async/collective‑seq fill. This doc fixes
   **correctness** (the make‑or‑break that unblocks the chain from being a frozen stub) — it is the
   prerequisite for, not itself, the measured speedup. Honest failure mode: if the live‑KV bind or the
   collective boundary forces a per‑layer fence back in, the count gate (1 sync/step) regresses and the lever
   evaporates — that gate must stay green through the whole build.

---

## Appendix — island list delta (current → live)

```
CURRENT (frozen branch, full‑model N=64):           LIVE (per‑rank N=8, fed):
  input_norm  cap_norm            (staged in)         input_norm  cap_norm_m32         LIVE in0
  q_proj      cap_qproj (=q_b)    STAGED              fused_qkv_a cap_qkva_m32   NEW    LIVE in0   <-- new
  kv_proj     cap_kvproj(=kv_b)   STAGED  [DROP]      q_a_norm    cap_qanorm_m32 NEW    LIVE       <-- new
  mla         cap_mla_b32         STAGED              q_b         cap_qproj_m32_tp8     LIVE
  o_proj      cap_oproj           LIVE                kv_a_norm   cap_kvanorm_m32 NEW   LIVE       <-- new
  post_norm   cap_norm            LIVE                (latent write op 7 — fold into op / reuse vllm)
  MoE         (spine)             LIVE                mla(S)      cap_mla_b32_s{128..640} LIVE‑KV  <-- per‑bucket
                                                      o_proj      cap_oproj_m32_tp8     LIVE (+all‑reduce)
                                                      post_norm   cap_norm_m32          LIVE
                                                      MoE         (spine)               LIVE
```

`kv_b` (cap_kvproj) is removed from the decode chain (pre‑absorbed into W_UK_T/W_UV inside the MLA op).
The two missing META tensors (q_cos/q_sin gather, pad_mask) ride as op inputs, not chain islands.
```
