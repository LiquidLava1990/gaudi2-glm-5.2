# MMEL 4-Family Generality — card-free validation + on-card sweep (Task #13)

**Goal.** The MMEL execution layer (`exec_config.ExecConfig` + the L2/L3
megakernels) is designed to serve **all four modern-MoE families** through ONE
kernel set:

| family | attention | router | shared expert | dense prefix | extras |
|---|---|---|---|---|---|
| **GLM-5.2** | MLA latent | sigmoid + noaux_tc, **ungrouped** | yes (1) | `mlp_layer_types` + `first_k_dense_replace=3` | **DSA** (indexer n_heads=32) + MTP |
| **DeepSeek-V3** | MLA latent | sigmoid + noaux_tc, **grouped 8/4** | yes (1) | `first_k_dense_replace=3` | MTP (1) |
| **Kimi-K2.7** | MLA latent | sigmoid + noaux_tc, **ungrouped** | yes (1) | `first_k_dense_replace=1` | nested `text_config` |
| **Qwen3-MoE** | **GQA** | **softmax**, ungrouped, **no bias** | **none (0)** | `decoder_sparse_step` + `mlp_only_layers` | per-head q/k RMSNorm, NeoX rope |

Only **GLM-5.2 is silicon-proven** (memory: glm51-dsa, glm52-bringup). This task
is the **card-free** gate that proves the engine's per-family params *resolve* and
the per-family node-plans are *self-consistent* for the other three **before** any
accelerator hour, then emits the exact on-card megakernel sweep to queue.

Deliverables (new files, both card-free):
- `mmel/generality_sweep.py` — the driver + on-card sweep emitter.
- `mmel/GENERALITY.md` — this document.

Run:
```
$HOME/.venvs/m3calib/bin/python $HOME/AI/mmel/generality_sweep.py
# torch-less interpreter (numpy only): add --no-routing
```
Exit 0 = all families resolve clean + node-plans consistent. **Status: PASS.**

---

## What the harness drives (per family)

It drives the **existing** components verbatim — re-implements none of them — with
each family's resolved dims:

1. **`exec_config.ExecConfig.from_hf`** — every schema field resolves from the
   family's config; family-specific invariants asserted LOUD (collects *every*
   gap, does not stop at the first).
2. **`shape_contract.ShapeContract`** — static padded widths + a warmup-bucket
   grid; DSA families get the indexer/sparse pow2-kk contract, non-DSA families
   get the inert-but-valid MoE-only contract; an off-grid probe is asserted to
   raise (DSA) or be inert (non-DSA).
3. **`mla_decode_oracle`** — the full MLA-decode node-chain (absorb + in-graph
   RoPE + dense-SDPA + V-up) relNorm gate per MLA family. **Qwen3 is GQA →
   explicitly excluded** from the MLA chain and instead asserted to carry the GQA
   discriminant.
4. **`moe_route_fold`** — the route oracle vs the **independent** stock
   transcription (`_stock_grouped_topk_reference` / `_stock_softmax_reference`),
   AND the on-device `RouteNodePlan` DAG-complete + no-host-sync self-checks; at
   both T=17 and **T=1** (single-stream decode priority).

---

## Config provenance (REAL vs SYNTHETIC)

| family | config used | provenance |
|---|---|---|
| GLM-5.2 | `/mnt/fastmodels/GLM-5.2-int4-experts-AutoRound/config.json` | **REAL** |
| Qwen3-MoE | `/mnt/fastmodels/Qwen3-30B-A3B-GPTQ-Int4/config.json` | **REAL** (30B-A3B sibling) |
| Kimi-K2.7 | `/mnt/data2/kimi-k2.7-code/config.json` | **REAL** (nested `text_config`) |
| DeepSeek-V3 | `generality_sweep._synthetic_deepseek_v3()` | **SYNTHETIC** — no DS checkpoint on box |
| DeepSeek-V3.2-DSA | `generality_sweep._synthetic_deepseek_v32_dsa()` | **SYNTHETIC** generality variant |

The DeepSeek synthetic dims are the published canonical values and are
**cross-checked** against two independent in-repo sources so they are not a
free-floating fabrication: `mla_decode_oracle.DEEPSEEK_V3_MLA` and
`test_exec_config.EXPECT['DeepSeek-V3']`. We additionally drive a
**DeepSeek-V3.2-DSA** variant (indexer `n_heads=64` vs GLM's 32) so the DSA
shape-contract is exercised for a **non-GLM** DSA family — proving the DSA
contract is not GLM-specific.

> **The only on-disk "DeepSeek-arch" model** (`/mnt/data2/models/Qwen3.5-397B-A17B-GPTQ-Int4`)
> is actually `qwen3_5_moe` (a Qwen3.5 multimodal MoE with `text_config`), **not**
> DeepSeek. `ExecConfig.from_hf` correctly **LOUD-rejects** it
> (`cannot resolve a modern-MoE family for model_type='qwen3_5_moe_text'`) — that
> 5th family is out of scope for Task #13 and would need a new `_resolve_family`
> mapping. The clean rejection confirms the no-slop discipline.

---

## Results — which families resolve clean

**All four target families (+ the DS-V3.2-DSA generality variant) resolve clean.**

```
### GLM-5.2   [real]
  resolve : MLA_LATENT  q/kv=64/64  experts=256 top_k=8 shared=1
            sigmoid/noaux_tc  group=1/1  scale=2.5  quant=int4  dsa=True mtp=True
            layers: dense=3 moe=75   DSA[topk=2048 n_heads=32 head_dim=128]
  shape   : 18 buckets, off_grid_raises=True | seq1900 -> key_pad=2048 kk=2048 sparse=1920 ; seq2000 -> key_pad=2048 sparse=2048
  MLA     : flatpa==dense=7e-16  chain_fp32=8e-16  chain_bf16=2.32e-03  absorb_id=8e-16
  route   : 9 nodes, ungrouped+bias | T1/T17 relNorm=0  idx_ok=True

### DeepSeek-V3   [synthetic]
  resolve : MLA_LATENT  q/kv=128/128 experts=256 top_k=8 shared=1
            sigmoid/noaux_tc  group=8/4  scale=2.5  quant=fp8  dsa=False mtp=True
  shape   : non-DSA (widths None, inert)
  MLA     : flatpa==dense=7e-16  chain_fp32=8e-16  chain_bf16=2.34e-03  absorb_id=8e-16
  route   : 19 nodes, GROUPED+bias | T1/T17 relNorm=0  idx_ok=True

### DeepSeek-V3.2-DSA   [synthetic]
  resolve : MLA_LATENT, DSA[topk=2048 n_heads=64 head_dim=128], group=8/4
  shape   : 18 buckets, off_grid_raises=True | seq1900 -> key_pad=2048 sparse=1920 (DIVERGES, see below)
  route   : 19 nodes, GROUPED+bias | relNorm=0 idx_ok=True

### Kimi-K2.7   [real]
  resolve : MLA_LATENT  q/kv=64/64  experts=384 top_k=8 shared=1
            sigmoid/noaux_tc  group=1/1  scale=2.827  quant=int4 (CT gs32)  dsa=False mtp=False
  shape   : non-DSA (inert)
  MLA     : flatpa==dense=6e-16  chain_fp32=7e-16  chain_bf16=2.31e-03  absorb_id=8e-16
  route   : 9 nodes, ungrouped+bias | T1/T17 relNorm=0 idx_ok=True

### Qwen3-MoE   [real]   <-- THE ODD-ONE-OUT
  resolve : GQA  q/kv=32/4  experts=128 top_k=8 shared=0
            softmax  topk_method=None  group=1/1  scale=1.0  quant=int4  dsa=False mtp=False
            layers: dense=0 moe=48
  MLA     : SKIP (GQA — no MLA latent path)
  route   : 8 nodes, ungrouped, NO bias | T1/T17 relNorm=0 idx_ok=True
```

MLA-chain relNorms match the stand-alone `mla_decode_oracle.validate()` baseline
(exact paths ~1e-15, bf16 ~2.3e-3 < the 1e-2 DESIGN gate). Routing is **top-k
index-set exact** with weight relNorm 0 vs the independent stock transcription, on
**all** families, at T=1 and T=17.

---

## The Qwen3 GQA / no-shared odd-one-out (exercised explicitly)

Qwen3-MoE is the family that breaks every MLA assumption; the harness asserts each
divergence explicitly (see `drive_exec_config`, the `else:` GQA branch):

| property | MLA families | **Qwen3-MoE** | asserted |
|---|---|---|---|
| attention | MLA latent (`kv_lora_rank` set) | **GQA** (`head_dim` set, `kv_lora_rank=None`) | ✓ mode + dim presence/absence |
| kv heads | `== num_q_heads` (64/64, 128/128) | **`< num_q_heads`** (4 < 32) | ✓ `num_kv_heads < num_q_heads` |
| shared expert | 1 (`n_shared_experts`) | **0** (no key) | ✓ `n_shared == 0` |
| router | sigmoid + noaux_tc | **softmax**, no `scoring_func` key | ✓ `scoring == softmax` |
| routing bias | `e_score_correction_bias` (noaux_tc) | **none** | ✓ `topk_method is None`, plan `has_bias=False` |
| routed scaling | `routed_scaling_factor` (2.5 / 2.827) | **1.0** (no key) | ✓ `routed_scaling == 1.0` |
| q/k norm | none | **per-head RMSNorm** (`q_k_per_head_norm`) | ✓ flag True |
| RoPE | interleaved (GPT-J) | **NeoX rotate-half** (`rope_interleave=False`) | ✓ flag False |
| dense prefix | `first_k_dense_replace` (+ GLM `mlp_layer_types`) | **`decoder_sparse_step`** + `mlp_only_layers` | ✓ via `layer_is_dense` walk |
| route node-plan | 9 (ungrouped) / 19 (grouped) nodes | **8 nodes** (softmax→topk→split→renorm→cast) | ✓ DAG-complete, no host sync |

The Qwen3 route plan (`softmax` → `topk` → `split_values/indices` → renorm → bf16
cast) is the simplest of the four — no bias add, no group reduce/scatter, no
routed-scaling mul. It DAG-validates and has no host-sync ops, same as the MLA
families. **`scoring_func` absence is the canonical default**, not a slop default:
`exec_config._resolve_scoring` only returns softmax-without-a-key for Qwen3 and
RAISES for any other family — verified.

---

## DSA shape-contract: the two padded key axes DIVERGE (and the contract keys on both)

For the DSA families (GLM-5.2, DS-V3.2-DSA) the harness drives the warmup grid
`{1, 2, 8} × {128, 1024, 1900, 2000, 4096, 8192}` and resolves the
`seq < index_topk` band where the indexer and sparse-attn key pads **diverge**:

| seq_len | indexer `key_pad_len` (round_up→pow2) | `topk_width` (kk) | sparse `sparse_kv_pad` (round_up only) |
|---|---|---|---|
| 1900 | **2048** | 2048 | **1920** |
| 2000 | 2048 | 2048 | 2048 |
| 4096 | 4096 | 2048 | 4096 |

The `ShapeContract.recipe_key` includes **both** axes, so seq=1900 and seq=2000
(same indexer S_pad=2048 but different sparse k/v pad 1920 vs 2048) get **distinct
recipes** — the exact `[SHAPE AGNOSTIC]` / synStatus-26 crash class the contract
exists to kill (memory: glm51-dsa, the 4 DSA serve bugs / bucket-40/77). The
off-grid probe (seq=1234) is **refused** at the gate for DSA families
(`off_grid_raises=True`) and **inert** for non-DSA families (widths `None`).

DS-V3.2-DSA reproduces the SAME contract behavior with `index_n_heads=64`,
proving the DSA contract generalises beyond GLM.

---

## Robustness (triple-check / adversarial — memory: triple-check, dsa-build-quality-bar)

The harness was checked three ways beyond the happy path; all confirmed:

1. **Re-run / baseline** — MLA-chain relNorms match `mla_decode_oracle.validate()`
   exactly; routing matches the independent stock transcription (relNorm 0).
2. **Adversarial mismatch caught LOUD** — forcing a GQA config to claim MLA
   (`is_mla=True` on Qwen3) → gate FAILS with `attn_mode=GQA but case expects
   MLA_LATENT` + missing-MLA-dim failures.
3. **Adversarial dim-drift caught LOUD** — attaching GLM dims to Kimi →
   `resolved qk_nope_head_dim=128 != oracle MlaDims 192 (config<->oracle dim
   drift)`. The config↔oracle cross-check is real.
4. **torch-less path** — `--no-routing` runs the config/shape/MLA gates on the
   numpy-only py3.14 interpreter (routing cleanly SKIPPED), exit 0.

---

## Family-specific gaps / notes (the honest list)

- **DeepSeek-V3 is SYNTHETIC** (no checkpoint on box). Its config/shape/MLA/route
  node-plans all resolve clean from canonical dims, but the on-card step for it is
  a **tiny-random-weight structural** run (recipe-mint + relNorm-vs-CPU-oracle),
  **not** a coherence run, and is tagged `[BLOCKED: no real DeepSeek checkpoint on
  box]` in the sweep. To upgrade to a real coherence gate: fetch a DeepSeek-V3 (or
  V3.2) checkpoint to `/mnt/fastmodels` and re-point the case to `real:`.
- **DeepSeek-V3 is the only GROUPED family** (n_group=8/topk_group=4). It is the
  sole exerciser of the grouped route node-plan (19 nodes: reshape → reducemax_argmax
  → split → scatter_neg → reducemax → group topk → scatter_one → mask_neg → topk →
  gather). The card-free path validates it; the on-card A/B must too.
- **Kimi-K2.7 served quant is int4 compressed-tensors gs32**, not the upstream fp8
  the design table cites. The adapter resolves the **real** checkpoint value (int4)
  — recorded, not silently coerced.
- **Qwen3-MoE on disk is the 30B-A3B sibling** (q=32, L=48, einter=768), not the
  235B the design table references. Arch-level fields match the table; size fields
  are the 30B's (this is fine — the megakernel is dim-parametric).
- **`qwen3_5_moe` (Qwen3.5-397B) is a 5th family** not yet in `_resolve_family`;
  cleanly LOUD-rejected. Out of scope for Task #13.

---

## Queued on-card megakernel sweep (15 steps)

Emitted by `generality_sweep.plan_on_card_sweep()`. **Run SERIAL at true idle** —
memory: gaudi-kernel-affinity-deadlock (rapid container churn wedges the scheduler;
only a reboot clears it), gaudi-fabric-defect-rma (test ONLY at true idle). **STOP
on the first gate miss** so a family regression is never masked by a later step.
On-card venv: `HPU_DSA_READY=1 $HOME/.venvs/hf/bin/python`.

| # | family | step | gate |
|---|---|---|---|
| 01 | ALL | card-free gate re-run on box | exit 0 |
| 02 | GLM-5.2 | MLA-decode megakernel A/B (baseline) | relNorm < 1e-2 vs `flat_pa_mla` |
| 03 | GLM-5.2 | route-fold node-plan A/B | idx-set exact + relNorm < 1e-2 vs stock `grouped_topk`; no host sync |
| 04 | DeepSeek-V3 | MLA-decode A/B *(BLOCKED: synthetic)* | recipes mint, relNorm vs CPU oracle (structural) |
| 05 | DeepSeek-V3 | route-fold A/B *(synthetic)* | idx-set exact + relNorm < 1e-2 vs stock grouped |
| 06 | DS-V3.2-DSA | MLA-decode A/B *(BLOCKED: synthetic)* | recipes mint (structural) |
| 07 | DS-V3.2-DSA | route-fold A/B *(synthetic)* | grouped route A/B |
| 08 | Kimi-K2.7 | MLA-decode A/B | relNorm < 1e-2 vs `flat_pa_mla` |
| 09 | Kimi-K2.7 | route-fold A/B | idx-set exact + relNorm < 1e-2 vs stock grouped |
| 10 | Qwen3-MoE | route-fold A/B | idx-set exact + relNorm < 1e-2 vs stock **softmax** |
| 11 | GLM-5.2 | DSA indexer warmup-grid drive | every bucket mints; off-grid 1234 REFUSED at the gate (no SIF death); pow2-kk holds |
| 12 | DS-V3.2-DSA | DSA indexer warmup-grid drive *(BLOCKED: synthetic)* | recipe-mint only |
| 13 | GLM-5.2 | end-to-end short-decode coherence | coherent; needle == stock-vLLM control; per-token relNorm in bf16 band |
| 14 | Kimi-K2.7 | end-to-end short-decode coherence | coherent; needle == stock-vLLM control |
| 15 | Qwen3-MoE | end-to-end short-decode coherence | coherent; needle == stock-vLLM control |

Note: there is **no MLA-decode step for Qwen3** (it is GQA — needs the GQA decode
megakernel, a separate node-chain than the MLA absorb path). Qwen3's on-card
coverage is route-fold (step 10) + end-to-end coherence (step 15). The GQA decode
megakernel A/B is a **follow-on** once that kernel's CPU oracle lands (the MLA
oracle does not cover GQA). The exact `cmd`/`gate`/`why` for each step is printed
by `generality_sweep.py` and embedded as `OnCardStep` records.
