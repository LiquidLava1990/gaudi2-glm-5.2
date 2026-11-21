# CONCURRENCY FILL FIX — why the decode batch caps ~58 and collapses at C=256, and the ranked fix

**CPU-only / card-free analysis.** No serve, no `--device=/dev/accel`, no Gaudi cards touched. Every
number below is cited from the on-box sweep artifacts, the model config, and the in-image vLLM-gaudi +
`hpu-moe-ext` source (read via card-free `docker run --entrypoint bash`).

Scope: the int4 CONTROL sweep `glm52-conc-timed3.env` driven by `run_conc_sweep_v2.sh` →
`conc_sweep.sh` → `conc_discriminator.py`. The headline result under analysis:

```
conc_sweep_int4_20260622_122855/SUMMARY.txt
  C=   1  agg=     7.2 tok/s  AIP=25.6%  started=1/1
  C=  16  agg=    23.9 tok/s  AIP=25.3%  started=16/16
  C=  64  agg=    89.6 tok/s  AIP=31.0%  started=64/64
  C= 128  agg=   246.9 tok/s  AIP=36.1%  started=128/128
  C= 256  agg=     4.8 tok/s  AIP=26.3%  started=64/256   <-- COLLAPSE
steptimer:  small batch -> step=69.0ms fwd/s=14.50 ;  high batch -> step=236.9ms fwd/s=4.22
```

---

## TL;DR

The decode batch does **not** cap at ~58 because of `max_num_seqs`, the decode-BS bucket grid, or the
raw KV-cache block budget — **all three permit ≥120**. It caps because **the all-expert int4→bf16
dequant runs every decode step and the step time balloons 3.4× (69 ms → 237 ms) as the batch grows**,
so throughput plateaus at agg ≈ 247 @ batch ≈ 58. The `_co` / `HPU_MOE_ROUTED_BSGT1` / `KBUCKET` fix
wired into `timed3` does **nothing** at these batch sizes — its gather width `K` saturates to `E=32`
(all local experts) for any running batch `T ≥ 4`, i.e. it *is* the all-expert path.

**C=256 collapses** to 64/256 because (a) at 2048 ctx the KV pool holds only ~120 full sequences, not
256, so the back half can never get a KV block, **and** (b) with 237 ms+ steps the ramp to the 80%
quorum (204 streams) cannot complete inside the 90 s warm window.

**The fix that actually fills the batch = make the per-step all-expert MoE cheaper so the step stays
flat as the batch grows.** Top lever: the **already-wired** `HPU_MOE_FP8_FUSED=1` path — the
GC-captured, SRAM-resident **custom fused fp8 op** `torch.ops.hpu_moe_ext_fp8.fused_expert_fp8`
(`fp8_routed_moe.py:553,706`), which fuses int4→bf16→fp8 + two native fp8 MME GEMMs + silu **in one
captured recipe per expert** (native fp8 MME ≈ 2×, **zero per-step dequant/cast/mark_step**). It
**keeps int4 resident** (dequants in-graph) so there is **no 90 GB fp8 OOM** and **no need to free
int4**. This is the proper fp8 path — NOT the slow per-expert `fp8_allexpert_moe` Python loop that was
(correctly) measured 3.3× slower and eliminated for single-stream, and NOT a new env flag: the env
`glm52-fp8routeb-timed.env` already sets it (it is STEP 1 of `run_conc_sweep_v2.sh`).

---

## 1. The config under test (cited)

`models/glm52-conc-timed3.env`:

```
VLLM_ARGS = --tensor-parallel-size 8 --enable-expert-parallel
            --max-model-len 2048 --max-num-seqs 256 --max-num-batched-tokens 16384
            --gpu-memory-utilization 0.9 --block-size 128 --async-scheduling
            --no-enable-prefix-caching --trust-remote-code
MODEL_ENV (relevant): HPU_MOE_FUSED_OP=1  HPU_MOE_ROUTED_BSGT1=1
            HPU_MOE_ROUTED_KBUCKET=1:8,2:8,4:16,8:32  HPU_MOE_ROUTED_SEQ_OFFSET_CLONE=1
            HPU_MOE_ROUTED_K=8  MAX_EXPERTS_PER_SLICE=64  VLLM_SKIP_WARMUP=true
            HPU_STEP_TIMER=1  HPU_STEP_TIMER_N=200
            (NO VLLM_DECODE_BS_BUCKET_* / VLLM_DECODE_BLOCK_BUCKET_* set)
```

- `--max-num-seqs 256` → scheduler admits up to **256** running sequences. **NOT the ~58/64 cap.**
- **Decode-BS bucket grid is NOT capped at 64/128.** `timed3` sets no `VLLM_DECODE_BS_BUCKET_*`, so it
  falls to the plugin default. Default bucketing strategy = **`exp`** (`features.py:99` →
  `bucketing_strategy='exp'`). The exponential decode-BS cfg
  (`extension/bucketing/exponential.py:89-90`) is
  `decode_bs_bucket_cfg = [1, 2, max_num_seqs, ceil(log2(256))+1=9]` →
  warmup buckets **[1, 2, 4, 8, 16, 32, 64, 128, 256]**. **Tops at 256, not 64.**
- Block (KV) bucket is also uncapped: `--no-enable-prefix-caching` →
  `use_contiguous_pa = Disabled('prefix_caching')` = **True** (`features.py:97`), so
  `max_decode_blocks = max_blocks` = the full HBM block pool (`exponential.py:93`,
  `padding_aware.py:80-82`). **Not the cap either.**

Model geometry (`/mnt/fastmodels/GLM-5.2-int4-experts-AutoRound/config.json`): MLA attention,
`num_hidden_layers=78`, `kv_lora_rank=512`, `qk_rope_head_dim=64`, `n_routed_experts=256`,
`num_experts_per_tok=8`. With `--enable-expert-parallel` over TP=8 → **E = 256/8 = 32 local experts per
card** (corroborated by `moe_wna16_hpu.py:292` "E=32/card").

---

## 2. The KV-cache block budget — why it is NOT the ~58/64 cap (quantified)

MLA stores **only the compressed latent K** (the V-cache is `None`:
`hpu_worker.py:353` `hpu_v_cache = None if use_mla`). The KV-cache head dim is
`kv_lora_rank + qk_rope_head_dim = 512 + 64 = 576`, `num_kv_heads = 1`
(`hpu_model_runner.py:1491-1495` builds `MLAAttentionSpec(num_kv_heads=1, head_size=576)`), bf16
(2 B/elem). The MLA latent is **replicated on every TP rank**, so the per-card budget is what binds.

Per-token, per-layer: `576 × 2 = 1152 B`. Over 78 layers: **87.8 KiB/token**.
Per-block (block_size=128, all 78 layers): `128 × 1 × 576 × 2 × 78 = 11.5 MB` = **10.97 MiB/block**.
Per full 2048-tok sequence (16 blocks): **175.5 MiB/card** (MLA-only).

Per-card HBM accounting (96 GB = 98,304 MiB, `--gpu-memory-utilization 0.9` → 88,473 MiB budget;
observed `88678 MiB` used at serve in the run log — i.e. budget is fully consumed):

```
util budget                          = 86.4 GiB
- weights (404 GiB int4 / 8 + fp8-other graft) ~= 52.5 GiB/card
- VLLM_GRAPH_RESERVED_MEM=0.1        ~=  8.6 GiB
= KV pool                            ~= 25.3 GiB/card
```

Max concurrent **full 2048-tok** sequences the KV pool holds:
- MLA-only (175.5 MiB/seq):           **~147 seqs**
- MLA + DSA indexer cache (≈ +19.5 KiB/tok, `index_head_dim=128 × index_n_heads`… upper bound):
  ~214 MiB/seq → **~121 seqs**

**Conclusion:** KV at 2048 ctx fits **~120–147** concurrent full sequences. The ~58/64 ceiling is
therefore **NOT** the raw KV block budget. (KV *does* explain the C=256 collapse — see §4(b) —
because 256 full seqs need **43.9 GiB** > the 25 GiB pool.)

---

## 3. WHY the batch caps ~58 and the step balloons to 237 ms — the all-expert dequant (the real cause)

### 3a. Cross-check: batch ≈ 58 at C=128 (cited arithmetic)
At C=128 the engine step-timer drops to **`step=236.9ms fwd/s=4.22`** (`steptimer.log`, the n=400
window) while agg = **246.9 tok/s**. Tokens per decode step = `agg / fwd_per_s = 246.9 / 4.22 = 58.5`.
→ **the running decode batch fills to ≈ 58** (padded up to the exp bucket 64). At C=64, agg=89.6 with
the small-batch step still at 14.5 fwd/s → only ≈ 6 tok/step (the batch hasn't even formed yet in the
window). So the batch grows 1 → ~58 across C, and **the step time grows with it: 69 ms → 237 ms (3.4×)**.

### 3b. The growing term is the per-step all-expert int4 dequant + the all-expert GEMM
The stock all-expert op `VllmMixtureOfExpertsOpWNA16.forward` (`extension/ops.py:1485-1490`) does, on
**every decode step**:
```python
for j in range(self.num_experts):           # ALL 32 local experts, every step
    w13_list.append(self.w13_list[j].get_dequant_weight())   # int4 -> bf16
    w2_list.append(self.w2_list[j].get_dequant_weight())
htorch.core.mark_step()                      # materialize ~32 experts bf16 to HBM
return torch.ops.hpu.mixture_of_experts(x, ... w12=w13_list, w3=w2_list, ...)  # GEMM over B tokens
```
- The **dequant** materializes all 32 local experts to bf16 each step (the documented bandwidth pole).
- The **`mixture_of_experts` GEMM** runs those 32 experts over the **B-token batch** → its cost scales
  with B. That is the 69 ms → 237 ms growth, confirmed independently by the M0 Kineto trace
  (`memory/glm52-single-stream-rootcause.md`): *"the 195 ms is MoE-EXPERT-GEMM-compute-bound… top-2 =
  fused_kernel D2_bf16 + D1_bf16 (the gate_up+down EXPERT GEMMs) = dominant real compute"* and
  *"the kernel dequants all 32 experts/rank every layer, routing-independent."*

The `CONCURRENCY_READY_v2.md` model (`agg ≈ B × 14.4 tok/s`, "the 69 ms host step amortizes across the
batch") is **falsified by this sweep**: fwd/s does **not** stay at 14.4 as B grows — it drops to
**4.22** at B≈58. The step is not a fixed host cost; it is batch-scaling device compute. The "972 @
batch-256" in memory was an **incidental, short-context, already-resident** peak (`single-stream-
rootcause.md:10`), not a config that reproduces under a real 2048-ctx concurrency ramp.

### 3c. Why the `_co` / BSGT1 / KBUCKET "fix" in `timed3` does NOTHING here
The whole point of `HPU_MOE_ROUTED_BSGT1=1` + `KBUCKET` is to gather only the **K** distinct experts a
small batch routes to, instead of all `E`. But `K` is sized by `_routed_bsgt1_K` (`moe_wna16_hpu.py:175`):
```python
base = _ROUTED_KBUCKET.get(int(T), int(T) * int(top_k))   # KBUCKET = {1:8,2:8,4:16,8:32}
return max(top_k, min(E, base))                            # clamped to [8 .. E=32]
```
- For the actual running batches (T = 16, 32, **58**, 64): `T` is **not** in the bucket dict → `base =
  T*top_k = 58*8 = 464` → clamped to `min(E=32, 464) = 32`. **K = 32 = E = ALL local experts.**
- The KBUCKET's own `8:32` entry literally sets K=32=E (all-expert) for T=8.
- Source says it outright (`moe_wna16_hpu.py:147`): *"No win at large T (K==T*top_k == the all-pick
  count)"*, and (`:289`) *"the MTP bs>=2 decode regime (tokens*top_k > HPU_MOE_ROUTED_K disables the
  routed gather, so the **all-expert path is what runs**)."*

This is mathematically irreducible at concurrency: with B≥4 tokens each picking 8 of 32 local experts,
the **union approaches all 32**, so all-expert *is* the correct set. Routing cannot shrink it. ⇒
**`HPU_MOE_ROUTED_BSGT1` / `KBUCKET` / `SEQ_OFFSET_CLONE` cannot raise the concurrency ceiling.** They
were a single-stream / MTP-verify lever and are inert for batch-fill. (`HPU_MOE_FUSED_OP=1` is likewise
T==1-only; `CONCURRENCY_READY_v2.md:101` confirms it is "HARMLESS… never taken at c>1.")

### 3d. The discriminator verdict, reconciled
AIP sits at **25–36%** and idle-subtracted host-CPU at **2.4–3.2 cores** across C=16…128 — neither
device-saturated (>70%) nor host-bound (the spin floor is already subtracted). That is exactly the
`conc_discriminator.py:149` "**DEVICE-SERIAL/microbatch → batch not filling engines**" regime: the MME
is busy only ~30% because the **TPC int4 dequant starves it** (`DEVICE_WALL_DIG`: *"MME idle 72% …
starved by the TPC dequant, not an HBM read-stall"*). The batch can't fill the MME because each step's
dequant+GEMM is the serial pole.

---

## 4. WHY C=256 collapses to 64/256 (two compounding causes, quantified)

From the run log (`run_conc_sweep_v2_20260622_122552/run.log`): at C=256, `warm: 64/256 streams
decoding, in_flight=256, tok=64 after 90.1s`. All 256 were *admitted/opened* (`in_flight=256`) but only
**64 ever emitted a first token** in 90 s. Note the 122855 run reached `started=128/128` at C=128 — so
sequences **do** admit and decode; there is **no hard 64 in the scheduler** (`HPUAsyncScheduler`
delegates batching to upstream `AsyncScheduler`, governed by `max_num_seqs=256`). The collapse is:

- **(b) KV exhaustion at 2048 ctx (the hard limit on admitted seqs).** 256 full sequences need
  **43.9 GiB** of KV; the pool is **~25 GiB** → only **~120** can ever hold a block. The rest sit in
  WAITING and never produce a first token. This is the dominant cause of "only N/256 stream."
- **(a)/(d) Slow-ramp under the ballooning all-expert step.** As the running batch climbs past ~100,
  the all-expert step grows further (237 ms at B=58, larger at B>100), so the ramp to the 80% quorum
  (204 of 256 streams emitting ≥1 token, `conc_discriminator.py:149` `quorum`) cannot finish inside
  the 90 s `--warm` window → `no_steady_decode=True`, agg read as a meaningless 4.8.

It is **not** (c) "the bs>1 `_co` fused path failing to engage" in the sense of a *bug* — the `_co`
path is *working as designed* and that design **is** all-expert at this batch (§3c). It is **not** a
prefill-token-budget starvation either: 256 × ~60-token prompts ≈ 15 k tokens fit the
`max_num_batched_tokens=16384` budget in ~1 step, so first-token is gated by KV blocks, not prefill.

---

## 5. RANKED concurrency-fill fixes (expected throughput delta, exact env, on-card test)

The ceiling is the **per-step all-expert MoE cost growing with batch**. Two independent axes raise it:
**(A) make the per-step MoE cheaper so the step stays flat** (fp8), and **(B) let more sequences admit
+ ramp** (KV headroom via shorter ctx). They stack.

### RANK 1 — the FUSED fp8 op via `HPU_MOE_FP8_FUSED=1` (ALREADY WIRED — just run the prepared arm)
**Why:** `HPU_MOE_FP8_FUSED=1` (requires `HPU_MOE_FP8_EXPERTS=1`) routes the MoE to the GC-captured,
SRAM-resident custom op `torch.ops.hpu_moe_ext_fp8.fused_expert_fp8` (`moe_wna16_hpu.py:306-319`,
`fp8_routed_moe.py:553,706`). That op fuses, **in one captured recipe per expert**: int4→bf16 dequant →
self-consistent bf16→fp8 cast → **two native fp8 MME GEMMs** → silu → router-weight fold. Vs the stock
int4 all-expert op (`ops.py:1485` — a per-step Python dequant of all 32 experts into a bf16 list +
`mark_step`), this has **zero per-step dequant/cast and zero per-expert mark_step** and runs the
dominant expert GEMM at ≈2× MME (fp8). That directly flattens the 237 ms step that caps the batch.
At concurrency the op's `K=None` regime computes all E local experts in fp8 (`fp8_routed_moe.py:731`),
which is exactly the all-expert set the batch needs — but in fp8, in one recipe each.
**No OOM / no free-int4 needed:** the fused op consumes the **LIVE int4 weights** (dequants in-graph),
so it **keeps int4 resident** and does NOT build the separate ~90 GB resident-fp8 tensors
(`fp8_routed_moe.py:578`). So `HPU_MOE_FP8_FREE_INT4=0` is correct here and KV headroom is unchanged
from the int4 control. (This corrects the earlier "fp8 OOMs / 3.3× slower" finding — that was the
**slow per-expert `fp8_allexpert_moe` Python loop** + resident-fp8 path, `fp8_routed_moe.py:454,555`,
which `HPU_MOE_FP8_FUSED=1` explicitly replaces.)
**Already prepared:** `models/glm52-fp8routeb-timed.env` is **byte-identical to the int4 control except**
it adds `HPU_MOE_FP8_EXPERTS=1 HPU_MOE_FP8_FUSED=1 HPU_MOE_FP8_FREE_INT4=0` (same ctx 2048, mns 256,
util 0.9, step-timer on). It is the perfect A/B partner and is **STEP 1 of `run_conc_sweep_v2.sh`** —
no new env file or code change is required to test RANK 1.
**Expected:** step stays ≈ 69–110 ms as the batch grows (instead of 237 ms at B≈58) → agg roughly
**1.4–3.6× the int4 ceiling at the knee** (M3 fp8-route-b precedent = **89 tok/s @ c50**, ~3.6× int4;
`CONCURRENCY_RESWEEP_READY.md` target ~1300–1800 @ c256). Concretely **C=128 ≈ 247 → ~500–900 tok/s**
and AIP rising toward ≥60–70% (discriminator flips to "DEVICE-bound"). C=256 still needs RANK 2 (KV) to
admit all 256.
**Env (already exists — `models/glm52-fp8routeb-timed.env`; NO change needed for the A/B):**
```
HPU_MOE_FP8_EXPERTS=1  HPU_MOE_FP8_FUSED=1  HPU_MOE_FP8_FREE_INT4=0   # fused fp8 op, int4 kept resident
(everything else byte-identical to glm52-conc-timed3: ctx 2048, mns 256, util 0.9)
```
**On-card test (ORCHESTRATOR, on the box — serial, NO reboot) — already scripted in run_conc_sweep_v2.sh STEP 1:**
```
cd $HOME/AI
./containers.sh on glm52-fp8routeb-timed     # wait health 200 (~190s)
# fp8 ENGAGEMENT GATE (lazy op loads on FIRST decode forward, so drive traffic THEN grep):
for i in 1 2 3 4; do curl -s http://<SERVER_IP>:8000/v1/completions \
  -H "Authorization: Bearer <KEY>" -H "Content-Type: application/json" \
  -d '{"model":"glm52","prompt":"warm fp8 (req '$i')","max_tokens":48,"temperature":0,"ignore_eos":true}' -o /dev/null; done
sleep 5
docker logs vllm-glm52-fp8routeb-timed 2>&1 | grep -c "loaded FUSED fp8 op torch.ops.hpu_moe_ext_fp8.fused_expert_fp8"  # expect ~8 (one/TP worker), >=1 passes
bash mmel/conc_sweep.sh --cname vllm-glm52-fp8routeb-timed --api <SERVER_IP>:8000 \
     --key <COMMON_ENV_API_KEY> --model glm52 --levels 1,16,64,128,256 --warm 120 --win 30 --tag fp8routeb
./containers.sh off glm52-fp8routeb-timed     # release gate: 8x768 before any next serve
# PASS = step-timer stays ~flat as C rises (NOT 69->237) AND agg climbs ABOVE the int4 ~247@C128 with AIP>=60%.
```
(Or just run the whole prepared A/B: `bash mmel/run_conc_sweep_v2.sh` — STEP 0 = int4 control, STEP 1 =
this fp8 arm, with the gates/teardown/8×768 release baked in.)

### RANK 2 — lower `--max-model-len` to raise the KV admitted-seq budget (un-collapse C=256)
**Why:** the C=256 collapse is KV-block exhaustion at 2048 ctx (§4b: 256 seqs need 43.9 GiB > 25 GiB
pool). KV per seq is **linear in ctx**: dropping `--max-model-len 2048 → 1024` **halves** per-seq KV
(175.5 → 87.75 MiB) → the pool then holds **~240–290** seqs → all 256 can admit and ramp. This is the
single change that lets C=256 stop reading 64/256.
**Expected:** by itself (still int4 all-expert) it does **not** raise the per-step ceiling, but it
**lets the batch actually reach ~120–250** instead of stalling, so the int4 curve climbs further before
the step-growth wall — C=256 should move from `agg=4.8 (64/256)` to a **real** number (`started→256/256`).
The big throughput jump comes from stacking with RANK 1 (fp8 keeps the step flat for that larger batch).
**Env:** in the RANK-1 file (or a standalone int4 `glm52-conc-ctx1k.env` = `timed3` +) change
`--max-model-len 2048` → `--max-model-len 1024` (or `512` if you also enable fp8 and need the headroom).
`--max-num-batched-tokens` can stay 16384 (still ≥ 256× a short prompt).
**On-card test:** same `conc_sweep.sh` invocation; **PASS = `started=256/256` at C=256** (no
`no_steady_decode`) and the KV no longer OOM-preempts (grep container log for `preempt`/`KV cache`).

### RANK 3 — pre-set the decode-BS bucket so batch-fill hits a pre-compiled recipe (latency, not ceiling)
**Why:** with the exp default the batch is padded to the nearest of {…,32,64,128,256}; a 58-token
batch runs the **64** recipe and a mid-stream batch growth JIT-compiles a new bucket. Pinning the grid
(`VLLM_DECODE_BS_BUCKET_*`) avoids the JIT stalls and tightens the padding. **This does not raise the
ceiling** (the ceiling is the all-expert step, §3) — it only removes ramp jitter and was the *wrong*
fix that crashed `timed2` when over-eager (288-graph warmup OOM at engine init). Keep it modest.
**Env (append to the chosen file):**
```
VLLM_DECODE_BS_BUCKET_MIN=1  VLLM_DECODE_BS_BUCKET_STEP=32  VLLM_DECODE_BS_BUCKET_MAX=256
# do NOT add the full BLOCK bucket grid (that is what crashed timed2: ~288 warmup graphs at init)
VLLM_SKIP_WARMUP=false        # only if startup time allows; else keep true and accept first-hit JIT
```
**Expected:** smoother ramp to quorum at C≥64 (helps the *measurement* reach steady decode), +0–5% agg.
**On-card test:** same harness; PASS = no `Generated N decode buckets` recompile mid-stream in the
container log during the window, and quorum reached faster (`warm: …/C streams decoding` time drops).

### RANK 4 — `(max-model-len, gpu-memory-utilization)` fine-tune (squeeze the last admitted-seq headroom)
**Why:** RANK 1 (`HPU_MOE_FP8_FUSED=1`) keeps int4 resident, so KV headroom is unchanged from the int4
control — RANK 2 (ctx) is the main KV lever. This rank is just a small grid on
`(--max-model-len, --gpu-memory-utilization)` (e.g. ctx ∈ {512, 768, 1024} × util ∈ {0.90, 0.92, 0.94})
to push the admitted batch as close to `max_num_seqs=256` as fits without OOM-preempt. A **tuning knob
on top of RANK 1+2**, not a separate mechanism. (Only if you instead try the *resident*-fp8 variant —
`HPU_MOE_FP8_FUSED=0`, ~90.6 GB/card — does `HPU_MOE_FP8_FREE_INT4=1` + a short ctx become mandatory;
that variant is slower per the loop finding and is not recommended.)
**On-card test:** sweep the two values; PASS = highest `started=256/256` agg at C=256 with no OOM-preempt.

---

## 6. The exact top-fix env + on-card command (RANK 1 + RANK 2 stacked — the recommended run)

RANK 1 needs **no new env** — `models/glm52-fp8routeb-timed.env` already carries the fused-fp8 flags.
To **stack RANK 2** (ctx → 1024 so C=256 admits all 256 under the fused-fp8 arm), make ONE off-card
copy `models/glm52-fp8routeb-ctx1k.env` = `glm52-fp8routeb-timed.env` with a single edit:
```
# (MODEL_ENV unchanged: HPU_MOE_FP8_EXPERTS=1 HPU_MOE_FP8_FUSED=1 HPU_MOE_FP8_FREE_INT4=0 + step-timer)
VLLM_ARGS: change  --max-model-len 2048  ->  --max-model-len 1024   # halves per-seq KV -> ~240+ seqs fit
           (keep --max-num-seqs 256 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.9)
```
(Test RANK 1 alone first with the **unmodified** `glm52-fp8routeb-timed` — §5 RANK 1 command — to
isolate the fp8 step-flattening win before changing ctx.)

On the box (ORCHESTRATOR — serial, 8×768 idle pre-flight, NO reboot, release gate after):
```
cd $HOME/AI
# pre-flight: cards idle
hl-smi --query-aip=index,memory.used --format=csv,noheader | grep -c '768 MiB'   # must be 8
./containers.sh on glm52-fp8routeb-ctx1k
#   wait health 200 (~190s): curl -s -H "Authorization: Bearer <KEY>" http://<SERVER_IP>:8000/health
# fp8 ENGAGEMENT GATE — drive 4 decode reqs + 5s flush, THEN grep (the op loads lazily on 1st forward):
for i in 1 2 3 4; do curl -s http://<SERVER_IP>:8000/v1/completions \
  -H "Authorization: Bearer <KEY>" -H "Content-Type: application/json" \
  -d '{"model":"glm52","prompt":"warm fp8 (req '$i')","max_tokens":48,"temperature":0,"ignore_eos":true}' -o /dev/null; done
sleep 5
docker logs vllm-glm52-fp8routeb-ctx1k 2>&1 | grep -c "loaded FUSED fp8 op torch.ops.hpu_moe_ext_fp8.fused_expert_fp8"  # >=1 passes (~8 ideal)
# the decisive sweep (longer warm for the high-C ramp):
bash mmel/conc_sweep.sh --cname vllm-glm52-fp8routeb-ctx1k --api <SERVER_IP>:8000 \
     --key <COMMON_ENV_API_KEY> --model glm52 --levels 1,16,64,128,256 --warm 120 --win 30 --tag fp8ctx1k
./containers.sh off glm52-fp8routeb-ctx1k
for i in $(seq 1 36); do sleep 5; \
  [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader | grep -c '768 MiB')" = 8 ] && break; done
```

**PASS criteria (triple-check rule — re-run the knee to confirm):**
1. **Step stays flat** as C rises (steptimer `step` ≈ const, NOT 69 → 237 ms). This is the direct proof
   the all-expert dequant pole is gone.
2. **agg climbs past the int4 ~247@C128 ceiling** and **`started=256/256` at C=256** (no
   `no_steady_decode`).
3. **AIP rises toward ≥60–70%** and the discriminator verdict flips from "DEVICE-SERIAL/microbatch" to
   "DEVICE-bound" — confirming the batch now fills the MME.
4. Fabric deltas clean on socket-0 (`fabric.log` t0 vs t1), no KV `preempt` in the container log, clean
   8×768 release.

---

## 7. What will NOT raise the ceiling (so it isn't retried)

- **`HPU_MOE_ROUTED_BSGT1` / `HPU_MOE_ROUTED_KBUCKET` / `HPU_MOE_ROUTED_SEQ_OFFSET_CLONE` / `_co`** —
  inert at concurrency; K saturates to E=32 (all-expert) for T≥4 (§3c, `moe_wna16_hpu.py:147,289`).
  The whole premise of `timed3` over the plain int4 control is a no-op for batch-fill.
- **Raising `--max-num-seqs` past 256** — 256 already exceeds what the 2048-ctx KV admits (~120); the
  bottleneck is below it.
- **Raising the decode-BS bucket MAX** — already effectively 256 via the exp default; not a cap.
- **The slow `fp8_allexpert_moe` per-expert Python loop** (`HPU_MOE_FP8_EXPERTS=1` *without*
  `HPU_MOE_FP8_FUSED=1`, + the resident-fp8 build) — 3.3× slower at bs=1 and ~90 GB/card OOM risk
  (`single-stream-rootcause.md`, `fp8_routed_moe.py:454,578`); use `HPU_MOE_FP8_FUSED=1` (RANK 1, the
  captured fused op against live int4) instead — that is what `glm52-fp8routeb-timed.env` already sets.
- **The full decode BLOCK bucket pre-warm grid** (`timed2`) — crashed engine-core init with ~288
  warmup graphs; not needed (the agg=0 it "fixed" was a harness window bug, now fixed in
  `conc_discriminator.py`).
- **Async-scheduling / collective byte-reduction** — already on / latency-bound; the M0 trace shows
  collectives are 0.2% of compute.

---

### Evidence index (files cited)
- Sweep results: `mmel/conc_sweep_int4_20260622_122855/{SUMMARY.txt,discriminator.json,steptimer.log}`,
  `mmel/conc_sweep_int4_20260622_090000/{SUMMARY.txt,discriminator.log}`,
  `mmel/run_conc_sweep_v2_20260622_122552/run.log`
- Config: `models/glm52-conc-timed3.env`, `models/glm52-fp8routeb-timed.env`,
  `mmel/run_conc_sweep_v2.sh`, `mmel/conc_sweep.sh`, `mmel/conc_discriminator.py`, `containers.sh`,
  `common.env`
- Model: `/mnt/fastmodels/GLM-5.2-int4-experts-AutoRound/config.json`
- In-image source (card-free `docker run --entrypoint bash vllm-gaudi:next`):
  `vllm_gaudi/extension/features.py` (bucketing default), `extension/bucketing/exponential.py` +
  `padding_aware.py` + `common.py` (decode bucket gen), `v1/worker/hpu_worker.py` +
  `v1/worker/hpu_model_runner.py` (MLA KV spec), `v1/core/sched/hpu_async_scheduler.py` (scheduler),
  `extension/ops.py:1485` (the stock all-expert per-step int4 dequant loop)
- `hpu-moe-ext/hpu_moe_ext/moe_wna16_hpu.py` (the routed/_co/KBUCKET gate `:147,289`; E=32 `:292`;
  all-expert at T≥4; the `HPU_MOE_FP8_FUSED` flag `:306-319`),
  `hpu-moe-ext/hpu_moe_ext/fp8_routed_moe.py:454,553,578,706,731` (slow loop vs the captured fused
  fp8 op `fused_expert_fp8` = RANK 1)
- Prior digs (corroboration): `mmel/CONCURRENCY_READY_v2.md`, `mmel/DEVICE_WALL_DIG.md`,
  `mmel/STACK_COLLAPSE_MAP.md`, `memory/glm52-single-stream-rootcause.md`
