# GLM-5.2 @ 128k — Compression / Capacity Plan (off-box analysis, 2026-06-30)

**Goal:** serve GLM-5.2 at the *real* workload — **128k context, ~30 concurrent, normally
short/quick requests, occasional 128k** — maximizing **CAPACITY** (how much long context fits),
not per-token speed (speed is vendor/stack-walled on this Gaudi-2 build; see the memory family
`glm52-*`). This is an **analysis-only** document (co-tenant Qwen serve is on the cards — nothing
here touches the box). All numbers are card-free math grounded in the live config + prior on-card
runs; every accuracy claim cites where it was measured, and prior "deaths" are cited honestly.

---

## 0. TL;DR — the ranked capacity plan

| Rank | Lever | Capacity gain (128k) | Feasibility on THIS stack | Accuracy risk |
|---|---|---|---|---|
| **#1** | **fp8-KV** (`--kv-cache-dtype fp8_inc`) | **~2.0× KV** → 2.7 → **5.1 concurrent 128k** @ same pool; or frees ~15.7 GiB/card | **DROP-IN. Already wired + on-card-validated WIN** (ledger 6/27: "2× KV pool, parity thru c1-64, coherent, near-lossless"). Zero new code. | **Very low.** e4m3 floor ~2.8-3.2e-2 attn-relNorm (CPU oracle, `FP8_KV_DESIGN.md`); on-card coherent. Precedent Kimi-K2.7 + Qwen. |
| **#2** | **Push `gpu-memory-utilization` 0.76→0.90** + `max-model-len` 1024→131072 | Redeploys ~14 GiB/card idle → +~45% pool (stacks under #1) | **DROP-IN** (config only). | None (pure sizing). |
| **#3** | **int4-KV on the MLA latent (TurboQuant-style, rotated)** | ~3.95× KV → **~9 concurrent 128k** @ same pool (≈2× beyond fp8) | **NEEDS INTEGRATION** — new OpBackend store/read kernel on the 576-latent + gate patch + cache-spec plumbing (~1.5-3 kernel-wks). No drop-in path. | **MEDIUM-HIGH on GLM.** Plain int4 on the latent = 10-29% relerr (`m3-arch-size-verdict`); TurboQuant's rotation *may* rescue it but is UNPROVEN on MLA. Needs a real-data needle/perplexity gate. |
| — | **~2-bit KV (Kitty/int2)** | ~7-8× KV | Needs integration | **DEAD** — catastrophic (0.7-0.82 err both models; `m3-arch`). Do not pursue. |
| — | **Weight compression to free KV room** (sub-int4 / mixed 2.5-3bit experts) | ~7-12 GiB/card IF it worked | Mostly **DEAD** ("experts incompressible", round4) | High + low ROI. Dominated by #1+#2. |

**Bottom line:** the entire realistic capacity win for the 30-concurrent/occasional-128k workload
is **#1 (fp8-KV) × #2 (util+model-len)**, both **already built / config-only**, giving **~7 concurrent
128k requests per card-set** with near-zero quality cost. int4-KV/TurboQuant is a real *second-tier*
~2× on top, but it is a **multi-week kernel build with a real GLM-specific quality risk** and is only
worth it if a measured run shows you need **>7 simultaneous 128k** or you push toward **256k-1M**.

---

## 1. The measured baseline — and a discrepancy to flag honestly

Task states the champion "serves with fp8 KV" and measures "~31.4 GiB/card KV pool = 375,040 tokens
(~2.9× 128k)". **Those two facts are inconsistent, and the math says the 375,040 number is a *bf16*-KV
measurement:**

- 31.4 GiB ÷ 375,040 tok = **89,895 B/tok**, which is *exactly* the **bf16** MLA-latent cost
  (78 layers × 576 × 2 B = **89,856 B/tok**). fp8 would be ~45 KB/tok → ~745k tokens in the same 31.4 GiB.
- The likely-deployed/measured champion `glm52-conc-bsgt1.env` has **no `--kv-cache-dtype` flag** =
  **bf16 KV** (confirmed by round4 memory: *"the live champion runs BF16 KV today"*). The newer
  `glm52-triple-c128.env` *does* set `fp8_inc`, but the "375,040" pool figure predates it.

**Consequence (good news):** fp8-KV is not "already spent" — it is an **un-banked ~2× capacity lever**
that is already coded, gated-open for MLA, and on-card-validated. The "375,040 / 2.9×128k" is the
**bf16 floor**; turning fp8-KV on is a clean doubling.

**Config contract (from `config.json`, via `FP8_KV_DESIGN.md`):** 78 hidden layers, all MLA;
`kv_lora_rank=512` + `qk_rope_head_dim=64` = **576-wide latent / token / layer**; `block_size=128`;
`num_kv_heads` in the MLA spec = **1** ⇒ the latent **cannot shard across TP=8 → it is REPLICATED on
every card** (this is why "per-card KV pool" *is* the total system token capacity, and why the
`KV-latent-TP` sharding idea was killed in round4 — sharding a 512-d latent forces a per-step
all-reduce). Weights ~45-50 GiB/card (experts int4 W4A16-g128 ~46.75, fp8 non-expert ~2.75), leaving
the rest of the 96 GB for the replicated KV pool + graph reserve.

---

## 2. KV math at 128k (the capacity arithmetic)

Per-token latent cost (whole model, replicated per card) and what each precision buys:

| Cache precision | B/token (latent, +scale) | KB/tok | vs bf16 | Tokens / GiB-card |
|---|---|---|---|---|
| **bf16** (today's floor) | 89,856 | 87.8 | 1.00× | ~11,943 |
| **fp8 e4m3** (`fp8_inc`) | 45,240 | 44.2 | **1.99×** | ~23,741 |
| **int4** (rotated latent) | 22,776 | 22.2 | **3.95×** | ~47,222 |
| int2 (DEAD) | 11,544 | 11.3 | 7.78× | ~93,000 |
| + DSA index-K (bf16, **separate, NOT quantizable**) | 5,376 | 5.2 | — | fixed adder (~6% of latent), grows w/ ctx |

**Concurrent full-128k requests** (incl. the bf16 DSA index-K adder), at two KV-pool budgets:

| Pool | bf16 | **fp8** | int4 |
|---|---|---|---|
| **31.4 GiB/card** (today's measured pool) | 2.70 | **5.08** | 9.14 |
| **~45 GiB/card** (push util 0.9 + reclaim the 14 GiB idle) | 3.87 | **7.28** | 13.1 |

Per-request 128k KV cost: **bf16 ≈ 11.6 GiB, fp8 ≈ 6.2 GiB, int4 ≈ 3.4 GiB** per card (each ~0.66 GiB
of that is the un-quantizable index-K).

### The workload, concretely (30 concurrent, normally short, occasional 128k)

- **30 short reqs** (say avg 3k ctx) = ~90k tokens = **~7.7 GiB bf16 / ~3.9 GiB fp8** — trivial either way.
- The design point is the **occasional 128k**. Realistic peak "28 short @3k + 2×128k" = ~346k tokens:
  - **bf16 pool (375k):** *barely* fits, **zero headroom**; a 3rd simultaneous 128k (≈477k) **OOMs/preempts**.
  - **fp8 pool (745k):** fits with **huge headroom** — comfortably absorbs **~5 simultaneous 128k + 30 short**.
- So **fp8-KV is the enabler** for "30 concurrent with occasional 128k." bf16 is on the edge; int4 is
  overkill for this workload (only needed for many-simultaneous-128k or 256k-1M).

---

## 3. MLA advantage — why 128k fits at all

GLM-5.2 declares `num_attention_heads=64`, `num_key_value_heads=64`, qk head-dim 256 (192 nope + 64
rope), `v_head_dim=256`. As a **plain-MHA** model that KV would be 64×(256+256)=**32,768 elem/tok/layer**.
MLA instead caches the **576-wide latent** (kv_lora 512 + rope 64):

- **MLA vs full-MHA-equivalent = 32,768 / 576 = 56.9× smaller KV.**
- Whole-model, bf16: MHA ≈ **4.88 MB/token** vs MLA **87.8 KB/token**.
- At 128k / request (replicated per card): **MHA ≈ 639 GB (impossible)** vs **MLA ≈ 11.5 GB**.
- Even vs an aggressive **GQA-8** model (8 KV-heads × 128, ~like Llama-70B): ~312 KB/tok →
  **~41 GB / 128k-request**; MLA is still **~3.6× smaller**, i.e. a GQA-8 model would fit **<1**
  concurrent 128k in the same pool where MLA fits 2.7 (bf16) / 5.1 (fp8).

**MLA is the reason 128k is even tractable on Gaudi-2**, and it is *multiplicative* with fp8/int4-KV
(they quantize the already-56.9×-smaller latent). Picking GLM-5.2 (MLA) over an MHA/GQA base is itself
the single biggest "capacity compression" decision — already made. (Corollary: **M3 is worse for
max-context** — GQA raw-KV, no latent, ~1.75× heavier, OOMs first; `m3-arch-size-verdict`.)

---

## 4. Ranked capacity options — detail

### #1 — fp8-KV (`--kv-cache-dtype fp8_inc`) — SHIP THIS
- **(a) Capacity:** exactly **1.99×** the latent (page bytes: bf16 147,456 → fp8 73,728 per block,
  `glm52-fp8kv.env`). 2.70 → **5.08 concurrent 128k** at the measured pool; or hold today's 375k
  tokens and **free ~15.7 GiB/card**.
- **(b) Feasibility: DROP-IN.** Path is already wired for MLA and engages automatically when
  `kv_cache_dtype=='fp8_inc'` (`oot_mla.py`, `extension/utils.py` `VLLMFP8KVCache`; no QUANT_CONFIG).
  **On-card validated WIN** (ledger 6/27, `glm52-bsgt1-fp8kv`: *2× KV pool, parity throughput c1-64,
  coherent/near-lossless*; also inside the `glm52-triple` champion's "2× envelope"). Already the
  intended champion flag.
- **(c) Accuracy: very low risk.** e4m3 physical floor (3 mantissa bits): CPU oracle attn-output
  relNorm 2.8-3.2e-2, all gates green (`FP8_KV_DESIGN.md` §4); on-card coherent. **Not** an accuracy
  *win* — a memory/context play at the fp8 floor. Precedents: Kimi-K2.7 (MLA, 1T) + Qwen3.6 fp8-KV 100%.
- **Caveat:** the only known fp8-KV wart was a **c128 cold prefill-OOM** (ledger 196) — a *high-
  concurrency* issue, **irrelevant at max-num-seqs 30**. The DSA indexer K-cache stays bf16 (needle
  recall unaffected).

### #2 — util 0.76→0.90 + max-model-len 1024→131072 — SHIP THIS (config only)
- Weights are fixed (~45-50 GiB/card); everything else is KV. At util 0.90 on 96 GB ≈ 86 GiB usable −
  ~50 weights ≈ **~36 GiB KV** (fp8) → ~840k tokens → **~6.8 concurrent 128k**. Reclaims the ~14 GiB
  currently idle. `max-model-len` **must** become 131072 (the current 1024 caps a single request to
  1024 tokens — wrong for the 128k use).

### #3 — int4-KV on the MLA latent (TurboQuant-style) — FUTURE, gated
- **(a) Capacity:** ~**3.95×** the latent (≈2× beyond fp8) → **~9 concurrent 128k** at the measured
  pool, ~13 at 45 GiB. This is the only lever that reaches "many simultaneous 128k" / true 1M headroom.
- **(b) Feasibility: NEEDS INTEGRATION (multi-week).** See §5 (TurboQuant) — no drop-in path exists;
  the sub-fp8 gate is closed on HPU and the store/read kernel + cache-spec plumbing must be built for
  the **576-latent** shape (the existing kernel is M3/GQA-shaped, not reusable as-is).
- **(c) Accuracy: MEDIUM-HIGH on GLM.** *Plain* int4 on the MLA latent costs **10-29% relerr under
  peaky attention** — the latent is a **dense low-rank bottleneck up-projected ×56**, so it has no
  redundancy to spend (`m3-arch-size-verdict`; this is why int4-KV is "GREEN on M3 / quality-RISKY on
  GLM"). TurboQuant's rotation is *designed* to fix exactly this (spread the peaky energy so scalar
  quant is near-optimal) and **might** pull GLM into the safe zone — but that is **unproven on MLA**
  and must pass a real-data needle + perplexity gate before shipping. Honest status: real upside,
  real risk, not free.

### int2 / sub-int4 KV — DEAD
Catastrophic error both models (0.7-0.82 recon; `m3-arch`; ledger 115 "sub-int4 at SS NOGO"). The
2-bit-value information floor is ~0.7 rel even with ideal scaling (TurboQuant CPU test comment). Skip.

---

## 5. TurboQuant — what it is, and portability to THIS stack

**What it is (verified):** **TurboQuant** (Google, arXiv **2504.19874**) is a **data-oblivious KV-cache
quantizer**: apply a random rotation (the vLLM impl substitutes a cheap structured **Walsh-Hadamard
transform**) so every coordinate marginal becomes ~Gaussian, then a **single per-vector scalar scale**
quantizes near the information-theoretic optimum — **calibration-free**. It is a **KV-quant method**
(storage/HBM), *not* a weight quantizer. Merged into **vLLM core 2026-04** (PR #38479, grouped modes
#39890), **CUDA/ROCm only**. Preset modes (ref impl `turboquant_kv_ref.py`, review
`quant-kv-turboquant.md`):
- **`k8v4`** = fp8 K / **int4 V** — the "safe knee," near-lossless (NIAH 0.997, GSM8K −0.3..−4pt), ~2.6× vs bf16.
- `4bit_nc` (4b K+V) ~3.8×; `k3v4_nc` (3b K/4b V) ~4.3×; **`3bit` = quality CLIFF (avoid)**; 2-bit (Kitty) avoid.
- Research consensus: **values dominate sub-4bit loss** → keep V ≥ 4-bit, K can be fp8/lower.

**Is it portable to this stack (vllm-gaudi + our hpu-moe-ext OpBackend int4/fp8 kernels)?**
**NOT drop-in — it needs a kernel build, and the existing one does not fit GLM.** Three hard facts:

1. **Gaudi-2 gate:** `HpuPlatform.is_kv_cache_dtype_supported` accepts **`fp8_inc` only**. Sub-fp8
   requires an out-of-tree gate monkeypatch (`platform_patch_kvq.py` exists, `KVQ_DTYPES =
   turboquant_k8v4/k8v2`, but **`KVQ_READY=False`** and **`WIRE_INSTALLED=False`** — a deliberate NO-OP
   until the store/read path is on-card-validated, mirroring the DSA_READY gate).
2. **Gaudi-2 MME has no int4/int8 matmul — FP8 is the native compute floor.** So a sub-fp8 KV on Gaudi
   can **only save HBM bytes**; K/V must **dequant to bf16 (or repack to fp8) before SDPA**, adding TPC
   work on every read. This matches TurboQuant's own storage-only design (the *algorithm* ports), but
   the **rotation must fuse into store/load or the per-read WHT becomes a tax** that can eat the
   bandwidth win on a host/sync-bound box — the #1 measurement risk (`quant-kv-turboquant.md` §3).
3. **The already-built kernel is M3/GQA-shaped, not GLM/MLA.** In the M3 worktree there IS a real
   TurboQuant OpBackend build — `kv_rotate_quant` + `kv_dequant_unrotate` (.cpp/.h), a CPU parity
   oracle (all-pass), an on-card test (GATED, never run). But it operates on **raw per-head K,V at
   head_dim=128** (WHT on a power-of-two head). **GLM uses MLA**: there is **no separate K/V** — one
   **576-wide latent** serves both (absorbed). So `k8v4`'s "fp8 K / int4 V" split **does not map** to
   MLA; you would build a *new* variant that rotates the **512-d kv_lora latent** (pad 576→1024 for the
   WHT) and int4s it, keeping the 64-d rope slice fp8. That is a from-scratch kernel + the "hardest
   plumbing" (paged cache-spec to a packed layout), ~1.5-3 kernel-weeks (`quant-kv-turboquant.md` §3).

**Drop-in ranking:**
- **fp8_inc KV** — *fully drop-in* (native, gated-open, validated). ← the KV answer for this workload.
- **TurboQuant k8v4 on M3 (GQA)** — *kernel exists, on-card-unvalidated* (build it if M3 ever needs >fp8).
- **TurboQuant on GLM (MLA)** — *needs a new latent-shaped kernel* + the GLM quality gate; **not
  portable as-is.** Highest capacity ceiling, highest effort/risk.

**Verdict (matches the prior review):** *Ship fp8_inc now; do not build sub-fp8 KV until a measured run
proves the box is HBM-KV-bound at the target* (e.g. "we need 8+ simultaneous 128k and fp8 OOMs"). When
that trigger fires, port **k8v4** (fp8 K + 4-bit V, WHT, calibration-free) — never 2-/3-bit values.

---

## 6. int4-KV "DEAD" — why, and re-viability for CAPACITY

**Why it died (cited):** `int4-KV — NOGO — superseded by fp8-KV ... multi-day gated kernel` (ledger 37,
6/27) and the KV-precision pre-gate (`m3-arch-size-verdict`, 6/27): on GLM the MLA latent is a **dense
low-rank bottleneck up-projected ×56**, so int4 on it costs **10-29% relerr under peaky attention** —
**GREEN on M3 (raw GQA K/V, 0.986-0.992 cos) but quality-RISKY on GLM.** So it died for **quality on
GLM specifically** — **NOT** because Gaudi can't support it (it can, via dequant-to-bf16 like
TurboQuant), and **NOT** for the speed goal (KV precision is inherently a *capacity* question).

**Was it evaluated for speed or capacity?** For **capacity** — the pre-gate is explicitly about
context/batch headroom ("nearly doubles context"). It was deprioritized because **fp8-KV already gives
a clean, near-lossless 2×** with zero kernel work, so int4's *extra* ~2× wasn't worth the quality risk +
multi-week kernel *yet*.

**Re-viability for the capacity goal:** **Conditionally yes, as the #3 lever** — but only (a) if fp8-KV
+ util (which give ~7 concurrent 128k) prove insufficient for the real workload, and (b) via the
**TurboQuant rotation** to attack the 10-29% relerr, gated on a real-data needle/perplexity dump. For a
**30-concurrent, occasionally-128k** workload, fp8-KV's ~5-7 concurrent 128k is almost certainly enough
→ **int4-KV stays on the shelf** unless the ask grows to many-simultaneous-128k or 256k-1M.

---

## 7. Weight compression "DEAD" — why, and re-viability to free KV room

**Why it died (cited):** after the round-4 push, *"every weight-compression lever died
(read-reduction / factorization / SERE / REAP / cross-layer / merge / sub-int4 — **experts
incompressible**)"* (`glm52-round4-gated-wins`). Corroborating ledger entries: per-channel re-quant
1.48× worse relErr (113); force-all-32 / topk↓ / fused-int4→MME all DEAD (125-150); **fp8-resident
experts DOUBLE HBM and OOM** (130) — i.e. moving experts int4→fp8 makes weights *bigger*, the wrong
way. The user's standing preference is a **real owned int4 checkpoint** (`prefer-real-owned-int4-quant`),
and on Gaudi int8 buys no speed at 2× size, so **int4 is already the compact weight floor**.

**Re-viability to free memory for KV (even at flat tok/s):** **Low ROI, mostly dead.**
- The one theoretical lever is **mixed 2.5-3bit experts** (ledger 73, INPROG 6/26: ~15-25% weight byte
  cut) → would free **~7-12 GiB/card**. But it was folded into the "experts incompressible" verdict,
  never validated, and sub-int4 values are exactly where quality collapses. Would need a full eval.
- Even at its *best* (~12 GiB freed) it is **dwarfed** by fp8-KV (effectively frees ~15.7 GiB *and*
  doubles the pool) + reclaiming the ~14 GiB already idle — both **safe and free**. And it carries real
  quality risk where the KV levers don't touch model weights at all.
- **Recommendation:** do **not** pursue weight compression for capacity. Bank the free HBM (util) and
  the fp8-KV 2× first; they are larger, safer, and already built.

---

## 8. Recommended 128k serve config

Capacity-first, robust at **~30 concurrent with occasional 128k**. Start from the champion
(`glm52-triple-c128.env`) and make it a *long-context* serve:

```
# CAPACITY-CRITICAL
--kv-cache-dtype fp8_inc               # #1 lever: 2× KV (near-lossless, validated). Non-negotiable.
--max-model-len 131072                 # was 1024 — REQUIRED for the 128k use
--max-num-seqs 30                      # matches the workload; caps peak KV demand
--gpu-memory-utilization 0.90          # was 0.76 — reclaim ~14 GiB idle → bigger KV pool
--tensor-parallel-size 8 --enable-expert-parallel
--block-size 128 --no-enable-prefix-caching --trust-remote-code
# WEIGHTS (unchanged, already compact): int4 experts + fp8 non-expert (HPU_FP8_OTHER_GRAFT)
# LONG-CTX COMPUTE: keep DSA on (HPU_DSA_READY=1) — top-2048-key sparsity makes 128k decode
#   tractable (index-K stays bf16; ~0.66 GiB/128k-req, does not benefit from fp8-KV).
```

Sizing check at util 0.90 (~50 GiB weights → ~36 GiB fp8-KV pool): **~840k tokens ≈ 6.8 concurrent
128k** + the DSA index-K. Comfortably covers "30 short + a few 128k."

**Throughput knobs (orthogonal to capacity — keep or drop freely):** the champion's **W4A8 monolithic**
and **depth-skip-K8** are *speed* levers. depth-skip K8 is coherent (K16 breaks) and free to keep. W4A8
monolithic had a **c128 prefill-OOM**; at **max-num-seqs 30** that risk is largely gone, but if a cold
128k prefill ever OOMs, the safe fallback is the **routed-int4 + fp8-KV** pair (`glm52-bsgt1-fp8kv`
style) which is the validated-coherent capacity config without the monolithic compile/HBM spike.

**Caveats to verify on-card (when the box is free):**
1. **128k prefill** is a single large forward — **chunked-prefill is DEAD on this stack** (RPC timeout,
   `chunked-prefill-dead-priming-marginal`), so a 128k prompt prefills in bucketed full-length passes;
   confirm the prefill bucket grid + `--max-num-batched-tokens` handle 131072 without OOM (this is a
   *prefill/compute* concern, separate from KV capacity). DSA sparsity is what keeps it tractable.
2. **fp8-KV long-ctx needle gate** (`FP8_KV_DESIGN.md` G6) — the c1-64 coherence A/B passed; a >4096-ctx
   needle-recall check at true 128k is the last unrun gate. Very likely fine (index-K is bf16), but
   it's the one honest "queued" item before declaring 128k-fp8-KV production-blessed.
3. The "375,040 / 31.4 GiB" pool is **bf16**; confirm the fp8-KV pool actually reports **~2×** blocks at
   startup (`GPU KV cache size` / `hl-smi`) — the trivial proof that #1 banked.

---

## 9. Sources (grounding)
- Live config: `/mnt/fastmodels/GLM-5.2-int4-experts-AutoRound/config.json` (78 L, latent 576, 64 q/kv
  heads, DSA index-K 21 full × 128).
- `mmel/FP8_KV_DESIGN.md` — MLA latent shape, fp8 page math (147,456→73,728 B/block), oracle gates.
- `models/glm52-fp8kv.env`, `glm52-triple-c128.env`, `glm52-conc-bsgt1.env` — flags + the bf16-vs-fp8 note.
- `Desktop/GAUDI2_TRIED_LEDGER.md` — fp8-KV WIN (30/32/163), int4-KV NOGO (37), weight-compress deaths
  (113,125-150), mixed-bit INPROG (73); `Desktop/Gaudi2_Optimization.md` L436 (baked scheme, ~50 GiB/card).
- Memory: `m3-arch-size-verdict` (int4-KV GREEN-M3/RISKY-GLM, MLA ×56, KV-precision pre-gate),
  `glm52-round4-gated-wins` (weight-compression deaths, bf16-KV champion), `glm52-m3-autoswitch-champions`.
- TurboQuant: arXiv 2504.19874, vLLM PR #38479/#39890 (CUDA-only); worktree M3 kernel + CPU oracle
  (`minimax-m3/kernel-kv/*`, `notes/reviews/quant-kv-turboquant.md`, `vllm/platform_patch_kvq.py`).
