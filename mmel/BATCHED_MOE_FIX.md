# Batched-MoE Read Amortization — bs>1 Fix, CPU Validation, Headroom (CARD-FREE)

**Date:** 2026-06-21 · **Scope:** root-cause the routed-K int4 MoE relNorm-1e11 wall at
batch>1, design + CPU-validate an amortized batched-MoE (each activated expert read ONCE
per step, reused across all its routed tokens), quantify the concurrency headroom, and
emit the on-card build + sweep. **CARD-FREE** — kernel/code + a pure-numpy CPU oracle;
nothing here is measured on the accelerator (on-card steps are §6, queued).

> **Bottom line up front (and an HONEST correction of the brief's premise).** The
> bs>1 relNorm-1e11 is a **Python** bug, not a kernel bug — already root-caused by agent
> aa33 (memory `glm52-single-stream-rootcause`) and corroborated here against the source.
> The fix (gate-widen + offset-safe feed + K-bucket) is **already substantially built**
> (`HPU_MOE_ROUTED_BSGT1` / `HPU_MOE_ROUTED_KBUCKET` in `moe_wna16_hpu.py`); it is
> CPU-validated here byte-exact at bs=4/16/64 with the read-count amortization proven.
> **BUT** the brief's headline — "read amortization unlocks ~10× toward the 13k read
> ceiling at batch-256" — does **not** hold: at GLM-5.2's 256/8 routing with **32 LOCAL
> experts/rank**, the per-rank routed union **saturates to E=32 by batch≈16**, so routed
> gather gives **~0 read reduction at high concurrency**. The stock all-expert path
> **already reads each expert once per STEP** (not per token — `ops.py:1486`), so the
> live 972 tok/s @ c=256 is **host/sync-bound (closed-bridge collective fences + AccThread
> serial recipe issue), NOT read-bound**. The read-amortization win is **real only at
> SMALL batch (bs≤8 / the MTP-verify bs=4 regime)** — there it is the forward-cut lever B,
> ~1.5–2.7×. The c=256 headroom above 972 is a **separate** host/sync lever
> (`mmel/concurrency_design.md`), orthogonal to this read fix.

Files produced (card-free):
- `mmel/batched_moe_oracle.py` — pure-numpy oracle + design validator (`--validate`).
- `mmel/BATCHED_MOE_FIX.md` — this document.

Run: `$HOME/.venvs/m3calib/bin/python $HOME/AI/mmel/batched_moe_oracle.py --validate`
(any numpy py3; `--headroom` prints only the §4 table). **Status: ALL PASS** (two seeds,
two interpreters).

---

## 0. What already exists (checked first, per the reuse rule)

| Component | Where | State |
|---|---|---|
| Single-expert fused int4 op (`fused_expert`) | `moe_fused_expert_emit.h::emit_one_expert` + backend | **PROVEN** (relNorm 4.2e-3 on device) |
| SEQUENTIAL K-expert op (`fused_moe`) | `moe_fused_expert_routed_backend_shared.h::MoeFusedMoE` | built; K folds of `emit_one_expert` + add-tree; **M-agnostic** (reads M from x) |
| BATCHED-K op (`fused_moe_batched`) | `moe_fused_expert_batched_emit.h::emit_batched_experts` | built; `x_b[K,M,H]` broadcast → 1 `batch_gemm` over K → reduce_sum; **T==1-LOCKED** (hard-checks router `[K,1,1]`) |
| Routing wrapper | `fused_expert_routed.py::fused_moe_routed` | drives gather/topk/sentinel-remap; T==1 single-recipe fast path + eager loop; the **bs>1 SEQUENTIAL-op path is staged** (L519-576) |
| Gate + dispatch | `moe_wna16_hpu.py::apply_monolithic` L1771-1779 | `HPU_MOE_ROUTED_BSGT1` widens to T>1; `_routed_bsgt1_K` sizes K from a static bucket; **wired** |
| K-bucket | `moe_wna16_hpu.py` `HPU_MOE_ROUTED_KBUCKET` / `_routed_bsgt1_K` | the brief's "KBUCKET"; exists (per-T `"T:K,..."`) |
| Stock all-expert int4 path | `_src/vllm_gaudi/extension/ops.py::VllmMixtureOfExpertsOpWNA16.forward` L1475 | the fallback; dequants E experts **once/step** + 1 `mixture_of_experts` over the whole token batch |
| Stock native fp8 MoE | `ops.py::VllmMixtureOfExpertsOpFP8PerChannel` L1226 | exists (brief-flagged); the fp8 analog, not the int4 read-fix subject |
| bs>1 on-card test | `hpu-moe-ext/tests/test_fused_moe_routed.py` | already supports the distinct-routing bs>1 K-bucket case (L34-35) |

**Conclusion:** the brief's "design + write the amortized batched-MoE" is mostly **already
implemented**; the contribution here is (1) the precise root-cause pin, (2) a card-free CPU
oracle that proves byte-exactness + read amortization + catches a broken grouping, (3) the
honest headroom correction, and (4) the on-card gate/sweep.

---

## 1. ROOT CAUSE of the bs>1 relNorm-1e11 (pinned to exact code)

The wall is **two Python defects**, not the C++ kernel (the kernel is M-agnostic and
correct for any token count — `MoeFusedMoEMeta` reads M from x; `emit_one_expert`'s
`gemm(x[M,H], W13[H,2I])` is valid for any M). Corroborated by agent aa33 and re-verified:

### (A) Storage-OFFSET hazard — THE relNorm-1e11
The kernel's **first node on every weight/zp input** is `reinterpret_cast` int32→uint4
(FCD ×8) feeding a NON-persistent SRAM dequant (`emit_one_expert` L103-110). A
`reinterpret_cast` on a **non-zero-`storage_offset` view** reads from the **wrong base**.

- The SEQUENTIAL-op bs>1 path feeds the K experts as **`.unbind(0)` views** of the
  `index_select` output (`fused_expert_routed.py` L573-574:
  `list(w13p.unbind(0)), list(s13b.unbind(0)), ...`). Expert k's view carries
  `storage_offset = k * stride[0]` → the reinterpret reads expert `active[0]`'s (or
  out-of-buffer) bytes → a real expert dequants GARBAGE → the serve's `maxAbs≈200 /
  relNorm≈1e11`. (A no-local-expert rank trivially returns 0, masking it on some ranks.)
- The eager LOOP path is **offset-safe**: it `_co`-clones every slice to offset-0
  (`_co = t.contiguous().clone()`, L462-463; applied L605-606/615-616). This is why
  eager bs>1 was correct while the captured bs>1 SEQUENTIAL path was 1e11.

> **The fix for (A):** feed the SEQUENTIAL op **offset-0 contiguous clones** (apply `_co`
> to the `unbind` outputs at L573-574), exactly as the eager loop and the monolithic
> load-time path already do. The K(≤~16) small clones are negligible at the verify batch.
> *(This is the one Python edit the staged path still needs; the gate/bucket are done.)*

### (B) Gate ban + under-gather
`apply_monolithic` L1776 (default): `_routed_ok = (_ROUTED_K>0 and (T*top_k) <= _ROUTED_K)`.
At the MTP verify (`T=4, top_k=8 → 32 > ROUTED_K=8`) this **bans** the routed path → falls
to the all-expert stock op (all E=32 experts) → the ~194ms verify forward. And forcing
`ROUTED_K=32` without the bucket logic under-gathers (K too small for the union) →
dropped experts; with the OLD non-sentinel remap, a dropped expert's weight was
**wrong-folded** onto compact-expert-0 (silent corruption).

> **The fix for (B) is already in:** `HPU_MOE_ROUTED_BSGT1=1` admits T>1 (L1772-1774) and
> `_routed_bsgt1_K(T, top_k, E)` sizes K from a static per-T bucket clamped to `[top_k..E]`
> (recipe-cache-stable, no host sync). The **sentinel-K remap** (`fused_expert_routed.py`
> L488-495: out-of-window ids map to compact id `K`, excluded by the `[0,K-1]` iterate)
> turns an under-sized K from corruption into a **bounded, safe drop** the verify oracle
> catches. (V4 below confirms the bounded degrade.)

**CPU reproduction (V1):** injecting the offset effect (the dequant reads shifted storage)
gives relNorm **≈1.5e3** (the 1e11 failure class — the absolute magnitude depends on the
weight scale; the point is it is O(1000×) the reference, not a small bump), while the
offset-0 path is **0–5e-4** (the bf16 floor). PASS.

---

## 2. The amortized batched-MoE — TWO models (what "read once, reuse" means)

A routed MoE at batch can amortize the expert WEIGHT READ two ways. Both read each
activated expert's int4 weight **once per step** (= the union, not N×); they differ in
COMPUTE:

| Model | Gather | Read count | Compute | Built? |
|---|---|---|---|---|
| **A — weight-read amortized, compute-dense** | union of K activated experts once | **K = \|union\|** | `x[T,H]@W_k` for ALL T tokens, ×K experts = **T·K** (router weights zero non-routed (tok,expert) pairs) | **YES** — `emit_one_expert` K-fold AND `emit_batched_experts` (the `x_b[K,M,H]` broadcast → `batch_gemm` → reduce_sum) both do exactly this |
| **B — read AND compute amortized (gather-by-expert / segmented)** | union once | **K = \|union\|** | permute tokens by expert; GEMM each expert against ONLY its routed tokens; scatter back = **T·top_k (nnz)** | NOT built (the brief's "standard MoE batch"; a kernel/wrapper extension) |

**Both models read = \|union\|, NOT N×.** Model A is what the existing ops do and is the
shortest path to the bs>1 fix (the SEQUENTIAL op with the (A)-clone + the (B)-bucket).
Model B saves COMPUTE (nnz vs T·K) but needs a token-permute/segment kernel (gather-scatter
indexing on device) — worth it only if the verify becomes compute-bound, which the
profile says it is **not** at bs=4 (sync-bound). So **Model A is the recommended fix**;
Model B is the documented upgrade if/when compute dominates.

The BATCHED op (`fused_moe_batched`, Model A) is **T==1-locked** today (the
`router_weights==[K,1,1]` check in `moe_fused_expert_batched_backend_shared.h` L168-171 +
the `mult_fwd(y, rw[K,1,1])` per-expert SCALAR fold L57-60). To serve bs>1 it would need a
per-(token,expert) `[K,T]`/`[K,M,1]` router weight folded **before** the reduce_sum (the
SEQUENTIAL op already accepts `[T,1]` per expert — that is why bs>1 routes through the
SEQUENTIAL op, not the batched op). **Do not break the T==1 batched fast path** — gate any
bs>1 batched extension behind a flag, as the existing ops do.

---

## 3. CPU validation (byte-exact + read-count proof + adversarial)

`mmel/batched_moe_oracle.py` is a **pure-numpy** (no torch / no habana) twin of the on-card
`test_fused_moe_routed.py`. It realizes the kernel's exact math in **bf16** (int4 group-sym
dequant `(code-8)*group_scale` → `gemm` → split → SiLU → `gemm` → router fold), so its
reference is not unfairly more precise than any real path. Results (seed 0; reproduced at
seed 7 and seed 123, and on both `m3calib` and `hf` interpreters):

**V2 — byte-exactness vs the per-(token,slot) reference** (the independent dequant-list
oracle, `_ref_routed`'s twin — it does NO gather, so a gather bug cannot be masked):

| bs | \|union\| | K | Model A relNorm | Model B relNorm | A-vs-B |
|---|---|---|---|---|---|
| 4 | 20–22 | =union | 0–4.7e-4 | 0 | 0–4.7e-4 |
| 16 | 31–32 | =union | 1.0e-4–1.3e-4 | 1.0e-4–1.3e-4 | 0 |
| 64 | 32 | =union | 6.5e-5–1.3e-4 | 6.5e-5–1.3e-4 | 0 |

All **< the 8e-3 bf16 floor** (the on-card gate is relNorm < 1e-2). Model A and Model B
agree (A-vs-B at the floor — they are the same math, different compute layout).

**V3 — READ-COUNT amortization proof** (the load-bearing claim, triple-checked):

| bs | routed reads | =\|union\|? | all-expert | naive T·top_k | amort vs all-E | amort vs naive |
|---|---|---|---|---|---|---|
| 4 | 20–22 | ✓ | 32 | 32 | 1.5–1.6× | 1.5–1.6× |
| 16 | 31–32 | ✓ | 32 | 128 | 1.0× | 4.0–4.1× |
| 64 | 32 | ✓ | 32 | 512 | 1.0× | 16.0× |

The routed path reads **exactly \|union\|** experts (not E, not T·top_k). The
"amort vs all-E" column is the honest concurrency story: at the **toy** E=32-direct routing
used in V3 the union saturates fast, so vs all-expert the win is ~1.5× at bs=4 and **1.0× by
bs=16** — read amortization vs all-expert is a **small-batch** win. (The "amort vs naive"
column shows the win vs a hypothetical per-(tok,slot) re-read loop, which is NOT what the
stock path does.)

**V4 — adversarial:** a broken grouping (Model B with a wrong scatter target) → relNorm
**≈1.4** (CAUGHT, ≫ floor). An under-sized K (K < \|union\|) → a **bounded** relNorm bump
(~0.15–0.2, NOT 1e11) — confirming the sentinel-K remap degrades **safely** (drops the
overflow expert; never wrong-folds). PASS.

---

## 4. Concurrency headroom — quantified (and the brief's premise corrected)

The headroom model (V5) uses the **real GLM-5.2 EP shape**: 256 global / 8 EP ranks =
**32 LOCAL experts/rank**, top_k=8, H=6144, I=2048, 75 MoE layers, int4 expert ≈18.56 MiB,
HBM ≈2.45 TB/s/card. The **per-rank** union law `E·(1-(1-top_k/E_global)^N)` matches the
empirical draw to noise and reproduces aa33's measurement (N=4 → union ≈3.8).

Read-only tok/s ceilings (an UPPER bound — compute + the ~157 per-layer all-reduce fences +
sampler only lower it):

| N (concurrency) | per-rank union | PER-TOKEN allE | PER-STEP allE (stock) | ROUTED union (fix) | routed read ms/step |
|---|---|---|---|---|---|
| 1 | 1.0 | 52 | 52 | 1,678 | 0.6 |
| 4 | 3.8 | 52 | 210 | 1,759 | 2.3 |
| 16 | 12.7 | 52 | 839 | 2,107 | 7.6 |
| 32 | 20.4 | 52 | 1,678 | 2,631 | 12.2 |
| 64 | 27.8 | 52 | 3,357 | 3,863 | 16.6 |
| 128 | 31.5 | 52 | 6,713 | 6,831 | 18.7 |
| **256** | **32.0** | **52** | **13,426** | **13,430** | **19.1** |

**Reading (honest, grounded):**

1. **The ~10× "972 → 13k" the brief cites is the PER-TOKEN → PER-STEP gap** — but the
   stock int4 op **already reads per-STEP** (`ops.py:1486`: dequant each expert once, then
   ONE `mixture_of_experts` over the whole token batch). The PER-TOKEN-flat-52 column is
   what a **naive per-token loop** would suffer (e.g. the contaminated `fp8_allexpert_moe`
   Python loop) — it is **not** what the live serve runs. So the 972 is **not**
   per-token-read-bound; the per-step read is only ~19ms (≥13k tok/s read-ceiling).
   The 972→13k gap is **host/sync** (memory: ~135 AccThread recipes/fwd + closed-bridge
   collective fences) — **read amortization cannot lift it at c=256.**

2. **ROUTED vs PER-STEP allE:** at N≥16 the per-rank union → E=32 (**saturated**), so the
   routed gather reads the same experts as all-expert → **~0 read win at high concurrency**
   (256: 13,430 vs 13,426). The routed read amortization is **real only at SMALL N**
   (bs=4: 1,759 vs 210 PER-STEP ≈ **8×** fewer bytes; the ~2–2.7× verify-forward cut lever
   B cites — at bs=4 union≈3.8 of 32, the gather reads ~12% of the experts).

3. **NET — the value of the bs>1 fix:** (a) **correctness** — kills the relNorm-1e11 so
   ANY bs>1 routed path becomes usable (without it, bs>1 either crashes or silently
   corrupts); (b) the **small-batch / MTP-verify forward cut** (~1.5–2.7× fewer expert
   reads at bs=2–8) — this is the path to making the MTP verify net-positive (memory lever
   B: verify 194 → ~109–126ms → ~20–22 tok/s single-stream, ~34 with async). It is **NOT**
   a c=256 throughput multiplier. The c=256 headroom above 972 is the **separate** host/sync
   (closed-bridge collective) lever in `mmel/concurrency_design.md` — orthogonal to this
   read fix and gated on the bridge rebuild.

> **Where amortization lives, in one line:** routed-gather read amortization is a
> **small-batch (≤~8) / MTP-verify** lever (forward-cut), not a high-concurrency
> throughput lever — because GLM-5.2's 32 local experts/rank saturate the per-rank union
> by batch≈16, and the stock all-expert path already amortizes reads per-step.

---

## 5. The fix, assembled (Model A, the recommended path)

Three pieces; the first two are **already in the tree**, the third is the one remaining edit:

1. **Gate-widen + K-bucket** (DONE): serve with `HPU_MOE_ROUTED_BSGT1=1` and a static
   `HPU_MOE_ROUTED_KBUCKET="4:16"` (covers the bs=4 union max≈11–12 with margin; the
   conservative empty-bucket default K=min(E, T·top_k) is the no-drop A/B baseline).
   `apply_monolithic` L1772-1774 + `_routed_bsgt1_K`.
2. **Sentinel-K remap** (DONE): `fused_expert_routed.py` L488-495 — an over-the-bucket
   expert is cleanly DROPPED (bounded relNorm), never wrong-folded.
3. **Offset-0 feed for the bs>1 SEQUENTIAL op** (THE remaining edit): in
   `fused_expert_routed.py` L573-574, wrap the `.unbind(0)` outputs in `_co`
   (contiguous-clone to offset-0), as the eager loop already does (L605-606). This is the
   defect-(A) fix; the K(≤16) clones are negligible at the verify batch and remove the
   entire wrong-offset read class. Gate it so the **T==1 single-recipe path is untouched**
   (T==1 already uses `[1,1]` and is byte-identical).

This preserves the working bs=1 path entirely (the BSGT1 gate's T==1 K is unchanged from
`_ROUTED_K`; the batched op stays T==1; default flags off = byte-identical).

---

## 6. ON-CARD build + sweep (queued — run SERIAL at true idle)

> **Hard gates (memory):** drain `vllm-active` + cards idle (affinity-deadlock); confirm
> clean fabric (idle×2, `local_faults`/toggles Δ≈0 on socket-0 — fabric-defect-rma);
> triple-check every run (engage-confirm + measure + re-run/baseline) and change (build +
> adversarial checker + on-card byte-exact). On-card venv:
> `HPU_DSA_READY=1 $HOME/.venvs/hf/bin/python`.

**Step 0 — card-free gate on box.** `python mmel/batched_moe_oracle.py --validate` → exit 0
(re-confirm the oracle on the box before trusting any on-card relNorm against it).

**Step 1 — kernel correctness, bs>1 (the (A)-fix gate).** Build the SEQUENTIAL lazy .so
(`bash hpu-moe-ext/tpc_kernel/opbackend/build_routed_lazy.sh` inside `vllm-gaudi:next`).
Then, with the L573-574 `_co` clone applied:
- `PT_HPU_LAZY_MODE=1 python tests/test_fused_moe_routed.py 4 6144 2048 128 32 16 8`
  (bs=4 verify, K=16 bucket) → **relNorm < 1e-2**.
- `... 4 6144 2048 128 32 32 8` (bs=4, K=32 conservative, no-drop) → relNorm < 1e-2.
- Repeat at bs=2 and bs=8. **Gate: every bs>1 case < 1e-2** (the oracle is the CPU twin).
- ADVERSARIAL: run WITHOUT the `_co` clone → confirm it reproduces relNorm≫1 (proves the
  clone is the fix, not a coincidence).

**Step 2 — serve A/B, MTP-verify forward cut (the real lever).** Serve GLM-5.2 with
`HPU_MOE_ROUTED_BSGT1=1 HPU_MOE_ROUTED_KBUCKET="4:16" HPU_MOE_FUSED_OP=1
HPU_MOE_FUSED_VERIFY=1` (verify on first to gate relNorm<1e-2 live, then off for perf):
- A/B the **MTP verify step-time** vs the all-expert baseline (`HPU_MOE_ROUTED_BSGT1=0`):
  expect ~194ms → ~109–126ms at K=16 (memory lever B), and the engine tok/s 11.6 → ~20–22.
- Greedy byte-exact canaries (Paris/colors/43) vs stock; `[fused-verify] relNorm` < 1e-2
  every layer.

**Step 3 — concurrency sweep (to MEASURE, not assume, the c-curve).** With the bs>1 fix on,
sweep `max-num-seqs` {16, 64, 128, 256}, util 0.94, record **aggregate tok/s** + per-step
fence count + fabric Δ at each:
- **Expectation (from §4):** the bs>1 routed fix gives **little-to-no aggregate-tok/s lift
  over the stock all-expert path at c≥16** (union saturated; stock already per-step
  read-amortized). Confirm this empirically — if the routed path is *slower* at c≥32
  (gather mark_step + the K-fold launches vs the one stock intrinsic), KEEP the stock
  all-expert op at high concurrency and route to the fused gather ONLY at the small-batch /
  MTP-verify regime (a per-T dispatch already supported by the bucket). This A/B settles
  whether the routed gather is a net win or net cost at concurrency.
- The c=256 throughput lever above 972 is the **separate** host/sync work
  (`mmel/concurrency_design.md` §7) — do NOT expect this read fix to move it.

**Step 4 — (optional, deferred) Model B segmented kernel.** Only if Step 3 shows the verify
is compute-bound (it is sync-bound per the profile): build the token-permute/segment kernel
(gather-by-expert → per-expert GEMM on nnz → scatter), A/B vs Model A. The CPU oracle's
Model B is the byte-exact reference; the read count is identical (\|union\|), the compute is
T·top_k vs T·K.

---

## 7. Triple-check ledger (per the triple-check rule)

- **Byte-exactness:** validated at bs=4/16/64 vs an INDEPENDENT per-(token,slot) reference
  (no shared gather code) → relNorm 0–5e-4 < the 8e-3 bf16 floor. Re-run at **2 seeds**
  (0, 7) and **2 interpreters** (`m3calib`, `hf`, seed 123) — consistent PASS.
- **Read-count amortization:** counted distinct expert reads in all three paths; routed ==
  \|union\| exactly, all-expert == E, per-token-naive == T·top_k — proven, not asserted.
- **Adversarial:** a broken grouping → relNorm≈1.4 (CAUGHT); under-K → bounded ~0.15
  (safe drop, not 1e11). The offset-bug injection → relNorm≈1.5e3 (the 1e11 class).
- **Headroom honesty:** the per-rank union law is cross-checked against the empirical draw
  (matches aa33's ~3.8 at N=4) AND the analysis is reconciled against the on-box code
  (`ops.py:1486` reads per-step) and the memory (972 is host/sync-bound) — the brief's
  "~10× at c=256 from read amortization" is shown FALSE and corrected to "small-batch only".
- **Reuse:** the fix is the EXISTING `HPU_MOE_ROUTED_BSGT1` + bucket + sentinel remap; the
  one new edit is the `_co` clone at L573-574; no kernel rebuild of the C++ math (M-agnostic
  already). No `mla_decode*`, `route2_chain*`, `capture_*.py`, or other-agents' files touched.
