# bs>1 Fused-MoE `_co` Offset-0 Fix — READY (CARD-FREE validated)

**Date:** 2026-06-22 · **Scope:** finish + validate the `_co` offset-0 clone that fixes the
bs>1 routed int4 MoE `relNorm~1e11` wall — the PREREQUISITE for tree-verify (bs=K through the
MoE) and bs>1 concurrency. **CARD-FREE**: the edit is Python-only (NO `.so` rebuild), the
validation is the pure-numpy oracle + a targeted bs=2,4,8 byte-exact check + an adversarial
source review. On-card A/B is §4 (queued; run at true idle per the gates).

> **Bottom line.** The bs>1 `relNorm~1e11` is a **bridge** bug, not the kernel math: the
> SEQUENTIAL single-recipe op's LAZY frontend
> (`moe_fused_expert_routed_backend_lazy.cpp:67-80`) **omits `viewUpdateInputs()`**, so each
> `.unbind(0)` weight view's `storage_offset` is dropped and the op's first node
> (`reinterpret_cast` int32→uint4) reads **compact-expert-0's bytes for every k** → a real
> expert at k>0 dequants garbage. The fix is the **same offset-0 `.clone()` (`_co`) the eager
> loop and the load-time fp8 helpers already use** — now applied to the captured SEQUENTIAL
> feed. It is **Python-only** (`libmoe_fused_routed_lazy.so` from Jun-8 is unchanged), gated
> `HPU_MOE_ROUTED_SEQ_OFFSET_CLONE` (default ON), and CPU-validated byte-exact at bs=2,4,8.

---

## 1. ROOT CAUSE (bridge-confirmed, supersedes the "kernel" framing)

The relNorm~1e11 at bs>1 is a **storage-offset drop on the LAZY serving path**, pinned to the
exact bridge mechanism (two independent source traces + the working load-time helpers agree):

- **What `fused_moe_routed` feeds the SEQUENTIAL op:** `index_select(0, active)` → `[K,...]`
  buffer, then `.unbind(0)` → K views. View k carries `storage_offset = k*stride[0]` into the
  shared index_select buffer (`fused_expert_routed.py` ~L573, pre-fix).
- **The bridge carries that offset** into the syn_in tensor verbatim:
  `create_tensor.cpp::get_syn_offset = storage_offset * itemsize` → `.set_offset(...)`
  (`bridge/backend/helpers/create_tensor.cpp:61-62, 210-212, 237-266, 378-415`).
- **But the LAZY frontend never turns it into an on-device slice.** `viewUpdateInputs()` is the
  ONE bridge call that consumes a view's `stride_params` to emit a `slice`/`strided_view` node
  carrying the offset (`lazy_kernels.h:582-608` → `habana_lazy/view_utils.cpp:289-382`,
  `params.offset` injected at :313/:368). The custom op's lazy TU
  (`moe_fused_expert_routed_backend_lazy.cpp:67-80`) builds the `LazyOp` from the unbind views
  but **does not call it** (it was modeled on the fp8 template, which is fed pre-materialized
  contiguous weights and so never needed it). Without it, each view's IR binds to the
  index_select **storage BASE** (`HbLazyTensor::GetIrValue → IrReconnectAsInputNode`,
  `hpu_lazy_tensors.cpp:346-358`); the per-view offset is **silently dropped**.
- **The first node is the most offset-sensitive consumer:** `reinterpret_cast` int32→uint4
  (FCD ×8) feeding a NON-persistent SRAM dequant (`moe_fused_expert_emit.h:103-110`). With the
  offset dropped it reads from **offset 0 = compact-expert-0's bytes for every k** → real
  experts at k>0 dequant garbage → the serve's `maxAbs~200 / relNorm~1e11` at bs>1. (A
  no-local-expert rank trivially returns 0, masking it on some ranks.)
- **EAGER is correct (B):** the eager frontend encodes the offset via the duplicate-section
  path (`create_tensor.cpp:947-1010`, `habana_operator.cpp:358-385`). But the **serve is LAZY**
  (`PT_HPU_LAZY_MODE=1`), where the offset is dropped. The eager per-expert loop also `_co`-clones
  defensively (the proven relNorm~4e-3 path).

**Why this was latent / un-caught:** the on-card `test_fused_moe_single_recipe.py` builds the
TensorList from **K separately-allocated** per-expert tensors (`[e[0] for e in experts]`, test
L183-189) — all offset-0 — so it validates the op MATH + capture but **never exercises the
`.unbind`-of-index_select offset feed** the serve uses. The bs>1 offset path was unvalidated.

**The same offset class is already handled at LOAD time** (working code, the proof the
mechanism is real): `moe_wna16_hpu._alloc_fused_fp8_scale` / `_build_fp8_experts` use
`_co(t) = t.clone() if lazy else t` with the comment *"a per-expert slice carries a nonzero
storage_offset for e>0; .contiguous() does NOT reset it for a clean sub-block →
convert_from_uint4 would read the WRONG expert under lazy; .clone() forces a fresh offset-0
buffer"* (`moe_wna16_hpu.py:417-423, 604-608`).

---

## 2. THE FIX (cited lines — `hpu-moe-ext/hpu_moe_ext/fused_expert_routed.py`)

Python-only; the `.clone()` (NOT bare `.contiguous()`) is load-bearing.

| Piece | Line(s) | What |
|---|---|---|
| Flag | **192** | `_SEQ_OFFSET_CLONE = os.environ.get("HPU_MOE_ROUTED_SEQ_OFFSET_CLONE","1") != "0"` (default ON) |
| Engagement signal | **199**, **651-664** | one-shot INFO: SEQUENTIAL op engaged with offset-0 clone ON/OFF (K,T) — the positive proof it didn't silently fall back |
| `_co` / `_cs` helpers | **504-507** | `_co(t)=t.contiguous().clone()` (offset-0, dtype-preserving); `_cs(t)=t.to(bf16).contiguous().clone()` (scale bf16-pin) — already existed for the eager loop |
| **The fix** | **638-650** | `if _SEQ_OFFSET_CLONE:` build the K weight/scale/zp lists as `[_co(t) for t in w13p.unbind(0)]` (and `_cs` for scales `s13b`/`s2b`); `else` = the raw `.unbind` feed (bisect) |
| rws offset-0 | **674** | `rws = [_co(w.reshape(T,1)) for w in wKT.unbind(0)]` (a nonzero rw offset would mis-read like the weights) |
| Call | **675-679** | `single_op(x_op, w13l, s13l, z13l, w2l, s2l, z2l, rws)` — arg order matches the `fused_moe` schema (verified) |

Key correctness properties (adversarial source review — **NO BUGS FOUND**, all 7 checks):
- **`.clone()` not `.contiguous()`**: an unbind slice is already a contiguous sub-block, so
  `.contiguous()` is a no-op that KEEPS the offset; only `.clone()` forces a fresh offset-0
  allocation. (The load-time `_co` learned this; ours uses `.contiguous().clone()`.)
- **dtype split exact**: `_co` only on int32 weights (`w13p`,`w2p`) + int32 zp (`z13`,`z2`);
  `_cs` only on bf16 scales. No scale loses its bf16 pin; no weight is cast int32→bf16.
- **value-identity**: `clone()` copies bytes; result VALUES are unchanged — `_co` only relocates
  storage. So T==1 stays numerically identical to the historical path (no regression), and the
  fix can ONLY fix the offset misread, never alter correct values.
- **default `=0` is byte-identical** to the pre-fix raw `.unbind` feed (clean bisect / A-B).
- **BATCHED path untouched**: `if _VIA_BATCHED and T==1` returns BEFORE this block and feeds
  STACKED tensors (no `.unbind`) — already offset-safe.

**Correct at bs=2,4** (and any T): the fix is T-agnostic — `_co` makes every per-expert slice
offset-0 regardless of T, so the bs=2 (MTP depth-1) and bs=4 (MTP depth-3 / tree-verify)
batches feed correct expert bytes.

---

## 3. CPU BYTE-EXACT VALIDATION (card-free, triple-checked)

Two card-free validators; both **ALL PASS** across seeds 0/7/123 and two interpreters
(`m3calib`, `hf`), deterministic on re-run.

**(a) `mmel/co_fix_cpu_validate.py`** — the focused bs=2,4,8 proof
(`$HOME/.venvs/m3calib/bin/python mmel/co_fix_cpu_validate.py`):

- **P1 — fused numerics at bs=2,4,8** (Model A = the SEQUENTIAL op's exact int4 math, vs an
  INDEPENDENT per-(token,slot) reference; no shared gather code):

  | bs | K-mode | \|union\| | K | fused(`_co`) relNorm | offset-bug relNorm | verdict |
  |---|---|---|---|---|---|---|
  | 2 | union (no-drop) | 14 | 14 | **0.0000e+00** | 1.76e+03 | PASS |
  | 2 | bucket K=16 (real per-rank) | 2 | 16 | **0.0000e+00** | 1.39e+03 | PASS |
  | 4 | union (no-drop) | 22 | 22 | **1.08e-04** | 1.82e+03 | PASS |
  | 4 | bucket K=16 (real per-rank) | 6 | 16 | **0.0000e+00** | 1.70e+03 | PASS |
  | 8 | union (no-drop) | 27 | 27 | **3.80e-05** | 1.65e+03 | PASS |
  | 8 | bucket K=16 (real per-rank) | 9 | 16 | **0.0000e+00** | 1.58e+03 | PASS |

  fused(`_co`) is **at the bf16 floor (< 1e-2)** at every bs; the emulated offset bug is
  **>> 1.0 (the 1e11 class, CAUGHT)**. The "real per-rank" bucket draws the GLM-5.2 256/8
  occupancy (union ~2-9 ≤ K=16, matching BATCHED_MOE_FIX §4's law) — the bucket covers it.

- **P2 — the `_co` mechanism, exactly**: a numpy model of `index_select + .unbind(0)` proves
  (a) k>0 unbind views carry a **nonzero** offset, (b) a bare `.contiguous()` **KEEPS** it,
  (c) `_co` = `.contiguous().clone()` resets ALL offsets to 0 **and** the cloned values are
  **byte-identical to gathered expert k** (not expert 0), and (d) the dropped-offset (lazy)
  bug misreads **all K−1** k>0 slices. PASS.

- **P0 — regression guard**: the upstream `batched_moe_oracle.py --validate` still ALL PASS.

**(b) `mmel/batched_moe_oracle.py --validate`** — the pre-existing oracle (V1 offset-bug
reproduction → relNorm 1.67e3 caught, offset-0 → 0.0; V2 byte-exact; V4 adversarial). ALL PASS.

> What CPU CAN'T prove (deferred to §4 on-card): the real torch op + the LAZY capture. The CPU
> oracle realizes the op's exact bf16 int4 math and the offset hazard symbolically; the on-card
> A/B confirms the live `reinterpret_cast`/capture behaves as the source trace predicts.

---

## 4. ON-CARD TEST (queued — run SERIAL at TRUE IDLE per the gates)

**Hard gates (memory):** drain `vllm-active` + cards idle (affinity-deadlock); confirm clean
fabric (idle×2, `local_faults`/toggles Δ≈0 on socket-0 — fabric-defect-rma); **no `--device`
serve until then**. On-card venv: `HPU_DSA_READY=1 $HOME/.venvs/hf/bin/python`.
**No `.so` rebuild needed** — the fix is Python-only; `libmoe_fused_routed_lazy.so` (Jun-8) is
unchanged. (Rebuild only if bisecting the C++; `bash tpc_kernel/opbackend/build_routed_lazy.sh`
inside `vllm-gaudi:next`.)

**Step 0 — card-free gate on box** (re-confirm before trusting any on-card relNorm):
```
$HOME/.venvs/m3calib/bin/python $HOME/AI/mmel/co_fix_cpu_validate.py   # exit 0
```

**Step 1 — kernel correctness bs>1, the A/B that PROVES `_co` is the fix.** The harness drives
`fused_moe_routed` directly under lazy (the SEQUENTIAL path), gate relNorm < 1e-2, LOUD on fail.
GLM EP shape (E=32 local, top_k=8); K=16 bucket + K=32 conservative; bs=2,4,8:
```
cd $HOME/AI/hpu-moe-ext
# FIX ON (default) -> PASS at every bs (relNorm < 1e-2); the INFO log "fused_moe SEQUENTIAL op
# engaged with offset-0 clone ON" is the ENGAGEMENT PROOF (not a silent fallback):
for T in 2 4 8; do
  PT_HPU_LAZY_MODE=1 HPU_MOE_ROUTED_SEQ_OFFSET_CLONE=1 \
    $HOME/.venvs/hf/bin/python tests/test_fused_moe_routed.py $T 6144 2048 128 32 16 8
  PT_HPU_LAZY_MODE=1 HPU_MOE_ROUTED_SEQ_OFFSET_CLONE=1 \
    $HOME/.venvs/hf/bin/python tests/test_fused_moe_routed.py $T 6144 2048 128 32 32 8
done
# ADVERSARIAL (the make-or-break): FIX OFF -> reproduces relNorm >> 1 (the 1e11 class) at bs>1,
# proving the clone IS the fix (not a coincidence). Expect FAIL + the "raw .unbind, bisect" log:
PT_HPU_LAZY_MODE=1 HPU_MOE_ROUTED_SEQ_OFFSET_CLONE=0 \
  $HOME/.venvs/hf/bin/python tests/test_fused_moe_routed.py 4 6144 2048 128 32 16 8
```
Gate: every `SEQ_OFFSET_CLONE=1` case relNorm < 1e-2; the `=0` case relNorm ≫ 1 (≈1e3+).
(Also `test_fused_op_realweights.py` CHECK 2 under lazy — K=2 on TWO real GLM experts, the
k>0 offset slice — should PASS with the fix, reproduce 1e11 with `=0`.)

**Step 2 — serve A/B, the MTP-verify forward (the real lever).** With the bs>1 gate widened:
```
HPU_MOE_ROUTED_BSGT1=1 HPU_MOE_ROUTED_KBUCKET="4:16" HPU_MOE_FUSED_OP=1 \
HPU_MOE_FUSED_VERIFY=1 HPU_MOE_ROUTED_K=8 HPU_MOE_ROUTED_SEQ_OFFSET_CLONE=1  <serve GLM-5.2>
```
- `HPU_MOE_FUSED_VERIFY=1` gates every call relNorm < 1e-2 live vs the stock `_routed_moe`
  (`moe_wna16_hpu.py:1824-1849`), LOUD on mismatch, stays coherent. Confirm `[fused-verify]
  relNorm=...` < 1e-2 every layer at the bs>1 verify (then turn VERIFY off for perf).
- Greedy byte-exact canaries (Paris / colors / 43) vs stock.
- WATCH for `ValidateSyncInputTensors tensor_data is empty ... mlp/experts/hpu__input` on a
  WEIGHT input — see §5 (the multi-bucket-capture follow-on; independent of this offset fix).

---

## 5. CAPTURE-SAFETY NOTE (separate class; the follow-on if multi-bucket re-trips)

The `_co` clone is created INSIDE the captured forward, so it is an **in-graph intermediate**
(an output-not-input) that vllm-gaudi's lazy `free_inplace=True` + `disable_tensor_cache=True`
can reclaim ACROSS decode buckets — the **same class** that forced the persistent `x_buf`
(`_alloc_fused_x_buf`) and stacked-zp (`_alloc_fused_zp`) held leaves for x/zp. The raw
`.unbind` views were capture-safe precisely because they root at the persistent index_select
sources (nn.Parameters); cloning trades that persistence for the offset-0 correctness.

- For the **SINGLE-BUCKET** MTP/tree verify (one decode bucket, T ≤ `_FUSED_X_BUF_T`=8 ≥ a
  depth-3 verify's T=4) this is correct as-is — Step 1/2 validate it.
- **IF** a multi-bucket verify ever re-hits `ValidateSyncInputTensors tensor_data is empty` on
  a **weight** `hpu__input`, the capture-safe follow-on (does NOT block the bs>1 correctness
  fix) is either:
  1. **C++ on-device slice** (the architecturally-clean fix, matches what the arch doc already
     CLAIMS the SEQUENTIAL op does): feed the STACKED `[K,...]` tensors (one offset-0 persistent
     input) + `synSliceParamsV2` per expert — exactly as the BATCHED op does; the slice node
     honours the offset where a raw `reinterpret_cast` on a view drops it. (Or: add the missing
     `hpu_op.viewUpdateInputs()` to the lazy TU so the bridge emits the slice — fixes lazy only,
     still a per-expert slice under capture; the `_co` clone is strictly more robust on both
     paths, which is why it is the chosen fix here.)
  2. **Persistent per-slot gathered-weight held leaves** (the x_buf/zp pattern, per expert).

This is the **offset** bug (the bs>1 1e11), independent of the **x multi-bucket** bug (the
freed view-base FATAL, already fixed by `x_buf`). They do not interact; this fix closes the
former and unblocks tree-verify + bs>1 concurrency at the single-bucket verify regime today.

---

## 6. Triple-check ledger

- **Byte-exactness:** bs=2,4,8 fused(`_co`) relNorm 0 – 1.08e-4 < the 1e-2 gate, vs an
  INDEPENDENT per-(token,slot) reference; re-run + seeds 0/7/123 + 2 interpreters — consistent.
- **Adversarial (numeric):** the emulated offset bug → relNorm 1.2e3–1.9e3 (the 1e11 class,
  CAUGHT) at every bs; an under-K bucket → bounded drop (sentinel), never corruption.
- **Adversarial (source):** independent reviewer, 7 checks (scope, dtype split, rws identity,
  default byte-identity, T==1 no-regression, batched untouched, arg order) — **NO BUGS FOUND**.
- **Mechanism:** the `_co` offset-reset + value-identity is asserted at the array level (P2);
  the bridge root-cause is two independent source traces (`create_tensor.cpp` offset carry +
  the missing `viewUpdateInputs()` in the lazy TU) reconciled with the working load-time `_co`.
- **Reuse (per the check-existing rule):** the fix reuses the EXISTING `_co`/`_cs` helpers
  (eager loop, load-time fp8) + the EXISTING `HPU_MOE_ROUTED_BSGT1`/`KBUCKET`/sentinel-remap;
  the only new code is the `_co` on the SEQUENTIAL feed (6 lines) + the flag + the engagement
  log. No `.so` rebuild. No `mla_*`, `route2_*`, `capture_*`, or other-agents' files touched.
```
