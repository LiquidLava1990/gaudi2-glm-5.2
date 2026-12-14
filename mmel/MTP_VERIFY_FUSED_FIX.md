# MTP-Verify int4-FUSED fix — why the bs>1 verify falls to all-expert, and the config that routes it int4-fused (→ ~137 ms → 15.3 tok/s)

**CPU-only dig, 2026-06-22.** No cards touched. All claims cite source. The single-stream
max for GLM-5.2 is the MTP accept-multiplier riding a CHEAP bs>1 verify; the verify was
running ALL-EXPERT instead of int4-fused-routed. This nails why, the ACTUAL verify bs, the
fixed config + engagement proof, and the path 15.3 → ~25.

---

## TL;DR (the answer)

- **The verify bs at depth-3 single-stream is `T = 4`** (1 request × `(1+num_speculative_tokens)=4`). PROVEN from the bucketing + the model-runner grid, not assumed. The bucket grid is `bs ∈ {1,2,4,8}`, so 1 request → `padded_batch_size = 1`, and the MoE input is flattened to `[padded_batch_size × num_tokens, 1] = [4,1]`.
- **`HPU_MOE_ROUTED_BSGT1=1` is what ADMITS bs>1** (it widens the gate). The `KBUCKET` ONLY sizes K — it does not gate admission.
- **Why `HPU_MOE_ROUTED_KBUCKET=4:32` did NOT fix it (gave 5 tok/s):** at T=4, `_routed_bsgt1_K(4, top_k=8, E=32)` resolves `base=32 → K=max(8, min(32,32)) = 32 = ALL 32 LOCAL experts`. So it routes "fused" but gathers EVERY local expert — the SEQUENTIAL K-op then does 32 per-expert fused launches, which is *more* expensive than the stock all-expert `mixture_of_experts` intrinsic. `4:32` is the conservative "no-drop" correctness baseline (K==T*top_k==32 here because E=32 clamps it), NOT a speed win.
- **The banked-15.3 config is `KBUCKET=...,4:16`** (K=16 < 32). The bs=4 union of distinct local experts is ~3.8 (p95~7, max~11) << 16, so K=16 covers it with margin and gathers HALF the experts → ~2× cheaper verify → ~137 ms → engine 15.3 tok/s (accept 2.09 ÷ 0.137 s). This is exactly `models/glm52-mtp-bsgt1.env` as it ships.

So the prompt's hypothesis tree resolves to branch #1: **`4:32` sets K=32 = all 32 local experts**, which is NOT eligible-for-a-win — it routes but over the full expert set. The verify bs is genuinely 4 (NOT padded to 8/16); the bucket must be `4:16` (below T*top_k), not `4:32`.

---

## 1. The eligibility gate + KBUCKET resolution (cited)

### 1a. Constants (`moe_wna16_hpu.py`)
- `_ROUTED_K = int(HPU_MOE_ROUTED_K)` — line 120. Serve sets `=8`.
- `_ROUTED_BSGT1 = (HPU_MOE_ROUTED_BSGT1 == "1")` — line 143.
- `_ROUTED_KBUCKET = _parse_kbucket(HPU_MOE_ROUTED_KBUCKET)` — line 173. Parses `"T:K,T:K"` into a dict (lines 158-172); malformed entries are dropped with a LOUD warning and fall back to the conservative default.
- `_FUSED_OP = (HPU_MOE_FUSED_OP == "1")` — line 203.

### 1b. The per-T K resolver (`moe_wna16_hpu.py:175-183`)
```python
def _routed_bsgt1_K(T, top_k, E):
    base = _ROUTED_KBUCKET.get(int(T), int(T) * int(top_k))   # bucket override, else T*top_k
    return max(int(top_k), min(int(E), int(base)))            # clamp [top_k .. E]
```
GLM-5.2 numbers: `top_k = 8`, `E = 32` (256 routed experts / TP8 EP, confirmed from
`config.json`: `n_routed_experts=256`, `num_experts_per_tok=8`).

| `KBUCKET` entry for T=4 | `base` | `K = max(8, min(32, base))` | experts gathered | result |
|---|---|---|---|---|
| (none → default) | `4*8 = 32` | **32** | ALL 32 local | conservative, no win |
| `4:32` ← **the attempt** | `32` | **32** | ALL 32 local | **= all-expert cost → 5 tok/s** |
| `4:16` ← **the banked win** | `16` | **16** | half (union ~3.8, max~11 ≤ 16) | ~2× cheaper → **15.3 tok/s** |
| `4:12` | `12` | `max(8,min(32,12)) = 12` | ~12 (still ≥ max~11) | slightly cheaper still, tighter margin |

### 1c. The gate (`moe_wna16_hpu.py:1825-1833`)
```python
_T = x.shape[0]
if _ROUTED_BSGT1:
    _routed_ok = (_ROUTED_K > 0)                                        # ADMIT ANY T
    _rk = _routed_bsgt1_K(_T, layer.top_k, layer._hpu_local_experts) if _routed_ok else 0
else:
    _routed_ok = (_ROUTED_K > 0 and (_T * layer.top_k) <= _ROUTED_K)    # default: bans bs>1
    _rk = _ROUTED_K
if (not _fp8_layer) and _routed_ok \
        and getattr(layer, "_hpu_routed_w13_zp", None) is not None:
    if _FUSED_OP:
        fused = self._fused_moe_routed(layer, x, tid, tw_, act, _rk)   # → fused_moe_routed(K=_rk)
        ...
```

**KEY:** with `_ROUTED_BSGT1=1`, `_routed_ok = (_ROUTED_K > 0)` — the `T*top_k ≤ _ROUTED_K`
condition is REMOVED, so a bs=4 batch IS admitted regardless. The default branch
(line 1830) is the historical gate that bans bs>1 (`4*8=32 > 8`). So:

> **`HPU_MOE_ROUTED_BSGT1=1` is necessary and sufficient to ADMIT the bs=4 verify.**
> `KBUCKET` does not gate admission — it only feeds `_rk` (the gather width K).

### 1d. Why `4:32` "routes but doesn't win"
At T=4 with `4:32`: `_routed_ok = True` (admitted), `_rk = 32`. The verify routes through
`_fused_moe_routed → fused_moe_routed(..., K=32)`. In `fused_expert_routed.py`,
`active = torch.topk(present, K=32).indices` (line 371) selects **all 32 local experts**,
and the SEQUENTIAL single-recipe op runs 32 per-expert fused subgraphs
(`fused_expert_routed.py:638-680`, the `single_op(...)` call with K=32 TensorLists). That is
strictly MORE work than the stock `mixture_of_experts` all-expert intrinsic (one batched
call) — hence **5 tok/s, slower than the all-expert path it was meant to beat.** The fix is
NOT a bigger K; it is `K < E` (K=16), which the union (~3.8 mean) fits.

The gate trace for the prompt's four hypotheses:
1. ✅ **`4:32` sets K=32 (=E) at bs=4** → routes all-expert-equivalent. **This is the cause.**
2. ✅ `HPU_MOE_ROUTED_BSGT1` IS required (and was set in the env) — admission works.
3. ✗ KBUCKET parse is fine (`4:32` parses to `{4:32}` correctly).
4. ✗ The verify bs is NOT padded to 8/16 — it is genuinely 4 (see §2).

---

## 2. The ACTUAL verify bs at depth-3 is **T = 4** (proven, not assumed)

The MoE sees `_T = x.shape[0]`. Trace where x comes from in the spec-decode decode path.

### 2a. The decode grid (`_src/vllm_gaudi/v1/worker/hpu_model_runner.py:3020-3128`)
```python
num_tokens_per_req = num_scheduled_tokens[:num_decodes]
num_tokens = max(num_tokens_per_req)                       # = 1 + num_speculative_tokens = 4 at depth-3
seek_buckets = bool(num_tokens > 1)                        # True under spec
padded_batch_size = find_decode_bucket(num_decodes, sum(num_blocks), seek_buckets)[0]   # ← bs BUCKET for #requests
...
positions  = torch.zeros((padded_batch_size, num_tokens), ...)   # [pbs, 4]
token_ids  = torch.zeros((padded_batch_size, num_tokens), ...)   # [pbs, 4]
if num_tokens > 1:
    token_ids = token_ids.view(-1, 1)                       # [pbs*4, 1]  ← the flattened verify grid
    positions = padded_index.view(-1, 1)
    slot_mapping = slot_mapping.view(-1, 1)
```
So the model-forward (and therefore the MoE) row count is **`_T = padded_batch_size × num_tokens`**.
`padded_batch_size = find_decode_bucket(num_decodes, …)[0]` — the **batch-size bucket for the
number of decode REQUESTS**, NOT multiplied by num_tokens here.

### 2b. The bs bucket grid (`_src/vllm_gaudi/extension/bucketing/linear.py:56-65, 86-130`)
`get_decode_cfgs`: `decode_bs_bucket_cfg = read_bucket_settings('decode','bs', min=1, step=32, max=max_num_seqs)`.
The serve sets `VLLM_DECODE_BS_BUCKET_MIN=1` and `--max-num-seqs 8`, so the cfg is `(1, 32, 8)`.
`warmup_range((1,32,8))` (linear.py:127, doc + code): ramp-up `1,2,4,8` (takewhile `x<32 and x≤8`)
then stable `range(32,9,32)=∅` → **bs buckets = `[1, 2, 4, 8]`**.

### 2c. Putting it together (single-stream = 1 request)
`num_decodes = 1` → `find_decode_bucket(1, …)[0] = 1` (smallest bucket = 1, since
`VLLM_DECODE_BS_BUCKET_MIN=1`). Therefore:
> **`padded_batch_size = 1`, `num_tokens = 4`, `_T = 1 × 4 = 4`.** The verify bs is **4**.

This matches the rootcause memory to the decimal ("MTP's decode bs=4", `4*8=32 > ROUTED_K=8`,
`glm52-single-stream-rootcause`). The verify is NOT padded to bs=8 or bs=16; the
`padded_batch_size` rounds the *request count* (1→1), and the ×4 is the MTP depth, giving 4.

**Consequence for the KBUCKET:** the bucket key that matters is **`4`** (one entry: `4:K`). The
`max_num_seqs × (depth+1) = 8×4 = 32` figure in the env comment is the WARMUP cover (the
largest verify bucket the warmup compiles, for when all 8 seqs decode at once) and the reason
`HPU_MOE_FUSED_X_BUF_T=32` — it is NOT the single-stream runtime bs. At true single-stream the
ONLY verify T is 4. (At concurrency the runtime T can be `pbs×4` for pbs∈{2,4,8} → 8/16/32, so
the full env carries `1:8,2:8,4:16` and you'd extend it `,8:?,16:?,32:?` for concurrency; the
single-stream prod target needs only `4:16`.)

---

## 3. The banked-15.3 config (the int4-fused 137 ms verify)

Recorded in `glm52-single-stream-rootcause` (2026-06-19, triple-checked):
> "glm52-mtp-bsgt1 (MTP d3 + HPU_MOE_ROUTED_BSGT1 + KBUCKET, verify-mode OFF): bs=4 verify now
> routes int4-fused (fused_moe ENGAGED fired, no crash), France BYTE-EXACT, gap_med
> 196→136.9 ms, accept 2.09 → ENGINE 2.09/0.137 = **15.3 tok/s** vs baseline MTP-d3 all-expert
> 11.6 → MTP now BEATS no-MTP 14.9 = net-positive."

That config is exactly **`models/glm52-mtp-bsgt1.env`** as it ships TODAY. The flags that make
the bs>1 verify int4-fused (all present in that env's `MODEL_ENV`):

```
-e HPU_MOE_FUSED_OP=1            # use the GC-captured fused_expert op (not the convert+intrinsic tail)
-e HPU_MOE_ROUTED_K=8           # arms the routed gate (bs=1 path) + the fused-op import guard
-e HPU_MOE_ROUTED_BSGT1=1       # ADMITS the bs=4 verify (removes the T*top_k<=K ban)
-e HPU_MOE_ROUTED_KBUCKET=1:8,2:8,4:16   # T=4 → K=16 (the WIN; 4:32 = all-32 = the 5-tok/s trap)
-e HPU_MOE_FUSED_X_BUF_T=32     # persistent static-input x buffer covers verify T up to 32 (multi-bucket capture)
-e PT_HPU_LAZY_MODE=1           # the captured SEQUENTIAL single-recipe op path (lazy) is what serves bs>1
-e MAX_EXPERTS_PER_SLICE=64 -e VLLM_DECODE_BS_BUCKET_MIN=1
... (grafts/timeouts/DSA as in the env)
```
`VLLM_ARGS`: `--max-model-len 512 --max-num-seqs 8 --block-size 128 --async-scheduling
--speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3}'`.

**The `_co` offset-0 fix that makes bs>1 numerically correct** (the relNorm-1e11 root cause)
is `HPU_MOE_ROUTED_SEQ_OFFSET_CLONE` — **default ON** (`fused_expert_routed.py:192`), so it
needs NO env flag. It clones each per-expert unbind slice to storage-offset 0 before the
SEQUENTIAL op (`fused_expert_routed.py:638-644`), curing the `reinterpret_cast int32→uint4`
wrong-offset read that produced garbage at k>0. (Set `=0` only to bisect/reproduce the 1e11.)

> **DO NOT set `HPU_MOE_FUSED_VERIFY=1` for the speed run.** It runs BOTH fused + the stock
> all-expert reference every step and the `.item()` host-sync + the all-expert doubling was
> the earlier OOM/crash (NOT a routing bug) — `glm52-single-stream-rootcause` is explicit:
> *"the VERIFY-MODE all-expert-reference doubling was the earlier OOM/crash, NOT the fix."*
> Use it ONCE for the correctness gate (step 1 below), then drop it.

---

## 4. The FIXED config, engagement proof, on-card command, and the path to ~25

### 4a. FIXED config (use as-is)
**`models/glm52-mtp-bsgt1.env`** unmodified (it already carries `4:16`, NOT `4:32`). If a
session overrode `HPU_MOE_ROUTED_KBUCKET=4:32`, **revert it to `1:8,2:8,4:16`** — that single
edit is the whole fix. The minimal correct single-stream set:
```
HPU_MOE_FUSED_OP=1 + HPU_MOE_ROUTED_K=8 + HPU_MOE_ROUTED_BSGT1=1
HPU_MOE_ROUTED_KBUCKET=1:8,2:8,4:16          # T=4→K=16  (the only entry that runs at single-stream is 4:16)
HPU_MOE_FUSED_X_BUF_T=32 + PT_HPU_LAZY_MODE=1 + VLLM_DECODE_BS_BUCKET_MIN=1
--speculative-config deepseek_mtp num_speculative_tokens=3 + --max-num-seqs 8
```
This is now **cache-clean-testable**: the routing decision is read from env each process start
(`_ROUTED_BSGT1`, `_ROUTED_KBUCKET` are module-level), and the recipe-cache key includes the
env per the env-guard (see `mmel/ENVKNOB_GUARD_FIX.md` / `RECIPE_CACHE_GUARD_FIX.md`), so a
warm `4:32` recipe will not mask a `4:16` run. Still, for a trustworthy A/B use a fresh recipe
cache key (own `SERVED_NAME`/cache dir) if any doubt.

### 4b. Engagement proof — grep the worker logs (ALL must appear; else FALSE NULL)
1. **fused-op .so loaded** (`moe_wna16_hpu.py:875`):
   `hpu-moe-ext: loaded fused-expert op from .../libmoe_fused_expert*.so (HPU_MOE_FUSED_OP=1, verify=...)`
2. **single-recipe (capture-safe) op loaded** (`fused_expert_routed.py:256`):
   `hpu-moe-ext: loaded single-recipe fused_moe op from .../libmoe_fused_routed_lazy.so (capture-safe routed path)`
3. **SEQUENTIAL op engaged with the offset-0 clone, at K=16, T=4** (`fused_expert_routed.py:652`) — THE bs>1 proof:
   `hpu-moe-ext: fused_moe SEQUENTIAL op engaged with offset-0 clone ON (K=16, T=4) -- the bs>1 _co fix (HPU_MOE_ROUTED_SEQ_OFFSET_CLONE=1). ...`
   → **`K=16, T=4` is the smoking gun**: int4-fused over 16 experts at the bs=4 verify, NOT all-expert. If you instead see `K=32, T=4` the env still has `4:32` (the trap).
4. **persistent x-buffer engaged** (`fused_expert_routed.py:444`), multi-bucket-safe:
   `hpu-moe-ext: fused_moe ENGAGED persistent static-input x buffer (x_buf shape=(32, 6144), T=4, K=16) ...`

NEGATIVE signals that mean the fix is NOT engaged:
- `_warned_no_x_buf` warning (`fused_expert_routed.py:458`) → x_buf missing → would re-crash at 2nd bucket.
- `_warned_zp_inforward` warning (`moe_wna16_hpu.py:1577`) → stacked-zp built in-forward → not multi-bucket-safe.
- The all-expert fp8/int4 branch logs (`moe_wna16_hpu.py:1916+`) firing at x0=4 → the gate did NOT admit (BSGT1 unset, or `_fp8_layer` true, or zp None).

### 4c. On-card command (CPU-free correctness micro-test FIRST, then serve)
**Step 1 — card micro-test (the [T,1] per-token broadcast at the exact verify shape):**
```bash
# inside the image, on the box:
PT_HPU_LAZY_MODE=1 python hpu-moe-ext/tests/test_fused_moe_routed.py 4 6144 2048 128 32 16 8
#                                                                     T  H    I   GS E  K top_k
# GATE: relNorm < 0.08  (bs=4, E=32, K=16 bucket, top_k=8 distinct routing).
# Also run the conservative no-drop oracle as a control:
PT_HPU_LAZY_MODE=1 python hpu-moe-ext/tests/test_fused_moe_routed.py 4 6144 2048 128 32 32 8   # K=32 no-drop
```
**Step 2 — serve correctness (verify ON once), then speed (verify OFF):**
```bash
cd $HOME/AI
# (a) correctness pass: add -e HPU_MOE_FUSED_VERIFY=1 to glm52-mtp-bsgt1.env's MODEL_ENV, serve,
#     confirm NO "[fused-verify] MISMATCH" at x0=4 in the worker log, France byte-exact. Then:
# (b) speed run (verify OFF, the shipped env): 
./containers.sh on glm52-mtp-bsgt1
#   read HPU_STEP_TIMER gap_med (all 8 ranks) — EXPECT ~137 ms/step → engine 15.3 tok/s.
#   A/B baseline = glm52-mtp-fp8other-d3.env (depth-3 native MTP, fused-K8, bs=4 falls to all-expert ~196 ms).
```
Expected: **gap_med ~137 ms (was ~196 ms all-expert), accept ~2.09, engine ≈ 15.3 tok/s**,
greedy byte-exact vs the all-expert baseline (the fix is numeric-equivalent, only faster).

### 4d. Path 15.3 → ~25 (and the ceiling)
`tok/s = accept_len ÷ step_time` (the banked equation, `glm52-40plus`). With the verify now
int4-fused at ~137 ms:

| lever | mechanism | step / accept | engine tok/s |
|---|---|---|---|
| **banked (this fix)** | KBUCKET 4:16, accept 2.09 | 137 ms / 2.09 | **15.3** |
| **tighter K** | `4:12` (union max~11 still ≤ 12) — fewer experts, slightly cheaper verify | ~125-130 ms / 2.09 | ~16-16.7 |
| **higher-accept head** (the dominant lever) | EAGLE-3 / better MTP head, accept 2.09→~3.3 on the SAME 137 ms step | 137 ms / 3.3 | **~24** |
| accept 5 (stretch head) | — | 137 ms / 5 | ~36 |
| async+spec overlap | overlap the draft forwards (gated, byte-exact; DUD for cadence at bs=1 per rootcause, but stacks if step shrinks) | — | marginal single-stream |

**To reach ~25 the realistic stack is: this fix (15.3) × a higher-accept head (~3.3 accept)**
→ the head is the multiplier and the head_factory EAGLE-3 work (`head_factory/glm52/`,
`mmel/HEAD_ACCEPT_MAX.md`, `HEAD_TTT.md`) is the lever. The verify-cost fix is what makes the
head's accepts *cash out* (a cheap verify means each accepted token costs ~137/accept ms, not
~196/accept). Tightening K to 12 is a small additional win; deeper MTP (d5) becomes
net-positive once the verify is cheap. The per-layer device floor (`DEVICE_WALL_DIG.md`,
`SINGLE_STREAM_IDLE_ANALYSIS.md`: ~17.5 tok/s fusion ceiling at bs=1, MMEL engine 1.09×) caps
the *non-MTP* path; the MTP-verify path routes around it via the accept-multiplier — which is
why this fix + head is THE single-stream lever (40+ in one stream needs the head accept ≥ ~5-6,
or lives at concurrency).

---

## Files cited (all absolute)
- **Gate + K resolver + dispatch:** `$HOME/AI/hpu-moe-ext/hpu_moe_ext/moe_wna16_hpu.py`
  — constants 120/143/173/203; `_routed_bsgt1_K` 175-183; gate 1825-1833; `_fused_moe_routed`
  1502-1597; `_load_fused_op` 854-879; fused-op import guard 887.
- **bs>1 routing + offset-0 `_co` fix + engagement logs + x-buffer:**
  `$HOME/AI/hpu-moe-ext/hpu_moe_ext/fused_expert_routed.py`
  — `_SEQ_OFFSET_CLONE` 192; `fused_moe_routed` 301-723; topk(active,K) 371; x-buf engage log
  444; SEQUENTIAL op + offset-0 clone 638-680; engage log 652; loaders 228-298.
- **Verify-bs / spec-decode grid:** `$HOME/AI/_src/vllm_gaudi/v1/worker/hpu_model_runner.py`
  3020-3128 (`padded_batch_size × num_tokens → [pbs*4,1]`).
- **bs bucket grid:** `$HOME/AI/_src/vllm_gaudi/extension/bucketing/common.py` 340-378
  (`generate_spec_decode_buckets`, `spec_decode_bs = bs*num_tokens`); `.../linear.py` 56-65,
  86-130 (`get_decode_cfgs` min=1/step=32/max=max_num_seqs; `warmup_range` → `[1,2,4,8]`).
- **Config:** `$HOME/AI/models/glm52-mtp-bsgt1.env` (the banked-15.3 config; ships `4:16`).
- **Model dims:** `/mnt/fastmodels/GLM-5.2-int4-experts-AutoRound/config.json`
  (n_routed_experts=256, num_experts_per_tok=8 → E=32 local/rank, top_k=8, H=6144, I=2048).
- **On-card test:** `$HOME/AI/hpu-moe-ext/tests/test_fused_moe_routed.py`
  (`T H I GS E K top_k`; gate relNorm<0.08; `.../build/libmoe_fused_routed_lazy.so` present).
- **Banked-result provenance:** `internal root-cause notes (glm52-single-stream-rootcause.md)`
  (2026-06-19 "INT4-bs>1 VERIFY-FIX WORKS … 196→136.9 ms, accept 2.09 → 15.3 tok/s").
