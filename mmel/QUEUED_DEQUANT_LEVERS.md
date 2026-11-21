# QUEUED_DEQUANT_LEVERS — the two queued single-stream dequant levers (#3 top_k-down, #4 cheaper-dequant)

**Status:** CARD-FREE. No card acquired, no serve, no `--device=/dev/accel`. CPU builds done
in a card-free `pytorch-installer-2.10.0` container; CPU byte-exact validation run on the
host m3calib venv. Date 2026-06-22.

**Lane mandate:** the two queued-new single-stream dequant levers, prepped for on-card A/B.
Both attack the ~35 ms TPC int4→bf16 dequant pole. For EACH: (a) flag-vs-kernel verdict with
cited evidence, (b) what was CPU-built+validated, (c) the exact on-card A/B command, (d) the
quality gate, (e) blockers.

> Coordination note: a parallel agent is actively working the SAME Lever-#4 kernel files
> (`moe_ext_custom_op_fast.cpp` @01:28, `tests/dequant_fast_oncard_validate.py` @01:30). This
> doc does NOT clobber those; it ADDS the missing glue-build (`build_fast_glue.sh`), runs the
> CPU validations, and records the verdicts. The two agents' artifacts compose.

---

## TL;DR (read first)

| Lever | Verdict | One-line |
|---|---|---|
| **#3 top_k down (8→6→4)** | **RUNTIME FLAG — build NOTHING** | `--hf-overrides '{"num_experts_per_tok":6}'` reduces the routed/dequanted expert count proportionally and KEEPS the routed-fast path on (6≤K=8). QUALITY-GATED. Never tried in any env. |
| **#4 cheaper-dequant (per-channel vs G128)** | **KERNEL (already coded) — but "per-channel" is a TRAP; the real win is the de-amplified/scale-hoisted unpack** | The checkpoint is G128-only (`group_size:128, sym:True`); literal per-channel = a re-quant that costs ~1.5× more weight error (measured), NOT a cheaper dequant of the same weights. The valid "cheaper TPC unpack of the same int4" already EXISTS as `moe_ext_unpack_dequant_w4_fast.c` (FAST+LEAN). Both CPU-built + byte-exact-validated this session. |

**Most important caveat (both levers):** the SINGLE-STREAM step-level magnitude of any
dequant cut is UNRESOLVED on-card — `glm52-single-stream-rootcause.md` (2026-06-20) showed a
dequant **9.58× faster in isolation → 0 step change** (the wall may be sync-structure, not
dequant work). `DEVICE_WALL_DIG.md` (2026-06-21) disputes this (dequant = 20.8 ms EXPOSED).
**Lever #3 is the cheapest way to settle it** (it cuts the dequant *work*, which the 2026-06-20
test never did) — run it FIRST as the discriminator. See `DEQUANT_KERNEL_DIG.md §7`.

---

## LEVER #3 — top_k down (route 6 or 4 experts instead of 8)

### Verdict: RUNTIME FLAG. DO NOT BUILD A KERNEL.

**Mechanism (cited):** the routed-fast path dequants exactly the distinct LOCAL experts the
batch routes to, derived from `topk_ids` which is `[T, top_k]`:
- `hpu_moe_ext/moe_wna16_hpu.py:1404-1406`: `present = scatter(routed local ids); active =
  topk(present, K)` → at T=1 the number of NON-ZERO `present` entries ≤ `top_k`, so the dequant
  loop `convert_from_uint4(...) for k in range(K)` (`:1441-1442`) dequants ≤ `top_k` distinct
  experts (the rest are zero-weight and contribute 0).
- Therefore **reducing `top_k` (= `num_experts_per_tok`) directly reduces the dequant count
  proportionally**: 8→6 ≈ −25 % dequant, 8→4 ≈ −50 %.
- `layer.top_k` is what flows: the gate `patches/wire_fused_op.patch:158` is
  `if _ROUTED_K > 0 and (x.shape[0] * layer.top_k) <= _ROUTED_K`. With `top_k=6`, `1*6=6 ≤
  HPU_MOE_ROUTED_K=8` → **the routed-fast/fused path STAYS ON** (this is the crucial
  difference from the trap below).

**`top_k` source:** `num_experts_per_tok: 8` in the checkpoint config
(`/mnt/fastmodels/GLM-5.2-int4-experts-AutoRound/config.json`). vLLM reads it at model-build
into the FusedMoE layer's `top_k` and the router's gating width. The clean runtime override is
vLLM's `--hf-overrides` (confirmed supported/used in this stack:
`hpu-m3-ext/hpu_m3_ext/m3_mtp_method_patch.py:19,429`), which patches the HF config BEFORE the
model is built → propagates to BOTH the router (selects `top_k` experts) AND `layer.top_k`.

**⚠️ NOT the `HPU_MOE_ROUTED_K` trap.** The DROP-lists
(`SPEED_DELIBERATION_2026-06-06.md:19`, `Gaudi2_Kernel/SPEED_AND_ITERATION.md:186`) say
"lower `HPU_MOE_ROUTED_K` < top_k → all-expert REGRESSION." That is a DIFFERENT knob: lowering
`HPU_MOE_ROUTED_K` below `top_k` makes the gate `T*top_k ≤ K` FALSE → falls to the all-expert
path. Lever #3 lowers `top_k` itself (keeping `HPU_MOE_ROUTED_K=8` fixed), so the gate stays
TRUE and the fast path stays on. **These have never been conflated correctly before — this is
why Lever #3 looked "already-dropped" but is genuinely untried** (no `glm52*.env` sets
`num_experts_per_tok`).

### CPU build/validate: NONE NEEDED (it is a flag). Nothing built.

### On-card A/B command (orchestrator runs; I touch no card)

Baseline + two reduced-top_k arms, all single-stream (`--max-num-seqs 1`), step-timer on. Uses
the existing `glm52-b1timed` env (HPU_STEP_TIMER=1, HPU_MOE_FUSED_OP=1, HPU_MOE_ROUTED_K=8) and
the `VLLM_ARGS_OVERRIDE` sweep hook (`serve.sh:18`, `containers.sh:25`). Append the override to
the env's existing VLLM_ARGS — DO NOT drop `--max-num-seqs 1 --async-scheduling` etc.

```bash
# ARM A — baseline top_k=8 (control)
cd $HOME/AI && ./containers.sh on glm52-b1timed
#   ... drive greedy canaries, harvest HPU_STEP_TIMER ms/step + tok/s ... then off.

# ARM B — top_k=6  (gate holds: 1*6=6 <= HPU_MOE_ROUTED_K=8)
MODEL_ENV_EXTRA='' \
VLLM_ARGS_OVERRIDE="--tensor-parallel-size 8 --enable-expert-parallel --max-model-len 2048 \
  --max-num-seqs 1 --gpu-memory-utilization 0.9 --block-size 128 --async-scheduling \
  --no-enable-prefix-caching --trust-remote-code \
  --hf-overrides '{\"num_experts_per_tok\": 6}'" \
  ./containers.sh on glm52-b1timed

# ARM C — top_k=4  (gate holds: 1*4=4 <= 8)
VLLM_ARGS_OVERRIDE="... same ... --hf-overrides '{\"num_experts_per_tok\": 4}'" \
  ./containers.sh on glm52-b1timed
```

(The full VLLM_ARGS is copied from `models/glm52-b1.env`; only `--hf-overrides` is added. Drive
the same greedy canaries as `ab_verify.sh` — "capital of France", "List three primary colors",
"17 plus 26", one ocean sentence — and read `HPU_STEP_TIMER` ms/step from the container logs.)

### QUALITY GATE (this lever is quality-gated, NOT assumed safe)

A top_k cut **changes the math** (fewer experts mixed → different output), so byte-exactness is
NOT the gate — coherence + reasoning quality is. The note that int4 layer-skip past K~8 was
incoherent means 6/4 MUST be measured.

**Gate (a reduced-top_k arm COUNTS as a win only if ALL pass):**
1. **Coherence (hard):** greedy canaries stay coherent — "The capital of France is **Paris**",
   "17 plus 26 = **43**", three real colors, a grammatical ocean sentence. ANY degeneration
   ("Paris, capital, capital…") or wrong fact ⇒ FAIL the arm.
2. **Reasoning pass-rate (graded):** run `mmel/eval_quality.py --suite reasoning` against the
   arm vs ARM-A baseline. Gate: pass-rate drop **≤ 3 pts absolute** vs top_k=8.
   ```
   $HOME/.venvs/m3calib/bin/python $HOME/AI/mmel/eval_quality.py \
     --base-url http://<SERVER_IP>:8000/v1 --api-key <KEY> --model glm52 \
     --suite all --json $HOME/AI/mmel/q_topk6.json
   ```
3. **Perplexity (graded):** `eval_quality.py` perplexity on held-out text rises **≤ 5 %** vs
   baseline.
4. **Speed (the point):** `HPU_STEP_TIMER` ms/step drops materially (expect ~−15-25 % of the
   dequant pole at top_k=6; the dequant is ~35 ms of a ~69 ms step, so ~−1.5-4 ms/step if it's
   exposed — and ~0 if the 2026-06-20 sync-wall is the truth). **If speed ≈ 0, that is itself
   the decisive datapoint** that the single-stream wall is NOT dequant work.

**Expected outcome (honest):** top_k=6 likely passes quality (GLM routes 8 with `norm_topk_prob`;
dropping the 2 lowest-weight experts is a small perturbation); top_k=4 is the risk edge (the
SPEED_DELIBERATION DROP note's spirit). **The decisive value of this lever is dual:** if it
moves the step it's a cheap real win; if it doesn't, it SETTLES the §7 sync-vs-work question
that refuted 5 prior analyses — for the price of one flag.

### Blocker: none. It's a flag. Run it first.

---

## LEVER #4 — cheaper-dequant-scheme (per-channel scale vs G128 group-scale)

### Verdict: the LITERAL "per-channel" framing is a TRAP; the REAL cheaper-unpack is a KERNEL that ALREADY EXISTS, now CPU-built + byte-exact-validated.

**Why literal per-channel is wrong here (cited + measured):**
- The checkpoint is quantized **G128, symmetric** (`config.json quantization_config:
  {quant_method: auto-round, group_size: 128, sym: True}`). Scales are physically stored as
  `[E, in/128, out]` group-scale (verified: `…experts.N.{gate,up,down}_proj.scales`).
- Going to **per-channel scale = 1 scale per output column** is NOT a cheaper dequant of the
  same weights — it requires **RE-QUANTIZING the model** with a different scheme. Measured
  accuracy cost (CPU, realistic weight w/ group-to-group magnitude swing):
  **per-channel relErr 1.74e-1 vs G128 1.17e-1 ⇒ per-channel is 1.48× WORSE.** On a 78-layer
  int4 model that compounds into a real coherence hit. So per-channel-requant is a
  **quality-losing change, not a free speed lever.** Reject the literal interpretation.
- The PROMPT's actual intent — "cheaper TPC unpack" of the SAME int4 weights — is valid and
  is exactly what the existing FAST/LEAN kernels deliver: they treat the G128 scale as
  group-broadcast (load it ONCE per group, like a per-channel constant within the group)
  instead of per-element, AND de-amplify the unpack, AND fold the zero. Same weights, same
  scales, same bf16 result — just fewer TPC ops.

**It is a KERNEL, and it is already coded** (do NOT rebuild — `check-existing` rule):
`tpc_kernel/moe_ext_unpack_dequant_w4_fast.c` with TWO variants (per `DEQUANT_KERNEL_DIG.md`
Lever 2, the four inefficiencies (a)-(d)):
- **LEAN** (`main_lean`, GUID `moe_ext_unpack_dequant_w4_lean_bf16`): U4-descriptor load (SAME
  proven AP as the live kernel), but drops the per-element zero TENSOR load + f32 sub (folds
  the constant 8), and HOISTS the G128 scale to once-per-group. Low risk. **Primary gate.**
- **FAST** (`main_fast`, GUID `..._fast_bf16`): also kills the 8× int32 read-amplification via
  native-word load + in-kernel nibble unpack (stride-8 deinterleave). Higher upside, NEW access
  pattern (the one on-card risk — GC may reject the stride-8 AP; LEAN is the drop-in).

### CPU-built + byte-exact-validated THIS SESSION

1. **CPU byte-exact validation — PASS** (host m3calib venv, no card):
   `tests/dequant_fast_cpu_validate.py` → FAST & LEAN bf16 bits are **BYTE-EXACT** vs the live
   `convert_from_uint4` chain on real GLM shapes (w13 in=6144/out=4096, w2 in=2048/out=6144,
   G128); relNorm 1.47e-3 vs fp64 oracle == the bf16 floor; adversarial corrupt-nibble CAUGHT
   and localized. (This proves the cheaper kernel computes the IDENTICAL result — the "cheaper
   scheme" is free of accuracy cost, unlike per-channel-requant.)
2. **TPC perf-lib built — rc=0** (card-free `pytorch-installer-2.10.0` container):
   `bash tpc_kernel/build_fast.sh` → `build_fast/libmoe_ext_perflib_fast.so` (both GUIDs
   compiled with `tpc-clang -mcpu=gaudi2 -O2`, embedded, linked; exports `GetKernelGuids` /
   `InstantiateTpcKernel` confirmed).
3. **PT2 glue built — rc=0, the WIRE-IN gap I closed** (see below):
   NEW `tpc_kernel/build_fast_glue.sh` (additive; mirrors the proven `build.sh` Step-3 recipe
   incl. the cxx11-ABI match) → `build_fast/libmoe_ext_custom_op_fast.so`, exporting torch ops
   `hpu_moe_ext::unpack_dequant_w4_{fast,lean}` bound to the two new GUIDs (verified via
   `strings`/`nm`; `ldd -r` shows no stray undefined symbols).
4. **On-card validate hardened — false-null killed:** `tests/dequant_fast_oncard_validate.py`
   (authored by the parallel agent; verified) loads the glue and **RAISES if the new ops aren't
   callable — it NEVER falls back to `convert_from_uint4`** (the prior `.tmp` would have
   benchmarked the stock kernel against itself → fake speedup≈1.0). Good.

### ⚠️ DEQUANT WIRE-IN GAP (the load-bearing honesty point for #4)

The new GUIDs/op make the kernel **callable for an isolated A/B**, but **the LIVE fused serve
does NOT use them.** The serve's dequant is the stock **complex-guid `dequantize_4_bit_bf16`**
bundled into the MME (`DEQUANT_KERNEL_DIG.md §6`, SRAM-resident under `HPU_MOE_FUSED_OP=1`).
The fused OpBackend op (`moe_fused_expert_*_backend.cpp`) emits that stock guid, not our
`_fast`/`_lean` GUID. So:
- **Dropping `libmoe_ext_perflib_fast.so` on `GC_KERNEL_PATH` does NOT transparently speed the
  serve** (no name collision with the stock guid; no flag routes the fused op to the new GUID).
- The new kernel is exercisable ONLY via the standalone `hpu_moe_ext.unpack_dequant_w4_{fast,
  lean}` op (the isolated A/B below). **A serve-level win additionally requires** wiring the new
  GUID INTO the fused OpBackend emit path AND re-confirming the GC still bundles it into the MME
  (PostGraph **0 MB workspace**) — if the hand-rolled guid spills out of SRAM, the fusion win is
  lost and it can be a net regression. That wire-in is a SEPARATE, higher-effort item; it is NOT
  done and should only be attempted if the isolation A/B shows a real speedup AND Lever #3
  proves the dequant is on the single-stream critical path at all.

### On-card A/B command (orchestrator runs; cards free; NO vLLM, NO docker)

Isolated dequant micro-A/B vs `convert_from_uint4` (single-card, no model):
```bash
cd $HOME/AI/hpu-moe-ext
export GC_KERNEL_PATH=$PWD/tpc_kernel/build_fast/libmoe_ext_perflib_fast.so:$GC_KERNEL_PATH
# LEAN first (proven AP = the primary gate):
PT_HPU_LAZY_MODE=1 $HOME/.venvs/<oncard-venv>/bin/python \
  tests/dequant_fast_oncard_validate.py --variant 2 --experts 8 --layers 75
# then FAST (the upside; may LOUDLY skip if GC rejects the stride-8 AP):
PT_HPU_LAZY_MODE=1 python tests/dequant_fast_oncard_validate.py --variant 1 --experts 8 --layers 75
```
(The script auto-prepends the perf-lib to `GC_KERNEL_PATH` and `torch.ops.load_library`s
`build_fast/libmoe_ext_custom_op_fast.so` — both built above. It runs inside the serve
container's python, NOT the host m3calib venv, since it imports `torch`+`habana_frameworks`. The
orchestrator runs it card-free, no `--device=/dev/accel` for a build agent — but THIS validate
DOES need a free card; it belongs to the orchestrator per the lane split.)

### QUALITY GATE (a #4 arm counts as a kernel win only if ALL pass)

1. **Correctness (hard):** `relNorm(new, convert_from_uint4) ≤ 1e-2` AND ideally
   **bf16-bits-identical** on w13 + w2 (the script's gate 1/2). The CPU validation already
   PROVES byte-exact in numpy; the on-card gate confirms the GUID instantiates and the device
   matches. Plus the adversarial corrupt-nibble self-check must trip (gate 4) so the pass isn't
   vacuous.
2. **Speed (the point):** new GUID micro-bench **≥ 1.05× faster** than `convert_from_uint4`
   (clears the noise floor). LEAN ~ (b)+(c)+(d) ⇒ expect a modest win; FAST adds (a) ⇒ more,
   IF its AP instantiates. A speedup < 1.05× ⇒ **INCONCLUSIVE, not a win** (the script labels
   it so).
3. **Serve-level (only if 1+2 pass AND the wire-in is later done):** PostGraph dump shows
   **0 MB workspace** (still MME-bundled / SRAM-resident) + `HPU_STEP_TIMER` A/B on the routed
   floor shows a real ms/step drop. **Until the wire-in exists, #4 cannot produce a serve win —
   only an isolation datapoint.**

### Blocker / honest status

- **No build blocker:** kernel + perf-lib + glue all CPU-built rc=0; CPU byte-exact PASS.
- **Real blocker to a SERVE win:** the wire-in gap above (the live fused path uses the stock
  complex-guid). The isolated A/B is fully prepped and decisive for "is our unpack faster than
  Habana's"; it is NOT a serve speedup by itself.
- **Strategic dependency:** even a faster kernel only helps single-stream IF the dequant is on
  the critical path — which is exactly what **Lever #3 settles cheaply.** So the right order is:
  **Lever #3 first** (flag, decides sync-vs-work) → if dequant-work matters, run the #4 isolation
  A/B → only then consider the fused-path wire-in. Don't build the wire-in speculatively.

---

## Artifacts produced this session (CPU-only)

| path | what | state |
|---|---|---|
| `tpc_kernel/build_fast/libmoe_ext_perflib_fast.so` | FAST+LEAN TPC GUIDs (perf-lib) | built rc=0 (via existing `build_fast.sh`) |
| `tpc_kernel/build_fast/libmoe_ext_custom_op_fast.so` | PT2 torch-op glue → the 2 GUIDs | built rc=0 (via NEW `build_fast_glue.sh`) |
| `tpc_kernel/build_fast_glue.sh` | NEW additive glue build (mirrors build.sh Step-3 + ABI match) | created |
| `tests/dequant_fast_cpu_validate.py` | CPU byte-exact gate | **PASS** (ran; byte-exact + adversarial) |
| `tests/dequant_fast_oncard_validate.py` | on-card gate, no false-null | exists (parallel agent); verified hardened |

**Nothing built for Lever #3** (it is a runtime flag — `--hf-overrides num_experts_per_tok`).
