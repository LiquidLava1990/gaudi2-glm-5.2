# CONCURRENCY_READY — execute-ready verdict + exact run command for the conc sweep

**Date:** 2026-06-22 · **Scope:** CARD-FREE readiness check (no card touched, no serve run, no
`--device`). Makes the banked concurrency sweep (`CONCURRENCY_RUNPLAN.md`, `conc_sweep.sh`)
**execute-ready** and verifies the fp8 link-bug fix actually engages on the real image.

> Companion to `CONCURRENCY_RUNPLAN.md` (the design) and `DEQUANT_KERNEL_DIG.md §10` (the fp8
> loader fix). This file is the **go/no-go + the exact corrected command**, with the two trap-
> closers the RUNPLAN omitted: (1) the fp8-ENGAGEMENT gate, (2) the right API endpoint/key.

---

## 0. VERDICT — RUNNABLE (with 3 corrections baked into the command below)

**The sweep IS runnable as-is on the box.** The fp8 route-b path engages on the real
`vllm-gaudi:next` image (proven card-free below). Three things the RUNPLAN/scripts got wrong are
**corrected in the run command in §4** — none is a blocker, all are config/arg fixes:

| # | What the RUNPLAN/script says | The reality (verified) | Fix (in §4) |
|---|---|---|---|
| C1 | `--api localhost:8000 --key EMPTY` | the box binds **`<SERVER_IP>:8000`** (Tailscale) with a **real API key** (`common.env`); the discriminator threads `--key` into `AsyncOpenAI(api_key=...)` → `EMPTY` would 401 → `agg=0` FALSE-NULL | `--api <SERVER_IP>:8000 --key 91516…` |
| C2 | neither `conc_sweep.sh` nor `conc_discriminator.py` checks **fp8 engagement** | a non-engaged fp8 reads as a low-tok/s "int4-like" datapoint = exactly the FP8B2 false-null trap | add the **§3 fp8-ENGAGEMENT gate** between serve-up and sweep (hard stop if `fp8-op-loaded=0`) |
| C3 | the raw-tok/s A/B `glm52/ab_fp8routeb_conc.sh` calls `bench_client.py --host … --prompt-tokens …` | `bench_client.py` only accepts `--base-url/--api-key/--model/--concurrency/--num-prompts/--max-tokens` → **`unrecognized arguments`**, the A/B script CRASHES | use the **corrected inline `bench_client` call** in §4 (or skip it — the discriminator already reports agg tok/s) |

**`_co` patch: NOT NEEDED for this sweep.** (Justification §2.)
**Cache-wipe: AUTOMATIC + one explicit wipe of the int4 control.** (Justification §5.)

---

## 1. fp8 ENGAGEMENT — PROVEN on the real image (the on-disk-vs-image lesson, applied)

The brief's hard lesson: verify against the REAL in-image symbols, not the on-disk copy. **Done —
and here the on-disk copy *is* the in-image copy**, because `containers.sh` mounts the plugin live:

```
containers.sh:56   -v "$HERE/hpu-moe-ext:/opt/hpu-moe-ext"
containers.sh:60   pip install --no-deps -e /opt/hpu-moe-ext …    # editable: on-disk .py + .so ARE what runs
```

So the fp8 fix lands in the container the moment the serve starts. The decisive card-free proof,
run **inside `vllm-gaudi:next` with NO `--device`, under `PT_HPU_LAZY_MODE=1`** (the serve mode):

```
is_lazy() = True
LOADER RETURNED: fp8 op OBJECT (engaged)          # _load_fp8_fused_op() did NOT return None
torch.ops.hpu_moe_ext_fp8.fused_expert_fp8 registered: True
schema: hpu_moe_ext_fp8::fused_expert_fp8(Tensor x, Tensor w13_packed, Tensor w13_scale,
    Tensor w13_zp, Tensor w2_packed, Tensor w2_scale, Tensor w2_zp, Tensor router_weight,
    Tensor? w13_fp8_scale=None, Tensor? w2_fp8_scale=None) -> Tensor
```

Why FP8B2 (06-22 00:37) read `fp8-op-loaded=0`: it ran **before** the lazy `.so` was rebuilt.
- `libmoe_fused_expert_fp8_lazy.so` mtime = **06-22 01:37:03** (1h AFTER the FP8B2 run).
- The lazy `.so` now: `validate_inputs` refs = **0** (correct — lazy frontend has no EagerOpBase);
  `TORCH_LIBRARY_init_hpu_moe_ext_fp8` present; 96 `habana_lazy::*` refs; rodata carries
  `fp8_gemm`/`convert_to_fp8`/`reduce_max_multi_dim_fwd` (`BUILD_FP8_NODES=1`).
- The loader (`fp8_routed_moe.py:612`) selects `…_fp8_lazy.so` under `is_lazy()`, and (`:640`) wraps
  the load in `try/except OSError` with a LOUD error naming the mode/.so mismatch → no silent
  false-null can recur.

**Signature match:** the in-image registered schema's trailing optionals
(`w13_fp8_scale=None, w2_fp8_scale=None`) match exactly how the driver `fp8_fused_moe` calls the op
(`moe_wna16_hpu.py:1638-1644` passes them positionally; the sweep env leaves them **None** = the
two-hop path). No arity mismatch (the trap the brief warned about) — verified against the image.

**Sweep env engages the TWO-HOP path (not DIRECT):** `glm52-fp8routeb-timed.env` sets
`HPU_MOE_FP8_FUSED=1` + `HPU_MOE_FP8_EXPERTS=1` but **NOT** `HPU_MOE_FP8_DIRECT`. So:
- the engagement log line is **`loaded FUSED fp8 op torch.ops.hpu_moe_ext_fp8.fused_expert_fp8`**
  (`fp8_routed_moe.py:664`), i.e. **`fp8-op-loaded=1`**.
- the `_alloc_fused_fp8_scale precomputed … DIRECT` line (`moe_wna16_hpu.py:448`) is **DIRECT-only**
  → it will **NOT** appear, and **must not** be required by the engagement check (the
  `ab_fp8B.sh` check that ANDs `alloc-direct-scale` is **wrong** for the two-hop sweep env — see §3).
- at concurrency `tokens*top_k ≫ HPU_MOE_ROUTED_K(8)` → `K=None` → the **all-expert fp8 MME**
  regime (the throughput path), every expert through the fused fp8 op.

---

## 2. THE `_co` PATCH — **NOT NEEDED** for the concurrency sweep (decision + justification)

**Decision: DO NOT apply `conc_moe_bsgt1_co.patch` for the sweep. It is a no-op for this run and
irrelevant to the fp8 throughput path.**

Justification, against the real code:
1. **The patch only affects a gated branch the sweep never enters.** It wraps the `.unbind(0)`
   feed in the **T>1 SEQUENTIAL** branch of `fused_expert_routed.py:571-574` (the **int4** routed
   op). That branch is taken **only when `HPU_MOE_ROUTED_BSGT1=1`**. None of the sweep/control envs
   set it — verified: `grep -L HPU_MOE_ROUTED_BSGT1` over `glm52-fp8routeb-timed.env`,
   `glm52-conc-timed.env`, `glm52-fp8routeb.env`, `glm52-conc.env` → **set in NONE**. So the broken
   relNorm-1e11 path is never executed during the sweep; the patch would change nothing.
2. **The sweep's throughput path is a DIFFERENT op.** The fp8 lever runs
   `torch.ops.hpu_moe_ext_fp8.fused_expert_fp8` (all-expert, K=None) via
   `fp8_routed_moe.fp8_fused_moe`. The bs>1 breakage is in the **int4** `fused_expert_routed.py`
   SEQUENTIAL op — not on the fp8 sweep's critical path at all.
3. **The RUNPLAN itself says so:** §1 lever #4 — the `_co` fix is "**NOT a c≥16 throughput
   multiplier** (union saturates E=32 by bs≈16)"; it is the single-stream/MTP-verify lever (Step
   B1), orthogonal to the c-sweep.

**If/when the `_co` patch IS wanted (Step B1, separate lane, card free):** it is a **`.py` edit**
(not pure-config) — an `Edit` on the 3 lines at `fused_expert_routed.py:571-574`. The anchor is
unique (`grep -n "list(w13p.unbind(0))"` → one hit, line 573) and the `_co`/`_cs` helpers exist
(`fused_expert_routed.py:462-465`). Keep a no-clone copy for the adversarial A/B. **Do this only
when the card is free for the bs>1/MTP-verify step — it is NOT part of the concurrency sweep.**

---

## 3. THE fp8-ENGAGEMENT GATE (closes the FP8B2 false-null trap — the RUNPLAN omitted this)

`conc_discriminator.py` / `conc_sweep.sh` do **not** check whether fp8 actually engaged. So a
non-engaged fp8 serve would silently produce int4-class numbers = a false null (exactly FP8B2).
**Gate the fp8 serve on the loader line BEFORE running the sweep** (two-hop env → check the
`loaded FUSED fp8 op` line, do **NOT** require the DIRECT alloc line):

```bash
# fp8-ENGAGEMENT GATE — run AFTER the fp8 serve is healthy, BEFORE conc_sweep.sh.
# Two-hop env (glm52-fp8routeb-timed): the proof is the op-load line. DIRECT-scale is NOT expected.
CN=vllm-glm52-fp8routeb-timed
FP8OP=$(docker logs "$CN" 2>&1 | grep -c "loaded FUSED fp8 op torch.ops.hpu_moe_ext_fp8.fused_expert_fp8")
FP8FAIL=$(docker logs "$CN" 2>&1 | grep -ciE "FAILED to load FUSED fp8 op|did NOT .*register|fp8 .*absent|falling back")
echo "fp8-op-loaded=$FP8OP  fp8-load-failures=$FP8FAIL"
docker logs "$CN" 2>&1 | grep -iE "loaded FUSED fp8 op|FAILED to load FUSED fp8|fused_expert_fp8" | sed 's/\x1b\[[0-9;]*m//g' | head
if [ "$FP8OP" -lt 1 ] || [ "$FP8FAIL" -gt 0 ]; then
  echo "*** ABORT: fp8 did NOT engage -> the sweep would be a FALSE NULL (int4 in disguise)."
  echo "    The hardened loader logs the exact mode/.so mismatch above. Fix before sweeping."
  exit 1
fi
echo "OK: fp8 route-b ENGAGED (two-hop all-expert fused fp8 op) -> sweep numbers are REAL fp8."
```

(`fp8-op-loaded` should be **8** here — one per TP worker — but `>=1` is the pass bar; the loader
guard makes any residual failure LOUD.)

---

## 4. THE EXACT ORCHESTRATOR RUN SEQUENCE (do NOT auto-run — user/orchestrator runs on the box)

All steps are **8×768-guarded** (cards idle before each serve; clean release after) and **SERIAL**
(one serve on the 8 cards at a time). `conc_sweep.sh` already does the in-script 8×768 gate, the
fabric Δ snapshot, and the bad-run guard.

```bash
cd $HOME/AI
KEY=${VLLM_API_KEY}    # from common.env (API_KEY)
API=<SERVER_IP>:8000                                  # Tailscale bind (NOT localhost)

# ============================================================================================
# PRE-FLIGHT (memory hard gates): cards idle (8x768) + clean fabric (idle x2, Δ≈0 over 180s).
# ============================================================================================
hl-smi --query-aip=index,memory.used --format=csv,noheader   # MUST be 8x ~768 MiB
# (fabric: trust a 180s delta on socket-0 local_faults/toggles — delayed onset; a fresh snapshot lies)

# ============================================================================================
# STEP 0 — int4 CONTROL (the baseline curve + the discriminator wall). Establishes 972 @ c=256.
# ============================================================================================
# Cache hygiene: the int4 control key has a stale cache from a prior run -> wipe for a clean baseline
# (the STALE-RECIPE GUARD also auto-wipes if any plugin .py/.so is newer; explicit wipe is belt-and-braces).
rm -rf /mnt/data1/recipe_cache/glm52-conc-timed/*
./containers.sh on glm52-conc-timed            # int4 + step-timer (own cache key)
# wait healthy (~190s cold): loop curl http://$API/health with Bearer $KEY until 200, abort if container dies
bash mmel/conc_sweep.sh --cname vllm-glm52-conc-timed --api "$API" --key "$KEY" \
     --model glm52 --levels 1,16,64,128,256 --tag int4
./containers.sh off glm52-conc-timed
for i in $(seq 1 36); do sleep 5; [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = 8 ] && break; done   # 8x768 release gate

# ============================================================================================
# STEP 1 — fp8 ROUTE-B (the headline). Cache ABSENT -> fresh compile (no stale risk). NO wipe needed.
# ============================================================================================
./containers.sh on glm52-fp8routeb-timed       # route-b two-hop fp8 + step-timer (own cache key, absent->fresh)
# wait healthy (~190-240s cold; fp8 .so compiles on first start)

# ---- fp8-ENGAGEMENT GATE (§3) — HARD STOP if fp8 did not engage (else FALSE NULL) ----
CN=vllm-glm52-fp8routeb-timed
FP8OP=$(docker logs "$CN" 2>&1 | grep -c "loaded FUSED fp8 op torch.ops.hpu_moe_ext_fp8.fused_expert_fp8")
FP8FAIL=$(docker logs "$CN" 2>&1 | grep -ciE "FAILED to load FUSED fp8 op|did NOT .*register|falling back")
echo "fp8-op-loaded=$FP8OP fp8-load-failures=$FP8FAIL"
[ "$FP8OP" -ge 1 ] && [ "$FP8FAIL" -eq 0 ] || { echo "ABORT: fp8 not engaged -> false null"; ./containers.sh off glm52-fp8routeb-timed; exit 1; }

# ---- the discriminator sweep (agg tok/s + AIP + idle-subtracted host-cores + step-timer + fabric Δ) ----
bash mmel/conc_sweep.sh --cname vllm-glm52-fp8routeb-timed --api "$API" --key "$KEY" \
     --model glm52 --levels 1,16,64,128,256 --tag fp8routeb

# ---- (optional) raw tok/s A/B at c=8/16/32/50. NOTE: glm52/ab_fp8routeb_conc.sh is BROKEN
#      (calls bench_client with --host/--prompt-tokens, which it does not accept). Use this
#      corrected inline call instead, while the fp8 serve is still up: ----
for c in 8 16 32 50; do
  echo "--- fp8 c=$c ---"
  $HOME/.venvs/m3calib/bin/python bench/bench_client.py \
    --base-url "http://$API/v1" --api-key "$KEY" --model glm52 \
    --concurrency "$c" --num-prompts $((c*4)) --max-tokens 256
done
./containers.sh off glm52-fp8routeb-timed
for i in $(seq 1 36); do sleep 5; [ "$(hl-smi --query-aip=index,memory.used --format=csv,noheader 2>/dev/null | grep -c '768 MiB')" = 8 ] && break; done

# ============================================================================================
# STEP 2 — TRIPLE-CHECK the knee (re-run the winning level only; confirm tok/s + verdict reproduce)
# ============================================================================================
# e.g. if the fp8 knee is c=128: re-up glm52-fp8routeb-timed, re-run the §3 gate, then:
#   bash mmel/conc_sweep.sh --cname vllm-glm52-fp8routeb-timed --api "$API" --key "$KEY" \
#        --model glm52 --levels 128 --tag fp8routeb_recheck
# teardown + 8x768 gate as above.

# ============================================================================================
# TEARDOWN — confirm clean release; NO reboot (memory rule).
# ============================================================================================
./containers.sh off
hl-smi --query-aip=index,memory.used --format=csv,noheader   # expect 8x ~768 MiB
```

---

## 5. CACHE / MOUNT — verified

- **Mount:** `containers.sh` editable-mounts `hpu-moe-ext` and `pip install -e` at every `on` →
  the rebuilt fp8 `.so` (06-22 01:37) + the hardened loader are LIVE in the serve (proven §1). No
  image rebuild needed; the fix is on the host filesystem the container mounts.
- **STALE-RECIPE GUARD (`containers.sh:42-46`):** auto-wipes a key's recipe cache when any
  `hpu-moe-ext` `*.py`/`*.so` is newer than the cache's newest file. The fp8 `.so` (06-22 01:37) is
  newer than the existing `glm52-conc-timed` cache (newest file 06-22, but predates the .so) →
  **the guard fires automatically** if needed. The explicit `rm -rf …/glm52-conc-timed/*` in Step 0
  is belt-and-braces for a clean int4 baseline.
- **`glm52-fp8routeb-timed` cache: ABSENT** → fresh compile on first `on`; **no stale recipe
  possible**, no wipe needed.
- **Fabric gate:** `conc_sweep.sh` snapshots socket-0 `local_faults`/toggles at t0 and t1 (the
  180s delayed-onset rule); at the deep-c knee a Δ>0 + a ~11-27 tok/s plateau = STOP & flag
  hardware (no software beats a flapping 8-way collective).

---

## 6. WHAT'S OWED / BLOCKERS

**No blocker. Runnable now** with the §4 command (the 3 corrections baked in). Owed = nothing for
the fp8 sweep itself; the items below are pre-existing script hygiene, already worked around in §4:

- `glm52/ab_fp8routeb_conc.sh` is **broken** (`bench_client` arg mismatch — C3). The §4 inline
  `bench_client` call replaces it; the discriminator already reports agg tok/s, so the A/B script
  is optional. (Fixing the script itself is a 1-line `.py`/`.sh` edit, out of scope for "make the
  sweep runnable" — the discriminator is the primary instrument.)
- The fp8-ENGAGEMENT gate (§3) is **not** in `conc_sweep.sh`; it is provided as a pre-step in §4.
  (Could be folded into the harness as a `--fp8-engage-check` flag later; not required to run.)
- All hard gates (8×768 idle, clean-fabric 180s Δ, SERIAL, triple-check the knee) are memory rules,
  enforced in §4 and partly inside `conc_sweep.sh`.

**Bottom line:** fp8 route-b engages on the real image (card-free proven); the `_co` patch is a
no-op for this sweep; cache hygiene is automatic + one explicit int4 wipe; the only real defects
were the wrong API endpoint/key, the missing fp8-engagement gate, and a broken A/B helper — all
corrected in the §4 command. **GO.**
