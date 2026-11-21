# ENGINE A/B OVERRIDE-PROOF — making the csengine A/B untrickable

Date: 2026-06-22  (CPU/code-only hardening; **NO Gaudi card, NO vLLM serve, NO `docker --device`**.
Only card-free `docker run --entrypoint cat` reads of served files. All edits `bash -n` / `py_compile`
clean; all self-tests re-run cold; every cache/override claim simulated.)

## TL;DR — the owner's gate, closed

The engine A/Bs (`moe_island_ab.sh` = S1, `chain_layer_ab.sh` = S2/S3) measure whether the csengine
(device-resident replay, gated `MMEL_CHAIN_LAYER=1` / `MMEL_CHAIN_MOE_OP=2`) actually **drives the
device** and **collapses the 68.8 ms step's per-layer submissions**. A FALSE result — from a **cache
stale-replay** OR a **stock/OEM-stack override** (HPU-graph replay, fused-op silent fallback, or the
flag engaging only in Python while the device runs stock) — is worse than no result. This pass hardened
the harness so **neither a cache nor an OEM override can fake a flat OR a win**:

1. **Cache-safety** — per-arm `rm -rf` fresh-capture wipe (was `rm -f`, which missed subdirs and ran
   once) **+** the env-knob fingerprint guard already auto-wipes on the engine-flag flip (verified the
   whitelist covers `MMEL_CHAIN_LAYER`/`MMEL_CHAIN_MOE_OP`/`MMEL_CHAIN_POISON`/`MODERN_MOE_EXEC`).
2. **OEM-override discriminator** — a real, robust **strace G-count** script
   (`chain_layer_gcount.sh`): counts `DRM_IOCTL_HL_WAIT_CS (0xc0386443)` per decode step at the
   **kernel ioctl boundary** (so no OEM library can fake it). ~135 unchanged = override (false flat);
   a hard drop = the engine drove the device.
3. **No silent fallback** — audited every routing seam: the live decode path **raises LOUD** on any
   chain/island/.so failure; there is **no `except → return stock`** anywhere on the served path.
4. **Poison proof** — a gated, **RMSNorm-robust** perturbation on the engine's **device output**
   (`MMEL_CHAIN_POISON=1`): garbles greedy iff the chain's device output is served; coherent-identical
   = override. (The prior `*1.15` uniform scale was washed by RMSNorm — this is additive-offset + spike.)
5. **Pre-flight** — a card-free docker-cat grep confirming the **served** in-container engine file is
   the **built** version (the `LayerChainPlan` + `WARMED` + poison markers); aborts the A/B if stale.

---

## 1. CACHE-SAFETY audit + fix  (cited)

### 1.1 The whitelist already covers the engine flags (verified, not assumed)
`common.env:29` `__MMEL_ENVKNOB_RE` includes `MODERN_MOE_EXEC`, `MODERN_MOE_EXEC_FAMILIES`, and the
wildcard `MMEL_[A-Z0-9_]+` — which matches **all** of `MMEL_CHAIN_LAYER`, `MMEL_CHAIN_MOE_OP`,
`MMEL_CHAIN_POISON`. So flipping any engine flag changes the fingerprint hash and the
`envknob_guard` (`common.env:51-71`, called from `containers.sh:67` inside `_create`, which `on` always
runs) **auto-wipes the recipe cache**. Recipe-cache validation is OFF
(`PT_HPU_RECIPE_CACHE_CONFIG=".../<key>,false,8192"`, `containers.sh:73`), so without this a flag flip
against a warm cache would **replay the old graph** — the exact stale-replay bug that invalidated weeks
of A/Bs.

**Simulated (sourced the REAL `common.env` under `set -euo pipefail`, the prior guard agent's method):**
each arm's resolved `MODEL_ENV` yields a DISTINCT fingerprint hash —
```
OFF          e6977b8d07ed4b8b      STOCK  74fd577a8a858c4e
CHAIN        68cc647bd459c57d      ISLAND 889d0add0954d90b      CHAIN_POISON 77b223a96a1a3cc3
PASS: OFF!=STOCK (MODERN_MOE_EXEC)  STOCK!=CHAIN (MMEL_CHAIN_LAYER)  STOCK!=ISLAND (MMEL_CHAIN_MOE_OP)
PASS: CHAIN!=ISLAND  CHAIN!=CHAIN_POISON (MMEL_CHAIN_POISON)   [guard never aborted -> set -e safe]
```
End-to-end guard sim (sandbox cache): first-serve records the sentinel (no wipe); same-knob re-serve
KEEPS the warm cache; a flag flip **WIPES the recipes, preserves the `.envknobs_hash` sentinel**. PASS.

### 1.2 FIX — per-arm `rm -rf` fresh-capture wipe (belt-and-suspenders over the guard)
Both A/Bs previously did **one** `rm -f "$L6_CACHE"/*` at the top (`rm -f` skips subdirectories; ran
once, not per arm). **Replaced with a `wipe_cache()` called before EVERY arm**, using
`find "$L6_CACHE" -mindepth 1 ! -name '.envknobs_hash' -exec rm -rf {} +` (removes recipes **and**
subdirs, preserves the sentinel):
- `chain_layer_ab.sh` — `wipe_cache()` def + a `wipe_cache` line before ARM_OFF/ARM_STOCK/ARM_CHAIN.
- `moe_island_ab.sh` — same, before ARM_OFF/ARM_STOCK/ARM_ISLAND.

Simulated: after `wipe_cache`, **only `.envknobs_hash` remains** (recipes + a seeded `sub2/x.bin` gone).
So each arm serves a **fresh capture** — a stale recipe cannot replay a flat or a win. (The env-knob
guard is the primary defense; this explicit wipe also covers the cold-first-serve sentinel case where
the guard records-without-wiping.)

---

## 2. OEM-OVERRIDE proof — the strace G-count discriminator  (the decisive gate)

### 2.1 The gap it closes
Every prior script **described** the G-count in comments ("run SEPARATELY: strace HL_WAIT_CS") but
**never wired it**. A flat `gap_med` with the Python `WARMED` line printed is exactly what an OEM
override looks like: the flag engaged in Python, the device ran stock. **G-warm proves the Python path;
only the kernel-ioctl count proves the DEVICE ran our chain.**

### 2.2 FIX — `mmel/chain_layer_gcount.sh` (NEW, robust, card-free-checked)
- **Finds the rank-0 worker PID inside the container** (`VLLM::Worker_TP0_EP0`, via `ps`/`pgrep`, with
  a retry loop) — the proc the bridge submits recipes from.
- **straces it at the kernel boundary**: `strace -f -q -e trace=ioctl -p <pid>` (runs *inside* the
  container, which already has `--cap-add=SYS_PTRACE`; `-f` follows the bridge's worker threads).
- **Counts `DRM_IOCTL_HL_WAIT_CS (0xc0386443)`** over a known decode window and **divides by the
  emitted token count** (bs=1 ⇒ 1 forward/token) → **WAIT_CS/step**.
- **The verdict** (Python, in-script): ARM_OFF ≈ 135 WAIT_CS/step (the stock baseline,
  `glm52-single-stream-rootcause`); ARM_CHAIN must be **≤ 80 % of OFF (a ≥20 % drop)** to call "the
  7-island chain collapsed the per-step submissions ON DEVICE". **CHAIN ≈ OFF (no drop) ⇒
  `FAIL-OVERRIDE`: an OEM/stock path overrode the chain == a FALSE FLAT** — and it tells the
  orchestrator not to trust that arm's gap_med.
- **Why strace, not the `syn_fence_count.so` interposer**: the override we must exclude is a stack that
  bypasses our code. An interposer only counts calls that go *through* it; the **kernel ioctl is counted
  no matter which library issued it** — it cannot be faked by an OEM library or a cache replay.
- LOUD failure if strace is missing or the PID is not found (does not silently pass).
- Each arm runs on a **fresh-wiped cache**, 8×768-gated, no reboot. `--check` GREEN.

S1 reuses the same script: `KEY=glm52-l6-island bash mmel/chain_layer_gcount.sh` with the ARM_CHAIN
extra set to `MMEL_CHAIN_MOE_OP=2` (documented in `moe_island_ab.sh`'s tail).

### 2.3 NO silent fallback (audited; the override cannot hide behind a coherence fallback)
- **Live decode path has NO stock fallback.** `mmel_l6_exec._mmel_decoder_forward` (`:300`) calls
  `run_chained_decoder_layer` and returns its result directly. In `mmel_l6_chain.py`:
  `_chain_layer_enabled()` branch (`:643`) `hidden_out = _run_decoder_layer_via_chain_replay(...)` then
  `return hidden_out, residual_out` (`:646`) — **not inside any try/except**; the island branch
  (`:843`) `return _run_routed_moe_via_island_replay(...)` likewise. A raise propagates and crashes the
  worker LOUD.
- **`_mmel_stock_forward` is NEVER a live fallback** — only stashed at install (`mmel_l6_exec.py:380`),
  restored at *uninstall* (`:398-399`), and used inside the **opt-in** `MmelGreedyABHarness`
  (`:680`). The harness's "coherent mode keeps STOCK output on mismatch" is confined to that
  manually-invoked harness; it is **not on the serve path**. (Confirmed by grep: the only callers of
  `_mmel_stock_forward` are install/uninstall/harness.)
- **The module-missing & op-swap seams RAISE LOUD:**
  - `_run_decoder_layer_via_chain_replay` (`:286-291`) and `_run_routed_moe_via_island_replay`
    (`:330-335`) raise `MMELChainError` if the engine module isn't importable ("never a silent
    fall-through to stock").
  - op-swap `.so`-missing (`MMEL_CHAIN_MOE_OP=1`) raises `MMELOpMissingError` (`:423`). (Our arms use
    `=2`/`LAYER`, not `=1`; the `=1` raise is covered for completeness.)
  - The chain/island `warmup_once()`/`run()` have **no swallowing except** — every precondition failure
    raises `MmelChainLayerError`/`MmelIslandError` (missing recipe, byte-size mismatch, bind-map
    mismatch, shape drift). Adversarially grepped: the only `except` in warmup is the path-based import
    fallback, which then raises if the module is genuinely absent.

**Net:** there is no code path where the engine silently degrades to stock while reporting success — so
an override shows up as either a crash (LOUD) or, if the OEM stack runs stock *underneath* a successful
Python call, as **no count drop (G-count)** and **coherent poison (below)**. It cannot present as a
clean flat/win.

---

## 3. POISON proof — RMSNorm-robust, on the engine's DEVICE output  (cited lines)

### 3.1 The prior mistake, fixed
The pre-existing `mmel_l6_chain` `MMEL_POISON` perturbs the **Python-side residual** at the seam return
(`mmel_l6_chain.py:644-645, :759`) with `*1.03 + 0.01`. **Two problems** (both the owner's flagged
failure mode): (a) it fires in **Python regardless of whether the device ran the chain**, so it
**cannot discriminate** engine-vs-OEM-override; (b) a near-uniform scale is largely **washed by
RMSNorm** (RMSNorm is scale-invariant). Left in place (harmless), but it is NOT the override proof.

### 3.2 FIX — `MMEL_CHAIN_POISON=1` on the chain's DEVICE output (`mmel_chain_layer.py`)
- **Flag + magnitude + ARMED log:** `CHAIN_POISON_ENV`, `_chain_poison_enabled()`,
  `_chain_poison_mag()` (default `8.0`, `MMEL_CHAIN_POISON_MAG` override) + an ARMED warning at import —
  `mmel_chain_layer.py` (just after `logger = _get_logger()`).
- **Applied to the device output in `run()`** — `mmel_chain_layer.py`, right before `return out` (the
  `out = tail.out_tensor.view(torch.bfloat16).view(-1, H)` the serve consumes):
  ```python
  if _chain_poison_enabled():
      mag = _chain_poison_mag()
      n = out.shape[-1]
      offs = (torch.arange(n, device=out.device, dtype=out.dtype) / max(n-1,1)) * mag  # (a) per-channel ramp
      out = out + offs                                  # fresh tensor (resident buffer untouched)
      out[..., 0] = out[..., 0] + mag * 16.0            # (b) single-channel spike
  ```
- **RMSNorm-robust by construction:** (a) a per-channel **additive** offset shifts the per-channel
  mean/variance (NOT a global scale, so it is **not** normalized away); (b) a single-channel **spike**
  saturates one feature the RMSNorm cannot re-balance. Applied on the **HPU tensor on-stream** → it
  exercises the exact served value, NOT a host copy.
- **S1 parity:** the SAME signal + SAME `MMEL_CHAIN_POISON` flag added to `mmel_moe_island.py` `run()`
  (`_island_poison_enabled()`/`_island_poison_mag()` + the device-output perturbation before
  `return out`). One knob arms whichever path the arm engages.

### 3.3 Proven RMSNorm-robust on CPU (the load-bearing claim, gated not asserted)
New self-test **E9** in `mmel_chain_layer.py` (`_e9_poison_rmsnorm_robust`) computes, with numpy on a
representative `[6144]` hidden: a **uniform 1.15× scale washes to `4.8e-7`** post-RMSNorm, while the
**additive-offset + spike moves the normalized vector by `25.459`** — a **53-million-fold** difference.
It asserts the poison move `> 0.1` AND `> 1000×` the washed scale (so greedy argmax must flip), plus the
gate predicate (only `1/true/yes/on` arms) and the mag parse. **`mmel_chain_layer self-test: 9/9
passed`** (was 8/8; deterministic across cold re-runs). The S1 island self-test is unchanged at 7/7
(the poison addition did not touch its tests); `mmel_l6_chain` 10/10.

### 3.4 The poison runtime arm — `mmel/chain_layer_poison.sh` (NEW)
Serves ARM_OFF (coherent reference) then ARM_CHAIN+`MMEL_CHAIN_POISON=1`, greedy `temperature=0`, and
**`cmp`s the two outputs**: text DIFFERS (garbled) ⇒ the chain device output is served (engine drives
the serve); text IDENTICAL (coherent) ⇒ `FAIL-OVERRIDE` (the device ran stock; the chain output was
discarded). Also asserts the `WARMED` + `MMEL_CHAIN_POISON ARMED` log markers appeared (else the chain
never engaged, so the poison was inert — not a valid test). Fresh-wiped cache, 8×768-gated, no reboot.
`--check` GREEN.

---

## 4. PRE-FLIGHT — served-code == built  (catches the served-stale-code class)

`preflight_served_code()` added to **both** A/Bs (called on-card before any arm; aborts on stale). It is
**card-free**: `docker run --rm --entrypoint cat vllm-gaudi:next <in-container-dest>` (NO `--device`),
where the in-container destination is parsed **straight out of the env's `EXTRA_MOUNTS`** (so it tracks
the real mount, never a hardcoded guess), then greps the load-bearing markers:
- **`chain_layer_ab.sh`** — served `mmel_chain_layer.py` must contain `class LayerChainPlan` **AND**
  `WARMED 7-island decode-layer chain` **AND** `_chain_poison_enabled`; served `mmel_l6_chain.py` must
  contain `_chain_layer_enabled` (the seam branch). Any miss ⇒ `PRE-FLIGHT FAIL` ⇒ **ABORT the A/B**.
- **`moe_island_ab.sh`** — served `mmel_moe_island.py` must contain `WARMED routed-island replay` **AND**
  `_island_poison_enabled`; served `mmel_l6_chain.py` must contain `_moe_island_replay_enabled`.

**Verified all markers exist in the current built files** (so the pre-flight will not false-fail), and
the served in-container path is exactly what the env mounts (`glm52-l6-chain.env` mounts host
`vllm-gaudi-patch/v1/worker/mmel_chain_layer.py` → `/opt/vllm-gaudi/vllm_gaudi/v1/worker/mmel_chain_layer.py`).
Because the image only ever runs the **bind-mounted host file** at that dest, the docker-cat reads the
exact bytes the serve will execute — a stale BUILT artifact is caught before any card.

---

## 5. THE FINAL OVERRIDE-PROOF A/B COMMANDS + CHECKLIST (the hand-off)

All RUN ON CARDS via the orchestrator (NOT a build agent). Each is 8×768-gated, fresh-wiped, no reboot.
`--check` variants are card-free and safe anywhere (they run the pre-gate self-tests).

```bash
# ---- S2/S3 (the 7-island decoder-layer chain) ----
bash mmel/chain_layer_ab.sh --check         # CARD-FREE: pre-gate (py_compile + 10/10 + 9/9), plan, gates
bash mmel/chain_layer_ab.sh                 # ON BOX: PRE-FLIGHT served=built -> per-arm rm -rf wipe ->
                                            #         ARM_OFF / ARM_STOCK / ARM_CHAIN (B3.2 + G-warm + B4.2)
bash mmel/chain_layer_gcount.sh --check     # CARD-FREE
bash mmel/chain_layer_gcount.sh             # ON BOX: THE OVERRIDE DISCRIMINATOR — strace WAIT_CS/step,
                                            #         ARM_CHAIN must DROP >=20% vs ARM_OFF (else FALSE FLAT)
bash mmel/chain_layer_poison.sh --check     # CARD-FREE
bash mmel/chain_layer_poison.sh             # ON BOX: ARM_CHAIN+MMEL_CHAIN_POISON greedy MUST garble vs OFF
bash mmel/chain_layer_byteexact.sh          # ON ONE CARD: G-byte, 1-fence chain == 7-step serial control (relNorm 0)

# ---- S1 (the single routed-MoE island) ----
bash mmel/moe_island_ab.sh --check          # CARD-FREE
bash mmel/moe_island_ab.sh                  # ON BOX: PRE-FLIGHT -> per-arm wipe -> ARM_OFF/ARM_STOCK/ARM_ISLAND
KEY=glm52-l6-island bash mmel/chain_layer_gcount.sh   # (edit ARM_CHAIN extra -> '-e MODERN_MOE_EXEC=1 -e MMEL_CHAIN_MOE_OP=2')
# poison S1: serve glm52-l6-island with MMEL_CHAIN_MOE_OP=2 + MMEL_CHAIN_POISON=1; greedy MUST garble vs OFF
```

**The untrickable checklist** — a result is trusted only when ALL pass:

| # | gate | passes when | a cache/override fakes it? |
|---|---|---|---|
| 1 | **fresh-cache wipe** | per-arm `rm -rf` (proven removes recipes+subdirs, keeps sentinel) | **No** — every arm cold-captures |
| 2 | **env-guard covers engine flags** | `MMEL_CHAIN_*`/`MODERN_MOE_EXEC` change the fingerprint hash (proven distinct) | **No** — a flag flip auto-wipes |
| 3 | **pre-flight served=built** | docker-cat greps find `LayerChainPlan`+`WARMED`+poison in the served file | **No** — a stale artifact aborts |
| 4 | **G-warm engaged** | `WARMED ...` on all 8 ranks | (Python only — necessary, not sufficient) |
| 5 | **G-count collapse (THE discriminator)** | ARM_CHAIN WAIT_CS/step **≥20 % below** ARM_OFF, counted at the kernel ioctl | **No** — kernel-boundary count, no library can fake it |
| 6 | **poison garbles** | ARM_CHAIN+POISON greedy **differs** from OFF (RMSNorm-robust device-output perturb) | **No** — coherent-identical == override |
| 7 | **G-byte** | 1-fence chain == 7-step serial control, relNorm 0.0 | (correctness, separate) |

**5 + 6 are the override discriminators**: an OEM/stock stack running the original graph underneath a
successful Python call leaves the WAIT_CS count at ~135 (gate 5 catches it) **and** discards the device
poison so the text stays coherent (gate 6 catches it). A stale cache is excluded by 1+2+3. So **neither
a cache nor an OEM override can present as a clean flat OR a clean win** — the engine A/B is untrickable.

---

## 6. FILES

**EDITED (engine — the device-output poison + its proof):**
- `vllm-gaudi-patch/v1/worker/mmel_chain_layer.py` — `MMEL_CHAIN_POISON` flag/mag/ARMED-log; the
  RMSNorm-robust additive-offset+spike on the device output in `run()`; self-test **E9** (9/9).
- `vllm-gaudi-patch/v1/worker/mmel_moe_island.py` — S1 parity: `_island_poison_enabled()` + the same
  device-output poison in `run()` (7/7 unchanged).

**EDITED (harness — cache-safety + pre-flight + override reminders):**
- `mmel/chain_layer_ab.sh` — `wipe_cache()` (`rm -rf`, per-arm); `preflight_served_code()`; self-test
  grep 8/8→9/9; G-count/G-poison gate text → the real scripts; a LOUD "this A/B alone does not exclude
  an OEM override — run G-count + poison" block.
- `mmel/moe_island_ab.sh` — same `wipe_cache()` + `preflight_served_code()` + per-arm wipes + the
  override reminder; help-text 9/9→10/10 fix.

**NEW (the override discriminators):**
- `mmel/chain_layer_gcount.sh` — strace `DRM_IOCTL_HL_WAIT_CS` WAIT_CS/step; the kernel-boundary
  override discriminator (no drop = false flat). `--check` GREEN, `bash -n` OK.
- `mmel/chain_layer_poison.sh` — serves ARM_OFF vs ARM_CHAIN+POISON, `cmp`s greedy text (coherent =
  override). `--check` GREEN, `bash -n` OK.
- `mmel/ENGINE_AB_OVERRIDE_PROOF.md` — this doc.

**Validation (CPU only, no card):** `bash -n` OK on all 4 scripts; `py_compile` OK on all 4 modules;
self-tests `9/9` (chain incl. E9), `7/7` (island), `10/10` (l6_chain), deterministic cold; env-knob
fingerprint distinctness + guard-wipe + per-arm-wipe simulated under `set -euo pipefail`; pre-flight
markers confirmed present in the built files. **No card acquired, no serve, no `--device`.**
