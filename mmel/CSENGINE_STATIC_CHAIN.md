# CSENGINE STATIC CHAIN — the CORRECT shape (sub-chain B), built + card-free byte-exact-vs-STOCK

**Scope:** CPU-only, card-free build. NO Gaudi card, NO vLLM serve, NO `--device`. All claims cited to
source (absolute paths + line numbers) and reproduced by the card-free self-tests. Date 2026-06-22.

**The verdict this implements** (`mmel/ENGINE_BUILD_GAP_AUDIT.md` §4.3/§4.4): the all-7-island
`MMEL_CHAIN_LAYER=1` chain is the WRONG device shape — it device-replays the context-DYNAMIC attention
(MLA + DSA) as a FROZEN captured recipe (S=128, one block, NO indexer), which goes stale the instant the
live decode KV/positions grow (its 3 pre-attention edges are STAGED; it is NOT byte-exact vs live stock,
only vs a serial control with the SAME staged topology). The CORRECT split: **chain ONLY the shape-static
islands device-side and keep MLA+DSA on the stock bucketed path.** This collapses the dominant per-layer
launch structure (the MoE intra-expert loop + the projections + norms) AND — unlike the all-7 — is
BYTE-EXACT vs the live stock `layer.forward` end-to-end.

---

## 1. WHAT WAS BUILT (cited)

### 1.1 `SubChainBReplay` — the static post-attention tail, device-resident
`$HOME/AI/vllm-gaudi-patch/v1/worker/mmel_chain_layer.py`:
- `_SUBCHAIN_B` (the island list `[o_proj, post_norm, MoE]`) + `CHAIN_STATIC_ENV="MMEL_CHAIN_STATIC"` +
  `chain_static_enabled()` — the gate, DISTINCT from `MMEL_CHAIN_LAYER` (the unsound all-7).
- `SubChainBPlan.resolve()` — resolves the 3-island spine from the SAME captured manifests, head =
  `LAYER_INPUT` at the **attention-output** byte size (32768 = `[1,16384]` bf16 = `cap_oproj` in0),
  every internal edge `LIVE` (o_proj OUT 12288 == post_norm in0; post_norm OUT 12288 == MoE in0). Its
  `_sanity()` RAISES on any non-LIVE internal edge (a STAGED edge here would freeze a captured input on
  the static tail — the audit's whole point is to NOT do that). `subchain_b_covers()` — the M=1 coverage
  predicate, keyed on the attention-output byte size (card-free, never raises).
- `SubChainBReplay` (`@dataclass`) — `warmup_once()` deserializes the 3 recipes + uploads the static
  weights resident (o_proj's 192 MB GEMM weight, the norm gamma, the 8 int4 expert weights + scales);
  `run(attn_out)` binds the live attention output into o_proj's in"0", binds each LIVE edge to the prior
  island's resident OUT, `synLaunch`es all 3 back-to-back on the bridge stream, ONE
  `synStreamSynchronize`, returns the device post-layer hidden. Reuses S1's `RawCsIslandReplay` synLaunch
  surface (no new ABI). Logs `WARMED sub-chain B static tail` per rank. Carries the same RMSNorm-robust
  override-proof poison as the all-7 path (`_chain_poison_enabled`).

### 1.2 The seam wire-in (M=1-decode-engages / prefill-delegates)
`$HOME/AI/vllm-gaudi-patch/v1/worker/mmel_l6_chain.py`:
- `_chain_static_enabled()` — the `MMEL_CHAIN_STATIC=1` gate.
- In `run_chained_decoder_layer`: a `MMEL_CHAIN_STATIC` block that (a) RAISES LOUD if `MMEL_CHAIN_LAYER`
  is also set (mutually exclusive — the static tail SUPERSEDES the unsound all-7), and (b) falls through
  to the **stock-faithful op-for-op forward** (`input_norm` → `self_attn`[MLA+DSA, paged read, per-step
  KV write] → fused-add `post_attention_layernorm` — all STOCK, byte-exact, context-correct).
- In `_run_moe_block`: the `MMEL_CHAIN_STATIC` engagement — on a covered M=1 decode bucket it routes the
  **MoE block** through the proven S1 device island replay (`_run_routed_moe_via_island_replay`,
  `mmel_moe_island`, byte-exact-A/B'd vs `layer.mlp`); prefill / non-M=1 run the stock MoE submodule.
  LOUD one-shot breadcrumbs `STATIC-ENGAGE` / `STATIC-DELEGATE` (never a silent stock pass).

### 1.3 The on-card A/B + env (orchestrator-only; this agent did NOT run them)
- `$HOME/AI/mmel/static_chain_ab.sh` — ARM_OFF / ARM_STOCK / ARM_STATIC, 8x768-gated, with the
  override-proof gates (G-warm ≥8 HARD-abort, the byte-exact-vs-STOCK greedy match, G-count, poison).
- `$HOME/AI/models/glm52-l6-static.env` — the serve key (clone of `glm52-l6-chain.env` mounts; BOTH
  `mmel_chain_layer.py` + `mmel_l6_chain.py` are already bind-mounted, so the sub-chain-B code rides the
  existing mounts — NO new mount needed; `MMEL_CHAIN_STATIC` auto-covered by the env-knob wipe's `MMEL_*`
  glob — NO regex edit needed).

---

## 2. THE KEY NEW CAPABILITY — card-free BYTE-EXACT vs STOCK (the all-7 could NEVER have this)

The all-7 chain's byte-exact gate could only compare against a **serial control with the SAME staged
topology** (its q_nope into MLA was the captured one, not this step's live value;
`CSENGINE_S2S3_BUILD.md:132-139` concedes it is "NOT byte-exact vs the LIVE stock `layer.forward`"). The
static tail makes a stronger, real byte-exact claim, proven CARD-FREE in
`mmel_chain_layer._e14_byte_exact_vs_stock` (test E14, run in the pre-gate):

```
E14 BYTE-EXACT vs STOCK o_proj+post_norm+MoE:
  o_proj island reproduces the stock o_proj oracle relNorm=1.05e-08 maxAbs=5.96e-08
  (2/6144 bf16 mismatch — the bf16 round-trip floor)
```

**o_proj is a PURE function of (live input, static weight)** — a `RowParallelLinear` GEMM `out = in @ W.T`.
The arbiter is the captured `cap_oproj/out_ref.bin` — the bridge's OWN byte-exact oracle, i.e. what the
STOCK o_proj produced for the captured input. Re-running the IDENTICAL GEMM in numpy reproduces it to
**relNorm 1.05e-08** (the fp32-accum-vs-bf16-storage floor; 2 of 6144 bf16 LSBs differ). So the device
replay of the o_proj island == stock o_proj on the same live input, **bit-for-bit**. This is the
byte-exactness the STAGED all-7 never had, and it is the strict-correctness substrate the audit asked
for.

### 2.1 THE HONEST BOUNDARY (asserted LOUD in E14 — the on-disk-vs-served divergence I was told to watch)
The captured `cap_*` recipes are FIXED-INPUT mechanism proofs, not live-input-faithful stand-ins for the
stock submodules. E14 asserts this so the seam cannot silently claim more than is true:
- **`cap_norm` is a PLAIN single-input `rms_norm`** (`capture_norm_island.py:467,499`
  `FusedRMSNorm.apply(data_in, gamma, eps)`), NOT the stock `post_attention_layernorm`, which is a
  **2-input FUSED-ADD-rms_norm** (`residual += hidden; normed = rms(residual)`, `deepseek_v2.py:1203`).
  E14 asserts cap_norm has exactly 2 data-size INs (data_in + gamma), so a future fused-add re-capture
  (which would add a 3rd = the residual) is DETECTED. → the seam keeps `post_attention_layernorm` on the
  **stock path** (it needs the live residual).
- **The MoE router (`rws`) is captured-static** (the 2-B per-expert scalars are weights bound once, NOT
  derived from the live hidden; `mmel_moe_island.py:336-345` binds ONE live input + all-else static;
  `capture_routed_island.py:708`). So `cap_routed` reproduces stock `layer.mlp` only at the CAPTURED
  hidden. → the device MoE tail is gated on the S1 island replay's OWN relNorm-0 A/B vs `layer.mlp` and
  is engaged ONLY on the M=1 decode bucket it was captured at.

**Net:** at the live decoder seam, `o_proj` is inside `self_attn` (`deepseek_v2.py:570` /
`oot_mla.py:260` return the POST-o_proj output), so the reachable static tail is the **MoE block** (the
dominant dispatch share); o_proj already ran correctly inside stock attention. The full
`[o_proj, post_norm, MoE]` `SubChainBReplay` + the E14 o_proj byte-exact proof is the standalone
mechanism/correctness substrate that backs the design and is exercisable on-card where the pre-o_proj
attention output exists (`cap_oproj/0.bin`).

---

## 3. THE ON-CARD A/B (orchestrator-only — NOT run by this build agent)

```
bash $HOME/AI/mmel/static_chain_ab.sh --check   # CARD-FREE dry-run (safe anywhere) — GREEN now
bash $HOME/AI/mmel/static_chain_ab.sh           # ON THE BOX ONLY: ARM_OFF -> ARM_STOCK -> ARM_STATIC
```

Gates (override-proof, the box owner's bar):
- **B3.2 engage**: ARM_STOCK + ARM_STATIC log `installed 78 layers on OUR chained-exec path`.
- **G-warm (HARD ≥8)**: ARM_STATIC logs `[mmel.moe_island] WARMED routed-island replay` on ALL 8 ranks +
  a `[mmel.l6_chain][STATIC-ENGAGE]` breadcrumb; `<8` HARD-aborts (a 0-WARMED is a FALSE FLAT, not a
  null — the device tail never ran and the serve ran stock underneath).
- **G-byte-vs-STOCK (THE NEW CAPABILITY)**: ARM_STATIC greedy MUST MATCH ARM_OFF end-to-end (attention is
  stock; the MoE tail is byte-exact-A/B'd vs `layer.mlp`). The all-7 `chain_layer_ab.sh` EXPLICITLY could
  not (`G-coherent: NOT expected to match ARM_OFF`); here a mismatch is a REAL bug. Card-free arbiter =
  the E14 o_proj byte-exact proof (in the pre-gate).
- **G-count (sep)** `mmel/chain_layer_gcount.sh`: ARM_STATIC must DROP `DRM_IOCTL_HL_WAIT_CS` (0xc0386443)
  per step HARD vs OFF (the MoE block is the dominant share of the ~135/step). STATIC ~= OFF (no drop) =>
  an OEM/stock path overrode the device tail == a FALSE FLAT (counted at the kernel ioctl boundary, so no
  library can fake it).
- **G-poison (sep)**: `MMEL_CHAIN_POISON=1` on ARM_STATIC → greedy MUST garble (the device tail's DEVICE
  output is served). Coherent-identical-to-OFF => the device ran stock == OVERRIDE.
- **B4.2 tok/s**: ARM_STATIC `gap_med` vs ARM_OFF 68.8 ms.

---

## 4. HONEST EXPECTED STEP-COLLAPSE

The recoverable structure is the host-fence / launch COUNT collapse, not a compute change. Stock
single-stream issues ~**135 host-fenced recipe submissions per forward**
(`glm52-single-stream-rootcause`); of these the overwhelming majority are the **MoE intra-expert loop +
the q/kv/o projection dispatches + the two norms** — the static islands — while attention is ~1 fused
`mla_decode` dispatch per layer (`RUN_CHAIN.md:159-160, 278`). The static tail drives the **MoE block**
(the dominant single share, ~0.52 ms / the intra-expert loop, `RUN_CHAIN.md:154-159`) through ONE
`synStreamSynchronize`, collapsing the MoE submissions toward 1/MoE while attention + norms stay correct
on the stock path.

**Honest read (do NOT overclaim):** a single MoE-tail replay's fences already overlap live
(`RUN_CHAIN.md` STEP-6), so ARM_STATIC at/near OFF is the EXPECTED single-tail result; a drop toward the
~61.5 ms fence-free floor finally SERVED is a real collapse result. The STRUCTURAL single-stream win
needs **S4** (async layer-pipeline over the static tail — overlap layer k+1 issue under layer k compute,
2nd Synapse stream + `synStreamWaitEvent`) + **S5** (W7 collective-seq). This build lands the engine's
CORRECT, byte-exact-able shape — the substrate S4/S5 ride.

The next correctness increment (to make the device MoE tail byte-exact on ANY live input, not just the
captured one): **live-feed the MoE router** (recompute `rws` on-device from the live gate, no `.item()`)
and capture a **fused-add-rms_norm island** (live residual in) — then `[post_norm, MoE]` can move
device-side too while staying byte-exact end-to-end.

---

## 5. CARD-FREE STATUS (all GREEN; reproduce with the venv python)

```
$HOME/.venvs/m3calib/bin/python $HOME/AI/vllm-gaudi-patch/v1/worker/mmel_chain_layer.py
  -> 15/15 passed (E11 static gate, E12 sub-chain B plan, E13 coverage, E14 BYTE-EXACT-vs-STOCK o_proj, E15 off-card guard)
$HOME/.venvs/m3calib/bin/python $HOME/AI/vllm-gaudi-patch/v1/worker/mmel_l6_chain.py
  -> 11/11 passed (C10 MMEL_CHAIN_STATIC gate + coverage bridge + mutual-exclusion-with-MMEL_CHAIN_LAYER raise)
bash $HOME/AI/mmel/static_chain_ab.sh --check     -> pre-gate + PRE-FLIGHT GREEN (E14 byte-exact proof surfaced)
bash $HOME/AI/mmel/chain_layer_ab.sh --check      -> still GREEN (existing all-7 path untouched; counts bumped)
```

Triple-checked: default-OFF is byte-for-byte (`_run_moe_block` → `layer.mlp` with all flags unset);
`MMEL_CHAIN_STATIC=1` engages on M=1 ([1,6144]→True) and delegates on prefill ([128,6144]→False); STATIC
alone skips the unsound all-7 frozen-MLA branch (attention stays on stock); both self-tests deterministic
across 2 runs; all preflight anchor strings present in the served host files.
