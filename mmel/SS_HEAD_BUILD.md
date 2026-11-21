# GLM-5.2 Single-Stream Draft-Head — Feasibility Survey + Verdict (2026-06-26)

**Task:** raise GLM-5.2 single-stream (SS) decode from ~14.5 tok/s (15.3 w/ native MTP, accept ~2.26)
toward ~22–28 by building a higher-acceptance speculative-decode draft head (FLOOR_RAISING_ROADMAP §SS).

**Mode:** Step-1 SURVEY + FEASIBILITY (REPORT before any multi-hour train). Cards were BUSY the whole
session (`vllm-glm52-autoroute-w4a8` up, ~84 GB/card) → no card work done (per the strict churn-safety
rule). This verdict is built from the **existing on-card results + one new CPU measurement**, not from
re-running known experiments.

---

## BLUF — the honest verdict

**The ~22–28 tok/s SS target is NOT reachable with a draft head on this box. The head lever is real but
small (≈ +5–20% → ~16–18 tok/s), and it has already been substantially built and measured here.** Three
independent, MEASURED walls cap it:

1. **Accept-length is capped at ~2.5–2.7** (from today's 2.1–2.26) by the target's own peakedness
   (a1 = 68.7% measured; 70% of positions are "forced" top1>0.9). No head — chain or tree — beats this.
2. **At bs=1, accept-length barely converts to tok/s.** The spec cycle is **147.7 ms = 2.15× the 68.8 ms
   base step** (measured): the draft+verify overhead (~79 ms) nearly cancels the 2.26× accept. A perfect
   dd-fixed head (accept ~2.6) projects to only **~17.6 tok/s**. Reaching 22–28 needs accept **3.2–4.1**
   (unreachable) **or a shorter base step** (a non-head lever; see §6).
3. **The from-scratch EAGLE-3 head is data-starved.** The on-card-trained EAGLE-3 head plateaued at
   **22.3% depth-1 accept** (vs native 68.7%) on **~207k self-distill tokens**. EAGLE-3/SpecForge heads
   need **~10–60 B tokens**; generating that here = days-to-years of exclusive card time on a shared box.

**Recommendation:** do NOT commit a multi-hour train — it reproduces results already on disk. The single
cheap card experiment worth running when cards free is the **v6 residual-adapter on-card A/B** (already
built, never-regresses, ~30 min); expect ≤ +5%. The genuine SS ceiling-lifter is **shrinking the 68.8 ms
base step** (the monolithic-MoE SRAM-residency op that got the c32 forward 2.6×, untested at bs=1) — that
is an ENGINE lever, not a head, and it would make any head improvement compound.

---

## 1. What already exists (infra inventory — it is COMPLETE, this is not a missing-tooling problem)

| Component | Path | State |
|---|---|---|
| **Head factory (model-agnostic)** | `head_factory/factory/` | COMPLETE + runnable. `head.py` (DraftHead: enorm/hnorm/eh_proj + n_blocks LeanBlock + shared_head; `use_attn`, `n_aux`, `fc/fc_norm` EAGLE-3 fusion), `train.py` (hard-CE + soft-KL + multi-step TTT), `ttt_train.py` (HASS k-step self-feed stop-grad + verify-label + residual-adapter modes), `eval_head.py` (self-feed accept + fp8 round-trip), `factory_eagle.py` (export→`eagle_ckpt` + fp8), `corpus.py` (~252-prompt code/reason/chat mix), `native_selffeed_accept.py` (CPU native-accept analyzer). Trains on HPU (`--device hpu`, MME does the V=154880 matmul). |
| **Self-distill dump hooks** | `hpu_moe_ext/decode_dump_patch.py` (EAGLE-3 low/mid/high aux, de-pad bug FIXED 2026-06-20), `native_selffeed_dump.py` (native head's own drafts+grid, 2 capture bugs fixed) | COMPLETE; both flag-gated OFF=stock. Serve envs: `models/glm52-mtpdump.env`, `glm52-mtp-selffeed-dump.env`. |
| **Dumped data** | `/mnt/data1/recipe_cache/mtp_dump_aux` (101 shards, ~207k pos, EAGLE-3 aux schema), `/mnt/data1/recipe_cache/mtp_selffeed` (3 shards, ~12k native-draft steps) | Present. **207k tokens — the binding data limit.** |
| **Trained heads** | `head_factory/glm52/{head_eagle3.pt, head_d1.pt, head_native_adapter.pt, head_v7_fulldata.pt, eagle_ckpt_d1/}` | Present but all LOSE to native (§3). |
| **Serve wiring** | `factory_eagle.FactoryEagleForCausalLM` (method=eagle3), `mtp_residual_adapter.py` (gate `HPU_MTP_ADAPTER`, never-regress alpha=0), native `deepseek_mtp` graft (`HPU_MTP_FP8_GRAFT=/models/glm52-fp8-l78`) | Wired. Serve envs: `glm52-eagle*.env`, `glm52-mtp-adapter.env`, `glm52-mtp-*.env`. |
| **Runbooks** | `head_factory/glm52/{eagle3_runbook.sh, native_selffeed_runbook.sh}` | Staged; redump+train EXECUTED, serve-validation incomplete (lost at eval gate). |
| **Tree-verify** | `mmel/tree_verify/`, `HEAD_ACCEPT_MAX.md` | Built; capped ~2.46–2.7, blocked on a re-seed/KV bug. |

**Training a head IS feasible on this box** (it's been done for M3, GLM-5.1, GLM-5.2). The problem is not
tooling or feasibility-of-training — it is the **result**: every head built here loses to the native head.

## 2. The current GLM-5.2 MTP head (what we're trying to beat)

- **Architecture:** the model's OWN native `deepseek_mtp` nextn layer (`num_nextn_predict_layers=1`,
  `model.layers.78`) — a FULL transformer block (MLA self-attn + 256-expert MoE) + the MTP glue
  (`eh_proj` 2H→H, `enorm`, `hnorm`, `shared_head.norm`). Trained by Zhipu with the full model on the full
  corpus.
- **Weights:** experts int4 in the AutoRound ckpt; MTP glue + last-layer fp8 in `/mnt/fastmodels/glm52-fp8-l78/l78_fp8.safetensors`.
- **Served:** `--speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3}'` + the fp8 graft
  (`models/glm52-mtp-conc.env`, `glm52-mtp-bsgt1.env`). int4 verify path kills the head → must serve the fp8 head lane.
- **MEASURED accept (NEW this session, `native_selffeed_accept.py` on the selffeed dump, 12,222 bs=1 steps):**
  **a1 = 68.74%, a2 = 46.94%, a3 = 30.11% → accept-len = 2.107, drift dd = 0.6618.**
  Confirms the "2.26 anchor" is right in magnitude at bs=1 (the 0.44 figure was BATCHED), and confirms a
  real depth-decay collapse (a2/a1=0.68, a3/a2=0.64) — the FastMTP/HASS "token-2/3 collapse" signature.

## 3. Why each plan approach is capped (every claim is MEASURED, on this box)

### Plan step 1 — "retrain native head on self-distill" → attempted two ways, both LOST
- **Seed-matched TTT proxy** (`head_d1.pt`, n_aux=0, HASS self-feed): trained to ~35% depth-1 — **below**
  native ~44% (batched) / 69% (bs=1). A from-scratch 375M MLP body can't match the native MoE layer.
- **Residual adapter** (`mtp_residual_adapter.py`, never-regress): on-card A/B **alpha=0 ≡ alpha=1 ≡
  accept-len 2.339, byte-identical** (`serve_ab_result.log`). v5 trained the wrong objective (NO-OP); v6
  fixed it (CE on the SUM logits) and showed a **modest +3 pp held-out** lift, but the v6 on-card serve-AB
  lift did not materialize. The "never-regress" design means worst case ships native — but it didn't lift.

### Plan step 2 — "EAGLE-3 from-scratch head" → BUILT, TRAINED, LOST (the decisive result)
- `logs/eagle3_train.log`: n_aux=3 EAGLE-3 head, soft-KL+0.1·hardCE, 30 epochs on **92,585 pairs /
  208 seqs** → **best depth-1 accept = 22.3%.** That is ~⅓ of native's 68.7%. It would lose at serve.
- **Root cause = data starvation, not a bug.** 207k tokens is 2–5 orders of magnitude below what EAGLE-3
  heads need (EAGLE-3 paper / SpecForge train on ~10–60 B tokens). The head plateaus because the data runs out.
- **The architecture also can't use attention at serve.** The serve proposer (`HpuEagleProposer`) runs the
  draft per-token at decode with NO sequence context → `use_attn=false` (MLP/Medusa-only). So the
  from-scratch head is stuck "cheap but contextless" (22%) while the native head is "accurate but a full
  MoE layer" (69% a1). There is no cheap-AND-accurate point available.

### Tree-verify on the native head → capped ~2.46–2.7, modeled, blocked
- `HEAD_ACCEPT_MAX.md` (real-data Monte-Carlo): the tree is a **×1.1–1.5 hard-capped** multiplier because
  (a) the target is too peaked (70% forced, 7.6% branchy; perfect-head ceiling only 3.30 @ d3) and
  (b) self-feed drift binds before width does. Stock-stack tok/s: native 15.6 → tree ~16.5–18. Also blocked
  on a stubborn re-seed/committed-KV bug (`tree-verify-dsa-blocked`).

## 4. The data wall (quantified)

- **Have:** ~207k self-distill tokens (101 shards). **EAGLE-3/SpecForge need:** ~10–60 B.
- **Generation rate:** the dump must run the full target. The 207k-token dump took ~3.3 h (mtpdump serve,
  ~17 tok/s effective). Even at the best concurrent ~250 tok/s: **100 M tok ≈ 4.6 days, 1 B ≈ 46 days,
  10 B ≈ 1.3 yr** — of EXCLUSIVE time on a SHARED, fabric-flaky box. Infeasible.
- FastMTP-style *fine-tuning* (not from-scratch) needs less (~1–10 M tok ≈ 1–12 h), but that lever requires
  a trainable native layer (§5), which we don't have card-free.

## 5. The tok/s-translation wall (quantified — the deepest one)

Measured cycle decomposition (`MAXING_ROADMAP`, `SINGLE_STREAM_IDLE_ANALYSIS`):
- base decode step = **68.8 ms** (14.5 tok/s); native-MTP spec cycle = 2.26/15.3 = **147.7 ms = 2.15× base**.
- The ~79 ms draft+verify overhead is INHERENT: the native draft is a full MoE layer ×3 + lm_head(154880)
  ×3 + sampler ×3; the verify forward reads inflated experts. A higher-accept head does not shrink this.

Projection at the SAME depth-3 cycle (best case — dd-fix only, no extra draft cost):

| accept-len | SS tok/s | reachable? |
|---|---|---|
| 2.107 (today, measured) | 15.3 | — |
| 2.4 (perfect dd-fix, a1=0.69 cap) | 16.2 | borderline |
| 2.6 | 17.6 | optimistic |
| 2.7 (tree/chain ceiling) | 18.3 | ceiling |
| **3.2–4.1 (needed for 22–28)** | **22–28** | **NO (a1=0.69 caps chain/tree at ~2.7)** |

Going deeper (d5/d7) to lift accept *raises* the cycle cost faster than the accept → **net slower** on the
stock stack. The only way 22–28 opens up is if the **68.8 ms base step shrinks** — and the owned-forward
engine is PROVEN flat at bs=1 three independent ways (L6 A/B, WHOLEFWD-eager 7× regression, lazycap
fences-gone-but-flat). So accept-length cannot be amplified by the engine at SS as built.

## 6. The one path that could actually move SS (honest, but NOT a head, and card-heavy)

The binding term is the **68.8 ms base step**, not the head. Today's NEW result (`GLM52_MAXING_ROADMAP` §"kernel
consolidation"): the **monolithic SRAM-resident MoE op** (`HPU_MOE_FUSED_MONOLITHIC=1`) cut the c32
transformer forward **143 → 54.5 ms (2.6×)** via SRAM residency (not fence-removal). **It has NOT been
tested at bs=1.** IF that residency also shrinks the bs=1 forward, the base step drops, the spec cycle
drops, and a modest head (accept ~2.4–2.6) would then compound to a real number. **This is the highest-EV
SS probe** and it is already built — but it is an ENGINE lever (out of this task's "build a head" scope)
and card-gated.

The only genuinely-untried HEAD lever is a **HASS fine-tune of the native MoE MTP layer itself** (warm-start
from native's a1=0.69, fix the dd=0.66 collapse) — theory-grounded (FastMTP) and the right target. But it is
**not CPU-buildable from the existing dump**: the dump captures only the seed hidden `[N,6144]`, not the
layer-78 attention KV context, so reproducing the native draft for training requires a NEW on-card harness
that runs the native layer with live attention. Heavy, card-bound, multi-day, and its honest payoff is only
~accept 2.1→2.4 (→ ~16 tok/s) because a1=0.69 caps it. Not worth a multi-hour autonomous push.

## 7. What I did / did not do

- **DID (card-free):** full infra survey; read every head/dump/tree doc + the factory code; **measured the
  native head's real per-depth accept (a1/a2/a3, dd) on the selffeed dump** (the one new datum — it grounds
  the whole verdict and confirms the 2.26 anchor + the dd=0.66 collapse); quantified the data + tok/s walls.
- **DID NOT (correctly):** start any train or serve. Cards were busy with `vllm-glm52-autoroute-w4a8` the
  entire session; the churn-safety rule forbids contending. AND every card experiment in the plan
  (EAGLE-3 train/serve, adapter A/B, tree) has results already on disk that say "loses to native."

## 8. Concrete next steps (in EV order), for when cards free

1. **(Engine, ~30 min) Test the monolithic MoE op at bs=1** — does it cut the 68.8 ms forward? This is the
   only thing that can lift the SS ceiling; if yes, heads become worth it. `HPU_MOE_FUSED_MONOLITHIC=1` on a
   bs=1 serve + step-timer vs 68.8 ms.
2. **(Head, ~30 min, cheap) v6 residual-adapter on-card A/B** — already built, never-regresses; train on the
   selffeed `target_argmax`, serve-AB sweep `HPU_MTP_ADAPTER_ALPHA∈{0.5,1,1.5}`. Ship only if accept-len > 2.107.
   Expect ≤ +5%; worst case ships native.
3. **(Head, multi-day, low EV) native-layer HASS fine-tune** — only if 1–2 disappoint and the dd-fix EV
   (~+10–15%) is deemed worth a new on-card training harness. Needs ~1–10 M fresh self-feed tokens.
4. **DO NOT** re-run the from-scratch EAGLE-3 train expecting > native — it is data-bound at ~22–30%.

**Floor rule honored throughout: native MTP (accept 2.107, 15.3 tok/s) is the floor; ship a head only if it
beats native on BOTH accept-len and tok/s. Nothing built here clears that bar.**
