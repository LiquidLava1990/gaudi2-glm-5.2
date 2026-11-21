# Head-TTT — lifting the GLM-5.2 native MTP head's self-feed accept (the dd lever)

**Goal (this run):** scope, set up, and execute (as far as card-free possible) the HEAD-TTT lever that
HEAD_ACCEPT_MAX.md §4 names as the *only* path past the tree's ~2.7 accept ceiling — train the head to
stay accurate when fed its OWN prior drafts (self-distillation), lifting the self-feed drift `dd` from the
fitted **0.819** toward **0.93–0.95** so deeper draft positions pay, which takes the WINNER tree
`[4,2,2,1]@budget=32` from **2.70 → ~3.0–3.3 accept** (×1.33–1.45 over native-d3 2.26).

**Date:** 2026-06-22. **CARD-FREE.** No Gaudi, no vLLM serve, no `--device=/dev/accel`.

---

## 0. BLUF — the verdict

| question | answer |
|---|---|
| **Is card-free TTT of the *native* MTP head possible NOW?** | **NO.** The native head (model layer 78) is a full GLM-MoE-DSA decoder (256 experts + DSA indexer, ~10 GB fp8) — not CPU-runnable. And **no dump on disk contains the native head's own self-feed trajectory** (its drafted tokens / its own hidden at draft positions 2..K). You cannot fit `dd` card-free because `dd` is a property of a head we can neither run nor observe off-card. |
| **Is card-free TTT of the *from-scratch* head possible?** | **YES — and it was already built** (`ttt_train.py`), but it is **the wrong lever.** The from-scratch head is **data-saturated** (teacher-forced a1 = self-feed a1 = **18.41%**, re-measured), so even a perfect TTT lifts it ~1.19 → ≤1.8 — still **below native 2.26.** It does not touch the native head's dd. |
| **Projected payoff IF the native-head TTT lands on-card** | accept-len **3.0–3.3** (dd 0.93–0.95, conservative measured slope) → up to **~3.5** if the runner-up slope also lifts to EAGLE's 0.136. **×1.33–1.55 vs native-d3 2.26.** (Reproduced from HEAD_ACCEPT_MAX's own closed-form model — see `head_ttt_projection.py`.) |
| **Verdict** | **NEEDS ON-CARD DATA-GEN.** The dd lever is real and worth it, but it requires (a) a new on-card *native-head self-feed* dump (a capture the current `glm52-mtpdump` does NOT produce), then (b) an on-card TTT train of a thin **adapter on the native head's seed**, then (c) on-card eval. Card-free work delivered: the machinery is proven to run, the projection is pinned, and the exact on-card scripts are written below. |

> **Honesty correction (important).** The prior `TTT_TUNE_DESIGN.md` + `ttt_train.py` aim TTT at the
> **from-scratch** DraftHead's self-feed cliff (a2 collapse 28→4.6%). That cliff is real but it is on a
> **dead** head — fixing it cannot beat native. HEAD_ACCEPT_MAX.md §4's "fix dd 0.82→0.93/0.95" lever is a
> property of the **native** head, a different object. This doc separates the two and routes the real lever
> to the only place it can run: on-card, against the native head.

---

## 1. The TTT objective (concrete)

**What we are reducing:** *self-feed drift* — the head's per-step accept decay when, at draft positions
2..K, it consumes its OWN previous output hidden + its OWN previous argmax token (the serve loop,
`hpu_eagle_factoryeagle.py propose()`), instead of the real committed hidden/token (teacher forcing).
HEAD_ACCEPT_MAX.md models this as a multiplicative `dd` on per-depth recall; the served native head's
2.26@d3 fits **dd = 0.819** (native per-pos accept ≈ [0.69, 0.57, 0.46, …]). Past d4 the chain collapses.

**The objective:** self-distillation / HASS-EAGLE **training-time-test (TTT)** — unroll the draft `K` steps
*during training* along the head's OWN feedback (seed from the real dumped hidden/token so a1 is preserved;
feed back the head's own argmax + own output hidden for steps 2..K), with a `decay^i`-weighted per-step
soft-KL+hardCE loss against the target's top-K at `t+i+1`. Minimizing that loss directly attacks a2..aK =
raises `dd`. **Verify stays greedy on the TARGET → byte-exact output** (TTT only changes how many tokens
commit per verify, never which tokens). This is exactly the loss `ttt_train.py:ttt_loss()` implements;
the open question is only *which head it trains* (see §3).

---

## 2. The training-signal inventory (what is on disk) — REAL, verified this run

`/mnt/data1/recipe_cache/mtp_dump/` (87 shards) and `/mnt/data1/recipe_cache/mtp_dump_aux/` (101 shards).
Per-shard keys (inspected directly):

| field | mtp_dump | mtp_dump_aux | what it is |
|---|---|---|---|
| `hidden` | `[N,6144]` | `[N,6144]` | the TARGET model's final-layer hidden at each decode position |
| `hidden_aux` | — | `[N,18432]` | the 3-layer (low/mid/high) pre-norm residual stack for EAGLE-3 fusion |
| `target_ids` | `[N]` | `[N]` | the committed/greedy next token (`topk_ids[:,0]==target_ids`, verified 1.0000) |
| `topk_ids` / `topk_logits` | `[N,64]` | `[N,32]` | the TARGET model's top-K **distribution** (the soft-KL teacher) |
| `positions`, `seq_ids` | `[N]` | `[N]` | per-request position + request id (for contiguous-sequence grouping) |

**Volume:** mtp_dump ≈ **89k** on-policy greedy decode positions; mtp_dump_aux ≈ **207k**. Plenty for a
small head. **On-policy** (dumped along GLM-5.2's OWN greedy gens via `glm52-mtpdump.env`).

**THE GAP (decisive):** every dump holds the **TARGET's** hidden + the **TARGET's** distribution. **None
holds the NATIVE MTP head's own proposals or its own self-feed hidden trajectory.** Confirmed at the source
— `decode_dump_patch.py` runs with NO speculative_config, so the drafter is never called; it captures
`sample_hidden` (target) + `logits` (target) + `aux` (target residuals) only. Therefore:

- ✅ Enough signal to TTT a **from-scratch** head card-free (seed = dumped target hidden; self-feed = the
  head's own forward; teacher = dumped top-K). The trainer needs nothing it doesn't have. **But that head
  is dead (§3).**
- ❌ **Zero** signal to fit / improve the **native** head's `dd` card-free: we have neither the native
  head's weights in a CPU-runnable form nor a single observation of its self-feed behavior.

---

## 3. What was trained / measured CARD-FREE (this run)

All re-measured independently (triple-check), CPU venv `$HOME/.venvs/m3calib/bin/python`:

1. **From-scratch head self-feed (re-measure of `measured_recall_d1.json`)** — `eval_head.py --self-feed`
   on `glm52/head_d1.pt`, real `mtp_dump` shards:
   `a1=18.41%  a2=3.63%  a3=1.77%  a4=0.81%`, **accept-len 1.191**, pos-1 recall top-{2,4,8} =
   24.71/32.37/38.52%. fp8 == fp32. **Exactly reproduces the stored json.**
2. **From-scratch head is DATA-SATURATED (the key negative result):** teacher-forced a1 (**18.41%**) ==
   self-feed a1 (**18.41%**). There is **no train/serve gap at depth-1** to close — the head simply cannot
   predict the next-next token from this data. TTT (which only fixes a2..aK *given* a1) cannot rescue a
   head whose a1 is 18% vs native 0.69. **An adapter on this head cannot reach native.**
3. **TTT trainer runs card-free + reproduces the cliff** (machinery validation): `ttt_train.py --dry-run`
   warm-started from `head_d1.pt`, 4-step unroll on real shards → unroll loss 12.26 finite, grad-norm 42.3,
   grads-finite=True, self-feed `a1=21.55% a2=4.45% a3=2.32% a4=0.88%`, accept-len 1.225 (matches the
   diagnosis within subset noise). **The unroll == the serve self-feed path; the loss is differentiable.**
   So the *mechanism* is proven — it just has to be pointed at the native head, on-card.
4. **The dd→accept projection (`head_ttt_projection.py`, NEW — mirrors `head_accept_sweep.py`, edits
   nothing):** reproduces the baseline (dd=0.819 → WINNER 2.697, matches HEAD_ACCEPT_MAX "central 2.70")
   and the lever:

   | dd | `[4,2,2,1]` accept | ×native 2.26 | with slope→0.136 |
   |---|---|---|---|
   | 0.819 (baseline) | 2.70 | 1.19× | 2.85 |
   | 0.90 | 2.91 | 1.29× | 3.09 |
   | **0.93** | **3.00** | **1.33×** | **3.20** |
   | **0.95** | **3.07** | **1.36×** | **3.27** |

   **Honest band: 3.0–3.3 (dd lever, conservative measured slope) → ~3.5 (both levers, slope≈0.18).**
   HEAD_ACCEPT_MAX.md §4's upper "~3.9" needs dd→0.95 *and* a steep slope ~0.18 simultaneously — treat
   3.9 as the optimistic edge, **3.0–3.3 as the central projected payoff.**

**Net card-free verdict:** the lever is **scoped, pinned, and its machinery validated**, but it **cannot be
executed card-free** — the trainable target is a head we can't run off-card, and the data to fit its drift
doesn't exist on disk. Below is the ready on-card path.

---

## 4. The on-card path (data-gen → train → eval → serve) — ready for the orchestrator

The lever requires a head that *starts* at native a1≈0.69 (only the native head, or a head that copies its
seed). Two on-card options, in priority order.

### OPTION A (recommended, lowest risk) — TTT a thin ADAPTER on the NATIVE head's seed

Train a small residual adapter that sits on the native head's eh_proj/seed pathway and is optimized
*through the native head's own self-feed*, so a1≈0.69 is inherited and TTT only lifts a2..aK. This needs a
**native-head self-feed dump** the current capture does not make. Concretely:

**A.1 — NEW on-card capture: dump the native MTP head's OWN self-feed trajectory.**
The current `glm52-mtpdump` runs WITHOUT spec-config (drafter never called). To observe the native head's
drift, serve WITH the native MTP spec-config and capture, per accepted step, the head's draft tokens + its
own hidden at draft depths 1..K alongside the target's committed token. This is a **new capture hook** (a
sibling of `decode_dump_patch.py` that taps `hpu_eagle_factoryeagle.propose()` instead of the bare target
forward). **This hook does not exist yet — it must be written** (small: capture `ret_hidden_states`,
`logits.argmax`, and the matching `target_token_ids` at each of the K propose iterations; ~40 LOC patch).
Serve env to base it on: `glm52-mtp-fp8other-d3.env` (native fp8 MTP head, depth-3) — the fp8 graft, NOT
int4 (int4 kills the MTP head). Drive the same `corpus.py 600` greedy at temp 0, target ≥150k positions.

```bash
# (after writing the native-self-feed capture hook, gated e.g. HPU_MTP_SELFFEED_DUMP=1)
cd $HOME/AI && USE_DSA=1 ./containers.sh on glm52-mtp-selffeed-dump   # = fp8other-d3 + the new hook
# then drive the on-policy corpus (mirror eagle3_runbook.sh STEP 1 'redump' push loop):
#   N=$($CPUPY head_factory/factory/corpus.py 600 --count); push each greedy max_tokens=512 temp=0
# -> writes shards {native_draft_tok[K], native_draft_hidden[K], target_tok[K], pos, seq_id}
```

**A.2 — on-card TTT train of the adapter** (warm-start = identity adapter; the native head provides a1):
this needs the adapter wired into the native-head forward — a serve-side change. **Higher effort.** If that
wiring is not yet built, fall back to OPTION B.

### OPTION B (already-scripted, lower ceiling) — finish the EAGLE-3 from-scratch+TTT lane and MEASURE

The from-scratch lane is data-saturated at depth-1 (§3), so OPTION B is **expected to LOSE to native** —
but it is fully scripted and the floor-rule keeps native if it loses, so it is a cheap, safe confirmation
that closes the "did we leave accept on the table card-free?" question. The aux (EAGLE-3) head was never
actually trained on-card (only the depth-1 head exists); its a1 *might* exceed the depth-1 18% because the
3-layer aux fusion is a richer seed. Run the existing runbook, then TTT on top:

```bash
# 1) (if aux dump is stale) re-dump the clean EAGLE-3 aux — already scripted:
bash head_factory/glm52/eagle3_runbook.sh redump      # serves glm52-mtpdump, drives corpus -> mtp_dump_aux
bash head_factory/glm52/eagle3_runbook.sh checkdump    # OFF-CARD gate: aux uniqueness ~100% or STOP

# 2) train the EAGLE-3 n_aux=3 head on-card (the runbook STEP 2 docker invocation):
bash head_factory/glm52/eagle3_runbook.sh train        # -> head_factory/glm52/head_eagle3.pt
bash head_factory/glm52/eagle3_runbook.sh eval         # OFF-CARD fp32+fp8 a1; GATE: must beat native 73.3%

# 3) IF (and only if) eval a1 is competitive, TTT it (the cliff fix) — ready command:
DEV=""; for d in /dev/accel/accel* /dev/infiniband/uverbs*; do [ -e "$d" ] && DEV="$DEV --device=$d"; done
sudo docker run --rm $DEV -e HABANA_VISIBLE_DEVICES=all -e PT_HPU_LAZY_MODE=1 \
  --cap-add=sys_nice --cap-add=SYS_PTRACE --net=host --ipc=host --ulimit memlock=-1:-1 \
  --entrypoint python3 vllm-gaudi:next \
  /opt/hf/factory/ttt_train.py --config /opt/hf/glm52/config.train.host.json \
    --dumps '/mnt/data1/recipe_cache/mtp_dump_aux/shard_*.pt' --device hpu \
    --ttt-steps 4 --decay 0.8 --warm-start /opt/hf/glm52/head_eagle3.pt \
    --epochs 20 --bs 8192 --lr 3e-4 --temp 1.0 --hard-w 0.1 --softk 16 \
    --noise 0.1 --self-feed-noise 0.0 --patience 6 --out /opt/hf/glm52/head_ttt.pt

# 4) OFF-CARD gate (the ship bar): derived accept-len MUST beat native 2.26:
$HOME/.venvs/m3calib/bin/python head_factory/factory/eval_head.py \
  --config head_factory/glm52/config.train.host.json --head head_factory/glm52/head_ttt.pt \
  --dumps '/mnt/data1/recipe_cache/mtp_dump_aux/shard_*.pt' --self-feed --depth 4 --topk 8
#  >>> if accept-len < 2.26  ->  KEEP NATIVE (floor rule). This is the LIKELY outcome (§3).
```

### Stacking the WINNER tree on the trained head (the final serve flags)

Whichever head wins, stack the WINNER tree (HEAD_ACCEPT_MAX §5) on the native fp8 MTP serve lane
(`glm52-mtp-fp8other-d3.env` / `glm52-mtp-bsgt1.env`), greedy draft, byte-exact greedy verify:

```bash
HPU_TREE_VERIFY=1 HPU_TREE_WIDTHS=4,2,2,1 HPU_TREE_BUDGET=32 \
  <serve glm52 native-fp8-MTP lane>     # fp8 graft (HPU_MTP_FP8_GRAFT=/models/glm52-fp8-l78), NOT int4
```
**Gate:** mean accept-len must land 2.5–2.85 (tree on native) → ~3.0–3.3 (tree on TTT'd head) and **beat
native 2.26**, with byte-exact greedy output, or keep native.

---

## 5. The blocker (named, with the dig)

**Blocker:** the genuine accept-4–6 lever (lift the *native* head's dd 0.82→0.95) **cannot be executed
card-free**, for two independent reasons, both verified this run:
1. The native MTP head is model **layer 78** = a full GLM-MoE-DSA decoder (771 expert tensors across 5
   safetensors shards, ~10 GB fp8 `/models/glm52-fp8-l78/l78_fp8.safetensors`). It is not a CPU-runnable
   module; running it = running GLM-5.2 = the card.
2. **No dump observes the native head's self-feed.** Every dump on disk holds the TARGET's hidden + the
   TARGET's distribution (verified by inspecting the shards AND `decode_dump_patch.py`, which runs with no
   spec-config so the drafter is never invoked). The native head's per-depth accept that `dd` summarizes is
   **un-observed off-card** — `dd=0.819` is a *fit* to the served 2.26, not a CPU measurement.

**The dig (why this is the wall, not a missing knob, and the way through it):**
- I confirmed the from-scratch head — the only CPU-runnable head — is **data-saturated** (TF a1 == self-feed
  a1 == 18.41%), so the card-free `ttt_train.py` lane, while real and runnable, **provably cannot beat
  native**. There is no card-free head whose dd improvement matters.
- The way through is therefore **on-card and gated**: write the ~40-LOC native-self-feed capture hook
  (OPTION A.1), dump the native head's drift, and TTT an adapter on its seed (A.1→A.2), OR — cheaper —
  finish + measure the scripted EAGLE-3+TTT lane (OPTION B) to formally close the from-scratch question
  under the floor rule. Both paths are written above; both need the single-tenant card and so are handed to
  the orchestrator, **not run here** (HARD SAFETY).
- This is **not** "we can't" — it is "the lever is real (projected ×1.33–1.55 to accept 3.0–3.3), the
  machinery is built and validated card-free, and the only remaining step is a single-tenant on-card
  capture+train that safety forbids this CPU agent from launching." The ready scripts make it a hand-off,
  not a wall.

---

## 6. Provenance / files

- **NEW (this run):** `mmel/head_ttt_projection.py` — the dd→accept projection (mirrors
  `mmel/head_accept_sweep.py`'s closed-form + dd-fit, **edits nothing** in the tree-verify lane).
  `mmel/HEAD_TTT.md` — this doc.
- **Reused (read-only / hand-off):** `head_factory/factory/ttt_train.py` (the HASS k-step-unroll trainer,
  card-free-validated), `head_factory/factory/eval_head.py --self-feed` (the accept/drift harness),
  `head_factory/glm52/TTT_TUNE_DESIGN.md` (the from-scratch TTT sweep design),
  `head_factory/glm52/eagle3_runbook.sh` (the on-card sequence), `head_factory/factory/head.py`,
  `head_factory/glm52/config.train.host.json` (EAGLE-3 n_aux=3), `models/glm52-mtpdump.env`,
  `models/glm52-mtp-fp8other-d3.env` / `models/glm52-mtp-bsgt1.env` (native fp8 MTP serve).
- **Untouched (READ-ONLY, owned by other lanes):** `mmel/head_accept_sweep.py`, `mmel/HEAD_ACCEPT_MAX.md`,
  `mmel/measured_recall_d1.json`, `mmel/tree_verify/*`.
- **Data:** `/mnt/data1/recipe_cache/mtp_dump{,_aux}/` (target hidden + target top-K; NO native-draft
  trajectory). Native head weights: `/mnt/fastmodels/GLM-5.2-int4-experts-AutoRound` layer 78 (int4) +
  `$HOME/AI/models/glm52-fp8-l78/l78_fp8.safetensors` (fp8 graft).
