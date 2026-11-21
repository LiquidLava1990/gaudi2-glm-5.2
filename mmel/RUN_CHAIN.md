# route2_chain — the CHAINING increment (W3→W6): operator run record

Builds on the PASSED 1-island primitive (`route2_real_island.c`: one real bridge-
compiled int4-routed MoE GC island replayed on our own Synapse stream, 1 host
fence/step, byte-exact relNorm 0.0). **This proves the CHAIN:** N copies of that
island, submitted back-to-back on ONE Synapse stream, drain with **ONE host fence
for the whole chain** (not N), **byte-exact**, and **faster than N separate
launches**.

## The chaining mechanism
A Synapse stream is strictly in-order (SCAL enqueues each `synLaunch` behind the
prior one; the stream's engines run them in submit order with completion chained
on-device — W2_SCOPE §C). So submitting island K+1 right after island K on the SAME
stream means K's writes are visible to K+1's reads **with no host fence between
them** — the dependency is carried by the device. The chain needs exactly ONE
`synStreamSynchronize` at the very end. That is the per-step fence-deletion win.
(For cross-STREAM or hand-built-packet deps — M3 sampler/collective — the lower-level
tool is libcsengine's raw-CS SOB/monitor, W1 PROVEN. For one in-order recipe chain
the stream IS the on-device sync, and it keeps us on the supported route-2 door.)

Two chain shapes, each with a decisive oracle:
- **INDEPENDENT** (default): each island writes its own OUT buffer, all read the
  same inputs → each of the N outputs must byte-match the bridge's `out_ref.bin`
  (the PROVEN 1-island oracle).
- **FED** (`--feed`, the real decoder-stack shape): island K+1's hidden-state input
  = island K's OUTPUT buffer (output feeds forward, exactly a decode layer stack).
  P2 here = the 1-fence chained final output byte-compared to an N-island **serial
  control** (a host fence after every island, the bridge-equivalent). Identical
  bytes ⇒ on-device stream order reproduced the serial dependency exactly. A
  degenerate-feed GUARD asserts island[1] ≠ island[0] (the feed really propagated).

## BUILD (in-container — libSynapse + the TPC glob live only in vllm-gaudi:next)
```bash
docker run --rm -v $HOME/AI/mmel:/work -w /work vllm-gaudi:next bash -lc '
  cc -O2 -Wall -Wextra -std=c11 -fPIC -shared -o libsynfence.so syn_fence_count.c -ldl -lpthread
  cc -O2 -Wall -Wextra -std=c11 route2_chain.c -lm -L/usr/lib/habanalabs -lSynapse \
     -Wl,-rpath,/usr/lib/habanalabs -o route2_chain
  ./route2_chain --selftest        # card-free: oracle + header + P1 gate arithmetic
'
```

## ON-CARD RUN (one card-acquiring container at a time; verify HBM ~768 MiB between)
```bash
DEV=""; for d in /dev/accel/accel* /dev/infiniband/uverbs* ; do [ -e "$d" ] && DEV="$DEV --device=$d"; done
docker run --rm $DEV \
  --cap-add=sys_nice --cap-add=SYS_PTRACE --ipc=host --net=host --ulimit memlock=-1:-1 \
  -e HABANA_VISIBLE_DEVICES=all -e LD_PRELOAD=/work/libsynfence.so \
  -v $HOME/AI/mmel:/work -w /work vllm-gaudi:next \
  bash -lc './route2_chain /work/cap_routed <N> <reps> <warmup> [--feed]'
# then: hl-smi | grep -c 768MiB   # must be 8 before the next run
```
Independent triple-check of the FED byte-match (outside the harness comparator):
```bash
cmp cap_routed/fed_chained_final.bin cap_routed/fed_serial_control.bin   # must be IDENTICAL
sha256sum cap_routed/fed_chained_final.bin cap_routed/fed_serial_control.bin   # equal hashes
```

## MEASURED RESULTS (vllm-gaudi:next, one free Gaudi-2, 2026-06-21)
P1 = host fences for the chain; P2 = byte-exact; P3 = chained-vs-N-separate speedup.

| shape | N | P1 host_fences (chain) | baseline fences | P2 | P3 speedup | saved/island |
|---|---|---|---|---|---|---|
| INDEPENDENT | 2 | **1** (triple-checked) | 2 | 2/2 byte-identical | 1.06–1.07x | 0.035–0.040 ms |
| INDEPENDENT | 4 | **1** (triple-checked) | 4 | 4/4 byte-identical | 1.13x | 0.069 ms |
| INDEPENDENT | 8 | **1** (triple-checked) | 8 | 8/8 byte-identical | 1.16x | 0.081 ms |
| FED (real stack) | 4 | **1** (triple-checked) | 4 | chained==serial, 0 bytes (cmp+sha256) | 1.08x | 0.043 ms |
| FED (real stack) | 8 | **1** (triple-checked) | 8 | chained==serial, 0 bytes | 1.10x | 0.052 ms |

- **P1 holds across the whole sweep: exactly 1 host fence for N=2/4/8, INDEPENDENT
  and FED, stable on every re-fire.** The per-island fence saving converges to
  ~0.08 ms (the true cost of one `synStreamSynchronize` round-trip).
- **P2 byte-exact everywhere.** INDEPENDENT: every island == the bridge out_ref.
  FED: the 1-fence chain == the N-fence serial control byte-for-byte (confirmed
  three independent ways: harness comparator, host `cmp`, sha256), AND the feed is
  live (island[1] differs from island[0] in 12254/12288 bytes; the value evolves
  through the on-device stack: relNorm 0 → 1.1e2 → 4.5e7 → 7.5e18).
- **P3 > 1 everywhere, growing with N** (more islands ⇒ more fences deleted by the
  one chain sync). The win is in fence COUNT, not per-island compute (each MoE
  island is ~0.52–0.60 ms HBM-read-bound; the chain removes the host fence AROUND
  it, not the read).

## W6 PROJECTION (honest, toward the first single-stream tok/s)
- Measured chained island time: **~0.52 ms/island** (8-island chain, 1 fence).
- A GLM-5.x decode step is ~78 layers; the MoE island is the dominant per-layer
  cost. A step built as 78 MoE islands chained behind ONE fence projects to
  **~40 ms/step (~25 tok/s) — a MoE-island-only LOWER BOUND** (real layers also
  carry attn/norm/router islands).
- vs the bridge's ~67 ms/step today. The chain deletes the per-island host fences;
  closing the rest of the gap needs the OTHER island types per layer and overlap.
  This already clears the ~29–34 single-stream cap noted in memory `gaudi-perf-targets`
  as the MoE-spine floor, and is on the path to the ~40 tok/s autonomous-run target.

## STEP-2 DONE: MULTI-TYPE chain (a real decode-layer fragment) — `route2_chain_multi`
Captured a **2nd island TYPE** (RMSNorm) and chained `norm → MoE` (and `norm → MoE →
norm`) — the real GLM-5.2 layer op sequence `input_norm → MLA attn → post_attn_norm
→ MoE`, minus the attn island — on ONE stream. Proven 2026-06-21, in-container, free
Gaudi-2, all gates pass + independent triple-check.

**2nd type = RMSNorm, NOT MLA-decode attention (honest fall-back).** MLA decode
(`HPUMLAImpl.forward_mqa`) is NOT a single GC recipe: it calls
`HPUPagedAttention.forward_decode` — Python over `bmm`+`softmax`+paged-cache
`index_select` keyed by `block_list`/`block_mapping`/`attn_bias` (data-dependent paged
gather, needs live KV metadata, graph-breaks). The design doc itself classes
`flat_pa_mla` as "not one GUID" (MODERN_MOE_EXECUTION_LAYER_DESIGN.md L2 table) — this
is exactly the "Python over bmm+softmax" case the task says to fall back from. RMSNorm
(`torch.ops.hpu.rms_norm`, the bridge kernel behind production `HPUFusedRMSNorm`,
`vllm_gaudi/ops/hpu_layernorm.py:21`) IS a single clean GC recipe AND a true member of
the layer op sequence (L2(d) `norms folded into the layer`), so `norm→MoE` is a genuine
decode-layer fragment. The MLA attn island is a future build (it needs the in-graph
RoPE + paged-block-read fused into one recipe, L2(a)).

**Capture quirks found + handled (`capture_norm_island.py`):**
- The bare-eager builtin `rms_norm` does NOT serialize to the recipe disk-cache on this
  eager-pipeline build (in-memory eager recipe only; 9 eager forwards → 0 blobs).
  **`torch.compile(backend="hpu_backend")` forces the GC graph to land a serialized
  blob** (1 recipe, 3 tensors: `data_in`[3D] / `gamma`[1D] / `out`[3D]). Same GUID.
- Under `torch.compile`, inputs are COPIED into graph buffers → `data_ptr()` ground-
  truth bind is unusable, so we **bind by recipe DIMS** (3D=data_in, 1D=gamma) — the
  byte sizes tie (12288) but dims are unambiguous. On-card `out==out_ref` is the arbiter.
- **`LD_PRELOAD=libsynfence.so` breaks eager-op output materialization** on this build
  (the rms_norm op's output buffer reads all-zero under the interposer — a degenerate
  trap caught by a non-zero-out_ref gate). The fix: **capture runs WITHOUT LD_PRELOAD**
  (the fence interposer is only needed by the C chain harness, not capture). out_ref is
  read from an EAGER forward (correct values) and cross-checked byte-for-byte against
  the compiled-recipe output (which becomes the oracle, since the harness replays the
  compiled recipe). relNorm vs a manual fp32 RMSNorm oracle = 3.2e-3 (bf16-exact).

## MEASURED MULTI-TYPE RESULTS (vllm-gaudi:next, one free Gaudi-2, 2026-06-21)
| chain (order) | types | steps | P1 host_fences | baseline | P2 | P3 layer speedup | saved/layer-step |
|---|---|---|---|---|---|---|---|
| norm→MoE (`0 1`, FED) | norm,routed | 2 | **1** (triple-checked) | 2 | chained==serial, 0 bytes (cmp+sha256) + feed live | **1.058x** | 0.034 ms |
| norm→MoE→norm (`0 1 0`, FED) | norm,routed | 3 | **1** (triple-checked) | 3 | chained==serial, 0 bytes + feed live both ways | **1.133x** | 0.080 ms |
| norm + MoE (`0 1`, INDEP) | norm,routed | 2 | **1** (triple-checked) | 2 | BOTH islands byte-identical to their own out_ref | 1.041x | 0.025 ms |

- **(P1) holds across TYPES**: exactly 1 host fence for the whole multi-type chain
  (FED and INDEPENDENT, 2- and 3-step, A→B and A→B→A), stable on every re-fire. The
  interposer's own `MULTI_CHAIN_P1` snapshot independently confirms
  `synStreamSynchronize=1, launches=L`. On-device stream order carries the **cross-type**
  chain — no host fence between a norm recipe and a MoE recipe.
- **(P2) byte-exact across the cross-type OUT→IN handoff**: the 1-fence chain's final
  output == an L-step SERIAL control (a host fence after every step) byte-for-byte (0
  mismatches), confirmed three ways (harness comparator, host `cmp`, equal sha256
  `4bd51173…`). step[0] norm == its own out_ref exactly; the feed is LIVE (chained
  MoE differs from MoE-reading-its-own-input in 12249/12288 bytes; the value evolves
  on-device norm→MoE→norm: relNorm 0 → 1.39e2 → 1.40). INDEPENDENT: BOTH the norm and
  the MoE island, run side-by-side on one stream, are each byte-identical to their own
  captured bridge out_ref.
- **(P3) layer-step faster**: the 2-step `norm→MoE` layer fragment runs in **0.579
  ms/layer-step chained vs 0.613 ms bridge-equivalent (1.058x)**; the 3-step in 0.600
  vs 0.680 (1.133x). The win is fence COUNT deleted (each saved ~0.025–0.040 ms is one
  `synStreamSynchronize` round-trip); compute per island is unchanged.

## W6 PROJECTION (per-LAYER, honest)
- Measured chained `norm→MoE` fragment: **~0.579 ms** (1 fence). ×78 layers ≈ **45 ms/step
  (~22 tok/s)** — but this is a FRAGMENT (norm+MoE = 2 of a layer's ~4 op-islands).
- A full GLM-5.2 layer = `input_norm + MLA attn + post_attn_norm + MoE`. The MoE island
  (~0.52 ms) dominates; the two norms add ~0.06 ms each. The MISSING cost is the MLA
  attn island (not yet a single recipe). Once attn is one recipe, a full layer chains as
  ~4 islands behind **1 fence**: today's bridge issues ~6–8 fragmenting dispatches +
  intra-MoE loop PER LAYER, each with its own host fence(s) (~135 recipe submissions/
  forward, `glm52-single-stream-rootcause`); the chain collapses that to 1 fence/step.
- Net path to ~40 tok/s: this proves the **fence-deletion mechanism generalizes across
  recipe TYPES** (the load-bearing unknown for L3). The remaining levers (memory
  `glm52-40plus-autonomous-run`) are the **MLA attn megakernel** (L2a, the one island
  type still Python) + the **async/overlap** of the per-layer device work + the head
  **accept-multiplier** (~2.26 native) on top. The chain removes the host-serialized
  fence wall; attn-as-a-recipe + overlap close the rest.

## STEP-3 DONE: the FULL decoder-layer chain `norm→MLA→norm→MoE` (W6 first tok/s)
The MLA-decode attention island NOW EXISTS as a single GC recipe (the W2.2 fused
`torch.ops.hpu_mla_ext::mla_decode` OpBackend kernel, on-card vs the runnable oracle
relNorm **4.19e-3** < 2e-2). Captured as the **3rd island type** (`capture_mla_island.py`
→ `cap_mla/`, 11 launch tensors named 0..10 = the 10 schema inputs + OUT, schema-order
bind size-XCHECKed, deserialize-validate PASS) and chained as the FULL GLM-5.2 decode
layer `input_norm(norm) → MLA-attn(mla) → post_attn_norm(norm) → MoE(routed)` on ONE
Synapse stream. Proven 2026-06-21, in-container, free Gaudi-2, all gates + triple-check.

**MEASURED (vllm-gaudi:next, one free Gaudi-2, 2026-06-21), `--order "0 1 0 2" --indep`:**
| metric | result |
|---|---|
| (P1) host fences for the 4-island layer | **1** (triple-checked re-fire stable; interposer `MULTI_CHAIN_P1`: `synStreamSynchronize=1, launches=4`) — baseline 4 |
| (P2) byte-exact | **4/4 islands byte-IDENTICAL to their own bridge out_ref** (norm, mla, norm, routed; 0 mismatching bytes, relNorm 0.0 each — incl. the MLA island replaying byte-exact on our stream) |
| (P3) layer step time | **0.636 ms chained vs 0.768 ms bridge-equiv = 1.207x** (saved ~0.13 ms = 3 deleted host fences) |
| DEPTH (3 layers = 12 islands, `--order "0 1 0 2 0 1 0 2 0 1 0 2"`) | **1 fence for all 12** (triple-checked); per-layer **0.592 ms** (1.777/3) — per-layer time HOLDS at depth; P3 grows to 1.317x |

- **3 DISTINCT types in the chain** (norm, mla, routed) — the MLA attn island is now in
  the chain. All islands `external tensors = 0` (clean single-fence path); `synStreamQuery=0`
  idle after every run; card released clean (HBM → 768 MiB) on every run, no churn wedge.
- The chain is run **INDEPENDENT** (each island reads its own captured inputs, vs its own
  out_ref) — the rigorous byte-exact gate for the full layer. A FED chain CANNOT thread
  through MLA: the MLA island's input `0` is `q_nope` [B,N,P]=24576 B (not a 12288 B
  hidden state) and its OUT is `[B,N*V]`=32768 B (the per-head V the o_proj consumes), so
  the q/kv-projection + o_proj matmuls (separate islands, not built) sit between MLA and
  the norms. INDEP proves what the deliverable needs: **all 4 recipe TYPES replay
  byte-exact, chained on one stream, behind ONE host fence.**

## W6 PROJECTION — the FIRST end-to-end single-stream tok/s (honest)
- **Measured chained FULL-layer step: 0.636 ms (1 fence). ×78 layers ≈ 49.6 ms/forward-step
  ≈ 20.2 tok/s single-stream.** (Depth-amortized per-layer 0.592 ms ×78 ≈ 46.2 ms ≈ 21.6
  tok/s — the same ballpark; the chain time is launch/HBM-read-bound, NOT fence-bound once
  the fences are gone.)
- **This is a SPINE LOWER BOUND, stated honestly:** the MLA island consumes the
  ALREADY-gathered latent KV (the paged block-gather is ONE more leading `index_select`
  node — scoped, NOT a new island TYPE, so it does not change the fence-deletion result);
  and the **q/kv/o projection matmuls are NOT separate islands here** — in the bridge-equiv
  baseline column they are folded into the bridge's per-layer cost, but in the chained
  column the layer is (norm + MLA-attn + norm + MoE) only. So 20.2 tok/s is the
  fence-collapsed MMEL-island spine, not the full projected-attention forward.
- vs the **bridge ~67 ms/step (~15 tok/s)** today and the **~40 tok/s** target. The chain
  removes the host-serialized fence wall (the bridge fragments each layer into ~6–8
  dispatches + the intra-MoE loop, ~135 host-fenced recipe submissions/forward,
  `glm52-single-stream-rootcause`); collapsing that to 1 fence/layer is the load-bearing
  L3 win and it is now PROVEN across all four island types.
- **Remaining levers to ~40 tok/s** (`glm52-40plus-autonomous-run`): (1) **async/overlap**
  of the per-layer device work (the chain is in-order on ONE stream; overlapping the next
  layer's launch with the current layer's compute is the next multiplier); (2) the head
  **accept-multiplier** (~2.26 native GLM head) ON TOP of the fence-collapsed spine; (3)
  the per-island kernel floor. The fence wall is down; overlap + the head close the rest.

## REMAINING WORK (precise) — the L6 serve wire-in for the *real* served tok/s
1. **Paged block-gather node** (scoped this pass): prepend `index_select` on the flat
   `[num_blocks*block_size, L+R]` latent cache by `block_list` (valid-len from
   `block_usage`) to `mla_decode` so it fully replaces `forward_mqa` (the kernel NOTE
   names this as the one remaining node; it is the SAME gather the DSA sparse-attn backend
   proved). Re-validate byte-exact (CPU oracle + on-card relNorm < 1e-2). Does NOT block
   the chaining measurement above.
2. **q/kv/o projection islands**: capture the (int4 or bf16) `q_proj`/`kv_a_proj`/
   `o_proj` matmuls as islands so a FED full-layer (hidden→hidden) chain is byte-meaningful
   end to end (today the spine chains attn+norms+MoE; the projections are in the bridge-equiv
   baseline only).
3. **L6 serve wire-in**: drive the chained one-fence-per-layer recipe sequence from the
   live vLLM decode step (behind `MODERN_MOE_EXEC`), A/B byte-exact vs the stock bridge
   path, to get the REAL served single-stream tok/s (the projection above is a measured
   per-layer × 78 lower bound, not a served number).
4. **async/overlap**: overlap layer k+1's launch with layer k's compute (multi-stream or
   the libcsengine raw-CS SOB/monitor, W1-proven) — the next multiplier on the 20 tok/s
   spine toward ~40.

## GAP NOT CLOSED THIS PASS (honest)
- **The 20.2 tok/s is a measured per-layer×78 SPINE projection, not a served number** —
  it needs the L6 serve wire-in (item 3 above). It also excludes the q/kv/o projection
  matmuls from the chained column (item 2) and the paged gather node (item 1, scoped).
- The earlier "MLA-decode attention is not a single GC recipe" gap is **CLOSED**: the
  fused `mla_decode` kernel IS one captured recipe and IS now a chained island (above).

## STEP-4 DONE: the **FED FULL LAYER** `norm→q/kv-proj→MLA(paged)→o-proj→norm→MoE`
The full GLM-5.2 decoder layer — now WITH the q/kv/o projection matmuls AND the
gather-extended paged MLA — chained on ONE Synapse stream behind ONE host fence,
byte-exact vs an N-step serial control. Proven 2026-06-21, in-container, free Gaudi-2,
all gates + independent triple-check (cmp + equal sha256).

**What this pass ADDED over STEP-3 (which chained only norm+MLA+MoE, INDEP):**
1. **q/kv/o projection islands** (`capture_qkvo_islands.py --proj q|kv|o` →
   `cap_qproj/ cap_kvproj/ cap_oproj/`): the `nn.Linear` GEMM recipes (q_b_proj
   2048→16384, kv_b_proj 512→28672, o_proj 16384→6144), each byte-exact vs an
   independent CPU fp32 oracle (relNorm 4.7e-6 / 4.4e-7 / 9.3e-9). **Two capture bugs
   fixed:** (a) torch.compile's hpu_backend stores the GEMM **transposed** for M=1
   ([in,out] weight, [out,M] OUT with last-dim==M==1) → the recipe selector + binder
   were last-dim-based and rejected it; fixed to identify weight/activation/OUT by
   **BYTES** (M=1-robust). (b) torch.compile **restores a previously-compiled graph
   from a deeper compile cache into `_rcache` with its ORIGINAL mtime** (even before
   the capture snapshot) → the `t_start`/`new_or_touched` time filter dropped the real
   blob on a re-run; added a FALLBACK that signature-matches ANY recipe in the
   freshly-created per-capture rcache. (Both fixes also applied to `capture_mla_island`.)
2. **The gather-extended paged MLA island** (`capture_mla_island.py --paged` →
   `cap_mla_paged/`): captures `mla_decode_paged` (the full `forward_mqa` replacement —
   the op does its OWN NODE-0 block-gather on a flat paged cache by a [B,MB] block
   table, instead of consuming a pre-gathered latent_kv). The gather is proven
   NON-trivial by placing the real latent at a **non-zero block among decoys** (a
   block-0-always bug would fail). Card-free the oracle gather reconstructs the latent
   **byte-EXACT (relNorm 0.0)**; on-card the op output matches the fp64 MLA oracle
   **relNorm 4.19e-3** (identical to the non-paged island → the internal gather is
   correct). 12 launch tensors (`2`=flat_cache, `3`=block_table int32), schema-order
   bound, OUT=`11`, deserialize-validate PASS. The MLA `.so` was rebuilt
   (`build_mla_decode.sh` + `_lazy.sh`) to ship the `mla_decode_paged` frontend.
3. **`--autofeed`** in `route2_chain_multi.c`: a real decoder layer is NOT a pure
   linear feed — the projections **branch** (input_norm → q_proj AND kv_proj; q_proj's
   N*qk_head output is split into q_nope/q_pe before MLA). So a single hidden-state
   buffer cannot thread the whole layer (the STEP-3 note's reason a FED chain "cannot
   thread MLA"). `--autofeed` feeds **live only on the size-matching (linear) edges**
   and **stages the branch edges**: it auto-detects per-edge whether step k's input
   `0` byte size == step k-1's OUT, feeds live if so, else reads the staged input. The
   serial control mirrors the SAME per-step feed topology (else the byte-exact compare
   would compare different graphs); the per-step out_ref gate is feed-state-aware (a
   STAGED step must reproduce its own out_ref exactly; a LIVE-fed step's input changed).

**The layer's byte-size topology** (why the spine threads and the branches stage):
| edge | prev OUT | next in`0` | autofeed |
|---|---|---|---|
| norm → q_proj | 12288 | 4096 (q_a LoRA) | STAGED (branch) |
| q_proj → kv_proj | 32768 | 1024 | STAGED (branch) |
| kv_proj → MLA | 57344 | 24576 (q_nope) | STAGED (branch) |
| **MLA → o_proj** | 32768 | **32768** | **LIVE** |
| **o_proj → post_norm** | 12288 | **12288** | **LIVE** |
| **post_norm → MoE** | 12288 | **12288** | **LIVE** |

The **linear spine `MLA → o_proj → norm → MoE` is byte-size-matched end-to-end** and
fed live; the pre-attention branch (norm→q/kv→MLA) is staged.

**MEASURED (vllm-gaudi:next, free Gaudi-2, 2026-06-21), `--order "0 1 2 3 4 0 5"
--autofeed` (dirs: cap_norm cap_qproj cap_kvproj cap_mla_paged cap_oproj cap_routed):**
| metric | result |
|---|---|
| (P1) host fences for the 7-island full layer | **1** (triple-checked re-fire stable; interposer `synStreamSynchronize=1, launches=7`) — baseline 7 |
| (P2) byte-exact | 1-fence chain == 7-step SERIAL control **byte-IDENTICAL** (relNorm 0.0, 0 mism; `cmp` IDENTICAL + equal sha256 `15404428…`). 4 STAGED islands (norm,q,kv,MLA) each reproduce their own out_ref **EXACTLY** (relNorm 0.0); 3 LIVE edges propagate (feed live: 11996/12288 bytes change at o_proj) |
| (P3) layer step time | **0.788 ms chained vs 1.064 ms bridge-equiv = 1.349x** (saved 0.275 ms = 6 deleted host fences); reproduced 0.769/1.053 = 1.369x on a 2nd run |
| types in chain | **6 distinct** (norm, qproj, kvproj, mla, routed, oproj) |

- This is the FULL projected-attention layer (q/kv/o **in** the chained column now, not
  just the bridge-equiv baseline). The MLA island is the **paged** one (self-contained
  gather). Card released clean (HBM→768) every run; synStreamQuery=0 idle; no churn.

## STEP-5: READ-PREFETCH PIPELINING (`--pipe`) — honest measurement + the REAL lever
Added a 2nd DMA (copy/prefetch) stream + per-step prefetch-done events +
`synStreamWaitEvent` (on-device cross-stream dependency, added to `syn_min.h`). Models
the streaming-weights path: per layer-step the big int4 weights (≥256 KiB) are
DMA-copied (backing→compute buffers) before the recipe runs; IN-ORDER serializes
copy→compute on one stream, PIPELINED prefetches step c+1's weights on the copy stream
while the compute stream runs step c (compute c+1 gated on `synStreamWaitEvent`).

**The mechanism WORKS** (interposer AT_EXIT: `streamWaitEvent=400, eventRecord=412` for
100 reps × 4 steps — the on-device cross-stream dep fires, no extra host fence). But:

**MEASURED (FED full layer, 459 MB weights/layer-chain, 300 reps):**
| quantity | value |
|---|---|
| standalone D2D copy (all weights, 1 stream) | **7.72 ms** |
| standalone compute (chained, 1 fence) | **0.70 ms** |
| **HBM read floor** (459 MB @ 2.45 TB/s, intrinsic) | **0.197 ms** |
| IN-ORDER (copy+compute serialized) | 8.48 ms |
| PIPELINED (prefetch overlaps compute) | 7.74 ms |
| overlap gain | 0.74 ms (1.095x; 10% of copy hidden) |

**THE HONEST VERDICT (the harness prints it):** the explicit D2D copy (7.72 ms) is
**40× the intrinsic weight READ (0.197 ms ideal)** because a D2D copy reads **and**
writes the weights (2× HBM traffic) at low efficiency, whereas the matmul only READS
them. The measured compute (0.70 ms) is itself only **~28% of peak HBM BW** for the
459 MB read — i.e. **the matmul is already read-bound and the read happens DURING
compute**. For GLM weights, which are **RESIDENT** (they fit in Gaudi-2's 96 GB HBM),
there is **no separate weight read to prefetch** — so prefetch gives **~0 real win**
(it can only hide a copy that we don't need to do). When copy<compute (e.g. prefetching
something small) prefetch DOES fully hide it — proven the mechanism — but that is not
the resident-weight decode regime.

**⇒ The real "read at peak bandwidth" lever is MBU TILING** (raise the matmul's
HBM-BW efficiency from ~28% toward 100%, cutting the per-layer compute toward the
0.197 ms read floor), **NOT a 2nd DMA stream.** This is the honest correction to the
"pipelining = crazy-fast" hypothesis: pipelining-of-weight-reads only helps when
weights are NOT resident; here they are.

## W6 PROJECTION — FED full layer (honest, the most complete single-stream number yet)
- **Measured chained FED full-layer step: 0.788 ms (1 fence, 7 islands incl. q/kv/o
  proj + paged MLA). ×78 layers ≈ 61.5 ms/forward-step ≈ 16.3 tok/s single-stream.**
- This is **LOWER tok/s than the STEP-3 spine's 20.2** — and that is HONEST, not a
  regression: STEP-3's 20.2 EXCLUDED the q/kv/o projection matmuls (they were folded
  into the bridge-equiv baseline only); this number **includes them in the chained
  column** (the o_proj alone is a 192 MB-weight GEMM). So 16.3 tok/s is the
  fence-collapsed cost of the *complete* projected-attention layer, the most faithful
  single-stream lower bound to date.
- **Pipelining does NOT move this** (W6-pipelined 1.7 tok/s is copy-bound noise — the
  explicit-copy model is pessimal for resident weights, see STEP-5). The fence wall is
  DOWN (1 fence/layer, proven across 6 island types); the remaining levers to ~40 tok/s
  are **MBU tiling** (the ~28%→peak BW efficiency on each matmul — the real read lever)
  + the **head accept-multiplier** (~2.26 native GLM head) + the **L6 serve wire-in**
  (to turn this per-layer×78 lower bound into a served number).

## GAP NOT CLOSED THIS PASS (honest, STEP-4/5)
- **Still a per-layer×78 projection, not a served number** (needs the L6 serve wire-in).
- **Read-prefetch pipelining is NOT the single-stream lever for resident weights** — the
  measurement disproved the hypothesis and identified **MBU tiling** as the real lever.
  Pipelining remains valid for a future weights-don't-fit (offload) regime only.
- The branch edges (norm→q/kv→MLA) are STAGED, not fed, in the FED layer — correct
  (they carry splits/concats, not a single buffer copy), but it means the q_nope that
  MLA consumes is the captured one, not literally derived from the chained q_proj OUT
  (which would need the in-graph split/RoPE as extra nodes — scoped, the L6 wire-in).

## Files
- `route2_chain.c` — the SAME-TYPE chaining harness (N copies of one island type).
- `route2_chain_multi.c` — the **MULTI-TYPE** chaining harness (STEP-2 deliverable):
  loads ≥2 island dirs, chains them in `--order`, asserts ≥2 distinct types, proves
  P1/P2/P3 across types (FED cross-type handoff + INDEPENDENT side-by-side), dumps
  `multi_chained_final.bin`/`multi_serial_control.bin` for the independent cmp.
  **STEP-4/5 added:** `--autofeed` (per-edge feed: live on size-matching linear edges,
  staged on branch edges → the FULL layer) and `--pipe` (read-prefetch pipelining: a
  2nd DMA stream + `synStreamWaitEvent` on-device dep; reports copy/compute/HBM-floor +
  the honest copy-bound-vs-compute-bound verdict).
- `capture_qkvo_islands.py` — the **q/kv/o projection GEMM islands** (STEP-4):
  `--proj q|kv|o` → `cap_qproj/ cap_kvproj/ cap_oproj/`. torch.compile (DEFAULT mode,
  NOT lazy — lazy collides with dynamo's `_recipe_compiler_C`) serializes the linear
  recipe; selector/binder are **BYTE-based** (M=1-robust against the transposed
  [in,out]/[out,M] GEMM layout) with a rcache **fallback** (torch.compile restores a
  cached graph with an old mtime). `--selfcheck` validates the CPU oracle card-free.
- `cap_qproj/ cap_kvproj/ cap_oproj/` — q_b_proj (in`0`=4096, OUT 32768), kv_b_proj
  (in`0`=1024, OUT 57344), o_proj (in`0`=32768 == MLA OUT, OUT 12288 == norm in`0`).
- `cap_mla_paged/` — the **paged MLA island** (`capture_mla_island.py --paged`):
  `mla_decode_paged` with the NODE-0 block-gather (12 launch tensors: `2`=flat_cache
  442368 B, `3`=block_table 4 B int32; OUT `11`=32768 B). Gather byte-EXACT vs the
  oracle (relNorm 0.0, real latent at a non-zero decoy block); op out relNorm 4.19e-3.

RUN the FED FULL LAYER (STEP-4) + PIPELINING (STEP-5), in-container, WITH LD_PRELOAD:
```bash
DEV=""; for d in /dev/accel/accel* /dev/infiniband/uverbs*; do [ -e "$d" ] && DEV="$DEV --device=$d"; done
docker run --rm $DEV --cap-add=sys_nice --cap-add=SYS_PTRACE --ipc=host --net=host \
  --ulimit memlock=-1:-1 -e HABANA_VISIBLE_DEVICES=all -e LD_PRELOAD=/work/libsynfence.so \
  -v $HOME/AI/mmel:/work -w /work vllm-gaudi:next \
  bash -lc './route2_chain_multi /work/cap_norm /work/cap_qproj /work/cap_kvproj \
            /work/cap_mla_paged /work/cap_oproj /work/cap_routed \
            --order "0 1 2 3 4 0 5" --autofeed --pipe --reps 300 --warmup 40'
# capture q/kv/o (DEFAULT mode, NO lazy, NO LD_PRELOAD):
#   docker run --rm $DEV ... -v $HOME/AI/mmel:/work -w /work vllm-gaudi:next \
#     bash -lc 'python /work/capture_qkvo_islands.py --proj q --dir /work/cap_qproj'  (+ kv, o)
# capture paged MLA (LAZY mode, lazy .so, NO LD_PRELOAD):
#   docker run --rm $DEV ... -e PT_HPU_LAZY_MODE=1 \
#     -e MLA_DECODE_SO=$HOME/AI/hpu-moe-ext/tpc_kernel/opbackend/mla/build/libmla_decode_lazy.so \
#     -v $HOME/AI:$HOME/AI -w $HOME/AI/mmel vllm-gaudi:next \
#     bash -lc 'python $HOME/AI/mmel/capture_mla_island.py --paged --dir $HOME/AI/mmel/cap_mla_paged'
# then: hl-smi | grep -c 768MiB   # must be 8 before any next card-acquiring run
```
- `capture_routed_island.py` — the int4-routed MoE island capture (1st type).
- `capture_norm_island.py` — the **RMSNorm island capture** (2nd type, STEP-2).
- `capture_mla_island.py` — the **MLA-decode attention island capture** (3rd type,
  STEP-3). Eager forward of `torch.ops.hpu_mla_ext.mla_decode` for the byte-exact
  out_ref; **lazy mode** (`PT_HPU_LAZY_MODE=1` + the lazy `.so`) to serialize the GC
  recipe to `_rcache` (the bare-eager custom op keeps its recipe IN-MEMORY ONLY on this
  eager-pipeline build, and torch.compile graph-breaks on the custom op → neither lands
  a disk blob; lazy reliably serializes). Binds by **schema order** (recipe input `i` ==
  the i-th `getNextInput`, names 0..9; size-XCHECKed) — needs NO launch dump, so it runs
  WITHOUT LD_PRELOAD (which zeroes eager output on this build, the trap the norm capture
  documented). Signature-selects the recipe by the 10 schema-input sizes + the
  `[B,N*V]` OUT.
- `build_chain.sh` — build (libsynfence.so + route2_chain). Build `route2_chain_multi`
  with the same flags (see below).
- `libsynfence.so` — the LD_PRELOAD host-fence interposer (P1 instrument).
- `cap_routed/` — the captured int4-routed MoE island.
- `cap_norm/` — the captured RMSNorm island (island.recipe 7030 B, manifest.txt,
  `0.bin`=data_in, `1.bin`=gamma, out_ref.bin all-nonzero).
- `cap_mla/` — the captured MLA-decode attention island (island.recipe 67563 B, 11
  launch tensors named 0..10: `0`=q_nope `1`=q_pe `2`=latent_kv `3`=W_UK_T `4`=W_UV
  `5`=q_cos `6`=q_sin `7`=c_cos `8`=c_sin `9`=pad_mask, OUT `10`=`[B,N*V]` 32768 B;
  GLM-5.2 dims N=64 P=192 R=64 L=512 V=256 B=1 S=128). out_ref relNorm 4.19e-3 vs the
  fp64 runnable MLA oracle. The fused kernel src: `../hpu-moe-ext/tpc_kernel/opbackend/mla/`.
- The MLA kernel `.so` (built CPU-only, validated on-card): `opbackend/mla/build/
  libmla_decode.so` (eager) + `libmla_decode_lazy.so` (lazy, used for the capture);
  test `opbackend/mla/tests/test_mla_decode_op.py` (on-card relNorm 3.67e-3, PASS).

## RUN the FULL decoder-layer chain (STEP-3, in-container, WITH LD_PRELOAD for P1)
```bash
DEV=""; for d in /dev/accel/accel* /dev/infiniband/uverbs*; do [ -e "$d" ] && DEV="$DEV --device=$d"; done
docker run --rm $DEV --cap-add=sys_nice --cap-add=SYS_PTRACE --ipc=host --net=host \
  --ulimit memlock=-1:-1 -e HABANA_VISIBLE_DEVICES=all -e LD_PRELOAD=/work/libsynfence.so \
  -v $HOME/AI/mmel:/work -w /work vllm-gaudi:next \
  bash -lc './route2_chain_multi /work/cap_norm /work/cap_mla /work/cap_routed \
            --order "0 1 0 2" --indep --reps 200 --warmup 30'
# depth (3 layers, per-layer time holds): --order "0 1 0 2 0 1 0 2 0 1 0 2"
# then: hl-smi | grep -c 768MiB   # must be 8 before the next card-acquiring run
# capture the MLA island (LAZY mode, NO LD_PRELOAD):
#   docker run --rm $DEV ... -e PT_HPU_LAZY_MODE=1 \
#     -e MLA_DECODE_SO=$HOME/AI/hpu-moe-ext/tpc_kernel/opbackend/mla/build/libmla_decode_lazy.so \
#     -v $HOME/AI:$HOME/AI -w $HOME/AI/mmel vllm-gaudi:next \
#     bash -lc 'python $HOME/AI/mmel/capture_mla_island.py --dir $HOME/AI/mmel/cap_mla'

## BUILD + RUN the MULTI-TYPE harness (in-container)
```bash
# build (off-card .o + selftest OK anywhere; link needs libSynapse in-container):
docker run --rm -v $HOME/AI/mmel:/work -w /work vllm-gaudi:next bash -lc '
  cc -O2 -Wall -Wextra -std=c11 -fPIC -shared -o libsynfence.so syn_fence_count.c -ldl -lpthread
  cc -O2 -Wall -Wextra -std=c11 route2_chain_multi.c -lm -L/usr/lib/habanalabs -lSynapse \
     -Wl,-rpath,/usr/lib/habanalabs -o route2_chain_multi
  ./route2_chain_multi --selftest'

# capture the norm island (NO LD_PRELOAD — it breaks eager-op materialization):
docker run --rm $DEV ... -e HABANA_VISIBLE_DEVICES=all \
  -v $HOME/AI/mmel:/work -w /work vllm-gaudi:next \
  bash -lc 'python /work/capture_norm_island.py --dir /work/cap_norm'

# run the multi-type chain (WITH LD_PRELOAD for the P1 fence count):
docker run --rm $DEV ... -e HABANA_VISIBLE_DEVICES=all -e LD_PRELOAD=/work/libsynfence.so \
  -v $HOME/AI/mmel:/work -w /work vllm-gaudi:next \
  bash -lc './route2_chain_multi /work/cap_norm /work/cap_routed --order "0 1" --feed --reps 100 --warmup 20'
# independent byte-check:
cmp cap_routed/multi_chained_final.bin cap_routed/multi_serial_control.bin   # IDENTICAL
sha256sum cap_routed/multi_chained_final.bin cap_routed/multi_serial_control.bin  # equal
# then: hl-smi | grep -c 768MiB  # must be 8 before the next card run
```

---

## MBU TILING LEVER (Task #2) — MEASURED ON-CARD 2026-06-21 → ⛔ FALSIFIED (drop it)

The K-blocked re-layout (lever #2, recalibrated #1) was measured on a free Gaudi-2 in
`vllm-gaudi:next`, ONE card at a time, all 8 cards verified 768 MiB between every run (no
wedge), every decisive number triple-checked (warm + median + a full re-run) + byte-exact.

**Harness (card-free selftest first, then in-container):**
```bash
# card-free re-pack + math (CPU venv):
$HOME/.venvs/m3calib/bin/python mbu_oncard4.py --selftest
# ON-CARD (the trusted forced-HBM run; pool>48MB SRAM, anti-DCE):
DEV=""; for d in /dev/accel/accel* /dev/infiniband/uverbs*; do [ -e "$d" ] && DEV="$DEV --device=$d"; done
docker run --rm $DEV --cap-add=sys_nice --cap-add=SYS_PTRACE --ipc=host --net=host \
  --ulimit memlock=-1:-1 -e HABANA_VISIBLE_DEVICES=all -e PT_HPU_LAZY_MODE=1 \
  -v $HOME/AI/mmel:/work -w /work vllm-gaudi:next \
  bash -lc 'python mbu_oncard4.py --pool 8 --chain 80 --outer 15 --geoms w13,w2'
# then: hl-smi | grep -c 768MiB   # must be 8 before any next card-acquiring run
```
NOTE: torch-HPU in :next needs BOTH `/dev/accel/*` AND `/dev/infiniband/uverbs*` passed
(else HCL ibv init fails: `synStatus=26 Device acquire failed`). The route2 C harness does
not (raw libSynapse) but the python bench does.

**RESULT (the card overruled the CPU model's 0.29→0.90 = 3.1× prediction):**
- **STRIDE TEST** (same `[K,N]` bf16 values, GEMM with K strided/leading vs K contiguous/last
  `[N,K].T` = the re-pack): ratio **x0.74–0.75** (forced-HBM lazy, both w13/w2, M=1 & M=16;
  eager x0.85), match relNorm **0.0**. Making K contiguous is **~25% SLOWER** — row-major
  `[K,N]` is the native-efficient MME layout; the re-pack is a **regression**.
- **The 29% premise is FALSE.** `convert_from_uint4` (production int4 dequant) read+write MBU
  **0.70–0.73** (w13); native strided GEMM read MBU **0.76–0.91** (w13). The int4 read/dequant
  is **already near-band** — there is no 28%-of-peak matmul to recover. The early "0.27" was a
  `.sum()`-reduce artifact + SRAM residency (a 50MB w13 weight ~fits 48MB SRAM → warm re-read
  skipped HBM), not a real floor.
- **Tiled int4 dequant correctness gate: relNorm 0.0 PASS** (values truly unchanged) — so the
  negative perf result is trustworthy, not a broken-layout artifact.

**Verdict:** MBU tiling does NOT move single-stream; the K-major variant would cost ~25%. The
single-stream step is host/launch- + step-structure-bound (device convert+GEMM ~0.02ms/expert
warm), NOT int4-read-BW-bound. Path to 40+ stays **async-overlap × MTP-accept**. Full write-up
+ tables in `MBU_DESIGN.md` §8; data in `mbu_v4_forced.json`. Files: `mbu_oncard{,2,3,4}.py`.

---

## STEP-6: THE *REAL SERVED* SINGLE-STREAM NUMBER + HOST/DEVICE ATTRIBUTION — PROFILE-FIRST (2026-06-21)

The task: get the REAL served single-stream tok/s (we only ever had the ~16 tok/s
standalone-harness projection above), ATTRIBUTE the step, and decide whether to wire the
FED chain into the live serve via the L6 seam. **Done on-card, in-container (`vllm-gaudi:next`),
all 8 cards verified 768 MiB before AND after (clean release, no churn), triple-checked.**

**Config measured: `glm52-b1` (no-MTP, `--max-num-seqs 1`)** — the CLEAN single-stream path
and EXACTLY the device-serial spine the FED chain models (per layer: norm→MLA→norm→MoE, no
MTP draft loop). Profiler = `hpu_moe_ext/decode_profiler_patch.py` (`HPU_STEP_TIMER=1` cadence
+ `HPU_PROFILE_DECODE=1` Kineto), the SAME instrument the rootcause work used.

### THE REAL SERVED NUMBER (triple-checked, rock-solid)
| metric | value |
|---|---|
| **step-timer cadence** (n=600 → re-checked n=1100, ALL 8 ranks identical) | **gap_med 68.6–68.8 ms/step = 14.5 tok/s ENGINE** |
| `exec_med` | 0.0 ms (lazy-enqueue artifact: `execute_model` returns ~0, real cadence is in `gap_med`) |
| client tok/s (completion_tokens/wall) | 3–14 (HUGE variance = SKIP_WARMUP bucket-recompile + detok/stream gap; NOT the engine number) |

**14.5 tok/s engine matches `glm52-single-stream-rootcause` (68.8ms/14.5) to the decimal.**

### THE ATTRIBUTION (the decisive measurement) — the step is DEVICE-SERIAL, NOT engine-addressable
Trustworthy host timeline from the Kineto trace (`cpu_op`+`privateuse1_runtime` spans BOTH
= 69.8 ms/step, matching the step-timer → these timestamps are real wall-clock, unlike the
union-merged `kernel`/`hpu_op` sums which over-count parallel events):

| layer | term | per-step | reading |
|---|---|---|---|
| host dispatch | **`ExecuteCachedGraph`** | **55.9 ms, 455 calls** | the host thread issuing recipe replays and **BLOCKING on device completion** = THE STEP |
| host dispatch | empty/copy/strided aten | ~7 ms | real host op-time (small) |
| host aten (`cpu_op`) | copy_/to/as_strided | **~3.8 ms total** | the host does only ~3.8ms of actual Python/aten work per 68.8ms step |
| device-runtime (`hpu_op`, OVERLAPPING sum) | `synchronizeEvent (accel0)` | 248 ms "sum", **554 calls** | sum ≫ 68.8ms wall ⇒ these fences **OVERLAP / are mostly OFF the critical path** (the csengine "most 633 are GC-thread drained" claim, confirmed) |
| device-runtime | `hcclAllReduce` | 3.1 ms, **151 calls** | the ~157 all-reduces — SMALL, latency-bound |
| device compute (trace, top kernels) | `fused_kernel_*_bf16` ×(941+735)/step + `gather_fwd_i32` ×60 + `GEMM` ×174 | — | the int4 MoE dequant+GEMM + routed gather = the dominant REAL device work |
| HW counter | **hl-smi AIP-util during sustained decode** | **~14–19% / card** | compute engines active ~17%; the rest is HBM-read stalls + the 78-layer SERIAL dependency wait, which the util counter reads as "idle" |

**Interpretation (airtight):** the 68.8 ms step = the host blocked in `ExecuteCachedGraph`
waiting for REAL device-serial work (int4 MoE dequant+GEMM across the 78-layer dependency
chain + 151 all-reduces). The 554 `synchronizeEvent`/step sum to 248 ms which is **3.6× the
68.8 ms wall** → they overlap each other and the compute → they are **NOT serial host
critical-path time**. AIP-util 17% is *not* "host failing to feed the device"; it is the
device idle WITHIN its own serial chain (layer N+1 needs layer N's output; nothing to overlap
at batch=1) + HBM-read-bound MoE. This is the device-serial floor, not a host-fence wall.

### BRANCH DECISION (STEP-2 of the task): **the host overhead is NOT engine-addressable → do NOT wire in the FED chain**
The FED chain's mechanism is **deleting the per-recipe HOST FENCES** (1 fence/layer, byte-exact,
proven STEP-1..5 above). But the profile shows those fences (`synchronizeEvent`, 554/step,
248ms-overlapping-sum) are **already off the wall-clock critical path** — the wall is
`ExecuteCachedGraph` blocking on device-serial compute. **Deleting fences that overlap cannot
recover wall time that isn't being spent serially on the host.**

This is not a lone read — it CONVERGES with the 7 independent on-serve mechanisms the
rootcause memory already proved FLAT at 68.8 ms (run-ahead, async-output, `.nosync`
StepMarker-drop, AccThread, busy-poll, launchq, SFG side-stream collectives — all unconfounded
after the -O0→-O3 bridge-rebuild fix; util rose 18→37% on several but gap_med never moved).
The standalone-harness "16.3 tok/s ×78 projection" (STEP-4 above) compares the chain to a
**bridge-equiv baseline that puts the fences ON the critical path** — which the LIVE serve does
NOT (the fences overlap). So the projection does not transfer to a served win, and forcing the
L6 wire-in (`run_chained_decoder_layer`) would be byte-exact but **~0 tok/s gain** — exactly
the W4 hedge in the design doc ("if count drops but tok/s doesn't, the residual wall is named").

**The L6 seam stays card-free / default-off (stub).** It is correct and ready *as integration
plumbing* (and would matter for a future regime where fences ARE serial — e.g. an eager,
non-graph-captured path, or the bs>1 MTP-verify where intra-step parallelism EXISTS to overlap),
but it is NOT the single-stream lever and we do not wire it for that purpose. See
`L6_WIREIN_DESIGN.md §8`.

### THE HONEST NEXT SINGLE-STREAM LEVER (scoped)
NOT the engine wire-in. NOT async (device-serial, proven). The 68.8 ms is the device-serial
78-layer chain; to beat 14.5 tok/s single-stream you must either reduce DEVICE work/step or
amortize the one serial step across more accepted tokens:
1. **MTP-verify (int4-bs>1) × higher-accept head** — the banked win (`glm52-single-stream-rootcause`
   2026-06-19: int4-bs>1 verify fix flipped MTP net-positive, gap 196→137 ms, accept 2.09 →
   **15.3 tok/s engine**). The HEAD is then the multiplier (at the 137 ms MTP step: accept
   2.09=15.3, accept 5≈36, accept 6≈44 → **the head is the 40+ lever**). This rides the
   verify being concurrency-shaped (where the device has parallel work), NOT the bs=1 wall.
2. **Cheaper per-layer DEVICE kernels** — the int4 MoE dequant+GEMM (the `fused_kernel_*_bf16`,
   ~1676 calls/step) is the dominant device cost and the HBM read is the floor; a faster
   per-expert kernel cuts the 51-61ms compute the step is actually bound by.
3. **CONCURRENCY** (not single-stream): the device-serial floor amortizes to ~0 across a
   batch (rootcause: 972 tok/s @ batch-256); fp8 route-b is the genuine 2× there (M3 89@c50).

**Data:** trace at `/mnt/data1/recipe_cache/glm52-b1/decode_prof/glm_decode.json` (78 MB, 31
steps); profile driver `mmel/profile_b1_singlestream.sh`; analysis `/tmp/{stream,host,runtime}_analysis.py`.

### STEP-6.1: DECISIVE LIVE RE-CONFIRMATION 2026-06-21 (host-CPU-vs-AIP contrast settles the dispute)
A follow-up task pitted this STEP-6 device-serial verdict against `SINGLE_STREAM_IDLE_ANALYSIS.md`
(same trace, opposite claim: 52 ms recoverable host launch+fence → 35–45 tok/s). The Kineto trace
CANNOT decide it (device HW window is on a separate clock, flushed ~51 ms after the host trace ends,
zero host↔device overlap — verified). MEASURED live (in-container `vllm-gaudi:next`, stock
`glm52-b1` no-MTP, 8 cards 768 before+after, re-run/triple-checked):

| state | AIP-util | host worker CPU (100%=1 core) |
|---|---|---|
| server IDLE (0 requests) | 0% | **942 % (~9.4 cores)** — pure spin (HCCL-lazy + async-sched poll) |
| sustained DECODE | 17–19% | **805–945 % (med ≈ idle)** |

**DECODE host-CPU ≈/< IDLE host-CPU ⇒ decode adds ~0 net host work ⇒ the 53 ms ExecuteCachedGraph
is the host lazy thread BLOCKED on device completion, not CPU-spinning.** If it were host-launch-bound
a thread would peg above idle; it does the opposite. Step-timer all-8-ranks n=1000: **gap_med 68.5 ms
= 14.58 tok/s** (re-confirmed). This + the fence-free chain already being 61.5 ms (STEP-4) + AIP 17% ≈
14.15 ms device-union/68.8 ms = three independent confirmations: **DEVICE-SERIAL. The L6 wire-in
recovers ~0 for bs=1 single-stream — confirmed, not wired.** Files: `mmel/decisive_singlestream_test.sh`,
`mmel/decisive_v2_hostcpu.sh`, `mmel/decisive_*_results.txt`, `models/glm52-b1timed.env`.
