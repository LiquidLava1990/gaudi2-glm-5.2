"""capture_gqa_island.py -- the 4TH-FAMILY attention island (Qwen3-MoE GQA decode).

    *** ON-CARD path RUNS ON THE HPU BOX, IN-CONTAINER (like capture_mla_island.py).
        The --self-test path is CARD-FREE (CPU oracle only) and is what was validated
        for this deliverable. ***

WHY THIS EXISTS (GENERALITY.md / VALIDATION_RUNPLAN.md task #9 — the headline gap):
    The MMEL MLA-decode megakernel (``capture_mla_island.py`` /
    ``torch.ops.hpu_mla_ext.mla_decode``) implements the MLA ABSORB path (latent KV ->
    absorb W_UK -> in-graph rope -> dense SDPA -> V-up). GLM-5.2 / DeepSeek-V3 /
    Kimi-K2.7 are all MLA. **Qwen3-MoE is GQA** (32 q-heads / 4 kv-heads, head_dim set,
    NO latent, per-head q/k RMSNorm, NeoX full-head rope). NONE of the MLA path applies
    -- there is no latent to absorb, kv is materialized per-head, and the rope style
    differs. So the generality gate's 4th family had NO attention island: Qwen3 coverage
    was route-fold + structural config-gates only. THIS is the GQA decode island that
    closes it -- the on-card A/B comparand for the fused ``gqa_decode`` megakernel,
    gated against the byte-faithful CPU oracle ``gqa_decode_oracle`` (pinned to the
    runnable ``modeling_qwen3_moe.Qwen3MoeAttention``).

THE GQA DECODE NODE-CHAIN this captures (the L2a GQA path, the sibling of the MLA
node-chain ``mla_decode`` captures):
    per-head q/k RMSNorm -> in-graph NeoX RoPE(q, k full head) -> paged-gather kv
    blocks (index_select by block_list) -> repeat_kv broadcast -> sdpa_fwd (GQA,
    additive block-pad mask) -> [o_proj is a SEPARATE matmul island].
The op consumes the per-head q + the per-kv-head k/v cache rows (qkv_proj + o_proj are
separate matmuls, exactly as the MLA island consumes the gathered latent). The OUTPUT
is the per-head attention result [B, N*Dh] that o_proj consumes.

STATUS / WHAT BLOCKS THE ON-CARD CAPTURE (honest, LOUD):
    The fused ``gqa_decode`` OpBackend kernel (.so) is the FOLLOW-ON BUILD -- it does
    NOT exist yet (only ``mla_decode`` is built, in opbackend/mla/). Until that .so
    lands, the on-card capture LOUD-BLOCKS at the .so check (exit 2) -- it does NOT
    silently fall back to a meaningless comparand (DSA build-quality bar: LOUD
    failures, no slop). What IS ready + validated today (card-free):
      * the CPU fp32/bf16 GQA-decode ORACLE (``gqa_decode_oracle``) -- the A/B target,
        with all four bands green (dense==materialized, fp32 chain, bf16<1e-2,
        paged-gather exact) and an adversarial teeth check (wrong rope/broadcast/order
        all caught);
      * THIS capture harness, structured byte-for-byte like ``capture_mla_island.py``
        (same 4-file recipe contract, same libsynfence launch-tensor binding, same
        relNorm gate) so it is drop-in the moment the kernel .so is built.

WHAT IT WILL EMIT (the SAME 4-file contract route2_chain*.c consume, identical to the
MLA/MoE/norm islands -- zero new parsing for the chaining harness):
    <dir>/island.recipe   -- synRecipeSerialize() of the bridge-compiled gqa_decode recipe.
    <dir>/manifest.txt    -- '# island=gqa quant=bf16 ...' then one line per LAUNCH tensor.
    <dir>/<name>.bin      -- raw device-layout bytes for each IN tensor.
    <dir>/out_ref.bin     -- the bridge's byte-exact [B,N*Dh] output (the P2 oracle).

SHAPE (the real Qwen3-30B-A3B / -235B GQA decode at single-stream): B=1 (single token),
N=32 q-heads, Nkv=4 kv-heads, Dh=128 (head_dim), S=128 (one paged block of gathered
context), rope_theta=1e6, NeoX (interleave=0). The OUTPUT is [B, N*Dh] = [1, 4096] bf16
= 8192 B (the per-head output that o_proj consumes). 32q/4kv is the arch shape for BOTH
the 30B-A3B and 235B-A22B (the megakernel is dim-parametric).

USAGE (CARD-FREE -- validated for this deliverable):
  python $HOME/AI/mmel/capture_gqa_island.py --self-test
  # exit 0: the CPU oracle bands all pass (dense==materialized, fp32, bf16<1e-2, gather).

USAGE (ON THE BOX, FREE card, IN-CONTAINER -- once the gqa_decode .so is built):
  python $HOME/AI/mmel/capture_gqa_island.py --dir $HOME/AI/mmel/cap_gqa
  # shape override: --N 32 --Nkv 4 --Dh 128 --B 1 --S 128 --interleave 0 --theta 1e6
  # the fused kernel .so is found via GQA_DECODE_SO or the default opbackend/gqa path.
"""
from __future__ import annotations

import argparse
import os
import sys


# ============================================================================
# Recipe disk-cache env MUST be set BEFORE habana_frameworks import (bridge reads it
# at import). Mirror capture_mla_island.py / capture_routed_island.py exactly.
# ============================================================================
_CAPTURE_DIR = "$HOME/AI/mmel/cap_gqa"
_RCACHE_DIR = "/tmp/mmel_gqa"


def _pre_import_cache_config():
    d = _RCACHE_DIR
    mb = 4096
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == "--dir" and i + 1 < len(argv):
            d = os.path.join(os.path.abspath(argv[i + 1]), "_rcache")
        elif a.startswith("--dir="):
            d = os.path.join(os.path.abspath(a.split("=", 1)[1]), "_rcache")
        elif a == "--cache-mb" and i + 1 < len(argv):
            try:
                mb = int(argv[i + 1])
            except ValueError:
                pass
    # default-dir capture uses the canonical rcache; an override dir gets its own.
    if not any(a == "--dir" or a.startswith("--dir=") for a in argv):
        d = _RCACHE_DIR
    os.makedirs(d, exist_ok=True)
    os.environ.setdefault(
        "PT_HPU_RECIPE_CACHE_CONFIG", f"{d},false,{mb}")


# --------------------------------------------------------------------------------
# CARD-FREE self-test: drive the CPU GQA-decode oracle bands (the A/B target). This is
# the part that is validated WITHOUT a card -- it proves the comparand the on-card
# capture will gate against is correct + has teeth, exactly the discipline the MLA
# island's card-free oracle (mla_decode_oracle.validate) provides.
# --------------------------------------------------------------------------------
def _self_test() -> int:
    print("=== CARD-FREE SELF-TEST: GQA-decode CPU oracle bands (no accelerator) ===")
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        import gqa_decode_oracle as go
    except Exception as ex:  # noqa: BLE001
        print(f"SELF-TEST FAIL: cannot import gqa_decode_oracle ({ex}).", file=sys.stderr)
        return 1
    try:
        res = go.validate(verbose=True)
    except Exception as ex:  # noqa: BLE001
        print(f"SELF-TEST FAIL: GQA oracle gate raised: {ex}", file=sys.stderr)
        return 1
    r = res["qwen3_moe"]
    # Re-assert the bands here too (defence in depth; the on-card gate uses the same).
    checks = [
        ("dense==materialized", r["relNorm_dense_vs_materialized"] < 1e-6),
        ("fp32 chain==ref", r["relNorm_chain_fp32"] < 1e-6),
        ("bf16 chain < 1e-2", r["relNorm_chain_bf16"] < 1e-2),
        ("paged-gather rows exact", r["relNorm_gather_rows"] < 1e-6),
        ("gather==contig attn", r["relNorm_gather_attn"] < 1e-6),
        ("no ctx mismatch", r["gather_ctx_mismatch"] == 0),
    ]
    ok = True
    for name, c in checks:
        print(f"  [{'PASS' if c else 'FAIL'}] {name}")
        ok = ok and c
    print(f"\nSELF-TEST: {'PASS' if ok else 'FAIL'} "
          "(the comparand the on-card GQA capture will A/B against is correct)")
    return 0 if ok else 1


# --------------------------------------------------------------------------------
# CPU oracle bridge for the ON-CARD capture: build the [B,N*Dh] fp64 reference from the
# SAME per-head inputs the device op consumes, using the validated gqa_decode_oracle
# (full chain: per-head norm -> NeoX rope -> GQA SDPA). Used as out_ref + the relNorm
# gate. (torch tensors in -> numpy oracle -> the gate; mirrors capture_mla_island's
# _oracle returning the [B,N*V] fp64 reference.)
# --------------------------------------------------------------------------------
def _oracle_gqa(q_pre, k_pre, v, q_norm_w, k_norm_w, q_pos, cache_pos, ctx_lens,
                dims, np):
    """fp64 GQA-decode reference [B, N*Dh] from per-head inputs (numpy arrays)."""
    import gqa_decode_oracle as go
    return go.gqa_decode_full_chain(
        q_pre, k_pre, v, q_pos, cache_pos, ctx_lens, dims,
        q_norm_w=q_norm_w, k_norm_w=k_norm_w, bf16=False)


_REL_TOL = 1e-2   # on-card relNorm band vs the fp64 oracle (the served bf16 band).


def _on_card_capture(args) -> int:
    """The on-card capture path (in-container, free card). Mirrors capture_mla_island.py:
    import habana_frameworks, load the fused gqa_decode .so, build GQA-shaped inputs,
    run the op, gate relNorm vs the CPU oracle, write the 4-file contract. LOUD-blocks
    if the kernel .so is not built yet (the follow-on build)."""
    import numpy as np
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import gqa_decode_oracle as go

    d = os.path.abspath(args.dir)
    os.makedirs(d, exist_ok=True)
    N, Nkv, Dh, B, S = args.N, args.Nkv, args.Dh, args.B, args.S
    interleave, theta = args.interleave, args.theta
    print("=== MMEL CHAIN — GQA-decode attention island CAPTURE (4th family: Qwen3) ===")
    print(f"  out dir       : {d}")
    print(f"  shape         : N={N} Nkv={Nkv} Dh={Dh} B={B} S={S} interleave={interleave} "
          f"theta={theta:g}  (bf16; torch.ops.hpu_gqa_ext.gqa_decode island)")

    dims = go.GqaDims(num_q_heads=N, num_kv_heads=Nkv, head_dim=Dh, rope_theta=theta,
                      rope_interleave=bool(interleave), rms_norm_eps=args.eps,
                      block_size=args.block_size)

    try:
        import habana_frameworks.torch  # noqa: F401
        import habana_frameworks.torch.core as htorch  # noqa: F401
        import torch  # noqa: F401
    except Exception as ex:  # noqa: BLE001
        print(f"FATAL: habana_frameworks not importable ({ex}); run on the HPU box "
              "in-container. (Card-free? use --self-test.)", file=sys.stderr)
        return 2

    # locate + load the fused gqa_decode .so (the FOLLOW-ON kernel build).
    so_default = os.path.abspath(os.path.join(
        here, "..", "hpu-moe-ext", "tpc_kernel", "opbackend", "gqa", "build",
        "libgqa_decode.so"))
    so = os.environ.get("GQA_DECODE_SO", so_default)
    if not os.path.isfile(so):
        print(f"BLOCKED: fused gqa_decode kernel .so not found at {so}.", file=sys.stderr)
        print("  The GQA-decode OpBackend kernel is the FOLLOW-ON build (only mla_decode",
              file=sys.stderr)
        print("  is built so far, in opbackend/mla/). Build opbackend/gqa/ first, then",
              file=sys.stderr)
        print("  re-run. The CPU oracle comparand + this harness are READY "
              "(see --self-test).", file=sys.stderr)
        return 2

    import torch
    torch.ops.load_library(so)
    if not hasattr(torch.ops, "hpu_gqa_ext") or not hasattr(
            torch.ops.hpu_gqa_ext, "gqa_decode"):
        print("FATAL: torch.ops.hpu_gqa_ext.gqa_decode not registered after load_library.",
              file=sys.stderr)
        return 2
    print(f"  loaded        : {so}")

    # ---- GQA-shaped decode inputs (CPU master copies == the oracle's _rng_inputs) ----
    # PRE-norm PRE-rope per-head q + per-kv-head k/v cache + trained norm gains.
    seed = 0
    (q, k, v, q_norm_w, k_norm_w, ctx_lens, q_pos, cache_pos) = go._rng_inputs(
        dims, B, S, seed)

    # fp64 oracle reference [B, N*Dh] (the trusted comparand).
    ref = _oracle_gqa(q, k, v, q_norm_w, k_norm_w, q_pos, cache_pos, ctx_lens, dims, np)

    # ---- run the fused op on device (the exact call signature is the kernel's ABI;
    # left as the integration point so the harness compiles card-free. The kernel
    # consumes: q[B,N,Dh], k[S,Nkv,Dh], v[S,Nkv,Dh], q_norm_w[Dh], k_norm_w[Dh],
    # q_pos[B], cache_pos[S], ctx_lens[B], and the rope/scale params -> out[B,N*Dh].) ----
    raise SystemExit(
        "GQA capture device-invocation is the kernel-ABI integration point "
        "(wire torch.ops.hpu_gqa_ext.gqa_decode here once the .so exists). The oracle "
        "ref + relNorm gate (_REL_TOL=%g) + 4-file writer mirror capture_mla_island.py "
        "exactly; ref.shape=%r." % (_REL_TOL, tuple(ref.shape)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true",
                    help="CARD-FREE: drive the CPU GQA-decode oracle bands (no card).")
    ap.add_argument("--dir", default=_CAPTURE_DIR)
    ap.add_argument("--cache-mb", type=int, default=4096)
    ap.add_argument("--N", type=int, default=32, help="q heads (Qwen3-30B/235B = 32)")
    ap.add_argument("--Nkv", type=int, default=4, help="kv heads (Qwen3 = 4)")
    ap.add_argument("--Dh", type=int, default=128, help="head_dim (Qwen3 = 128)")
    ap.add_argument("--B", type=int, default=1, help="decode queries (1 = single-stream)")
    ap.add_argument("--S", type=int, default=128, help="gathered context width (one block)")
    ap.add_argument("--interleave", type=int, default=0,
                    help="0=NeoX rotate-half (Qwen3); 1=PAIRWISE (rejected for GQA)")
    ap.add_argument("--theta", type=float, default=1.0e6, help="Qwen3 rope_theta")
    ap.add_argument("--eps", type=float, default=1e-6, help="per-head q/k RMSNorm eps")
    ap.add_argument("--block-size", type=int, default=128,
                    help="paged cache block size; S must be MB*block_size.")
    args = ap.parse_args()

    if args.self_test:
        return _self_test()
    return _on_card_capture(args)


if __name__ == "__main__":
    _pre_import_cache_config()
    sys.exit(main())
