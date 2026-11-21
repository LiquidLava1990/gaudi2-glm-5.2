#!/usr/bin/env python3
# ==================================================================================================
# quantize_glm52_fp8_other.py
#
# Stage ② of the GLM-5.2 build: per-TENSOR fp8 (E4M3) the NON-expert BIG Linears of the MAIN model
# (layers 0..77). Reuses tests/mtp_fp8_quant.py's proven per-tensor quant_w (the one the live GLM-5.1
# fp8 graft serves at ITER-4) — generalized from the single MTP layer to the whole non-expert surface.
#
# THE GLM-5.2 PRECISION SCHEME (user directive 2026-06-16 — "int4 + fp8 head + fp8 other, saves+faster"):
#   * routed experts (mlp.experts.*)        -> INT4   (stage ①, quantize_glm52_int4.py; .qweight)
#   * non-expert BIG Linears (THIS script)  -> FP8    per-tensor scalar [1] scale, e4m3fn:
#       self_attn.{q_a_proj,q_b_proj,kv_a_proj_with_mqa,kv_b_proj,o_proj}   (MLA)
#       mlp.shared_experts.{gate,up,down}_proj                              (the 1 shared expert)
#       mlp.{gate_proj,up_proj,down_proj}  on the DENSE layers 0..2         (dense MLP; NOT the router)
#   * MTP head (layer 78)                   -> FP8    handled SEPARATELY by mtp_fp8_quant.py + the
#                                                     deepseek_mtp graft (it also fp8s its own experts);
#                                                     EXCLUDED here.
#   * KEEP fp16 (small + precision-sensitive; proven by graft ITER-3) — EXCLUDED here:
#       self_attn.indexer.*  (wk/wq_b/weights_proj/k_norm — special int4-only loader; generic fp8
#                             FAILS its weight-loader), mlp.gate.weight + .e_score_correction_bias
#       (router; sigmoid routing is logit-sensitive), all *_layernorm / *norm, embed_tokens, lm_head.
#
# WHY per-TENSOR (not per-channel): vllm's fp8 modules register a SCALAR weight_scale ([1] for a
# Linear). Per-channel [out] scales fail the weight-loader (graft ITER-2: "load [6144] into param [1]").
# ~1.5pp cost on the head; format-required. quant_w below is byte-identical to mtp_fp8_quant.quant_w.
#
# OUTPUT: a graft dir (default /mnt/fastmodels/glm52-fp8-other) holding ONLY the fp8'd non-expert
# Linears + their <name>.weight_scale + an index. The whole-model fp8-other serve graft
# (glm52_fp8_other_graft.py) injects these over the int4 checkpoint's bf16 copies at load (the proven
# MTP-graft mechanism, widened). Experts stay int4 (from the int4 ckpt); indexer/norms/gate/embed stay
# bf16 (from the int4 ckpt, not overridden). NO numeric conversion at load — fp8 is pre-baked here.
#
# ------------------------------------------------------------------------------------------------
# CARD-FREE: `--plan` classifies every tensor from shard HEADERS only (no weights, no torch) and
# asserts the selection (works on a partial download). `--validate` runs a synthetic per-tensor fp8
# round-trip numeric check on CPU. `--run` (the real quant) is GATED on the full download + torch.
# ==================================================================================================
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import struct
import sys

SRC_DIR = "/mnt/data1/GLM-5.2"
OUT_DIR = "/mnt/fastmodels/glm52-fp8-other"
FP8_MAX = 448.0   # e4m3fn max; per-tensor (matches tests/mtp_fp8_quant.py exactly)

# Substrings that force a tensor to stay fp16/unquantized (NEVER fp8). Mirrors mtp_fp8_quant._KEEP,
# extended for the whole model. NOTE "gate.weight" matches the ROUTER (mlp.gate.weight) but NOT the
# dense MLP gate projection (mlp.gate_proj.weight) — the chars after "gate" differ ("." vs "_proj").
_KEEP = ("layernorm", "_norm", ".norm", "enorm", "hnorm", "e_score_correction_bias",
         "gate.weight", "indexer.", "embed_tokens", "lm_head")

_EXPERT_RE = re.compile(r"\.mlp\.experts\.\d+\.")   # routed experts -> int4 (stage ①); never fp8 here


def _is_keep(name: str) -> bool:
    return any(k in name for k in _KEEP)


def _is_routed_expert(name: str) -> bool:
    return bool(_EXPERT_RE.search(name))


def _layer_id(name: str):
    m = re.match(r"^model\.layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def _load_config() -> dict:
    with open(os.path.join(SRC_DIR, "config.json")) as f:
        return json.load(f)


def _num_hidden_layers(cfg: dict) -> int:
    return int(cfg.get("text_config", cfg).get("num_hidden_layers"))


def _selects_fp8(name: str, shape, n_hidden: int) -> bool:
    """True iff THIS script should per-tensor-fp8 `name`: a 2-D .weight big Linear in the MAIN model
    (layers 0..n_hidden-1) that is NOT a routed expert and NOT in the keep-fp16 set."""
    if not name.endswith(".weight"):
        return False
    if len(shape) != 2 or min(shape) < 64:
        return False
    if _is_keep(name) or _is_routed_expert(name):
        return False
    lid = _layer_id(name)
    if lid is not None and lid >= n_hidden:
        return False                      # MTP layer (78) -> separate fp8 graft
    return True


# --------------------------------------------------------------------------------------------------
# header-only scan (stdlib; no torch)
# --------------------------------------------------------------------------------------------------
def _iter_shard_headers(src: str):
    for path in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            yield k, v.get("dtype", "?"), v.get("shape", [])


def plan() -> int:
    cfg = _load_config()
    n_hidden = _num_hidden_layers(cfg)
    fp8: dict[str, int] = {}
    keep: dict[str, int] = {}
    experts: dict[str, int] = {}
    mtp: dict[str, int] = {}

    def patt(name: str) -> str:
        return re.sub(r"\.\d+\.", ".N.", name)

    for name, _dt, shape in _iter_shard_headers(SRC_DIR):
        p = patt(name)
        lid = _layer_id(name)
        if lid is not None and lid >= n_hidden:
            mtp[p] = mtp.get(p, 0) + 1
        elif _is_routed_expert(name):
            experts[p] = experts.get(p, 0) + 1
        elif _selects_fp8(name, shape, n_hidden):
            fp8[p] = fp8.get(p, 0) + 1
        else:
            keep[p] = keep.get(p, 0) + 1

    print("=" * 92)
    print(f"GLM-5.2 stage ② fp8-other PLAN  (src={SRC_DIR}, num_hidden_layers={n_hidden})")
    print("=" * 92)
    print("\nWILL FP8 (per-tensor, non-expert big Linears, layers 0..%d):" % (n_hidden - 1))
    for p in sorted(fp8):
        print(f"  [fp8 ] x{fp8[p]:<6d} {p}")
    print("\nKEEP fp16/bf16 (small/sensitive — NOT fp8'd here):")
    for p in sorted(keep):
        print(f"  [keep] x{keep[p]:<6d} {p}")
    print("\nROUTED EXPERTS (int4 via stage ①; NOT touched here):")
    for p in sorted(experts):
        print(f"  [int4] x{experts[p]:<6d} {p}")
    if mtp:
        print("\nMTP layer %d (separate fp8 graft; NOT touched here):" % n_hidden)
        for p in sorted(mtp):
            print(f"  [mtp ] x{mtp[p]:<6d} {p}")

    # --- asserts: the fp8 set must contain ONLY the intended big Linears, nothing sensitive ---
    bad_keep = [p for p in fp8 if _is_keep(p)]
    assert not bad_keep, f"KEEP tensor selected for fp8: {bad_keep}"
    bad_exp = [p for p in fp8 if _is_routed_expert(p)]
    assert not bad_exp, f"ROUTED EXPERT selected for fp8: {bad_exp}"
    # indexer / router-gate / norms must be in keep, never fp8
    for needle in ("indexer.", "gate.weight", "layernorm"):
        leaked = [p for p in fp8 if needle in p]
        assert not leaked, f"sensitive ({needle}) leaked into fp8: {leaked}"
    # the dense MLP + shared expert + MLA proj SHOULD be in fp8 (spot-check presence once visible)
    print("\nCHECK: no keep/sensitive tensor selected for fp8     -> OK")
    print("CHECK: no routed expert selected for fp8             -> OK")
    print("CHECK: indexer / router-gate / norms kept out of fp8 -> OK")

    shards = sorted(glob.glob(os.path.join(SRC_DIR, "*.safetensors")))
    idx = glob.glob(os.path.join(SRC_DIR, "*.index.json"))
    m = re.search(r"-of-(\d+)\.safetensors$", shards[-1]) if shards else None
    total = int(m.group(1)) if m else None
    print(f"\nshards present: {len(shards)}" + (f"/{total}" if total else "")
          + ("  index: yes" if idx else "  index: MISSING -> --run gated"))
    return 0


# --------------------------------------------------------------------------------------------------
# numerics (torch) -- per-tensor fp8, byte-identical to tests/mtp_fp8_quant.quant_w
# --------------------------------------------------------------------------------------------------
def quant_w(w):
    """[out,in] bf16 -> (fp8 [out,in], scale [1]) PER-TENSOR symmetric e4m3. Scalar weight_scale."""
    import torch
    wf = w.to(torch.float32)
    scale = wf.abs().amax().clamp_min(1e-8) / FP8_MAX
    q = (wf / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q, scale.reshape(1).to(torch.float32)


def validate() -> int:
    """Card-free synthetic per-tensor fp8 round-trip: confirm the quant is finite, scalar-scaled, and
    within the e4m3 per-TENSOR floor (looser than per-channel — the format cost we accept)."""
    import torch
    print("=" * 92)
    print("GLM-5.2 stage ② fp8-other -- card-free synthetic per-tensor fp8 validation")
    print("=" * 92)
    g = torch.Generator().manual_seed(1234)
    worst = 0.0
    for name, (out, inn) in {"o_proj": (6144, 16384), "kv_b_proj": (4096, 512),
                             "shared.gate_proj": (2048, 6144), "dense.down_proj": (6144, 12288)}.items():
        w = torch.randn(out, inn, generator=g, dtype=torch.bfloat16)
        q, s = quant_w(w)
        assert s.shape == (1,), f"{name}: weight_scale must be scalar [1], got {tuple(s.shape)}"
        deq = q.to(torch.float32) * s
        rel = (deq - w.float()).norm() / w.float().norm()
        worst = max(worst, rel.item())
        ok = torch.isfinite(deq).all().item()
        print(f"  [{name:18s}] W[{out},{inn}]  scale={float(s):.4e}  rel_err={rel.item():.4e}  finite={ok}")
        assert ok, f"{name}: non-finite dequant"
    # e4m3 per-TENSOR floor ~6.4e-2 (the double-quant number); a single bf16->fp8 per-tensor cast on a
    # gaussian sits ~5-6e-2. Gate: worst < 8e-2 (sane), and scalar-scaled + finite (the load contract).
    verdict = "PASS" if worst < 8e-2 else "FAIL"
    print(f"\nworst per-tensor rel_err = {worst:.4e}   VERDICT: {verdict}")
    return 0 if verdict == "PASS" else 1


# --------------------------------------------------------------------------------------------------
# real run (gated)
# --------------------------------------------------------------------------------------------------
def _assert_can_run():
    errs = []
    shards = sorted(glob.glob(os.path.join(SRC_DIR, "*.safetensors")))
    idx = glob.glob(os.path.join(SRC_DIR, "*.index.json"))
    m = re.search(r"-of-(\d+)\.safetensors$", shards[-1]) if shards else None
    total = int(m.group(1)) if m else None
    if not (idx and total and len(shards) >= total):
        errs.append(f"download INCOMPLETE: {len(shards)}/{total} shards, "
                    f"index={'present' if idx else 'MISSING'} at {SRC_DIR}")
    try:
        import torch  # noqa
        import safetensors  # noqa
    except Exception as e:  # noqa: BLE001
        errs.append(f"torch/safetensors not importable: {e!r}")
    if errs:
        print("REFUSING TO RUN -- unmet gates:", file=sys.stderr)
        for e in errs:
            print("  * " + e, file=sys.stderr)
        sys.exit(2)


def real_run() -> int:
    _assert_can_run()
    import torch  # noqa
    from safetensors import safe_open
    from safetensors.torch import save_file

    cfg = _load_config()
    n_hidden = _num_hidden_layers(cfg)
    src_idx = json.load(open(os.path.join(SRC_DIR, "model.safetensors.index.json")))["weight_map"]
    os.makedirs(OUT_DIR, exist_ok=True)

    # classify every tensor from the index + its on-disk shape (read header lazily via safe_open).
    handles: dict[str, object] = {}

    def _h(fn):
        if fn not in handles:
            handles[fn] = safe_open(os.path.join(SRC_DIR, fn), framework="pt", device="cpu")
        return handles[fn]

    tensors: dict[str, object] = {}
    new_map: dict[str, str] = {}
    n_fp8 = 0
    OUT_SHARD = "glm52_fp8_other.safetensors"   # single shard (the fp8-other set is ~26 GiB)
    for name, fn in src_idx.items():
        h = _h(fn)
        shape = h.get_slice(name).get_shape()
        if not _selects_fp8(name, shape, n_hidden):
            continue                                # experts (int4), keep (fp16), MTP (separate) -> skip
        w = h.get_tensor(name)
        q, s = quant_w(w)
        tensors[name] = q
        tensors[name + ".weight_scale"] = s
        new_map[name] = OUT_SHARD
        new_map[name + ".weight_scale"] = OUT_SHARD
        n_fp8 += 1
        del w
        if n_fp8 % 200 == 0:
            print(f"[glm52-fp8-other] fp8'd {n_fp8} Linears ...", flush=True)

    save_file(tensors, os.path.join(OUT_DIR, OUT_SHARD), metadata={"format": "pt"})
    json.dump({"weight_map": new_map, "fp8_quantized": True, "fp8_max": FP8_MAX,
               "scheme": "per_tensor_e4m3fn", "scope": "main-model non-expert big Linears (0..%d)" % (n_hidden - 1)},
              open(os.path.join(OUT_DIR, "model.safetensors.index.json"), "w"))
    sz = os.path.getsize(os.path.join(OUT_DIR, OUT_SHARD)) / 1e9
    print(f"[glm52-fp8-other] wrote {OUT_DIR}/{OUT_SHARD} ({sz:.1f} GB): {n_fp8} fp8 Linears (per-tensor "
          f"scalar scale). Experts(int4)/indexer/router-gate/norms/embed NOT included (stay int4/fp16).")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true", help="header-only selection check (card-free, no torch)")
    g.add_argument("--validate", action="store_true", help="synthetic per-tensor fp8 numeric check (CPU)")
    g.add_argument("--run", action="store_true", help="the real quant; GATED on full download + torch")
    args = ap.parse_args(argv)
    if args.plan:
        return plan()
    if args.validate:
        return validate()
    return real_run()


if __name__ == "__main__":
    raise SystemExit(main())
